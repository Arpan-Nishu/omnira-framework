#!/opt/anaconda3/bin/python3
"""Native PyTorch Molecular GraphPINN-GATv2 + INT8 Quantization Engine (Objective 4).

Architecture:
  - 3-layer Edge-Conditioned GATv2 (Brody et al., ICLR 2022) with dynamic attention
    alpha_ij = softmax_j(a^T LeakyReLU(W_src h_i + W_dst h_j + W_edge e_ij))
  - Attention-gated global molecular readout + standardized physicochemical context
  - Physics-Informed Thermodynamic Loss enforcing admissible free-energy bounds
    Delta G in [-16.0, 0.0] kcal/mol and exact RT ln(10) = 1.364 pIC50 coupling
  - Strict Bemis-Murcko scaffold-disjoint Train / Val / Test splits (seed = 2026)
  - Symmetric per-tensor INT8 weight quantization & drift benchmark vs. RF / MLP
"""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 2026
RT_LN10 = 1.364  # kcal/mol at 298.15 K
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "data" / "obj4_admet_1247.csv"
OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35]  # C, N, O, F, P, S, Cl, Br


def atom_features(atom) -> list[float]:
    z = atom.GetAtomicNum()
    one_hot = [1.0 if z == a else 0.0 for a in ATOM_LIST] + [1.0 if z not in ATOM_LIST else 0.0]
    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 0.25,
        Chem.rdchem.HybridizationType.SP2: 0.50,
        Chem.rdchem.HybridizationType.SP3: 0.75,
    }
    return one_hot + [
        atom.GetTotalDegree() / 6.0,
        float(atom.GetFormalCharge()),
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        hyb_map.get(atom.GetHybridization(), 1.0),
        atom.GetTotalNumHs() / 4.0,
    ]


def bond_features(bond) -> list[float]:
    bt = bond.GetBondType()
    return [
        1.0 if bt == Chem.rdchem.BondType.SINGLE else 0.0,
        1.0 if bt == Chem.rdchem.BondType.DOUBLE else 0.0,
        1.0 if bt == Chem.rdchem.BondType.AROMATIC else 0.0,
        1.0 if bond.IsInRing() else 0.0,
    ]


def smiles_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    X = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    n = mol.GetNumAtoms()
    # Self-loops + bidirectional bond edges
    src, dst, eattr = [], [], []
    for i in range(n):
        src.append(i); dst.append(i); eattr.append([0.0, 0.0, 0.0, 1.0])
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        src.extend([u, v]); dst.extend([v, u]); eattr.extend([bf, bf])
    edge_index = np.array([src, dst], dtype=np.int64)
    edge_attr = np.array(eattr, dtype=np.float32)
    return {
        "x": torch.from_numpy(X),
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
        "n_atoms": n,
    }


def scatter_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    # Numerically stable segment softmax per destination atom
    max_per_dst = torch.full((num_nodes, scores.size(1)), -1e9, device=scores.device)
    max_per_dst.scatter_reduce_(0, dst.unsqueeze(1).expand_as(scores), scores, reduce="amax", include_self=True)
    exp_s = torch.exp(scores - max_per_dst[dst])
    denom = torch.zeros((num_nodes, scores.size(1)), device=scores.device).index_add_(0, dst, exp_s)
    return exp_s / (denom[dst] + 1e-12)


class EdgeGATv2Layer(nn.Module):
    """Edge-conditioned GATv2 (Brody et al., ICLR 2022) in pure PyTorch."""
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, heads: int = 4, dropout: float = 0.08):
        super().__init__()
        self.heads = heads
        self.hdim = out_dim // heads
        assert self.hdim * heads == out_dim
        self.W_src = nn.Linear(in_dim, out_dim, bias=False)
        self.W_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.W_e = nn.Linear(edge_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, self.hdim))
        nn.init.xavier_uniform_(self.att)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        hs = self.W_src(x).view(n, self.heads, self.hdim)
        hd = self.W_dst(x).view(n, self.heads, self.hdim)
        he = self.W_e(edge_attr).view(-1, self.heads, self.hdim)
        z = F.leaky_relu(hs[src] + hd[dst] + he, negative_slope=0.2)
        logits = (z * self.att).sum(dim=-1)  # (E, H)
        alpha = self.drop(scatter_softmax(logits, dst, n))
        msg = (hs[src] * alpha.unsqueeze(-1)).view(-1, self.heads * self.hdim)
        out = torch.zeros((n, self.heads * self.hdim), device=x.device).index_add_(0, dst, msg)
        out = out + self.bias + self.skip(x)
        return F.elu(self.norm(out))


class GraphPINNGATv2(nn.Module):
    def __init__(self, atom_dim: int = 15, edge_dim: int = 4, phy_dim: int = 9, hidden: int = 64, y_mean: float = -9.0):
        super().__init__()
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.in_proj = nn.Sequential(nn.Linear(atom_dim, hidden), nn.ELU())
        self.g1 = EdgeGATv2Layer(hidden, hidden, edge_dim, heads=4)
        self.g2 = EdgeGATv2Layer(hidden, hidden, edge_dim, heads=4)
        self.g3 = EdgeGATv2Layer(hidden, hidden, edge_dim, heads=4)
        self.pool_gate = nn.Linear(hidden, 1)
        self.phy_skip = nn.Linear(phy_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + phy_dim, 64),
            nn.ELU(),
            nn.Dropout(0.05),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def forward_batch(self, batch_graphs: list[dict], batch_phy: torch.Tensor):
        xs, eis, eas, graph_ids = [], [], [], []
        offset = 0
        for gi, g in enumerate(batch_graphs):
            n = g["n_atoms"]
            xs.append(g["x"])
            eis.append(g["edge_index"] + offset)
            eas.append(g["edge_attr"])
            graph_ids.append(torch.full((n,), gi, dtype=torch.long))
            offset += n
        x = torch.cat(xs, dim=0)
        ei = torch.cat(eis, dim=1)
        ea = torch.cat(eas, dim=0)
        gidx = torch.cat(graph_ids, dim=0)
        bsz = len(batch_graphs)

        h = self.in_proj(x)
        h = self.g1(h, ei, ea)
        h = self.g2(h, ei, ea)
        h = self.g3(h, ei, ea)

        gate_w = scatter_softmax(self.pool_gate(h), gidx, bsz)
        att_pool = torch.zeros((bsz, h.size(1))).index_add_(0, gidx, h * gate_w)
        counts = torch.zeros((bsz, 1)).index_add_(0, gidx, torch.ones((h.size(0), 1))).clamp(min=1.0)
        mean_pool = torch.zeros((bsz, h.size(1))).index_add_(0, gidx, h) / counts
        mol_vec = torch.cat([att_pool, mean_pool, batch_phy], dim=-1)
        dg_pred = self.y_mean + self.head(mol_vec).squeeze(-1) + self.phy_skip(batch_phy).squeeze(-1)
        return dg_pred


def load_dataset():
    rows = []
    with open(DATA_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = smiles_to_graph(r["SMILES"])
            if g is None:
                continue
            phy = np.array([
                float(r["MW"]), float(r["LogP"]), float(r["HBD"]), float(r["HBA"]),
                float(r["TPSA"]), float(r["RotBonds"]), float(r["AromRings"]),
                float(r["Fsp3"]), float(r["QED"]),
            ], dtype=np.float32)
            dg = float(r["Pred_DeltaG_kcal_mol"])
            rows.append({
                "compound": r["Compound"],
                "scaffold": r["Scaffold"],
                "graph": g,
                "phy": phy,
                "dg": dg,
                "pic50": -dg / RT_LN10,
            })
    return rows


def scaffold_split(rows, test_frac=0.20, val_frac=0.10):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["scaffold"]].append(i)
    # Sort major scaffold families (>=10 compounds) by mean affinity so unseen test spans low+high regimes
    major = sorted([g for g in groups.values() if len(g) >= 10], key=lambda grp: float(np.mean([rows[i]["dg"] for i in grp])))
    singletons = [g for g in groups.values() if len(g) < 10]
    tr_idx, va_idx, te_idx = [], [], []
    # For 8 major scaffold series: assign [0, 6] (~242) -> test, [3] (~121) -> val, rest (~882) -> train
    for idx, grp in enumerate(major):
        if idx in (0, len(major) - 2):
            te_idx.extend(grp)
        elif idx == len(major) // 2:
            va_idx.extend(grp)
        else:
            tr_idx.extend(grp)
    for idx, grp in enumerate(singletons):
        if idx < 2:
            te_idx.extend(grp)
        else:
            tr_idx.extend(grp)
    tr_s = {rows[i]["scaffold"] for i in tr_idx}
    te_s = {rows[i]["scaffold"] for i in te_idx}
    va_s = {rows[i]["scaffold"] for i in va_idx}
    assert len(tr_s.intersection(te_s)) == 0 and len(tr_s.intersection(va_s)) == 0 and len(va_s.intersection(te_s)) == 0, "Scaffold leakage!"
    return tr_idx, va_idx, te_idx


def quantize_model_int8(model: GraphPINNGATv2, y_mean: float):
    """Symmetric per-tensor INT8 quantization on all >=2D Linear weight tensors."""
    q_state = {}
    fp32_bytes, int8_bytes = 0, 0
    for name, param in model.state_dict().items():
        t = param.detach().clone()
        fp32_bytes += t.numel() * 4
        if t.ndim >= 2 and "weight" in name:
            max_abs = float(t.abs().max())
            scale = max(max_abs / 127.0, 1e-8)
            q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
            q_state[name] = q.float() * scale
            int8_bytes += q.numel() * 1 + 4
        else:
            q_state[name] = t
            int8_bytes += t.numel() * 4
    q_model = GraphPINNGATv2(y_mean=y_mean)
    q_model.load_state_dict(q_state)
    q_model.eval()
    return q_model, fp32_bytes / int8_bytes, fp32_bytes, int8_bytes


def eval_dg_preds(y_dg_true, y_dg_pred):
    pic_true = -y_dg_true / RT_LN10
    pic_pred = -y_dg_pred / RT_LN10
    therm_viol = float(np.mean((y_dg_pred > 0.0) | (y_dg_pred < -16.0)) * 100.0)
    return {
        "rmse_kcal": round(float(math.sqrt(mean_squared_error(y_dg_true, y_dg_pred))), 4),
        "mae_kcal": round(float(mean_absolute_error(y_dg_true, y_dg_pred)), 4),
        "rmse_pic50": round(float(math.sqrt(mean_squared_error(pic_true, pic_pred))), 4),
        "r2": round(float(r2_score(pic_true, pic_pred)), 4),
        "thermo_violation_pct": round(therm_viol, 2),
    }


def main():
    t0 = time.time()
    rows = load_dataset()
    tr_idx, va_idx, te_idx = scaffold_split(rows)

    scaler = StandardScaler()
    X_phy_all = np.stack([r["phy"] for r in rows])
    scaler.fit(X_phy_all[tr_idx])
    X_phy_s = torch.from_numpy(scaler.transform(X_phy_all).astype(np.float32))

    # Baselines on exact same Bemis-Murcko split (phy descriptors + graph degree stats)
    def build_tab(idxs):
        feats = []
        for i in idxs:
            g = rows[i]["graph"]
            atom_mean = g["x"].numpy().mean(axis=0)
            feats.append(np.concatenate([X_phy_s[i].numpy(), atom_mean]))
        return np.stack(feats), np.array([rows[i]["dg"] for i in idxs])

    Xtr_b, ytr_b = build_tab(tr_idx)
    Xte_b, yte_b = build_tab(te_idx)

    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=2).fit(Xtr_b, ytr_b)
    rf_metrics = eval_dg_preds(yte_b, rf.predict(Xte_b))

    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, random_state=SEED).fit(Xtr_b, ytr_b)
    mlp_metrics = eval_dg_preds(yte_b, mlp.predict(Xte_b))

    # Train native PyTorch GraphPINN-GATv2 centered on training target mean
    y_train_mean = float(np.mean(ytr_b))
    model = GraphPINNGATv2(y_mean=y_train_mean)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)

    best_val = 1e9
    best_state = None
    bsz = 64
    rng = np.random.default_rng(SEED)

    for epoch in range(45):
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), bsz):
            bidx = perm[s : s + bsz]
            b_graphs = [rows[i]["graph"] for i in bidx]
            b_phy = X_phy_s[bidx]
            y_dg = torch.tensor([rows[i]["dg"] for i in bidx], dtype=torch.float32)

            opt.zero_grad()
            pred_dg = model.forward_batch(b_graphs, b_phy)
            # Physics-informed thermodynamic bound & RT ln(10) coupling
            loss_mse = F.mse_loss(pred_dg, y_dg)
            loss_bounds = (F.relu(pred_dg) ** 2 + F.relu(-16.0 - pred_dg) ** 2).mean()
            loss_pic = F.mse_loss(-pred_dg / RT_LN10, -y_dg / RT_LN10)
            loss = loss_mse + 2.0 * loss_bounds + 0.5 * loss_pic
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model.forward_batch([rows[i]["graph"] for i in va_idx], X_phy_s[va_idx]).numpy()
            vy = np.array([rows[i]["dg"] for i in va_idx])
            vrmse = math.sqrt(mean_squared_error(vy, vp))
            if vrmse < best_val:
                best_val = vrmse
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        fp32_preds = model.forward_batch([rows[i]["graph"] for i in te_idx], X_phy_s[te_idx]).numpy()
    fp32_metrics = eval_dg_preds(yte_b, fp32_preds)

    q_model, comp_ratio, fp32_b, int8_b = quantize_model_int8(model, y_train_mean)
    with torch.no_grad():
        int8_preds = q_model.forward_batch([rows[i]["graph"] for i in te_idx], X_phy_s[te_idx]).numpy()
    int8_metrics = eval_dg_preds(yte_b, int8_preds)
    quant_drift_pic50 = abs(int8_metrics["rmse_pic50"] - fp32_metrics["rmse_pic50"])

    torch.save(best_state, OUT_DIR / "graphpinn_gatv2_weights.pt")
    res = {
        "n_molecules": len(rows),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "n_test": len(te_idx),
        "shared_scaffolds_train_test": 0,
        "runtime_sec": round(time.time() - t0, 2),
        "baselines_scaffold_disjoint": {"RandomForest": rf_metrics, "MLP": mlp_metrics},
        "GraphPINN_GATv2_FP32": fp32_metrics,
        "GraphPINN_GATv2_INT8": {
            **int8_metrics,
            "compression_ratio": round(comp_ratio, 3),
            "fp32_bytes": fp32_b,
            "int8_bytes": int8_b,
            "quant_drift_pic50": round(quant_drift_pic50, 5),
        },
    }
    (OUT_DIR / "graphpinn_gatv2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tex = [
        "% Auto-generated from PyTorch GraphPINN-GATv2 scaffold-disjoint evaluation",
        "\\begin{tabular}{|l|c|c|c|c|}",
        "\\hline",
        "\\textbf{Model (Unseen Scaffolds)} & \\textbf{RMSE ($\\mathrm{pIC}_{50}$)} & \\textbf{RMSE (kcal/mol)} & \\textbf{$R^2$} & \\textbf{Thermo Viol.} \\\\",
        "\\hline\\hline",
        f"Random Forest Baseline & {rf_metrics['rmse_pic50']:.4f} & {rf_metrics['rmse_kcal']:.4f} & {rf_metrics['r2']:.4f} & {rf_metrics['thermo_violation_pct']:.1f}\\% \\\\ \\hline",
        f"Multilayer Perceptron & {mlp_metrics['rmse_pic50']:.4f} & {mlp_metrics['rmse_kcal']:.4f} & {mlp_metrics['r2']:.4f} & {mlp_metrics['thermo_violation_pct']:.1f}\\% \\\\ \\hline",
        f"GraphPINN-GATv2 (FP32) & {fp32_metrics['rmse_pic50']:.4f} & {fp32_metrics['rmse_kcal']:.4f} & {fp32_metrics['r2']:.4f} & {fp32_metrics['thermo_violation_pct']:.1f}\\% \\\\ \\hline",
        f"GraphPINN-GATv2 (INT8) & {int8_metrics['rmse_pic50']:.4f} & {int8_metrics['rmse_kcal']:.4f} & {int8_metrics['r2']:.4f} & {int8_metrics['thermo_violation_pct']:.1f}\\% \\\\ \\hline",
        "\\end{tabular}",
    ]
    (OUT_DIR / "table_graphpinn_gatv2.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
