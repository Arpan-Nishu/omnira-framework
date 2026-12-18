#!/usr/bin/env python3
"""Rectified Resumable 100 ns Explicit-Water OpenMM GPU MD Pipeline for IITG PARAM-Ishan.

Targets: JAK1 (3EYG), STAT3 (6NJS), NF-kB (1SVC), COX-2 (5KIR), 5-LOX (3V99)
Force Field: AMBER ff14SB + OpenFF 2.1.0 (Sage) + Explicit TIP3P water (0.15 M NaCl)

Key Rectifications:
1. Protein-chain selection: explicitly selects the primary amino-acid protein chain
   (prevents 1SVC NF-kB from selecting DNA chains).
2. Binding-site alignment: selects co-crystal HETATM ligand on the SAME chain that is kept
   (prevents multi-chain offset bugs on dimers like 5KIR COX-2 or 3V99 5-LOX).
3. Checkpoint resume fix: attaches MonteCarloBarostat before loadCheckpoint() so resumed
   runs never crash with an OpenMM force-count mismatch.
4. Slurm parallel array support: supports --hub <NAME> or SLURM_ARRAY_TASK_ID (0..4) so all
   5 target complexes run simultaneously on 5 GPUs on PARAM-Ishan.
5. Extended analysis: Protein Backbone RMSD, Ligand Heavy-Atom RMSD, C-alpha RMSF, Rg,
   and 4-panel publication-grade PNG + CSV + JSON summary.
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
from openff.toolkit import Molecule
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, Platform, app, unit
from openmmforcefields.generators import SystemGenerator
from pdbfixer import PDBFixer
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("RA_MD_OUT_DIR", str(ROOT_DIR / "outputs" / "md_100ns")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR = Path(os.environ.get("RA_MD_STRUCT_DIR", str(OUT_DIR / "structures")))
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

PRODUCTION_NS = float(os.environ.get("RA_MD_PRODUCTION_NS", "100.0"))
STEP_FS = 2.0
EQUIL_NVT_PS = float(os.environ.get("RA_MD_EQUIL_NVT_PS", "100.0"))
EQUIL_NPT_PS = float(os.environ.get("RA_MD_EQUIL_NPT_PS", "100.0"))
REPORT_INTERVAL_PS = float(os.environ.get("RA_MD_REPORT_PS", "100.0"))
CHECKPOINT_INTERVAL_NS = float(os.environ.get("RA_MD_CHK_NS", "1.0"))
SEED = 2026

HUB_ORDER = ["TNFa", "IL6", "JAK1", "STAT3", "NFkB", "COX2", "5LOX"]

HUBS = {
    "TNFa":  ("2AZ5", "Curcumin",     "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
    "IL6":   ("1ALU", "Quercetin",    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    "JAK1":  ("3EYG", "Curcumin",     "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
    "STAT3": ("6NJS", "Withaferin_A", "CC1=C(C(=O)O[C@H](C1)[C@H](C)[C@H]2CC[C@@H]3[C@@]2(CC[C@H]4[C@H]3C[C@@H]5[C@@]6([C@]4(CCC(=O)C=C6)C)O5)C)CO"),
    "NFkB":  ("1SVC", "Baicalin",     "O=c1cc(-c2ccccc2)oc2cc(O[C@@H]3O[C@H](C(=O)O)[C@@H](O)[C@H](O)[C@H]3O)c(O)c(O)c12"),
    "COX2":  ("5KIR", "6_Gingerol",   "CCCCCC(O)CC(=O)CCc1ccc(O)c(OC)c1"),
    "5LOX":  ("3V99", "AKBA",         "CC(=O)O[C@H]1CC[C@@]2(C)[C@H]3C(=O)C=C4[C@H]5[C@@H](C)[C@H](C)CC[C@@]5(C)CC[C@]4(C)[C@]3(C)CC[C@@]2(C)[C@H]1C(=O)O"),
}

STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "HID", "HIE", "HIP", "CYX",
}

IONS_AND_WATER = {
    "HOH", "WAT", "NA", "CL", "MG", "ZN", "CA", "FE", "K", "MN",
    "SO4", "PO4", "GOL", "EDO", "DMS", "ACT", "NAG", "BMA", "MAN", "FUC",
}


def pick_primary_protein_chain_and_center(pdb_path: Path) -> tuple[str, np.ndarray]:
    """Identify the primary amino-acid protein chain and its binding-site center (in nm)."""
    chain_aa_counts: dict[str, set] = {}
    chain_prot_coords: dict[str, list] = {}
    het_coords: dict[tuple[str, str, str], list] = {}

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM  "):
                resn = line[17:20].strip()
                chain = line[21].strip() or "A"
                resi = line[22:26].strip()
                if resn in STANDARD_AA:
                    chain_aa_counts.setdefault(chain, set()).add(resi)
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    chain_prot_coords.setdefault(chain, []).append([x, y, z])
            elif line.startswith("HETATM"):
                resn = line[17:20].strip()
                if resn in IONS_AND_WATER:
                    continue
                chain = line[21].strip() or "A"
                resi = line[22:26].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                het_coords.setdefault((resn, chain, resi), []).append([x, y, z])

    if not chain_aa_counts:
        raise ValueError(f"No standard amino-acid protein chains found in {pdb_path}")

    protein_chains = sorted(chain_aa_counts.keys(), key=lambda c: len(chain_aa_counts[c]), reverse=True)
    best_chain = protein_chains[0]
    best_lig_center = None

    for c in protein_chains:
        c_hets = {k: v for k, v in het_coords.items() if k[1] == c and len(v) >= 6}
        if c_hets:
            top_k = max(c_hets, key=lambda k: len(c_hets[k]))
            best_chain = c
            best_lig_center = np.mean(c_hets[top_k], axis=0) / 10.0  # Angstrom -> nm
            break

    if best_lig_center is None:
        arr = np.array(chain_prot_coords[best_chain])
        best_lig_center = (np.mean(arr, axis=0) + np.array([12.0, 0.0, 0.0])) / 10.0

    print(f"[CHAIN] Selected protein chain '{best_chain}' ({len(chain_aa_counts[best_chain])} residues) | Binding center (nm): {np.round(best_lig_center, 3)}")
    return best_chain, best_lig_center


def prepare_protein(pdb_path: Path, keep_chain_id: str) -> tuple:
    fixer = PDBFixer(filename=str(pdb_path))
    chains = list(fixer.topology.chains())
    remove_indices = [i for i, ch in enumerate(chains) if (ch.id.strip() or "A") != keep_chain_id]
    if remove_indices and len(remove_indices) < len(chains):
        fixer.removeChains(remove_indices)
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    chains_list = list(fixer.topology.chains())
    for key in list(fixer.missingResidues.keys()):
        chain_idx, res_idx = key
        if res_idx == 0 or res_idx >= len(list(chains_list[chain_idx].residues())):
            del fixer.missingResidues[key]
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    return fixer.topology, fixer.positions


def prepare_ligand(smiles: str, center_nm: np.ndarray) -> Molecule:
    rdmol = Chem.MolFromSmiles(smiles)
    rdmol = Chem.AddHs(rdmol)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    status = AllChem.EmbedMolecule(rdmol, params)
    if status != 0:
        AllChem.EmbedMolecule(rdmol, randomSeed=SEED, useRandomCoords=True)
    AllChem.MMFFOptimizeMolecule(rdmol, maxIters=500)
    conf = rdmol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(rdmol.GetNumAtoms())])
    shift = center_nm * 10.0 - coords.mean(axis=0)
    for i in range(rdmol.GetNumAtoms()):
        p = coords[i] + shift
        conf.SetAtomPosition(i, p.tolist())
    off_mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
    off_mol.assign_partial_charges(partial_charge_method="am1bcc")
    return off_mol


def pick_platform() -> tuple:
    names = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    if "CUDA" in names:
        return Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
    if "OpenCL" in names:
        return Platform.getPlatformByName("OpenCL"), {"Precision": "mixed"}
    return Platform.getPlatformByName("CPU"), {}


def run_complex(hub: str, pdb_id: str, lig_name: str, smiles: str) -> dict:
    run_dir = OUT_DIR / f"{hub}_{pdb_id}_{lig_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"[SKIP] {hub} ({lig_name}) already completed -> {summary_path}")
        return json.loads(summary_path.read_text())

    t0 = time.time()
    raw_pdb = STRUCT_DIR / f"{hub}_{pdb_id}.pdb"
    if not raw_pdb.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"[DOWNLOAD] {url}")
        urllib.request.urlretrieve(url, raw_pdb)

    print(f"\n=== Preparing {hub} ({pdb_id}) + {lig_name} ===")
    keep_chain, center_nm = pick_primary_protein_chain_and_center(raw_pdb)
    prot_top, prot_pos = prepare_protein(raw_pdb, keep_chain)
    off_mol = prepare_ligand(smiles, center_nm)

    modeller = app.Modeller(prot_top, prot_pos)
    lig_top = off_mol.to_topology().to_openmm()
    for res in lig_top.residues():
        res.name = "LIG"
    lig_pos = off_mol.conformers[0].to_openmm()
    modeller.add(lig_top, lig_pos)

    sys_gen = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "amber/tip3p_standard.xml"],
        small_molecule_forcefield="openff-2.1.0",
        molecules=[off_mol],
        forcefield_kwargs={
            "constraints": app.HBonds,
            "rigidWater": True,
            "removeCMMotion": True,
            "hydrogenMass": 1.5 * unit.amu,
        },
        periodic_forcefield_kwargs={
            "nonbondedMethod": app.PME,
            "nonbondedCutoff": 1.0 * unit.nanometer,
        },
    )

    print(f"[SOLVATE] Adding TIP3P water + 0.15 M NaCl for {hub}...")
    modeller.addSolvent(
        sys_gen.forcefield,
        model="tip3p",
        padding=1.0 * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
    )

    solvated_pdb = run_dir / "complex_solvated.pdb"
    with open(solvated_pdb, "w") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f)

    system = sys_gen.create_system(modeller.topology, molecules=off_mol)
    chk_path = run_dir / "state.chk"
    dcd_path = run_dir / "trajectory.dcd"
    log_path = run_dir / "md_state.csv"

    resuming = chk_path.exists()
    if resuming:
        system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))

    integrator = LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, STEP_FS * unit.femtoseconds
    )
    integrator.setRandomNumberSeed(SEED)
    platform, props = pick_platform()
    print(f"[SIM] Platform: {platform.getName()} | Atoms: {modeller.topology.getNumAtoms()}")

    simulation = app.Simulation(modeller.topology, system, integrator, platform, props)
    simulation.context.setPositions(modeller.positions)

    total_steps = int(round((PRODUCTION_NS * 1e6) / STEP_FS))
    report_steps = max(1, int(round((REPORT_INTERVAL_PS * 1e3) / STEP_FS)))
    chk_steps = max(1, int(round((CHECKPOINT_INTERVAL_NS * 1e6) / STEP_FS)))

    if resuming:
        print(f"[RESUME] Loading checkpoint {chk_path}")
        simulation.loadCheckpoint(str(chk_path))
        done_steps = simulation.currentStep
        remaining = max(0, total_steps - done_steps)
        print(f"[RESUME] Completed {done_steps}/{total_steps} steps; remaining {remaining}")
    else:
        print("[MINIMIZE] Energy minimization...")
        simulation.minimizeEnergy(maxIterations=2000)
        simulation.context.setVelocitiesToTemperature(300.0 * unit.kelvin, SEED)
        print(f"[NVT] Equilibrating {EQUIL_NVT_PS} ps...")
        simulation.step(int(round((EQUIL_NVT_PS * 1e3) / STEP_FS)))
        system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
        simulation.context.reinitialize(preserveState=True)
        print(f"[NPT] Equilibrating {EQUIL_NPT_PS} ps...")
        simulation.step(int(round((EQUIL_NPT_PS * 1e3) / STEP_FS)))
        simulation.currentStep = 0
        remaining = total_steps

    if remaining > 0:
        append_mode = dcd_path.exists() and simulation.currentStep > 0
        simulation.reporters.append(app.DCDReporter(str(dcd_path), report_steps, append=append_mode))
        simulation.reporters.append(
            app.StateDataReporter(
                str(log_path),
                report_steps,
                step=True,
                time=True,
                potentialEnergy=True,
                temperature=True,
                density=True,
                speed=True,
                progress=True,
                remainingTime=True,
                totalSteps=total_steps,
                append=append_mode,
            )
        )
        simulation.reporters.append(app.CheckpointReporter(str(chk_path), chk_steps))
        print(f"[PRODUCTION] Running {remaining * STEP_FS / 1e6:.2f} ns ({remaining} steps)...")
        simulation.step(remaining)
        simulation.saveCheckpoint(str(chk_path))

    print(f"[ANALYZE] Computing backbone RMSD, ligand RMSD, C-alpha RMSF, Rg for {hub}...")
    traj = md.load_dcd(str(dcd_path), top=str(solvated_pdb))
    bb_idx = traj.topology.select("protein and backbone")
    ca_idx = traj.topology.select("protein and name CA")
    prot_idx = traj.topology.select("protein")
    lig_heavy_idx = traj.topology.select("resname LIG and not element H")

    traj.superpose(traj, 0, atom_indices=bb_idx)
    traj_prot = traj.atom_slice(prot_idx)
    rmsd_nm = md.rmsd(traj, traj, 0, atom_indices=bb_idx)
    rmsf_nm = md.rmsf(traj, traj, 0, atom_indices=ca_idx)
    rg_nm = md.compute_rg(traj_prot)

    if len(lig_heavy_idx) > 0:
        diff = traj.xyz[:, lig_heavy_idx, :] - traj.xyz[0:1, lig_heavy_idx, :]
        lig_rmsd_nm = np.sqrt(np.mean(np.sum(diff ** 2, axis=2), axis=1))
    else:
        lig_rmsd_nm = np.zeros_like(rmsd_nm)

    time_ns = np.linspace(0.0, PRODUCTION_NS, len(rmsd_nm))

    pd.DataFrame({
        "time_ns": time_ns,
        "backbone_rmsd_nm": rmsd_nm,
        "ligand_rmsd_nm": lig_rmsd_nm,
        "rg_nm": rg_nm,
    }).to_csv(run_dir / "rmsd_rg.csv", index=False)

    pd.DataFrame({
        "ca_index": np.arange(1, len(rmsf_nm) + 1),
        "rmsf_nm": rmsf_nm,
    }).to_csv(run_dir / "rmsf.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=200)
    axes[0].plot(time_ns, rmsd_nm, color="#1b4f72", lw=1.2)
    axes[0].set_title(f"{hub} Backbone RMSD")
    axes[0].set_xlabel("Time (ns)")
    axes[0].set_ylabel("RMSD (nm)")

    axes[1].plot(time_ns, lig_rmsd_nm, color="#b03a2e", lw=1.2)
    axes[1].set_title(f"{lig_name} Heavy-Atom RMSD")
    axes[1].set_xlabel("Time (ns)")
    axes[1].set_ylabel("RMSD (nm)")

    axes[2].plot(np.arange(1, len(rmsf_nm) + 1), rmsf_nm, color="#117864", lw=1.2)
    axes[2].set_title("Cα RMSF")
    axes[2].set_xlabel("Residue Index")
    axes[2].set_ylabel("RMSF (nm)")

    axes[3].plot(time_ns, rg_nm, color="#7d3c98", lw=1.2)
    axes[3].set_title("Radius of Gyration")
    axes[3].set_xlabel("Time (ns)")
    axes[3].set_ylabel("Rg (nm)")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "md_analysis.png")
    plt.close(fig)

    tail_start = int(0.8 * len(rmsd_nm))
    summary = {
        "hub": hub,
        "pdb_id": pdb_id,
        "chain": keep_chain,
        "ligand": lig_name,
        "production_ns": PRODUCTION_NS,
        "frames": int(len(rmsd_nm)),
        "mean_rmsd_last20pct_nm": float(np.mean(rmsd_nm[tail_start:])),
        "std_rmsd_last20pct_nm": float(np.std(rmsd_nm[tail_start:])),
        "mean_lig_rmsd_last20pct_nm": float(np.mean(lig_rmsd_nm[tail_start:])),
        "max_rmsf_nm": float(np.max(rmsf_nm)),
        "mean_rg_nm": float(np.mean(rg_nm[tail_start:])),
        "wall_seconds": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] {hub}: {summary}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="100 ns OpenMM GPU MD Pipeline (IITG PARAM-Ishan)")
    parser.add_argument("--hub", choices=HUB_ORDER, default=None, help="Run a single target complex")
    args = parser.parse_args()

    selected_hubs = HUB_ORDER
    if args.hub:
        selected_hubs = [args.hub]
    elif "SLURM_ARRAY_TASK_ID" in os.environ:
        idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
        selected_hubs = [HUB_ORDER[idx]]

    results = []
    for hub in selected_hubs:
        pdb_id, lig_name, smiles = HUBS[hub]
        results.append(run_complex(hub, pdb_id, lig_name, smiles))

    if len(selected_hubs) == len(HUB_ORDER):
        master_path = OUT_DIR / "all_7_hubs_md_summary.json"
        master_path.write_text(json.dumps(results, indent=2))
        print("\nALL 7 COMPLEXES COMPLETE ->", master_path)


if __name__ == "__main__":
    main()
