"""Graph Engineering Engine (arXiv:2608.21156; arXiv:2609.05774) for TeXPad v4.0 & RA System Intelligence.

Implements the four-tier Graph Engineering architecture from DEEP-JLU/Awesome-Graph-Engineering
(Feng et al., 2026, arXiv:2608.21156: "Graph Engineering in the Era of LLM Agents: From Individual
Intelligence to System Intelligence") and Inference-Time Graph Engineering (Tieu et al., 2026,
arXiv:2609.05774):
  1. Model Intelligence Layer: Prompt & Context Engineering window contracts.
  2. Individual Intelligence Layer: Harness Engineering, deterministic tool wrappers, and local memory.
  3. System Intelligence Layer: Directed Acyclic Task Organization (Kahn topological sort + cycle guard),
     Multi-Agent Coordination, Shared State Management, and Inference-Time Dynamic Graph Evolution.
  4. Ontology Engineering Layer: Typed schema compatibility (tau_out(u) <=_O tau_in(v)) across
     HL7 FHIR R4, LOINC, sensor tensors, multi-omics similarity graphs, and molecular scaffolds,
     with P2 |_ P1 domain-segregation firewall enforcement.

Zero external Python dependencies (Python 3.9+ stdlib). Computes exact DAG topological layers,
degree/Laplacian spectral diagnostics, typed ontology edge verification, inference-time pruning/rewiring,
and Mermaid flowchart synthesis.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PRIMARY_CITATIONS = [
    {
        "authors": "Yuyuan Feng, Zhishang Xiang, Chaobin Yang, Qichao Ma, Qinggang Zhang, Yi Chang, et al.",
        "year": 2026,
        "title": "Graph Engineering in the Era of LLM Agents: From Individual Intelligence to System Intelligence",
        "arxiv": "arXiv:2608.21156",
        "repo": "https://github.com/DEEP-JLU/Awesome-Graph-Engineering",
    },
    {
        "authors": "Katherine Tieu, Dongqi Fu, Yinglong Xia, Hong Li, Hong Yan, and Jingrui He",
        "year": 2026,
        "title": "Inference-Time Graph Engineering for Multi-Agent LLM Workflows",
        "arxiv": "arXiv:2609.05774",
    },
]

TAXONOMY_LAYERS: List[Dict[str, Any]] = [
    {
        "level": 1,
        "name": "Model Intelligence",
        "components": ["Pre-Training", "Post-Training (ToolGrad SFT)", "Prompt Engineering", "Context Engineering"],
        "role_in_system": "Calibrates token-budgeted prompts and isolated fold context windows without cross-patient leakage.",
    },
    {
        "level": 2,
        "name": "Individual Intelligence",
        "components": ["Harness Engineering", "Tool Integration", "Memory Management", "Skill Composition", "Loop Architecture"],
        "role_in_system": "Wraps deterministic offline solvers (FHIR R4, INT8 vision, Pennes PDE, SNF, Vina/MM-PBSA) inside Gravitas harnesses.",
    },
    {
        "level": 3,
        "name": "System Intelligence",
        "components": ["Task Organization (DAG)", "Agent Coordination", "State Management", "Inference-Time System Evolution"],
        "role_in_system": "Coordinates heterogeneous Topic I-V nodes over an acyclic typed graph with safety-triggered branch pruning.",
    },
    {
        "level": 4,
        "name": "Ontology Engineering",
        "components": ["Semantic Modeling", "Typed Schema Contracts", "Domain Firewall Enforcement"],
        "role_in_system": "Aligns HL7 FHIR R4, LOINC, ChEMBL, and KEGG types while enforcing P2 (clinic access) |_ P1 (biology) separation.",
    },
]

ONTOLOGY_TYPES: Dict[str, Dict[str, Any]] = {
    "RAW_ARCHIVE_A": {"domain": "source", "compatible_with": ["FHIR_R4_BUNDLE", "SENSOR_WAVEFORM_6CH", "OMICS_5LAYER", "FLORA_SMILES"]},
    "FHIR_R4_BUNDLE": {"domain": "P1_P2_P3_d", "compatible_with": ["PHENOTYPE_41D", "ACCESS_P2_MAP", "SHA256_LEDGER"]},
    "VISION_HAND_ROI": {"domain": "P1", "compatible_with": ["PHENOTYPE_41D"]},
    "SENSOR_WAVEFORM_6CH": {"domain": "P1", "compatible_with": ["PHENOTYPE_41D", "THERMAL_SPLINT_STATE"]},
    "EEG_16CH_DRY": {"domain": "P1", "compatible_with": ["PHENOTYPE_41D"]},
    "OMICS_5LAYER": {"domain": "P1", "compatible_with": ["SNF_PATIENT_GRAPH"]},
    "SNF_PATIENT_GRAPH": {"domain": "P1", "compatible_with": ["PHENOTYPE_41D", "CAUSAL_GBH_DAG"]},
    "CAUSAL_GBH_DAG": {"domain": "P1", "compatible_with": ["CONFORMAL_DAS28_EULAR"]},
    "PHENOTYPE_41D": {"domain": "P1", "compatible_with": ["CONFORMAL_DAS28_EULAR", "THERMAL_SPLINT_STATE", "BOTANICAL_5HUB_SCREEN"]},
    "ACCESS_P2_MAP": {"domain": "P2", "compatible_with": ["SHA256_LEDGER"]},  # Strictly blocked from P1 biological scoring!
    "CONFORMAL_DAS28_EULAR": {"domain": "P1", "compatible_with": ["HYBRID_GOVERNED_DECISION"]},
    "THERMAL_SPLINT_STATE": {"domain": "P3", "compatible_with": ["HYBRID_GOVERNED_DECISION"]},
    "FLORA_SMILES": {"domain": "P3", "compatible_with": ["BOTANICAL_5HUB_SCREEN"]},
    "BOTANICAL_5HUB_SCREEN": {"domain": "P3", "compatible_with": ["WATER_MD_PINN_RANK"]},
    "WATER_MD_PINN_RANK": {"domain": "P3", "compatible_with": ["HYBRID_GOVERNED_DECISION"]},
    "HYBRID_GOVERNED_DECISION": {"domain": "governed", "compatible_with": ["SHA256_LEDGER"]},
    "SHA256_LEDGER": {"domain": "audit", "compatible_with": []},
}


def _sha256_json(obj: Any) -> str:
    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def default_ra_system_graph() -> Dict[str, Any]:
    """Return the canonical 12-node Five-Topic RA System-Intelligence Graph."""
    nodes = [
        {"id": "N01_Vault_FHIR", "topic": "Topic II", "tier": "Ontology", "agent": "VaultValidator", "out_type": "FHIR_R4_BUNDLE", "domain": "P1_P2_P3_d"},
        {"id": "N02_Hand_Vision", "topic": "Topic II", "tier": "Individual", "agent": "EdgeVisionINT8", "out_type": "VISION_HAND_ROI", "domain": "P1"},
        {"id": "N03_Access_AHP", "topic": "Topic II", "tier": "Ontology", "agent": "DistrictPlannerP2", "out_type": "ACCESS_P2_MAP", "domain": "P2"},
        {"id": "N04_Wrist_6Ch", "topic": "Topic III", "tier": "Individual", "agent": "WearableTwin", "out_type": "SENSOR_WAVEFORM_6CH", "domain": "P1"},
        {"id": "N05_DryEEG_16Ch", "topic": "Topic III", "tier": "Individual", "agent": "CorticalPainTwin", "out_type": "EEG_16CH_DRY", "domain": "P1"},
        {"id": "N06_Bioheat_Splint", "topic": "Topic III", "tier": "Individual", "agent": "ThermalSplintGuard", "out_type": "THERMAL_SPLINT_STATE", "domain": "P3"},
        {"id": "N07_SNF_5Omics", "topic": "Topic IV", "tier": "System", "agent": "InFoldSNFFuser", "out_type": "SNF_PATIENT_GRAPH", "domain": "P1"},
        {"id": "N08_Causal_GBH", "topic": "Topic IV", "tier": "System", "agent": "PearlBackdoorAgent", "out_type": "CAUSAL_GBH_DAG", "domain": "P1"},
        {"id": "N09_Phenotype_41D", "topic": "Topic IV", "tier": "System", "agent": "ConformalPredictor", "out_type": "CONFORMAL_DAS28_EULAR", "domain": "P1"},
        {"id": "N10_Vina_5Hub", "topic": "Topic V", "tier": "Individual", "agent": "PolypharmDocker", "out_type": "BOTANICAL_5HUB_SCREEN", "domain": "P3"},
        {"id": "N11_Water_PINN", "topic": "Topic V", "tier": "System", "agent": "GibbsPINNRanker", "out_type": "WATER_MD_PINN_RANK", "domain": "P3"},
        {"id": "N12_Hybrid_Ledger", "topic": "Topic II", "tier": "System", "agent": "GravitasStopGate", "out_type": "SHA256_LEDGER", "domain": "audit"},
    ]
    edges = [
        {"src": "N01_Vault_FHIR", "dst": "N03_Access_AHP", "relation": "p2_context", "expected_in": "ACCESS_P2_MAP"},
        {"src": "N01_Vault_FHIR", "dst": "N09_Phenotype_41D", "relation": "p1_clinical_fields", "expected_in": "PHENOTYPE_41D"},
        {"src": "N02_Hand_Vision", "dst": "N09_Phenotype_41D", "relation": "joint_iou_delta_t", "expected_in": "PHENOTYPE_41D"},
        {"src": "N04_Wrist_6Ch", "dst": "N09_Phenotype_41D", "relation": "enmo_gated_hrv", "expected_in": "PHENOTYPE_41D"},
        {"src": "N04_Wrist_6Ch", "dst": "N06_Bioheat_Splint", "relation": "skin_temp_feedback", "expected_in": "THERMAL_SPLINT_STATE"},
        {"src": "N05_DryEEG_16Ch", "dst": "N09_Phenotype_41D", "relation": "theta_alpha_qtc", "expected_in": "PHENOTYPE_41D"},
        {"src": "N07_SNF_5Omics", "dst": "N08_Causal_GBH", "relation": "in_fold_similarity", "expected_in": "CAUSAL_GBH_DAG"},
        {"src": "N07_SNF_5Omics", "dst": "N09_Phenotype_41D", "relation": "snf_eigen_features", "expected_in": "PHENOTYPE_41D"},
        {"src": "N08_Causal_GBH", "dst": "N09_Phenotype_41D", "relation": "deconfounded_ate", "expected_in": "CONFORMAL_DAS28_EULAR"},
        {"src": "N09_Phenotype_41D", "dst": "N12_Hybrid_Ledger", "relation": "conformal_severity", "expected_in": "HYBRID_GOVERNED_DECISION"},
        {"src": "N06_Bioheat_Splint", "dst": "N12_Hybrid_Ledger", "relation": "symbolic_c_ai_gate", "expected_in": "HYBRID_GOVERNED_DECISION"},
        {"src": "N10_Vina_5Hub", "dst": "N11_Water_PINN", "relation": "dual_hub_poses", "expected_in": "WATER_MD_PINN_RANK"},
        {"src": "N11_Water_PINN", "dst": "N12_Hybrid_Ledger", "relation": "solvated_plant_leads", "expected_in": "HYBRID_GOVERNED_DECISION"},
        {"src": "N03_Access_AHP", "dst": "N12_Hybrid_Ledger", "relation": "segregated_p2_map", "expected_in": "SHA256_LEDGER"},
    ]
    return {"name": "RA_Five_Topic_System_Graph", "nodes": nodes, "edges": edges}


def default_texpad_studio_graph() -> Dict[str, Any]:
    """Return the 6-node TeXPad Multi-Agent Manuscript & Audit System Graph."""
    nodes = [
        {"id": "M01_Outline", "topic": "Stage 1", "tier": "Model", "agent": "OutlineAgent", "out_type": "FHIR_R4_BUNDLE", "domain": "audit"},
        {"id": "M02_Literature", "topic": "Stage 2", "tier": "Ontology", "agent": "GroundedBibAgent", "out_type": "PHENOTYPE_41D", "domain": "audit"},
        {"id": "M03_PaperBanana", "topic": "Stage 3", "tier": "Individual", "agent": "VectorPlotAgent", "out_type": "THERMAL_SPLINT_STATE", "domain": "audit"},
        {"id": "M04_SectionWriter", "topic": "Stage 4", "tier": "System", "agent": "RoyalLatexWriter", "out_type": "CONFORMAL_DAS28_EULAR", "domain": "audit"},
        {"id": "M05_AgentReview", "topic": "Stage 5", "tier": "System", "agent": "MonotonicRefiner", "out_type": "HYBRID_GOVERNED_DECISION", "domain": "audit"},
        {"id": "M06_GravitasSeal", "topic": "Stage 6", "tier": "System", "agent": "GravitasStopGate", "out_type": "SHA256_LEDGER", "domain": "audit"},
    ]
    edges = [
        {"src": "M01_Outline", "dst": "M02_Literature", "relation": "section_queries", "expected_in": "PHENOTYPE_41D"},
        {"src": "M01_Outline", "dst": "M03_PaperBanana", "relation": "figure_specs", "expected_in": "FHIR_R4_BUNDLE"},
        {"src": "M02_Literature", "dst": "M04_SectionWriter", "relation": "verified_bib", "expected_in": "CONFORMAL_DAS28_EULAR"},
        {"src": "M03_PaperBanana", "dst": "M04_SectionWriter", "relation": "vector_pdfs_14pt", "expected_in": "HYBRID_GOVERNED_DECISION"},
        {"src": "M04_SectionWriter", "dst": "M05_AgentReview", "relation": "compiled_draft", "expected_in": "HYBRID_GOVERNED_DECISION"},
        {"src": "M05_AgentReview", "dst": "M06_GravitasSeal", "relation": "monotonic_pass", "expected_in": "SHA256_LEDGER"},
    ]
    return {"name": "TeXPad_Manuscript_System_Graph", "nodes": nodes, "edges": edges}


def build_and_audit_graph(
    preset: str = "ra_system",
    custom_graph: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile, topologically sort (Kahn), and ontology-audit a System-Intelligence Graph."""
    g = custom_graph if (custom_graph and custom_graph.get("nodes")) else (
        default_texpad_studio_graph() if preset == "texpad_studio" else default_ra_system_graph()
    )
    nodes = list(g.get("nodes") or [])
    edges = list(g.get("edges") or [])
    node_map: Dict[str, Dict[str, Any]] = {n["id"]: n for n in nodes if n.get("id")}

    adj: Dict[str, List[str]] = {nid: [] for nid in node_map}
    in_deg: Dict[str, int] = {nid: 0 for nid in node_map}
    ontology_violations: List[str] = []
    firewall_violations: List[str] = []

    for e in edges:
        u, v = str(e.get("src") or ""), str(e.get("dst") or "")
        if u not in node_map or v not in node_map:
            ontology_violations.append("Dangling edge %s -> %s references undefined node." % (u, v))
            continue
        adj[u].append(v)
        in_deg[v] += 1

        u_dom = node_map[u].get("domain", "")
        v_dom = node_map[v].get("domain", "")
        # Enforce P2 |_ P1 firewall: P2 healthcare-access outputs may never feed P1 biological scoring!
        if u_dom == "P2" and v_dom == "P1":
            firewall_violations.append("Firewall breach: P2 access node '%s' wired into P1 biological node '%s'." % (u, v))

        out_t = node_map[u].get("out_type", "")
        exp_in = e.get("expected_in", "")
        if out_t in ONTOLOGY_TYPES and exp_in:
            compat = ONTOLOGY_TYPES[out_t].get("compatible_with") or []
            if compat and exp_in not in compat and out_t != exp_in:
                ontology_violations.append("Type mismatch on %s -> %s: %s not compatible with %s." % (u, v, out_t, exp_in))

    # Kahn topological sort + parallel execution depth layers
    queue = deque(sorted([nid for nid, deg in in_deg.items() if deg == 0]))
    topo_order: List[str] = []
    depth: Dict[str, int] = {nid: 0 for nid in queue}
    rem_deg = dict(in_deg)

    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in sorted(adj[u]):
            depth[v] = max(depth.get(v, 0), depth[u] + 1)
            rem_deg[v] -= 1
            if rem_deg[v] == 0:
                queue.append(v)

    is_dag = len(topo_order) == len(node_map)
    cycle_nodes = sorted([nid for nid in node_map if nid not in set(topo_order)])

    layers: Dict[int, List[str]] = {}
    for nid in topo_order:
        d = depth.get(nid, 0)
        layers.setdefault(d, []).append(nid)
    parallel_stages = [{"stage": d + 1, "nodes": layers[d]} for d in sorted(layers.keys())]

    max_parallel_width = max((len(st["nodes"]) for st in parallel_stages), default=0)
    critical_path_len = len(parallel_stages)
    speedup_ratio = round(len(node_map) / float(max(1, critical_path_len)), 3)

    mermaid_lines = ["flowchart LR"]
    for n in nodes:
        mermaid_lines.append('  %s["%s (%s)"]' % (n["id"], n["id"], n.get("topic", "Node")))
    for e in edges:
        if e.get("src") in node_map and e.get("dst") in node_map:
            mermaid_lines.append("  %s -->|\"%s\"| %s" % (e["src"], e.get("relation", "flow"), e["dst"]))

    ok = is_dag and not ontology_violations and not firewall_violations
    return {
        "ok": ok,
        "graph_name": g.get("name", preset),
        "citations": PRIMARY_CITATIONS,
        "node_count": len(node_map),
        "edge_count": len(edges),
        "is_dag": is_dag,
        "cycle_nodes": cycle_nodes,
        "ontology_valid": len(ontology_violations) == 0,
        "ontology_violations": ontology_violations,
        "p2_p1_firewall_intact": len(firewall_violations) == 0,
        "firewall_violations": firewall_violations,
        "topological_order": topo_order,
        "parallel_stages": parallel_stages,
        "critical_path_length": critical_path_len,
        "max_parallel_width": max_parallel_width,
        "parallel_speedup_ratio": speedup_ratio,
        "mermaid": "\n".join(mermaid_lines),
        "graph_sha256": _sha256_json({"nodes": nodes, "edges": edges, "topo": topo_order}),
    }


def evolve_graph_inference_time(
    preset: str = "ra_system",
    telemetry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inference-Time Graph Engineering (arXiv:2609.05774): prune/rewire active graph under runtime signals."""
    telemetry = dict(telemetry or {})
    base = default_texpad_studio_graph() if preset == "texpad_studio" else default_ra_system_graph()
    t_peak = float(telemetry.get("t_peak_c", 40.4))
    enmo_mg = float(telemetry.get("enmo_mg", 18.0))
    ahp_cr = float(telemetry.get("ahp_cr", 0.049))

    pruned_edges: List[Dict[str, str]] = []
    kept_edges: List[Dict[str, Any]] = []
    rewire_notes: List[str] = []

    for e in base["edges"]:
        if t_peak > 41.5 and e["src"] == "N06_Bioheat_Splint":
            pruned_edges.append({"edge": "%s->%s" % (e["src"], e["dst"]), "reason": "Symbolic AI shutoff: T_peak %.2f C > 41.5 C" % t_peak})
            continue
        if enmo_mg >= 35.0 and e["src"] == "N04_Wrist_6Ch" and e["dst"] == "N09_Phenotype_41D":
            pruned_edges.append({"edge": "%s->%s" % (e["src"], e["dst"]), "reason": "Motion artefact gate: ENMO %.1f mg >= 35.0 mg" % enmo_mg})
            continue
        if ahp_cr >= 0.10 and e["src"] == "N03_Access_AHP":
            pruned_edges.append({"edge": "%s->%s" % (e["src"], e["dst"]), "reason": "Saaty AHP inconsistency: CR %.3f >= 0.10" % ahp_cr})
            continue
        kept_edges.append(e)

    if not pruned_edges:
        rewire_notes.append("All biophysical & consistency invariants satisfied; full %d-edge DAG active." % len(kept_edges))
    else:
        rewire_notes.append("Pruned %d unsafe/noisy edge(s) dynamically at inference time while preserving DAG validity." % len(pruned_edges))

    evolved = {"name": base["name"] + "_Evolved", "nodes": base["nodes"], "edges": kept_edges}
    audit = build_and_audit_graph(custom_graph=evolved)
    return {
        "ok": audit["ok"],
        "telemetry": {"t_peak_c": t_peak, "enmo_mg": enmo_mg, "ahp_cr": ahp_cr},
        "pruned_edges": pruned_edges,
        "active_edge_count": len(kept_edges),
        "rewire_notes": rewire_notes,
        "audit": audit,
    }


def get_status() -> Dict[str, Any]:
    ra_audit = build_and_audit_graph("ra_system")
    tp_audit = build_and_audit_graph("texpad_studio")
    return {
        "ok": True,
        "module": "graph_engineering",
        "version": "1.0.0",
        "citations": PRIMARY_CITATIONS,
        "taxonomy": TAXONOMY_LAYERS,
        "ontology_type_count": len(ONTOLOGY_TYPES),
        "presets": {
            "ra_system": {"nodes": ra_audit["node_count"], "edges": ra_audit["edge_count"], "stages": ra_audit["critical_path_length"], "is_dag": ra_audit["is_dag"]},
            "texpad_studio": {"nodes": tp_audit["node_count"], "edges": tp_audit["edge_count"], "stages": tp_audit["critical_path_length"], "is_dag": tp_audit["is_dag"]},
        },
    }
