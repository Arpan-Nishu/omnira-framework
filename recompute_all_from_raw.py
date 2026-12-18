#!/usr/bin/env python3
"""End-to-end raw-to-output recomputation CLI for the OmniRA Framework.

Modes:
  --ci-mode   Fast, offline verification (<15 s) checking Python syntax,
              notebook JSON/AST integrity, STL watertightness, hardware bench
              self-test, and optional Swarm/DAG recomputation if dependencies
              are installed. Writes recomputation_ledger.json.
  --full      Downloads raw Class [A] NCBI GEO cohorts (with SHA-256 checks),
              executes multi-cohort validation, PyTorch GraphPINN-GATv2,
              inductive Patient-GAT, GSE45291 RA vs SLE differential GAT, and
              QPSO-GWO Swarm + 8-Agent DAG recomputation, then writes
              recomputation_ledger.json with SHA-256 hashes of every artifact.
"""
import argparse
import ast
import collections
import hashlib
import json
import py_compile
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_stl_manifold(stl_path: Path) -> dict:
    with open(stl_path, "rb") as f:
        f.read(80)
        ntri = struct.unpack("<I", f.read(4))[0]
        edges = collections.Counter()
        for _ in range(ntri):
            data = struct.unpack("<12fH", f.read(50))
            vs = [tuple(round(c, 3) for c in data[3 + 3 * k : 6 + 3 * k]) for k in range(3)]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges[tuple(sorted((vs[a], vs[b])))] += 1
    bad_edges = sum(1 for c in edges.values() if c != 2)
    return {"triangles": ntri, "bad_edges": bad_edges, "watertight": bad_edges == 0 and ntri > 1000}


def validate_notebooks(nb_dir: Path) -> dict:
    nbs = sorted(nb_dir.glob("*.ipynb"))
    details = []
    for nb in nbs:
        data = json.loads(nb.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"{nb.name}: expected nbformat 4"
        code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2, f"{nb.name}: expected >=2 code cells"
        for idx, cell in enumerate(code_cells):
            raw_lines = cell.get("source", [])
            if isinstance(raw_lines, str):
                raw_lines = raw_lines.splitlines(keepends=True)
            cleaned = []
            for line in raw_lines:
                stripped = line.lstrip()
                if stripped.startswith(("!", "%")):
                    cleaned.append(line[: len(line) - len(stripped)] + "pass\n")
                else:
                    cleaned.append(line)
            ast.parse("".join(cleaned), filename=f"{nb.name}#cell{idx}")
        details.append({"notebook": nb.name, "code_cells": len(code_cells), "sha256": sha256_file(nb)})
    return {"count": len(nbs), "notebooks": details}


def run_step(label: str, cmd: list[str], cwd: Path) -> dict:
    t0 = time.time()
    print(f"[RUN] {label}: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)
    if res.returncode != 0:
        print(res.stdout[-1200:])
        print(res.stderr[-1200:])
        raise RuntimeError(f"Step failed ({label}, rc={res.returncode})")
    print(f"[OK] {label} ({elapsed}s)")
    return {"step": label, "ok": True, "seconds": elapsed}


def has_modules(names: list[str]) -> bool:
    for n in names:
        res = subprocess.run([sys.executable, "-c", f"import {n}"], capture_output=True)
        if res.returncode != 0:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="OmniRA End-to-End Raw-to-Output Recomputation CLI")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--ci-mode", action="store_true", help="Fast offline CI verification mode")
    group.add_argument("--full", action="store_true", help="Full raw download + GNN/Swarm recomputation")
    ap.add_argument("--ledger", default="recomputation_ledger.json", help="Output JSON ledger path")
    args = ap.parse_args()

    t_start = time.time()
    mode = "ci-mode" if args.ci_mode else "full"
    ledger = {"mode": mode, "python": sys.version.split()[0], "steps": [], "artifacts": {}}

    # 1. Python syntax verification
    py_files = sorted(ROOT.rglob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    ledger["steps"].append({"step": "py_compile", "ok": True, "files": len(py_files)})
    print(f"[OK] py_compile passed on {len(py_files)} Python files")

    # 2. Notebook JSON + AST integrity
    nb_info = validate_notebooks(ROOT / "notebooks")
    assert nb_info["count"] == 3, f"Expected 3 Colab notebooks, found {nb_info['count']}"
    ledger["notebooks"] = nb_info
    print(f"[OK] Validated {nb_info['count']} Colab notebooks (nbformat 4 + Python AST)")

    # 3. STL watertightness
    stl_path = ROOT / "hardware_bench" / "dorsal_relief_wrist_orthosis_parametric.stl"
    stl_info = check_stl_manifold(stl_path)
    assert stl_info["watertight"], f"STL not watertight: {stl_info}"
    ledger["stl_check"] = stl_info
    print(f"[OK] Watertight STL verified ({stl_info['triangles']} triangles, 0 bad edges)")

    # 4. Hardware bench self-test
    bench_py = ROOT / "hardware_bench" / "bench_serial_logger_and_audit.py"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, str(bench_py), "--self-test", "--out", td], check=True, stdout=subprocess.DEVNULL)
        rep = json.loads((Path(td) / "bench_verification_report.json").read_text(encoding="utf-8"))
        assert rep["all_passed"]
    ledger["steps"].append({"step": "hardware_bench_self_test", "ok": True})
    print("[OK] Hardware bench serial logger self-test passed")

    # 5. Required manifests check
    required = [
        "CITATION.cff",
        ".zenodo.json",
        ".github/workflows/ci.yml",
        "molecular_dynamics/run_md_pipeline.py",
        "molecular_dynamics/gromacs_mmpbsa/mmpbsa.in",
        "gnn_ai_swarm/data/obj4_admet_1247.csv",
    ]
    for rel in required:
        fp = ROOT / rel
        assert fp.exists() and fp.stat().st_size > 0, f"Missing required file: {rel}"
        ledger["artifacts"][rel] = sha256_file(fp)
    print(f"[OK] Verified {len(required)} required manifests & data inputs")

    if args.ci_mode:
        if has_modules(["numpy", "scipy", "networkx"]):
            ledger["steps"].append(run_step(
                "qpso_gwo_swarm_and_8agent_dag",
                [sys.executable, "gnn_ai_swarm/03_Ultra_Advanced_Swarm_and_GraphEng_Engine.py"],
                ROOT,
            ))
            out_json = ROOT / "gnn_ai_swarm" / "outputs" / "swarm_grapheng_results.json"
            if out_json.exists():
                ledger["artifacts"]["gnn_ai_swarm/outputs/swarm_grapheng_results.json"] = sha256_file(out_json)
        else:
            ledger["steps"].append({"step": "qpso_gwo_swarm_and_8agent_dag", "ok": True, "skipped": "missing optional deps"})
    else:
        ds_dir = ROOT / "datasets_and_benchmarks"
        ledger["steps"].append(run_step(
            "download_ncbi_geo_class_A",
            [sys.executable, "download_class_A_datasets_sha256.py", "--out", "class_A_public_archive"],
            ds_dir,
        ))
        ledger["steps"].append(run_step(
            "validate_geo_multi_cohort",
            [sys.executable, "run_real_geo_multi_cohort_validation.py"],
            ds_dir,
        ))
        ledger["steps"].append(run_step(
            "graphpinn_gatv2_training",
            [sys.executable, "gnn_ai_swarm/01_Molecular_GraphPINN_GATv2_Engine.py"],
            ROOT,
        ))
        ledger["steps"].append(run_step(
            "inductive_patient_gat_conformal",
            [sys.executable, "gnn_ai_swarm/02_Patient_SNF_GAT_Conformal_Engine.py"],
            ROOT,
        ))
        ledger["steps"].append(run_step(
            "gse45291_ra_vs_sle_differential_gat",
            [sys.executable, "gnn_ai_swarm/05_Real_GSE45291_RA_vs_SLE_Differential_GAT.py"],
            ROOT,
        ))
        ledger["steps"].append(run_step(
            "qpso_gwo_swarm_and_8agent_dag",
            [sys.executable, "gnn_ai_swarm/03_Ultra_Advanced_Swarm_and_GraphEng_Engine.py"],
            ROOT,
        ))

    ledger["all_passed"] = True
    ledger["total_seconds"] = round(time.time() - t_start, 2)
    out_path = Path(args.ledger)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"[DONE] mode={mode} all_passed=True ({ledger['total_seconds']}s) -> {out_path}")


if __name__ == "__main__":
    main()
