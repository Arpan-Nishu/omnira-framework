#!/usr/bin/env python3
"""Fast CI Smoke Test for OmniRA Framework.

Verifies:
  1. Python syntax (py_compile) across all .py modules including MD and CLI scripts.
  2. Valid nbformat 4 JSON and Python AST parse on all 3 Colab notebooks.
  3. Presence and non-emptiness of CITATION.cff, CI workflow, mmpbsa.in, and STL.
  4. Watertight binary STL manifold check (0 non-manifold edges).
  5. Objective 2 hardware bench serial audit logger --self-test.
"""
import ast
import collections
import json
import py_compile
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_notebooks() -> int:
    nb_dir = ROOT / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 3, f"Expected 3 notebooks in {nb_dir}, found {len(nbs)}"
    for nb in nbs:
        data = json.loads(nb.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"{nb.name}: invalid nbformat"
        code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2, f"{nb.name}: too few code cells"
        for idx, cell in enumerate(code_cells):
            src = cell.get("source", [])
            if isinstance(src, str):
                src = src.splitlines(keepends=True)
            cleaned = []
            for line in src:
                s = line.lstrip()
                if s.startswith(("!", "%")):
                    cleaned.append(line[: len(line) - len(s)] + "pass\n")
                else:
                    cleaned.append(line)
            ast.parse("".join(cleaned), filename=f"{nb.name}#cell{idx}")
    return len(nbs)


def main():
    py_files = sorted(p for p in ROOT.rglob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[OK] py_compile passed on {len(py_files)} Python files")

    required = [
        ROOT / "CITATION.cff",
        ROOT / ".github" / "workflows" / "ci.yml",
        ROOT / "recompute_all_from_raw.py",
        ROOT / "molecular_dynamics" / "run_md_pipeline.py",
        ROOT / "molecular_dynamics" / "gromacs_mmpbsa" / "mmpbsa.in",
        ROOT / "hardware_bench" / "dorsal_relief_wrist_orthosis_parametric.stl",
        ROOT / "gnn_ai_swarm" / "data" / "obj4_admet_1247.csv",
    ]
    for fp in required:
        assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty: {fp}"
    print(f"[OK] Verified {len(required)} required repository files")

    nb_count = check_notebooks()
    print(f"[OK] Validated {nb_count} Colab notebooks (nbformat 4 + AST)")

    stl_p = ROOT / "hardware_bench" / "dorsal_relief_wrist_orthosis_parametric.stl"
    with open(stl_p, "rb") as f:
        f.read(80)
        ntri = struct.unpack("<I", f.read(4))[0]
        edges = collections.Counter()
        for _ in range(ntri):
            data = struct.unpack("<12fH", f.read(50))
            vs = [tuple(round(c, 3) for c in data[3 + 3 * k : 6 + 3 * k]) for k in range(3)]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges[tuple(sorted((vs[a], vs[b])))] += 1
    bad_edges = sum(1 for c in edges.values() if c != 2)
    assert bad_edges == 0 and ntri > 1000
    print(f"[OK] Watertight STL verified ({ntri} triangles, 0 bad edges)")

    bench_py = ROOT / "hardware_bench" / "bench_serial_logger_and_audit.py"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, str(bench_py), "--self-test", "--out", td], check=True, stdout=subprocess.DEVNULL)
        rep = json.loads((Path(td) / "bench_verification_report.json").read_text())
        assert rep["all_passed"]
    print("[OK] Obj 2 bench serial audit self-test passed")


if __name__ == "__main__":
    main()
