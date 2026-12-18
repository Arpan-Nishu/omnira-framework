#!/usr/bin/env python3
"""Fast CI Smoke Test for OmniRA Framework (syntax + STL manifold + Obj 2 bench self-test)."""
import collections
import json
import py_compile
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    py_files = sorted(p for p in ROOT.rglob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[OK] py_compile passed on {len(py_files)} Python files")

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
