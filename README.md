# OmniRA Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-1B365D.svg)](LICENSE)
[![OmniRA CI](https://github.com/Arpan-Nishu/omnira-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Arpan-Nishu/omnira-framework/actions/workflows/ci.yml)
[![Colab: Real Human GEO + MIT-BIH](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arpan-Nishu/omnira-framework/blob/main/notebooks/01_Real_Human_GEO_and_MITBIH_PatientGAT_Colab.ipynb)
[![Colab: GraphPINN + Swarm](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arpan-Nishu/omnira-framework/blob/main/notebooks/02_Molecular_GraphPINN_GATv2_and_QPSO_GWO_Swarm_Colab.ipynb)
[![Colab: 7-Hub MD + MM-PBSA](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arpan-Nishu/omnira-framework/blob/main/notebooks/03_7Hub_100ns_OpenMM_GROMACS_MMPBSA_Colab_GPU.ipynb)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo%20DOI-pending%20first%20tagged%20release-475569.svg)](.zenodo.json)

Open-source computational, wearable hardware-bench, Graph Neural Network (GNN), multi-objective swarm optimization, and explicit-water Molecular Dynamics (MD) codebase for Rheumatoid Arthritis (RA) detection, multi-cohort autoimmune validation, and multi-target phytochemical screening. Developed at the Department of Biosciences and Bioengineering, Indian Institute of Technology (IIT) Guwahati.

## One-Command Reproducibility From Raw Inputs

Run the fast offline Continuous Integration (CI) verification check (syntax, notebook integrity, watertight stereolithography (STL) geometry, hardware bench self-test, and optional swarm/graph check):

```bash
python3 tests/run_ci_smoke_test.py
python3 recompute_all_from_raw.py --ci-mode
```

Recompute the full pipeline directly from raw public archives (`NCBI Gene Expression Omnibus (GEO)` + `PyTorch` Graph Neural Networks + `QPSO-GWO` swarm optimizer) and generate a SHA-256 provenance ledger (`recomputation_ledger.json`):

```bash
python3 recompute_all_from_raw.py --full
```

## Google Colab One-Click Notebooks

| Notebook | Purpose | Compute |
|---|---|---|
| [`01_Real_Human_GEO_and_MITBIH_PatientGAT_Colab.ipynb`](notebooks/01_Real_Human_GEO_and_MITBIH_PatientGAT_Colab.ipynb) | Download raw NCBI GEO cohorts (`1,146` human samples) with SHA-256 verification, validate PhysioNet MIT-BIH records (`12,502` annotated heartbeats), and run inductive `Patient-GAT` with Split-Conformal prediction | CPU / GPU |
| [`02_Molecular_GraphPINN_GATv2_and_QPSO_GWO_Swarm_Colab.ipynb`](notebooks/02_Molecular_GraphPINN_GATv2_and_QPSO_GWO_Swarm_Colab.ipynb) | Train `GraphPINN-GATv2` on `1,247` metabolites with strict Murcko-scaffold disjoint splits (`0` shared scaffolds), apply 8-bit integer (`INT8`) quantization, and execute `QPSO-GWO` swarm optimization plus the 8-agent directed acyclic graph (DAG) | CPU / GPU |
| [`03_7Hub_100ns_OpenMM_GROMACS_MMPBSA_Colab_GPU.ipynb`](notebooks/03_7Hub_100ns_OpenMM_GROMACS_MMPBSA_Colab_GPU.ipynb) | Run automated OpenMM (`AMBER ff14SB` + `OpenFF 2.1.0` + explicit TIP3P water) and GROMACS / `gmx_MMPBSA` workflows across all 7 RA target hubs (`0.1 ns` smoke test or `100.0 ns` production) | T4 / A100 GPU |

## Seven-Hub Explicit-Water Molecular Dynamics & `gmx_MMPBSA`

The `molecular_dynamics/` directory ships:
- **`run_md_pipeline.py`** — Chain-safe, checkpoint-resumable OpenMM GPU pipeline across Tumor Necrosis Factor alpha (`TNF-alpha`, `2AZ5`), Interleukin-6 (`IL-6`, `1ALU`), Janus Kinase 1 (`JAK1`, `3EYG`), Signal Transducer and Activator of Transcription 3 (`STAT3`, `6NJS`), Nuclear Factor kappa-B (`NF-kappaB`, `1SVC`), Cyclooxygenase-2 (`COX-2`, `5KIR`), and 5-Lipoxygenase (`5-LOX`, `3V99`).
- **`gromacs_mmpbsa/`** — Energy minimization (`minim.mdp`), constant volume/temperature equilibration (`nvt.mdp`), constant pressure/temperature equilibration (`npt.mdp`), `100 ns` production (`md_100ns.mdp`), and `gmx_MMPBSA` equilibrium-window binding free-energy input (`mmpbsa.in`).

## Verified Benchmarks & Evidentiary Boundaries

| Component | Key Verified Metric | Evidence Class |
|---|---|---|
| Real human NCBI GEO (`GSE93272`, `GSE55235`, `GSE55457`, `GSE77298`, `GSE45291`) | `1,146` human samples; within-cohort `Patient-GAT` AUROC `0.9375–1.0000`; **Synovial LOCO rank-harmonized mean `0.9723`** (`+0.0264` vs raw); honest whole-blood `GPL570↔GPL13158` transfer `0.4684` raw / `0.5327` rank | `[A]` Public human archive |
| Real human PhysioNet MIT-BIH Arrhythmia Database (`100, 101, 106, 108, 119, 200`) | `12,502` annotated heartbeats; `+0.356` beats per minute bias, `0.700` beats per minute mean absolute error, `0.9973` leave-one-record-out AUROC | `[A]` Public human archive |
| Molecular `GraphPINN-GATv2` (`1,247` phytochemical metabolites) | Unseen Murcko-scaffold test (`579` molecules, `0` shared scaffolds): 32-bit floating point `R² = 0.9411` (`RMSE = 0.2240` `pIC50`), 8-bit integer `R² = 0.9413` (`RMSE = 0.2236` `pIC50`, `3.721x` compression, `0.0%` thermodynamic violations) | `[C]` Deterministic computation |
| Hybrid `QPSO-GWO` Swarm + 8-Agent DAG | `146` Pareto-optimal hardware configs (`3.95 mW`, `318.47 h`, `0.085%` LoRaWAN, `0.8837` sensitivity, `0` violations); `4/4` fault pruning, `0` `P2 -> P1` causal leaks | `[S]` Fixed-seed simulation (`seed = 2026`) |
| Parametric wrist orthosis & `ESP32-C3` bench rig | Watertight binary STL (`10,976` triangles, `0` bad edges, `84.93 g` PLA), firmware, and `₹3,250` bill of materials | `[C]` CAD / firmware |
| Full `100 ns` 7-hub MD trajectories, wet-lab assays, physical bench wear-tests, and prospective clinical trials | Scripts and protocols prepared; empirical execution pending | `[B]` Pending execution |

## Repository Structure

- `gnn_ai_swarm/` — `GraphPINN-GATv2`, inductive `Patient-GAT`, `GSE45291` differential autoimmune validator, `QPSO-GWO` swarm optimizer, 8-agent DAG, and `data/obj4_admet_1247.csv`.
- `datasets_and_benchmarks/` — SHA-256 verified NCBI GEO downloader, multi-cohort cross-validation, and PhysioNet MIT-BIH validator.
- `molecular_dynamics/` — 7-hub OpenMM GPU pipeline and GROMACS/`gmx_MMPBSA` parameter suite.
- `notebooks/` — Three Google Colab notebooks covering real human cohorts, GNN/swarm modeling, and 7-hub MD/MM-PBSA.
- `hardware_bench/` — `ESP32-C3` firmware, `tinyml_model_int8.h`, bill of materials, watertight STL, and serial verification logger.
- `tests/` — Fast CI smoke verification suite.
- `CITATION.cff` & `.zenodo.json` — Standard citation and Zenodo archival metadata.

## Citation & License

Released under the MIT License (`LICENSE`). Cite using GitHub's native citation widget backed by [`CITATION.cff`](CITATION.cff). A permanent Zenodo Digital Object Identifier (DOI) will be minted upon the first tagged public GitHub release (`v1.0.0`).
