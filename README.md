# OmniRA Framework (`IIT Guwahati PhD Research Software Suite`)

Open-source computational, hardware-bench, Graph Neural Network (`GraphPINN-GATv2` & Inductive `Patient-GAT`), Quantum-Behaved Particle Swarm / Grey Wolf Optimization (`QPSO-GWO`), and air-gapped reproducibility codebase for Rheumatoid Arthritis (`RA`) monitoring and multi-target phytochemical screening.

## Modules
- **`gnn_ai_swarm/`** — Native PyTorch `GraphPINN-GATv2` + INT8 quantization (`01_Molecular_GraphPINN_GATv2_Engine.py`), Inductive `Patient-GAT` + Split-Conformal (`02_Patient_SNF_GAT_Conformal_Engine.py`), `QPSO-GWO` Swarm Optimizer & 8-Agent Inference-Time DAG (`03_Ultra_Advanced_Swarm_and_GraphEng_Engine.py`), and `GSE45291` Differential Autoimmune `RA vs. SLE` validator (`05_Real_GSE45291_RA_vs_SLE_Differential_GAT.py`).
- **`hardware_bench/`** — `ESP32-C3` + `INA219` + `MAX30102` + `MPU6050` + `TMP117` + `INMP441` firmware (`esp32_c3_ra_bench_rig_full.ino`), `tinyml_model_int8.h`, ₹3,250 BOM CSV, watertight parametric wrist-orthosis binary STL (`dorsal_relief_wrist_orthosis_parametric.stl`), and serial verification logger (`bench_serial_logger_and_audit.py`).
- **`datasets_and_benchmarks/`** — Public `Class [A]` NCBI GEO downloader (`download_class_A_datasets_sha256.py`), multi-cohort GEO cross-validation (`run_real_geo_multi_cohort_validation.py`), and PhysioNet MIT-BIH 6-record ECG validator (`run_real_physionet_mitdb_validation.py`).
- **`tests/`** — Fast CI smoke verification (`python3 tests/run_ci_smoke_test.py`).

## Quick Verification
```bash
python3 tests/run_ci_smoke_test.py
```

## Evidentiary Scope
Public archival datasets (`[A]`), deterministic engineering/CAD derivations (`[C]`), and fixed-seed simulation benchmarks (`[S]`) are strictly separated from physical laboratory bench tests and prospective clinical trials (`[B]`).
