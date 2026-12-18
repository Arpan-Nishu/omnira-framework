# Seven-Hub Explicit-Water Molecular Dynamics & MM-PBSA Suite

This directory provides reproducible configuration and orchestration scripts for explicit-water molecular dynamics (MD) simulations and Molecular Mechanics Poisson-Boltzmann Surface Area (MM-PBSA) binding free-energy calculations across seven Rheumatoid Arthritis (RA) protein target hubs.

## Target Complexes

| Hub | RCSB Protein Data Bank ID | Representative Phytochemical |
|---|---|---|
| Tumor Necrosis Factor alpha (TNF-alpha) | `2AZ5` | Curcumin |
| Interleukin-6 (IL-6) | `1ALU` | Quercetin |
| Janus Kinase 1 (JAK1) | `3EYG` | Curcumin |
| Signal Transducer and Activator of Transcription 3 (STAT3) | `6NJS` | Withaferin A |
| Nuclear Factor kappa-B (NF-kappaB) | `1SVC` | Baicalin |
| Cyclooxygenase-2 (COX-2) | `5KIR` | 6-Gingerol |
| 5-Lipoxygenase (5-LOX) | `3V99` | Acetyl-11-keto-beta-boswellic acid (AKBA) |

## Included Workflows

1. **Automated OpenMM Graphics Processing Unit (GPU) Pipeline (`run_md_pipeline.py`)**
   - Force fields: AMBER `ff14SB` for protein chains, OpenFF `2.1.0` (Sage) for ligands, and explicit TIP3P water with `0.15 M` NaCl.
   - Chain-safe selection keeps the primary amino-acid chain and co-crystal ligand on the same chain (avoiding DNA or dimer-offset issues).
   - Resumable checkpointing attaches `MonteCarloBarostat` before `loadCheckpoint()` for uninterrupted `100.0 ns` runs.
   - Single-hub execution: `RA_MD_PRODUCTION_NS=100.0 python3 molecular_dynamics/run_md_pipeline.py --hub JAK1`
   - Array execution via `SLURM_ARRAY_TASK_ID` (`0` to `6`) matches the seven hubs in `HUB_ORDER`.

2. **GROMACS and `gmx_MMPBSA` Parameter Suite (`gromacs_mmpbsa/`)**
   - `minim.mdp`: energy minimization.
   - `nvt.mdp`: constant volume and temperature (NVT) equilibration.
   - `npt.mdp`: constant pressure and temperature (NPT) equilibration.
   - `md_100ns.mdp`: `100 ns` production trajectory parameters.
   - `mmpbsa.in`: `gmx_MMPBSA` input analyzing the final `20%` equilibrium window (`frames 8001–10000`, stride `20`, ionic strength `0.15 M`).

## Evidentiary Status

Docking poses and deterministic MD setup are computational (`Class [C]`). Full `100 ns` explicit-water production trajectories across all seven hubs are ready for execution on Google Colab GPU (see `notebooks/03_7Hub_100ns_OpenMM_GROMACS_MMPBSA_Colab_GPU.ipynb`) or high-performance computing clusters (`PARAM-Ishan`, `Class [B]` until production trajectories complete).
