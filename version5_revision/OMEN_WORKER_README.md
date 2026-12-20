# HP Omen Reverse-Order CUDA Worker (`v5-omen-worker`)

This branch coordinates **parallel, meet-in-the-middle OpenMM MD execution** for the *Journal of Molecular Modeling* V5 revision (`e7854994-cf82-45b3-8e51-e9bd5fa6b0fb`) across two machines with **zero overlap**:

- **MacBook Pro M4 (forward):** Runs `batch1 -> batch2 -> batch3` via `run_tierA_v5.py`.
- **HP Omen RTX CUDA (reverse):** Runs **back-to-front** via `run_omen_reverse_v5.py`:
  1. `batch4_recovery` (11 missing Nov 5 Google Drive stubs with exact original V4 seeds: `mbp_rep3/2`, `adk_rep3/2/1`, `dhfr_rep3/2`, `lysozyme_rep1`, `barnase_rep3/1`, `bpti_rep1`).
  2. `batch3` reversed (`ubiquitin_rep3..1`, `gb1_rep3..1`, `villin_rep3..1`).
  3. `batch2_tsweep` & `batch2` reversed (`gb1`/`chignolin` T-sweeps, `bba_rep3..1`, `trpcage_rep3..1`, `chignolin_rep3..1`).

## Physics Protocol (100% Identical Across Both Machines)
- **Force field:** `AMBER ff99SB-ILDN` (`amber99sbildn.xml`) — **never** `ff14SB`.
- **Explicit solvent (`TIP3P-FB`):** `tip3pfb.xml`, rhombic dodecahedron `>=1.2 nm` padding, `0.15 M` NaCl, PME `1.0 nm` cutoff, `HBonds`, `rigidWater=True`, `4.0 fs` timestep, `1.5 amu` HMR, `LangevinMiddleIntegrator` (`gamma = 1.0 ps^-1`), `min(500) -> 50 ps NVT -> 150 ps NPT (MCBarostat 1 bar) -> remove barostat -> NVT production`.
- **Implicit `GBn2` (only `barnase_rep3/1`, `bpti_rep1`):** `implicit/gbn2.xml`, `NoCutoff`, `HBonds`, `4.0 fs`, `1.5 amu` HMR, `10 ps NVT` equil.

## Live GitHub Coordination
- **NEVER commit or push `.npz`, `.xml`, or `.log` files** (gitignored).
- Only tiny JSON files in `version5_revision/manifests/runs/` and `version5_revision/coordination/` sync via `origin/v5-omen-worker`.
- Before each job, `run_omen_reverse_v5.py` pulls `origin/v5-omen-worker` and skips any job already claimed or completed by the Mac.

## Quick Commands (on HP Omen)
```bash
git clone -b v5-omen-worker https://github.com/Mehardeep-Singh-GG/discovering-reduced-dynamical-laws-md.git
cd discovering-reduced-dynamical-laws-md
python -c "import openmm; print(openmm.__version__, [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"
python version5_revision/sims/run_omen_reverse_v5.py --list
python version5_revision/sims/run_omen_reverse_v5.py --smoke --platform CUDA
python version5_revision/sims/run_omen_reverse_v5.py --platform CUDA
```

## Returning Completed Trajectories to Mac
Once done, copy the entire `version5_revision/trajectories/` folder from Omen onto the Mac at `/Users/mac/molecular dynamics/version5_revision/trajectories/` (merge, do not overwrite existing Mac files) via USB drive or local Wi-Fi share. Every single file path matches 1-to-1 and will be SHA-256 verified against `manifests/runs/*.json` before Phase 3 analysis runs.
