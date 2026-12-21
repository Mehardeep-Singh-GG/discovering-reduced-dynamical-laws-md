# Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenMM 8.4/8.6](https://img.shields.io/badge/MD_Engine-OpenMM_8.4%2F8.6-2E8B57.svg)](https://openmm.org/)
[![Release](https://img.shields.io/badge/JMM_Revision-jmm--revision--v2.0-002F6C.svg)](manuscripts/JMM_REVISION_V7/MANUSCRIPT_JMM_V7.pdf)
[![Unique Sampling](https://img.shields.io/badge/Sampling-1.425_%CE%BCs_Unique_(655_ns_Explicit)-2E8B57.svg)](manuscripts/JMM_REVISION_V7/SI_APPENDIX_JMM_V7.pdf)
[![Manuscript PDF](https://img.shields.io/badge/Manuscript-9_pp-C53030.svg)](manuscripts/JMM_REVISION_V7/MANUSCRIPT_JMM_V7.pdf)
[![ESM PDF](https://img.shields.io/badge/ESM_Appendix-32_pp-4A5568.svg)](manuscripts/JMM_REVISION_V7/SI_APPENDIX_JMM_V7.pdf)

**Authors:** Mehardeep Singh<sup>a,\*</sup> (`mehardeep.sim@gmail.com`) and Gurarpit Singh<sup>b</sup> (`gurarpit.sml@gmail.com`)  
<sup>a</sup>*Sri Chaitanya Educational Institutions, Chandigarh, India* · <sup>b</sup>*Vivekananda Institute of Professional Studies (VIPS), Guru Gobind Singh Indraprastha University (GGSIPU), Delhi, India*  
**Journal:** *Journal of Molecular Modeling* (Springer Nature), Submission ID `e7854994-cf82-45b3-8e51-e9bd5fa6b0fb` (Revision `v.2.0`, Release `jmm-revision-v2.0`)

---

<p align="center">
  <img src="manuscripts/JMM_REVISION_V7/Fig3.png" alt="Sparse DAG contact-graph Cholesky scaling, held-out Gaussian predictive log-likelihood, measured tracemalloc peak traced Python heap, stored CSR factor size, and runtime" width="100%"/>
</p>

> **Figure 3 (Revised Manuscript, v.2.0):** Exact **sparse Directed Acyclic Contact-Graph (DAG) Cholesky precision estimator** (`λ = 10⁻⁴`, block `φ`-then-`ψ` coordinate ordering, strictly predecessor parents, zero dense `d × d` allocation, frozen training mean) across all 10 explicit-solvent proteins (`d = 18 → 738`). **(c)** Wins **all three largest enzymes** (`DHFR`, `AdK`, `MBP`; `20/20` temporal blocks at every lag `1–100 ps` and `3/3` leave-one-replica-out folds). **(d)** Measured `tracemalloc` peak traced Python heap during fitting (`5.47 MiB` vs `60.47 MiB` dense, `116.79 MiB` LW on MBP; graph construction & post-fit dense OU diagnostics occur outside that call), stored CSR factor+`σ²` footprint (`79.1 KiB` vs `4,255.0 KiB`, `53.8×`; `84.9 KiB` incl. frozen mean vs `4,260.8 KiB`, `50.2×`), and wall-clock runtime (`0.207 s` vs `9.40 s` Graphical LASSO).

---

## Notice on Revision `v.2.0` (`jmm-revision-v2.0`)

This release accompanies the revised *Journal of Molecular Modeling* submission (`v.2.0`) and **supersedes the original `v.1.0` submission**. It implements the exact **Theorem S2 sparse Directed Acyclic Contact-Graph Cholesky precision estimator** (`version7_revision/analysis/v7_01_true_dag_cholesky_benchmark.py`) in **block `φ`-then-`ψ` coordinate ordering** (`np.concatenate([phi, psi], axis=1)`) with zero dense `d × d` covariance/precision allocation, exact `O(d)` factor log-determinant, real measured `tracemalloc` peak traced Python heap during fitting, binary `KiB`/`MiB` reporting, and frozen-training-mean predictive log-likelihood. Secondary dynamical correlation results (`Fig. 7b`, `SI Table S10`) and the auxiliary M5 multi-method benchmark (`Table 2`, `Fig. 8b–c`, `SI Table S12`) use a symmetrized nodewise contact-gated neighborhood-regression operator (`λ = 0.05`) and are attributed explicitly.

Claims from the original `v.1.0` submission that have been **withdrawn**:
- Previous mismatched BMRB entries (including `BMRB 6457` and the mislabeled GB1/GB3 reference) are replaced by four official, SHA-256-verified BMRB JSON depositions (`6470`, `18116` at ambient `1 bar, 273 K`, `18304`, `26619`).
- Earlier preliminary thermal-scaling summary exponents (`1.00 / 1.28 / 1.57`) and original Langevin friction-sweep claims are withdrawn and replaced by explicit `TIP3P-FB` `280–340 K` sweeps (`n = 130` dihedrals, 3 systems; exploratory sensitivity in `SI Table S6b`).
- Earlier `"71.6% catalytic-loop recovery"` and holo-allostery framing are withdrawn; DHFR `1RX2` is **apo** (`PDBFixer` stripped folate and NADP⁺).
- Earlier `"universal reduction laws"`, `"GENERIC"` rebranding, and `"zero entropy production"` discovery claims are retired (`Ṡ_irr ≡ 0` holds **by construction** for every reversible linear OU, reversible MSM, TICA OU, and 1D Smoluchowski model).

---

## Exact Unique Sampling Accounting (`1,425.0 ns` = `1.425 µs`)

All simulations used a single protein force field (**`AMBER ff99SB-ILDN`**) in OpenMM `8.4/8.6` (`8.6.1` for newly executed runs) with zero discarded production frames after equilibration (`SI Table S1c`):

| Component | Systems / Runs | Solvent Model | Duration (ns) | Notes |
|---|---|---|---:|---|
| Reference cohort (`Table S1a`, implicit) | 11 systems (`d = 2–218`) | `GBn2` / `OBC2` | **770.0** | `755.0 ns` `GBn2` + `15.0 ns` `OBC2` |
| Reference cohort (`Table S1a`, explicit enzymes) | 4 enzymes (`12` runs: `4 × 3 × 10 ns`) | `TIP3P-FB` PME | **120.0** | Lysozyme, DHFR, AdK, MBP (apo) |
| *Table S1a subtotal* | *15 systems* | *Mixed reference* | ***890.0*** | *Excludes 2 tiny `0.004 ns` pilot stubs* |
| New explicit atlas (`Table S1b`) | `21` runs (`7 × 3 × 20 ns`) | `TIP3P-FB` PME | **420.0** | `ala1` through `ubiquitin` (`d = 2–150`) |
| Combined HMR+timestep controls (`Table S1b`) | `4` runs (`2 × 2 × 10 ns`, `0.2 ps`) | `TIP3P-FB` PME | **40.0** | Chignolin & GB1 (`4 fs/1.5 amu` vs `2 fs/1.008 amu`) |
| Explicit temperature sweeps (`Table S1b`) | `9` runs (`280, 320, 340 K`) | `TIP3P-FB` PME | **75.0** | Reuses `300 K` Replica 1 |
| **Unique Explicit `TIP3P-FB` Total** | **`46` unique explicit runs** | **`TIP3P-FB` PME** | **655.0** | `12 + 21 + 4 + 9 = 46` runs (`655.0 ns`) |
| **Unique Implicit `GBn2`/`OBC2` Total** | **11 implicit systems** | **`GBn2` / `OBC2`** | **770.0** | Reference cohort only |
| **GRAND TOTAL UNIQUE COMBINED** | **15 systems** | **Explicit + Implicit** | **1,425.0 (1.425 µs)** | Exact-seed recoveries (`110.0 ns`) **not double-counted** |

---

## Core Empirical Results Summary

1. **Exact Sparse DAG Contact-Graph Cholesky (`λ = 10⁻⁴`, frozen training mean):**
   - **MBP (`d = 738`, `τ = 1 ps`):** **`+0.31375`** vs `DAG Band` (`+0.31205`, `+0.00170`, `20/20` blocks, `3/3` folds), `Dense (10⁻⁴)` (`+0.29912`, `+0.01463`, `20/20`, `3/3`), `Ledoit–Wolf` (`+0.28522`, `+0.02853`, `20/20`, `3/3`), `Graphical LASSO` (`+0.29621`, `+0.01754`, `20/20`, `τ = 1 ps` only), and `SymNbhd (0.05)` (`+0.30093`, `+0.01282`, `20/20`, `3/3`).
   - **AdK (`d = 426`, `τ = 1 ps`):** **`+0.31552`** — beats all 5 baselines (`20/20` blocks at all 5 lags `1–100 ps`, `3/3` folds).
   - **DHFR (`d = 316`, `τ = 1 ps`):** **`+0.28320`** — beats all 5 baselines (`20/20` blocks at all 5 lags `1–100 ps`, `3/3` folds).
   - **Real Memory, Storage & Runtime on MBP (`d = 738`):** `tracemalloc` peak traced Python heap during fit **`5.47 MiB`** (`5,600.9 KiB`, **`11.1×` lower than dense `60.47 MiB`**, **`21.4×` lower than LW `116.79 MiB`**; graph construction & post-fit dense OU diagnostics occur outside that call), stored CSR factor+`σ²` **`79.1 KiB`** (**`53.8×` smaller** than `4,255.0 KiB`; complete predictive model incl. `5.8 KiB` frozen mean: **`84.9 KiB`** vs `4,260.8 KiB`, **`50.2×`**), and runtime **`0.207 s`** (**`45.3×` faster than GL `9.40 s`**, faster than LW `0.226 s`; BLAS dense inversion remains faster at `0.028 s`).
   - **Ablations & Ordering Sensitivity:** Beats symmetrized nodewise neighborhood regression (`λ = 0.05`) in `20/20` blocks on `10/10` proteins, and higher-shrinkage `DAG (0.05)` in `20/20` blocks on `9/10` proteins (`17/20` on Villin, `Δ = +0.00237, p = 0.001`). Block `φ`-then-`ψ` ordering edges interleaved ordering on DHFR (`+0.00202`), AdK (`+0.00308`), and MBP (`+0.00295`).
   - **Sparsity distinction on MBP:** CSR factor `L` is **`98.9%`** sparse (`6,012` nnz), formed precision `Ω̂` is **`95.6%`** sparse (`23,888` nnz), and marginal correlation `S₀.₀₅` is **`99.3%`** sparse.
   - **Implied covariance relative Frobenius error vs `S_te`:** beats Dense & LW on all 4 explicit enzymes (`MBP: 0.3060 vs 0.3539/0.3470`).
   - **Centering sensitivity:** `|frozen_train_mean − test_centered| ≤ 8.1 × 10⁻⁵ nats/d` across all 10 proteins.
2. **Matched-Window Explicit Scaling (`3 × 10 ns` & `3 × 20 ns`):** `r₉₀^cont ~ d^0.918`, `PR ~ d^0.406`; matched `3 × 10 ns` windows give `d^0.917 / d^0.415` (`first_10ns`) and `d^0.934 / d^0.421` (`second_10ns`); linear extrapolation MAPE `5.2% / 11.85%` vs power `21.7% / 34.6%` (excl. dialanine).
3. **Combined HMR Control, Bounded-Well Decay & Continuous-Time FDT OU:** Combined `4 fs + 1.5 amu HMR` vs `2 fs + 1.008 amu` shifts mean mobility `≤ 2.1%` (`0.2–10 ps`; within `±5.2%` to `400 ps`); explicit `D(1)/D(400) = 37.2×–255.5×`; exact DAG FDT OU exhibits `22–27%` trace attenuation at `1 ps` and over-spreading at `5–100 ps` (`1.12–1.93`), matching dense FDT OU (`1.12–1.90`).
4. **Deposited BMRB `¹⁵N S²`, Zero-Shot LOPO & Exploratory Apo Hinges:** `BMRB 6470, 18116 (1 bar, 273 K), 18304, 26619`; explicit LOPO `r_s = 0.650` (mean) / `0.597` (pooled); exploratory paired 5-residue block-bootstrap hinge `ΔAUROC` (`SI Table S9b`); secondary distal correlation analysis (`Fig. 7b`, `SI Table S10`) uses a symmetrized nodewise contact-gated neighborhood-regression operator (`λ = 0.05`).

---

## Reproducibility, Verification & Raw Trajectory Access

```bash
python3 verify_reproducibility.py
```

An automated syntax check across all **12 analysis scripts** recorded in `SI Table S13` checks for multi-element literal numeric arrays (`length ≥ 4`) and flagged **0 arrays**; by design, this check does not by itself rule out scalar constants or shorter literals.

**External Raw Trajectory Access for Reviewers:** Because the raw atomistic trajectories (`*.npz` / `*.dcd`, several GB) exceed GitHub repository limits, they are stored in persistent checksum-verified cloud storage. All SHA-256 checksums are published in `version5_revision/manifests/` and `SI Table S1b`. Reviewers and editors can obtain direct read-only access to the complete raw trajectory archive upon request to the corresponding author (`mehardeep.sim@gmail.com`, referencing Submission ID `e7854994-cf82-45b3-8e51-e9bd5fa6b0fb`).

---

## Acknowledgments

We sincerely thank **Lavanaya Sharma**, **Mrs. Amarjeet Kaur**, **Surinder Kaur**, **Mr. Gurarpit Singh**, **Mr. Pritpal Singh**, and **Paramjeet Singh** for their constant encouragement, support, and assistance throughout this research.

---

## Citation & License

Released under the [MIT License](LICENSE).
> Singh M, Singh G (2026) *Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent.* Journal of Molecular Modeling (Submission ID `e7854994-cf82-45b3-8e51-e9bd5fa6b0fb`, revision `v.2.0`, release `jmm-revision-v2.0`).
