# Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![OpenMM 8.4/8.6](https://img.shields.io/badge/MD_Engine-OpenMM_8.4%2F8.6-2E8B57.svg)](https://openmm.org/)
[![Release](https://img.shields.io/badge/JMM_Revision-v6.0--jmm--revision-002F6C.svg)](manuscripts/JMM_REVISION_V6/MANUSCRIPT_JMM_V6.pdf)
[![Unique Sampling](https://img.shields.io/badge/Sampling-1.425_%CE%BCs_Unique_(655_ns_Explicit)-2E8B57.svg)](manuscripts/JMM_REVISION_V6/SI_APPENDIX_JMM_V6.pdf)
[![Manuscript PDF](https://img.shields.io/badge/Manuscript-JMM_V6_(8_pp)-C53030.svg)](manuscripts/JMM_REVISION_V6/MANUSCRIPT_JMM_V6.pdf)
[![ESM PDF](https://img.shields.io/badge/ESM_Appendix-31_pp-4A5568.svg)](manuscripts/JMM_REVISION_V6/SI_APPENDIX_JMM_V6.pdf)

**Authors:** Mehardeep Singh<sup>a,\*</sup> (`mehardeep.sim@gmail.com`) and Gurarpit Singh<sup>b</sup> (`gurarpit.sml@gmail.com`)  
<sup>a</sup>*Sri Chaitanya Educational Institutions, Chandigarh, India* · <sup>b</sup>*Vivekananda Institute of Professional Studies (VIPS), Guru Gobind Singh Indraprastha University (GGSIPU), Delhi, India*  
**Journal:** *Journal of Molecular Modeling* (Springer Nature), Submission ID `e7854994-cf82-45b3-8e51-e9bd5fa6b0fb` (v.2.0, Release `v6.0-jmm-revision`)

---

<p align="center">
  <img src="manuscripts/JMM_REVISION_V6/Fig1.png" alt="Three-dimensional representations of explicit-solvent Ubiquitin, apo E. coli DHFR, and apo Maltose-Binding Protein contact topologies" width="100%"/>
</p>

> **Figure 1 (Main Manuscript V6):** **(a)** Human Ubiquitin (`1UBQ`, `d = 150`, explicit `TIP3P-FB` `3 × 20 ns`): sparse 3D Cα contact chords (`r_c = 0.65 nm`, `k_eff = 5.72`) and solution NMR Lipari–Szabo `S²` comparison against official `BMRB 6470` (`r_s = +0.597`, `r = +0.746`). **(b)** Apo *E. coli* DHFR (`1RX2`, `d = 316`, `20,837` atoms, explicit `TIP3P-FB` `3 × 10 ns`, folate/NADP⁺ removed by `PDBFixer`). **(c)** Apo Maltose-Binding Protein (`1OMP` open → `1ANF` closed reference, `d = 738`, `49,215` atoms, explicit `TIP3P-FB` `3 × 10 ns`) showing exploratory apo toroidal hinge scores (`AUROC = 0.665` xtal strain, `0.683` DynDom).

---

## Notice on Revision `v6.0-jmm-revision` (Superseding Earlier Versions)

This release (`v6.0-jmm-revision`) completely supersedes the initial submission (`v1.0` / `V4`). Every figure, table, and reported statistic in the revised manuscript (`MANUSCRIPT_JMM_V6.pdf`), 31-page Electronic Supplementary Material (`SI_APPENDIX_JMM_V6.pdf`), and point-by-point response (`RESPONSE_TO_REVIEWERS_JMM_V6.pdf`) is generated **programmatically from verified JSON analysis outputs** with zero hardcoded empirical numbers (verified by automated AST scan: `9/9` scripts clean).

The following earlier `v1.0` claims have been **explicitly withdrawn or replaced**:
- Previous BMRB order-parameter entries (including `BMRB 6457` and the mislabeled GB1/GB3 entry) were purged and replaced by four official, SHA-256-verified BMRB JSON depositions (`6470`, `18116`, `18304`, `26619`) with exact sequence matching and full experimental condition metadata (including `BMRB 18116` `order_parameter_list_1` at ambient `1 bar, 273 K`).
- Previous implicit-only/hardcoded thermal summary exponents (`1.00 / 1.28 / 1.57`) and original Langevin friction-sweep claims were withdrawn completely and replaced by genuine explicit `TIP3P-FB` `280–340 K` sweeps (`n = 130` dihedrals across 3 systems; exploratory sensitivity in `SI Table S6b`).
- Previous `"71.6% catalytic-loop recovery"` and holo-allostery framing were withdrawn; DHFR `1RX2` is explicitly documented as **apo** (`PDBFixer` removed folate and NADP⁺), and analyses are scoped to short-time apo native-basin fluctuations.
- Previous `"universal reduction laws"`, `"GENERIC"` rebranding, and `"zero spurious entropy production"` discovery claims were retired (`Ṡ_irr ≡ 0` holds **by construction** for every reversible linear OU, reversible MSM, TICA OU, and 1D Smoluchowski model).

---

## Exact Unique Sampling Accounting (`1,425.0 ns` = `1.425 µs`)

All simulations used a single uniform protein force field (**`AMBER ff99SB-ILDN`**) in OpenMM `8.4/8.6` with zero discarded production frames after equilibration (`SI Table S1c`):

| Component | Systems / Runs | Solvent Model | Duration (ns) | Notes |
|---|---|---|---:|---|
| Reference cohort (`Table S1a`, implicit) | 11 systems (`d = 2–218`) | `GBn2` / `OBC2` | **770.0** | `755.0 ns` `GBn2` + `15.0 ns` `OBC2` |
| Reference cohort (`Table S1a`, explicit enzymes) | 4 enzymes (`d = 256–738`) | `TIP3P-FB` PME | **120.0** | `3 × 10 ns` each (apo) |
| *Table S1a subtotal* | *15 systems* | *Mixed reference* | ***890.0*** | *Excludes 2 tiny `0.004 ns` pilot logs* |
| New explicit atlas (`Table S1b`) | 21 runs (`7 × 3 × 20 ns`) | `TIP3P-FB` PME | **420.0** | `ala1` through `ubiquitin` (`d = 2–150`) |
| Combined HMR+timestep controls (`Table S1b`) | 4 runs (`2 × 2 × 10 ns`, `0.2 ps`) | `TIP3P-FB` PME | **40.0** | Chignolin & GB1 (`4 fs/1.5 amu` vs `2 fs/1.008 amu`) |
| Explicit temperature sweeps (`Table S1b`) | 9 runs (`280, 320, 340 K`) | `TIP3P-FB` PME | **75.0** | Reuses `300 K` Replica 1 |
| **Unique Explicit `TIP3P-FB` Total** | **38 explicit runs** | **`TIP3P-FB` PME** | **655.0** | `120.0 + 420.0 + 40.0 + 75.0` |
| **Unique Implicit `GBn2`/`OBC2` Total** | **11 implicit systems** | **`GBn2` / `OBC2`** | **770.0** | Reference cohort only |
| **GRAND TOTAL UNIQUE COMBINED** | **15 systems** | **Explicit + Implicit** | **1,425.0 (1.425 µs)** | Exact-seed recoveries (`110.0 ns`) **not double-counted** |

*Note:* During revision compute, `45` runs (`645.0 ns`, `805,000` frames) were executed (`535.0 ns` new explicit runs + `110.0 ns` exact-seed regenerations restoring truncated files inside the `890.0 ns` reference cohort).

---

## Core Empirical Results Summary

1. **Scalable Contact-Graph Cholesky Precision Estimation (Uniform Explicit Solvent, `d = 18 → 738`):**
   - On held-out **Maltose-Binding Protein (`d = 738`)** at `τ = 1 ps`, contact-graph Cholesky (`r_c = 0.65 nm`) achieves `LL/d = +0.3009` (`ddof = 1`; `+0.3010` frame-mean), beating sequence-band (`+0.00149`, `[0.00141, 0.00158]`, `20/20` blocks, `3/3` folds), Ledoit–Wolf (`+0.01571`, `20/20`, `3/3`), Graphical LASSO (`+0.00471`, `20/20`), and regularized dense (`+0.00180`, `[0.00129, 0.00231]`, `19/20`, `3/3`; widening to `+0.01216`, `20/20` at `100 ps`), using **31× less memory** than dense/Ledoit–Wolf (`135.1` vs `4,255.0 KB`) and running **196× faster** than Graphical LASSO (`0.047` vs `9.161 s`).
   - Competing baseline advantages reported plainly: BLAS-vectorized dense inversion runs faster at `d = 738` (`0.027 s`) and leads AdK `LL/d` (`+0.3099` vs `+0.3009`), Graphical LASSO achieves lower covariance Frobenius error on `d ≥ 64` (and fails with `Non SPD` on Chignolin `d = 18`), and Ledoit–Wolf/dense lead smaller proteins.
2. **Matched-Window Explicit Scaling (`3 × 10 ns` & `3 × 20 ns`):**
   - Cumulative `90%` variance scales nearly extensively (`r₉₀^cont ~ d^0.918`, `R² = 0.987`) while participation ratio grows sub-linearly (`PR ~ d^0.406`, `R² = 0.848`). Both remain invariant when truncating all `20 ns` systems to matched `3 × 10 ns` windows (`first_10ns`: `d^0.917`, `d^0.415`; `second_10ns`: `d^0.934`, `d^0.421`), with linear extensive extrapolation strongly beating sub-linear power laws across every window (`5.2%–11.85%` vs `21.7%–34.6%` excluding dialanine).
3. **Combined HMR Control, Bounded-Well Decay & Continuous-Time OU Discrepancy:**
   - Combined `4.0 fs + 1.5 amu HMR` vs `2.0 fs + 1.008 amu` controls on Chignolin & GB1 shift short-lag mobility by `≤ 2.1%` (`τ = 0.2–10 ps`; within `±5.2%` to `400 ps`, all 95% CIs bracket `1.0` for `τ ≥ 10 ps`).
   - Bounded intrabasin confinement lowers apparent diffusivity `37.2×–255.5×` from `1` to `400 ps` in explicit `TIP3P-FB`. Exact continuous-time FDT OU increment covariance exhibits `21%–27%` trace attenuation already at `τ = 1 ps` and over-spreading at `5–100 ps` (`Tr(OU/MD) = 1.21–2.32` at `100 ps`), matching the dense-FDT OU comparator (`SI Proposition S2b`, `Table S5d`, `Fig. S8b`).
4. **Experimental BMRB `¹⁵N S²`, Zero-Shot LOPO Transfer & Exploratory Apo Hinges:**
   - Official deposited BMRB `S²` datasets (`6470`, `18116` at `1 bar / 273 K`, `18304`, `26619`): Ubiquitin `r_s = 0.60–0.68`, Lysozyme `0.33–0.44`, Barnase (implicit `GBn2`) GNM leads (`0.495`).
   - Zero-shot static-PDB LOPO transfer across 10 explicit proteins: `r_s = 0.650` (mean per-protein), `0.597` (pooled); constant-null Spearman properly undefined (`OOS R² = -0.079`).
   - Exploratory apo hinges with paired 5-residue block-bootstrap `ΔAUROC`: AdK pairs span zero; MBP DynDom exceeds PCA (`+0.157`, `p = 0.026`), ANM (`+0.442`, `p < 0.0005`), and sequence strain (`+0.360`, `p < 0.0005`).

---

## Reproducibility & Repository Layout

```text
manuscripts/JMM_REVISION_V6/
  MANUSCRIPT_JMM_V6.pdf               # Clean 8-page revised manuscript (v.2.0)
  SI_APPENDIX_JMM_V6.pdf              # 31-page Electronic Supplementary Material (Tables S1a–S13, Figs S1–S8)
  RESPONSE_TO_REVIEWERS_JMM_V6.pdf    # Point-by-point response to Editor & Reviewers
  SNAPP_PORTAL_ABSTRACT_ASCII.txt     # Pure 7-bit ASCII structured abstract (259 body words)
  Fig1.png .. Fig8.png                # 600-DPI main manuscript figures

version5_revision/
  analysis/                           # v5_01..v5_09 + explicit extensions (zero hardcoded arrays)
  data/bmrb/                          # Official SHA-256-verified BMRB JSON depositions
  manifests/                          # SHA-256 run manifests for all 45 revision runs
  results/                            # Verified JSON outputs consumed directly by manuscript & SI

version6_revision/
  analysis/v6_01_matched_10ns_and_paired_ci.py
  analysis/v6_02_sensitivity_and_provenance.py
  figures/build_v6_figures.py
  scripts/build_si_v6_tex.py
  scripts/make_highlighted_diff_v6.py
  scripts/build_docx_and_md_v6.py
  results/                            # Verified V6 JSON outputs (0 non-finite floats)
  verify_all_provenance.py            # Automated end-to-end provenance & integrity verifier
```

### Run End-to-End Automated Verification
```bash
python3 version6_revision/verify_all_provenance.py
```

Raw simulation trajectories (`*.npz` / `*.dcd`) are archived externally due to size; all trajectory SHA-256 checksums are recorded in `version5_revision/manifests/` and `SI Table S1b`.

---

## Citation & License

Released under the [MIT License](LICENSE). If you use this code or verified dataset, please cite:
> Singh M, Singh G (2026) *Scalable Contact-Gated Stochastic Operators for Macromolecular Backbone Dynamics in Explicit Solvent.* Journal of Molecular Modeling (Submission ID `e7854994-cf82-45b3-8e51-e9bd5fa6b0fb`, release `v6.0-jmm-revision`).
