#!/usr/bin/env python3
"""
version6_revision/analysis/v6_01_matched_10ns_and_paired_ci.py
==============================================================
Journal of Molecular Modeling V6 Revision — Subagent A analysis script.

Computes three rigorous, zero-hardcoding analyses from the real explicit-solvent
(AMBER ff99SB-ILDN + TIP3P-FB) 3-replica trajectories via version5_revision/lib/v5_lib.py:

  1. matched_10ns_scaling:
     Matched 3 x 10 ns scaling sensitivity test across all 11 explicit systems
     (ala1..mbp, d = 2..738) comparing:
       - first_10ns:  frames [0, 10000) for the 7 x 20 ns systems, full for 4 enzymes
       - second_10ns: frames [10000, 20000) for the 7 x 20 ns systems, full for 4 enzymes
       - full:        full available length (side-by-side reference matching v5_05)
     Includes power-law vs extensive-linear OLS log-log fits, 1,000-bootstrap 95% CIs
     for BOTH exponent and prefactor, R^2, delta-AICc, and zero-shot out-of-scale
     extrapolation MAPE (d <= 150 -> d >= 256).

  2. paired_precision_uncertainty:
     - Across all 10 explicit proteins (chignolin..mbp) at r_c = 0.65 nm, lam = 0.05,
       Rep 1+2 pooled subsampled to 10,000 train frames, held-out Rep 3 test:
       per-frame Gaussian log-likelihood per dihedral (ll_t / d) for contact_graph,
       chordal_band, ledoit_wolf, dense, and graphical_lasso (gracefully capturing
       Non-SPD failures), plus 20-block contiguous paired block-bootstrap (2,000 resamples)
       95% CIs, paired block t-stat / p-value, and sign consistency (n_blocks_cg_wins / 20).
     - Multi-lag paired block-bootstrap (tau in {1, 5, 20, 50, 100} ps, 20 blocks)
       comparing contact_graph vs chordal_band, ledoit_wolf, dense on
       mbp, adk, dhfr, lysozyme, ubiquitin, gb1.
     - 3-fold Leave-One-Replica-Out CV ({2,3}->1, {1,3}->2, {1,2}->3; 10k-frame train
       subsample) at tau = 1 ps for mbp, adk, dhfr, lysozyme, ubiquitin, gb1.

  3. ou_increment_discrepancy:
     On chignolin, gb1, ubiquitin, lysozyme, dhfr, adk, mbp (explicit TIP3P-FB):
     Compares exact stationary OU finite-lag increment covariance
       Cov_OU(dx_tau) = 2 Sigma - exp(A_phen tau) Sigma - Sigma exp(A_phen^T tau)
     with A_phen(tau_0) = -D(tau_0) Omega (tau_0 = 1 ps) against:
       - empirical MD increment covariance Cov_MD(dx_tau)
       - naive linear-regime approximation 2 tau D(tau_0)
     across tau in {1, 5, 20, 50, 100} ps. Computes exact symmetric eigendecomposition
     and verifies symmetry of exp(A_phen tau) @ Sigma.

Never modifies version4_godtier/, manuscripts/JMM_REVISION/, manuscripts/JMM_REVISION_V5/,
or any Google Drive folder. Zero non-finite floats written to JSON.
"""
import os
import sys
import json
import math
import time
import numpy as np
import scipy.linalg as sla
from scipy import stats
from sklearn.covariance import LedoitWolf, GraphicalLasso

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'version5_revision', 'lib'))
import v5_lib as V5

V6_DIR = os.path.join(ROOT, 'version6_revision')
V6_RES = os.path.join(V6_DIR, 'results')
os.makedirs(V6_RES, exist_ok=True)

PRIMARY_CUTOFF_NM = 0.65
LAM_CG = 0.05
N_TRAIN_SUB = 10000
N_BLOCKS = 20
N_BOOT_BLOCK = 2000
N_BOOT_SCALE = 1000
LAGS_PS = [1, 5, 20, 50, 100]
CV_SYSTEMS = ['mbp', 'adk', 'dhfr', 'lysozyme', 'ubiquitin', 'gb1']
OU_SYSTEMS = ['chignolin', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
SEVEN_20NS = ('ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin')


# ── Utility & Sanitization ───────────────────────────────────────────────────

def assert_no_nonfinite(obj, path="root"):
    """Recursively verify that a JSON-serializable structure contains zero NaN/Inf/-Inf."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected at {path}: {obj}")
    elif isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite np.float detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, f"{path}[{i}]")


def rfloat(x, nd=6):
    val = float(x)
    if not math.isfinite(val):
        raise ValueError(f"Attempted to round non-finite value: {val}")
    return round(val, nd)


def spectral_ranks(C):
    C = np.atleast_2d(C)
    ev = np.sort(np.maximum(np.linalg.eigvalsh(0.5 * (C + C.T)), 0.0))[::-1]
    tot = float(np.sum(ev))
    if tot < 1e-12:
        return dict(r80=1, r90=1, r95=1, r90_cont=1.0, pr=1.0)
    p = ev / tot
    cum = np.cumsum(p)
    r80 = int(np.searchsorted(cum, 0.80 - 1e-12) + 1)
    r90 = int(np.searchsorted(cum, 0.90 - 1e-12) + 1)
    r95 = int(np.searchsorted(cum, 0.95 - 1e-12) + 1)
    s_prev = float(cum[r90 - 2]) if r90 > 1 else 0.0
    r90_cont = float((r90 - 1) + (0.90 - s_prev) / max(float(p[r90 - 1]), 1e-12))
    pr = float((tot ** 2) / np.sum(ev ** 2))
    return dict(r80=r80, r90=r90, r95=r95, r90_cont=round(r90_cont, 3), pr=round(pr, 3))


def fit_power_vs_linear(ds, ys, n_boot=N_BOOT_SCALE, seed=42):
    """OLS log-log power-law vs extensive linear (y = c*d) with bootstrap 95% CIs
    for both exponent and prefactor, R^2, and delta-AICc (matching v5_05)."""
    x = np.log(np.asarray(ds, dtype=np.float64))
    y = np.log(np.asarray(ys, dtype=np.float64))
    n = len(x)
    slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
    yhat_pow = intercept + slope * x
    rss_pow = float(np.sum((y - yhat_pow) ** 2))

    # Extensive linear model: y = c * d -> log y = log c + 1 * log d (1 param)
    log_c = float(np.mean(y - x))
    rss_lin = float(np.sum((y - (log_c + x)) ** 2))

    def aicc(rss, k):
        aic = n * np.log(max(rss / n, 1e-15)) + 2 * k
        return aic + (2 * k * (k + 1)) / max(n - k - 1, 1)

    aicc_pow = aicc(rss_pow, 2)
    aicc_lin = aicc(rss_lin, 1)

    rng = np.random.default_rng(seed)
    slopes = []
    prefactors = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(x[idx])) < 2:
            continue
        res = stats.linregress(x[idx], y[idx])
        slopes.append(float(res.slope))
        prefactors.append(float(np.exp(res.intercept)))

    return dict(
        n=int(n),
        prefactor=rfloat(np.exp(intercept), 4),
        prefactor_ci95=[rfloat(np.percentile(prefactors, 2.5), 4), rfloat(np.percentile(prefactors, 97.5), 4)],
        exponent=rfloat(slope, 4),
        exponent_ci95=[rfloat(np.percentile(slopes, 2.5), 4), rfloat(np.percentile(slopes, 97.5), 4)],
        r2_log=rfloat(r_val ** 2, 4),
        p_val=float(p_val),
        aicc_power=rfloat(aicc_pow, 3),
        aicc_extensive_linear=rfloat(aicc_lin, 3),
        delta_aicc_pow_minus_lin=rfloat(aicc_pow - aicc_lin, 3),
        extensive_c=rfloat(np.exp(log_c), 4),
    )


def fit_contact_precision_from_cov(S, adj_mask, lam=LAM_CG):
    """Nodewise conditional regression precision estimator matching v5_05 exactly."""
    S = np.atleast_2d(S)
    d = S.shape[0]
    Sr = S + lam * float(np.mean(np.diag(S))) * np.eye(d)
    Th = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        nb = np.where(adj_mask[i])[0]
        if len(nb) == 0:
            Th[i, i] = 1.0 / max(float(Sr[i, i]), 1e-12)
        else:
            b = np.linalg.solve(Sr[np.ix_(nb, nb)], Sr[nb, i])
            rv = max(float(Sr[i, i] - Sr[nb, i] @ b), 1e-10)
            Th[i, i] = 1.0 / rv
            Th[i, nb] = -b / rv
    Th = 0.5 * (Th + Th.T)
    ev_min = float(np.min(np.linalg.eigvalsh(Th)))
    if ev_min < 1e-6:
        Th += (1e-6 - ev_min) * np.eye(d)
    return Th


def fit_contact_precision(dx_tr, adj_mask, lam=LAM_CG):
    S = np.atleast_2d(np.cov(dx_tr, rowvar=False, ddof=1))
    return fit_contact_precision_from_cov(S, adj_mask, lam=lam)


def gauss_ll_per_d_cov(S_te, Theta):
    d = S_te.shape[0]
    s, ld = np.linalg.slogdet(Theta)
    if s <= 0:
        raise ValueError("Non-PD precision matrix in gauss_ll_per_d_cov")
    return float(0.5 * (ld - np.trace(Theta @ S_te) - d * np.log(2.0 * np.pi)) / d)


def per_frame_ll_per_d(dx_te_centered, Theta):
    """Per-frame Gaussian log-likelihood per dihedral ell_t / d."""
    d = dx_te_centered.shape[1]
    s, ld = np.linalg.slogdet(Theta)
    if s <= 0:
        raise ValueError("Non-PD precision matrix in per_frame_ll_per_d")
    quad = np.einsum('ij,jk,ik->i', dx_te_centered, Theta, dx_te_centered, optimize=True)
    # Use matrix product (faster BLAS) when large
    return 0.5 * (ld - quad - d * np.log(2.0 * np.pi)) / d


def per_frame_ll_per_d_fast(dx_te_centered, Theta):
    """Fast BLAS version of per-frame Gaussian log-likelihood per dihedral ell_t / d."""
    d = dx_te_centered.shape[1]
    s, ld = np.linalg.slogdet(Theta)
    if s <= 0:
        raise ValueError("Non-PD precision matrix in per_frame_ll_per_d_fast")
    quad = np.sum((dx_te_centered @ Theta) * dx_te_centered, axis=1)
    return 0.5 * (ld - quad - d * np.log(2.0 * np.pi)) / d


def paired_block_stats(ll_cg, ll_base, n_blocks=N_BLOCKS, n_boot=N_BOOT_BLOCK, seed=42):
    """Split two aligned per-frame ll/d arrays into n_blocks contiguous non-overlapping
    blocks and compute paired block difference statistics & bootstrap 95% CI."""
    diff_frames = ll_cg - ll_base
    blocks = np.array_split(diff_frames, n_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks], dtype=np.float64)
    block_lens = [int(len(b)) for b in blocks]

    mean_diff = float(np.mean(block_means))
    exact_full_diff = float(np.mean(diff_frames))
    sd_blocks = float(np.std(block_means, ddof=1)) if n_blocks > 1 else 0.0
    se_blocks = sd_blocks / math.sqrt(n_blocks) if n_blocks > 0 else 0.0

    if se_blocks > 1e-15:
        t_stat = mean_diff / se_blocks
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n_blocks - 1))
    else:
        t_stat = 0.0
        p_val = 1.0 if abs(mean_diff) <= 1e-15 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_means = np.mean(block_means[idx], axis=1)
    ci95 = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    n_wins = int(np.sum(block_means > 0.0))
    return dict(
        mean_block_diff=rfloat(mean_diff, 6),
        exact_full_diff=rfloat(exact_full_diff, 6),
        block_sd=rfloat(sd_blocks, 6),
        block_se=rfloat(se_blocks, 6),
        boot_ci95=[rfloat(ci95[0], 6), rfloat(ci95[1], 6)],
        t_stat=rfloat(t_stat, 4),
        p_val=float(p_val),
        n_blocks_cg_wins=n_wins,
        n_blocks=int(n_blocks),
        block_len_min_frames=int(min(block_lens)),
        block_len_max_frames=int(max(block_lens)),
    )


def fit_estimators_on_train(dx_tr, adj_band, adj_cont, include_glasso=False):
    """Fit sparse/dense precision estimators on dx_tr using exact v5_05 conventions."""
    d = dx_tr.shape[1]
    res = {}

    # 1. Contact-graph Cholesky
    t0 = time.perf_counter()
    Th_cg = fit_contact_precision(dx_tr, adj_cont, lam=LAM_CG)
    res['contact_graph'] = dict(Theta=Th_cg, time_s=time.perf_counter() - t0)

    # 2. Chordal band Cholesky
    t0 = time.perf_counter()
    Th_bd = fit_contact_precision(dx_tr, adj_band, lam=LAM_CG)
    res['chordal_band'] = dict(Theta=Th_bd, time_s=time.perf_counter() - t0)

    # 3. Ledoit-Wolf shrinkage
    t0 = time.perf_counter()
    lw = LedoitWolf().fit(dx_tr)
    res['ledoit_wolf'] = dict(Theta=lw.precision_, time_s=time.perf_counter() - t0)

    # 4. Dense regularized inverse (1e-4 * mean diag ridge, matching v5_05)
    t0 = time.perf_counter()
    S_raw = np.atleast_2d(np.cov(dx_tr, rowvar=False, ddof=1))
    S_dn = S_raw + 1e-4 * float(np.mean(np.diag(S_raw))) * np.eye(d)
    Th_dn = sla.inv(S_dn)
    Th_dn = 0.5 * (Th_dn + Th_dn.T)
    res['dense'] = dict(Theta=Th_dn, time_s=time.perf_counter() - t0)

    # 5. Graphical LASSO (alpha=0.02, max_iter=150 on standardized coords, matching v5_05)
    if include_glasso:
        try:
            t0 = time.perf_counter()
            sd_tr = np.maximum(np.std(dx_tr, axis=0), 1e-8)
            gl = GraphicalLasso(alpha=0.02, max_iter=150).fit(dx_tr / sd_tr)
            el_gl = time.perf_counter() - t0
            Th_gl = gl.precision_ / np.outer(sd_tr, sd_tr)
            Th_gl = 0.5 * (Th_gl + Th_gl.T)
            res['graphical_lasso'] = dict(Theta=Th_gl, time_s=el_gl)
        except Exception as e:
            res['graphical_lasso'] = dict(error=str(e))

    return res


def project_spd(M, floor_rel=1e-6):
    """Symmetrize M and project any tiny/negative eigenvalues to floor_rel * mean(diag)."""
    Ms = 0.5 * (M + M.T)
    ev, V = sla.eigh(Ms)
    ev_min_raw = float(np.min(ev))
    mean_diag = max(float(np.mean(np.diag(Ms))), 1e-12)
    floor = floor_rel * mean_diag
    n_clipped = int(np.sum(ev < floor))
    if n_clipped > 0:
        ev = np.maximum(ev, floor)
        Ms = (V * ev) @ V.T
        Ms = 0.5 * (Ms + Ms.T)
    return Ms, ev_min_raw, n_clipped


def build_adj_masks(key):
    meta = V5.dihedral_meta(key)
    d = meta['d']
    res_idx = meta['all_res']
    adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
    adj_cont = adj_band | V5.contact_matrix_from_pdb(key, cutoff_nm=PRIMARY_CUTOFF_NM, min_seq_sep=4)
    return meta, adj_band, adj_cont


# ── Analysis 1: Matched 3 x 10 ns Scaling Sensitivity ────────────────────────

def run_analysis_1(cache_angles, cache_meta, cache_A065):
    print("\n" + "=" * 76)
    print("ANALYSIS 1: Matched 3 x 10 ns Scaling Sensitivity Test (11 explicit systems)")
    print("=" * 76, flush=True)

    windows = ('first_10ns', 'second_10ns', 'full')
    per_window = {}
    fits_by_window = {}
    extrap_by_window = {}

    for win in windows:
        print(f"\n--- Window: {win} ---", flush=True)
        rows = {}
        for key in V5.ORDER_EXPLICIT_11:
            ang_full = cache_angles[key]
            meta = cache_meta[key]
            d = meta['d']
            if key in SEVEN_20NS:
                if win == 'first_10ns':
                    ang_list = [a[:10000] for a in ang_full]
                elif win == 'second_10ns':
                    ang_list = [a[10000:20000] for a in ang_full]
                else:
                    ang_list = ang_full
            else:
                # 4 enzymes are already 3 x 10 ns
                ang_list = ang_full

            n_frames = [int(len(a)) for a in ang_list]
            U_list, _ = V5.dpca_plus_unwrap(ang_list)
            U_pool = np.vstack(U_list)
            Sigma = np.atleast_2d(np.cov(U_pool, rowvar=False, ddof=1))
            D1 = V5.diffusion_from_reps(ang_list, lag=1)

            rk_s = spectral_ranks(Sigma)
            rk_d = spectral_ranks(D1)

            dxs = np.vstack([V5.circular_increments(a, lag=1) for a in ang_list])
            R_dx = np.atleast_2d(np.corrcoef(dxs, rowvar=False))

            pep_pairs = meta['block_idx_pep']
            crank_vals = [float(R_dx[i_psi, i_phi]) for i_psi, i_phi in pep_pairs] if len(pep_pairs) else []
            crank_mean = rfloat(np.mean(crank_vals), 4) if crank_vals else None

            if d > 1:
                off_mask = ~np.eye(d, dtype=bool)
                n_above = np.sum((np.abs(R_dx) >= 0.05) & off_mask, axis=1)
                k_eff = float(np.mean(n_above))
                sparsity_005 = float(1.0 - k_eff / (d - 1))
            else:
                k_eff = 0.0
                sparsity_005 = 0.0

            res_idx = meta['all_res']
            nonlocal_mask = np.abs(res_idx[:, None] - res_idx[None, :]) >= 4
            tri_nl = np.triu(nonlocal_mask, k=1)
            A_c = cache_A065[key]
            in_c = tri_nl & A_c
            out_c = tri_nl & (~A_c)
            if np.any(in_c) and np.any(out_c):
                enrich_065 = rfloat(float(np.mean(np.abs(R_dx[in_c]))) / max(float(np.mean(np.abs(R_dx[out_c]))), 1e-12), 4)
            else:
                enrich_065 = None

            rows[key] = dict(
                d=int(d),
                n_frames_per_rep=n_frames,
                r90_cont=rk_s['r90_cont'],
                r90_int=rk_s['r90'],
                pr=rk_s['pr'],
                r90_D=rk_d['r90_cont'],
                r90_D_int=rk_d['r90'],
                crank_mean_r=crank_mean,
                k_eff=rfloat(k_eff, 3),
                sparsity_005=rfloat(sparsity_005, 4),
                enrich_065=enrich_065,
            )
            print(
                f"  {key:10s} d={d:3d} n={n_frames[0]:5d} | r90_cont={rk_s['r90_cont']:7.3f} "
                f"r90_int={rk_s['r90']:3d} pr={rk_s['pr']:6.3f} r90_D={rk_d['r90_cont']:7.3f} "
                f"| crank={str(crank_mean):>7s} k_eff={k_eff:5.2f} enr={str(enrich_065):>6s}",
                flush=True
            )

        per_window[win] = rows

        # Power-law vs linear fits across all 11 systems
        ds_all = [rows[k]['d'] for k in V5.ORDER_EXPLICIT_11]
        fits = dict(
            r90_cont=fit_power_vs_linear(ds_all, [rows[k]['r90_cont'] for k in V5.ORDER_EXPLICIT_11], seed=42),
            pr=fit_power_vs_linear(ds_all, [rows[k]['pr'] for k in V5.ORDER_EXPLICIT_11], seed=43),
            r90_D=fit_power_vs_linear(ds_all, [rows[k]['r90_D'] for k in V5.ORDER_EXPLICIT_11], seed=44),
        )
        fits_by_window[win] = fits
        print(f"  [FITS {win}]")
        for mname, f in fits.items():
            print(
                f"    {mname:10s}: a={f['prefactor']:.4f} {f['prefactor_ci95']} | "
                f"b={f['exponent']:.4f} {f['exponent_ci95']} | R2={f['r2_log']:.4f} | "
                f"dAICc(pow-lin)={f['delta_aicc_pow_minus_lin']:+.3f}",
                flush=True
            )

        # Zero-shot out-of-scale extrapolation: d <= 150 -> d >= 256
        # Compute BOTH 7-system (incl. ala1) and 6-system (excl. ala1, exact match to v5_05)
        large_ks = [k for k in V5.ORDER_EXPLICIT_11 if rows[k]['d'] >= 256]
        extrap_dict = {}
        for label, small_ks in [
            ('d_le_150_7sys_incl_ala1', [k for k in V5.ORDER_EXPLICIT_11 if rows[k]['d'] <= 150]),
            ('d_le_150_6sys_excl_ala1', [k for k in V5.ORDER_EXPLICIT_11 if rows[k]['d'] <= 150 and k != 'ala1']),
        ]:
            fit_sm = fit_power_vs_linear(
                [rows[k]['d'] for k in small_ks],
                [rows[k]['r90_cont'] for k in small_ks],
                seed=101,
            )
            mape_pow, mape_lin = [], []
            per_enz = {}
            for k in large_ks:
                dk = rows[k]['d']
                yt = rows[k]['r90_cont']
                yp = fit_sm['prefactor'] * (dk ** fit_sm['exponent'])
                yl = fit_sm['extensive_c'] * dk
                ep = 100.0 * abs(yp - yt) / yt
                el = 100.0 * abs(yl - yt) / yt
                mape_pow.append(ep)
                mape_lin.append(el)
                per_enz[k] = dict(
                    d=dk, true_r90=yt,
                    pred_power=rfloat(yp, 2), pred_linear=rfloat(yl, 2),
                    ape_power_pct=rfloat(ep, 2), ape_linear_pct=rfloat(el, 2),
                )
            extrap_dict[label] = dict(
                train_systems=small_ks,
                test_systems=large_ks,
                small_fit=fit_sm,
                per_enzyme=per_enz,
                mape_power_pct=rfloat(np.mean(mape_pow), 2),
                mape_linear_pct=rfloat(np.mean(mape_lin), 2),
            )
            print(
                f"  [EXTRAP {win} | {label}]: power_MAPE={np.mean(mape_pow):.2f}% vs linear_MAPE={np.mean(mape_lin):.2f}%",
                flush=True
            )
        extrap_by_window[win] = extrap_dict

    return dict(
        per_window_systems=per_window,
        power_law_fits=fits_by_window,
        extrapolation_small_to_large=extrap_by_window,
    )


# ── Analysis 2: Paired Block-Bootstrap & 3-Fold Replica CV ───────────────────

def run_analysis_2(cache_angles, cache_meta, cache_adj):
    print("\n" + "=" * 76)
    print("ANALYSIS 2: Paired Block-Bootstrap & 3-Fold Replica CV (Sparse Precision)")
    print("=" * 76, flush=True)

    # 2A: All 10 explicit proteins (chignolin..mbp), lag = 1 ps, Rep 1+2 -> Rep 3
    print("\n--- 2A: 10-protein lag=1 ps paired block-bootstrap (20 blocks, Rep 1+2 -> Rep 3) ---", flush=True)
    primary_10 = {}
    for key in V5.PROTEINS_EXPLICIT_10:
        ang_list = cache_angles[key]
        meta = cache_meta[key]
        d = meta['d']
        adj_band, adj_cont = cache_adj[key]

        dx_tr_full = np.vstack([V5.circular_increments(ang_list[0], 1), V5.circular_increments(ang_list[1], 1)])
        dx_te = V5.circular_increments(ang_list[2], 1)
        idx_sub = np.linspace(0, len(dx_tr_full) - 1, min(N_TRAIN_SUB, len(dx_tr_full))).astype(int)
        dx_tr = dx_tr_full[idx_sub]

        dx_te_c = dx_te - np.mean(dx_te, axis=0, keepdims=True)
        S_te_ddof1 = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

        fitted = fit_estimators_on_train(dx_tr, adj_band, adj_cont, include_glasso=True)

        ll_vec = {}
        est_summary = {}
        for mname, info in fitted.items():
            if 'error' in info:
                est_summary[mname] = dict(error=info['error'])
                continue
            Th = info['Theta']
            try:
                v = per_frame_ll_per_d_fast(dx_te_c, Th)
                ll_vec[mname] = v
                est_summary[mname] = dict(
                    ll_per_d_mean_frames=rfloat(np.mean(v), 5),
                    ll_per_d_cov_ddof1=rfloat(gauss_ll_per_d_cov(S_te_ddof1, Th), 5),
                    time_s=rfloat(info['time_s'], 5),
                    nnz=int(np.sum(np.abs(Th) > 1e-12)) if mname in ('contact_graph', 'chordal_band')
                        else (int(np.sum(np.abs(Th) > 1e-8)) if mname == 'graphical_lasso' else int(d * d)),
                )
            except Exception as e:
                est_summary[mname] = dict(error=str(e))

        paired = {}
        for bname in ('chordal_band', 'ledoit_wolf', 'dense', 'graphical_lasso'):
            if bname in ll_vec:
                paired[f'cg_minus_{bname}'] = paired_block_stats(
                    ll_vec['contact_graph'], ll_vec[bname],
                    n_blocks=N_BLOCKS, n_boot=N_BOOT_BLOCK, seed=1000 + d,
                )
            else:
                paired[f'cg_minus_{bname}'] = dict(error=est_summary[bname].get('error', 'unavailable'))

        primary_10[key] = dict(
            d=int(d),
            n_train=int(len(dx_tr)),
            n_test=int(len(dx_te)),
            block_duration_ps=rfloat(len(dx_te) / N_BLOCKS, 2),
            estimators=est_summary,
            paired_vs_contact_graph=paired,
        )

        # Print concise table row
        cg_ll = est_summary['contact_graph']['ll_per_d_mean_frames']
        parts = []
        for bname, short in [('chordal_band', 'Bd'), ('ledoit_wolf', 'LW'), ('dense', 'Dn'), ('graphical_lasso', 'GL')]:
            pk = paired[f'cg_minus_{bname}']
            if 'error' in pk:
                parts.append(f"{short}=ERR")
            else:
                parts.append(f"{short}:{pk['mean_block_diff']:+.4f}[{pk['boot_ci95'][0]:+.4f},{pk['boot_ci95'][1]:+.4f}]({pk['n_blocks_cg_wins']}/20)")
        print(f"  {key:10s} d={d:3d} CG={cg_ll:+.4f} | " + " | ".join(parts), flush=True)

    # 2B: Multi-lag paired block-bootstrap on 6 proteins
    print("\n--- 2B: Multi-lag paired block-bootstrap (tau in {1,5,20,50,100} ps, 20 blocks) ---", flush=True)
    multilag_6 = {}
    for key in CV_SYSTEMS:
        ang_list = cache_angles[key]
        d = cache_meta[key]['d']
        adj_band, adj_cont = cache_adj[key]
        per_lag = {}
        print(f"  [{key}, d={d}]", flush=True)
        for tau in LAGS_PS:
            dx_tr_full = np.vstack([V5.circular_increments(ang_list[0], tau), V5.circular_increments(ang_list[1], tau)])
            dx_te = V5.circular_increments(ang_list[2], tau)
            idx_sub = np.linspace(0, len(dx_tr_full) - 1, min(N_TRAIN_SUB, len(dx_tr_full))).astype(int)
            dx_tr = dx_tr_full[idx_sub]
            dx_te_c = dx_te - np.mean(dx_te, axis=0, keepdims=True)
            S_te_ddof1 = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

            fitted = fit_estimators_on_train(dx_tr, adj_band, adj_cont, include_glasso=False)
            ll_vec = {}
            ll_summary = {}
            for mname, info in fitted.items():
                v = per_frame_ll_per_d_fast(dx_te_c, info['Theta'])
                ll_vec[mname] = v
                ll_summary[mname] = dict(
                    ll_per_d=rfloat(np.mean(v), 5),
                    ll_per_d_cov_ddof1=rfloat(gauss_ll_per_d_cov(S_te_ddof1, info['Theta']), 5),
                )
            paired = {}
            for bname in ('chordal_band', 'ledoit_wolf', 'dense'):
                paired[f'cg_minus_{bname}'] = paired_block_stats(
                    ll_vec['contact_graph'], ll_vec[bname],
                    n_blocks=N_BLOCKS, n_boot=N_BOOT_BLOCK, seed=2000 + d + tau,
                )
            per_lag[str(tau)] = dict(
                n_train=int(len(dx_tr)),
                n_test=int(len(dx_te)),
                block_duration_ps=rfloat(len(dx_te) / N_BLOCKS, 2),
                ll_per_d=ll_summary,
                paired_vs_contact_graph=paired,
            )
            p_bd = paired['cg_minus_chordal_band']
            p_lw = paired['cg_minus_ledoit_wolf']
            p_dn = paired['cg_minus_dense']
            print(
                f"    tau={tau:3d}ps | CG={ll_summary['contact_graph']['ll_per_d']:+.4f} "
                f"Bd={ll_summary['chordal_band']['ll_per_d']:+.4f} LW={ll_summary['ledoit_wolf']['ll_per_d']:+.4f} Dn={ll_summary['dense']['ll_per_d']:+.4f} | "
                f"dBd={p_bd['mean_block_diff']:+.4f}({p_bd['n_blocks_cg_wins']}/20) "
                f"dLW={p_lw['mean_block_diff']:+.4f}({p_lw['n_blocks_cg_wins']}/20) "
                f"dDn={p_dn['mean_block_diff']:+.4f}({p_dn['n_blocks_cg_wins']}/20)",
                flush=True
            )
        multilag_6[key] = dict(d=int(d), per_lag_ps=per_lag)

    # 2C: 3-fold Leave-One-Replica-Out CV at tau = 1 ps on 6 proteins
    print("\n--- 2C: 3-fold Leave-One-Replica-Out CV (tau = 1 ps, 10k-frame train subsample) ---", flush=True)
    cv_folds = [((1, 2), 0, '{2,3}->1'), ((0, 2), 1, '{1,3}->2'), ((0, 1), 2, '{1,2}->3')]
    cv_3fold = {}
    for key in CV_SYSTEMS:
        ang_list = cache_angles[key]
        d = cache_meta[key]['d']
        adj_band, adj_cont = cache_adj[key]
        inc_reps = [V5.circular_increments(a, lag=1) for a in ang_list]

        fold_rows = {}
        est_fold_lls = {m: [] for m in ('contact_graph', 'chordal_band', 'ledoit_wolf', 'dense')}
        diff_fold_means = {b: [] for b in ('chordal_band', 'ledoit_wolf', 'dense')}

        for tr_idxs, te_idx, label in cv_folds:
            dx_tr_full = np.vstack([inc_reps[tr_idxs[0]], inc_reps[tr_idxs[1]]])
            dx_te = inc_reps[te_idx]
            idx_sub = np.linspace(0, len(dx_tr_full) - 1, min(N_TRAIN_SUB, len(dx_tr_full))).astype(int)
            dx_tr = dx_tr_full[idx_sub]
            dx_te_c = dx_te - np.mean(dx_te, axis=0, keepdims=True)
            S_te_ddof1 = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

            fitted = fit_estimators_on_train(dx_tr, adj_band, adj_cont, include_glasso=False)
            ll_vec = {}
            ll_fold = {}
            for mname, info in fitted.items():
                v = per_frame_ll_per_d_fast(dx_te_c, info['Theta'])
                ll_vec[mname] = v
                mv = float(np.mean(v))
                est_fold_lls[mname].append(mv)
                ll_fold[mname] = dict(
                    ll_per_d=rfloat(mv, 5),
                    ll_per_d_cov_ddof1=rfloat(gauss_ll_per_d_cov(S_te_ddof1, info['Theta']), 5),
                )
            paired_fold = {}
            for bname in ('chordal_band', 'ledoit_wolf', 'dense'):
                ps = paired_block_stats(
                    ll_vec['contact_graph'], ll_vec[bname],
                    n_blocks=N_BLOCKS, n_boot=N_BOOT_BLOCK, seed=3000 + d + te_idx,
                )
                paired_fold[f'cg_minus_{bname}'] = ps
                diff_fold_means[bname].append(ps['mean_block_diff'])

            fold_rows[label] = dict(
                n_train=int(len(dx_tr)),
                n_test=int(len(dx_te)),
                ll_per_d=ll_fold,
                paired_vs_contact_graph=paired_fold,
            )

        summary_mean_sd = {}
        for mname, vals in est_fold_lls.items():
            summary_mean_sd[mname] = dict(
                mean=rfloat(np.mean(vals), 5),
                sd=rfloat(np.std(vals, ddof=1), 5),
            )
        paired_mean_sd = {}
        for bname, vals in diff_fold_means.items():
            paired_mean_sd[f'cg_minus_{bname}'] = dict(
                mean=rfloat(np.mean(vals), 5),
                sd=rfloat(np.std(vals, ddof=1), 5),
                n_folds_cg_wins=int(np.sum(np.array(vals) > 0.0)),
            )

        cv_3fold[key] = dict(
            d=int(d),
            folds=fold_rows,
            mean_sd_ll_per_d=summary_mean_sd,
            mean_sd_paired_diff=paired_mean_sd,
        )
        print(
            f"  {key:10s} d={d:3d} | "
            f"CG={summary_mean_sd['contact_graph']['mean']:+.4f}±{summary_mean_sd['contact_graph']['sd']:.4f} | "
            f"Bd={summary_mean_sd['chordal_band']['mean']:+.4f}±{summary_mean_sd['chordal_band']['sd']:.4f} | "
            f"LW={summary_mean_sd['ledoit_wolf']['mean']:+.4f}±{summary_mean_sd['ledoit_wolf']['sd']:.4f} | "
            f"Dn={summary_mean_sd['dense']['mean']:+.4f}±{summary_mean_sd['dense']['sd']:.4f} | "
            f"wins(Bd/LW/Dn)={paired_mean_sd['cg_minus_chordal_band']['n_folds_cg_wins']}/"
            f"{paired_mean_sd['cg_minus_ledoit_wolf']['n_folds_cg_wins']}/"
            f"{paired_mean_sd['cg_minus_dense']['n_folds_cg_wins']}",
            flush=True
        )

    return dict(
        primary_10_proteins_lag1ps=primary_10,
        multilag_6_proteins=multilag_6,
        cv_3fold_loro_lag1ps=cv_3fold,
    )


# ── Analysis 3: OU vs Phenomenological Finite-Lag Mobility Discrepancy ───────

def _eval_ou_family(Sigma_stat, Omega_stat, D0, cov_md_by_lag, lags=LAGS_PS):
    """Exact symmetric generalized eigendecomposition for fluctuation-dissipation
    consistent (Sigma_stat, Omega_stat = Sigma_stat^-1, D0).
      A_phen = -D0 @ Omega_stat
      M = D0^{1/2} @ Omega_stat @ D0^{1/2}   (symmetric PD, similar to -A_phen)
      exp(A_phen * tau) @ Sigma_stat = Sigma_stat^{1/2} @ exp(-tau * Sigma_stat^{-1/2} D0 Sigma_stat^{-1/2}) @ Sigma_stat^{1/2}
    Both formulas give identical symmetric PD Cov_OU(dx_tau)!"""
    d = Sigma_stat.shape[0]
    ev_s, V_s = sla.eigh(0.5 * (Sigma_stat + Sigma_stat.T))
    ev_s = np.maximum(ev_s, 1e-12)
    S_half = (V_s * np.sqrt(ev_s)) @ V_s.T
    S_mhalf = (V_s / np.sqrt(ev_s)) @ V_s.T

    # Symmetric operator H = S^{-1/2} D0 S^{-1/2} (similar to D0 S^{-1} = -A_phen)
    H = S_mhalf @ D0 @ S_mhalf
    H = 0.5 * (H + H.T)
    ev_H, V_H = sla.eigh(H)
    ev_H_pos = np.maximum(ev_H, 1e-15)
    tau_relax = 1.0 / ev_H_pos

    # Cross-check exact symmetry of exp(A_phen * tau) @ Sigma_stat at tau=1 ps
    exp_mH_1 = (V_H * np.exp(-ev_H_pos * 1.0)) @ V_H.T
    C_lag1 = S_half @ exp_mH_1 @ S_half
    sym_err_rel = float(np.linalg.norm(C_lag1 - C_lag1.T, 'fro') / max(np.linalg.norm(C_lag1, 'fro'), 1e-15))

    per_lag = {}
    for tau in lags:
        # Cov_OU(dx_tau) = 2 * S_half * (I - exp(-tau * H)) * S_half
        one_minus_exp = 1.0 - np.exp(-ev_H_pos * float(tau))
        K_tau = (V_H * one_minus_exp) @ V_H.T
        Cov_ou = 2.0 * (S_half @ K_tau @ S_half)
        Cov_ou = 0.5 * (Cov_ou + Cov_ou.T)

        Cov_lin = 2.0 * float(tau) * D0
        Cov_md = cov_md_by_lag[tau]

        nrm_md = max(float(np.linalg.norm(Cov_md, 'fro')), 1e-15)
        nrm_lin = max(float(np.linalg.norm(Cov_lin, 'fro')), 1e-15)
        tr_md = max(float(np.trace(Cov_md)), 1e-15)
        tr_lin = max(float(np.trace(Cov_lin)), 1e-15)
        tr_ou = float(np.trace(Cov_ou))

        per_lag[str(tau)] = dict(
            rel_frob_ou_vs_md=rfloat(np.linalg.norm(Cov_ou - Cov_md, 'fro') / nrm_md, 4),
            rel_frob_ou_vs_linear2tauD=rfloat(np.linalg.norm(Cov_ou - Cov_lin, 'fro') / nrm_lin, 4),
            trace_ratio_ou_over_md=rfloat(tr_ou / tr_md, 4),
            trace_ratio_ou_over_linear=rfloat(tr_ou / tr_lin, 4),
            mean_diag_md_over_2tau=rfloat(float(np.mean(np.diag(Cov_md))) / (2.0 * tau), 6),
            mean_diag_ou_over_2tau=rfloat(float(np.mean(np.diag(Cov_ou))) / (2.0 * tau), 6),
            mean_diag_linear_over_2tau=rfloat(float(np.mean(np.diag(D0))), 6),
        )

    return dict(
        min_tau_relax_ps=rfloat(float(np.min(tau_relax)), 4),
        median_tau_relax_ps=rfloat(float(np.median(tau_relax)), 4),
        max_tau_relax_ps=rfloat(float(np.max(tau_relax)), 4),
        sym_err_expAtau_Sigma_tau1=float(sym_err_rel),
        per_lag_ps=per_lag,
    )


def run_analysis_3(cache_angles, cache_meta, cache_adj):
    print("\n" + "=" * 76)
    print("ANALYSIS 3: Continuous-Time OU vs. Phenomenological Finite-Lag Mobility")
    print("=" * 76, flush=True)

    results = {}
    for key in OU_SYSTEMS:
        ang_list = cache_angles[key]
        d = cache_meta[key]['d']
        _, adj_cont = cache_adj[key]

        # Stationary covariance on dPCA+ unwrapped coordinates
        U_list, _ = V5.dpca_plus_unwrap(ang_list)
        U_pool = np.vstack(U_list)
        Sigma_raw = np.atleast_2d(np.cov(U_pool, rowvar=False, ddof=1))
        Sigma_emp, sig_min_raw, sig_n_clip = project_spd(Sigma_raw, floor_rel=1e-6)

        # Short-lag mobility D(tau_0=1 ps) projected onto SPD
        D0_raw = V5.diffusion_from_reps(ang_list, lag=1, dt_ps=1.0)
        D0, d0_min_raw, d0_n_clip = project_spd(D0_raw, floor_rel=1e-6)

        # Empirical MD increment covariance Cov_MD(dx_tau) at each lag
        cov_md_by_lag = {}
        for tau in LAGS_PS:
            dxs = np.vstack([V5.circular_increments(a, lag=tau) for a in ang_list])
            C_md = np.atleast_2d(np.cov(dxs, rowvar=False, ddof=1))
            cov_md_by_lag[tau] = 0.5 * (C_md + C_md.T)

        # Contact-graph precision of stationary covariance (lam = 0.05 matching v5_05)
        Omega_cg = fit_contact_precision_from_cov(Sigma_emp, adj_cont, lam=LAM_CG)
        Sigma_cg = sla.inv(Omega_cg)
        Sigma_cg = 0.5 * (Sigma_cg + Sigma_cg.T)

        # (A) Primary fluctuation-dissipation consistent contact-graph OU: (Omega_cg^{-1}, Omega_cg, D0)
        ou_cg_fdt = _eval_ou_family(Sigma_cg, Omega_cg, D0, cov_md_by_lag, lags=LAGS_PS)

        # (B) Direct non-symmetric plug-in check: A_phen = -D0 @ Omega_cg applied to empirical Sigma_emp
        #     using scipy.linalg.expm(A_phen * tau) @ Sigma_emp
        A_phen = -D0 @ Omega_cg
        evals_negA = np.linalg.eigvals(-A_phen)
        # D0 and Omega_cg are SPD so eigenvalues of D0 @ Omega_cg are theoretically real positive
        evals_real = np.maximum(np.real(evals_negA), 1e-15)
        max_imag_eig = float(np.max(np.abs(np.imag(evals_negA))))
        tau_relax_phen = 1.0 / evals_real

        plugin_per_lag = {}
        max_asym_plugin = 0.0
        for tau in LAGS_PS:
            E = sla.expm(A_phen * float(tau))
            M = E @ Sigma_emp
            asym = float(np.linalg.norm(M - M.T, 'fro') / max(np.linalg.norm(M, 'fro'), 1e-15))
            max_asym_plugin = max(max_asym_plugin, asym)
            Cov_ou_p = 2.0 * Sigma_emp - M - M.T
            Cov_lin = 2.0 * float(tau) * D0
            Cov_md = cov_md_by_lag[tau]
            nrm_md = max(float(np.linalg.norm(Cov_md, 'fro')), 1e-15)
            nrm_lin = max(float(np.linalg.norm(Cov_lin, 'fro')), 1e-15)
            tr_md = max(float(np.trace(Cov_md)), 1e-15)
            tr_lin = max(float(np.trace(Cov_lin)), 1e-15)
            tr_ou = float(np.trace(Cov_ou_p))
            plugin_per_lag[str(tau)] = dict(
                rel_frob_ou_vs_md=rfloat(np.linalg.norm(Cov_ou_p - Cov_md, 'fro') / nrm_md, 4),
                rel_frob_ou_vs_linear2tauD=rfloat(np.linalg.norm(Cov_ou_p - Cov_lin, 'fro') / nrm_lin, 4),
                trace_ratio_ou_over_md=rfloat(tr_ou / tr_md, 4),
                trace_ratio_ou_over_linear=rfloat(tr_ou / tr_lin, 4),
                mean_diag_md_over_2tau=rfloat(float(np.mean(np.diag(Cov_md))) / (2.0 * tau), 6),
                mean_diag_ou_over_2tau=rfloat(float(np.mean(np.diag(Cov_ou_p))) / (2.0 * tau), 6),
                expAtau_Sigma_asym_rel=rfloat(asym, 4),
            )

        # (C) Exact dense empirical OU comparator: (Sigma_emp, Sigma_emp^{-1}, D0)
        Omega_dense = sla.inv(Sigma_emp)
        Omega_dense = 0.5 * (Omega_dense + Omega_dense.T)
        ou_dense_fdt = _eval_ou_family(Sigma_emp, Omega_dense, D0, cov_md_by_lag, lags=LAGS_PS)

        # Store direct top-level fields cleanly from contact-graph FDT OU + include plugin & dense comparators
        results[key] = dict(
            d=int(d),
            sigma_min_eig_raw=float(sig_min_raw),
            sigma_n_eig_clipped=int(sig_n_clip),
            d0_min_eig_raw=float(d0_min_raw),
            d0_n_eig_clipped=int(d0_n_clip),
            contact_graph_max_imag_eig=float(max_imag_eig),
            # Primary: contact-graph FDT-consistent OU (Sigma_OU = Omega_cg^-1)
            min_tau_relax_ps=ou_cg_fdt['min_tau_relax_ps'],
            median_tau_relax_ps=ou_cg_fdt['median_tau_relax_ps'],
            max_tau_relax_ps=ou_cg_fdt['max_tau_relax_ps'],
            sym_err_expAtau_Sigma_tau1=ou_cg_fdt['sym_err_expAtau_Sigma_tau1'],
            per_lag_ps=ou_cg_fdt['per_lag_ps'],
            # Exact plugin check with empirical Sigma_emp (via scipy.linalg.expm)
            plugin_empirical_sigma_expm=dict(
                min_tau_relax_ps=rfloat(float(np.min(tau_relax_phen)), 4),
                median_tau_relax_ps=rfloat(float(np.median(tau_relax_phen)), 4),
                max_expAtau_Sigma_asym_rel=rfloat(max_asym_plugin, 4),
                per_lag_ps=plugin_per_lag,
            ),
            # Exact dense FDT comparator: (Sigma_emp, Sigma_emp^-1, D0)
            dense_empirical_fdt_ou=ou_dense_fdt,
        )

        print(f"\n  [{key}, d={d}] tau_relax(CG): min={ou_cg_fdt['min_tau_relax_ps']:.2f}ps, med={ou_cg_fdt['median_tau_relax_ps']:.1f}ps | sym_err={ou_cg_fdt['sym_err_expAtau_Sigma_tau1']:.2e} | plugin_max_asym={max_asym_plugin:.3f}", flush=True)
        for tau in LAGS_PS:
            c = ou_cg_fdt['per_lag_ps'][str(tau)]
            p = plugin_per_lag[str(tau)]
            dn = ou_dense_fdt['per_lag_ps'][str(tau)]
            print(
                f"    tau={tau:3d}ps | CG_FDT: Frob(MD)={c['rel_frob_ou_vs_md']:.3f} Frob(Lin)={c['rel_frob_ou_vs_linear2tauD']:.3f} "
                f"Tr(OU/MD)={c['trace_ratio_ou_over_md']:.3f} Tr(OU/Lin)={c['trace_ratio_ou_over_linear']:.3f} "
                f"D_MD={c['mean_diag_md_over_2tau']:.5f} D_OU={c['mean_diag_ou_over_2tau']:.5f} "
                f"| Plug: Frob(MD)={p['rel_frob_ou_vs_md']:.3f} | Dense: Frob(MD)={dn['rel_frob_ou_vs_md']:.3f}",
                flush=True
            )

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    t_start = time.perf_counter()
    print("=" * 76)
    print("V6-01: Matched 3x10 ns Scaling, Paired Block-Bootstrap/CV, & OU Discrepancy")
    print("=" * 76, flush=True)

    # Load all 11 explicit TIP3P-FB systems ONCE into RAM
    print("\nLoading 11 uniform explicit TIP3P-FB systems (33 replicas)...", flush=True)
    cache_angles = {}
    cache_meta = {}
    cache_A065 = {}
    cache_adj = {}
    for key in V5.ORDER_EXPLICIT_11:
        t0 = time.perf_counter()
        sol, reps = V5.load_v5_explicit_replicas(key, load_3d=False)
        cache_angles[key] = [r['angles'] for r in reps]
        meta, adj_band, adj_cont = build_adj_masks(key)
        cache_meta[key] = meta
        cache_adj[key] = (adj_band, adj_cont)
        cache_A065[key] = V5.contact_matrix_from_pdb(key, cutoff_nm=PRIMARY_CUTOFF_NM, min_seq_sep=4)
        print(
            f"  loaded {key:10s} (d={meta['d']:3d}, {sol}): "
            f"frames={[len(a) for a in cache_angles[key]]} in {time.perf_counter()-t0:.2f}s",
            flush=True
        )

    res1 = run_analysis_1(cache_angles, cache_meta, cache_A065)
    res2 = run_analysis_2(cache_angles, cache_meta, cache_adj)
    res3 = run_analysis_3(cache_angles, cache_meta, cache_adj)

    elapsed_total = time.perf_counter() - t_start
    payload = dict(
        analysis='v6_01_matched_10ns_and_paired_ci',
        runtime_s=rfloat(elapsed_total, 2),
        config=dict(
            primary_contact_cutoff_nm=PRIMARY_CUTOFF_NM,
            lambda_contact_graph=LAM_CG,
            n_train_subsample=N_TRAIN_SUB,
            n_blocks=N_BLOCKS,
            n_boot_block=N_BOOT_BLOCK,
            n_boot_scale=N_BOOT_SCALE,
            lags_ps=LAGS_PS,
            cv_systems=CV_SYSTEMS,
            ou_systems=OU_SYSTEMS,
        ),
        matched_10ns_scaling=res1,
        paired_precision_uncertainty=res2,
        ou_increment_discrepancy=res3,
    )

    assert_no_nonfinite(payload)
    out_path = os.path.join(V6_RES, 'v6_01_matched_10ns_and_paired_ci.json')
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)

    print(f"\nVerified ZERO non-finite floats. Saved -> {out_path}")
    print(f"Total runtime: {elapsed_total:.2f} s ({elapsed_total/60.0:.2f} min)", flush=True)


if __name__ == '__main__':
    main()
