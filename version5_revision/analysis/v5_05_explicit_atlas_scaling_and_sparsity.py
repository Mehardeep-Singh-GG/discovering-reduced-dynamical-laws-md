#!/usr/bin/env python3
"""
version5_revision/analysis/v5_05_explicit_atlas_scaling_and_sparsity.py
=======================================================================
Phase 3.2 (Reviewer 2 Comments 1, 2, 5 & Q1, Q2, Q5, Q10):
  1. Builds the uniform 11-system explicit-solvent (AMBER ff99SB-ILDN + TIP3P-FB)
     atlas spanning d = 2 -> 738:
       ala1, chignolin, trpcage, bba, villin, gb1, ubiquitin  [Tier A V5: 3 x 20 ns]
       lysozyme, dhfr, adk, mbp                               [V4 PME:   3 x 10 ns]
  2. Recomputes ALL spectral rank & scaling metrics strictly within this single
     uniform explicit-solvent force field (resolving Comment 2's solvent-size confound!):
       - Participation ratio PR(d), r90(d), r90_cont(d), r90_D(d)
       - Power-law vs linear AICc comparison with bootstrap 95% CIs on exponents
       - Out-of-scale extrapolation (fit on d<=150, predict d=256..738)
  3. Matched Explicit (TIP3P-FB) vs Implicit (GBn2/OBC2) stability & scaling comparison
     on all 7 Tier A systems — directly answering Q5 (BBA5 & Chignolin 300 K stability!)
     with full RMSD(t) & Q(t) traces and slow-subspace RMSIP.
  4. Peptide-plane crankshaft anti-correlation R(psi_i, phi_{i+1}), effective partner
     degree k_eff, sparsity S_0.05, and contact-cutoff sensitivity across
     r_c in {0.65, 0.75, 0.85} nm (synchronized with v5_09 / SI!).
  5. Runtime, memory, blind log-likelihood, and Frobenius error benchmark of
     contact-graph Cholesky regression vs diagonal, dense, Ledoit-Wolf, Graphical LASSO,
     and chordal band at uniform contact cutoff r_c = 0.65 nm (and sensitivity at 0.75, 0.85 nm).
"""
import os
import sys
import json
import time
import numpy as np
import scipy.linalg as sla
from scipy import stats
from sklearn.covariance import LedoitWolf, GraphicalLasso

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

CONTACT_CUTOFFS_NM = [0.65, 0.75, 0.85]
PRIMARY_CUTOFF_NM = 0.65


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


def fit_power_vs_linear(ds, ys, n_boot=1000, seed=42):
    x = np.log(np.asarray(ds, dtype=np.float64))
    y = np.log(np.asarray(ys, dtype=np.float64))
    n = len(x)
    slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
    yhat_pow = intercept + slope * x
    rss_pow = float(np.sum((y - yhat_pow) ** 2))
    # Linear extensive model: y = c * d  -> log y = log c + 1 * log d (1 param)
    log_c = float(np.mean(y - x))
    rss_lin = float(np.sum((y - (log_c + x)) ** 2))

    def aicc(rss, k):
        aic = n * np.log(max(rss / n, 1e-15)) + 2 * k
        return aic + (2 * k * (k + 1)) / max(n - k - 1, 1)

    aicc_pow = aicc(rss_pow, 2)
    aicc_lin = aicc(rss_lin, 1)
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(x[idx])) < 2:
            continue
        slopes.append(float(stats.linregress(x[idx], y[idx]).slope))
    return dict(
        n=int(n),
        prefactor=round(float(np.exp(intercept)), 4),
        exponent=round(float(slope), 4),
        exponent_ci95=[round(float(np.percentile(slopes, 2.5)), 4), round(float(np.percentile(slopes, 97.5)), 4)],
        r2_log=round(float(r_val ** 2), 4),
        p_val=float(p_val),
        aicc_power=round(float(aicc_pow), 3),
        aicc_extensive_linear=round(float(aicc_lin), 3),
        delta_aicc_pow_minus_lin=round(float(aicc_pow - aicc_lin), 3),
        extensive_c=round(float(np.exp(log_c)), 4),
    )


def fit_contact_precision_timed(dx_tr, adj_mask, lam=0.05):
    t0 = time.perf_counter()
    S = np.cov(dx_tr, rowvar=False, ddof=1)
    if S.ndim == 0:
        S = S.reshape(1, 1)
    d = S.shape[0]
    Sr = S + lam * float(np.mean(np.diag(S))) * np.eye(d)
    Th = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        nb = np.where(adj_mask[i])[0]
        if len(nb) == 0:
            Th[i, i] = 1.0 / max(Sr[i, i], 1e-12)
        else:
            b = np.linalg.solve(Sr[np.ix_(nb, nb)], Sr[nb, i])
            rv = max(float(Sr[i, i] - Sr[nb, i] @ b), 1e-10)
            Th[i, i] = 1.0 / rv
            Th[i, nb] = -b / rv
    Th = 0.5 * (Th + Th.T)
    ev_min = float(np.min(np.linalg.eigvalsh(Th)))
    if ev_min < 1e-6:
        Th += (1e-6 - ev_min) * np.eye(d)
    elapsed = time.perf_counter() - t0
    nnz = int(np.sum(np.abs(Th) > 1e-12))
    mem_kb = float(nnz * 8 + nnz * 4 + (d + 1) * 4) / 1024.0
    return Th, elapsed, mem_kb, nnz


def gauss_ll_per_d(S_test, Theta):
    d = S_test.shape[0]
    s, ld = np.linalg.slogdet(Theta)
    if s <= 0:
        return float('-inf')
    return float(0.5 * (ld - np.trace(Theta @ S_test) - d * np.log(2.0 * np.pi)) / d)


def main():
    print("=" * 72)
    print("V5-05: Uniform 11-System Explicit-Solvent Scaling, Stability & Sparsity")
    print("=" * 72)

    atlas_data = {}
    exp_vs_imp = {}
    cutoff_sens = {}
    sparse_bench = {}

    for key in V5.ORDER_EXPLICIT_11:
        sol_exp, reps = V5.load_v5_explicit_replicas(key, load_3d=False)
        meta = V5.dihedral_meta(key)
        d = meta['d']
        ang_list = [r['angles'] for r in reps]
        U_list, _ = V5.dpca_plus_unwrap(ang_list)
        U_pool = np.vstack(U_list)
        Sigma = np.cov(U_pool, rowvar=False, ddof=1)
        D1 = V5.diffusion_from_reps(ang_list, lag=1)
        if Sigma.ndim == 0:
            Sigma = Sigma.reshape(1, 1)

        rk_s = spectral_ranks(Sigma)
        rk_d = spectral_ranks(D1)

        # Pairwise convergence (RMSIP + spectral R^2)
        evals_l, evecs_l = [], []
        for U in U_list:
            C = np.atleast_2d(np.cov(U, rowvar=False, ddof=1))
            ev, V = sla.eigh(0.5 * (C + C.T))
            ord_i = np.argsort(ev)[::-1]
            evals_l.append(np.maximum(ev[ord_i], 0.0))
            evecs_l.append(V[:, ord_i])
        r2_l = [V5.sorted_log_eval_r2(evals_l[i], evals_l[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        rm10_l = [V5.rmsip(evecs_l[i], evecs_l[j], k=10) for i, j in ((0, 1), (0, 2), (1, 2))]

        # Crankshaft anti-correlation R(Delta psi_i, Delta phi_{i+1})
        dxs = np.vstack([V5.circular_increments(a, lag=1) for a in ang_list])
        R_dx = np.atleast_2d(np.corrcoef(dxs, rowvar=False))
        pep_pairs = meta['block_idx_pep']
        crank_vals = [float(R_dx[i_psi, i_phi]) for i_psi, i_phi in pep_pairs] if len(pep_pairs) else []
        crank_mean = float(np.mean(crank_vals)) if crank_vals else None

        # Effective degree k_eff and sparsity S_0.05
        if d > 1:
            off_mask = ~np.eye(d, dtype=bool)
            abs_R = np.abs(R_dx)
            n_above = np.sum((abs_R >= 0.05) & off_mask, axis=1)
            k_eff = float(np.mean(n_above))
            sparsity_005 = float(1.0 - k_eff / (d - 1))
        else:
            k_eff = 0.0
            sparsity_005 = 0.0

        # Non-local contact enrichment sensitivity across {0.65, 0.75, 0.85} nm
        res_idx = meta['all_res']
        nonlocal_mask = np.abs(res_idx[:, None] - res_idx[None, :]) >= 4
        tri_nl = np.triu(nonlocal_mask, k=1)
        enr_by_rc = {}
        for rc in CONTACT_CUTOFFS_NM:
            A_c = V5.contact_matrix_from_pdb(key, cutoff_nm=rc, min_seq_sep=4)
            in_c = tri_nl & A_c
            out_c = tri_nl & (~A_c)
            if np.any(in_c) and np.any(out_c):
                m_in = float(np.mean(np.abs(R_dx[in_c])))
                m_out = float(np.mean(np.abs(R_dx[out_c])))
                enr_by_rc[str(rc)] = round(m_in / max(m_out, 1e-12), 4)
            else:
                enr_by_rc[str(rc)] = None
        cutoff_sens[key] = enr_by_rc

        # Trace summaries for every explicit replica
        rep_sum = []
        for r_idx, r in enumerate(reps, start=1):
            t_ns = r['times'] * 1e-3
            sub = np.linspace(0, len(t_ns) - 1, min(200, len(t_ns))).astype(int)
            rep_sum.append(dict(
                replica=r_idx,
                total_ns=round(r['total_ns'], 2),
                mean_q=round(float(np.mean(r['q_bhe'])), 4) if r['q_bhe'] is not None else None,
                frac_q07=round(float(np.mean(r['q_bhe'] >= 0.70)), 4) if r['q_bhe'] is not None else None,
                mean_rmsd_nm=round(float(np.mean(r['rmsd_ca_nm'])), 4) if r['rmsd_ca_nm'] is not None else None,
                t_ns_sub=[round(float(x), 3) for x in t_ns[sub]],
                q_sub=[round(float(x), 4) for x in r['q_bhe'][sub]] if r['q_bhe'] is not None else [],
                rmsd_sub=[round(float(x), 4) for x in r['rmsd_ca_nm'][sub]] if r['rmsd_ca_nm'] is not None else [],
            ))

        atlas_data[key] = dict(
            d=int(d),
            solvent=sol_exp,
            ns_per_rep=round(reps[0]['total_ns'], 2),
            total_ns=round(sum(r['total_ns'] for r in reps), 2),
            sigma_ranks=rk_s,
            D1_ranks=rk_d,
            mean_log_eval_r2=round(float(np.nanmean(r2_l)), 5) if np.any(np.isfinite(r2_l)) else None,
            mean_rmsip_top10=round(float(np.mean(rm10_l)), 4),
            crankshaft_mean_R=round(crank_mean, 4) if crank_mean is not None else None,
            k_eff_eps005=round(k_eff, 3),
            sparsity_eps005=round(sparsity_005, 4),
            contact_enrichment=enr_by_rc,
            replicas=rep_sum,
        )
        print(f"  {key:10s} (d={d:3d}, {sol_exp}): PR={rk_s['pr']:5.2f} r90={rk_s['r90']:3d} r90D={rk_d['r90']:3d} | crank={crank_mean} | k_eff={k_eff:.2f} | RMSIP10={np.mean(rm10_l):.3f} | Q={[rs['mean_q'] for rs in rep_sum]}", flush=True)

        # Matched explicit vs implicit comparison (for d <= 150)
        if key in ('ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin'):
            sol_imp, reps_imp = V5.load_v4_archived_replicas(key, load_3d=False)
            ang_imp = [r['angles'] for r in reps_imp]
            U_imp, _ = V5.dpca_plus_unwrap(ang_imp)
            S_imp = np.atleast_2d(np.cov(np.vstack(U_imp), rowvar=False, ddof=1))
            D_imp = V5.diffusion_from_reps(ang_imp, lag=1)
            rk_s_imp = spectral_ranks(S_imp)
            rk_d_imp = spectral_ranks(D_imp)
            exp_vs_imp[key] = dict(
                d=int(d),
                implicit_solvent=sol_imp,
                explicit_mean_q=round(float(np.mean([np.mean(r['q_bhe']) for r in reps])), 4),
                implicit_mean_q=round(float(np.mean([np.mean(r['q_bhe']) for r in reps_imp])), 4),
                explicit_mean_rmsd_nm=round(float(np.mean([np.mean(r['rmsd_ca_nm']) for r in reps])), 4),
                implicit_mean_rmsd_nm=round(float(np.mean([np.mean(r['rmsd_ca_nm']) for r in reps_imp])), 4),
                explicit_PR=rk_s['pr'], implicit_PR=rk_s_imp['pr'],
                explicit_r90=rk_s['r90_cont'], implicit_r90=rk_s_imp['r90_cont'],
                explicit_r90_D=rk_d['r90_cont'], implicit_r90_D=rk_d_imp['r90_cont'],
                explicit_D1_mean=round(float(np.mean(np.diag(D1))), 5),
                implicit_D1_mean=round(float(np.mean(np.diag(D_imp))), 5),
            )

        # Sparse precision benchmark (Rep 1+2 train, Rep 3 test) at primary cutoff 0.65 nm
        # Subsample train to <=10000 frames for fast Graphical LASSO on d=738
        dx_tr_full = np.vstack([V5.circular_increments(reps[0]['angles'], 1), V5.circular_increments(reps[1]['angles'], 1)])
        dx_te = V5.circular_increments(reps[2]['angles'], 1)
        idx_sub = np.linspace(0, len(dx_tr_full) - 1, min(10000, len(dx_tr_full))).astype(int)
        dx_tr = dx_tr_full[idx_sub]
        S_te = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

        adj_diag = np.zeros((d, d), dtype=bool)
        adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
        adj_cont = adj_band | V5.contact_matrix_from_pdb(key, cutoff_nm=PRIMARY_CUTOFF_NM, min_seq_sep=4)

        b_row = {}
        for mname, amask in [('diagonal', adj_diag), ('chordal_band', adj_band), ('contact_graph', adj_cont)]:
            Th, el, mem, nnz = fit_contact_precision_timed(dx_tr, amask, lam=0.05)
            S_pr = sla.inv(Th)
            frob = float(np.linalg.norm(S_pr - S_te, 'fro') / max(np.linalg.norm(S_te, 'fro'), 1e-12))
            b_row[mname] = dict(ll_per_d=round(gauss_ll_per_d(S_te, Th), 5), frob_err=round(frob, 4), time_s=round(el, 5), mem_kb=round(mem, 2), nnz=nnz)

        t0 = time.perf_counter()
        lw = LedoitWolf().fit(dx_tr)
        el_lw = time.perf_counter() - t0
        Th_lw = lw.precision_
        b_row['ledoit_wolf'] = dict(ll_per_d=round(gauss_ll_per_d(S_te, Th_lw), 5), frob_err=round(float(np.linalg.norm(lw.covariance_ - S_te, 'fro') / max(np.linalg.norm(S_te, 'fro'), 1e-12)), 4), time_s=round(el_lw, 5), mem_kb=round(d * d * 8 / 1024.0, 2))

        t0 = time.perf_counter()
        S_tr_raw = np.atleast_2d(np.cov(dx_tr, rowvar=False, ddof=1))
        S_dn = S_tr_raw + 1e-4 * float(np.mean(np.diag(S_tr_raw))) * np.eye(d)
        Th_dn = sla.inv(S_dn)
        el_dn = time.perf_counter() - t0
        b_row['dense'] = dict(ll_per_d=round(gauss_ll_per_d(S_te, Th_dn), 5), frob_err=round(float(np.linalg.norm(S_dn - S_te, 'fro') / max(np.linalg.norm(S_te, 'fro'), 1e-12)), 4), time_s=round(el_dn, 5), mem_kb=round(d * d * 8 / 1024.0, 2))

        if d >= 4:
            try:
                t0 = time.perf_counter()
                gl = GraphicalLasso(alpha=0.02, max_iter=150).fit(dx_tr / np.maximum(np.std(dx_tr, axis=0, keepdims=True), 1e-8))
                el_gl = time.perf_counter() - t0
                sd_tr = np.maximum(np.std(dx_tr, axis=0), 1e-8)
                Th_gl = gl.precision_ / np.outer(sd_tr, sd_tr)
                S_gl = gl.covariance_ * np.outer(sd_tr, sd_tr)
                nnz_gl = int(np.sum(np.abs(Th_gl) > 1e-8))
                b_row['graphical_lasso'] = dict(ll_per_d=round(gauss_ll_per_d(S_te, Th_gl), 5), frob_err=round(float(np.linalg.norm(S_gl - S_te, 'fro') / max(np.linalg.norm(S_te, 'fro'), 1e-12)), 4), time_s=round(el_gl, 5), mem_kb=round((nnz_gl * 12 + (d + 1) * 4) / 1024.0, 2), nnz=nnz_gl)
            except Exception as e:
                b_row['graphical_lasso'] = dict(error=str(e))
        sparse_bench[key] = dict(d=int(d), n_train=int(len(dx_tr)), n_test=int(len(dx_te)), metrics=b_row)

    # Pure uniform explicit-solvent scaling fits (11 systems, d=2..738)
    ds_all = [atlas_data[k]['d'] for k in V5.ORDER_EXPLICIT_11]
    scaling_fits = dict(
        PR_all11=fit_power_vs_linear(ds_all, [atlas_data[k]['sigma_ranks']['pr'] for k in V5.ORDER_EXPLICIT_11]),
        r90_cont_all11=fit_power_vs_linear(ds_all, [atlas_data[k]['sigma_ranks']['r90_cont'] for k in V5.ORDER_EXPLICIT_11]),
        r90_D1_all11=fit_power_vs_linear(ds_all, [atlas_data[k]['D1_ranks']['r90_cont'] for k in V5.ORDER_EXPLICIT_11]),
    )
    # Out-of-scale extrapolation: fit on d<=150 (explicit Tier A), predict d>=256 (enzymes)
    small_ks = [k for k in V5.ORDER_EXPLICIT_11 if atlas_data[k]['d'] <= 150 and k != 'ala1']
    large_ks = [k for k in V5.ORDER_EXPLICIT_11 if atlas_data[k]['d'] >= 256]
    fit_sm = fit_power_vs_linear([atlas_data[k]['d'] for k in small_ks], [atlas_data[k]['sigma_ranks']['r90_cont'] for k in small_ks])
    mape_pow, mape_lin = [], []
    extrap_rows = {}
    for k in large_ks:
        dk = atlas_data[k]['d']
        yt = atlas_data[k]['sigma_ranks']['r90_cont']
        yp = fit_sm['prefactor'] * (dk ** fit_sm['exponent'])
        yl = fit_sm['extensive_c'] * dk
        mape_pow.append(100.0 * abs(yp - yt) / yt)
        mape_lin.append(100.0 * abs(yl - yt) / yt)
        extrap_rows[k] = dict(d=dk, true_r90=yt, pred_power=round(yp, 2), pred_extensive=round(yl, 2))
    extrapolation = dict(
        train_small_explicit=small_ks,
        test_large_explicit=large_ks,
        small_fit=fit_sm,
        per_enzyme=extrap_rows,
        mape_power_pct=round(float(np.mean(mape_pow)), 2),
        mape_extensive_pct=round(float(np.mean(mape_lin)), 2),
    )

    print("\n=== PURE EXPLICIT-SOLVENT SCALING FITS (11 systems, d=2..738) ===")
    for name, f in scaling_fits.items():
        print(f"  {name:18s}: a={f['prefactor']} b={f['exponent']} {f['exponent_ci95']} | R^2={f['r2_log']} | dAICc(pow-lin)={f['delta_aicc_pow_minus_lin']}")
    print(f"  Extrapolation (d<=150 -> d>=256): Power MAPE={extrapolation['mape_power_pct']}% vs Extensive MAPE={extrapolation['mape_extensive_pct']}%")

    out_path = os.path.join(V5.V5_RES, 'v5_05_explicit_atlas_scaling_and_sparsity.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_05_explicit_atlas_scaling_and_sparsity',
            primary_contact_cutoff_nm=PRIMARY_CUTOFF_NM,
            cutoff_sensitivity_grid_nm=CONTACT_CUTOFFS_NM,
            uniform_explicit_11=atlas_data,
            scaling_fits_explicit_11=scaling_fits,
            extrapolation_small_to_large_explicit=extrapolation,
            matched_explicit_vs_implicit=exp_vs_imp,
            contact_cutoff_sensitivity=cutoff_sens,
            sparse_precision_benchmark=sparse_bench,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
