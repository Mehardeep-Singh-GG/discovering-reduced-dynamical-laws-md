#!/usr/bin/env python3
"""
version5_revision/analysis/v5_04_hmr_and_lag_benchmark.py
=========================================================
Phase 3.1 (Reviewer 2 Comment 3 & Q7):
  1. Matched HMR (4.0 fs, 1.5 amu) vs No-HMR (2.0 fs, 1.008 amu) control on
     explicit-water TIP3P-FB Chignolin and GB1 (10 ns each, 0.2 ps stride,
     starting from the EXACT same equilibrated state):
       - Maps full dihedral D_circ(tau) and D_unwrapped(tau) from 0.2 ps -> 1000 ps
       - Reports exact ratio D_HMR(tau) / D_noHMR(tau) with block-bootstrap 95% CIs
         at tau = 0.2, 0.4, 1, 2, 5, 10, 20, 50, 100, 200, 400, 1000 ps
       - Verifies equilibrium covariance Sigma invariance (Frobenius diff, top-10
         RMSIP, Q_BHE mean, CA RMSD mean)
  2. Multi-lag sparse contact-gated precision/operator benchmark on explicit-water
     Chignolin, GB1, Lysozyme, and DHFR across tau = 1, 5, 20, 50, 100 ps:
       - Compares diagonal, dense, Ledoit-Wolf, sequence-banded, and contact-gated
         estimates of the increment diffusion/covariance tensor D(tau) on held-out
         splits (blind log-likelihood per d and relative Frobenius error).
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla
from sklearn.covariance import LedoitWolf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

LAGS_02PS = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000]  # in frames of 0.2 ps -> 0.2 .. 1000 ps
OP_LAGS_PS = [1, 5, 20, 50, 100]


def block_ratio_ci(dx_hmr, dx_no, lag_ps, n_blocks=10, n_boot=500, seed=42):
    T = min(len(dx_hmr), len(dx_no))
    bs = max(20, T // n_blocks)
    nb = T // bs
    d_hmr_b = [float(np.mean(np.var(dx_hmr[i*bs:(i+1)*bs], axis=0, ddof=1)) / (2.0 * lag_ps)) for i in range(nb)]
    d_no_b = [float(np.mean(np.var(dx_no[i*bs:(i+1)*bs], axis=0, ddof=1)) / (2.0 * lag_ps)) for i in range(nb)]
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        idx = rng.integers(0, nb, size=nb)
        mh = np.mean([d_hmr_b[k] for k in idx])
        mn = np.mean([d_no_b[k] for k in idx])
        if mn > 0:
            ratios.append(mh / mn)
    d_h_full = float(np.mean(np.var(dx_hmr, axis=0, ddof=1)) / (2.0 * lag_ps))
    d_n_full = float(np.mean(np.var(dx_no, axis=0, ddof=1)) / (2.0 * lag_ps))
    return dict(
        tau_ps=round(float(lag_ps), 2),
        D_hmr=round(d_h_full, 7),
        D_nohmr=round(d_n_full, 7),
        ratio_hmr_over_nohmr=round(d_h_full / max(d_n_full, 1e-12), 4),
        ratio_ci95=[round(float(np.percentile(ratios, 2.5)), 4), round(float(np.percentile(ratios, 97.5)), 4)],
    )


def fit_contact_precision(S, adj_mask, lam=0.05):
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
    return Th


def gauss_ll_per_d(S_test, Theta_pred):
    d = S_test.shape[0]
    s, ld = np.linalg.slogdet(Theta_pred)
    if s <= 0:
        return float('-inf')
    return float(0.5 * (ld - np.trace(Theta_pred @ S_test) - d * np.log(2.0 * np.pi)) / d)


def main():
    print("=" * 72)
    print("V5-04: HMR vs No-HMR Control & Multi-Lag Operator Robustness Benchmark")
    print("=" * 72)

    hmr_out = {}
    for sk in ('chignolin', 'gb1'):
        p_no = os.path.join(V5.V5_TRAJ, 'hmr_controls', f'{sk}_explicit_nohmr_2fs_10ns.npz')
        p_hm = os.path.join(V5.V5_TRAJ, 'hmr_controls', f'{sk}_explicit_hmr_4fs_10ns.npz')
        if not (os.path.exists(p_no) and os.path.exists(p_hm)):
            print(f"[MISSING] HMR control files for {sk}")
            continue
        z_no = np.load(p_no)
        z_hm = np.load(p_hm)
        ang_no = np.concatenate([z_no['phi'], z_no['psi']], axis=1).astype(np.float64)
        ang_hm = np.concatenate([z_hm['phi'], z_hm['psi']], axis=1).astype(np.float64)
        stride_ps = float(z_no['stride_ps'])

        lag_table = []
        for lf in LAGS_02PS:
            if lf >= min(len(ang_no), len(ang_hm)) // 4:
                continue
            dx_no = V5.circular_increments(ang_no, lag=lf)
            dx_hm = V5.circular_increments(ang_hm, lag=lf)
            row = block_ratio_ci(dx_hm, dx_no, lag_ps=lf * stride_ps)
            lag_table.append(row)

        # Equilibrium covariance invariance
        U_pair, _ = V5.dpca_plus_unwrap([ang_no, ang_hm])
        S_no = np.cov(U_pair[0], rowvar=False, ddof=1)
        S_hm = np.cov(U_pair[1], rowvar=False, ddof=1)
        ev_n, V_n = sla.eigh(S_no)
        ev_h, V_h = sla.eigh(S_hm)
        V_n, V_h = V_n[:, np.argsort(ev_n)[::-1]], V_h[:, np.argsort(ev_h)[::-1]]
        frob_eq = float(np.linalg.norm(S_hm - S_no, 'fro') / max(0.5 * (np.linalg.norm(S_no, 'fro') + np.linalg.norm(S_hm, 'fro')), 1e-12))

        hmr_out[sk] = dict(
            n_frames_nohmr=int(len(ang_no)),
            n_frames_hmr=int(len(ang_hm)),
            stride_ps=stride_ps,
            mean_q_nohmr=round(float(np.mean(z_no['q_bhe'])), 4),
            mean_q_hmr=round(float(np.mean(z_hm['q_bhe'])), 4),
            mean_rmsd_nohmr_nm=round(float(np.mean(z_no['rmsd_ca_nm'])), 4),
            mean_rmsd_hmr_nm=round(float(np.mean(z_hm['rmsd_ca_nm'])), 4),
            eq_cov_rel_frob=round(frob_eq, 4),
            eq_rmsip_top10=round(V5.rmsip(V_n, V_h, k=10), 4),
            eq_log_eval_r2=round(V5.sorted_log_eval_r2(ev_n, ev_h), 5),
            lag_comparison=lag_table,
        )
        print(f"\n[{sk}] HMR vs No-HMR (10 ns each, 0.2 ps stride):")
        print(f"  Eq: <Q>={hmr_out[sk]['mean_q_nohmr']} vs {hmr_out[sk]['mean_q_hmr']} | RMSIP10={hmr_out[sk]['eq_rmsip_top10']} | cov_frob={hmr_out[sk]['eq_cov_rel_frob']}")
        for r in lag_table:
            if r['tau_ps'] in (0.2, 1.0, 5.0, 20.0, 100.0, 400.0, 1000.0):
                print(f"  tau={r['tau_ps']:6.1f}ps | D_hmr={r['D_hmr']:.6f} | D_no={r['D_nohmr']:.6f} | ratio={r['ratio_hmr_over_nohmr']:.3f} {r['ratio_ci95']}")

    # Part 2: Multi-lag sparse vs dense operator evaluation across explicit-water systems
    multilag_out = {}
    for sk in ('chignolin', 'trpcage', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr'):
        try:
            sol, reps = V5.load_v5_explicit_replicas(sk, load_3d=False)
        except FileNotFoundError:
            continue
        meta = V5.dihedral_meta(sk)
        d = meta['d']
        res_idx = meta['all_res']
        adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
        adj_cont = adj_band | V5.contact_matrix_from_pdb(sk, cutoff_nm=0.65, min_seq_sep=4)
        adj_diag = np.zeros((d, d), dtype=bool)

        per_tau = {}
        for tau in OP_LAGS_PS:
            dx_tr = np.vstack([V5.circular_increments(reps[0]['angles'], lag=tau), V5.circular_increments(reps[1]['angles'], lag=tau)])
            dx_te = V5.circular_increments(reps[2]['angles'], lag=tau)
            S_tr = np.cov(dx_tr, rowvar=False, ddof=1)
            S_te = np.cov(dx_te, rowvar=False, ddof=1)
            S_tr = 0.5 * (S_tr + S_tr.T)
            S_te = 0.5 * (S_te + S_te.T)

            Th_diag = fit_contact_precision(S_tr, adj_diag, lam=0.05)
            Th_band = fit_contact_precision(S_tr, adj_band, lam=0.05)
            Th_cont = fit_contact_precision(S_tr, adj_cont, lam=0.05)
            lw = LedoitWolf().fit(dx_tr)
            Th_lw = lw.precision_
            Th_dense = sla.inv(S_tr + 1e-4 * np.mean(np.diag(S_tr)) * np.eye(d))

            # Normalize to correlation-scale precision test? Keep raw covariance LL/d & Frob on inverse
            mres = {}
            for name, Th in [('diagonal', Th_diag), ('banded', Th_band), ('contact_graph', Th_cont), ('ledoit_wolf', Th_lw), ('dense', Th_dense)]:
                ll = gauss_ll_per_d(S_te, Th)
                S_pr = sla.inv(Th)
                frob = float(np.linalg.norm(S_pr - S_te, 'fro') / max(np.linalg.norm(S_te, 'fro'), 1e-12))
                mres[name] = dict(test_ll_per_d=round(ll, 5), rel_frob_err=round(frob, 4))
            per_tau[str(tau)] = mres
        multilag_out[sk] = dict(d=int(d), solvent=sol, per_lag_ps=per_tau)
        print(f"\n[Multi-lag LL/d] {sk} (d={d}): " + " | ".join(
            f"tau={t}: CG={per_tau[str(t)]['contact_graph']['test_ll_per_d']:.3f} vs LW={per_tau[str(t)]['ledoit_wolf']['test_ll_per_d']:.3f}"
            for t in (1, 20, 100)
        ))

    out_path = os.path.join(V5.V5_RES, 'v5_04_hmr_and_lag_benchmark.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_04_hmr_and_lag_benchmark',
            hmr_controls=hmr_out,
            multilag_sparse_vs_dense=multilag_out,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
