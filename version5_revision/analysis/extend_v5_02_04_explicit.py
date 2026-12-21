#!/usr/bin/env python3
"""
version5_revision/analysis/extend_v5_02_04_explicit.py
=====================================================
Fast CPU-only re-analyses on EXISTING verified explicit-solvent trajectories:
  1. Computes 100% explicit TIP3P-FB dihedral lag curves (1..1000 ps) for all 7
     local explicit systems (ala1..ubiquitin) and pairs them with already-computed
     explicit enzymes (lysozyme, dhfr, adk, mbp) inside v5_02_lag_and_kinetics_audit.json.
  2. Adds `adk` (d=426) and `mbp` (d=738) to `multilag_sparse_vs_dense` inside
     v5_04_hmr_and_lag_benchmark.json (reading mbp_rep1 read-only from Drive mount).
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla
from sklearn.covariance import LedoitWolf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

LAGS_D = [1, 2, 5, 10, 20, 50, 100, 200, 400, 1000]
LAGS_ML = [1, 5, 20, 50, 100]


def fit_cg(dx_tr, adj_mask, lam=0.05):
    S = np.atleast_2d(np.cov(dx_tr, rowvar=False, ddof=1))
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


def gauss_ll_per_d(S_te, Theta):
    d = S_te.shape[0]
    s, ld = np.linalg.slogdet(Theta)
    if s <= 0:
        return None
    return float(0.5 * (ld - np.trace(Theta @ S_te) - d * np.log(2.0 * np.pi)) / d)


def main():
    # ── Part 1: Explicit TIP3P-FB lag curves in v5_02 ─────────────────────────
    p2 = os.path.join(V5.V5_RES, 'v5_02_lag_and_kinetics_audit.json')
    j2 = json.load(open(p2))
    exp_curves = {}
    for k in ('ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin'):
        sol, reps = V5.load_v5_explicit_replicas(k, load_3d=False)
        d = reps[0]['angles'].shape[1]
        angs = [r['angles'] for r in reps]
        dc = {}
        for tau in LAGS_D:
            D = V5.diffusion_from_reps(angs, lag=tau)
            dc[str(tau)] = round(float(np.mean(np.diag(D))), 7)
        r1_100 = dc['1'] / max(dc['100'], 1e-12)
        r1_400 = dc['1'] / max(dc['400'], 1e-12)
        r1_1000 = dc['1'] / max(dc['1000'], 1e-12)
        exp_curves[k] = dict(
            d=int(d), solvent=sol, D_circ_rad2_per_ps=dc,
            ratio_D1_to_D100=round(r1_100, 2),
            ratio_D1_to_D400=round(r1_400, 2),
            ratio_D1_to_D1000=round(r1_1000, 2),
        )
        print(f"[Exp D(tau)] {k:10s} (d={d:3d}): D(1)={dc['1']:.5f} D(400)={dc['400']:.6f} ratio={r1_400:.1f}x", flush=True)
    for k in ('lysozyme', 'dhfr', 'adk', 'mbp'):
        c = j2['dihedral_lag_curves'][k]
        exp_curves[k] = dict(
            d=c['d'], solvent='explicit_tip3pfb_v4',
            D_circ_rad2_per_ps=c['D_circ_rad2_per_ps'],
            ratio_D1_to_D100=round(c['ratio_D1_to_D100'], 2),
            ratio_D1_to_D400=round(c['ratio_D1_to_D400'], 2),
            ratio_D1_to_D1000=round(c['ratio_D1_to_D1000'], 2),
        )
        print(f"[Exp D(tau)] {k:10s} (d={c['d']:3d}): D(1)={c['D_circ_rad2_per_ps']['1']:.5f} D(400)={c['D_circ_rad2_per_ps']['400']:.6f} ratio={c['ratio_D1_to_D400']:.1f}x", flush=True)
    j2['explicit_tip3pfb_lag_curves'] = exp_curves
    rats = [(k, v['ratio_D1_to_D400']) for k, v in exp_curves.items()]
    print(f"Pure explicit TIP3P-FB D(1)/D(400) range: min={min(rats, key=lambda x:x[1])} max={max(rats, key=lambda x:x[1])}")
    with open(p2, 'w') as f:
        json.dump(j2, f, indent=2)

    # ── Part 2: Add AdK & MBP to multilag_sparse_vs_dense in v5_04 ───────────
    p4 = os.path.join(V5.V5_RES, 'v5_04_hmr_and_lag_benchmark.json')
    j4 = json.load(open(p4))
    ml = j4['multilag_sparse_vs_dense']
    for k in ('adk', 'mbp'):
        print(f"\n[Multi-lag LL/d] Loading {k}...", flush=True)
        sol, reps = V5.load_v4_archived_replicas(k, load_3d=False)
        meta = V5.dihedral_meta(k)
        d = meta['d']
        res_idx = meta['all_res']
        adj_diag = np.zeros((d, d), dtype=bool)
        adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
        adj_cont = adj_band | V5.contact_matrix_from_pdb(k, cutoff_nm=0.65, min_seq_sep=4)
        per_lag = {}
        for tau in LAGS_ML:
            dx_tr_full = np.vstack([V5.circular_increments(reps[0]['angles'], tau), V5.circular_increments(reps[1]['angles'], tau)])
            dx_te = V5.circular_increments(reps[2]['angles'], tau)
            idx_sub = np.linspace(0, len(dx_tr_full) - 1, min(10000, len(dx_tr_full))).astype(int)
            dx_tr = dx_tr_full[idx_sub]
            S_te = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))
            frob_den = max(float(np.linalg.norm(S_te, 'fro')), 1e-12)
            row = {}
            for mname, amask in [('diagonal', adj_diag), ('banded', adj_band), ('contact_graph', adj_cont)]:
                Th = fit_cg(dx_tr, amask, lam=0.05)
                S_pr = sla.inv(Th)
                row[mname] = dict(
                    test_ll_per_d=round(gauss_ll_per_d(S_te, Th), 5),
                    rel_frob_err=round(float(np.linalg.norm(S_pr - S_te, 'fro') / frob_den), 4),
                )
            lw = LedoitWolf().fit(dx_tr)
            row['ledoit_wolf'] = dict(
                test_ll_per_d=round(gauss_ll_per_d(S_te, lw.precision_), 5),
                rel_frob_err=round(float(np.linalg.norm(lw.covariance_ - S_te, 'fro') / frob_den), 4),
            )
            S_raw = np.atleast_2d(np.cov(dx_tr, rowvar=False, ddof=1))
            S_dn = S_raw + 1e-4 * float(np.mean(np.diag(S_raw))) * np.eye(d)
            Th_dn = sla.inv(S_dn)
            row['dense'] = dict(
                test_ll_per_d=round(gauss_ll_per_d(S_te, Th_dn), 5),
                rel_frob_err=round(float(np.linalg.norm(S_dn - S_te, 'fro') / frob_den), 4),
            )
            per_lag[str(tau)] = row
            print(f"  tau={tau:3d}ps | CG={row['contact_graph']['test_ll_per_d']:+.4f} | Bd={row['banded']['test_ll_per_d']:+.4f} | LW={row['ledoit_wolf']['test_ll_per_d']:+.4f} | Dn={row['dense']['test_ll_per_d']:+.4f}", flush=True)
        ml[k] = dict(d=int(d), solvent=sol, per_lag_ps=per_lag)
    with open(p4, 'w') as f:
        json.dump(j4, f, indent=2)
    print("\nSaved updated v5_02 & v5_04 JSONs!")


if __name__ == '__main__':
    main()
