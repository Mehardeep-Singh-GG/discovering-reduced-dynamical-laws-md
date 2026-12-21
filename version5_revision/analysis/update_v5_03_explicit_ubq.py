#!/usr/bin/env python3
"""
version5_revision/analysis/update_v5_03_explicit_ubq.py
=======================================================
Updates v5_03_apo_hinges_distal_ci.json so `distal_correlations['ubiquitin']`
uses the uniform explicit-solvent TIP3P-FB 3x20 ns Ubiquitin ensemble
(keeping the old implicit OBC2 Ubiquitin archived under `ubiquitin_implicit_obc2`
and keeping verified explicit Lysozyme, DHFR, AdK, and MBP untouched!).
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import v5_lib as V5
import v5_03_apo_hinges_distal_ci as V503


def main():
    json_path = os.path.join(V5.V5_RES, 'v5_03_apo_hinges_distal_ci.json')
    data = json.load(open(json_path))
    dc = data['distal_correlations']

    if 'ubiquitin_implicit_obc2' not in dc and dc['ubiquitin']['solvent_v4'] == 'implicit_obc2_v3':
        dc['ubiquitin_implicit_obc2'] = dc['ubiquitin']

    sol, reps = V5.load_v5_explicit_replicas('ubiquitin', load_3d=False)
    meta = V5.dihedral_meta('ubiquitin')
    d = meta['d']
    U_reps, _ = V5.dpca_plus_unwrap([r['angles'] for r in reps])
    U_tr = np.vstack(U_reps[:2])
    U_te = U_reps[2]
    ang_tr = [reps[0]['angles'], reps[1]['angles']]
    Sigma_tr = np.cov(U_tr, rowvar=False, ddof=1)
    D1_tr = V5.diffusion_from_reps(ang_tr, lag=1)

    res_idx = meta['all_res']
    distal_mask = np.abs(res_idx[:, None] - res_idx[None, :]) >= 10
    tri_mask = np.triu(distal_mask, k=1)

    adj_diag = np.zeros((d, d), dtype=bool)
    adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
    adj_cont = adj_band | V5.contact_matrix_from_pdb('ubiquitin', cutoff_nm=0.65, min_seq_sep=4)

    Theta_diag = V503.precision_gate(Sigma_tr, adj_diag, lam=0.05)
    Theta_band = V503.precision_gate(Sigma_tr, adj_band, lam=0.05)
    Theta_cont = V503.precision_gate(Sigma_tr, adj_cont, lam=0.05)

    per_lag = {}
    print(f"[Explicit TIP3P-FB Ubiquitin 3x20 ns] d={d}, n_distal={int(tri_mask.sum())}")
    for tau in (5, 20, 50, 100):
        C_te = V503.lagged_corr_matrix(U_te, lag=tau)
        y_te = C_te[tri_mask]
        lag_res = {}
        for mname, Th in [('diagonal', Theta_diag), ('banded', Theta_band), ('contact_gated', Theta_cont)]:
            A = -D1_tr @ Th
            P = sla.expm(tau * A)
            S_pred = sla.inv(Th)
            C_lag = P @ S_pred
            sd = np.sqrt(np.maximum(np.diag(S_pred), 1e-12))
            R_lag = 0.5 * (np.abs(C_lag / np.outer(sd, sd)) + np.abs((C_lag / np.outer(sd, sd)).T))
            lag_res[mname] = V503.bootstrap_corr_metrics(y_te, R_lag[tri_mask], n_boot=1000, seed=42)
        C_tr = V503.lagged_corr_matrix(U_tr, lag=tau)
        lag_res['md_train_to_test_ceiling'] = V503.bootstrap_corr_metrics(y_te, C_tr[tri_mask], n_boot=1000, seed=42)
        w_sp = max(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['spearman_r'])
        w_pe = max(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['pearson_r'])
        w_rm = min(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['rmse'])
        per_lag[str(tau)] = dict(models=lag_res, winner_spearman=w_sp, winner_pearson=w_pe, winner_rmse=w_rm)
        print(
            f"  tau={tau:3d}ps | Diag r_s={lag_res['diagonal']['spearman_r']:+.3f} "
            f"| Band r_s={lag_res['banded']['spearman_r']:+.3f} "
            f"| CG r_s={lag_res['contact_gated']['spearman_r']:+.3f} {lag_res['contact_gated']['spearman_ci95']} "
            f"| MD ceil={lag_res['md_train_to_test_ceiling']['spearman_r']:+.3f} "
            f"| win_sp={w_sp} win_pe={w_pe}"
        )

    dc['ubiquitin'] = dict(
        d=int(d),
        solvent_v4=sol,
        dhfr_ligand_status='apo',
        n_distal_pairs=int(tri_mask.sum()),
        per_lag_ps=per_lag,
    )
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Updated -> {json_path}")


if __name__ == '__main__':
    main()
