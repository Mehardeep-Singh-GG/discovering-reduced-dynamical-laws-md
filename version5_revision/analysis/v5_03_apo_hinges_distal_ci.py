#!/usr/bin/env python3
"""
version5_revision/analysis/v5_03_apo_hinges_distal_ci.py
========================================================
Phase 2D (Reviewer 2 Comment 4 & Q3):
  1. Recomputes AdK (4AKE open vs 1AKE closed) and MBP (1OMP open vs 1ANF closed)
     hinge localization metrics across ALL baselines (Cartesian ANM, apo MD Cartesian
     PCA, sequence strain gradient, contact-gated toroidal operator, apo MD toroidal
     operator) WITH 1,000-resample residue bootstrap 95% CIs on EVERY AUROC, PR-AUC,
     Precision@15, and Spearman rho (vs continuous crystallographic strain).
  2. Recomputes Ubiquitin, Lysozyme, and DHFR distal lagged-correlation metrics
     against held-out Rep 3 MD across ALL baselines (diagonal, sequence-banded,
     contact-gated) WITH 1,000-resample pair bootstrap 95% CIs, AND across multiple
     lag times tau in {5, 20, 50, 100} ps.
  3. Explicitly discloses that DHFR 1RX2 was simulated APO (folate & NADP+ stripped
     by PDBFixer.removeHeterogens(keepWater=False)), and notes transparently that
     R37's static contact-gated toroidal operator used heuristic couplings
     (-0.21, -0.59, -0.15) whereas apo_md_toroidal_operator is purely empirical.
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

sys.path.insert(0, os.path.join(V5.V4_DIR, 'analysis'))
import r37_allosteric_hinges_adk_mbp_v4 as R37


def _gdrive_loader(key, verify_hash=True, max_frames_per_rep=None, load_3d=False, prefer_v3=False):
    sol, reps = V5.load_v4_archived_replicas(key, max_frames_per_rep=max_frames_per_rep, load_3d=load_3d)
    return reps


R37.C4.load_atlas_replicas_v4 = _gdrive_loader


def bootstrap_hinge_metrics(y_true, scores, cont_strain, n_boot=1000, seed=42):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    cont_strain = np.asarray(cont_strain, dtype=np.float64)
    n = len(y_true)
    if len(np.unique(y_true)) < 2:
        return {}

    def metrics_once(idx):
        yb = y_true[idx]
        sb = scores[idx]
        if len(np.unique(yb)) < 2:
            return None
        auroc = float(roc_auc_score(yb, sb))
        prauc = float(average_precision_score(yb, sb))
        top15 = np.argsort(sb)[::-1][:15]
        p15 = float(np.mean(yb[top15]))
        return auroc, prauc, p15

    base = metrics_once(np.arange(n))
    rho, pval = stats.spearmanr(scores, cont_strain)
    rng = np.random.default_rng(seed)
    aurocs, praucs, p15s, rhos = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = metrics_once(idx)
        if m is not None:
            aurocs.append(m[0])
            praucs.append(m[1])
            p15s.append(m[2])
            r_b = stats.spearmanr(scores[idx], cont_strain[idx]).statistic
            if np.isfinite(r_b):
                rhos.append(float(r_b))

    return dict(
        n_residues=int(n),
        auroc=round(base[0], 4),
        auroc_ci95=[round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)],
        pr_auc=round(base[1], 4),
        pr_auc_ci95=[round(float(np.percentile(praucs, 2.5)), 4), round(float(np.percentile(praucs, 97.5)), 4)],
        precision_at_15=round(base[2], 4),
        precision_at_15_ci95=[round(float(np.percentile(p15s, 2.5)), 4), round(float(np.percentile(p15s, 97.5)), 4)],
        spearman_rho_vs_strain=round(float(rho), 4),
        spearman_p=float(pval),
        spearman_ci95=[round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)],
    )


def bootstrap_corr_metrics(y_true, y_pred, n_boot=1000, seed=42):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    sp = float(stats.spearmanr(y_pred, y_true).statistic)
    pe = float(stats.pearsonr(y_pred, y_true).statistic)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    rng = np.random.default_rng(seed)
    sps, pes, rmses = [], [], []
    b_size = min(n, 4000)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=b_size)
        s_b = stats.spearmanr(y_pred[idx], y_true[idx]).statistic
        p_b = stats.pearsonr(y_pred[idx], y_true[idx]).statistic
        if np.isfinite(s_b):
            sps.append(float(s_b))
        if np.isfinite(p_b):
            pes.append(float(p_b))
        rmses.append(float(np.sqrt(np.mean((y_pred[idx] - y_true[idx]) ** 2))))
    return dict(
        n_pairs=int(n),
        spearman_r=round(sp, 4),
        spearman_ci95=[round(float(np.percentile(sps, 2.5)), 4), round(float(np.percentile(sps, 97.5)), 4)],
        pearson_r=round(pe, 4),
        pearson_ci95=[round(float(np.percentile(pes, 2.5)), 4), round(float(np.percentile(pes, 97.5)), 4)],
        rmse=round(rmse, 5),
        rmse_ci95=[round(float(np.percentile(rmses, 2.5)), 5), round(float(np.percentile(rmses, 97.5)), 5)],
    )


def lagged_corr_matrix(U, lag):
    X0 = U[:-lag] - np.mean(U[:-lag], axis=0, keepdims=True)
    X1 = U[lag:] - np.mean(U[lag:], axis=0, keepdims=True)
    s0 = np.maximum(np.std(X0, axis=0, keepdims=True), 1e-10)
    s1 = np.maximum(np.std(X1, axis=0, keepdims=True), 1e-10)
    C = (X0 / s0).T @ (X1 / s1) / len(X0)
    return 0.5 * (np.abs(C) + np.abs(C.T))


def precision_gate(Sigma, adj_mask, lam=0.05):
    d = Sigma.shape[0]
    S_reg = Sigma + lam * np.mean(np.diag(Sigma)) * np.eye(d)
    Theta = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        nbrs = np.where(adj_mask[i])[0]
        if len(nbrs) == 0:
            Theta[i, i] = 1.0 / max(S_reg[i, i], 1e-10)
        else:
            S_nn = S_reg[np.ix_(nbrs, nbrs)]
            s_ni = S_reg[nbrs, i]
            beta = np.linalg.solve(S_nn, s_ni)
            resid_var = max(float(S_reg[i, i] - s_ni @ beta), 1e-8)
            Theta[i, i] = 1.0 / resid_var
            Theta[i, nbrs] = -beta / resid_var
    Theta = 0.5 * (Theta + Theta.T)
    ev_min = float(np.min(np.linalg.eigvalsh(Theta)))
    if ev_min < 1e-6:
        Theta += (1e-6 - ev_min) * np.eye(d)
    return Theta


def main():
    print("=" * 72)
    print("V5-03: Apo Hinge & Distal Correlation Bootstrap 95% CIs + Multi-Lag Audit")
    print("=" * 72)

    hinges_out = {}
    for sys_key, cfg in R37.SYSTEMS_CONFIG.items():
        print(f"\n[Hinge CI] {sys_key.upper()}", flush=True)
        open_p = cfg['open_pdb']
        closed_p = cfg['closed_pdb']
        res_gt, d_theta, d_theta_sm, y_xtal = R37.compute_ground_truth_crystallographic_strain(open_p, closed_p)
        res_anm, disp_anm, strain_anm = R37.compute_anm_normal_modes(open_p, rc=1.20, n_modes=4)
        res_tor, sc_tor = R37.compute_toroidal_slow_modes(open_p, rc=0.85)
        res_md, sc_cart_pca, sc_md_tor, n_md_frames = R37.compute_apo_md_hinge_scores(sys_key, open_p, rc=0.85)

        # Intersect common residue numbers cleanly
        common = sorted(set(res_gt) & set(res_anm) & set(res_tor) & set(res_md))
        idx_gt = [int(np.where(res_gt == r)[0][0]) for r in common]
        idx_anm = [int(np.where(res_anm == r)[0][0]) for r in common]
        idx_tor = [int(np.where(res_tor == r)[0][0]) for r in common]
        idx_md = [int(np.where(res_md == r)[0][0]) for r in common]

        y_x = y_xtal[idx_gt]
        dt_s = d_theta_sm[idx_gt]
        y_dyn = np.array([1 if r in R37.DYNDOM_HINGES[sys_key] else 0 for r in common], dtype=int)

        preds = {
            'cartesian_anm_displacement': disp_anm[idx_anm, 0] + disp_anm[idx_anm, 1],
            'apo_md_cartesian_pca': sc_cart_pca[idx_md],
            'sequence_strain_gradient': strain_anm[idx_anm, 0] + strain_anm[idx_anm, 1],
            'contact_gated_toroidal_operator_static': sc_tor[idx_tor],
            'apo_md_toroidal_operator': sc_md_tor[idx_md],
        }

        res_xtal, res_dyn = {}, {}
        for name, sc in preds.items():
            res_xtal[name] = bootstrap_hinge_metrics(y_x, sc, dt_s, n_boot=1000, seed=42)
            res_dyn[name] = bootstrap_hinge_metrics(y_dyn, sc, dt_s, n_boot=1000, seed=42)
            print(f"  {name:38s} | Xtal AUROC={res_xtal[name]['auroc']:.3f} {res_xtal[name]['auroc_ci95']} | PR={res_xtal[name]['pr_auc']:.3f} | P@15={res_xtal[name]['precision_at_15']:.2f} | Dyn AUROC={res_dyn[name]['auroc']:.3f} {res_dyn[name]['auroc_ci95']}", flush=True)

        hinges_out[sys_key] = dict(
            n_residues=int(len(common)),
            n_apo_md_frames=int(n_md_frames),
            n_xtal_top15=int(y_x.sum()),
            n_dyndom=int(y_dyn.sum()),
            eval_vs_crystallographic_strain=res_xtal,
            eval_vs_dyndom=res_dyn,
            winner_xtal_auroc=max(res_xtal, key=lambda k: res_xtal[k]['auroc']),
            winner_xtal_pr_auc=max(res_xtal, key=lambda k: res_xtal[k]['pr_auc']),
            winner_dyndom_auroc=max(res_dyn, key=lambda k: res_dyn[k]['auroc']),
            note_static_operator='contact_gated_toroidal_operator_static uses fixed template couplings (-0.21, -0.59, -0.15) from R37; apo_md_toroidal_operator is purely empirical from apo MD.',
        )

    # ── Part 2: Distal Lagged Correlations (Ubiquitin, Lysozyme, DHFR) ─────────
    distal_out = {}
    for sys_key in ('ubiquitin', 'lysozyme', 'dhfr'):
        print(f"\n[Distal CI + Multi-Lag] {sys_key.upper()}", flush=True)
        sol, reps = V5.load_v4_archived_replicas(sys_key, load_3d=False)
        meta = V5.dihedral_meta(sys_key)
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
        adj_cont = adj_band | V5.contact_matrix_from_pdb(sys_key, cutoff_nm=0.65, min_seq_sep=4)

        Theta_diag = precision_gate(Sigma_tr, adj_diag, lam=0.05)
        Theta_band = precision_gate(Sigma_tr, adj_band, lam=0.05)
        Theta_cont = precision_gate(Sigma_tr, adj_cont, lam=0.05)

        per_lag = {}
        for tau in (5, 20, 50, 100):
            C_te = lagged_corr_matrix(U_te, lag=tau)
            y_te = C_te[tri_mask]

            lag_res = {}
            for mname, Th in [('diagonal', Theta_diag), ('banded', Theta_band), ('contact_gated', Theta_cont)]:
                A = -D1_tr @ Th
                P = sla.expm(tau * A)
                S_pred = sla.inv(Th)
                C_lag = P @ S_pred
                sd = np.sqrt(np.maximum(np.diag(S_pred), 1e-12))
                R_lag = 0.5 * (np.abs(C_lag / np.outer(sd, sd)) + np.abs((C_lag / np.outer(sd, sd)).T))
                y_pr = R_lag[tri_mask]
                lag_res[mname] = bootstrap_corr_metrics(y_te, y_pr, n_boot=1000, seed=42)

            C_tr = lagged_corr_matrix(U_tr, lag=tau)
            lag_res['md_train_to_test_ceiling'] = bootstrap_corr_metrics(y_te, C_tr[tri_mask], n_boot=1000, seed=42)

            winner_sp = max(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['spearman_r'])
            winner_pe = max(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['pearson_r'])
            winner_rmse = min(('diagonal', 'banded', 'contact_gated'), key=lambda k: lag_res[k]['rmse'])
            per_lag[str(tau)] = dict(
                models=lag_res,
                winner_spearman=winner_sp,
                winner_pearson=winner_pe,
                winner_rmse=winner_rmse,
            )
            print(f"  tau={tau:3d}ps | Diag r_s={lag_res['diagonal']['spearman_r']:.3f} | Band r_s={lag_res['banded']['spearman_r']:.3f} | CG r_s={lag_res['contact_gated']['spearman_r']:.3f} {lag_res['contact_gated']['spearman_ci95']} | MD ceil={lag_res['md_train_to_test_ceiling']['spearman_r']:.3f} | win_sp={winner_sp} win_pe={winner_pe}", flush=True)

        distal_out[sys_key] = dict(
            d=int(d),
            solvent_v4=sol,
            dhfr_ligand_status='APO_ONLY_folate_and_NADP+_stripped_in_PDBFixer' if sys_key == 'dhfr' else 'apo',
            n_distal_pairs=int(tri_mask.sum()),
            per_lag_ps=per_lag,
        )

    out_path = os.path.join(V5.V5_RES, 'v5_03_apo_hinges_distal_ci.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_03_apo_hinges_distal_ci',
            n_bootstrap=1000,
            dhfr_prep_disclosure='folate and NADP+ ligands from crystal structure 1RX2 were removed by PDBFixer.removeHeterogens(keepWater=False); all enzyme runs are strictly APO.',
            hinges=hinges_out,
            distal_correlations=distal_out,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
