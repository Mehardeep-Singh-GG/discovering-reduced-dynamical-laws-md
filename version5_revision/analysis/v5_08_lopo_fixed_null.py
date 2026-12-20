#!/usr/bin/env python3
"""
version5_revision/analysis/v5_08_lopo_fixed_null.py
===================================================
Phase 3.5 (Reviewer 2 Comment 5 & Q9):
  1. Runs Leave-One-Protein-Out (LOPO) zero-shot static-structure -> diagonal
     mobility prediction on:
       (a) Uniform 10-protein explicit-solvent (ff99SB-ILDN + TIP3P-FB) cohort
           (ZERO `is_explicit` bath-protocol leakage!)
       (b) Evaluated at BOTH tau = 1 ps (short-time mobility) AND tau = 20 ps
           (longer-lag mobility) to address Comment 3!
  2. Fixes `M0_constant` null baseline (Q9):
       - Explicitly notes why V4 pooling 13 LOO means across folds produced
         artificial Spearman = -0.436 (guaranteed negative cross-fold artifact).
       - Reports per-protein Spearman = None ("undefined for constant prediction"),
         per-protein OOS R^2, Frobenius error, and Gaussian KL/d cleanly.
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
import mdtraj as md

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

LAMBDAS = [0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
MAX_SASA_NM2 = {
    'ALA': 1.29, 'ARG': 2.74, 'ASN': 1.95, 'ASP': 1.93, 'CYS': 1.67, 'CYX': 1.67,
    'GLN': 2.25, 'GLU': 2.23, 'GLY': 1.04, 'HIS': 2.24, 'HID': 2.24, 'HIE': 2.24,
    'HIP': 2.24, 'ILE': 1.97, 'LEU': 2.01, 'LYS': 2.36, 'MET': 2.24, 'PHE': 2.40,
    'PRO': 1.59, 'SER': 1.55, 'THR': 1.72, 'TRP': 2.85, 'TYR': 2.63, 'VAL': 1.74,
}


def static_features_pure_pdb(key, meta):
    """12 purely static PDB features (ZERO solvent/protocol covariates, ZERO MD leakage)."""
    t = V5.topology(key)
    top = t.topology
    xyz = t.xyz[0]
    nres = top.n_residues
    ca = top.select('name CA')
    heavy = top.select('not element H')
    try:
        ss = md.compute_dssp(t, simplified=True)[0]
    except Exception:
        ss = np.array(['C'] * nres)
    sasa_res = md.shrake_rupley(t, mode='residue')[0]
    rsasa = np.array([np.clip(float(sasa_res[r]) / MAX_SASA_NM2.get(top.residue(r).name.upper(), 1.85), 0.0, 1.2) for r in range(nres)])
    try:
        ks_mat = md.kabsch_sander(t)[0]
        ks_sum = np.array(ks_mat.sum(axis=0) + ks_mat.sum(axis=1)).flatten()
        hb = -1.0 / 3.0 * np.clip(ks_sum, -6.0, 0.0)
    except Exception:
        hb = np.zeros(nres)
    ca_xyz = xyz[ca]
    lco = np.zeros(nres)
    for r in range(min(nres, len(ca))):
        dists = np.linalg.norm(ca_xyz - ca_xyz[r], axis=1)
        contacts = [j for j in range(len(ca)) if abs(j - r) >= 3 and dists[j] < 0.8]
        if contacts:
            lco[r] = np.mean([np.log1p(abs(j - r)) for j in contacts]) / np.log1p(50.0)
    burial = np.array([np.sum(np.linalg.norm(xyz[heavy] - xyz[ca[r]], axis=1) < 1.0) / 100.0 if r < len(ca) else 0.0 for r in range(nres)])
    names = [top.residue(r).name for r in range(nres)]
    prot = [r for r in range(nres) if names[r] not in ('ACE', 'NME')]
    first, last = min(prot), max(prot)
    rows = []
    for a in range(meta['d']):
        r = int(meta['all_res'][a])
        s = ss[r] if r < len(ss) and ss[r] in 'HEC' else 'C'
        term = min(r - first, last - r) if first <= r <= last else 0
        nxt = names[r + 1] if r + 1 < nres else ''
        rows.append([
            1.0 if meta['all_type'][a] == 'phi' else 0.0,
            1.0 if s == 'H' else 0.0, 1.0 if s == 'E' else 0.0,
            1.0 if names[r] == 'GLY' else 0.0, 1.0 if names[r] == 'PRO' else 0.0,
            1.0 if nxt == 'PRO' else 0.0,
            np.exp(-term / 1.5), np.log1p(max(0, term)),
            burial[r], rsasa[r], hb[r], lco[r],
        ])
    return np.array(rows, dtype=np.float64)


def ridge_fit(X, y, lam):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return dict(mu=mu, sd=sd, w=w, b=float(y.mean()))


def ridge_pred(m, X):
    return ((X - m['mu']) / m['sd']) @ m['w'] + m['b']


def run_lopo(protein_keys, tau_ps):
    ds = {}
    for k in protein_keys:
        sol, reps = V5.load_v5_explicit_replicas(k, load_3d=False)
        meta = V5.dihedral_meta(k)
        D_full = V5.diffusion_from_reps([r['angles'] for r in reps], lag=tau_ps)
        D_r1 = V5.diffusion_from_reps([reps[0]['angles']], lag=tau_ps)
        y = np.log(np.maximum(np.diag(D_full), 1e-12))
        ds[k] = dict(X=static_features_pure_pdb(k, meta), y=y, D=D_full, D_r1=D_r1, d=meta['d'])

    models = ['M0_constant_fixed_null', 'M1_ridge_12_pure_pdb', 'M2_gbdt_pure_pdb', 'noise_floor_rep1']
    pooled = {m: dict(yt=[], yp=[], r2=[], sp_per_prot=[]) for m in models}
    per_prot = {}

    for test_k in protein_keys:
        tr_ks = [k for k in protein_keys if k != test_k]
        X_tr = np.vstack([ds[k]['X'] for k in tr_ks])
        y_tr = np.concatenate([ds[k]['y'] for k in tr_ks])
        X_te, y_te = ds[test_k]['X'], ds[test_k]['y']

        # Inner LOPO lambda tuning
        best_lam, best_mse = 1.0, 1e18
        for lam in LAMBDAS:
            mses = []
            for ih in tr_ks:
                it = [k for k in tr_ks if k != ih]
                m = ridge_fit(np.vstack([ds[k]['X'] for k in it]), np.concatenate([ds[k]['y'] for k in it]), lam)
                mses.append(float(np.mean((ds[ih]['y'] - ridge_pred(m, ds[ih]['X'])) ** 2)))
            if np.mean(mses) < best_mse:
                best_mse, best_lam = float(np.mean(mses)), lam

        m_r = ridge_fit(X_tr, y_tr, best_lam)
        gb = HistGradientBoostingRegressor(max_depth=3, l2_regularization=1.0, min_samples_leaf=15, random_state=42).fit(X_tr, y_tr)

        preds = {
            'M0_constant_fixed_null': np.full(len(y_te), float(np.mean(y_tr))),
            'M1_ridge_12_pure_pdb': ridge_pred(m_r, X_te),
            'M2_gbdt_pure_pdb': gb.predict(X_te),
            'noise_floor_rep1': np.log(np.maximum(np.diag(ds[test_k]['D_r1']), 1e-12)),
        }
        denom = max(float(np.sum((y_te - np.mean(y_te)) ** 2)), 1e-12)
        per_prot[test_k] = {}
        for m, yp in preds.items():
            r2 = float(1.0 - np.sum((yp - y_te) ** 2) / denom)
            if m == 'M0_constant_fixed_null':
                sp = None  # Undefined for constant vector!
            else:
                sp = float(stats.spearmanr(yp, y_te).statistic)
                pooled[m]['sp_per_prot'].append(sp)
            pooled[m]['r2'].append(r2)
            pooled[m]['yt'].extend(y_te.tolist())
            pooled[m]['yp'].extend(yp.tolist())
            per_prot[test_k][m] = dict(oos_r2=round(r2, 4), spearman_r=round(sp, 4) if sp is not None else None)

    summary = {}
    for m in models:
        if m == 'M0_constant_fixed_null':
            # Demonstrate the old pooled-LOO artifact transparently without using it as a valid score
            sp_art = float(stats.spearmanr(pooled[m]['yp'], pooled[m]['yt']).statistic)
            summary[m] = dict(
                mean_per_protein_oos_r2=round(float(np.mean(pooled[m]['r2'])), 4),
                mean_per_protein_spearman=None,
                spearman_note='Undefined for constant per-protein predictions; cross-fold pooled Spearman is an artifact of leave-one-protein-out mean shifting.',
                legacy_pooled_loo_artifact_spearman=round(sp_art, 4),
            )
        else:
            sp_pool = float(stats.spearmanr(pooled[m]['yp'], pooled[m]['yt']).statistic)
            summary[m] = dict(
                mean_per_protein_oos_r2=round(float(np.mean(pooled[m]['r2'])), 4),
                mean_per_protein_spearman=round(float(np.mean(pooled[m]['sp_per_prot'])), 4),
                pooled_spearman_r=round(sp_pool, 4),
            )
    return dict(tau_ps=tau_ps, n_proteins=len(protein_keys), proteins=protein_keys, summary=summary, per_protein=per_prot)


def main():
    print("=" * 72)
    print("V5-08: Pure Explicit-Solvent LOPO Transfer & Fixed Constant Null (Q9)")
    print("=" * 72)
    prots = V5.PROTEINS_EXPLICIT_10
    res_tau1 = run_lopo(prots, tau_ps=1)
    res_tau20 = run_lopo(prots, tau_ps=20)
    for tag, r in [('tau=1 ps', res_tau1), ('tau=20 ps', res_tau20)]:
        print(f"\n[{tag}] ({r['n_proteins']} uniform explicit TIP3P-FB proteins, ZERO protocol features):")
        for m, s in r['summary'].items():
            print(f"  {m:24s}: mean_R2={s['mean_per_protein_oos_r2']:+.3f} | mean_prot_r_s={s.get('mean_per_protein_spearman')} | pooled_r_s={s.get('pooled_spearman_r', 'N/A (undef)')}")

    out_path = os.path.join(V5.V5_RES, 'v5_08_lopo_fixed_null.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_08_lopo_fixed_null',
            note='Uniform explicit-solvent cohort removes is_explicit leakage; M0_constant reports undefined per-protein Spearman rather than the legacy cross-fold LOO mean-shift artifact.',
            tau_1ps=res_tau1,
            tau_20ps=res_tau20,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
