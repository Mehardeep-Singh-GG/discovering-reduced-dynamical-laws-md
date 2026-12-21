#!/usr/bin/env python3
"""
version7_revision/analysis/v7_01_true_dag_cholesky_benchmark.py
================================================================
Exact Theorem S2 benchmark: True Sparse Directed Acyclic Contact-Graph
Cholesky precision estimator for explicit-solvent protein dihedral dynamics.

Strictly read-only with respect to version4_godtier/, manuscripts/, and Google Drive.
Computes all quantities directly from the real explicit-solvent trajectories on disk
via version5_revision/lib/v5_lib.py. Zero new MD simulations. Zero hardcoded empirical arrays.

Sections saved to version7_revision/results/v7_01_true_dag_cholesky_benchmark.json:
  1. primary_10_proteins_lag1ps   (all 10 explicit proteins, tau=1 ps, 8 estimators,
                                   real tracemalloc peak RAM, exact CSR stored bytes,
                                   20-block paired bootstrap, MBP & AdK summary ratios)
  2. multilag_8_proteins          (8 proteins x 5 lags, 5 estimators, LL & rel-Frob,
                                   20-block paired bootstrap on 6 larger proteins)
  3. loro_3fold_cv_6_proteins     (6 proteins, 3-fold LORO CV at tau=1 ps, 5 estimators)
  4. ou_discrepancy_dag           (7 proteins x 5 lags, exact FDT-consistent DAG Cholesky
                                   OU vs dense empirical FDT OU vs MD vs linear 2*tau*D)
  5. ast_screen_12_scripts        (AST literal-array audit of v5_01..v5_09, v6_01, v6_02, v7_01)
"""
import ast
import gc
import glob
import json
import math
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from sklearn.covariance import GraphicalLasso, LedoitWolf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V5_ANALYSIS = os.path.join(ROOT, 'version5_revision', 'analysis')
V6_ANALYSIS = os.path.join(ROOT, 'version6_revision', 'analysis')
V7_DIR = os.path.join(ROOT, 'version7_revision')
V7_ANALYSIS = os.path.join(V7_DIR, 'analysis')
V7_RES = os.path.join(V7_DIR, 'results')
os.makedirs(V7_RES, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, 'version5_revision', 'lib'))
import v5_lib as V5

PRIMARY_CUTOFF_NM = 0.65
PRIMARY_10 = list(V5.PROTEINS_EXPLICIT_10)  # chignolin..mbp
MULTILAG_8 = ['chignolin', 'trpcage', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
LARGER_6 = ['gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
OU_7 = ['chignolin', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
LAGS_PS = [1, 5, 20, 50, 100]
N_SUB_TRAIN = 10000
N_BLOCKS = 20
N_BOOT = 2000
BOOT_SEED = 42


# ── Utilities ─────────────────────────────────────────────────────────────────

def assert_no_nonfinite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")


def rfloat(x, nd=6):
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float encountered during rounding: {v!r}")
    return round(v, nd)


def subsample_indices(n, n_max=N_SUB_TRAIN):
    if n <= n_max:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, n_max).astype(np.int64)


def build_graphs(key, cutoff_nm=PRIMARY_CUTOFF_NM):
    meta = V5.dihedral_meta(key)
    d = int(meta['d'])
    res_idx = meta['all_res']
    adj_band = (np.abs(res_idx[:, None] - res_idx[None, :]) <= 2) & (~np.eye(d, dtype=bool))
    adj_cont = adj_band | V5.contact_matrix_from_pdb(key, cutoff_nm=cutoff_nm, min_seq_sep=4)
    parents_band = [np.where(adj_band[i, :i])[0].astype(np.int32) for i in range(d)]
    parents_cont = [np.where(adj_cont[i, :i])[0].astype(np.int32) for i in range(d)]
    parents_empty = [np.empty(0, dtype=np.int32) for _ in range(d)]
    return meta, adj_band, adj_cont, parents_empty, parents_band, parents_cont


# ── Exact Theorem S2 Estimator (Zero Dense d x d Allocation) ──────────────────

def fit_dag_cholesky(X_tr, parents, lam=1e-4):
    """
    Exact Theorem S2: True sparse Directed Acyclic Contact-Graph Cholesky precision.
      pa(i) = {j < i : (i, j) in E}
      L = I - B (unit lower-triangular CSR), D_eps = diag(sigma2), Omega = L^T D_eps^{-1} L.
    Zero dense d x d covariance allocation, zero dense d x d precision allocation,
    zero full n x d matrix copy, zero eigvalsh, zero slogdet.
    """
    n, d = X_tr.shape
    denom = float(n - 1)
    mu = np.mean(X_tr, axis=0)
    sigma2 = np.empty(d, dtype=np.float64)

    rows = []
    cols = []
    vals = []

    for i in range(d):
        yi = X_tr[:, i] - mu[i]
        var_i = float(np.dot(yi, yi)) / denom
        pa = parents[i]
        k = len(pa)
        if k == 0:
            s2 = var_i
        else:
            Xp = X_tr[:, pa] - mu[pa]
            G = (Xp.T @ Xp) / denom
            if lam > 0.0:
                Gr = (1.0 - lam) * G
                diag_idx = np.arange(k)
                Gr[diag_idx, diag_idx] += lam * np.diag(G)
                rhs = (1.0 - lam) * ((Xp.T @ yi) / denom)
            else:
                Gr = G
                rhs = (Xp.T @ yi) / denom
            b = np.linalg.solve(Gr, rhs)
            s2 = var_i - float(np.dot(b, rhs))
            rows.extend([i] * k)
            cols.extend(pa.tolist())
            vals.extend((-b).tolist())
        sigma2[i] = s2 if s2 > 1e-8 else 1e-8
        rows.append(i)
        cols.append(i)
        vals.append(1.0)

    L = sp.csr_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(d, d),
    )
    L.sum_duplicates()
    L.sort_indices()
    return L, sigma2, mu


def fit_diagonal_only(X_tr):
    """Exact diagonal Gaussian baseline (no parents, lam=0.0)."""
    n, d = X_tr.shape
    denom = float(n - 1)
    mu = np.mean(X_tr, axis=0)
    sigma2 = np.empty(d, dtype=np.float64)
    for i in range(d):
        yi = X_tr[:, i] - mu[i]
        v = float(np.dot(yi, yi)) / denom
        sigma2[i] = v if v > 1e-8 else 1e-8
    L = sp.csr_matrix(
        (
            np.ones(d, dtype=np.float64),
            (np.arange(d, dtype=np.int32), np.arange(d, dtype=np.int32)),
        ),
        shape=(d, d),
    )
    return L, sigma2, mu


def fit_sym_nbhd(X_tr, adj_mask, lam=0.05):
    """Legacy symmetrized nodewise neighborhood regression matching v5_05 exactly."""
    mu = np.mean(X_tr, axis=0)
    S = np.atleast_2d(np.cov(X_tr, rowvar=False, ddof=1))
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
    return Th, mu


def fit_dense_1e4(X_tr):
    mu = np.mean(X_tr, axis=0)
    S_raw = np.atleast_2d(np.cov(X_tr, rowvar=False, ddof=1))
    d = S_raw.shape[0]
    S_dn = S_raw + 1e-4 * float(np.mean(np.diag(S_raw))) * np.eye(d)
    Th_dn = sla.inv(S_dn)
    Th_dn = 0.5 * (Th_dn + Th_dn.T)
    return Th_dn, S_dn, mu


def fit_ledoit_wolf(X_tr):
    mu = np.mean(X_tr, axis=0)
    lw = LedoitWolf().fit(X_tr)
    Th_lw = 0.5 * (lw.precision_ + lw.precision_.T)
    return Th_lw, lw.covariance_, mu


def fit_graphical_lasso(X_tr, alpha=0.02, max_iter=150):
    mu = np.mean(X_tr, axis=0)
    sd_tr = np.maximum(np.std(X_tr, axis=0), 1e-8)
    gl = GraphicalLasso(alpha=alpha, max_iter=max_iter).fit(X_tr / sd_tr)
    scale = np.outer(sd_tr, sd_tr)
    Th_gl = 0.5 * (gl.precision_ / scale + (gl.precision_ / scale).T)
    S_gl = 0.5 * (gl.covariance_ * scale + (gl.covariance_ * scale).T)
    # Validate strict PD via Cholesky before returning
    _ = np.linalg.cholesky(Th_gl)
    return Th_gl, S_gl, mu


# ── Exact Cholesky-Based Framewise Log-Likelihood (Zero slogdet!) ─────────────

def framewise_ll_dag(X_te, L, sigma2, mu_shift):
    """Exact framewise log-likelihood per d using unit lower-triangular L and sigma2."""
    d = len(sigma2)
    Xc = X_te - mu_shift if mu_shift is not None else X_te
    Z = Xc @ L.T
    logdet_om = -float(np.sum(np.log(sigma2)))
    quad = np.sum((Z * Z) / sigma2, axis=1)
    return 0.5 * (logdet_om - quad - d * math.log(2.0 * math.pi)) / d


def framewise_ll_precision_chol(X_te, L_om, mu_shift):
    """Exact framewise log-likelihood per d from lower Cholesky L_om of Omega."""
    d = L_om.shape[0]
    Xc = X_te - mu_shift if mu_shift is not None else X_te
    Z = Xc @ L_om
    logdet_om = 2.0 * float(np.sum(np.log(np.diag(L_om))))
    quad = np.sum(Z * Z, axis=1)
    return 0.5 * (logdet_om - quad - d * math.log(2.0 * math.pi)) / d


def measure_time_and_peak_ram(fit_fn, n_time_runs=3):
    """Measure median wall-clock time (without tracemalloc overhead) and
    real peak heap allocation in KB strictly around fit_fn() via tracemalloc."""
    times = []
    out = None
    for _ in range(n_time_runs):
        t0 = time.perf_counter()
        out = fit_fn()
        times.append(time.perf_counter() - t0)
    fit_time_s = float(np.median(times))

    del out
    gc.collect()
    tracemalloc.start()
    out = fit_fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_kb = float(peak_bytes) / 1024.0
    return out, fit_time_s, peak_ram_kb


def implied_cov_from_dag(L, sigma2):
    """Exact Omega^{-1} = L^{-1} D_eps L^{-T} via triangular solve (called ONLY after timing/RAM!)."""
    d = len(sigma2)
    Linv = sla.solve_triangular(L.toarray(), np.eye(d, dtype=np.float64), lower=True)
    Sig = (Linv * sigma2) @ Linv.T
    return 0.5 * (Sig + Sig.T)


def rel_frob(A, B):
    return float(np.linalg.norm(A - B, 'fro') / max(float(np.linalg.norm(B, 'fro')), 1e-15))


def csr_dag_stored_kb(L, sigma2):
    return float(L.data.nbytes + L.indices.nbytes + L.indptr.nbytes + sigma2.nbytes) / 1024.0


# ── Paired 20-Block Bootstrap ─────────────────────────────────────────────────

def paired_block_bootstrap(ll_cg, ll_base, n_blocks=N_BLOCKS, n_boot=N_BOOT, seed=BOOT_SEED):
    diff = ll_cg - ll_base
    blocks = np.array_split(diff, n_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks], dtype=np.float64)
    mean_diff = float(np.mean(block_means))
    blocks_cg_wins = int(np.sum(block_means > 0.0))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_means = np.mean(block_means[idx], axis=1)
    ci95 = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    n_le = int(np.sum(boot_means <= 0.0))
    n_ge = int(np.sum(boot_means >= 0.0))
    # Two-sided bootstrap p-value with +1/(B+1) Phipson-Smyth finite-sample correction
    two_sided_boot_p = min(1.0, 2.0 * (min(n_le, n_ge) + 1.0) / (n_boot + 1.0))

    return dict(
        mean_diff=rfloat(mean_diff, 6),
        ci95=[rfloat(ci95[0], 6), rfloat(ci95[1], 6)],
        blocks_cg_wins=blocks_cg_wins,
        n_blocks=int(n_blocks),
        two_sided_boot_p=float(round(two_sided_boot_p, 6)),
    )


# ── Section 4: FDT-Consistent OU Helper ───────────────────────────────────────

def project_spd(M, floor_rel=1e-6):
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


def eval_ou_fdt(Sigma_stat, D0, cov_md_by_lag, lags=LAGS_PS):
    """Exact symmetric generalized eigendecomposition for FDT-consistent OU:
      A = -D0 @ Sigma_stat^{-1}
      H = Sigma_stat^{-1/2} @ D0 @ Sigma_stat^{-1/2}  (symmetric PD)
      exp(A * tau) @ Sigma_stat = Sigma_stat^{1/2} @ exp(-tau * H) @ Sigma_stat^{1/2}
      Cov_OU(tau) = 2 * Sigma_stat^{1/2} @ (I - exp(-tau * H)) @ Sigma_stat^{1/2}.
    """
    ev_s, V_s = sla.eigh(0.5 * (Sigma_stat + Sigma_stat.T))
    ev_s = np.maximum(ev_s, 1e-12)
    S_half = (V_s * np.sqrt(ev_s)) @ V_s.T
    S_mhalf = (V_s / np.sqrt(ev_s)) @ V_s.T

    H = S_mhalf @ D0 @ S_mhalf
    H = 0.5 * (H + H.T)
    ev_H, V_H = sla.eigh(H)
    ev_H_pos = np.maximum(ev_H, 1e-15)
    tau_relax = 1.0 / ev_H_pos

    exp_mH_1 = (V_H * np.exp(-ev_H_pos * 1.0)) @ V_H.T
    C_lag1 = S_half @ exp_mH_1 @ S_half
    sym_err = float(np.linalg.norm(C_lag1 - C_lag1.T, 'fro') / max(float(np.linalg.norm(C_lag1, 'fro')), 1e-15))

    per_lag = {}
    for tau in lags:
        one_minus_exp = 1.0 - np.exp(-ev_H_pos * float(tau))
        K_tau = (V_H * one_minus_exp) @ V_H.T
        Cov_ou = 2.0 * (S_half @ K_tau @ S_half)
        Cov_ou = 0.5 * (Cov_ou + Cov_ou.T)

        Cov_lin = 2.0 * float(tau) * D0
        Cov_md = cov_md_by_lag[tau]

        tr_md = max(float(np.trace(Cov_md)), 1e-15)
        tr_lin = max(float(np.trace(Cov_lin)), 1e-15)
        tr_ou = float(np.trace(Cov_ou))

        per_lag[str(tau)] = dict(
            rel_frob_ou_vs_md=rfloat(rel_frob(Cov_ou, Cov_md), 4),
            rel_frob_ou_vs_linear=rfloat(rel_frob(Cov_ou, Cov_lin), 4),
            trace_ratio_ou_over_md=rfloat(tr_ou / tr_md, 4),
            trace_ratio_ou_over_linear=rfloat(tr_ou / tr_lin, 4),
        )

    return dict(
        model_implied_min_tau_relax_ps=rfloat(float(np.min(tau_relax)), 4),
        model_implied_median_tau_relax_ps=rfloat(float(np.median(tau_relax)), 4),
        model_implied_max_tau_relax_ps=rfloat(float(np.max(tau_relax)), 4),
        sym_err_expAtau_Sigma_tau1=float(sym_err),
        per_lag_ps=per_lag,
    )


# ── Section 5: AST Screen Across All 12 Analysis Scripts ──────────────────────

def ast_screen_12_scripts():
    v5_scripts = sorted(glob.glob(os.path.join(V5_ANALYSIS, 'v5_0[1-9]*.py')))
    v6_scripts = [
        os.path.join(V6_ANALYSIS, 'v6_01_matched_10ns_and_paired_ci.py'),
        os.path.join(V6_ANALYSIS, 'v6_02_sensitivity_and_provenance.py'),
    ]
    v7_scripts = [os.path.join(V7_ANALYSIS, 'v7_01_true_dag_cholesky_benchmark.py')]
    target_scripts = v5_scripts + v6_scripts + v7_scripts

    config_name_hints = {
        'LAGS_PS', 'TEMPS_K', 'LAMBDAS', 'MAX_SASA_NM2', 'CANONICAL_GRIDS',
        'msm_k_grid', 'msm_tau_grid_ps', 'tica_rank_grid', 'tica_tau_grid_ps',
        'smoluchowski_M_grid', 'smoluchowski_smooth_grid', 'smoluchowski_tau_grid_ps',
        'contact_cutoff_sensitivity_nm', 'sensitivity_nm', 'lags', 'lags_ps',
        'taus', 'grid', 'bounds', 'cutoffs',
    }
    flagged = []
    details = []

    for sp_path in target_scripts:
        fname = os.path.basename(sp_path)
        with open(sp_path, encoding='utf-8') as f:
            src = f.read()
        tree = ast.parse(src, filename=fname)

        parents = {}
        for node in ast.walk(tree):
            for ch in ast.iter_child_nodes(node):
                parents[ch] = node

        def is_num(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                return True
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)) and is_num(n.operand):
                return True
            return False

        def eval_num(n):
            if isinstance(n, ast.Constant):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -eval_num(n.operand)
            return eval_num(n.operand)

        def context_name(node):
            cur = node
            for _ in range(4):
                p = parents.get(cur)
                if p is None:
                    break
                if isinstance(p, ast.Assign) and p.targets and isinstance(p.targets[0], ast.Name):
                    return p.targets[0].id
                if isinstance(p, ast.keyword) and p.arg:
                    return p.arg
                if isinstance(p, ast.For) and isinstance(p.target, ast.Name):
                    return f'for_{p.target.id}'
                cur = p
            return 'unknown'

        hits = []
        n_flagged_file = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 4:
                if all(is_num(e) for e in node.elts):
                    vals = [eval_num(e) for e in node.elts]
                    ctx = context_name(node)
                    is_legit_config = (
                        ctx in config_name_hints
                        or ctx.startswith('for_')
                        or any(w in ctx.lower() for w in ('lag', 'temp', 'grid', 'cutoff', 'tau', 'lambda', 'bound', 'k_'))
                    )
                    has_arbitrary_floats = any(
                        isinstance(v, float) and (abs(v * 100.0 - round(v * 100.0)) > 1e-6)
                        for v in vals
                    )
                    is_flagged = (not is_legit_config) and has_arbitrary_floats
                    hit = dict(
                        script=fname,
                        line=int(node.lineno),
                        context=ctx,
                        n_values=len(vals),
                        values=vals[:12],
                        classification='FLAGGED_EMPIRICAL_ARRAY' if is_flagged else 'CONFIG_OR_GRID_CONSTANT',
                    )
                    hits.append(hit)
                    if is_flagged:
                        n_flagged_file += 1
                        flagged.append(hit)

        details.append(dict(
            script=fname,
            n_numeric_literals_ge4=len(hits),
            n_flagged=n_flagged_file,
        ))

    return dict(
        scripts_scanned=[os.path.basename(p) for p in target_scripts],
        n_scripts_scanned=len(target_scripts),
        n_flagged=len(flagged),
        flagged=flagged,
        per_script_summary=details,
        scope_note=(
            "This AST screen checks Python list/tuple literals containing >= 4 numeric "
            "elements across all 12 analysis scripts (v5_01..v5_09, v6_01, v6_02, v7_01) "
            "and flags non-config arbitrary-precision float arrays. It does not by itself "
            "rule out scalar constants, dict-keyed scalars, or shorter (< 4 element) literals."
        ),
    )


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("V7-01: EXACT Theorem S2 True Sparse DAG Cholesky Benchmark")
    print("=" * 78, flush=True)

    # Load all 10 explicit-solvent proteins ONCE (read-only)
    print("\nLoading 10 explicit-solvent 3-replica datasets (read-only)...", flush=True)
    cache_angles = {}
    cache_graphs = {}
    for key in PRIMARY_10:
        t0 = time.perf_counter()
        sol, reps = V5.load_v5_explicit_replicas(key, load_3d=False)
        cache_angles[key] = [r['angles'] for r in reps]
        cache_graphs[key] = build_graphs(key, cutoff_nm=PRIMARY_CUTOFF_NM)
        meta, adj_band, adj_cont, p_emp, p_band, p_cont = cache_graphs[key]
        d = int(meta['d'])
        n_edges_band = int(np.sum(adj_band) // 2)
        n_edges_cont = int(np.sum(adj_cont) // 2)
        max_pa = max(len(p) for p in p_cont) if d > 0 else 0
        mean_pa = float(np.mean([len(p) for p in p_cont])) if d > 0 else 0.0
        print(
            f"  {key:10s} d={d:3d} sol={sol} frames={[len(a) for a in cache_angles[key]]} "
            f"| E_band={n_edges_band:4d} E_cont={n_edges_cont:4d} "
            f"mean_pa={mean_pa:.2f} max_pa={max_pa:2d} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # ── SECTION 1: primary_10_proteins_lag1ps ─────────────────────────────────
    print("\n" + "=" * 78)
    print("SECTION 1: primary_10_proteins_lag1ps (tau=1 ps, 8 estimators, tracemalloc)")
    print("=" * 78, flush=True)
    primary_res = {}

    for key in PRIMARY_10:
        meta, adj_band, adj_cont, p_empty, p_band, p_cont = cache_graphs[key]
        d = int(meta['d'])
        ang_list = cache_angles[key]
        dx_tr_full = np.vstack([
            V5.circular_increments(ang_list[0], 1),
            V5.circular_increments(ang_list[1], 1),
        ])
        dx_te = V5.circular_increments(ang_list[2], 1)
        idx_sub = subsample_indices(len(dx_tr_full), N_SUB_TRAIN)
        dx_tr = dx_tr_full[idx_sub]
        mu_te = np.mean(dx_te, axis=0)
        S_te = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

        estimators = {}
        frame_lls = {}

        # DAG / diagonal specs
        dag_specs = [
            ('diagonal', lambda: fit_diagonal_only(dx_tr)),
            ('dag_band_1e4', lambda: fit_dag_cholesky(dx_tr, p_band, lam=1e-4)),
            ('dag_contact_1e4', lambda: fit_dag_cholesky(dx_tr, p_cont, lam=1e-4)),
            ('dag_contact_005', lambda: fit_dag_cholesky(dx_tr, p_cont, lam=0.05)),
        ]
        for name, fn in dag_specs:
            (L, sigma2, mu_tr), t_fit, peak_kb = measure_time_and_peak_ram(fn, n_time_runs=3)
            ll_fr_tr = framewise_ll_dag(dx_te, L, sigma2, mu_tr)
            ll_fr_zero = framewise_ll_dag(dx_te, L, sigma2, None)
            ll_fr_te = framewise_ll_dag(dx_te, L, sigma2, mu_te)
            m_tr = float(np.mean(ll_fr_tr))
            m_zero = float(np.mean(ll_fr_zero))
            m_te = float(np.mean(ll_fr_te))
            frame_lls[name] = ll_fr_tr

            # Strictly AFTER timing & memory measurement: implied cov & actual precision nnz
            if name == 'diagonal':
                S_imp = np.diag(sigma2)
                nnz_fac = d
                nnz_prec = d
                stored_kb = float(d * 8) / 1024.0
            else:
                S_imp = implied_cov_from_dag(L, sigma2)
                Omega_mat = (L.T @ sp.diags(1.0 / sigma2) @ L).toarray()
                nnz_fac = int(L.nnz)
                nnz_prec = int(np.sum(np.abs(Omega_mat) > 1e-10))
                stored_kb = csr_dag_stored_kb(L, sigma2)
                del Omega_mat

            estimators[name] = dict(
                ll_per_d_frozen_train_mean=rfloat(m_tr, 6),
                ll_per_d_zero_mean=rfloat(m_zero, 6),
                ll_per_d_test_centered=rfloat(m_te, 6),
                centering_diff_train_minus_test=rfloat(m_tr - m_te, 6),
                implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_imp, S_te), 5),
                fit_time_s=rfloat(t_fit, 6),
                peak_ram_kb=rfloat(peak_kb, 2),
                stored_model_kb=rfloat(stored_kb, 2),
                nnz_factor=int(nnz_fac),
                nnz_precision=int(nnz_prec),
                factor_sparsity_pct=rfloat(100.0 * (1.0 - nnz_fac / float(d * d)), 3),
                precision_sparsity_pct=rfloat(100.0 * (1.0 - nnz_prec / float(d * d)), 3),
            )

        # sym_nbhd_005
        (Th_sn, mu_tr), t_fit, peak_kb = measure_time_and_peak_ram(
            lambda: fit_sym_nbhd(dx_tr, adj_cont, lam=0.05), n_time_runs=3
        )
        L_om = np.linalg.cholesky(Th_sn)
        ll_fr_tr = framewise_ll_precision_chol(dx_te, L_om, mu_tr)
        ll_fr_zero = framewise_ll_precision_chol(dx_te, L_om, None)
        ll_fr_te = framewise_ll_precision_chol(dx_te, L_om, mu_te)
        m_tr, m_zero, m_te = float(np.mean(ll_fr_tr)), float(np.mean(ll_fr_zero)), float(np.mean(ll_fr_te))
        frame_lls['sym_nbhd_005'] = ll_fr_tr
        S_imp = sla.inv(Th_sn)
        nnz_prec = int(np.sum(np.abs(Th_sn) > 1e-10))
        estimators['sym_nbhd_005'] = dict(
            ll_per_d_frozen_train_mean=rfloat(m_tr, 6),
            ll_per_d_zero_mean=rfloat(m_zero, 6),
            ll_per_d_test_centered=rfloat(m_te, 6),
            centering_diff_train_minus_test=rfloat(m_tr - m_te, 6),
            implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_imp, S_te), 5),
            fit_time_s=rfloat(t_fit, 6),
            peak_ram_kb=rfloat(peak_kb, 2),
            stored_model_kb=rfloat(float(d * d * 8) / 1024.0, 2),
            nnz_factor=None,
            nnz_precision=nnz_prec,
            factor_sparsity_pct=None,
            precision_sparsity_pct=rfloat(100.0 * (1.0 - nnz_prec / float(d * d)), 3),
        )

        # dense_1e4
        (Th_dn, S_dn, mu_tr), t_fit, peak_kb = measure_time_and_peak_ram(
            lambda: fit_dense_1e4(dx_tr), n_time_runs=3
        )
        L_om = np.linalg.cholesky(Th_dn)
        ll_fr_tr = framewise_ll_precision_chol(dx_te, L_om, mu_tr)
        ll_fr_zero = framewise_ll_precision_chol(dx_te, L_om, None)
        ll_fr_te = framewise_ll_precision_chol(dx_te, L_om, mu_te)
        m_tr, m_zero, m_te = float(np.mean(ll_fr_tr)), float(np.mean(ll_fr_zero)), float(np.mean(ll_fr_te))
        frame_lls['dense_1e4'] = ll_fr_tr
        nnz_prec = int(np.sum(np.abs(Th_dn) > 1e-10))
        estimators['dense_1e4'] = dict(
            ll_per_d_frozen_train_mean=rfloat(m_tr, 6),
            ll_per_d_zero_mean=rfloat(m_zero, 6),
            ll_per_d_test_centered=rfloat(m_te, 6),
            centering_diff_train_minus_test=rfloat(m_tr - m_te, 6),
            implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_dn, S_te), 5),
            fit_time_s=rfloat(t_fit, 6),
            peak_ram_kb=rfloat(peak_kb, 2),
            stored_model_kb=rfloat(float(d * d * 8) / 1024.0, 2),
            nnz_factor=None,
            nnz_precision=nnz_prec,
            factor_sparsity_pct=None,
            precision_sparsity_pct=rfloat(100.0 * (1.0 - nnz_prec / float(d * d)), 3),
        )

        # ledoit_wolf
        (Th_lw, S_lw, mu_tr), t_fit, peak_kb = measure_time_and_peak_ram(
            lambda: fit_ledoit_wolf(dx_tr), n_time_runs=3
        )
        L_om = np.linalg.cholesky(Th_lw)
        ll_fr_tr = framewise_ll_precision_chol(dx_te, L_om, mu_tr)
        ll_fr_zero = framewise_ll_precision_chol(dx_te, L_om, None)
        ll_fr_te = framewise_ll_precision_chol(dx_te, L_om, mu_te)
        m_tr, m_zero, m_te = float(np.mean(ll_fr_tr)), float(np.mean(ll_fr_zero)), float(np.mean(ll_fr_te))
        frame_lls['ledoit_wolf'] = ll_fr_tr
        nnz_prec = int(np.sum(np.abs(Th_lw) > 1e-10))
        estimators['ledoit_wolf'] = dict(
            ll_per_d_frozen_train_mean=rfloat(m_tr, 6),
            ll_per_d_zero_mean=rfloat(m_zero, 6),
            ll_per_d_test_centered=rfloat(m_te, 6),
            centering_diff_train_minus_test=rfloat(m_tr - m_te, 6),
            implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_lw, S_te), 5),
            fit_time_s=rfloat(t_fit, 6),
            peak_ram_kb=rfloat(peak_kb, 2),
            stored_model_kb=rfloat(float(d * d * 8) / 1024.0, 2),
            nnz_factor=None,
            nnz_precision=nnz_prec,
            factor_sparsity_pct=None,
            precision_sparsity_pct=rfloat(100.0 * (1.0 - nnz_prec / float(d * d)), 3),
        )

        # graphical_lasso (single run for d >= 256, median of 3 for smaller)
        try:
            n_gl_runs = 1 if d >= 256 else 3
            (Th_gl, S_gl, mu_tr), t_fit, peak_kb = measure_time_and_peak_ram(
                lambda: fit_graphical_lasso(dx_tr, alpha=0.02, max_iter=150),
                n_time_runs=n_gl_runs,
            )
            L_om = np.linalg.cholesky(Th_gl)
            ll_fr_tr = framewise_ll_precision_chol(dx_te, L_om, mu_tr)
            ll_fr_zero = framewise_ll_precision_chol(dx_te, L_om, None)
            ll_fr_te = framewise_ll_precision_chol(dx_te, L_om, mu_te)
            m_tr, m_zero, m_te = float(np.mean(ll_fr_tr)), float(np.mean(ll_fr_zero)), float(np.mean(ll_fr_te))
            frame_lls['graphical_lasso'] = ll_fr_tr
            nnz_gl_1e8 = int(np.sum(np.abs(Th_gl) > 1e-8))
            nnz_prec = int(np.sum(np.abs(Th_gl) > 1e-10))
            estimators['graphical_lasso'] = dict(
                ll_per_d_frozen_train_mean=rfloat(m_tr, 6),
                ll_per_d_zero_mean=rfloat(m_zero, 6),
                ll_per_d_test_centered=rfloat(m_te, 6),
                centering_diff_train_minus_test=rfloat(m_tr - m_te, 6),
                implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_gl, S_te), 5),
                fit_time_s=rfloat(t_fit, 6),
                peak_ram_kb=rfloat(peak_kb, 2),
                stored_model_kb=rfloat(float(nnz_gl_1e8 * 12 + (d + 1) * 4) / 1024.0, 2),
                nnz_factor=None,
                nnz_precision=nnz_prec,
                nnz_precision_gt_1e8=nnz_gl_1e8,
                factor_sparsity_pct=None,
                precision_sparsity_pct=rfloat(100.0 * (1.0 - nnz_prec / float(d * d)), 3),
            )
        except Exception as e:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            estimators['graphical_lasso'] = dict(error=str(e))
            frame_lls['graphical_lasso'] = None

        # Paired 20-block bootstrap: dag_contact_1e4 minus competitors
        competitors = ['dag_band_1e4', 'dense_1e4', 'ledoit_wolf', 'graphical_lasso', 'sym_nbhd_005', 'dag_contact_005']
        boot = {}
        for comp in competitors:
            if frame_lls.get(comp) is None:
                boot[f'dag_contact_1e4_minus_{comp}'] = None
            else:
                boot[f'dag_contact_1e4_minus_{comp}'] = paired_block_bootstrap(
                    frame_lls['dag_contact_1e4'], frame_lls[comp],
                    n_blocks=N_BLOCKS, n_boot=N_BOOT, seed=BOOT_SEED,
                )

        # Efficiency ratios
        dag_e = estimators['dag_contact_1e4']
        ratios = dict(
            peak_ram_ratio_dense_over_dag=rfloat(estimators['dense_1e4']['peak_ram_kb'] / max(dag_e['peak_ram_kb'], 1e-12), 3),
            peak_ram_ratio_lw_over_dag=rfloat(estimators['ledoit_wolf']['peak_ram_kb'] / max(dag_e['peak_ram_kb'], 1e-12), 3),
            stored_ratio_dense_over_dag=rfloat(estimators['dense_1e4']['stored_model_kb'] / max(dag_e['stored_model_kb'], 1e-12), 3),
            runtime_ratio_gl_over_dag=(
                rfloat(estimators['graphical_lasso']['fit_time_s'] / max(dag_e['fit_time_s'], 1e-12), 2)
                if 'error' not in estimators['graphical_lasso'] else None
            ),
        )

        primary_res[key] = dict(
            d=d,
            n_train=int(len(dx_tr)),
            n_test=int(len(dx_te)),
            estimators=estimators,
            paired_20block_bootstrap=boot,
            efficiency_ratios=ratios,
        )

        gl_str = (
            f"GL={estimators['graphical_lasso']['ll_per_d_frozen_train_mean']:.5f}({estimators['graphical_lasso']['fit_time_s']:.2f}s)"
            if 'error' not in estimators['graphical_lasso'] else f"GL=ERR"
        )
        print(
            f"  {key:10s} d={d:3d} | DAG={dag_e['ll_per_d_frozen_train_mean']:.5f} "
            f"Band={estimators['dag_band_1e4']['ll_per_d_frozen_train_mean']:.5f} "
            f"Dense={estimators['dense_1e4']['ll_per_d_frozen_train_mean']:.5f} "
            f"LW={estimators['ledoit_wolf']['ll_per_d_frozen_train_mean']:.5f} "
            f"Sym05={estimators['sym_nbhd_005']['ll_per_d_frozen_train_mean']:.5f} "
            f"DAG05={estimators['dag_contact_005']['ll_per_d_frozen_train_mean']:.5f} {gl_str} | "
            f"RAM(DAG/Den/LW)={dag_e['peak_ram_kb']:.0f}/{estimators['dense_1e4']['peak_ram_kb']:.0f}/{estimators['ledoit_wolf']['peak_ram_kb']:.0f}KB "
            f"Store(DAG/Den)={dag_e['stored_model_kb']:.1f}/{estimators['dense_1e4']['stored_model_kb']:.1f}KB",
            flush=True,
        )

    # ── SECTION 2: multilag_8_proteins ────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SECTION 2: multilag_8_proteins (8 proteins x 5 lags, GL is tau=1 ps only)")
    print("=" * 78, flush=True)
    multilag_res = {}

    for key in MULTILAG_8:
        meta, adj_band, adj_cont, p_empty, p_band, p_cont = cache_graphs[key]
        d = int(meta['d'])
        ang_list = cache_angles[key]
        sys_lags = {}

        for tau in LAGS_PS:
            dx_tr_full = np.vstack([
                V5.circular_increments(ang_list[0], tau),
                V5.circular_increments(ang_list[1], tau),
            ])
            dx_te = V5.circular_increments(ang_list[2], tau)
            dx_tr = dx_tr_full[subsample_indices(len(dx_tr_full), N_SUB_TRAIN)]
            S_te = np.atleast_2d(np.cov(dx_te, rowvar=False, ddof=1))

            est_lag = {}
            f_lls = {}

            # diagonal, dag_band_1e4, dag_contact_1e4
            for name, L, s2, mu_tr in [
                ('diagonal', *fit_diagonal_only(dx_tr)),
                ('dag_band_1e4', *fit_dag_cholesky(dx_tr, p_band, lam=1e-4)),
                ('dag_contact_1e4', *fit_dag_cholesky(dx_tr, p_cont, lam=1e-4)),
            ]:
                ll_fr = framewise_ll_dag(dx_te, L, s2, mu_tr)
                f_lls[name] = ll_fr
                S_imp = np.diag(s2) if name == 'diagonal' else implied_cov_from_dag(L, s2)
                est_lag[name] = dict(
                    ll_per_d_frozen_train_mean=rfloat(float(np.mean(ll_fr)), 6),
                    implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_imp, S_te), 5),
                )

            # dense_1e4
            Th_dn, S_dn, mu_tr = fit_dense_1e4(dx_tr)
            ll_fr = framewise_ll_precision_chol(dx_te, np.linalg.cholesky(Th_dn), mu_tr)
            f_lls['dense_1e4'] = ll_fr
            est_lag['dense_1e4'] = dict(
                ll_per_d_frozen_train_mean=rfloat(float(np.mean(ll_fr)), 6),
                implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_dn, S_te), 5),
            )

            # ledoit_wolf
            Th_lw, S_lw, mu_tr = fit_ledoit_wolf(dx_tr)
            ll_fr = framewise_ll_precision_chol(dx_te, np.linalg.cholesky(Th_lw), mu_tr)
            f_lls['ledoit_wolf'] = ll_fr
            est_lag['ledoit_wolf'] = dict(
                ll_per_d_frozen_train_mean=rfloat(float(np.mean(ll_fr)), 6),
                implied_cov_rel_frob_vs_test_S=rfloat(rel_frob(S_lw, S_te), 5),
            )

            boot_lag = None
            if key in LARGER_6:
                boot_lag = {
                    f'dag_contact_1e4_minus_{comp}': paired_block_bootstrap(
                        f_lls['dag_contact_1e4'], f_lls[comp],
                        n_blocks=N_BLOCKS, n_boot=N_BOOT, seed=BOOT_SEED,
                    )
                    for comp in ('dag_band_1e4', 'dense_1e4', 'ledoit_wolf')
                }

            sys_lags[str(tau)] = dict(
                n_train=int(len(dx_tr)),
                n_test=int(len(dx_te)),
                estimators=est_lag,
                paired_20block_bootstrap=boot_lag,
            )

        multilag_res[key] = dict(d=d, lags_ps=sys_lags)
        print(
            f"  {key:10s} d={d:3d} | "
            + " | ".join(
                f"{t}ps: D={sys_lags[str(t)]['estimators']['dag_contact_1e4']['ll_per_d_frozen_train_mean']:.4f}"
                f"/B={sys_lags[str(t)]['estimators']['dag_band_1e4']['ll_per_d_frozen_train_mean']:.4f}"
                f"/N={sys_lags[str(t)]['estimators']['dense_1e4']['ll_per_d_frozen_train_mean']:.4f}"
                f"/LW={sys_lags[str(t)]['estimators']['ledoit_wolf']['ll_per_d_frozen_train_mean']:.4f}"
                for t in LAGS_PS
            ),
            flush=True,
        )

    # ── SECTION 3: loro_3fold_cv_6_proteins ───────────────────────────────────
    print("\n" + "=" * 78)
    print("SECTION 3: loro_3fold_cv_6_proteins (tau=1 ps, 3-fold LORO CV)")
    print("=" * 78, flush=True)
    cv_res = {}
    folds = [([1, 2], 0, '2,3->1'), ([0, 2], 1, '1,3->2'), ([0, 1], 2, '1,2->3')]
    cv_estimators = ['dag_contact_1e4', 'dag_band_1e4', 'dense_1e4', 'ledoit_wolf', 'sym_nbhd_005']

    for key in LARGER_6:
        meta, adj_band, adj_cont, p_empty, p_band, p_cont = cache_graphs[key]
        d = int(meta['d'])
        ang_list = cache_angles[key]
        dxs_rep = [V5.circular_increments(a, 1) for a in ang_list]

        per_est_folds = {e: [] for e in cv_estimators}
        fold_dict = {}

        for tr_ids, te_id, flabel in folds:
            dx_tr_full = np.vstack([dxs_rep[i] for i in tr_ids])
            dx_tr = dx_tr_full[subsample_indices(len(dx_tr_full), N_SUB_TRAIN)]
            dx_te = dxs_rep[te_id]

            L_c, s2_c, mu_c = fit_dag_cholesky(dx_tr, p_cont, lam=1e-4)
            L_b, s2_b, mu_b = fit_dag_cholesky(dx_tr, p_band, lam=1e-4)
            Th_dn, _, mu_dn = fit_dense_1e4(dx_tr)
            Th_lw, _, mu_lw = fit_ledoit_wolf(dx_tr)
            Th_sn, mu_sn = fit_sym_nbhd(dx_tr, adj_cont, lam=0.05)

            scores = dict(
                dag_contact_1e4=float(np.mean(framewise_ll_dag(dx_te, L_c, s2_c, mu_c))),
                dag_band_1e4=float(np.mean(framewise_ll_dag(dx_te, L_b, s2_b, mu_b))),
                dense_1e4=float(np.mean(framewise_ll_precision_chol(dx_te, np.linalg.cholesky(Th_dn), mu_dn))),
                ledoit_wolf=float(np.mean(framewise_ll_precision_chol(dx_te, np.linalg.cholesky(Th_lw), mu_lw))),
                sym_nbhd_005=float(np.mean(framewise_ll_precision_chol(dx_te, np.linalg.cholesky(Th_sn), mu_sn))),
            )
            fold_dict[flabel] = {k: rfloat(v, 6) for k, v in scores.items()}
            for k, v in scores.items():
                per_est_folds[k].append(v)

        est_summary = {
            e: dict(
                per_fold=[rfloat(v, 6) for v in per_est_folds[e]],
                mean=rfloat(float(np.mean(per_est_folds[e])), 6),
                std=rfloat(float(np.std(per_est_folds[e], ddof=1)), 6),
            )
            for e in cv_estimators
        }
        paired_cv = {}
        cg_arr = np.asarray(per_est_folds['dag_contact_1e4'], dtype=np.float64)
        for comp in ('dag_band_1e4', 'dense_1e4', 'ledoit_wolf', 'sym_nbhd_005'):
            diffs = cg_arr - np.asarray(per_est_folds[comp], dtype=np.float64)
            paired_cv[f'dag_contact_1e4_minus_{comp}'] = dict(
                per_fold_diff=[rfloat(x, 6) for x in diffs],
                mean_diff=rfloat(float(np.mean(diffs)), 6),
                std_diff=rfloat(float(np.std(diffs, ddof=1)), 6),
                folds_cg_wins=int(np.sum(diffs > 0.0)),
                n_folds=3,
            )

        cv_res[key] = dict(
            d=d,
            folds=fold_dict,
            summary=est_summary,
            paired_comparisons=paired_cv,
        )
        print(
            f"  {key:10s} d={d:3d} | "
            f"DAG={est_summary['dag_contact_1e4']['mean']:.5f}±{est_summary['dag_contact_1e4']['std']:.5f} | "
            + " | ".join(
                f"d({c})={paired_cv[f'dag_contact_1e4_minus_{c}']['mean_diff']:+.5f}"
                f"({paired_cv[f'dag_contact_1e4_minus_{c}']['folds_cg_wins']}/3)"
                for c in ('dag_band_1e4', 'dense_1e4', 'ledoit_wolf', 'sym_nbhd_005')
            ),
            flush=True,
        )

    # ── SECTION 4: ou_discrepancy_dag ─────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SECTION 4: ou_discrepancy_dag (7 proteins x 5 lags, exact Theorem S2 FDT OU)")
    print("=" * 78, flush=True)
    ou_res = {}

    for key in OU_7:
        meta, adj_band, adj_cont, p_empty, p_band, p_cont = cache_graphs[key]
        d = int(meta['d'])
        ang_list = cache_angles[key]

        U_list, _ = V5.dpca_plus_unwrap(ang_list)
        U_pool = np.vstack(U_list)
        Sigma_raw = np.atleast_2d(np.cov(U_pool, rowvar=False, ddof=1))
        Sigma_emp, sig_min_raw, sig_n_clip = project_spd(Sigma_raw, floor_rel=1e-6)

        D0_raw = V5.diffusion_from_reps(ang_list, lag=1, dt_ps=1.0)
        D0, d0_min_raw, d0_n_clip = project_spd(D0_raw, floor_rel=1e-6)

        cov_md_by_lag = {}
        for tau in LAGS_PS:
            dxs = np.vstack([V5.circular_increments(a, lag=tau) for a in ang_list])
            C_md = np.atleast_2d(np.cov(dxs, rowvar=False, ddof=1))
            cov_md_by_lag[tau] = 0.5 * (C_md + C_md.T)

        # True Sparse DAG Cholesky precision on stationary unwrapped coordinates
        L_dag, sigma2_dag, _ = fit_dag_cholesky(U_pool, p_cont, lam=1e-4)
        Sigma_dag = implied_cov_from_dag(L_dag, sigma2_dag)
        Omega_dag = (L_dag.T @ sp.diags(1.0 / sigma2_dag) @ L_dag).toarray()
        Omega_dag = 0.5 * (Omega_dag + Omega_dag.T)
        inv_err = float(np.linalg.norm(Sigma_dag @ Omega_dag - np.eye(d), 'fro') / math.sqrt(d))
        del Omega_dag

        ou_dag = eval_ou_fdt(Sigma_dag, D0, cov_md_by_lag, lags=LAGS_PS)
        ou_dense = eval_ou_fdt(Sigma_emp, D0, cov_md_by_lag, lags=LAGS_PS)

        assert ou_dag['sym_err_expAtau_Sigma_tau1'] < 1e-13, (
            f"DAG OU sym_err too large for {key}: {ou_dag['sym_err_expAtau_Sigma_tau1']}"
        )
        assert ou_dense['sym_err_expAtau_Sigma_tau1'] < 1e-13, (
            f"Dense OU sym_err too large for {key}: {ou_dense['sym_err_expAtau_Sigma_tau1']}"
        )

        ou_res[key] = dict(
            d=d,
            sigma_min_eig_raw=float(sig_min_raw),
            sigma_n_eig_clipped=int(sig_n_clip),
            d0_min_eig_raw=float(d0_min_raw),
            d0_n_eig_clipped=int(d0_n_clip),
            dag_sigma_omega_inv_err_rel=float(inv_err),
            dag_fdt_ou=ou_dag,
            dense_fdt_ou=ou_dense,
        )
        print(
            f"  {key:10s} d={d:3d} | tau_relax(DAG)=[{ou_dag['model_implied_min_tau_relax_ps']:.2f}, "
            f"{ou_dag['model_implied_median_tau_relax_ps']:.1f}, {ou_dag['model_implied_max_tau_relax_ps']:.1f}] ps "
            f"sym_err={ou_dag['sym_err_expAtau_Sigma_tau1']:.2e} | "
            f"100ps Frob(OU/MD): DAG={ou_dag['per_lag_ps']['100']['rel_frob_ou_vs_md']:.4f} "
            f"Dense={ou_dense['per_lag_ps']['100']['rel_frob_ou_vs_md']:.4f} "
            f"Tr(OU/MD)={ou_dag['per_lag_ps']['100']['trace_ratio_ou_over_md']:.4f} "
            f"Tr(OU/Lin)={ou_dag['per_lag_ps']['100']['trace_ratio_ou_over_linear']:.4f}",
            flush=True,
        )

    # ── SECTION 5: ast_screen_12_scripts ──────────────────────────────────────
    print("\n" + "=" * 78)
    print("SECTION 5: ast_screen_12_scripts")
    print("=" * 78, flush=True)
    ast_res = ast_screen_12_scripts()
    print(
        f"  Scanned {ast_res['n_scripts_scanned']} scripts | n_flagged={ast_res['n_flagged']}",
        flush=True,
    )

    elapsed_total = time.perf_counter() - t_start
    payload = dict(
        analysis='v7_01_true_dag_cholesky_benchmark',
        primary_contact_cutoff_nm=PRIMARY_CUTOFF_NM,
        n_train_subsample_max=N_SUB_TRAIN,
        n_blocks=N_BLOCKS,
        n_bootstrap=N_BOOT,
        bootstrap_seed=BOOT_SEED,
        bootstrap_p_method='two_sided_phipson_smyth_2*(min(n_le,n_ge)+1)/(n_boot+1)',
        graphical_lasso_note='Graphical LASSO (alpha=0.02, max_iter=150) is evaluated at tau = 1 ps only in primary_10_proteins_lag1ps.',
        runtime_total_s=rfloat(elapsed_total, 2),
        primary_10_proteins_lag1ps=primary_res,
        multilag_8_proteins=multilag_res,
        loro_3fold_cv_6_proteins=cv_res,
        ou_discrepancy_dag=ou_res,
        ast_screen_12_scripts=ast_res,
    )

    assert_no_nonfinite(payload)
    out_path = os.path.join(V7_RES, 'v7_01_true_dag_cholesky_benchmark.json')
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f"VERIFIED: 0 non-finite floats. Total runtime: {elapsed_total:.1f}s")
    print(f"Saved -> {out_path}")
    print("=" * 78, flush=True)


if __name__ == '__main__':
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        main()
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    print(f"RuntimeWarning count: {len(rt_warns)}")
    for w in rt_warns[:10]:
        print(f"  WARN: {w.filename}:{w.lineno}: {w.message}")
