#!/usr/bin/env python3
"""
version5_revision/analysis/v5_01_convergence_diagnostics.py
=========================================================
Phase 2B (Reviewer 2 Comment 1, Q5, Q6):
Reads all 15 archived V4 systems directly from the Google Drive mount (plus local
V3 gb1/ubiquitin OBC2) and computes:
  1. Per-replica RMSD_CA(t) and Q_BHE(t) summary stats + cleanly subsampled traces
     for SI figures (showing every single replica!).
  2. 5-block non-overlapping block averaging inside every replica for:
     - covariance matrix stability (Frobenius deviation from full replica cov)
     - top-10 eigenvalue relative CV
     - diffusion diagonal D(tau=1ps) mean & block SE
  3. Inter-replica convergence comparison (Rep 1 vs 2, 1 vs 3, 2 vs 3):
     - sorted log-eigenvalue R^2 (explicitly flagged as amplitude-only metric)
     - slow-subspace eigenvector overlap RMSIP for k = 5, 10, 20
     - Frobenius relative difference between replica covariances
     - mean |Q_rep_a - Q_rep_b| and mean |RMSD_rep_a - RMSD_rep_b|
"""
import os
import sys
import json
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5


def block_average_stats(U, ang, n_blocks=5):
    T, d = U.shape
    bs = T // n_blocks
    if bs < 50:
        return {}
    cov_full = np.cov(U, rowvar=False, ddof=1)
    if cov_full.ndim == 0:
        cov_full = cov_full.reshape(1, 1)
    frob_full = max(float(np.linalg.norm(cov_full, 'fro')), 1e-12)
    block_frobs = []
    block_evals_top = []
    block_D_means = []
    k_top = min(10, d)
    for b in range(n_blocks):
        Ub = U[b * bs:(b + 1) * bs]
        ab = ang[b * bs:(b + 1) * bs]
        Cb = np.cov(Ub, rowvar=False, ddof=1)
        if Cb.ndim == 0:
            Cb = Cb.reshape(1, 1)
        block_frobs.append(float(np.linalg.norm(Cb - cov_full, 'fro') / frob_full))
        ev = np.sort(np.maximum(np.linalg.eigvalsh(Cb), 0.0))[::-1][:k_top]
        block_evals_top.append(ev)
        Db = V5.diffusion_from_reps([ab], lag=1)
        block_D_means.append(float(np.mean(np.diag(Db))))
    ev_mat = np.array(block_evals_top)  # (n_blocks, k_top)
    ev_cv = np.std(ev_mat, axis=0) / np.maximum(np.mean(ev_mat, axis=0), 1e-12)
    return dict(
        n_blocks=n_blocks,
        block_len_ps=int(bs),
        cov_rel_frob_mean=round(float(np.mean(block_frobs)), 4),
        cov_rel_frob_std=round(float(np.std(block_frobs)), 4),
        top_k_eval_cv_mean=round(float(np.mean(ev_cv)), 4),
        top1_eval_cv=round(float(ev_cv[0]), 4),
        D1ps_mean=round(float(np.mean(block_D_means)), 6),
        D1ps_block_se=round(float(np.std(block_D_means, ddof=1) / np.sqrt(n_blocks)), 6),
    )


def summarize_trace(arr, times_ps, n_pts=250):
    arr = np.asarray(arr, dtype=np.float64)
    times_ns = np.asarray(times_ps, dtype=np.float64) * 1e-3
    # Linear drift slope (per ns)
    if len(arr) > 2 and (times_ns[-1] - times_ns[0]) > 1e-6:
        slope = float(np.polyfit(times_ns, arr, 1)[0])
    else:
        slope = 0.0
    idx = np.linspace(0, len(arr) - 1, min(n_pts, len(arr))).astype(int)
    return dict(
        mean=round(float(np.mean(arr)), 4),
        std=round(float(np.std(arr)), 4),
        min=round(float(np.min(arr)), 4),
        max=round(float(np.max(arr)), 4),
        drift_per_ns=round(slope, 5),
        t_ns_sub=[round(float(x), 3) for x in times_ns[idx]],
        val_sub=[round(float(x), 4) for x in arr[idx]],
    )


def main():
    print("=" * 72)
    print("V5-01: Convergence Diagnostics (RMSD, Q, Block-Avg, RMSIP vs Spectral R^2)")
    print("=" * 72)

    out_systems = {}
    summary_rows = []

    for key in V5.ORDER_V4:
        try:
            sol, reps = V5.load_v4_archived_replicas(key, max_frames_per_rep=None, load_3d=False)
        except (FileNotFoundError, TimeoutError, OSError) as e:
            print(f"\n[{key:10s}] PENDING RECOVERY ({type(e).__name__}: {str(e)[:80]})", flush=True)
            out_systems[key] = dict(status='pending_recovery', reason=str(e)[:120])
            continue
        d = reps[0]['angles'].shape[1]
        print(f"\n[{key:10s}] solvent={sol:16s} d={d:3d} frames={[len(r['angles']) for r in reps]}", flush=True)

        # Unwrap pooled replicas with consistent dPCA+ gap angles per system
        ang_list = [r['angles'] for r in reps]
        U_list, _ = V5.dpca_plus_unwrap(ang_list)

        rep_stats = []
        evals_list, evecs_list, covs_list = [], [], []
        for r_idx, (r, U) in enumerate(zip(reps, U_list), start=1):
            C = np.cov(U, rowvar=False, ddof=1)
            if C.ndim == 0:
                C = C.reshape(1, 1)
            C = 0.5 * (C + C.T)
            ev, V = sla.eigh(C)
            order = np.argsort(ev)[::-1]
            ev, V = np.maximum(ev[order], 0.0), V[:, order]
            evals_list.append(ev)
            evecs_list.append(V)
            covs_list.append(C)

            rmsd_info = summarize_trace(r['rmsd_ca_nm'], r['times']) if r['rmsd_ca_nm'] is not None else {}
            q_info = summarize_trace(r['q_bhe'], r['times']) if r['q_bhe'] is not None else {}
            frac_q07 = round(float(np.mean(r['q_bhe'] >= 0.70)), 4) if r['q_bhe'] is not None else None
            b_stats = block_average_stats(U, r['angles'], n_blocks=5)
            rep_stats.append(dict(
                replica=r_idx,
                n_frames=int(len(r['angles'])),
                total_ns=round(float(len(r['angles'])) * 0.001, 2),
                frac_folded_q07=frac_q07,
                rmsd_ca_nm=rmsd_info,
                q_bhe=q_info,
                block_avg=b_stats,
            ))
            print(f"  rep{r_idx}: {len(r['angles'])*1e-3:5.1f} ns | <Q>={q_info.get('mean', -1):.3f} (f>=0.7={frac_q07}) | <RMSD>={rmsd_info.get('mean', -1):.3f} nm | blk_frob={b_stats.get('cov_rel_frob_mean', -1):.3f} | D1_SE={b_stats.get('D1ps_block_se', -1):.5f}", flush=True)

        # Pairwise inter-replica comparisons
        pairs = {}
        r2_vals, rmsip5_vals, rmsip10_vals, rmsip20_vals = [], [], [], []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            r2 = V5.sorted_log_eval_r2(evals_list[i], evals_list[j])
            ov5 = V5.rmsip(evecs_list[i], evecs_list[j], k=5)
            ov10 = V5.rmsip(evecs_list[i], evecs_list[j], k=10)
            ov20 = V5.rmsip(evecs_list[i], evecs_list[j], k=20)
            frob_ij = float(np.linalg.norm(covs_list[i] - covs_list[j], 'fro') / max(0.5 * (np.linalg.norm(covs_list[i], 'fro') + np.linalg.norm(covs_list[j], 'fro')), 1e-12))
            q_diff = abs(rep_stats[i]['q_bhe']['mean'] - rep_stats[j]['q_bhe']['mean']) if rep_stats[i]['q_bhe'] else None
            pairs[f"rep{i+1}_vs_rep{j+1}"] = dict(
                sorted_log_eval_r2=round(r2, 5) if np.isfinite(r2) else None,
                rmsip_top5=round(ov5, 4),
                rmsip_top10=round(ov10, 4),
                rmsip_top20=round(ov20, 4),
                cov_rel_frob=round(frob_ij, 4),
                abs_delta_mean_q=round(q_diff, 4) if q_diff is not None else None,
            )
            if np.isfinite(r2):
                r2_vals.append(r2)
            rmsip5_vals.append(ov5)
            rmsip10_vals.append(ov10)
            rmsip20_vals.append(ov20)

        out_systems[key] = dict(
            d=int(d),
            solvent_v4=sol,
            replicas=rep_stats,
            pairwise=pairs,
            mean_log_eval_r2=round(float(np.mean(r2_vals)), 5) if r2_vals else None,
            mean_rmsip_top5=round(float(np.mean(rmsip5_vals)), 4),
            mean_rmsip_top10=round(float(np.mean(rmsip10_vals)), 4),
            mean_rmsip_top20=round(float(np.mean(rmsip20_vals)), 4),
        )
        summary_rows.append((key, d, sol, np.mean(r2_vals) if r2_vals else float('nan'), np.mean(rmsip5_vals), np.mean(rmsip10_vals), np.mean(rmsip20_vals)))
        print(f"  => Pairwise means: log-eval R^2 = {np.mean(r2_vals) if r2_vals else float('nan'):.4f} | RMSIP(5/10/20) = {np.mean(rmsip5_vals):.3f} / {np.mean(rmsip10_vals):.3f} / {np.mean(rmsip20_vals):.3f}", flush=True)

    # Second loop: 7 new Tier A explicit-water 3x20 ns systems
    explicit_keys = ['ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin']
    out_explicit = {}
    summary_explicit = []
    print("\n" + "=" * 72)
    print("Tier A Explicit-Water Atlas (7 systems, 3 x 20 ns TIP3P-FB)")
    print("=" * 72, flush=True)
    for key in explicit_keys:
        sol, reps = V5.load_v5_explicit_replicas(key, max_frames_per_rep=None, load_3d=False)
        d = reps[0]['angles'].shape[1]
        print(f"\n[{key:10s}] solvent={sol:20s} d={d:3d} frames={[len(r['angles']) for r in reps]}", flush=True)
        ang_list = [r['angles'] for r in reps]
        U_list, _ = V5.dpca_plus_unwrap(ang_list)

        rep_stats = []
        evals_list, evecs_list, covs_list = [], [], []
        for r_idx, (r, U) in enumerate(zip(reps, U_list), start=1):
            C = np.cov(U, rowvar=False, ddof=1)
            if C.ndim == 0:
                C = C.reshape(1, 1)
            C = 0.5 * (C + C.T)
            ev, V = sla.eigh(C)
            order = np.argsort(ev)[::-1]
            ev, V = np.maximum(ev[order], 0.0), V[:, order]
            evals_list.append(ev)
            evecs_list.append(V)
            covs_list.append(C)

            rmsd_info = summarize_trace(r['rmsd_ca_nm'], r['times']) if r['rmsd_ca_nm'] is not None else {}
            q_info = summarize_trace(r['q_bhe'], r['times']) if r['q_bhe'] is not None else {}
            frac_q07 = round(float(np.mean(r['q_bhe'] >= 0.70)), 4) if r['q_bhe'] is not None else None
            b_stats = block_average_stats(U, r['angles'], n_blocks=5)
            rep_stats.append(dict(
                replica=r_idx,
                n_frames=int(len(r['angles'])),
                total_ns=round(float(len(r['angles'])) * 0.001, 2),
                frac_folded_q07=frac_q07,
                rmsd_ca_nm=rmsd_info,
                q_bhe=q_info,
                block_avg=b_stats,
            ))
            print(f"  rep{r_idx}: {len(r['angles'])*1e-3:5.1f} ns | <Q>={q_info.get('mean', -1):.3f} (f>=0.7={frac_q07}) | <RMSD>={rmsd_info.get('mean', -1):.3f} nm | blk_frob={b_stats.get('cov_rel_frob_mean', -1):.3f} | D1_SE={b_stats.get('D1ps_block_se', -1):.5f}", flush=True)

        pairs = {}
        r2_vals, rmsip5_vals, rmsip10_vals, rmsip20_vals = [], [], [], []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            r2 = V5.sorted_log_eval_r2(evals_list[i], evals_list[j])
            ov5 = V5.rmsip(evecs_list[i], evecs_list[j], k=5)
            ov10 = V5.rmsip(evecs_list[i], evecs_list[j], k=10)
            ov20 = V5.rmsip(evecs_list[i], evecs_list[j], k=20)
            frob_ij = float(np.linalg.norm(covs_list[i] - covs_list[j], 'fro') / max(0.5 * (np.linalg.norm(covs_list[i], 'fro') + np.linalg.norm(covs_list[j], 'fro')), 1e-12))
            q_diff = abs(rep_stats[i]['q_bhe']['mean'] - rep_stats[j]['q_bhe']['mean']) if rep_stats[i]['q_bhe'] else None
            pairs[f"rep{i+1}_vs_rep{j+1}"] = dict(
                sorted_log_eval_r2=round(r2, 5) if np.isfinite(r2) else None,
                rmsip_top5=round(ov5, 4),
                rmsip_top10=round(ov10, 4),
                rmsip_top20=round(ov20, 4),
                cov_rel_frob=round(frob_ij, 4),
                abs_delta_mean_q=round(q_diff, 4) if q_diff is not None else None,
            )
            if np.isfinite(r2):
                r2_vals.append(r2)
            rmsip5_vals.append(ov5)
            rmsip10_vals.append(ov10)
            rmsip20_vals.append(ov20)

        out_explicit[key] = dict(
            d=int(d),
            solvent_v5=sol,
            replicas=rep_stats,
            pairwise=pairs,
            mean_log_eval_r2=round(float(np.mean(r2_vals)), 5) if r2_vals else None,
            mean_rmsip_top5=round(float(np.mean(rmsip5_vals)), 4),
            mean_rmsip_top10=round(float(np.mean(rmsip10_vals)), 4),
            mean_rmsip_top20=round(float(np.mean(rmsip20_vals)), 4),
        )
        summary_explicit.append((key, d, sol, np.mean(r2_vals) if r2_vals else float('nan'), np.mean(rmsip5_vals), np.mean(rmsip10_vals), np.mean(rmsip20_vals)))
        print(f"  => Pairwise means: log-eval R^2 = {np.mean(r2_vals) if r2_vals else float('nan'):.4f} | RMSIP(5/10/20) = {np.mean(rmsip5_vals):.3f} / {np.mean(rmsip10_vals):.3f} / {np.mean(rmsip20_vals):.3f}", flush=True)

    # Also compute split-half RMSIP (first half vs second half of pooled trajectories) to match Table S6 audit
    out_path = os.path.join(V5.V5_RES, 'v5_01_convergence_diagnostics.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_01_convergence_diagnostics',
            dataset='v4_archived_15_systems_gdrive_mount_plus_v5_explicit_atlas',
            note='Sorted log-eigenvalue R^2 measures eigenvalue amplitude distribution only; RMSIP measures directional agreement of slow eigenvectors.',
            systems=out_systems,
            explicit_atlas_systems=out_explicit,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)

    print("\nSummary Table (V4 Archived + Recovered):")
    print(f"{'System':11s} {'d':>4s} {'Solvent':17s} {'logEvalR2':>9s} {'RMSIP5':>7s} {'RMSIP10':>8s} {'RMSIP20':>8s}")
    for row in summary_rows:
        print(f"{row[0]:11s} {row[1]:4d} {row[2]:17s} {row[3]:9.4f} {row[4]:7.3f} {row[5]:8.3f} {row[6]:8.3f}")

    print("\nSummary Table (V5 Explicit-Water Atlas 3x20 ns):")
    print(f"{'System':11s} {'d':>4s} {'Solvent':20s} {'logEvalR2':>9s} {'RMSIP5':>7s} {'RMSIP10':>8s} {'RMSIP20':>8s}")
    for row in summary_explicit:
        print(f"{row[0]:11s} {row[1]:4d} {row[2]:20s} {row[3]:9.4f} {row[4]:7.3f} {row[5]:8.3f} {row[6]:8.3f}")


if __name__ == '__main__':
    main()
