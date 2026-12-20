#!/usr/bin/env python3
"""
version5_revision/analysis/v5_02_lag_and_kinetics_audit.py
==========================================================
Phase 2C (Reviewer 2 Comment 3 & Q7):
  1. Computes full dihedral mean-scalar diffusivity curve:
       D_circ(tau) = [1 / (2 * tau * d)] * sum_i Var(wrap(theta_i(t+tau) - theta_i(t)))
       D_unw(tau)  = [1 / (2 * tau * d)] * sum_i Var(u_i(t+tau) - u_i(t))
     across tau in {1, 2, 5, 10, 20, 50, 100, 200, 400, 1000} ps for all 15 archived
     V4 systems, demonstrating clearly that tau=1 ps lies in the fast librational
     regime and quantifying the exact attenuation ratio D(1)/D(400) and D(1)/D(1000).
  2. Audits all 7 fast-folding / globular proteins in `r39_fast_folding_kinetics_v4.json`
     and directly recounts EXACT hysteretic core-to-core transitions (N_UF, N_FU) per
     replica on the raw trajectories, computing Poisson 95% CIs on every empirical
     MD MFPT (U->F and F->U) and explicitly flagging systems with <5 transitions or
     native-basin-only excursions (e.g., GB1, Ubiquitin, BBA5).
"""
import os
import sys
import json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
import v5_lib as V5

LAGS_PS = [1, 2, 5, 10, 20, 50, 100, 200, 400, 1000]
KINETIC_KEYS = ['chignolin', 'trpcage', 'bba', 'villin', 'wwdomain', 'gb1', 'ubiquitin']


def poisson_rate_ci95(count, total_time_ps):
    """Exact Garwood Poisson 95% CI for rate lambda = count / total_time_ps."""
    if count == 0:
        lo = 0.0
    else:
        lo = 0.5 * stats.chi2.ppf(0.025, 2 * count) / total_time_ps
    hi = 0.5 * stats.chi2.ppf(0.975, 2 * (count + 1)) / total_time_ps
    return float(lo), float(hi)


def count_hysteretic_transitions(q, q_unfold, q_fold):
    """Count exact U->F and F->U transitions with core hysteresis [q_unfold, q_fold].
    Returns counts and residence-time-based MFPTs (ps)."""
    q = np.asarray(q, dtype=np.float64)
    state = np.zeros(len(q), dtype=int)
    state[q <= q_unfold] = -1  # U
    state[q >= q_fold] = 1     # F

    # Track last visited core state
    last = 0
    n_uf = 0
    n_fu = 0
    t_in_u = 0
    t_in_f = 0
    for s in state:
        if s != 0:
            if last == -1 and s == 1:
                n_uf += 1
            elif last == 1 and s == -1:
                n_fu += 1
            last = s
        if last == -1:
            t_in_u += 1
        elif last == 1:
            t_in_f += 1

    mfpt_uf = (t_in_u / n_uf) if n_uf > 0 else None
    mfpt_fu = (t_in_f / n_fu) if n_fu > 0 else None
    return dict(
        n_frames=int(len(q)),
        n_uf=int(n_uf),
        n_fu=int(n_fu),
        time_in_u_ps=int(t_in_u),
        time_in_f_ps=int(t_in_f),
        mfpt_uf_ps=round(float(mfpt_uf), 2) if mfpt_uf is not None else None,
        mfpt_fu_ps=round(float(mfpt_fu), 2) if mfpt_fu is not None else None,
        q_min=round(float(np.min(q)), 4),
        q_max=round(float(np.max(q)), 4),
        frac_core_u=round(float(np.mean(q <= q_unfold)), 4),
        frac_core_f=round(float(np.mean(q >= q_fold)), 4),
    )


def main():
    print("=" * 72)
    print("V5-02: Dihedral D(tau) Lag Curves & 1D Folding Kinetics Transition Audit")
    print("=" * 72)

    lag_curves = {}
    for key in V5.ORDER_V4:
        try:
            sol, reps = V5.load_v4_archived_replicas(key, max_frames_per_rep=None, load_3d=False)
        except (FileNotFoundError, TimeoutError, OSError) as e:
            print(f"  {key:10s}: PENDING RECOVERY ({type(e).__name__})", flush=True)
            lag_curves[key] = dict(status='pending_recovery', reason=str(e)[:120])
            continue
        ang_list = [r['angles'] for r in reps]
        U_list, _ = V5.dpca_plus_unwrap(ang_list)
        d = ang_list[0].shape[1]
        min_len = min(len(a) for a in ang_list)

        d_circ, d_unw, d_circ_se = {}, {}, {}
        for lag in LAGS_PS:
            if lag >= min_len // 2:
                continue
            per_rep_c = []
            per_rep_u = []
            for a, U in zip(ang_list, U_list):
                dxc = V5.circular_increments(a, lag=lag)
                dxu = U[lag:] - U[:-lag]
                per_rep_c.append(float(np.mean(np.var(dxc, axis=0, ddof=1)) / (2.0 * lag)))
                per_rep_u.append(float(np.mean(np.var(dxu, axis=0, ddof=1)) / (2.0 * lag)))
            d_circ[str(lag)] = round(float(np.mean(per_rep_c)), 7)
            d_unw[str(lag)] = round(float(np.mean(per_rep_u)), 7)
            d_circ_se[str(lag)] = round(float(np.std(per_rep_c, ddof=1) / np.sqrt(len(per_rep_c))), 7)

        ratio_1_400 = (d_circ['1'] / d_circ['400']) if ('1' in d_circ and '400' in d_circ and d_circ['400'] > 0) else None
        ratio_1_1000 = (d_circ['1'] / d_circ['1000']) if ('1' in d_circ and '1000' in d_circ and d_circ['1000'] > 0) else None
        ratio_1_100 = (d_circ['1'] / d_circ['100']) if ('1' in d_circ and '100' in d_circ and d_circ['100'] > 0) else None
        lag_curves[key] = dict(
            d=int(d),
            solvent_v4=sol,
            D_circ_rad2_per_ps=d_circ,
            D_circ_se_rad2_per_ps=d_circ_se,
            D_unwrapped_rad2_per_ps=d_unw,
            ratio_D1_to_D100=round(ratio_1_100, 2) if ratio_1_100 else None,
            ratio_D1_to_D400=round(ratio_1_400, 2) if ratio_1_400 else None,
            ratio_D1_to_D1000=round(ratio_1_1000, 2) if ratio_1_1000 else None,
        )
        print(f"  {key:10s} (d={d:3d}, {sol:16s}): D(1)={d_circ.get('1',0):.5f} | D(20)={d_circ.get('20',0):.5f} | D(100)={d_circ.get('100',0):.5f} | D(400)={d_circ.get('400',0):.6f} | D1/D400={ratio_1_400}", flush=True)

    # Audit r39 transition counts using r39's EXACT frozen core definitions
    r39_path = os.path.join(V5.V4_DIR, 'results', 'r39_fast_folding_kinetics_v4.json')
    r39 = json.load(open(r39_path))
    kinetics_audit = {}
    print("\n--- Exact Transition Counts & Poisson 95% CIs (Using Frozen r39 Core Bounds) ---")
    for key in KINETIC_KEYS:
        cores = r39['systems'][key]['cores']
        q_u = float(cores['u_core_max'])
        q_f = float(cores['f_core_min'])
        sol, reps = V5.load_v4_archived_replicas(key, max_frames_per_rep=None, load_3d=False)

        per_rep = []
        tot_uf, tot_fu, tot_tu, tot_tf = 0, 0, 0, 0
        for r_idx, r in enumerate(reps, start=1):
            st = count_hysteretic_transitions(r['q_bhe'], q_u, q_f)
            st['replica'] = r_idx
            per_rep.append(st)
            tot_uf += st['n_uf']
            tot_fu += st['n_fu']
            tot_tu += st['time_in_u_ps']
            tot_tf += st['time_in_f_ps']

        r_uf_lo, r_uf_hi = poisson_rate_ci95(tot_uf, max(tot_tu, 1))
        r_fu_lo, r_fu_hi = poisson_rate_ci95(tot_fu, max(tot_tf, 1))
        mfpt_uf_hat = (tot_tu / tot_uf) if tot_uf > 0 else None
        mfpt_uf_ci = [round(1.0 / r_uf_hi, 1), round(1.0 / r_uf_lo, 1) if r_uf_lo > 0 else None] if tot_uf > 0 else None
        mfpt_fu_hat = (tot_tf / tot_fu) if tot_fu > 0 else None
        mfpt_fu_ci = [round(1.0 / r_fu_hi, 1), round(1.0 / r_fu_lo, 1) if r_fu_lo > 0 else None] if tot_fu > 0 else None

        # Pull r39 predicted MFPT and TPT for side-by-side honesty
        md_ref = r39['systems'][key].get('md_reference', {})
        gen_h = r39['systems'][key].get('generator_hierarchy', {})
        k2_info = gen_h.get('K2_calibrated_1d', {})

        kinetics_audit[key] = dict(
            solvent_v4=sol,
            q_unfold_core=round(q_u, 4),
            q_fold_core=round(q_f, 4),
            per_replica=per_rep,
            pooled_n_uf=int(tot_uf),
            pooled_n_fu=int(tot_fu),
            pooled_time_in_u_ps=int(tot_tu),
            pooled_time_in_f_ps=int(tot_tf),
            pooled_mfpt_uf_ps=round(mfpt_uf_hat, 1) if mfpt_uf_hat else None,
            pooled_mfpt_uf_poisson_ci95_ps=mfpt_uf_ci,
            pooled_mfpt_fu_ps=round(mfpt_fu_hat, 1) if mfpt_fu_hat else None,
            pooled_mfpt_fu_poisson_ci95_ps=mfpt_fu_ci,
            r39_md_ref=md_ref,
            r39_K2_summary={k: v for k, v in k2_info.items() if not isinstance(v, (list, dict))},
            sampling_warning=(
                'native_basin_excursion_only' if (q_u > 0.75 or (tot_uf + tot_fu) < 10)
                else 'finite_transitions_check_ci'
            ),
        )
        print(f"  {key:10s}: cores=[{q_u:.3f}, {q_f:.3f}] | N_UF={[p['n_uf'] for p in per_rep]} (sum={tot_uf}) | N_FU={[p['n_fu'] for p in per_rep]} (sum={tot_fu}) | MFPT_UF={mfpt_uf_hat} CI={mfpt_uf_ci}", flush=True)

    out_path = os.path.join(V5.V5_RES, 'v5_02_lag_and_kinetics_audit.json')
    with open(out_path, 'w') as f:
        json.dump(dict(
            analysis='v5_02_lag_and_kinetics_audit',
            lags_ps=LAGS_PS,
            dihedral_lag_curves=lag_curves,
            kinetics_transition_audit=kinetics_audit,
        ), f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
