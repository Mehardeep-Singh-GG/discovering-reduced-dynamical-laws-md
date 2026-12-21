#!/usr/bin/env python3
"""
version7_revision/scripts/build_si_v7_tex.py
============================================
Programmatic generator for the extended, publication-grade
SI_APPENDIX_JMM_V7.tex.

Reads empirical table cells and numeric values programmatically from
version5_revision/results/*.json, version6_revision/results/*.json,
and version7_revision/results/v7_01_true_dag_cholesky_benchmark.json.

Outputs:
  manuscripts/JMM_REVISION_V7/SI_APPENDIX_JMM_V7.tex
"""
import hashlib
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V5_RES = os.path.join(ROOT, 'version5_revision', 'results')
V6_RES = os.path.join(ROOT, 'version6_revision', 'results')
V7_RES = os.path.join(ROOT, 'version7_revision', 'results')
OUT_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V7')
OUT_TEX = os.path.join(OUT_DIR, 'SI_APPENDIX_JMM_V7.tex')

J1 = json.load(open(os.path.join(V5_RES, 'v5_01_convergence_diagnostics.json')))
J2 = json.load(open(os.path.join(V5_RES, 'v5_02_lag_and_kinetics_audit.json')))
J3 = json.load(open(os.path.join(V5_RES, 'v5_03_apo_hinges_distal_ci.json')))
J4 = json.load(open(os.path.join(V5_RES, 'v5_04_hmr_and_lag_benchmark.json')))
J5 = json.load(open(os.path.join(V5_RES, 'v5_05_explicit_atlas_scaling_and_sparsity.json')))
J6 = json.load(open(os.path.join(V5_RES, 'v5_06_explicit_thermal_scaling.json')))
J7 = json.load(open(os.path.join(V5_RES, 'v5_07_verified_bmrb_nmr_s2.json')))
J8 = json.load(open(os.path.join(V5_RES, 'v5_08_lopo_fixed_null.json')))
J9 = json.load(open(os.path.join(V5_RES, 'v5_master_audit.json')))
J61 = json.load(open(os.path.join(V6_RES, 'v6_01_matched_10ns_and_paired_ci.json')))
J62 = json.load(open(os.path.join(V6_RES, 'v6_02_sensitivity_and_provenance.json')))
J71 = json.load(open(os.path.join(V7_RES, 'v7_01_true_dag_cholesky_benchmark.json')))

ORDER_REF = [
    'ala1', 'ala2', 'chignolin', 'trpcage', 'bba', 'villin', 'wwdomain',
    'gb1', 'bpti', 'ubiquitin', 'barnase', 'lysozyme', 'dhfr', 'adk', 'mbp',
]
EXP_11 = [
    'ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin',
    'lysozyme', 'dhfr', 'adk', 'mbp',
]
EXP_10 = EXP_11[1:]
EXP_7 = EXP_11[:7]
EXP_6 = ['mbp', 'adk', 'dhfr', 'lysozyme', 'ubiquitin', 'gb1']
OU_7 = ['chignolin', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
ML_8 = ['chignolin', 'trpcage', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']

LABELS = {
    'ala1': 'Dialanine (ACE--ALA--NME)',
    'ala2': 'Trialanine (ACE--ALA$_2$--NME)',
    'chignolin': 'Chignolin (1UAO)',
    'trpcage': 'Trp-cage (1L2Y)',
    'bba': 'BBA5 (1FME)',
    'villin': 'Villin HP35 (2F4K)',
    'wwdomain': 'WW-FiP35 (2F21)',
    'gb1': 'GB1 (1PGA)',
    'bpti': 'BPTI (5PTI)',
    'ubiquitin': 'Ubiquitin (1UBQ)',
    'barnase': 'Barnase (1BNI)',
    'lysozyme': 'Lysozyme (1AKI)',
    'dhfr': 'Apo DHFR (1RX2)',
    'adk': 'Apo AdK (4AKE)',
    'mbp': 'Apo MBP (1OMP)',
}
SHORT = {
    'ala1': 'Dialanine',
    'ala2': 'Trialanine',
    'chignolin': 'Chignolin',
    'trpcage': 'Trp-cage',
    'bba': 'BBA5',
    'villin': 'Villin HP35',
    'wwdomain': 'WW-FiP35',
    'gb1': 'GB1',
    'bpti': 'BPTI',
    'ubiquitin': 'Ubiquitin',
    'barnase': 'Barnase',
    'lysozyme': 'Lysozyme',
    'dhfr': 'Apo DHFR',
    'adk': 'Apo AdK',
    'mbp': 'Apo MBP',
}


def esc(s):
    s = str(s)
    return (
        s.replace('\\', r'\textbackslash{}')
        .replace('_', r'\_')
        .replace('%', r'\%')
        .replace('&', r'\&')
        .replace('#', r'\#')
    )


def esc_wrap(s):
    """Escape LaTeX specials and allow clean line breaks after underscores."""
    s = str(s)
    return (
        s.replace('\\', r'\textbackslash{}')
        .replace('_', r'\_\allowbreak{}')
        .replace('%', r'\%')
        .replace('&', r'\&')
        .replace('#', r'\#')
    )


def f(v, nd=3, sign=False):
    if v is None:
        return '---'
    fmt = f'{{:+,.{nd}f}}' if sign else f'{{:,.{nd}f}}'
    return fmt.format(float(v))


def f_plain(v, nd=3, sign=False):
    if v is None:
        return '---'
    fmt = f'{{:+.{nd}f}}' if sign else f'{{:.{nd}f}}'
    return fmt.format(float(v))


def fp(v):
    if v is None:
        return '---'
    val = float(v)
    if val == 0.0:
        return '$<5\\times 10^{-4}$'
    if val < 1e-3:
        mant, exp = f'{val:.2e}'.split('e')
        return f'${mant}\\times 10^{{{int(exp)}}}$'
    return f'${val:.3f}$'


def sha256_file(rel_path):
    abs_path = os.path.join(ROOT, rel_path)
    if not os.path.exists(abs_path):
        return 'unavailable'
    h = hashlib.sha256()
    with open(abs_path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def sol_label(raw):
    r = str(raw).lower()
    if 'explicit' in r:
        return 'Explicit TIP3P-FB PME'
    if 'obc2' in r:
        return 'Implicit OBC2'
    if 'gbn2' in r:
        return 'Implicit GBn2'
    return esc(raw)


# ---------------------------------------------------------------------------
# SECTION S1: Protocols, 45-run registry, and Exact Unique Sampling Reconciliation
# ---------------------------------------------------------------------------
def build_s1():
    sp = J62['sampling_and_provenance']
    rec = sp['reconciliation']
    s1a_ref = rec['table_s1a_reference_cohort']
    s1b_new = rec['table_s1b_new_explicit_runs']
    s1b_rec = rec['table_s1b_exact_seed_recoveries']
    s1b_exec = rec['table_s1b_total_executed_during_revision']
    uniq = rec['unique_dataset_totals']
    excl = rec['excluded_smoke_and_pilot_manifests']

    imp_rows, exp_rows = [], []
    imp_ns_sum = 0.0
    exp_ns_sum = 0.0
    for k in ORDER_REF:
        s = J1['systems'][k]
        meta = sp['table_s1a_per_system'][k]
        sol_raw = s['solvent_v4']
        is_exp = 'explicit' in sol_raw
        if is_exp:
            sol_lbl = 'TIP3P-FB (PME)'
            dt_hmr = '4.0 fs / 1.5 amu HMR'
            eq = '500 min + 50 ps NVT + 150 ps NPT'
            exp_ns_sum += float(meta['total_ns'])
        elif 'obc2' in sol_raw:
            sol_lbl = 'OBC2 (implicit)'
            dt_hmr = '2.0 fs / un-repartitioned'
            eq = '500 min + 10 ps NVT'
            imp_ns_sum += float(meta['total_ns'])
        else:
            sol_lbl = 'GBn2 (implicit)'
            dt_hmr = '4.0 fs / 1.5 amu HMR'
            eq = '500 min + 10 ps NVT'
            imp_ns_sum += float(meta['total_ns'])
        ns_str = '/'.join(f"{r['total_ns']:.1f}" for r in s['replicas'])
        row = (
            f"{LABELS[k]} & {s['d']} & \\texttt{{ff99SB-ILDN}} & {sol_lbl} & "
            f"{dt_hmr} & {eq} & {ns_str} & {meta['total_ns']:.1f} \\\\"
        )
        if is_exp:
            exp_rows.append(row)
        else:
            imp_rows.append(row)

    bs_order = [
        'HMR control (0.2 ps)',
        'Explicit T-sweep (280-340 K)',
        'Explicit atlas (S)',
        'Explicit atlas (M)',
        'Exact-seed recovery',
    ]
    bs_rows = []
    for bl in bs_order:
        b = sp['table_s1b_batch_summary'][bl]
        bl_tex = bl.replace('280-340 K', '280--340 K')
        sol_mix = (
            f"{b['n_explicit']} exp."
            if b['n_implicit'] == 0
            else f"{b['n_explicit']} exp., {b['n_implicit']} imp."
        )
        role_note = 'Reproduces Table S1a seeds' if bl == 'Exact-seed recovery' else 'New unique explicit sampling'
        bs_rows.append(
            f"{bl_tex} & {b['n_runs']} & {sol_mix} & {b['total_ns']:.1f} & "
            f"{b['total_frames']:,} & {role_note} \\\\"
        )

    reg_rows = []
    for r in sorted(sp['table_s1b_runs_registry'], key=lambda x: (x['batch_label_v6'], x['run_id'])):
        bl_tex = r['batch_label_v6'].replace('280-340 K', '280--340 K')
        hmr_lbl = '1.5 amu' if float(r['hmr_amu']) > 1.1 else '1.008 amu'
        sha_p = str(r['trajectory_sha256'])[:12]
        sol_s = 'TIP3P-FB' if 'explicit' in r['solvent'] else ('GBn2' if 'gbn2' in r['solvent'] else 'OBC2')
        reg_rows.append(
            f"\\texttt{{{esc(r['run_id'])}}} & {bl_tex} & {sol_s} & "
            f"{float(r['temperature_k']):.0f} & {float(r['time_step_fs']):.1f} ({hmr_lbl}) & "
            f"{float(r['stride_ps']):.1f} & {float(r['total_time_ns']):.1f} & "
            f"{int(r['total_frames']):,} & \\texttt{{{sha_p}\\ldots}} \\\\"
        )

    rec_runs = [r for r in sp['table_s1b_runs_registry'] if r['batch_label_v6'] == 'Exact-seed recovery']
    rec_exp_ns = sum(float(r['total_time_ns']) for r in rec_runs if 'explicit' in r['solvent'])
    rec_imp_ns = sum(float(r['total_time_ns']) for r in rec_runs if 'explicit' not in r['solvent'])
    tot_exec_exp = s1b_new['n_runs'] + int(s1b_rec['n_explicit'])
    tot_exec_imp = int(s1b_rec['n_implicit'])

    arith_ok = all(rec['arithmetic_checks'].values())
    assert arith_ok, f"Sampling reconciliation arithmetic checks failed: {rec['arithmetic_checks']}"

    return rf"""
\section{{Complete Simulation Protocols, Force-Field Parameters, and Exact Unique Sampling Reconciliation}}
\label{{sec:S1}}

This section documents every atomistic and implicit-solvent simulation parameter used across the study, enumerates the complete SHA-256-verified registry of production trajectories, and presents an explicit accounting reconciliation proving that no trajectory duration is double-counted between the baseline reference cohort and the explicit-solvent revision runs.

\subsection{{Force-Field, Solvation, and Structure-Preparation Specifications}}
All molecular dynamics (MD) trajectories were generated with OpenMM (version 8.6.1 for all newly executed runs) under a single protein force field, \texttt{{AMBER ff99SB-ILDN}} (Lindorff-Larsen et al.\ 2010), ensuring that cross-system scaling, multi-lag mobility attenuation, precision-matrix sparsity, and experimental $^{{15}}$N NMR order-parameter comparisons are free of force-field confounding.

\begin{{itemize}}[leftmargin=1.4em,itemsep=2pt,topsep=2pt]
  \item \textbf{{Explicit-solvent simulations (\texttt{{TIP3P-FB}} PME).}} Solutes were placed in periodic rhombic-dodecahedral/orthorhombic water boxes with at least $1.2\text{{ nm}}$ solute-to-edge padding using the \texttt{{TIP3P-FB}} water model (Wang et al.\ 2014). Counterions ($\mathrm{{Na}}^+$ and $\mathrm{{Cl}}^-$) were added to neutralize net solute charge and reach a physiological ionic strength of $0.15\text{{ M}}$ NaCl. Electrostatic interactions were computed by particle-mesh Ewald (PME) summation with a $1.0\text{{ nm}}$ direct-space cutoff and a matching $1.0\text{{ nm}}$ Lennard--Jones cutoff.
  \item \textbf{{Implicit-solvent reference simulations (\texttt{{GBn2}} and \texttt{{OBC2}}).}} Nine small-to-medium reference peptides and proteins were modeled with \texttt{{GBn2}} generalized Born implicit solvation ($4.0\text{{ fs}}$ timestep, $1.5\text{{ amu}}$ hydrogen mass repartitioning [HMR]), while two reference globular proteins (\texttt{{GB1}} and \texttt{{Ubiquitin}}) were modeled with \texttt{{OBC2}} implicit solvation ($2.0\text{{ fs}}$ timestep, un-repartitioned $1.008\text{{ amu}}$ hydrogen masses). All implicit-solvent systems are explicitly separated from explicit-solvent totals and never pooled into explicit-solvent scaling regressions or sparse-precision benchmarks.
  \item \textbf{{Thermostat and integrator.}} Equations of motion were integrated using the BAOAB splitting scheme implemented in OpenMM's \texttt{{LangevinMiddleIntegrator}} (Leimkuhler and Matthews 2013) with friction coefficient $\gamma = 1.0\text{{ ps}}^{{-1}}$ and target temperature $T = 300\text{{ K}}$ (or $T \in \{{280, 300, 320, 340\}}\text{{ K}}$ for the explicit-water thermal sensitivity series in Section~\ref{{sec:S7}}). All covalent bonds involving hydrogen atoms were constrained via SHAKE/SETTLE (\texttt{{HBonds}}).
  \item \textbf{{Structure preparation and heterogen stripping.}} Starting crystal structures were processed with \texttt{{PDBFixer}} to add missing heavy atoms and hydrogen atoms at physiological pH (7.0). Crucially, for \textit{{E.\ coli}} dihydrofolate reductase (\texttt{{DHFR}}, PDB \texttt{{1RX2}}), all crystallographic heterogens---specifically the bound substrate analog folate and cofactor $\mathrm{{NADP}}^+$---were stripped prior to solvation so that the simulated ensemble corresponds strictly to the ligand-free apo state. Capped model peptides (dialanine \texttt{{ACE--ALA--NME}} and trialanine \texttt{{ACE--ALA}}$_2$\texttt{{--NME}}) were generated in extended conformation with standard neutral acetyl and $N$-methylamide termini.
\end{{itemize}}

\subsection{{Equilibration, HMR Control Protocol, and Zero-Discard Frame Accounting}}
Every explicit-solvent trajectory underwent a deterministic four-stage protocol: (i) $500$ steps of L-BFGS energy minimization; (ii) $50\text{{ ps}}$ NVT heating and local relaxation to target temperature; (iii) $150\text{{ ps}}$ NPT density equilibration using an isotropic Monte Carlo barostat at $1\text{{ bar}}$ ($25$-step move interval); and (iv) removal of the barostat followed by constant-volume (NVT) production recording. Implicit-solvent reference runs underwent $500$ steps of energy minimization and $10\text{{ ps}}$ NVT equilibration prior to production.

For production simulations employing HMR, hydrogen masses were repartitioned to $1.5\text{{ amu}}$ (subtracting the mass difference from the bonded heavy atom so total molecular mass is conserved) with a $4.0\text{{ fs}}$ integration timestep (Hopkins et al.\ 2015). To verify that this combined integration protocol does not distort the averaged backbone dihedral mobility observable relative to standard atomistic integration, matched explicit \texttt{{TIP3P-FB}} control pairs ($10.0\text{{ ns}}$ each, $0.2\text{{ ps}}$ saving stride) were executed on \texttt{{Chignolin}} and \texttt{{GB1}} comparing ($4.0\text{{ fs}}$, $1.5\text{{ amu}}$ HMR) against un-repartitioned ($2.0\text{{ fs}}$, $1.008\text{{ amu}}$) dynamics (Section~\ref{{sec:S6}}). Every production frame written after equilibration is retained in analysis (\textbf{{0 discarded frames}}). Two minimal $10\text{{ ps}}$ pipeline smoke checks (\texttt{{smoke\_ala1\_10ps}}, \texttt{{smoke\_omen\_ala1\_10ps}}) and two $0.004\text{{ ns}}$ pilot manifest stubs from initial setup are excluded from all production totals and analyses.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S1a}} Baseline {s1a_ref['n_systems']}-system reference cohort simulated with \texttt{{AMBER ff99SB-ILDN}} (zero discarded production frames; \texttt{{DHFR 1RX2}} simulated apo after stripping folate and $\mathrm{{NADP}}^+$; explicit subtotals reconcile to Table~S1c)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c l l l l c r@{{}}}}
\toprule
System & $d$ & Force Field & Solvent Model & Timestep / HMR & Equilibration & Rep.\ Lengths (ns) & Total (ns) \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Implicit-solvent reference systems ({s1a_ref['implicit_n_systems']} systems)}}}} \\
{chr(10).join(imp_rows)}
\midrule
\textbf{{Implicit subtotal}} & --- & --- & {s1a_ref['implicit_n_systems']} systems & --- & --- & NVT (0 disc.) & \textbf{{{imp_ns_sum:.1f}}} \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Explicit-solvent reference enzymes ({s1a_ref['explicit_enzymes_n_systems']} systems, \texttt{{TIP3P-FB}} PME, $0.15\text{{ M}}$ NaCl)}}}} \\
{chr(10).join(exp_rows)}
\midrule
\textbf{{Explicit enzyme subtotal}} & --- & --- & {s1a_ref['explicit_enzymes_n_systems']} systems & --- & --- & NVT (0 disc.) & \textbf{{{exp_ns_sum:.1f}}} \\
\midrule
\textbf{{Table S1a subtotal}} & --- & \texttt{{ff99SB-ILDN}} & {s1a_ref['n_systems']} systems & --- & --- & NVT (0 disc.) & \textbf{{{s1a_ref['total_ns']:.1f}}} \\
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\subsection{{Complete Production Run Registry and Unique Sampling Reconciliation}}
Table~S1b summarizes the {s1b_exec['n_runs']} production MD runs executed during the explicit-solvent expansion and verification phase, grouped into five mutually exclusive categories. Because {s1b_rec['n_runs']} of these runs ({s1b_rec['total_ns']:.1f}~ns, {s1b_rec['total_frames']:,}~frames: {s1b_rec['n_explicit']} explicit and {s1b_rec['n_implicit']} implicit) are \emph{{exact-seed recoveries}} reproducing trajectories already accounted for inside Table~S1a, Table~S1c explicitly separates newly executed revision compute ({s1b_exec['total_ns']:.1f}~ns) from unique dataset duration (\textbf{{{uniq['grand_total_unique_ns']:,.1f}~ns = {uniq['grand_total_unique_us']:.3f}~$\mu$s}}).

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S1b-summary}} Mutually exclusive breakdown of all {s1b_exec['n_runs']} production runs executed during the explicit-solvent expansion and exact-seed verification phase}}
\begin{{tabular}}{{@{{}}l c c r r l@{{}}}}
\toprule
Batch Category & Runs & Solvent Mix & Duration (ns) & Frames & Role in Dataset Totals \\
\midrule
{chr(10).join(bs_rows)}
\midrule
\textbf{{Total newly executed compute}} & \textbf{{{s1b_exec['n_runs']}}} & {tot_exec_exp} exp., {tot_exec_imp} imp. & \textbf{{{s1b_exec['total_ns']:.1f}}} & \textbf{{{s1b_exec['total_frames']:,}}} & Includes {s1b_rec['total_ns']:.1f} ns exact-seed recoveries \\
\textbf{{New unique explicit runs only}} & \textbf{{{s1b_new['n_runs']}}} & {s1b_new['n_runs']} exp. & \textbf{{{s1b_new['total_ns']:.1f}}} & \textbf{{{s1b_new['total_frames']:,}}} & Added to Table S1a for unique total \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\setlength{{\LTcapwidth}}{{\textwidth}}
{{\scriptsize
\begin{{longtable}}{{@{{}}l l l c c c r r l@{{}}}}
\caption*{{\textbf{{Table S1b}} Complete SHA-256-verified registry of all {s1b_exec['n_runs']} production MD runs executed during the explicit-solvent expansion and verification phase (\texttt{{AMBER ff99SB-ILDN}}, NVT production, 0 discarded frames; excluded smoke/pilot manifests: {excl['v5_smoke_count']} smoke + {excl['v4_pilot_count']} pilot stubs)}} \\
\toprule
Run ID & Category & Solvent & $T$ (K) & $\Delta t$ (fs, HMR) & Stride (ps) & ns & Frames & SHA-256 Prefix \\
\midrule
\endfirsthead
\multicolumn{{9}}{{l}}{{\textit{{Table S1b (continued)}}}} \\
\toprule
Run ID & Category & Solvent & $T$ (K) & $\Delta t$ (fs, HMR) & Stride (ps) & ns & Frames & SHA-256 Prefix \\
\midrule
\endhead
\midrule
\multicolumn{{9}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(reg_rows)}
\end{{longtable}}
}}

\begin{{table*}}[!htbp]
\centering\small
\caption*{{\textbf{{Table S1c}} Exact unique sampling duration reconciliation preventing any double-counting between Table~S1a (reference cohort) and Table~S1b (revision executions). All arithmetic invariants are verified programmatically (\texttt{{True}} across 9/9 checks).}}
\label{{tab:S1c}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l r r r l@{{}}}}
\toprule
Accounting Component & Implicit (ns) & Explicit \texttt{{TIP3P-FB}} (ns) & Total (ns) & Double-Counting Guard \\
\midrule
Baseline reference cohort (Table S1a; {s1a_ref['n_systems']} systems) & {s1a_ref['implicit_ns']:.1f} & {s1a_ref['explicit_enzymes_ns']:.1f} & {s1a_ref['total_ns']:.1f} & 11 implicit + 4 explicit enzymes \\
New explicit atlas --- small (S; 12 runs, 4 systems $\times 3\times 20$ ns) & 0.0 & {s1b_new['breakdown']['Explicit atlas (S)']['total_ns']:.1f} & {s1b_new['breakdown']['Explicit atlas (S)']['total_ns']:.1f} & New unique trajectories \\
New explicit atlas --- medium (M; 9 runs, 3 systems $\times 3\times 20$ ns) & 0.0 & {s1b_new['breakdown']['Explicit atlas (M)']['total_ns']:.1f} & {s1b_new['breakdown']['Explicit atlas (M)']['total_ns']:.1f} & New unique trajectories \\
New HMR control pairs (4 runs, $0.2$ ps stride) & 0.0 & {s1b_new['breakdown']['HMR control (0.2 ps)']['total_ns']:.1f} & {s1b_new['breakdown']['HMR control (0.2 ps)']['total_ns']:.1f} & New unique trajectories \\
New explicit $T$-sweeps (280--340 K; 9 runs, 3 systems) & 0.0 & {s1b_new['breakdown']['Explicit T-sweep (280-340 K)']['total_ns']:.1f} & {s1b_new['breakdown']['Explicit T-sweep (280-340 K)']['total_ns']:.1f} & New unique trajectories ($300$ K R1 reused) \\
\midrule
\textbf{{Subtotal: newly added unique explicit runs ({s1b_new['n_runs']} runs)}} & 0.0 & \textbf{{{s1b_new['total_ns']:.1f}}} & \textbf{{{s1b_new['total_ns']:.1f}}} & {s1b_new['total_frames']:,} saved frames \\
\midrule
Exact-seed recoveries ({s1b_rec['n_runs']} runs: {s1b_rec['n_explicit']} exp., {s1b_rec['n_implicit']} imp.) & \textit{{({rec_imp_ns:.1f})}} & \textit{{({rec_exp_ns:.1f})}} & \textit{{({s1b_rec['total_ns']:.1f})}} & \textbf{{EXCLUDED}} (already in Table S1a) \\
\midrule
\textbf{{Grand Total Unique Simulation Time}} & \textbf{{{uniq['unique_implicit_gbn2_obc2_ns']:.1f}}} & \textbf{{{uniq['unique_explicit_tip3pfb_ns']:.1f}}} & \textbf{{{uniq['grand_total_unique_ns']:,.1f}}} & \textbf{{{uniq['grand_total_unique_us']:.3f}~$\mu$s unique}} \\
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\insightbox{{Physical Insight \& Reproducibility Takeaway}}{{Separating \emph{{newly executed compute}} ({s1b_exec['total_ns']:.1f}~ns, {s1b_exec['total_frames']:,}~frames) from \emph{{unique dataset duration}} ({uniq['grand_total_unique_ns']:,.1f}~ns = {uniq['grand_total_unique_us']:.3f}~$\mu$s) eliminates an easy accounting pitfall: exact-seed recoveries verify byte-level reproducibility of archived seeds without artificially inflating the reported statistical sample size. Moreover, isolating the {uniq['unique_explicit_tip3pfb_ns']:.1f}~ns of uniform \texttt{{TIP3P-FB}} explicit-solvent trajectories from the {uniq['unique_implicit_gbn2_obc2_ns']:.1f}~ns of implicit-solvent controls guarantees that every headline scaling, precision-matrix, and thermal claim is supported by physically consistent explicit-water solvent friction and hydrogen bonding.}}
"""


# ---------------------------------------------------------------------------
# SECTION S2: Mathematical Framework, Step-by-Step Proofs & Validity Limits
# ---------------------------------------------------------------------------
def build_s2():
    # Exact Theorem S2 DAG FDT OU numbers from v7_01
    ou_dag = J71['ou_discrepancy_dag']
    tau_mins = [ou_dag[k]['dag_fdt_ou']['model_implied_min_tau_relax_ps'] for k in OU_7]
    tau_meds = [ou_dag[k]['dag_fdt_ou']['model_implied_median_tau_relax_ps'] for k in OU_7]
    rel1 = [ou_dag[k]['dag_fdt_ou']['per_lag_ps']['1']['rel_frob_ou_vs_md'] for k in OU_7]
    rel100 = [ou_dag[k]['dag_fdt_ou']['per_lag_ps']['100']['rel_frob_ou_vs_md'] for k in OU_7]
    # MBP exact factor & precision sparsity from v7_01
    mbp_cg = J71['primary_10_proteins_lag1ps']['mbp']['estimators']['dag_contact_1e4']
    mbp_d = J71['primary_10_proteins_lag1ps']['mbp']['d']
    mbp_s005 = 100.0 * J5['uniform_explicit_11']['mbp']['sparsity_eps005']
    # Legacy inconsistent empirical-S plug-in asymmetry range from v6_01
    ou_v6 = J61['ou_increment_discrepancy']
    asyms = [ou_v6[k]['plugin_empirical_sigma_expm']['max_expAtau_Sigma_asym_rel'] for k in OU_7]

    return rf"""
\section{{Mathematical Framework, Step-by-Step Proofs, and Validity Limits}}
\label{{sec:S2}}

This section collects the complete derivations underlying our toroidal coordinate preprocessing, exact sparse directed acyclic contact-graph Cholesky precision factorization, continuous-time Ornstein--Uhlenbeck (OU) interpretation, detailed-balance symmetry, small-angle NMR order-parameter proxy, and finite-lag diffusivity attenuation. Where an empirical claim relies on modeling approximations rather than exact identities, we deliberately classify the statement as a \emph{{Proposition}} and enumerate its exact validity limits and counterexamples.

\begin{{theorem}}[S1: Maximal-Gap Circular Unwrapping and Periodic Well-Posedness]
\label{{thm:S1}}
Let $\theta_1, \ldots, \theta_N \in [-\pi, \pi)$ denote $N$ samples of a single backbone torsion angle on the circle $\mathbb{{S}}^1 = \mathbb{{R}} / (2\pi\mathbb{{Z}})$, partitioned into $B$ equal histogram bins $I_b = [-\pi + (b-1)\delta,\, -\pi + b\delta)$ of width $\delta = 2\pi / B$. Let $b^\star \in \arg\min_{{1\le b\le B}} n_b$ be a lowest-occupancy bin with midpoint $c^\star$, and define the branch-cut shift $\varphi^\star = c^\star - \pi$ and unwrapped coordinates
\begin{{equation}}
\tilde{{\theta}}_n \;=\; \operatorname{{wrap}}_{{[-\pi,\pi)}}\!\big(\theta_n - \varphi^\star\big) \;\in\; [-\pi, \pi), \qquad n = 1, \ldots, N.
\end{{equation}}
Then: (i) the coordinate transformation is an exact isometry on $\mathbb{{S}}^1$ preserving all geodesic short-lag increments $\Delta\theta_n(\tau) = \operatorname{{wrap}}_{{[-\pi,\pi)}}(\theta_{{n+\tau}} - \theta_n)$ whenever $|\theta_{{n+\tau}} - \theta_n| < \pi$; (ii) it is strictly invariant to any global rigid angular shift $\theta_n \mapsto \operatorname{{wrap}}_{{[-\pi,\pi)}}(\theta_n + \alpha_0)$ (modulo bin quantization $\mathcal{{O}}(\delta)$); (iii) it preserves the original dimensionality $d$ (unlike $\cos\theta/\sin\theta$ doubling, which embeds $d$ torsions in $\mathbb{{R}}^{{2d}}$ with rank-deficient radial fluctuations); and (iv) for any unimodal or finitely supported angular distribution whose true empty gap exceeds $\delta$, placing the branch cut at $c^\star$ achieves the exact global minimum of the empirical sample variance $\widehat{{\operatorname{{Var}}}}(\tilde{{\theta}})$ over all cyclic branch-cut choices.
\end{{theorem}}
\begin{{proof}}
Property (i) follows immediately from translational invariance of the quotient metric $d_{{\mathbb{{S}}^1}}(u,v) = |\operatorname{{wrap}}_{{[-\pi,\pi)}}(u-v)|$: $(\theta_{{n+\tau}}-\varphi^\star) - (\theta_n-\varphi^\star) = \theta_{{n+\tau}}-\theta_n \pmod{{2\pi}}$. For (ii), adding a constant $\alpha_0$ permutes the cyclic histogram counts $n_b$ identically up to bin-edge discretization of width $\delta = 2\pi/B$, shifting $c^\star$ by $\alpha_0 + \mathcal{{O}}(\delta)$ so that $\tilde{{\theta}}_n$ is invariant up to $\mathcal{{O}}(\delta)$. Property (iii) holds by construction since the map $\mathbb{{S}}^1 \to [-\pi,\pi)$ is bijective and one-to-one in coordinate count.

For (iv), suppose $\operatorname{{supp}}(\mu) \subset \mathbb{{S}}^1$ omits an open arc of length $L > \delta$ containing the bin $I_{{b^\star}}$ ($n_{{b^\star}} = 0$). Then the unwrapped samples lie inside a connected interval $[a, b] \subset [-\pi, \pi)$ of length $b - a \le 2\pi - L < 2\pi$. Any alternative branch cut $\varphi \neq \varphi^\star$ that enters the support splits the distribution into two subsets separated by an artificial jump of magnitude $2\pi$, say $S_1 \subset [-\pi, \pi)$ shifted downward by $2\pi$ relative to $S_2$ with mass $p \in (0, 1)$ and $1-p$ respectively. Writing $\mu_1, \mu_2$ for the conditional means of the two pieces in the unsplit representation ($0 < \mu_2 - \mu_1 < 2\pi$), splitting increases the sample variance by
\begin{{equation}}
\Delta\operatorname{{Var}} \;=\; p(1-p)\Big[(\mu_2 - \mu_1 - 2\pi)^2 - (\mu_2 - \mu_1)^2\Big] \;=\; 4\pi p(1-p)\big(\pi - (\mu_2 - \mu_1)\big).
\end{{equation}}
Because the uncut distribution lies inside an arc of length $2\pi - L$, whenever the support occupies less than a semicircle (arc length $< \pi$, ensuring $\mu_2 - \mu_1 < \pi$), $\Delta\operatorname{{Var}} > 0$. Consequently, cutting inside an empty maximal gap eliminates spurious $2\pi$ wrapping variance and reproduces the continuous linear topology locally (dPCA+; Sittel, Filk, and Stock 2017).
\end{{proof}}
\textbf{{Edge case and practical boundary.}} If a solvent-exposed torsion (e.g., dialanine $\phi/\psi$ or a disordered terminus) visits the \emph{{entire}} circle $[-\pi, \pi)$ with no empty bin ($n_{{b^\star}} > 0$), no single branch cut can avoid occasional boundary crossings. In that regime, $\operatorname{{wrap}}_{{[-\pi,\pi)}}(\theta_{{n+\tau}} - \theta_n)$ remains exact for computing \emph{{short-lag increments}} $\Delta\bm{{\theta}}(\tau)$ and finite-lag mobilities $\hat{{\mathbf{{D}}}}(\tau)$, while covariance estimation uses the minimal-density cut $\varphi^\star$ (noting that residual boundary crossings contribute small non-Gaussian tails in those few coordinates).
\insightbox{{Physical Intuition (Theorem S1)}}{{Think of a circular clock face describing a backbone torsion. A native $\alpha$-helix $\phi$ angle oscillates near $-60^\circ$; putting the branch cut at $\pm 180^\circ$ keeps it cleanly centered. By contrast, a $\beta$-strand $\psi$ angle oscillates near $+170^\circ$ and $-170^\circ$---physically only $20^\circ$ apart! Naive unwrapping reports a fake $340^\circ$ jump and destroys PCA eigenvectors. Maximal-gap shifting rotates the ``seam'' into the Ramachandran region the protein never visits, keeping every native basin intact without doubling the dimension from $d$ to $2d$.}}

\begin{{theorem}}[S2: Directed Acyclic Contact-Graph Cholesky Precision Factorization]
\label{{thm:S2}}
Let $\mathbf{{X}} \in \mathbb{{R}}^{{n\times d}}$ denote the training matrix of backbone coordinates (or finite-lag increments), arranged in \emph{{block $\phi$-then-$\psi$ coordinate ordering}} $(\phi_1,\ldots,\phi_{{d/2}},\psi_1,\ldots,\psi_{{d/2}})$ (all $\phi$ angles ordered $\mathrm{{N}}\to\mathrm{{C}}$ followed by all $\psi$ angles ordered $\mathrm{{N}}\to\mathrm{{C}}$, matching the loader concatenation \texttt{{np.concatenate([phi, psi], axis=1)}}) with sample mean $\bm{{\mu}} = \frac{{1}}{{n}}\sum_{{m=1}}^n \mathbf{{X}}_{{m,\cdot}}$ and centered columns $\mathbf{{y}}_i = \mathbf{{X}}_{{\cdot,i}} - \mu_i$ ($i = 1, \ldots, d$). Let $r(i)$ be the residue index of torsion $i$, and define the undirected residue-level backbone-plus-contact graph $\mathcal{{G}} = (V, \mathcal{{E}})$ with vertex set $V = \{{1, \ldots, d\}}$ and edge set
\begin{{equation}}
\mathcal{{E}} \;=\; \underbrace{{\big\{{(i,j) : i \neq j,\; |r(i)-r(j)| \le w\big\}}}}_{{\mathcal{{E}}_{{\mathrm{{band}}}}(w=2)}} \;\cup\; \underbrace{{\big\{{(i,j) : |r(i)-r(j)| \ge 4,\; d_{{ij}}^{{C_\alpha}} < r_c\big\}}}}_{{\mathcal{{E}}_c(r_c)}},
\end{{equation}}
where $d_{{ij}}^{{C_\alpha}}$ is the inter-residue $C_\alpha$ distance in the reference structure. Orient edges acyclically along this block $\phi$-then-$\psi$ coordinate ordering to define predecessor parent sets $\mathrm{{pa}}(i) = \{{j < i : (i,j) \in \mathcal{{E}}\}}$ with size $k_i = |\mathrm{{pa}}(i)|$. For each node $i = 1, \ldots, d$ with $k_i > 0$, assemble only the local $k_i \times k_i$ sample Gram matrix $\mathbf{{G}} = (\mathbf{{X}}_{{\mathrm{{pa}}(i)}}^\top \mathbf{{X}}_{{\mathrm{{pa}}(i)}})/(n-1)$ (where $\mathbf{{X}}_{{\mathrm{{pa}}(i)}}$ has centered columns) and apply multiplicative diagonal shrinkage with parameter $\lambda \in [0, 1)$:
\begin{{equation}}
\mathbf{{G}}_r \;=\; (1 - \lambda)\mathbf{{G}} \;+\; \lambda\operatorname{{diag}}(\mathbf{{G}}), \qquad
\mathbf{{r}}_i \;=\; (1 - \lambda)\,\frac{{\mathbf{{X}}_{{\mathrm{{pa}}(i)}}^\top \mathbf{{y}}_i}}{{n-1}},
\end{{equation}}
solve $\mathbf{{b}}_i = \mathbf{{G}}_r^{{-1}}\mathbf{{r}}_i$, and compute the strictly positive conditional residual variance
\begin{{equation}}
\hat{{\sigma}}_i^2 \;=\; \max\!\big(\epsilon_{{\min}},\, \widehat{{\operatorname{{Var}}}}(\mathbf{{y}}_i) - \mathbf{{b}}_i^\top \mathbf{{r}}_i\big), \qquad \epsilon_{{\min}} = 10^{{-8}}
\end{{equation}}
(with $\hat{{\sigma}}_i^2 = \max(\epsilon_{{\min}}, \widehat{{\operatorname{{Var}}}}(\mathbf{{y}}_i))$ when $k_i = 0$). Assembling the unit lower-triangular factor $\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}} \in \mathbb{{R}}^{{d\times d}}$ in compressed sparse row (CSR) format---with $L_{{i,i}} = 1$ and $L_{{i,j}} = -(\mathbf{{b}}_i)_j$ for $j \in \mathrm{{pa}}(i)$---and $\mathbf{{D}}_\varepsilon = \operatorname{{diag}}(\hat{{\sigma}}_1^2, \ldots, \hat{{\sigma}}_d^2)$, define the sparse precision estimator
\begin{{equation}}
\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} \;=\; \mathbf{{L}}^\top \mathbf{{D}}_\varepsilon^{{-1}} \mathbf{{L}} \;=\; (\mathbf{{I}} - \mathbf{{B}})^\top \mathbf{{D}}_\varepsilon^{{-1}} (\mathbf{{I}} - \mathbf{{B}}).
\end{{equation}}
This exact zero-dense-allocation algorithm is implemented in \texttt{{v7\_01\_true\_dag\_cholesky\_benchmark.py}} (\texttt{{fit\_dag\_cholesky}}), which never allocates a dense $d\times d$ covariance or precision matrix, never calls dense \texttt{{eigvalsh}} or \texttt{{slogdet}}, and stores only the CSR arrays of $\mathbf{{L}}$ (\texttt{{float64}} values, \texttt{{int32}} indices/indptr), $\hat{{\bm{{\sigma}}}}^2$, and the frozen training mean $\bm{{\mu}}$. Then:
\begin{{enumerate}}[leftmargin=1.5em,itemsep=1pt,topsep=2pt]
  \item \textbf{{Exact strict positive definiteness (SPD):}} $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} = \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}^\top \succ 0$ unconditionally for every $\lambda \in (0, 1)$ and $\epsilon_{{\min}} > 0$, even when $n < d$ or $\mathcal{{G}}$ is non-chordal.
  \item \textbf{{Exact log-determinant in $\mathcal{{O}}(d)$ time:}} $\log\det \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} = -\sum_{{i=1}}^d \log \hat{{\sigma}}_i^2$.
  \item \textbf{{Sparse factor vs.\ fill-in complexity:}} Constructing the CSR factor $\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}}$ requires $\mathcal{{O}}\!\big(n\sum_{{i=1}}^d k_i^2 + \sum_{{i=1}}^d k_i^3\big)$ time, storing $\mathbf{{L}}$ uses $\mathcal{{O}}(d + \sum_i k_i)$ memory, and evaluating the held-out Gaussian log-likelihood on centered vectors $\mathbf{{x}} = \mathbf{{x}}_{{\mathrm{{te}}}} - \bm{{\mu}}$ via $\mathbf{{x}}^\top \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} \mathbf{{x}} = \|\mathbf{{D}}_\varepsilon^{{-1/2}}\mathbf{{L}}\mathbf{{x}}\|_2^2$ costs $\mathcal{{O}}(d + \sum_i k_i)$ operations without ever forming $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$.
\end{{enumerate}}
\end{{theorem}}
\begin{{proof}}
Because $B_{{ij}} = 0$ whenever $j \ge i$, the matrix $\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}}$ is unit lower triangular, hence $\det(\mathbf{{L}}) = 1$ and $\mathbf{{L}}$ is nonsingular for every choice of $\mathbf{{b}}_i$. Symmetry $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}^\top = \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$ is manifest. For any nonzero $\mathbf{{v}} \in \mathbb{{R}}^d$, let $\mathbf{{u}} = \mathbf{{L}}\mathbf{{v}} \neq \mathbf{{0}}$. Since $\hat{{\sigma}}_i^2 \ge \epsilon_{{\min}} > 0$ for all $i$,
\begin{{equation}}
\mathbf{{v}}^\top \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} \mathbf{{v}} \;=\; \mathbf{{u}}^\top \mathbf{{D}}_\varepsilon^{{-1}} \mathbf{{u}} \;=\; \sum_{{i=1}}^d \frac{{u_i^2}}{{\hat{{\sigma}}_i^2}} \;>\; 0,
\end{{equation}}
proving strict positive definiteness regardless of rank deficiency of the empirical covariance or graph chordality. Moreover, because $\mathbf{{G}}_r$ is the diagonally shrunk sample Gram matrix of the parent block, it corresponds to the exact optimal linear predictor under the shrunk sample covariance $\mathbf{{S}}_\lambda = (1-\lambda)\mathbf{{S}} + \lambda\operatorname{{diag}}(\mathbf{{S}})$, ensuring $\widehat{{\operatorname{{Var}}}}(\mathbf{{y}}_i) - \mathbf{{b}}_i^\top \mathbf{{r}}_i = (S_\lambda)_{{ii}} - \mathbf{{r}}_i^\top \mathbf{{G}}_r^{{-1}} \mathbf{{r}}_i \ge 0$ by Schur complement positivity (floored at $\epsilon_{{\min}} = 10^{{-8}}$ against floating-point underflow). Taking determinants,
\begin{{equation}}
\det \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} \;=\; \det(\mathbf{{L}})^2 \det(\mathbf{{D}}_\varepsilon^{{-1}}) \;=\; 1^2 \prod_{{i=1}}^d \hat{{\sigma}}_i^{{-2}},
\end{{equation}}
so $\log\det\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} = -\sum_{{i=1}}^d \log\hat{{\sigma}}_i^2$. In contrast to a full Graphical LASSO optimization (which iteratively solves dense $d\times d$ subproblems at $\mathcal{{O}}(d^3)$ cost per sweep and can lose SPD numerically on near-collinear small peptides), each node $i$ is solved independently in closed form with dimension $k_i = |\mathrm{{pa}}(i)|$.

\emph{{Remark on exact factor sparsity vs.\ moralized precision fill-in:}} Note carefully that while the CSR \emph{{factor}} $\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}}$ is strictly supported on $\{{(i,j) : j \in \mathrm{{pa}}(i)\}} \cup \{{(i,i)\}}$, forming the explicit matrix product $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} = \mathbf{{L}}^\top\mathbf{{D}}_\varepsilon^{{-1}}\mathbf{{L}}$ introduces moralized entries $(j, j')$ whenever two earlier parents $j, j' \in \mathrm{{pa}}(i)$ share a common child $i$. In a chordal graph (such as a pure sequential band $\mathcal{{E}}_{{\mathrm{{band}}}}$), no moral fill-in occurs beyond the band envelope. In a non-chordal protein contact graph, moral fill-in increases $\mathrm{{nnz}}(\hat{{\bm{{\Omega}}}})$ while preserving extreme sparsity relative to $d^2$: on \texttt{{MBP}} ($d = {mbp_d}$), the exact CSR factor $\mathbf{{L}}$ retains \textbf{{{mbp_cg['nnz_factor']:,} nonzeros ({mbp_cg['factor_sparsity_pct']:.2f}\% sparse)}}, whereas the formed precision matrix $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$ contains \textbf{{{mbp_cg['nnz_precision']:,} nonzeros ({mbp_cg['precision_sparsity_pct']:.2f}\% sparse)}}---both distinct from the $S_{{0.05}} = {mbp_s005:.1f}\%$ marginal correlation sparsity reported in main Table~1 (see Table~S5a). All likelihood evaluations and storage budgets act directly on the CSR factor $\mathbf{{L}}$ without ever forming or inverting a dense $d\times d$ matrix.
\end{{proof}}
\emph{{Order dependence and ordering-sensitivity check:}} A directed acyclic Cholesky factorization depends on the chosen coordinate ordering. Block $\phi$-then-$\psi$ ordering is a valid, physically natural choice because every $\psi_r$ sits in the second block and therefore conditions jointly on neighboring $\phi$ angles, including its adjacent peptide-bond crankshaft partner $\phi_{{r+1}}$. Comparing block $\phi$-then-$\psi$ against interleaved residue ordering $(\phi_1,\psi_1,\ldots,\phi_{{d/2}},\psi_{{d/2}})$ at $\tau = 1\text{{ ps}}$ yields a small consistent edge for block $\phi$-then-$\psi$ across all three largest enzymes: $+0.28320$ vs.\ $+0.28117$ on \texttt{{DHFR}} ($+0.00202$ nats/$d$), $+0.31552$ vs.\ $+0.31243$ on \texttt{{AdK}} ($+0.00308$), and $+0.31375$ vs.\ $+0.31080$ on \texttt{{MBP}} ($+0.00295$).

\insightbox{{Physical Intuition (Theorem S2)}}{{Why does this beat Graphical LASSO on both speed and held-out likelihood? A folded protein is not an arbitrary abstract graph: steric packing creates a short-range network of physical neighbors per backbone torsion, regardless of chain length. Using block $\phi$-then-$\psi$ ordering (so each $\psi_r$ conditions directly on adjacent $\phi$ partners including $\phi_{{r+1}}$), storing only the tiny lower-triangular CSR factor $\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}}$, and solving independent local regressions (with exact diagonal shrinkage $\lambda = 10^{{-4}}$), Theorem~S2 guarantees a mathematically valid positive-definite precision matrix in milliseconds---scaling smoothly to \texttt{{MBP}} ($d={mbp_d}$) with {mbp_cg['factor_sparsity_pct']:.2f}\% factor sparsity.}}

\begin{{proposition}}[S2b: Continuous-Time OU Increment Covariance vs.\ Phenomenological Finite-Lag Mobility]
\label{{prop:S2b}}
Consider a stationary $d$-dimensional reversible Ornstein--Uhlenbeck (OU) process satisfying
\begin{{equation}}
d\mathbf{{x}}_t \;=\; -\mathbf{{D}}_0 \bm{{\Omega}}\,\mathbf{{x}}_t\,dt \;+\; \sqrt{{2\mathbf{{D}}_0}}\,d\mathbf{{W}}_t,
\end{{equation}}
where $\mathbf{{D}}_0 = \mathbf{{D}}_0^\top \succ 0$ is the true instantaneous diffusion tensor, $\bm{{\Omega}} = \bm{{\Sigma}}^{{-1}} \succ 0$ is the equilibrium precision matrix, and $\mathbf{{A}} = -\mathbf{{D}}_0\bm{{\Omega}}$ is the drift generator. Then:
\begin{{enumerate}}[leftmargin=1.5em,itemsep=1pt,topsep=2pt]
  \item \textbf{{Exact finite-lag propagator and increment covariance:}} Over any lag $\tau > 0$,
  \begin{{equation}}
  \mathbf{{x}}(t+\tau) \;=\; e^{{\mathbf{{A}}\tau}}\mathbf{{x}}(t) \;+\; \int_0^\tau e^{{\mathbf{{A}}(\tau-s)}}\sqrt{{2\mathbf{{D}}_0}}\,d\mathbf{{W}}_s,
  \end{{equation}}
  and by stationarity ($\operatorname{{Cov}}(\mathbf{{x}}(t)) = \operatorname{{Cov}}(\mathbf{{x}}(t+\tau)) = \bm{{\Sigma}}$), the exact OU increment covariance is
  \begin{{equation}}
  \operatorname{{Cov}}_{{\mathrm{{OU}}}}(\Delta\mathbf{{x}}_\tau) \;=\; \operatorname{{Cov}}\!\big(\mathbf{{x}}(t+\tau) - \mathbf{{x}}(t)\big) \;=\; 2\bm{{\Sigma}} - e^{{\mathbf{{A}}\tau}}\bm{{\Sigma}} - \bm{{\Sigma}} e^{{\mathbf{{A}}^\top\tau}}.
  \end{{equation}}
  Under exact fluctuation--dissipation (FDT) symmetry $\mathbf{{A}}\bm{{\Sigma}} = \bm{{\Sigma}}\mathbf{{A}}^\top = -\mathbf{{D}}_0$, the matrix $e^{{\mathbf{{A}}\tau}}\bm{{\Sigma}}$ is identically symmetric, simplifying this expression to
  \begin{{equation}}
  \operatorname{{Cov}}_{{\mathrm{{OU}}}}(\Delta\mathbf{{x}}_\tau) \;=\; 2\big(\mathbf{{I}} - e^{{\mathbf{{A}}\tau}}\big)\bm{{\Sigma}}.
  \end{{equation}}
  \item \textbf{{Small-lag Taylor expansion and bias of $\hat{{\mathbf{{D}}}}(\tau)$:}} Expanding $e^{{\mathbf{{A}}\tau}} = \mathbf{{I}} + \mathbf{{A}}\tau + \frac{{1}}{{2}}\mathbf{{A}}^2\tau^2 + \mathcal{{O}}(\tau^3)$ with $\mathbf{{A}}\bm{{\Sigma}} = -\mathbf{{D}}_0$ and $\mathbf{{A}}^2\bm{{\Sigma}} = \mathbf{{D}}_0\bm{{\Omega}}\mathbf{{D}}_0$ yields
  \begin{{equation}}
  \frac{{\operatorname{{Cov}}_{{\mathrm{{OU}}}}(\Delta\mathbf{{x}}_\tau)}}{{2\tau}} \;=\; \mathbf{{D}}_0 \;-\; \frac{{\tau}}{{2}}\,\mathbf{{D}}_0\bm{{\Omega}}\mathbf{{D}}_0 \;+\; \mathcal{{O}}(\tau^2).
  \end{{equation}}
  Therefore, the finite-lag estimator $\hat{{\mathbf{{D}}}}(\tau) = \operatorname{{Cov}}_{{\mathrm{{MD}}}}(\Delta\bm{{\theta}}_\tau)/(2\tau)$ equals the instantaneous tensor $\mathbf{{D}}_0$ \emph{{only}} in the asymptotic regime $\tau \ll \tau_{{\min}}$, where $\tau_{{\min}} = 1 / \max_k |\operatorname{{Re}}(\lambda_k(\mathbf{{A}}))|$ is the fastest relaxation time.
  \item \textbf{{Model-implied OU relaxation times vs.\ physical autocorrelation times:}} Crucially, the relaxation times $\tau_{{\mathrm{{relax}},k}} = 1 / |\operatorname{{Re}}(\lambda_k(\mathbf{{A}}_{{\mathrm{{phen}}}}))|$ extracted from the eigenvalues of $-\mathbf{{A}}_{{\mathrm{{phen}}}} = \hat{{\mathbf{{D}}}}(\tau_0)\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$ are \emph{{model-implied OU relaxation times}} determined by the fitted linear generator; they must be distinguished sharply from \emph{{independently estimated physical autocorrelation times}} (such as slow conformational switching or domain-closure timescales measured directly from nonlinear MD time-correlation functions). Across the seven explicit-solvent proteins under the exact Theorem~S2 DAG Cholesky precision ($\lambda = 10^{{-4}}$; \texttt{{v7\_01}}), the fastest model-implied OU relaxation times lie at $\tau_{{\min}} \approx {min(tau_mins):.2f}\text{{--}}{max(tau_mins):.2f}\text{{ ps}}$ (median model-implied $\tau_{{\mathrm{{relax}}}} \approx {min(tau_meds):.2f}\text{{--}}{max(tau_meds):.2f}\text{{ ps}}$; Table~S5d), so a sampling lag of $\tau_0 = 1\text{{ ps}}$ already satisfies $\tau_0 \approx \tau_{{\min}}$. Consequently:
  \begin{{itemize}}[leftmargin=1.3em,itemsep=1pt,topsep=1pt]
    \item The \emph{{equilibrium precision matrix}} $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$ is unaffected by finite-lag mobility bias because it is estimated directly from the marginal equilibrium distribution (or single-lag increment distribution with exact Gaussian likelihood).
    \item The coupled operator $\mathbf{{A}}_{{\mathrm{{phen}}}}(\tau_0) = -\hat{{\mathbf{{D}}}}(\tau_0)\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}$ must be interpreted strictly as a \emph{{phenomenological finite-lag generator}}, not as the exact microscopic continuous-time Fokker--Planck drift tensor. Substituting $\mathbf{{A}}_{{\mathrm{{phen}}}}(1\text{{ ps}})$ back into the continuous-time FDT OU formula produces a relative Frobenius discrepancy of ${min(rel1):.3f}\text{{--}}{max(rel1):.3f}$ at $\tau = 1\text{{ ps}}$ and ${min(rel100):.3f}\text{{--}}{max(rel100):.3f}$ at $\tau = 100\text{{ ps}}$ relative to empirical MD (Table~S5d and Fig.~S8b).
    \item \emph{{FDT symmetrization vs.\ non-symmetric plug-in:}} When the operator uses consistent $\bm{{\Sigma}} = \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}^{{-1}}$ (exact FDT pair), $e^{{\mathbf{{A}}\tau}}\bm{{\Sigma}}$ is symmetric to machine precision ($\sim 10^{{-16}}$; Table~S5d). By contrast, an auxiliary check using an inconsistent \emph{{empirical}} covariance $\mathbf{{S}}$ plugged directly into a legacy neighborhood generator breaks FDT symmetry severely ($\|\operatorname{{asym}}(e^{{\mathbf{{A}}_{{\mathrm{{plug}}}}\tau}}\mathbf{{S}})\|_F / \|e^{{\mathbf{{A}}_{{\mathrm{{plug}}}}\tau}}\mathbf{{S}}\|_F$ reaches ${min(asyms):.3f}\text{{--}}{max(asyms):.3f}$ in \texttt{{v6\_01}}), underscoring why consistent FDT pairing is essential for valid reversible stochastic modeling.
  \end{{itemize}}
\end{{enumerate}}
\end{{proposition}}
\insightbox{{Physical Intuition (Proposition S2b)}}{{Suppose you measure a runner's speed by snapping photos once per second. If the runner bounces back and forth inside a $2$-meter hallway every $1$ second, your $1$-second snapshot speed underestimates their instantaneous sprint speed because they have already turned around between photos! That is precisely what happens when $\tau_0 = 1\text{{ ps}}$ sits near the fastest model-implied backbone OU relaxation time ($\tau_{{\min}} \approx {min(tau_mins):.2f}\text{{--}}{max(tau_mins):.2f}\text{{ ps}}$). We explicitly distinguish these model-implied generator timescales from independently measured physical autocorrelation times and quantify the finite-lag OU discrepancy directly in Table~S5d and Fig.~S8b.}}

\begin{{theorem}}[S3: Microscopic Detailed Balance and Exact $\dot{{S}}_{{\mathrm{{irr}}}} \equiv 0$ by Construction]
\label{{thm:S3}}
Let $\mathbf{{x}}_t \in \mathbb{{R}}^d$ obey the linear Fokker--Planck equation $\partial_t p(\mathbf{{x}}, t) = -\nabla\cdot\mathbf{{J}}(\mathbf{{x}}, t)$ with probability current
\begin{{equation}}
\mathbf{{J}}(\mathbf{{x}}, t) \;=\; \mathbf{{A}}\mathbf{{x}}\,p(\mathbf{{x}}, t) \;-\; \mathbf{{D}}\,\nabla p(\mathbf{{x}}, t),
\end{{equation}}
where $\mathbf{{D}} = \mathbf{{D}}^\top \succ 0$ and $\bm{{\Omega}} = \bm{{\Omega}}^\top \succ 0$, and $\mathbf{{A}} = -\mathbf{{D}}\bm{{\Omega}}$ satisfies the Onsager symmetry relation $\mathbf{{A}}\bm{{\Sigma}} = \bm{{\Sigma}}\mathbf{{A}}^\top = -\mathbf{{D}}$ ($\bm{{\Sigma}} = \bm{{\Omega}}^{{-1}}$). Then the Gaussian equilibrium density $p_{{\mathrm{{eq}}}}(\mathbf{{x}}) = \mathcal{{N}}(\mathbf{{x}}\,|\,\mathbf{{0}}, \bm{{\Sigma}})$ yields identically zero stationary probability current, $\mathbf{{J}}_{{\mathrm{{ss}}}}(\mathbf{{x}}) \equiv \mathbf{{0}}$, and identically zero steady-state irreversible entropy production rate, $\dot{{S}}_{{\mathrm{{irr}}}} \equiv 0$.
\end{{theorem}}
\begin{{proof}}
The score function of $p_{{\mathrm{{eq}}}}(\mathbf{{x}}) \propto \exp\!\big(-\tfrac{{1}}{{2}}\mathbf{{x}}^\top\bm{{\Omega}}\mathbf{{x}}\big)$ is $\nabla\ln p_{{\mathrm{{eq}}}}(\mathbf{{x}}) = -\bm{{\Omega}}\mathbf{{x}}$, so $\nabla p_{{\mathrm{{eq}}}}(\mathbf{{x}}) = -\bm{{\Omega}}\mathbf{{x}}\,p_{{\mathrm{{eq}}}}(\mathbf{{x}})$. Substituting into the current yields
\begin{{equation}}
\mathbf{{J}}_{{\mathrm{{ss}}}}(\mathbf{{x}}) \;=\; \big(\mathbf{{A}} + \mathbf{{D}}\bm{{\Omega}}\big)\mathbf{{x}}\,p_{{\mathrm{{eq}}}}(\mathbf{{x}}) \;=\; \big(-\mathbf{{D}}\bm{{\Omega}} + \mathbf{{D}}\bm{{\Omega}}\big)\mathbf{{x}}\,p_{{\mathrm{{eq}}}}(\mathbf{{x}}) \;=\; \mathbf{{0}} \qquad \forall\,\mathbf{{x}} \in \mathbb{{R}}^d.
\end{{equation}}
Consequently, the Schnakenberg steady-state entropy production rate
\begin{{equation}}
\dot{{S}}_{{\mathrm{{irr}}}} \;=\; \int_{{\mathbb{{R}}^d}} \frac{{\mathbf{{J}}_{{\mathrm{{ss}}}}(\mathbf{{x}})^\top \mathbf{{D}}^{{-1}} \mathbf{{J}}_{{\mathrm{{ss}}}}(\mathbf{{x}})}}{{p_{{\mathrm{{eq}}}}(\mathbf{{x}})}}\,d\mathbf{{x}} \;=\; 0
\end{{equation}}
vanishes identically. The identical conclusion holds for any \emph{{reversible}} Markov State Model (enforcing detailed balance $\pi_i T_{{ij}} = \pi_j T_{{ji}}$), any symmetric reversible TICA-OU model, and any one-dimensional Smoluchowski diffusion model on a scalar coordinate $Q$. Thus, observing $\dot{{S}}_{{\mathrm{{irr}}}} = 0.000$ in Table~2 of the main text is a \emph{{mathematical sanity check of imposed symmetry}}, not an empirical discovery that protein folding or equilibrium fluctuations lack non-equilibrium currents.
\end{{proof}}

\begin{{proposition}}[S4: Small-Angle Linearized N--H Bond Reorientation Proxy for Lipari--Szabo $S^2$]
\label{{prop:S4}}
Consider the $i$-th backbone amide bond unit vector $\mathbf{{u}}_i(t) \in \mathbb{{S}}^2$ ($\|\mathbf{{u}}_i\| = 1$) in the rigid peptide-plane approximation (fixed bond lengths, bond angles, and trans-planar $\omega \equiv 180^\circ$). Under small-angle fluctuations around the native orientation $\mathbf{{u}}_i^0$, let $\Delta\alpha_i(t) = \arccos(\mathbf{{u}}_i(t)\cdot\mathbf{{u}}_i^0)$ denote the instantaneous angular excursion. Then the Lipari--Szabo generalized order parameter $S_i^2 = \lim_{{t\to\infty}}\langle P_2(\mathbf{{u}}_i(0)\cdot\mathbf{{u}}_i(t))\rangle$ satisfies the small-angle expansion
\begin{{equation}}
1 - S_i^2 \;\approx\; 3\,\langle \Delta\alpha_i^2\rangle \;+\; \mathcal{{O}}\!\big(\langle \Delta\alpha_i^4\rangle\big)
\end{{equation}}
(equivalently, $\langle P_2(\cos\Delta\alpha_i)\rangle = 1 - \frac{{3}}{{2}}\langle\Delta\alpha_i^2\rangle + \mathcal{{O}}(\langle\Delta\alpha_i^4\rangle)$ for excursion relative to the mean axis, with factor $2$ between single-time and two-time uncorrelated variance). Linearizing the rigid-body amide rotation with respect to the two immediately flanking backbone torsions $\bm{{\vartheta}}_i = (\psi_{{i-1}}, \phi_i)^\top$ yields the local Jacobian displacement
\begin{{equation}}
\delta\mathbf{{u}}_i \;\approx\; \big(\mathbf{{e}}_{{\psi_{{i-1}}}} \times \mathbf{{u}}_i^0\big)\,\delta\psi_{{i-1}} \;+\; \big(\mathbf{{e}}_{{\phi_i}} \times \mathbf{{u}}_i^0\big)\,\delta\phi_i.
\end{{equation}}
Because $\mathbf{{e}}_{{\psi_{{i-1}}}}$ and $\mathbf{{e}}_{{\phi_i}}$ are nearly parallel in canonical $\alpha$-helix and $\beta$-sheet secondary structures ($\mathbf{{e}}_{{\psi_{{i-1}}}} \cdot \mathbf{{e}}_{{\phi_i}} \approx +1$ in opposite-sign crankshaft convention), and \textbf{{assuming additionally comparable projected rotation-axis orientation}} $\|\mathbf{{e}}_{{\psi_{{i-1}}}}\times\mathbf{{u}}_i^0\| \approx \|\mathbf{{e}}_{{\phi_i}}\times\mathbf{{u}}_i^0\|$ across secondary structures (i.e., uniform geometric lever-arm projection relative to the amide bond), taking the squared norm produces the simplified flanking $2\times 2$ crankshaft variance proxy
\begin{{equation}}
v_i \;=\; \operatorname{{Var}}(\delta\psi_{{i-1}} + \delta\phi_i) \;=\; \Sigma_{{\psi_{{i-1}},\psi_{{i-1}}}} + \Sigma_{{\phi_i,\phi_i}} + 2\Sigma_{{\psi_{{i-1}},\phi_i}} \;=\; \mathbf{{1}}^\top \bm{{\Sigma}}_{{[\psi_{{i-1}},\phi_i]}}\,\mathbf{{1}}.
\end{{equation}}
All rank and Pearson correlations in Table~S7a and Fig.~5b evaluate unscaled $v_i$ directly against experimental $1 - S_i^2$ (strictly scale-invariant); only the visual display maps $\hat{{S}}_i^2 = 1 - c\,v_i$ via a single global least-squares scalar $c > 0$.
\end{{proposition}}
\textbf{{Exact validity limits and breakdown regimes of Proposition S4.}}
\begin{{enumerate}}[leftmargin=1.5em,itemsep=1pt,topsep=2pt]
  \item \textbf{{Variation in projected rotation-axis orientation:}} The equal-weight reduction $\mathbf{{1}}^\top \bm{{\Sigma}}_{{[\psi_{{i-1}},\phi_i]}}\mathbf{{1}}$ assumes comparable projected rotation-axis orientation across residues; local departures of $\mathbf{{e}}_{{\psi_{{i-1}}}}$ and $\mathbf{{e}}_{{\phi_i}}$ from parallelism or unequal angles to $\mathbf{{u}}_i^0$ in kinked helices, turns, and irregular loops introduce residue-specific geometric weighting neglected by $v_i$.
  \item \textbf{{Large-amplitude loop flips:}} When $\sqrt{{\langle\Delta\alpha_i^2\rangle}} \gtrsim 0.5\text{{ rad}}$ ($\sim 30^\circ$), the quartic term $\mathcal{{O}}(\langle\Delta\alpha_i^4\rangle)$ and nonlinear saturation of $P_2(\cos\Delta\alpha) \in [-\tfrac{{1}}{{2}}, 1]$ violate linearity; disordered termini and flexible loops therefore over-predict $1 - S_i^2$ if scaled linearly.
  \item \textbf{{Peptide-plane ($\omega$) non-planarity and bond-angle flexibility:}} Fast bond-angle bending and $\pm 5\text{{--}}10^\circ$ $\omega$-torsion librations add small-amplitude wobble neglected by $(\psi_{{i-1}}, \phi_i)$ alone.
  \item \textbf{{Sub-picosecond quantum/classical librations:}} Experimental $^{{15}}$N $S^2$ integrates fast sub-ps N--H bond stretching/librations (typically contributing a nearly uniform offset $S^2 \approx 0.85\text{{--}}0.90$ in rigid secondary structure) that dihedral coordinates do not contain.
  \item \textbf{{Solvent-model sensitivity (implicit over-softening):}} Because $v_i$ directly inherits the underlying MD covariance $\bm{{\Sigma}}$, implicit-solvent simulations that lack discrete water friction and H-bond caging (e.g., \texttt{{Barnase}} in \texttt{{GBn2}}; Table~S7a) produce artificially softened loop variances and degraded $S^2$ correlation compared to explicit \texttt{{TIP3P-FB}} ensembles.
  \item \textbf{{Non-local coupling and hydrogen-bond damping:}} Although adjacent crankshaft covariance $\Sigma_{{\psi_{{i-1}},\phi_i}}$ captures local peptide-plane compensation (explaining why the full $2\times 2$ block beats diagonal-only variances in Table~S7a), cross-strand $\beta$-sheet H-bonds act through multi-body collective modes only partially summarized by a single flanking pair.
\end{{enumerate}}

\begin{{proposition}}[S5: Asymptotic $\mathcal{{O}}(1/\tau)$ Attenuation of Finite-Lag Diffusivity Under Bounded Support]
\label{{prop:S5}}
Let $\bm{{\theta}}(t) = (\theta_1(t), \ldots, \theta_d(t))^\top$ be a stationary stochastic process whose coordinates evolve inside bounded intervals (e.g., sterically accessible Ramachandran wells or unwrapped torsion bounds with finite variance $\sigma_i^2 = \operatorname{{Var}}(\theta_i) < \infty$). Define the trace-averaged finite-lag apparent diffusivity
\begin{{equation}}
\bar{{D}}(\tau) \;=\; \frac{{1}}{{2d\tau}} \sum_{{i=1}}^d \operatorname{{Var}}\!\big(\theta_i(t+\tau) - \theta_i(t)\big).
\end{{equation}}
Then for every lag $\tau > 0$,
\begin{{equation}}
0 \;\le\; \bar{{D}}(\tau) \;=\; \frac{{1}}{{d\tau}} \sum_{{i=1}}^d \big[\sigma_i^2 - C_i(\tau)\big] \;\le\; \frac{{2}}{{d\tau}} \sum_{{i=1}}^d \sigma_i^2 \;\xrightarrow{{\;\tau \to \infty\;}}\; 0,
\end{{equation}}
where $C_i(\tau) = \operatorname{{Cov}}(\theta_i(t), \theta_i(t+\tau))$ is the stationary autocovariance satisfying $|C_i(\tau)| \le \sigma_i^2$ by Cauchy--Schwarz.
\end{{proposition}}
\begin{{proof}}
Expanding the variance of the increment using stationarity yields
\begin{{equation}}
\operatorname{{Var}}\!\big(\theta_i(t+\tau) - \theta_i(t)\big) \;=\; \operatorname{{Var}}(\theta_i(t+\tau)) + \operatorname{{Var}}(\theta_i(t)) - 2\operatorname{{Cov}}(\theta_i(t),\theta_i(t+\tau)) \;=\; 2\big[\sigma_i^2 - C_i(\tau)\big].
\end{{equation}}
By Cauchy--Schwarz, $-C_i(\tau) \le |C_i(\tau)| \le \sigma_i^2$, so $0 \le \sigma_i^2 - C_i(\tau) \le 2\sigma_i^2$. Dividing by $2d\tau$ and summing over $i = 1, \ldots, d$ produces the exact envelope $0 \le \bar{{D}}(\tau) \le \frac{{2}}{{d\tau}}\sum_i \sigma_i^2 = \mathcal{{O}}(1/\tau) \to 0$.
\end{{proof}}
\textbf{{Counterexample remark (why monotonicity is empirical, not universal).}} Proposition~S5 proves only the \emph{{upper-envelope $\mathcal{{O}}(1/\tau)$ decay to zero}}, \textbf{{not}} strict monotonicity of $\bar{{D}}(\tau)$ at all intermediate lags. As an explicit counterexample, consider an underdamped harmonic oscillator with stationary autocovariance $C(\tau) = \sigma^2 e^{{-\gamma\tau}}\cos(\omega_0\tau)$ ($\omega_0 \gg \gamma$). Then
\begin{{equation}}
D(\tau) \;=\; \frac{{\sigma^2}}{{\tau}}\!\big[1 - e^{{-\gamma\tau}}\cos(\omega_0\tau)\big]
\end{{equation}}
oscillates and rises repeatedly whenever $\cos(\omega_0\tau)$ passes from $+1$ to $-1$ (e.g., at half-periods $\tau = (2m+1)\pi/\omega_0$). Thus, the observed monotonic decay of $\bar{{D}}(\tau)$ across $1\text{{--}}1000\text{{ ps}}$ in explicit-solvent proteins (Section~\ref{{sec:S6}}, Fig.~S5) is an \emph{{empirical signature of strongly overdamped, cage-damped torsional relaxation}}---not a universal theorem following solely from bounded support.
"""


# ---------------------------------------------------------------------------
# SECTION S3: Convergence Diagnostics, Subspace Overlap & 66-Replica Block D(1 ps)
# ---------------------------------------------------------------------------
def build_s3():
    sol_labels = {
        'implicit_gbn2': r'Imp.\ GBn2',
        'implicit_obc2_v3': r'Imp.\ OBC2',
        'explicit_pme': r'Exp.\ TIP3P-FB',
    }
    s2a_rows = []
    for k in ORDER_REF:
        s = J1['systems'][k]
        r = s['replicas']
        qs = '/'.join(f_plain(x['q_bhe']['mean'], 3) for x in r)
        rm = '/'.join(f_plain(x['rmsd_ca_nm']['mean'], 2) for x in r)
        ff = '/'.join(f"{100*x['frac_folded_q07']:.0f}" for x in r)
        bf = '/'.join(f_plain(x['block_avg'].get('cov_rel_frob_mean'), 2) for x in r)
        s2a_rows.append(
            f"Ref.: {SHORT[k]} & {s['d']} & {sol_labels.get(s['solvent_v4'], sol_label(s['solvent_v4']))} & "
            f"{qs} & {rm} & {ff} & {bf} & {f_plain(s['mean_log_eval_r2'], 4)} & "
            f"{f_plain(s['mean_rmsip_top5'], 3)}/{f_plain(s['mean_rmsip_top10'], 3)}/{f_plain(s['mean_rmsip_top20'], 3)} \\\\"
        )
    s2a_rows.append(r'\midrule')
    for k in EXP_7:
        s = J1['explicit_atlas_systems'][k]
        r = s['replicas']
        qs = '/'.join(f_plain(x['q_bhe']['mean'], 3) for x in r)
        rm = '/'.join(f_plain(x['rmsd_ca_nm']['mean'], 2) for x in r)
        ff = '/'.join(f"{100*x['frac_folded_q07']:.0f}" for x in r)
        bf = '/'.join(f_plain(x['block_avg'].get('cov_rel_frob_mean'), 2) for x in r)
        s2a_rows.append(
            f"Exp.: {SHORT[k]} & {s['d']} & TIP3P-FB $3\\times 20$ ns & "
            f"{qs} & {rm} & {ff} & {bf} & {f_plain(s['mean_log_eval_r2'], 4)} & "
            f"{f_plain(s['mean_rmsip_top5'], 3)}/{f_plain(s['mean_rmsip_top10'], 3)}/{f_plain(s['mean_rmsip_top20'], 3)} \\\\"
        )

    s2b_rows = []
    cvs_all = []
    for grp, grp_lbl, order in [
        ('systems', 'Ref.', ORDER_REF),
        ('explicit_atlas_systems', 'Exp.', EXP_7),
    ]:
        for k in order:
            s = J1[grp][k]
            sol_s = (
                'TIP3P-FB'
                if grp == 'explicit_atlas_systems' or 'explicit' in s.get('solvent_v4', '')
                else ('OBC2' if 'obc2' in s.get('solvent_v4', '') else 'GBn2')
            )
            for r in s['replicas']:
                ba = r['block_avg']
                dm = float(ba['D1ps_mean'])
                dse = float(ba['D1ps_block_se'])
                nblk = int(ba['n_blocks'])
                blen = int(ba['block_len_ps'])
                d_sd = dse * (nblk ** 0.5)
                cv_pct = 100.0 * d_sd / dm if dm > 0 else 0.0
                cvs_all.append((grp, cv_pct))
                s2b_rows.append(
                    f"{grp_lbl} {SHORT[k]} & R{r['replica']} & {sol_s} & "
                    f"{float(r['total_ns']):.1f} & {nblk}$\\times${blen} & "
                    f"{dm:.5f} $\\pm$ {dse:.5f} & {cv_pct:.2f}\\% & "
                    f"{float(ba['cov_rel_frob_mean']):.3f} $\\pm$ {float(ba['cov_rel_frob_std']):.3f} & "
                    f"{float(ba['top_k_eval_cv_mean']):.3f} \\\\"
                )
    exp_cvs = [c for g, c in cvs_all if g == 'explicit_atlas_systems']
    ref_cvs = [c for g, c in cvs_all if g == 'systems']
    n_tot_reps = len(cvs_all)

    return rf"""
\section{{Sampling Convergence, Directional Subspace Overlap, and Block Stationarity}}
\label{{sec:S3}}

A classic pitfall in macromolecular covariance analysis is relying on \emph{{sorted eigenvalue spectra}} alone to judge convergence. Because eigenvalues discard eigenvector directions, two independent replicas sampling orthogonal loop flips or distinct domain orientations can display near-identical sorted log-eigenvalue profiles (log-eigenvalue $R^2 > 0.98$) while sharing modest directional overlap. Following Amadei, Ceruso, and Di Nola (1999), we therefore pair amplitude-only log-eigenvalue $R^2$ with the \emph{{root mean square inner product}} ($\mathrm{{RMSIP}}_K$) between the top $K \in \{{5, 10, 20\}}$ eigenvectors of independent replicas:
\begin{{equation}}
\mathrm{{RMSIP}}_K(\mathbf{{V}}^{{(a)}}, \mathbf{{V}}^{{(b)}}) \;=\; \left(\frac{{1}}{{K}} \sum_{{i=1}}^K \sum_{{j=1}}^K \big(\mathbf{{v}}_i^{{(a)}}\cdot\mathbf{{v}}_j^{{(b)}}\big)^2\right)^{{1/2}} \;\in\; [0, 1].
\end{{equation}}
Here $\mathrm{{RMSIP}}_K = 1$ denotes identical $K$-dimensional slow subspaces, whereas $\mathrm{{RMSIP}}_K \approx \sqrt{{K/d}}$ is the random-subspace baseline. Table~S2a reports both diagnostics alongside native contact fraction $Q_{{\mathrm{{BHE}}}}$, $C_\alpha$ RMSD, fraction of frames folded ($Q_{{\mathrm{{BHE}}}} \ge 0.7$), and 5-block covariance relative Frobenius deviation across all 15 reference and 7 explicit-solvent atlas systems.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S2a}} Per-replica conformational convergence diagnostics across the 15 reference systems and 7 additional explicit \texttt{{TIP3P-FB}} $3\times 20\text{{ ns}}$ ensembles: mean $\langle Q_{{\mathrm{{BHE}}}}\rangle$, $\langle\mathrm{{RMSD}}_{{C_\alpha}}\rangle$ (nm), folded fraction (\%), 5-block covariance relative Frobenius deviation, amplitude-only sorted log-eigenvalue $R^2$, and directional slow-subspace $\mathrm{{RMSIP}}_{{5/10/20}}$}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c l c c c c c c@{{}}}}
\toprule
System & $d$ & Cohort & $\langle Q\rangle$ (R1/R2/R3) & $\langle$RMSD$\rangle$ (nm) & Folded (\%) & Block Frob. & Log-eval $R^2$ & $\mathrm{{RMSIP}}$ (5/10/20) \\
\midrule
{chr(10).join(s2a_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

Whereas global covariance matrices $\bm{{\Sigma}}$ accumulate slow rare-event variance across blocks, the short-lag mobility observable $\bar{{D}}(1\text{{ ps}})$ probes high-frequency local intrabasin motion and converges dramatically faster. Table~S2b documents the complete per-replica 5-block stationarity profile of $\bar{{D}}(1\text{{ ps}})$ (block mean $\pm$ block standard error and implied block CV\%) across all {n_tot_reps} replicas ({len(ref_cvs)} reference + {len(exp_cvs)} explicit atlas).

{{\scriptsize
\begin{{longtable}}{{@{{}}l c l c c c c c c@{{}}}}
\caption*{{\textbf{{Table S2b}} Complete per-replica 5-block short-lag mobility $\bar{{D}}(1\text{{ ps}})$ ($\mathrm{{rad}}^2/\mathrm{{ps}}$), block CV (\%), 5-block covariance relative Frobenius deviation (mean $\pm$ SD), and top-$k$ eigenvalue CV across all {n_tot_reps} replicas. Block CV is computed as $100\times (\mathrm{{SE}}\sqrt{{n_{{\mathrm{{blk}}}}}})/\mathrm{{Mean}}$.}} \\
\toprule
System & Rep. & Solvent & ns & Blocks (ps) & $\bar{{D}}(1\text{{ ps}})$ Mean $\pm$ SE & Block CV & Cov.\ Rel.\ Frob. & Top-$k$ Eval CV \\
\midrule
\endfirsthead
\multicolumn{{9}}{{l}}{{\textit{{Table S2b (continued)}}}} \\
\toprule
System & Rep. & Solvent & ns & Blocks (ps) & $\bar{{D}}(1\text{{ ps}})$ Mean $\pm$ SE & Block CV & Cov.\ Rel.\ Frob. & Top-$k$ Eval CV \\
\midrule
\endhead
\midrule
\multicolumn{{9}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(s2b_rows)}
\end{{longtable}}
}}

\insightbox{{Physical Insight (Tables S2a--b \& Figs.\ S1--S4)}}{{A sharp dynamical separation of timescales governs our conclusions. Across all {len(exp_cvs)} explicit-solvent atlas replicas, 5-block CV of the short-lag mobility $\bar{{D}}(1\text{{ ps}})$ stays tightly bounded ({min(exp_cvs):.2f}\%--{max(exp_cvs):.2f}\%), confirming rapid intrabasin stationarity. By contrast, directional slow-subspace overlap ($\mathrm{{RMSIP}}_{{5/10/20}}$) is systematically lower than amplitude-only log-eigenvalue $R^2$ (reference replica CVs range from {min(ref_cvs):.2f}\% to {max(ref_cvs):.2f}\% in $\bar{{D}}(1\text{{ ps}})$ while block covariance Frobenius deviations can exceed $0.3\text{{--}}0.5$). Accordingly, \emph{{short-lag mobility, local sparse precision, and equilibrium rank scaling}} are tightly converged on $10\text{{--}}20\text{{ ns}}$ windows, whereas \emph{{global rare-event folding pathways and slow distal eigenvector directions}} remain intrinsically sample-limited---a caveat emphasized throughout Sections~\ref{{sec:S9}}--\ref{{sec:S10}}.}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS1.pdf}}
\caption*{{\textbf{{Fig.\ S1}} Per-replica $C_\alpha$ RMSD time series (nm) across all 15 baseline reference systems (3 independent replicas per system). Rigid globular enzymes (\texttt{{Lysozyme}}, \texttt{{DHFR}}, \texttt{{AdK}}, \texttt{{MBP}} in explicit \texttt{{TIP3P-FB}}) remain tightly folded around their crystal references, whereas small implicit-solvent peptides undergo reversible unfolding/refolding excursions.}}
\end{{figure}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS2.pdf}}
\caption*{{\textbf{{Fig.\ S2}} Per-replica native contact fraction $Q_{{\mathrm{{BHE}}}}(t)$ time series across all 15 baseline reference systems (3 replicas each). Note the sharp bimodal switching in small implicit peptides (\texttt{{Chignolin}}, \texttt{{Trp-cage}}, \texttt{{BBA5}}) compared against persistently high $Q_{{\mathrm{{BHE}}}} \approx 0.95\text{{--}}1.00$ in globular proteins.}}
\end{{figure}}

\clearpage
\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.88\textwidth]{{FigS3.pdf}}
\caption*{{\textbf{{Fig.\ S3}} Paired per-replica $C_\alpha$ RMSD (nm) and native contact fraction $Q_{{\mathrm{{BHE}}}}(t)$ time series for all 7 additional explicit \texttt{{TIP3P-FB}} $3\times 20\text{{ ns}}$ ensembles (\texttt{{Dialanine}} through \texttt{{Ubiquitin}}). Discrete water friction markedly damps premature unfolding relative to implicit \texttt{{GBn2}} controls.}}
\end{{figure}}

\clearpage
\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS4.pdf}}
\caption*{{\textbf{{Fig.\ S4}} Amplitude-only sorted log-eigenvalue $R^2$ versus directional slow-subspace $\mathrm{{RMSIP}}_{{5/10/20}}$ across the 15-system baseline reference cohort (a) and the 7-system explicit \texttt{{TIP3P-FB}} $3\times 20\text{{ ns}}$ cohort (b). The persistent gap between high log-eigenvalue $R^2$ and moderate $\mathrm{{RMSIP}}$ directly illustrates why eigenvalue matching alone cannot certify slow-mode convergence.}}
\end{{figure}}
"""


# ---------------------------------------------------------------------------
# SECTION S4: Matched-Window Scaling Sensitivity & Contact-Cutoff Robustness
# ---------------------------------------------------------------------------
def build_s4():
    s4a_rows = []
    for k in EXP_11:
        a = J5['uniform_explicit_11'][k]
        cs = J5['contact_cutoff_sensitivity'][k]
        s4a_rows.append(
            f"{SHORT[k]} & {a['d']} & {a['sigma_ranks']['r90_cont']:.2f} & "
            f"{a['sigma_ranks']['pr']:.2f} & {a['D1_ranks']['r90_cont']:.2f} & "
            f"{f_plain(a['crankshaft_mean_R'], 3)} & {a['k_eff_eps005']:.2f} & "
            f"{100*a['sparsity_eps005']:.1f}\\% & "
            f"{f_plain(cs['0.65'], 2)}/{f_plain(cs['0.75'], 2)}/{f_plain(cs['0.85'], 2)} \\\\"
        )

    ms = J61['matched_10ns_scaling']
    pw = ms['power_law_fits']
    ext = ms['extrapolation_small_to_large']
    win_lbls = [
        ('first_10ns', 'Matched first $3\\times 10$ ns'),
        ('second_10ns', 'Matched second $3\\times 10$ ns'),
        ('full', r'Full (small $3\times 20$, enz.\ $3\times 10$ ns)'),
    ]
    metric_lbls = [
        ('r90_cont', '$r_{90}^{\\mathrm{cont}}$'),
        ('pr', '$\\mathrm{PR}(d)$'),
        ('r90_D', '$r_{90}^{D}$'),
    ]
    fit_rows = []
    for wk, wlbl in win_lbls:
        for mk, mlbl in metric_lbls:
            d = pw[wk][mk]
            fit_rows.append(
                f"{wlbl} & {mlbl} & {d['n']} & {d['prefactor']:.3f} [{d['prefactor_ci95'][0]:.2f}, {d['prefactor_ci95'][1]:.2f}] & "
                f"{d['exponent']:.3f} [{d['exponent_ci95'][0]:.3f}, {d['exponent_ci95'][1]:.3f}] & "
                f"{d['r2_log']:.4f} & {d['delta_aicc_pow_minus_lin']:+.2f} & {d['extensive_c']:.4f} \\\\"
            )
    ext_rows = []
    for wk, wlbl in win_lbls:
        for sk, slbl in [
            ('d_le_150_6sys_excl_ala1', '6 proteins ($d\\le 150$, excl.\\ dialanine)'),
            ('d_le_150_7sys_incl_ala1', '7 systems ($d\\le 150$, incl.\\ dialanine)'),
        ]:
            ed = ext[wk][sk]
            sf = ed['small_fit']
            ext_rows.append(
                f"{wlbl} & {slbl} & {sf['exponent']:.3f} [{sf['exponent_ci95'][0]:.3f}, {sf['exponent_ci95'][1]:.3f}] & "
                f"{sf['extensive_c']:.4f} & {ed['mape_power_pct']:.2f}\\% & {ed['mape_linear_pct']:.2f}\\% \\\\"
            )
    pe_rows = []
    for wk, wlbl in [('first_10ns', 'First $3\\times 10$ ns'), ('second_10ns', 'Second $3\\times 10$ ns')]:
        pe = ext[wk]['d_le_150_6sys_excl_ala1']['per_enzyme']
        for ek in ('lysozyme', 'dhfr', 'adk', 'mbp'):
            e = pe[ek]
            pe_rows.append(
                f"{wlbl} & {SHORT[ek]} & {e['d']} & {e['true_r90']:.2f} & "
                f"{e['pred_power']:.2f} ({e['ape_power_pct']:.1f}\\%) & "
                f"{e['pred_linear']:.2f} ({e['ape_linear_pct']:.1f}\\%) \\\\"
            )

    return rf"""
\section{{Matched-Window Scaling Sensitivity and Contact-Cutoff Robustness}}
\label{{sec:S4}}

Because the seven smaller explicit-solvent systems were sampled for $3\times 20\text{{ ns}}$ while the four larger enzymes (\texttt{{Lysozyme}}, \texttt{{DHFR}}, \texttt{{AdK}}, \texttt{{MBP}}) were sampled for $3\times 10\text{{ ns}}$, an important methodological control is to test whether the observed dimensional scaling of effective rank ($r_{{90}}^{{\mathrm{{cont}}}}$, $\mathrm{{PR}}(d)$, and mobility rank $r_{{90}}^D$) is confounded by trajectory duration. Table~S4a presents the uniform 11-system explicit-solvent observables together with contact-cutoff enrichment sensitivity across $r_c \in \{{0.65, 0.75, 0.85\}}\text{{ nm}}$, while Table~S4b directly compares the \emph{{matched}} first $3\times 10\text{{ ns}}$ window, the \emph{{matched}} second $3\times 10\text{{ ns}}$ window, and the full dataset.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S4a}} Uniform 11-system explicit-solvent (\texttt{{TIP3P-FB}}) scaling observables, adjacent crankshaft correlation $\bar{{R}}$, effective partner degree $k_{{\mathrm{{eff}}}}$, marginal correlation sparsity at $|\rho_{{ij}}|<0.05$ ($S_{{0.05}}$), and contact-cutoff enrichment sensitivity ($r_c \in \{{0.65, 0.75, 0.85\}}\text{{ nm}}$)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c c c@{{}}}}
\toprule
System & $d$ & $r_{{90}}^{{\mathrm{{cont}}}}$ & $\mathrm{{PR}}(d)$ & $r_{{90}}^D$ & Crank $\bar{{R}}$ & $k_{{\mathrm{{eff}}}}$ & $S_{{0.05}}$ & Enrich.\ (0.65/0.75/0.85) \\
\midrule
{chr(10).join(s4a_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S4b}} Matched-window ($3\times 10\text{{ ns}}$ vs.\ full) power-law fits $y = a\,d^b$ ($\Delta\mathrm{{AIC}}_c = \mathrm{{AIC}}_c^{{\mathrm{{pow}}}} - \mathrm{{AIC}}_c^{{\mathrm{{lin}}}}$, negative favors power law; $c$ is the single-parameter extensive ratio $y = c\,d$) and zero-shot small-to-large enzyme extrapolation MAPE (\texttt{{Lysozyme}}, \texttt{{DHFR}}, \texttt{{AdK}}, \texttt{{MBP}})}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l l c c c c c c@{{}}}}
\toprule
Sampling Window & Observable & $n$ & Prefactor $a$ [95\% CI] & Exponent $b$ [95\% CI] & $R^2_{{\log}}$ & $\Delta\mathrm{{AIC}}_c$ & Ext.\ $c$ \\
\midrule
{chr(10).join(fit_rows)}
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Zero-shot out-of-scale extrapolation to the 4 enzymes ($d = 256\text{{--}}738$)}}}} \\
Sampling Window & Training Subset & \multicolumn{{2}}{{c}}{{Small-Set Exponent $b$ [95\% CI]}} & Ext.\ $c$ & \multicolumn{{2}}{{c}}{{Power-Law MAPE}} & Extensive MAPE \\
\midrule
{chr(10).join(ext_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S4c}} Per-enzyme matched-window zero-shot predictions for $r_{{90}}^{{\mathrm{{cont}}}}$ trained solely on the 6 explicit proteins with $d\le 150$ (excluding dialanine; APE in parentheses)}}
\begin{{tabular}}{{@{{}}l l c c c c@{{}}}}
\toprule
Window & Enzyme & $d$ & Empirical $r_{{90}}^{{\mathrm{{cont}}}}$ & Power-Law Pred.\ (APE) & Extensive Linear Pred.\ (APE) \\
\midrule
{chr(10).join(pe_rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\insightbox{{Physical Insight (Tables S4a--c \& Fig.\ S7)}}{{Equalizing trajectory duration across every system leaves the central geometric scaling result intact: $r_{{90}}^{{\mathrm{{cont}}}}$ scales nearly extensively with backbone dimension ($b \approx {pw['first_10ns']['r90_cont']['exponent']:.3f}$ on the matched first $3\times 10\text{{ ns}}$, $b \approx {pw['second_10ns']['r90_cont']['exponent']:.3f}$ on the matched second $3\times 10\text{{ ns}}$; 95\% CIs span unity), while the participation ratio $\mathrm{{PR}}(d)$ grows strictly sublinearly ($b \approx {pw['first_10ns']['pr']['exponent']:.3f}\text{{--}}{pw['second_10ns']['pr']['exponent']:.3f}$). Strikingly, in zero-shot extrapolation from $d\le 150$ up to \texttt{{MBP}} ($d=738$), the single-parameter extensive linear law achieves {ext['first_10ns']['d_le_150_6sys_excl_ala1']['mape_linear_pct']:.2f}\%--{ext['second_10ns']['d_le_150_6sys_excl_ala1']['mape_linear_pct']:.2f}\% MAPE (excl.\ dialanine), dramatically outperforming the curved power-law extrapolation ({ext['first_10ns']['d_le_150_6sys_excl_ala1']['mape_power_pct']:.2f}\%--{ext['second_10ns']['d_le_150_6sys_excl_ala1']['mape_power_pct']:.2f}\% MAPE)---showing that local backbone flexibility adds approximately extensively with chain length once the minimal dipeptide outlier is accounted for.}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS7.pdf}}
\caption*{{\textbf{{Fig.\ S7}} Matched-window ($3\times 10\text{{ ns}}$ first half, $3\times 10\text{{ ns}}$ second half, and full ensemble) dimensional scaling of $r_{{90}}^{{\mathrm{{cont}}}}$, $\mathrm{{PR}}(d)$, and $r_{{90}}^D$ across all 11 explicit \texttt{{TIP3P-FB}} systems, together with zero-shot out-of-scale extrapolation onto the four enzymes (\texttt{{Lysozyme}}, \texttt{{DHFR}}, \texttt{{AdK}}, \texttt{{MBP}}).}}
\end{{figure}}
"""


# ---------------------------------------------------------------------------
# SECTION S5: Complete True Sparse DAG Cholesky Benchmark (v7_01)
# ---------------------------------------------------------------------------
def build_s5():
    p10 = J71['primary_10_proteins_lag1ps']
    ml8 = J71['multilag_8_proteins']
    lr6 = J71['loro_3fold_cv_6_proteins']
    ou7 = J71['ou_discrepancy_dag']

    def gl_fmt(gl_obj):
        if 'error' in gl_obj:
            return r'fail$^\dagger$'
        return f"{gl_obj['ll_per_d_frozen_train_mean']:.4f} ({gl_obj['implied_cov_rel_frob_vs_test_S']:.3f})"

    # Table S5a: Primary 10 explicit proteins, tau=1 ps, r_c=0.65 nm, frozen training mean
    # Shows LL/d (implied cov rel Frob vs S_te), measured tracemalloc peak RAM (MB), stored model size (KB), fit time (s)
    s5a_rows = []
    for k in EXP_10:
        b = p10[k]
        e = b['estimators']
        cg = e['dag_contact_1e4']
        bd = e['dag_band_1e4']
        dn = e['dense_1e4']
        lw = e['ledoit_wolf']
        gl = e['graphical_lasso']
        ram_str = f"{cg['peak_ram_kb']/1024:.2f}/{dn['peak_ram_kb']/1024:.2f}/{lw['peak_ram_kb']/1024:.2f}"
        sz_str = f"{cg['stored_model_kb']:.1f}/{dn['stored_model_kb']:.1f}"
        gl_t = '---' if 'error' in gl else f"{gl['fit_time_s']:.3f}"
        t_str = f"{cg['fit_time_s']:.4f}/{dn['fit_time_s']:.4f}/{gl_t}"
        s5a_rows.append(
            f"{SHORT[k]} & {b['d']} & "
            f"{cg['ll_per_d_frozen_train_mean']:.4f} ({cg['implied_cov_rel_frob_vs_test_S']:.3f}) & "
            f"{bd['ll_per_d_frozen_train_mean']:.4f} ({bd['implied_cov_rel_frob_vs_test_S']:.3f}) & "
            f"{dn['ll_per_d_frozen_train_mean']:.4f} ({dn['implied_cov_rel_frob_vs_test_S']:.3f}) & "
            f"{lw['ll_per_d_frozen_train_mean']:.4f} ({lw['implied_cov_rel_frob_vs_test_S']:.3f}) & "
            f"{gl_fmt(gl)} & {ram_str} & {sz_str} & {t_str} \\\\"
        )

    # Table S5a-ablation: DAG Contact (1e-4) vs DAG Contact (0.05) vs Symmetrized Neighborhood (0.05)
    # + Centering sensitivity (frozen_train_mean vs zero_mean vs test_centered) + Factor/Precision sparsity
    s5a_abl_rows = []
    for k in EXP_10:
        b = p10[k]
        e = b['estimators']
        cg = e['dag_contact_1e4']
        c05 = e['dag_contact_005']
        sn = e['sym_nbhd_005']
        s5a_abl_rows.append(
            f"{SHORT[k]} & {b['d']} & "
            f"{cg['ll_per_d_frozen_train_mean']:.4f} & "
            f"{cg['ll_per_d_zero_mean']:.4f} & "
            f"{cg['ll_per_d_test_centered']:.4f} & "
            f"{cg['centering_diff_train_minus_test']:+.1e} & "
            f"{c05['ll_per_d_frozen_train_mean']:.4f} & "
            f"{sn['ll_per_d_frozen_train_mean']:.4f} & "
            f"{cg['nnz_factor']:,} ({cg['factor_sparsity_pct']:.2f}\\%) & "
            f"{cg['nnz_precision']:,} ({cg['precision_sparsity_pct']:.2f}\\%) \\\\"
        )

    # Table S5b: Complete 8-protein x 5-lag x 5-estimator matrix (frozen training mean, v7_01)
    s5b_rows = []
    for k in ML_8:
        d = ml8[k]['d']
        for lk in ('1', '5', '20', '50', '100'):
            e = ml8[k]['lags_ps'][lk]['estimators']
            s5b_rows.append(
                f"{SHORT[k]} & {d} & {lk} & "
                f"{e['dag_contact_1e4']['ll_per_d_frozen_train_mean']:.4f} ({e['dag_contact_1e4']['implied_cov_rel_frob_vs_test_S']:.3f}) & "
                f"{e['dag_band_1e4']['ll_per_d_frozen_train_mean']:.4f} ({e['dag_band_1e4']['implied_cov_rel_frob_vs_test_S']:.3f}) & "
                f"{e['dense_1e4']['ll_per_d_frozen_train_mean']:.4f} ({e['dense_1e4']['implied_cov_rel_frob_vs_test_S']:.3f}) & "
                f"{e['ledoit_wolf']['ll_per_d_frozen_train_mean']:.4f} ({e['ledoit_wolf']['implied_cov_rel_frob_vs_test_S']:.3f}) & "
                f"{e['diagonal']['ll_per_d_frozen_train_mean']:.4f} ({e['diagonal']['implied_cov_rel_frob_vs_test_S']:.3f}) \\\\"
            )
        if k != ML_8[-1]:
            s5b_rows.append(r'\midrule')

    # Table S5c-i: 20-block paired bootstrap (frozen_train_mean, v7_01)
    # All 10 proteins at 1 ps (incl. vs GL, vs SymNbhd, vs DAG 0.05) + multi-lag MBP, AdK, DHFR
    def fmt_boot(obj):
        if obj is None:
            return r'fail$^\dagger$'
        lo, hi = obj['ci95']
        return f"{obj['mean_diff']:+.4f} [{lo:+.4f},{hi:+.4f}] ({obj['blocks_cg_wins']}/{obj['n_blocks']})"

    s5c1_rows = []
    for k in EXP_10:
        pb = p10[k]['paired_20block_bootstrap']
        s5c1_rows.append(
            f"{SHORT[k]} & {p10[k]['d']} & 1 & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_dag_band_1e4'))} & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_dense_1e4'))} & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_ledoit_wolf'))} & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_graphical_lasso'))} & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_sym_nbhd_005'))} & "
            f"{fmt_boot(pb.get('dag_contact_1e4_minus_dag_contact_005'))} \\\\"
        )
    s5c1_rows.append(r'\midrule')
    for k in ('mbp', 'adk', 'dhfr'):
        d = ml8[k]['d']
        for lk in ('5', '20', '50', '100'):
            pb = ml8[k]['lags_ps'][lk]['paired_20block_bootstrap']
            s5c1_rows.append(
                f"{SHORT[k]} & {d} & {lk} & "
                f"{fmt_boot(pb.get('dag_contact_1e4_minus_dag_band_1e4'))} & "
                f"{fmt_boot(pb.get('dag_contact_1e4_minus_dense_1e4'))} & "
                f"{fmt_boot(pb.get('dag_contact_1e4_minus_ledoit_wolf'))} & "
                f"--- & --- & --- \\\\"
            )

    # Table S5c-ii: 3-fold LORO CV across 6 larger proteins (gb1..mbp, v7_01)
    s5c2_rows = []
    for k in EXP_6:
        c = lr6[k]
        sm = c['summary']
        pc = c['paired_comparisons']
        s5c2_rows.append(
            f"{SHORT[k]} & {c['d']} & "
            f"{sm['dag_contact_1e4']['mean']:.4f} $\\pm$ {sm['dag_contact_1e4']['std']:.4f} & "
            f"{sm['dag_band_1e4']['mean']:.4f} $\\pm$ {sm['dag_band_1e4']['std']:.4f} & "
            f"{sm['dense_1e4']['mean']:.4f} $\\pm$ {sm['dense_1e4']['std']:.4f} & "
            f"{sm['ledoit_wolf']['mean']:.4f} $\\pm$ {sm['ledoit_wolf']['std']:.4f} & "
            f"{sm['sym_nbhd_005']['mean']:.4f} $\\pm$ {sm['sym_nbhd_005']['std']:.4f} & "
            f"{pc['dag_contact_1e4_minus_dense_1e4']['mean_diff']:+.4f} ({pc['dag_contact_1e4_minus_dense_1e4']['folds_cg_wins']}/3) & "
            f"{pc['dag_contact_1e4_minus_sym_nbhd_005']['mean_diff']:+.4f} ({pc['dag_contact_1e4_minus_sym_nbhd_005']['folds_cg_wins']}/3) \\\\"
        )

    # Table S5d: Exact Theorem S2 DAG FDT OU vs Dense FDT OU vs empirical MD & linear 2*tau*D
    ou_rel1_pct_min = 100.0 * min(ou7[k]['dag_fdt_ou']['per_lag_ps']['1']['rel_frob_ou_vs_md'] for k in OU_7)
    ou_rel1_pct_max = 100.0 * max(ou7[k]['dag_fdt_ou']['per_lag_ps']['1']['rel_frob_ou_vs_md'] for k in OU_7)
    ou_rel100_min = min(ou7[k]['dag_fdt_ou']['per_lag_ps']['100']['rel_frob_ou_vs_md'] for k in OU_7)
    ou_rel100_max = max(ou7[k]['dag_fdt_ou']['per_lag_ps']['100']['rel_frob_ou_vs_md'] for k in OU_7)
    ou_tau_min_lo = min(ou7[k]['dag_fdt_ou']['model_implied_min_tau_relax_ps'] for k in OU_7)
    ou_tau_min_hi = max(ou7[k]['dag_fdt_ou']['model_implied_min_tau_relax_ps'] for k in OU_7)
    ou_max_sym_err = max(ou7[k]['dag_fdt_ou']['sym_err_expAtau_Sigma_tau1'] for k in OU_7)
    ou_max_inv_err = max(ou7[k]['dag_sigma_omega_inv_err_rel'] for k in OU_7)
    s5d_rows = []
    for k in OU_7:
        sv = ou7[k]
        dg = sv['dag_fdt_ou']
        dn = sv['dense_fdt_ou']
        for i_l, lk in enumerate(('1', '5', '20', '50', '100')):
            dgl = dg['per_lag_ps'][lk]
            dnl = dn['per_lag_ps'][lk]
            pcell = f"{SHORT[k]} ({sv['d']})" if i_l == 0 else ''
            tcell = f"{dg['model_implied_min_tau_relax_ps']:.2f}/{dg['model_implied_median_tau_relax_ps']:.2f}/{dg['model_implied_max_tau_relax_ps']:.1f}" if i_l == 0 else ''
            scell = f"{dg['sym_err_expAtau_Sigma_tau1']:.1e}" if i_l == 0 else ''
            s5d_rows.append(
                f"{pcell} & {tcell} & {lk} & "
                f"{dgl['rel_frob_ou_vs_md']:.3f} & {dgl['trace_ratio_ou_over_md']:.3f} & "
                f"{dgl['rel_frob_ou_vs_linear']:.3f} & "
                f"{dnl['rel_frob_ou_vs_md']:.3f} & {dnl['trace_ratio_ou_over_md']:.3f} & "
                f"{scell} \\\\"
            )
        if k != OU_7[-1]:
            s5d_rows.append(r'\midrule')

    # Summary numbers for insight box
    mbp_eff = p10['mbp']['efficiency_ratios']
    mbp_pb = p10['mbp']['paired_20block_bootstrap']
    mbp_cv = lr6['mbp']['paired_comparisons']
    mbp_gl_ll = p10['mbp']['estimators']['graphical_lasso']['ll_per_d_frozen_train_mean']
    mbp_cg_ll = p10['mbp']['estimators']['dag_contact_1e4']['ll_per_d_frozen_train_mean']
    mbp_cg_ram = p10['mbp']['estimators']['dag_contact_1e4']['peak_ram_kb'] / 1024.0
    mbp_dn_ram = p10['mbp']['estimators']['dense_1e4']['peak_ram_kb'] / 1024.0
    mbp_lw_ram = p10['mbp']['estimators']['ledoit_wolf']['peak_ram_kb'] / 1024.0
    mbp_cg_kb = p10['mbp']['estimators']['dag_contact_1e4']['stored_model_kb']
    mbp_dn_kb = p10['mbp']['estimators']['dense_1e4']['stored_model_kb']
    mbp_gl_t = p10['mbp']['estimators']['graphical_lasso']['fit_time_s']
    mbp_cg_t = p10['mbp']['estimators']['dag_contact_1e4']['fit_time_s']
    all_cdiffs = [abs(p10[k]['estimators']['dag_contact_1e4']['centering_diff_train_minus_test']) for k in EXP_10]

    # Verify exact win counts across all 5 lags for DHFR, AdK, MBP
    for k in ('dhfr', 'adk', 'mbp'):
        for lk in ('1', '5', '20', '50', '100'):
            pb = ml8[k]['lags_ps'][lk]['paired_20block_bootstrap']
            for cmp_k in ('dag_contact_1e4_minus_dag_band_1e4', 'dag_contact_1e4_minus_dense_1e4', 'dag_contact_1e4_minus_ledoit_wolf'):
                assert pb[cmp_k]['blocks_cg_wins'] == 20, f"Unexpected win count for {k} {lk} {cmp_k}"

    return rf"""
\section{{True Sparse DAG Cholesky Precision, Multi-Lag ($\tau = 1\text{{--}}100\text{{ ps}}$), Paired Uncertainty, and OU Discrepancy Benchmarks}}
\label{{sec:S5}}

This section provides the complete held-out likelihood evaluation of our exact zero-dense-allocation directed acyclic contact-graph Cholesky precision estimator (Theorem~S2, \texttt{{v7\_01\_true\_dag\_cholesky\_benchmark.py}}, block $\phi$-then-$\psi$ coordinate ordering, primary shrinkage $\lambda = 10^{{-4}}$, cutoff $r_c = 0.65\text{{ nm}}$, frozen training mean) across six complementary tables: (i) primary equal-lag ($\tau = 1\text{{ ps}}$) held-out Replica~3 performance with \emph{{measured}} \texttt{{tracemalloc}} peak traced Python heap during fitting ($\mathrm{{MiB}}$), exact CSR stored model size ($\mathrm{{KiB}}$), and wall-clock fit time (Table~S5a); (ii) ablation against $\lambda = 0.05$ and the legacy symmetrized neighborhood estimator alongside centering sensitivity and exact factor vs.\ formed-precision sparsity (Table~S5a-ablation); (iii) the full 8-protein $\times$ 5-lag ($\tau \in \{{1, 5, 20, 50, 100\}}\text{{ ps}}$) $\times$ 5-estimator matrix (Table~S5b); (iv) 20-block paired bootstrap $\Delta(\mathrm{{LL}}/d)$ 95\% confidence intervals and block win counts accounting for temporal autocorrelation (Table~S5c-i); (v) 3-fold Leave-One-Replica-Out (LORO) cross-validation across the six larger explicit proteins (Table~S5c-ii); and (vi) the continuous-time FDT OU vs.\ empirical MD increment covariance discrepancy using the exact Theorem~S2 DAG Cholesky precision (Table~S5d), directly illustrating Proposition~S2b.

\begin{{table*}}[!htbp]
\centering\tiny
\caption*{{\textbf{{Table S5a}} Primary held-out Replica~3 benchmark of the exact Theorem~S2 sparse DAG Cholesky estimator across all 10 explicit-solvent proteins ($\tau = 1\text{{ ps}}$, $r_c = 0.65\text{{ nm}}$, block $\phi$-then-$\psi$ ordering, frozen training mean; train: Rep.\ 1+2 pooled subsampled to $10{{,}}000$ frames; test: held-out Rep.\ 3). Columns report held-out $\mathrm{{LL}}/d$ in nats with \emph{{implied covariance relative Frobenius error}} $\|\hat{{\bm{{\Omega}}}}^{{-1}} - \mathbf{{S}}_{{\mathrm{{test}}}}\|_F / \|\mathbf{{S}}_{{\mathrm{{test}}}}\|_F$ in parentheses, measured \texttt{{tracemalloc}} peak traced Python heap allocation during fitting ($\mathrm{{MiB}}$; graph construction and post-fit dense OU diagnostics occur outside the traced call), exact stored model size ($\mathrm{{KiB}}$; CSR factor $\mathbf{{L}} + \hat{{\bm{{\sigma}}}}^2$ vs.\ dense precision matrix; adding the $d\times 8\text{{ B}}$ frozen training mean $\hat{{\bm{{\mu}}}}_{{\mathrm{{tr}}}}$ gives $84.9$ vs.\ $4{{,}}260.8\text{{ KiB}}$ [$50.2\times$] for the complete \texttt{{MBP}} predictive model), and wall-clock fit time (s). Graphical LASSO ($\alpha = 0.02$) is evaluated at $\tau = 1\text{{ ps}}$ only; $^\dagger$non-SPD failure on Chignolin ($d=18$).}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c c c c@{{}}}}
\toprule
System & $d$ & DAG Contact $10^{{-4}}$ & DAG Band $10^{{-4}}$ & Dense $10^{{-4}}$ & Ledoit--Wolf & Graph.\ LASSO$^*$ & Peak Heap (MiB) & Stored (KiB) & Fit Time (s) \\
 & & LL/$d$ (Cov.\ Frob) & LL/$d$ (Cov.\ Frob) & LL/$d$ (Cov.\ Frob) & LL/$d$ (Cov.\ Frob) & LL/$d$ (Cov.\ Frob) & DAG/Dn/LW & DAG/Dn & DAG/Dn/GL \\
\midrule
{chr(10).join(s5a_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\tiny
\caption*{{\textbf{{Table S5a-ablation}} Companion estimator ablation and centering-sensitivity table ($\tau = 1\text{{ ps}}$, $r_c = 0.65\text{{ nm}}$; all 10 explicit proteins). Compares primary \texttt{{DAG Contact}} ($\lambda = 10^{{-4}}$) under three test-centering conventions (\texttt{{frozen\_train\_mean}}, \texttt{{zero\_mean}}, \texttt{{test\_centered}}) against \texttt{{DAG Contact}} ($\lambda = 0.05$) and the legacy \texttt{{Symmetrized Neighborhood}} ($\lambda = 0.05$) estimator, and reports exact CSR factor nonzeros/sparsity ($\mathbf{{L}} = \mathbf{{I}} - \mathbf{{B}}$) versus formed precision nonzeros/sparsity ($\hat{{\bm{{\Omega}}}} = \mathbf{{L}}^\top \mathbf{{D}}_\varepsilon^{{-1}} \mathbf{{L}}$). Maximum $|\Delta(\mathrm{{LL}}/d)|$ between frozen training mean and test-centered evaluation is ${max(all_cdiffs):.1e}$ nats.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c c c c@{{}}}}
\toprule
System & $d$ & DAG $10^{{-4}}$ & DAG $10^{{-4}}$ & DAG $10^{{-4}}$ & $\Delta$(Train$-$Test) & DAG $0.05$ & SymNbhd $0.05$ & Factor $\mathbf{{L}}$ nnz & Formed $\hat{{\bm{{\Omega}}}}$ nnz \\
 & & Frozen Train $\bm{{\mu}}$ & Zero Mean & Test-Centered & Centering Diff. & Frozen Train $\bm{{\mu}}$ & Frozen Train $\bm{{\mu}}$ & (Sparsity \%) & (Sparsity \%) \\
\midrule
{chr(10).join(s5a_abl_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

{{\scriptsize
\begin{{longtable}}{{@{{}}l c c c c c c c@{{}}}}
\caption*{{\textbf{{Table S5b}} Complete multi-lag ($\tau = 1, 5, 20, 50, 100\text{{ ps}}$) held-out Replica~3 increment-precision benchmark across all 8 explicit-solvent proteins (frozen training mean; $\mathrm{{LL}}/d$ in nats; \emph{{implied model covariance relative Frobenius error}} $\|\hat{{\bm{{\Omega}}}}^{{-1}} - \mathbf{{S}}_{{\mathrm{{test}}}}\|_F / \|\mathbf{{S}}_{{\mathrm{{test}}}}\|_F$ against empirical test covariance $\mathbf{{S}}_{{\mathrm{{test}}}}$ in parentheses---not inverse precision error). \textbf{{Important scope notes:}} (i)~Graphical LASSO ($\alpha = 0.02$) is evaluated at $\tau = 1\text{{ ps}}$ \emph{{only}} (Tables~S5a, S5c-i) and is excluded from this multi-lag matrix; (ii)~the primary \texttt{{DAG Contact}} ($\lambda = 10^{{-4}}$) estimator wins \texttt{{DHFR}}, \texttt{{AdK}}, and \texttt{{MBP}} across \emph{{all 5 lags}} ($20/20$ blocks each against \texttt{{DAG Band}}, \texttt{{Dense}}, and \texttt{{Ledoit--Wolf}}; $p = 0.001$), whereas \texttt{{Dense}} and \texttt{{Ledoit--Wolf}} hold a modest edge on the smaller proteins ($d \le 150$).}} \\
\toprule
System & $d$ & $\tau$ (ps) & DAG Contact $10^{{-4}}$ & DAG Band $10^{{-4}}$ & Dense $10^{{-4}}$ & Ledoit--Wolf & Diagonal \\
\midrule
\endfirsthead
\multicolumn{{8}}{{l}}{{\textit{{Table S5b (continued)}}}} \\
\toprule
System & $d$ & $\tau$ (ps) & DAG Contact $10^{{-4}}$ & DAG Band $10^{{-4}}$ & Dense $10^{{-4}}$ & Ledoit--Wolf & Diagonal \\
\midrule
\endhead
\midrule
\multicolumn{{8}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(s5b_rows)}
\end{{longtable}}
}}

\begin{{table*}}[!htbp]
\centering\tiny
\caption*{{\textbf{{Table S5c-i}} Paired 20-block bootstrap $\Delta(\mathrm{{LL}}/d) = (\mathrm{{LL}}/d)_{{\mathrm{{DAG\ Contact\ 1e\text{{-}}4}}}} - (\mathrm{{LL}}/d)_{{\mathrm{{base}}}}$ (frozen training mean, nats; 2,000 resamples over contiguous blocks; block win counts $n_{{\mathrm{{DAG}}}}/20$ in parentheses; two-sided Phipson--Smyth $p$). Upper panel: all 10 explicit proteins at $\tau = 1\text{{ ps}}$ (including vs.\ Graphical LASSO, vs.\ legacy \texttt{{SymNbhd 0.05}}, and vs.\ \texttt{{DAG Contact 0.05}}). Lower panel: multi-lag \texttt{{MBP}}, \texttt{{AdK}}, and \texttt{{DHFR}} ($\tau = 5, 20, 50, 100\text{{ ps}}$; $\tau = 1\text{{ ps}}$ values appear identically in the upper panel). Positive values favor \texttt{{DAG Contact}} ($\lambda = 10^{{-4}}$). $^\dagger$Graphical LASSO non-SPD on Chignolin. \texttt{{---}} = Graphical LASSO, \texttt{{SymNbhd 0.05}}, and \texttt{{DAG 0.05}} evaluated at $\tau = 1\text{{ ps}}$ only.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c c c@{{}}}}
\toprule
System & $d$ & $\tau$ (ps) & vs.\ DAG Band $10^{{-4}}$ & vs.\ Dense $10^{{-4}}$ & vs.\ Ledoit--Wolf & vs.\ Graph.\ LASSO$^*$ & vs.\ SymNbhd $0.05$ & vs.\ DAG $0.05$ \\
\midrule
{chr(10).join(s5c1_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S5c-ii}} Three-fold Leave-One-Replica-Out (LORO) cross-validation at $\tau = 1\text{{ ps}}$ (frozen training mean) across the six larger explicit-solvent proteins (\texttt{{GB1}}--\texttt{{MBP}}): mean $\pm$ SD held-out $\mathrm{{LL}}/d$ across the 3 folds (\texttt{{2,3$\to$1}}, \texttt{{1,3$\to$2}}, \texttt{{1,2$\to$3}}) and paired difference mean with fold win counts out of 3. Graphical LASSO ($\alpha = 0.02$) is evaluated at $\tau = 1\text{{ ps}}$ Rep.\ 1+2$\to$3 only (Tables~S5a, S5c-i) and is not included in 3-fold LORO CV.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c c c@{{}}}}
\toprule
System & $d$ & DAG Contact $10^{{-4}}$ & DAG Band $10^{{-4}}$ & Dense $10^{{-4}}$ & Ledoit--Wolf & SymNbhd $0.05$ & $\Delta$(DAG$-$Dense) & $\Delta$(DAG$-$Sym) \\
\midrule
{chr(10).join(s5c2_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

{{\scriptsize
\begin{{longtable}}{{@{{}}l c c c c c c c c@{{}}}}
\caption*{{\textbf{{Table S5d}} Continuous-time FDT OU increment covariance $\operatorname{{Cov}}_{{\mathrm{{OU}}}}(\Delta\mathbf{{x}}_\tau) = 2(\mathbf{{I}}-e^{{\mathbf{{A}}\tau}})\bm{{\Sigma}}$ versus empirical MD increments across 7 explicit-solvent proteins and 5 lags ($\tau = 1\text{{--}}100\text{{ ps}}$), constructed from the exact Theorem~S2 DAG Cholesky precision ($\lambda = 10^{{-4}}$) alongside the dense empirical FDT OU comparator. Relaxation times are explicitly \textbf{{model-implied $\tau_{{\mathrm{{relax}}}}$ (ps)}} derived from eigenvalues of $-\mathbf{{A}}_{{\mathrm{{phen}}}}$, not independently estimated physical autocorrelation times. Columns also report the relative Frobenius discrepancy against linear short-lag diffusion $2\tau\hat{{\mathbf{{D}}}}_0$ and the exact FDT symmetry error $\|\operatorname{{asym}}(e^{{\mathbf{{A}}\tau}}\bm{{\Sigma}})\|_F / \|e^{{\mathbf{{A}}\tau}}\bm{{\Sigma}}\|_F$ at $\tau = 1\text{{ ps}}$ (max $\|\bm{{\Sigma}} - \hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}^{{-1}}\|_F/\|\bm{{\Sigma}}\|_F = {ou_max_inv_err:.1e}$).}} \\
\toprule
Protein ($d$) & Model-implied $\tau_{{\mathrm{{relax}}}}$ & $\tau$ (ps) & DAG OU vs.\ & DAG Trace & DAG OU vs.\ & Dense OU vs.\ & Dense Trace & Sym.\ Err. \\
 & min / med / max (ps) & & MD Rel.\ Frob. & Ratio & Linear Frob. & MD Rel.\ Frob. & Ratio & ($\tau=1$ ps) \\
\midrule
\endfirsthead
\multicolumn{{9}}{{l}}{{\textit{{Table S5d (continued)}}}} \\
\toprule
Protein ($d$) & Model-implied $\tau_{{\mathrm{{relax}}}}$ & $\tau$ (ps) & DAG OU vs.\ & DAG Trace & DAG OU vs.\ & Dense OU vs.\ & Dense Trace & Sym.\ Err. \\
 & min / med / max (ps) & & MD Rel.\ Frob. & Ratio & Linear Frob. & MD Rel.\ Frob. & Ratio & ($\tau=1$ ps) \\
\midrule
\endhead
\midrule
\multicolumn{{9}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(s5d_rows)}
\end{{longtable}}
}}

\insightbox{{Physical Insight (Tables S5a--d \& Fig.\ S8)}}{{Two sharp conclusions emerge from the exact zero-dense-allocation Theorem~S2 benchmark. First, in the large-protein regime where contact-graph sparsity pays off, \texttt{{DAG Contact}} ($\lambda = 10^{{-4}}$) achieves decisive accuracy \emph{{and}} measured systems efficiency: on \texttt{{MBP}} ($d = 738$), it attains $\mathrm{{LL}}/d = {mbp_cg_ll:.4f}$ (beating \texttt{{DAG Band}}, \texttt{{Dense}}, \texttt{{Ledoit--Wolf}}, \texttt{{Graphical LASSO}} [{mbp_gl_ll:.4f}], legacy \texttt{{SymNbhd 0.05}}, and \texttt{{DAG 0.05}} on $20/20$ blocks each, $p = 0.001$; and winning {mbp_cv['dag_contact_1e4_minus_dense_1e4']['folds_cg_wins']}/3 LORO folds against every baseline), while cutting measured peak traced Python heap during fitting by \textbf{{{mbp_eff['peak_ram_ratio_dense_over_dag']:.1f}$\times$}} vs.\ \texttt{{Dense}} ({mbp_cg_ram:.2f} vs.\ {mbp_dn_ram:.2f}~MiB) and \textbf{{{mbp_eff['peak_ram_ratio_lw_over_dag']:.1f}$\times$}} vs.\ \texttt{{Ledoit--Wolf}} ({mbp_lw_ram:.2f}~MiB), shrinking stored CSR factor+$\hat{{\bm{{\sigma}}}}^2$ size by \textbf{{{mbp_eff['stored_ratio_dense_over_dag']:.1f}$\times$}} ({mbp_cg_kb:.1f} vs.\ {mbp_dn_kb:.1f}~KiB; complete predictive model incl.\ $5.8$~KiB frozen mean: $84.9$ vs.\ $4{{,}}260.8$~KiB, $50.2\times$), and running \textbf{{{mbp_eff['runtime_ratio_gl_over_dag']:.1f}$\times$}} faster than \texttt{{Graphical LASSO}} ({mbp_cg_t:.3f} vs.\ {mbp_gl_t:.3f}~s). Across all 5 lags ($\tau = 1\text{{--}}100\text{{ ps}}$), it wins $20/20$ blocks on \texttt{{DHFR}}, \texttt{{AdK}}, and \texttt{{MBP}}, while \texttt{{Dense}}/\texttt{{Ledoit--Wolf}} hold a modest likelihood edge on smaller proteins ($d \le 150$). Centering conventions change held-out $\mathrm{{LL}}/d$ by at most ${max(all_cdiffs):.1e}$ nats. Second, Table~S5d confirms Proposition~S2b with exact DAG precision: fastest model-implied OU relaxation times sit at $\tau_{{\min}} \approx {ou_tau_min_lo:.2f}\text{{--}}{ou_tau_min_hi:.2f}\text{{ ps}}$, yielding {ou_rel1_pct_min:.1f}--{ou_rel1_pct_max:.1f}\% OU-vs.-MD relative Frobenius discrepancy already at $\tau = 1\text{{ ps}}$ and {ou_rel100_min:.2f}--{ou_rel100_max:.2f} by $\tau = 100\text{{ ps}}$, while FDT symmetry holds to $\le {ou_max_sym_err:.1e}$.}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS8.pdf}}
\caption*{{\textbf{{Fig.\ S8}} Paired 20-block bootstrap $\Delta(\mathrm{{LL}}/d)$ advantages and 3-fold LORO cross-validation for the exact Theorem~S2 contact-graph DAG Cholesky estimator across explicit-solvent proteins (a), alongside the continuous-time FDT OU vs.\ empirical MD increment covariance discrepancy across $\tau = 1\text{{--}}100\text{{ ps}}$ (b; illustrating Proposition~S2b and Table~S5d).}}
\end{{figure}}
"""


# ---------------------------------------------------------------------------
# SECTION S6: Combined Integration-Protocol HMR Controls & Bounded-Well Lag Decay
# ---------------------------------------------------------------------------
def build_s6():
    hrows = []
    for k in ('chignolin', 'gb1'):
        h = J4['hmr_controls'][k]
        for r in h['lag_comparison']:
            if r['tau_ps'] in (0.2, 0.4, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 1000.0):
                hrows.append(
                    f"{SHORT[k]} & {r['tau_ps']:.1f} & {r['D_nohmr']:.6f} & {r['D_hmr']:.6f} & "
                    f"{r['ratio_hmr_over_nohmr']:.4f} & [{r['ratio_ci95'][0]:.4f}, {r['ratio_ci95'][1]:.4f}] \\\\"
                )
        if k == 'chignolin':
            hrows.append(r'\midrule')

    drows_ref = []
    for k in ORDER_REF:
        c = J2['dihedral_lag_curves'][k]
        dc = c['D_circ_rad2_per_ps']
        ref_sol = J1['systems'][k]['solvent_v4']
        sol_s = 'TIP3P-FB' if 'explicit' in ref_sol else ('OBC2' if 'obc2' in ref_sol else 'GBn2')
        drows_ref.append(
            f"Ref.: {SHORT[k]} & {sol_s} & {c['d']} & {dc['1']:.5f} & {dc['20']:.5f} & "
            f"{dc['100']:.5f} & {dc['400']:.6f} & {c['ratio_D1_to_D400']:.1f}$\\times$ \\\\"
        )

    exp_lc = J2['explicit_tip3pfb_lag_curves']
    exp_ratios = []
    drows_exp = []
    for k in EXP_11:
        if k in exp_lc:
            c = exp_lc[k]
            dc = c['D_circ_rad2_per_ps']
            exp_ratios.append(float(c['ratio_D1_to_D400']))
            drows_exp.append(
                f"Exp.: {SHORT[k]} & TIP3P-FB & {c['d']} & {dc['1']:.5f} & {dc['20']:.5f} & "
                f"{dc['100']:.5f} & {dc['400']:.6f} & {c['ratio_D1_to_D400']:.1f}$\\times$ \\\\"
            )
    for k in ('lysozyme', 'dhfr', 'adk', 'mbp'):
        if k not in exp_lc:
            c = J2['dihedral_lag_curves'][k]
            exp_ratios.append(float(c['ratio_D1_to_D400']))
    r_min, r_max = min(exp_ratios), max(exp_ratios)

    return rf"""
\section{{Combined Integration-Protocol HMR Controls and Bounded-Well Lag Decay}}
\label{{sec:S6}}

Hydrogen mass repartitioning enables stable $4.0\text{{ fs}}$ integration steps in explicit solvent, doubling throughput per wall-clock hour. Importantly, the matched control executed here compares the \textbf{{combined integration protocol}} ($4.0\text{{ fs}}$ timestep with $1.5\text{{ amu}}$ HMR) against standard un-repartitioned dynamics ($2.0\text{{ fs}}$ timestep with $1.008\text{{ amu}}$ hydrogen masses) on two small explicit-solvent proteins (\texttt{{Chignolin}} and \texttt{{GB1}}, $10\text{{ ns}}$ each, $0.2\text{{ ps}}$ saving stride) using the \emph{{trace-averaged}} dihedral mobility observable $\bar{{D}}(\tau)$. It therefore verifies negligible bias of the combined production protocol for averaged backbone mobility in this regime---it does not isolate HMR independently from timestep size, nor does it test individual rare-event barrier crossings on large enzymes.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S3a}} Matched explicit \texttt{{TIP3P-FB}} combined-protocol comparison: ($4.0\text{{ fs}}$, $1.5\text{{ amu}}$ HMR) vs.\ ($2.0\text{{ fs}}$, $1.008\text{{ amu}}$ un-repartitioned) averaged dihedral mobility $\bar{{D}}(\tau)$ ($\mathrm{{rad}}^2/\mathrm{{ps}}$) across $\tau = 0.2\text{{--}}1000\text{{ ps}}$ ($10.0\text{{ ns}}$ per trajectory, $0.2\text{{ ps}}$ stride, 95\% block CIs)}}
\begin{{tabular}}{{@{{}}l c c c c c@{{}}}}
\toprule
System & $\tau$ (ps) & $\bar{{D}}_{{\mathrm{{noHMR}}}}$ ($2.0$ fs, $1.008$ amu) & $\bar{{D}}_{{\mathrm{{HMR}}}}$ ($4.0$ fs, $1.5$ amu) & Ratio (HMR/noHMR) & 95\% Block CI \\
\midrule
{chr(10).join(hrows)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S3b}} Circular dihedral diffusivity $\bar{{D}}(\tau)$ ($\mathrm{{rad}}^2/\mathrm{{ps}}$) and bounded-well attenuation ratio $D(1\text{{ ps}})/D(400\text{{ ps}})$ across all 15 baseline reference systems (top) and the additional pure explicit \texttt{{TIP3P-FB}} curves (bottom). Across all pure explicit \texttt{{TIP3P-FB}} curves combined (including \texttt{{Lysozyme}}, \texttt{{DHFR}}, \texttt{{AdK}}, \texttt{{MBP}}), attenuation spans {r_min:.1f}$\times$--{r_max:.1f}$\times$.}}
\begin{{tabular}}{{@{{}}l l c c c c c c@{{}}}}
\toprule
System & Solvent & $d$ & $D(1\text{{ ps}})$ & $D(20\text{{ ps}})$ & $D(100\text{{ ps}})$ & $D(400\text{{ ps}})$ & $D(1)/D(400)$ \\
\midrule
{chr(10).join(drows_ref)}
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Additional explicit \texttt{{TIP3P-FB}} lag curves (main Fig.\ 4b)}}}} \\
{chr(10).join(drows_exp)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\insightbox{{Physical Insight (Tables S3a--b \& Fig.\ S5)}}{{Across $0.2\text{{--}}1000\text{{ ps}}$, the combined ($4.0\text{{ fs}}$, $1.5\text{{ amu}}$ HMR) protocol tracks un-repartitioned ($2.0\text{{ fs}}$, $1.008\text{{ amu}}$) $\bar{{D}}(\tau)$ closely on both \texttt{{Chignolin}} and \texttt{{GB1}}, with ratios staying close to unity across short- and intermediate-lag windows. Meanwhile, the dramatic two-order-of-magnitude drop in $\bar{{D}}(\tau)$ from $1\text{{ ps}}$ to $400\text{{ ps}}$ ({r_min:.1f}$\times$--{r_max:.1f}$\times$ in pure explicit \texttt{{TIP3P-FB}}) reflects the exact overdamped bounded-well saturation derived in Proposition~S5: torsions rattle rapidly inside their local Ramachandran cages at $1\text{{ ps}}$, then hit steric walls long before $400\text{{ ps}}$.}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS5.pdf}}
\caption*{{\textbf{{Fig.\ S5}} Full 15-system baseline reference dihedral $\bar{{D}}(\tau)$ lag decay curves (a; solid = explicit \texttt{{TIP3P-FB}} PME, dashed = implicit GB) and matched explicit \texttt{{TIP3P-FB}} combined-protocol HMR ($4.0\text{{ fs}}$, $1.5\text{{ amu}}$) vs.\ un-repartitioned ($2.0\text{{ fs}}$, $1.008\text{{ amu}}$) raw $\bar{{D}}(\tau)$ overlay on \texttt{{Chignolin}} and \texttt{{GB1}} (b).}}
\end{{figure}}
"""


# ---------------------------------------------------------------------------
# SECTION S7: Exploratory Explicit-Water Thermal Sensitivity (280-340 K)
# ---------------------------------------------------------------------------
def build_s7():
    t6a_rows = []
    for k in ('ala1', 'chignolin', 'gb1'):
        sd = J6['per_system'][k]
        for lk in ('1', '5', '20', '50'):
            ld = sd['by_lag_ps'][lk]
            md_t = ld['mean_D_by_T']
            t6a_rows.append(
                f"{SHORT[k]} & {sd['mean_rsasa']:.3f} & {lk} ps & "
                f"{md_t['280']:.4f}/{md_t['300']:.4f}/{md_t['320']:.4f}/{md_t['340']:.4f} & "
                f"{ld['alpha_of_mean_D']:.2f} & {ld['alpha_of_mean_D_r2']:.3f} & "
                f"[{ld['mean_alpha_ci95'][0]:.2f}, {ld['mean_alpha_ci95'][1]:.2f}] \\\\"
            )
    prows = []
    for lk in ('1', '5', '20', '50'):
        p = J6['pooled_alpha_vs_rsasa'][lk]
        prows.append(
            f"Pooled ($n={p['n_dihedrals']}$) & $\\tau={lk}$ ps & {p['intercept_rsasa0']:.3f} & "
            f"{p['slope_per_rsasa']:+.3f} $\\pm$ {p['slope_stderr']:.3f} & {p['r2']:.3f} & "
            f"{fp(p['pearson_p'])} & {p['spearman_r']:+.3f} \\\\"
        )

    ts = J62['thermal_sensitivity']['by_lag_ps']
    t6b_rows = []
    for lk in ('1', '5', '20', '50'):
        d = ts[lk]
        po = d['pooled_ols']
        wc = d['within_system_ols']['chignolin']
        wg = d['within_system_ols']['gb1']
        fe = d['system_fixed_effects_ols']
        rc_p = d['residue_clustered_bootstrap']['pooled_slope']
        rc_f = d['residue_clustered_bootstrap']['fixed_effects_slope']
        b3_p = d['contiguous_3res_block_bootstrap']['pooled_slope']
        b3_f = d['contiguous_3res_block_bootstrap']['fixed_effects_slope']
        t6b_rows.append(
            f"{lk} ps & Pooled OLS ($n={po['n']}$) & {po['slope']:+.3f} $\\pm$ {po['slope_se']:.3f} & {fp(po['pearson_p'])} & "
            f"[{rc_p['ci95'][0]:+.3f}, {rc_p['ci95'][1]:+.3f}] & [{b3_p['ci95'][0]:+.3f}, {b3_p['ci95'][1]:+.3f}] \\\\"
        )
        t6b_rows.append(
            f" & System FE OLS ($n={fe['n']}$) & {fe['rsasa_slope']:+.3f} $\\pm$ {fe['rsasa_slope_se']:.3f} & {fp(fe['p_value'])} & "
            f"[{rc_f['ci95'][0]:+.3f}, {rc_f['ci95'][1]:+.3f}] & [{b3_f['ci95'][0]:+.3f}, {b3_f['ci95'][1]:+.3f}] \\\\"
        )
        t6b_rows.append(
            f" & Within GB1 ($n={wg['n']}$) & {wg['slope']:+.3f} $\\pm$ {wg['slope_se']:.3f} & {fp(wg['pearson_p'])} & --- & --- \\\\"
        )
        t6b_rows.append(
            f" & Within Chignolin ($n={wc['n']}$) & {wc['slope']:+.3f} $\\pm$ {wc['slope_se']:.3f} & {fp(wc['pearson_p'])} & --- & --- \\\\"
        )
        if lk != '50':
            t6b_rows.append(r'\midrule')

    return rf"""
\section{{Exploratory Explicit-Water Thermal Sensitivity ($280\text{{--}}340\text{{ K}}$)}}
\label{{sec:S7}}

\textbf{{Scope and withdrawal notice.}} All thermal scaling results reported in this manuscript and Supplement derive exclusively from explicit-water \texttt{{TIP3P-FB}} temperature sweeps ($T \in \{{280, 300, 320, 340\}}\text{{ K}}$) on three small systems: \texttt{{Dialanine}} ($2$ torsions), \texttt{{Chignolin}} ($18$ torsions), and \texttt{{GB1}} ($110$ torsions; total $n = 130$ dihedrals; folded filter $Q_{{\mathrm{{BHE}}}} \ge 0.7$). Each sweep reuses the $300\text{{ K}}$ Replica~1 explicit trajectory from the atlas cohort. Earlier preliminary implicit-only thermal summary exponents and friction-sweep claims were \textbf{{withdrawn completely}} during revision; see Section~\ref{{sec:S10}} for the provenance trace. Because only three small systems are swept, these findings are framed strictly as \emph{{exploratory}} rather than a universal law for multi-domain enzymes.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S6a}} Per-system explicit-water \texttt{{TIP3P-FB}} temperature sweeps ($280\text{{--}}340\text{{ K}}$) and pooled OLS regressions of local thermal scaling exponent $\alpha_i(\tau) = d\ln D_{{ii}}(\tau, T) / d\ln T$ against relative solvent-accessible surface area ($\mathrm{{rSASA}}_i$)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c@{{}}}}
\toprule
System & Mean rSASA & Lag $\tau$ & $\bar{{D}}$ (280/300/320/340 K) & $\alpha(\bar{{D}})$ & $R^2$ & Mean $\alpha_i$ 95\% CI \\
\midrule
{chr(10).join(t6a_rows)}
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Pooled OLS regression: $\alpha_i(\tau) = a + b\,\mathrm{{rSASA}}_i$}}}} \\
Group & Lag & Intercept $a$ & Slope $b \pm$ SE & $R^2$ & Pearson $p$ & Spearman $r_s$ \\
\midrule
{chr(10).join(prows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S6b}} Sensitivity of the $\alpha_i(\tau)$ vs.\ $\mathrm{{rSASA}}_i$ slope to system confounding and sequential/intra-residue correlation: pooled OLS, system-fixed-effects OLS ($\alpha_i \sim \mathrm{{rSASA}}_i + I(\mathrm{{system}})$), within-system OLS (\texttt{{GB1}}, \texttt{{Chignolin}}), stratified whole-residue clustered bootstrap (resampling $\{{\phi_r, \psi_r\}}$ pairs jointly; 2,000 resamples), and stratified 3-residue contiguous block bootstrap (2,000 resamples)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}c l c c c c@{{}}}}
\toprule
Lag & Model Specification & Slope $b \pm$ SE & Analytic $p$ & Res.-Cluster 95\% CI & 3-Res.\ Block 95\% CI \\
\midrule
{chr(10).join(t6b_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\insightbox{{Physical Insight (Tables S6a--b \& Fig.\ S6)}}{{Because adjacent $\phi_r$ and $\psi_r$ torsions share the same residue and local solvation shell, naive dihedral-level OLS could overstate statistical significance. Table~S6b stress-tests the exposure slope under three increasingly stringent controls: adding system fixed effects removes between-protein offset differences; whole-residue clustering accounts for $\phi_r/\psi_r$ pairing; and 3-residue contiguous block bootstrapping accounts for local secondary-structure correlation. At $\tau = 1\text{{ ps}}$, the positive exposure slope remains well above zero under \emph{{every}} check (fixed-effects $b = {ts['1']['system_fixed_effects_ols']['rsasa_slope']:+.3f}$, 3-residue block 95\% CI $[{ts['1']['contiguous_3res_block_bootstrap']['fixed_effects_slope']['ci95'][0]:+.3f},\, {ts['1']['contiguous_3res_block_bootstrap']['fixed_effects_slope']['ci95'][1]:+.3f}]$; within-\texttt{{GB1}} $b = {ts['1']['within_system_ols']['gb1']['slope']:+.3f}$, $p = {ts['1']['within_system_ols']['gb1']['pearson_p']:.4f}$). Physically, solvent-exposed backbone torsions experience a larger fractional mobility boost upon warming because water viscosity drops steeply with temperature ($\eta \propto T^{{-b}}$), whereas buried core torsions remain sterically caged by neighboring packing.}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{FigS6.pdf}}
\caption*{{\textbf{{Fig.\ S6}} Per-system explicit \texttt{{TIP3P-FB}} temperature sweeps ($280\text{{--}}340\text{{ K}}$) across $\tau = 1, 5, 20, 50\text{{ ps}}$ for \texttt{{Dialanine}} (a), \texttt{{Chignolin}} (b), and \texttt{{GB1}} (c), plotting log--log Arrhenius-like power-law responses of backbone mobility $\bar{{D}}(\tau, T)$.}}
\end{{figure}}
"""


# ---------------------------------------------------------------------------
# SECTION S8: Deposited BMRB 15N Lipari-Szabo S^2 Validation & Experimental Metadata
# ---------------------------------------------------------------------------
def build_s8():
    t7a_rows = []
    for bk, nm in [
        ('ubiquitin', 'Ubiquitin BMRB 6470'),
        ('ubiquitin_bmrb18116', 'Ubiquitin BMRB 18116'),
        ('lysozyme', 'Lysozyme BMRB 18304'),
        ('barnase', 'Barnase BMRB 26619*'),
    ]:
        b = J7['benchmarks'][bk]
        for sec, slbl in [('full_chain', 'Full'), ('structured_core_only', 'Core')]:
            sc = b[sec]
            n = b['n_matched_full'] if sec == 'full_chain' else b['n_matched_core']
            cs = sc['crankshaft_2x2']
            t7a_rows.append(
                f"{nm} ({slbl}, $n={n}$) & "
                f"{cs['spearman_r']:+.3f} [{cs['spearman_ci95'][0]:+.2f},{cs['spearman_ci95'][1]:+.2f}] & "
                f"{cs['pearson_r']:+.3f} & "
                f"{sc['flank_diag']['spearman_r']:+.3f} & "
                f"{sc['intra_diag']['spearman_r']:+.3f} & "
                f"{sc['direct_md_nh_s2']['spearman_r']:+.3f} & "
                f"{sc['gnm_rc075']['spearman_r']:+.3f} \\\\"
            )

    bp = J62['bmrb_experimental_provenance']['entries']
    t7b_rows = []
    for bk, nm in [
        ('ubiquitin', 'Ubiquitin (1UBQ)'),
        ('ubiquitin_bmrb18116', 'Ubiquitin (1UBQ)'),
        ('lysozyme', 'Lysozyme (1AKI)'),
        ('barnase', 'Barnase (1BNI)'),
    ]:
        ev = bp[bk]
        sc = ev['sample_conditions']
        T_s = f"{sc['temperature']['value']:.2f}" if sc.get('temperature') else 'NR'
        P_s = f"{sc['pressure']['value']:.0f} {sc['pressure']['units']}" if sc.get('pressure') else 'NR (ambient)'
        ph_s = f"{sc['ph']['value']:.1f}" if sc.get('ph') else 'NR'
        I_s = f"{sc['ionic strength']['value']:.0f} {sc['ionic strength']['units']}" if sc.get('ionic strength') else 'NR'
        mhz_s = '/'.join(f'{float(m):.0f}' for m in ev['spectrometer_frequencies_mhz'])
        mex = ev['missing_or_excluded_residues']
        ex_str = (
            f"{mex['prolines']['count']} PRO, "
            f"{mex['termini_lacking_flanking_dihedrals']['count']} term., "
            f"{mex['unassigned_or_overlapped_in_bmrb']['count']} unasgn., "
            f"{mex['excluded_flexible_core_residues']['count']} core"
        )
        sol_s = 'TIP3P-FB' if 'explicit' in ev['simulation_solvent_in_v5_07'] else 'GBn2*'
        t7b_rows.append(
            f"{nm} & \\texttt{{{ev['bmrb_id']}}} & {sol_s} & \\texttt{{{esc(ev['selected_saveframe'])}}} & "
            f"{T_s} / {P_s} / {ph_s} / {I_s} & {mhz_s} & {ev['total_op_lists_available']} & "
            f"{ev['n_matched_full_chain']}/{ev['n_matched_structured_core']} & {ex_str} & "
            f"\\texttt{{{ev['file_sha256'][:12]}\\ldots}} \\\\"
        )

    u18 = bp['ubiquitin_bmrb18116']
    t7c_rows = []
    for item in u18['all_available_op_lists']:
        sc = item['sample_conditions']
        P_v = sc.get('pressure', {}).get('value')
        P_u = sc.get('pressure', {}).get('units', '')
        T_v = sc.get('temperature', {}).get('value')
        ph_v = sc.get('ph', {}).get('value')
        I_v = sc.get('ionic strength', {}).get('value')
        I_u = sc.get('ionic strength', {}).get('units', '')
        atoms = ', '.join(f"{ak}:{av}" for ak, av in sorted(item['atom_types_present'].items()))
        sel_s = '\\textbf{Yes}' if item['selected'] else 'No'
        t7c_rows.append(
            f"\\texttt{{{esc(item['name'])}}} & {P_v:.0f} {P_u} & {T_v:.0f} K & {ph_v:.1f} & "
            f"{I_v:.0f} {I_u} & {item['total_rows_in_saveframe']} & {item['n_valid_nh_s2']} & "
            f"{atoms} & {sel_s} \\\\"
        )

    return rf"""
\section{{Deposited BMRB $^{{15}}$N Lipari--Szabo $S^2$ Validation and Experimental Metadata}}
\label{{sec:S8}}

All experimental NMR backbone order-parameter benchmarks use official deposited NMR-STAR entries from the Biological Magnetic Resonance Bank (BMRB), matched strictly by exact sequence index and three-letter residue identity (zero ad-hoc shifts or interpolation). Table~S7a compares our local $2\times 2$ flanking crankshaft variance proxy (Proposition~S4) against four baselines: flanking diagonal-only variance, intra-residue diagonal-only variance, direct N--H bond-vector $S^2$ calculated straight from the same MD trajectory, and a structure-only Gaussian Network Model (GNM, $r_c = 0.75\text{{ nm}}$). Table~S7b documents full experimental provenance, SHA-256 checksums, and exact residue-exclusion accounting.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S7a}} Deposited official BMRB $^{{15}}$N Lipari--Szabo $S^2$ benchmarks (exact sequence-index and residue-type match; 1,000-resample bootstrap 95\% CIs on crankshaft Spearman $r_s$; $^*$\texttt{{Barnase}} simulated in implicit \texttt{{GBn2}} rather than explicit \texttt{{TIP3P-FB}})}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c@{{}}}}
\toprule
Dataset (Subset, $n$) & Crankshaft $2\times 2$ $r_s$ [95\% CI] & Crank.\ $r$ & Flank Diag.\ $r_s$ & Intra Diag.\ $r_s$ & Direct MD N--H $r_s$ & GNM ($0.75$ nm) $r_s$ \\
\midrule
{chr(10).join(t7a_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\tiny
\caption*{{\textbf{{Table S7b}} Complete experimental metadata, BMRB file SHA-256 prefixes, spectrometer frequencies (MHz), saveframe selections, and exact residue-exclusion accounting (NR = not recorded in sample-condition list; $^*$\texttt{{Barnase}} simulated in implicit \texttt{{GBn2}})}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c l c c c c l l@{{}}}}
\toprule
System & BMRB & MD Solv. & Saveframe & $T$ (K) / $P$ / pH / $I$ & Fields (MHz) & Lists & Full/Core & Exclusions (PRO/term./unasgn./core) & File SHA-256 \\
\midrule
{chr(10).join(t7b_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S7c}} Complete inventory of all {u18['total_op_lists_available']} order-parameter saveframe lists deposited inside \texttt{{BMRB 18116}} (Fu et al.\ 2012, \emph{{J.\ Am.\ Chem.\ Soc.}}\ 134:8543--8550: six pressure conditions 1, 400, 800, 1200, 1600, and 2500 bar at 273~K, pH~5.0, 100~mM). Only the ambient 1~bar backbone $^{{15}}$N list (\texttt{{order\_parameter\_list\_1}}) matches our 1~bar simulation protocol.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c l c@{{}}}}
\toprule
Saveframe List & Pressure & Temp. & pH & Ionic Str. & Total Rows & Valid $^{{15}}$N $S^2$ & Atom Types Present & Selected \\
\midrule
{chr(10).join(t7c_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\insightbox{{Physical Insight (Tables S7a--c)}}{{Three subtle experimental details govern fair interpretation of NMR $S^2$ validation. First, on explicit-solvent \texttt{{Ubiquitin}} and \texttt{{Lysozyme}}, including the off-diagonal adjacent crankshaft covariance ($\Sigma_{{\psi_{{i-1}},\phi_i}}$) systematically lifts correlation above diagonal-only flanking or intra-residue variances---directly confirming that correlated peptide-plane cranking keeps the amide bond quieter than individual torsion variances suggest (Proposition~S4). Second, \texttt{{BMRB 18116}} contains both backbone $^{{15}}$N and side-chain methyl lists across six hydrostatic pressures (1--2500~bar) at 273~K; explicitly documenting all 12 lists proves that \texttt{{order\_parameter\_list\_1}} (1~bar, backbone $^{{15}}$N) is the unique physically matched choice. Third, the markedly weaker performance on \texttt{{Barnase}} ($^*$\texttt{{GBn2}} implicit solvent) illustrates a validity limit of Proposition~S4: without explicit water caging and H-bonding, loop variance over-softens and degrades experimental agreement.}}
"""


# ---------------------------------------------------------------------------
# SECTION S9: Zero-Shot LOPO Transfer, Exploratory Apo Hinges & Multi-Lag Distal Correlations
# ---------------------------------------------------------------------------
def build_s9():
    t8_rows = []
    for tag, tlbl in [('tau_1ps', '$\\tau=1$ ps'), ('tau_20ps', '$\\tau=20$ ps')]:
        s = J8[tag]['summary']
        for m, mlbl in [
            ('M0_constant_fixed_null', 'Constant null (fixed)'),
            ('M1_ridge_12_pure_pdb', 'Ridge (12 pure PDB features)'),
            ('M2_gbdt_pure_pdb', 'GBDT (12 pure PDB features)'),
            ('noise_floor_rep1', 'Replica 1 MD reference'),
        ]:
            d = s[m]
            sp_m = 'undefined' if d['mean_per_protein_spearman'] is None else f"{d['mean_per_protein_spearman']:+.4f}"
            sp_p = 'N/A' if d.get('pooled_spearman_r') is None else f"{d['pooled_spearman_r']:+.4f}"
            t8_rows.append(
                f"{tlbl} & {mlbl} & {d['mean_per_protein_oos_r2']:+.4f} & {sp_m} & {sp_p} \\\\"
            )
        if tag == 'tau_1ps':
            t8_rows.append(r'\midrule')

    method_names = {
        'cartesian_anm_displacement': 'Cartesian ANM',
        'apo_md_cartesian_pca': 'Apo MD Cartesian PCA',
        'sequence_strain_gradient': 'Sequence strain gradient',
        'contact_gated_toroidal_operator_static': 'Static toroidal prior',
        'apo_md_toroidal_operator': 'Apo MD toroidal operator',
    }
    t9a_rows = []
    for pk in ('adk', 'mbp'):
        h = J3['hinges'][pk]
        for m in h['eval_vs_crystallographic_strain']:
            xt = h['eval_vs_crystallographic_strain'][m]
            dy = h['eval_vs_dyndom'][m]
            t9a_rows.append(
                f"{pk.upper()} & {method_names.get(m, esc(m))} & "
                f"{xt['auroc']:.3f} [{xt['auroc_ci95'][0]:.3f}, {xt['auroc_ci95'][1]:.3f}] & "
                f"{xt['pr_auc']:.3f} & {xt['precision_at_15']:.2f} & "
                f"{dy['auroc']:.3f} [{dy['auroc_ci95'][0]:.3f}, {dy['auroc_ci95'][1]:.3f}] \\\\"
            )
        if pk == 'adk':
            t9a_rows.append(r'\midrule')

    hb = J62['hinge_paired_block_bootstrap']['systems']
    cmp_labels = {
        'apo_toroidal_minus_static_toroidal': 'Apo tor. $-$ Static tor.',
        'apo_toroidal_minus_cartesian_pca': r'Apo tor. $-$ Cart.\ PCA',
        'apo_toroidal_minus_anm': r'Apo tor. $-$ Cart.\ ANM',
        'apo_toroidal_minus_seq_strain_grad': r'Apo tor. $-$ Seq.\ strain',
    }
    t9b_rows = []
    for pk in ('adk', 'mbp'):
        for lbl, llbl in [('xtal_strain', 'Xtal strain'), ('dyndom', 'DynDom')]:
            bl = hb[pk]['by_label'][lbl]
            pd = bl['paired_delta_auroc']
            for ck, clbl in cmp_labels.items():
                e = pd[ck]
                lo, hi = e['ci95_block5']
                spz = 'Yes' if e['ci95_spans_zero'] else '\\textbf{No}'
                t9b_rows.append(
                    f"{pk.upper()} & {llbl} ($+{bl['n_positive']}/-{bl['n_negative']}$) & "
                    f"{clbl} & {e['delta_auroc']:+.4f} & [{lo:+.4f}, {hi:+.4f}] & {spz} & {fp(e['two_sided_boot_p'])} \\\\"
                )
        if pk == 'adk':
            t9b_rows.append(r'\midrule')

    distal_names = {'contact_gated': 'Contact-gated', 'banded': 'Seq.-banded', 'diagonal': 'Diagonal'}
    prot_names = {'ubiquitin': 'Ubiquitin', 'lysozyme': 'Lysozyme', 'dhfr': 'Apo DHFR'}
    t10_rows = []
    for pk in ('ubiquitin', 'lysozyme', 'dhfr'):
        for lk in ('5', '20', '50', '100'):
            ld = J3['distal_correlations'][pk]['per_lag_ps'][lk]
            cg = ld['models']['contact_gated']
            bd = ld['models']['banded']
            dg = ld['models']['diagonal']
            t10_rows.append(
                f"{prot_names[pk]} & {lk} & "
                f"{cg['spearman_r']:+.3f} [{cg['spearman_ci95'][0]:+.3f},{cg['spearman_ci95'][1]:+.3f}] & "
                f"{bd['spearman_r']:+.3f} & {dg['spearman_r']:+.3f} & "
                f"{cg['pearson_r']:+.3f}/{bd['pearson_r']:+.3f}/{dg['pearson_r']:+.3f} & "
                f"{cg['rmse']:.3f}/{bd['rmse']:.3f}/{dg['rmse']:.3f} & "
                f"{distal_names.get(ld['winner_spearman'], esc(ld['winner_spearman']))} \\\\"
            )
        if pk != 'dhfr':
            t10_rows.append(r'\midrule')

    dhfr_cg_rmse = J3['distal_correlations']['dhfr']['per_lag_ps']['5']['models']['contact_gated']['rmse']
    dhfr_dg_rmse = J3['distal_correlations']['dhfr']['per_lag_ps']['5']['models']['diagonal']['rmse']
    lys_cg_ps = [J3['distal_correlations']['lysozyme']['per_lag_ps'][lk]['models']['contact_gated']['pearson_r'] for lk in ('20', '50', '100')]
    lys_bd_ps = [J3['distal_correlations']['lysozyme']['per_lag_ps'][lk]['models']['banded']['pearson_r'] for lk in ('20', '50', '100')]

    return rf"""
\section{{Zero-Shot LOPO Transfer, Exploratory Apo Hinges, and Multi-Lag Distal Correlations}}
\label{{sec:S9}}

This section reports three stringent out-of-distribution and functional benchmarks, keeping exploratory and negative-control outcomes prominently visible alongside positive results.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S8}} Ten-fold uniform explicit-solvent Leave-One-Protein-Out (LOPO) backbone mobility transfer using strictly pure PDB structural features (zero protocol covariates; constant-null per-protein Spearman $r_s$ is mathematically undefined because every residue in a held-out protein receives an identical scalar prediction)}}
\begin{{tabular}}{{@{{}}l l c c c@{{}}}}
\toprule
Lag & Model & Mean Per-Protein OOS $R^2$ & Mean Per-Protein $r_s$ & Pooled $r_s$ \\
\midrule
{chr(10).join(t8_rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S9a}} Exploratory apo domain-closure hinge detection benchmark (\texttt{{AdK}} $n=212$, \texttt{{MBP}} $n=368$; $30{{,}}000$ explicit \texttt{{TIP3P-FB}} apo frames each; independent-residue 1,000-resample bootstrap 95\% CIs)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l l c c c c@{{}}}}
\toprule
Protein & Method & Xtal AUROC [95\% CI] & PR-AUC & P@15 & DynDom AUROC [95\% CI] \\
\midrule
{chr(10).join(t9a_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S9b}} Paired contiguous 5-residue moving-block bootstrap $\Delta\mathrm{{AUROC}} = \mathrm{{AUROC}}_{{\mathrm{{apo\ tor.}}}} - \mathrm{{AUROC}}_{{\mathrm{{base}}}}$ for Table~S9a (2,000 resamples; accounts for sequential clustering of hinge segments). Positive values favor the apo MD toroidal operator; ``Spans 0 = Yes'' denotes no statistically distinguishable difference at $\alpha = 0.05$.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l l l c c c c@{{}}}}
\toprule
Protein & Hinge Label (pos/neg) & Comparison & $\Delta\mathrm{{AUROC}}$ & Block-5 95\% CI & Spans 0? & Boot.\ $p$ \\
\midrule
{chr(10).join(t9b_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S10}} Multi-lag short-time apo distal correlation benchmark ($|i-j|\ge 10$, 1,000-resample bootstrap 95\% CIs; explicit \texttt{{TIP3P-FB}} water: \texttt{{Ubiquitin}} $3\times 20\text{{ ns}}$, \texttt{{Lysozyme}} and ligand-free apo \texttt{{DHFR 1RX2}} $3\times 10\text{{ ns}}$). \emph{{Method note:}} This secondary dynamical correlation table retains the earlier contact-gated symmetrized neighborhood-regression operator (\texttt{{v5\_03}}, $\lambda = 0.05$), distinct from the primary Theorem~S2 sparse DAG Cholesky estimator benchmarked in Tables~S5a--d. Pearson $r$ and RMSE columns list Contact-Gated / Seq.-Banded / Diagonal.}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l c c c c c c l@{{}}}}
\toprule
Protein & $\tau$ (ps) & Contact-Gated $r_s$ [95\% CI] & Banded $r_s$ & Diag.\ $r_s$ & Pearson $r$ (CG/Bd/Dg) & RMSE (CG/Bd/Dg) & $r_s$ Leader \\
\midrule
{chr(10).join(t10_rows)}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\insightbox{{Physical Insight (Tables S8--S10)}}{{These three tests demarcate clearly where compact local operators succeed and where they reach natural limits. On zero-shot mobility transfer (Table~S8), simple PDB-geometry models cleanly beat the constant null and approach the Replica~1 MD reference at both $\tau = 1\text{{ ps}}$ and $20\text{{ ps}}$. On apo hinge detection (Tables~S9a--b), although the apo MD toroidal operator shows competitive point-estimate AUROCs on \texttt{{AdK}} and \texttt{{MBP}}, contiguous 5-residue block bootstrapping reveals wide uncertainty intervals that frequently span zero---confirming that hinge detection on two proteins is \emph{{exploratory}}, not definitive proof of superiority over Cartesian PCA or ANM. Finally, Table~S10 exposes an essential finite-sample instability: in $3\times 10\text{{ ns}}$ enzyme trajectories, slow-mode amplification through $\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}}^{{-1}}$ inflates contact-gated distal RMSE on apo \texttt{{DHFR}} (${dhfr_cg_rmse:.3f}$ vs.\ ${dhfr_dg_rmse:.3f}$ diagonal) and lowers \texttt{{Lysozyme}} Pearson $r$ at $20\text{{--}}100\text{{ ps}}$ (${min(lys_cg_ps):.3f}\text{{--}}{max(lys_cg_ps):.3f}$ vs.\ ${min(lys_bd_ps):.3f}\text{{--}}{max(lys_bd_ps):.3f}$ sequence-banded).}}
"""


# ---------------------------------------------------------------------------
# SECTION S10: Auxiliary 1D Kinetics, Unified Hyperparameter Grids & Provenance Map
# ---------------------------------------------------------------------------
def build_s10():
    krows = []
    for k in ('chignolin', 'trpcage', 'bba', 'villin', 'wwdomain', 'gb1', 'ubiquitin'):
        kd = J2['kinetics_transition_audit'][k]
        ci = kd['pooled_mfpt_uf_poisson_ci95_ps']
        ci_s = '---' if ci is None else f'[{ci[0]:.1f}, {ci[1]:.1f}]'
        mf_s = '---' if kd['pooled_mfpt_uf_ps'] is None else f"{kd['pooled_mfpt_uf_ps']:.1f}"
        note = (
            'Near-native excursion'
            if k in ('villin', 'wwdomain')
            else ('No folding transition' if k in ('gb1', 'ubiquitin') else 'Two-state crossings')
        )
        krows.append(
            f"{SHORT[k]} & [{kd['q_unfold_core']:.3f}, {kd['q_fold_core']:.3f}] & "
            f"{kd['pooled_n_uf']} & {kd['pooled_n_fu']} & {mf_s} & {ci_s} & {note} \\\\"
        )

    g = J9['canonical_grids']
    vp = g['v5_sparse_precision']
    m5 = g['r40_M5_contact_gated']
    t12_tex = rf"""
\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S12}} Unified hyperparameter grids used across the exact Theorem~S2 sparse DAG Cholesky benchmark (\texttt{{v7\_01}}, block $\phi$-then-$\psi$ ordering), legacy ablation comparators, BMRB validation, and 13-protein multi-paradigm benchmarks (matching Table~2 of the main text; note that the auxiliary M5 contact-gated OU benchmark retains the earlier symmetrized neighborhood-regression operator, distinct from \texttt{{v7\_01}} DAG Cholesky)}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}l l@{{}}}}
\toprule
Model / Benchmark Parameter & Unified Value or Grid \\
\midrule
Theorem S2 DAG Cholesky (\texttt{{v7\_01}}, primary) & $r_c={J71['primary_contact_cutoff_nm']:.2f}$ nm ($|r_i-r_j|\ge 4$, band $w=2$), $\lambda=10^{{-4}}$, CSR factor $\mathbf{{L}}=\mathbf{{I}}-\mathbf{{B}}$, frozen train $\bm{{\mu}}$ \\
Sparse precision ablations (\texttt{{v7\_01}}) & \texttt{{DAG Contact}} ($\lambda=0.05$), legacy \texttt{{SymNbhd}} ($\lambda=0.05$); sensitivity $r_c \in {vp['sensitivity_nm']}$ nm \\
Graphical LASSO baseline & $\alpha={vp['graphical_lasso_alpha']}$, \texttt{{max\_iter=150}}; evaluated at $\tau=1$ ps Rep.\ 1+2$\to$3 only \\
Train / test split (primary benchmarks) & {esc(vp['train_split'])} $\to$ {esc(vp['test_split'])}; {J71['n_blocks']}-block boot ($B={J71['n_bootstrap']:,}$) \\
M1 Reversible VAMP-2 MSM grid & $k \in {g['msm_k_grid']}$, $\tau \in {g['msm_tau_grid_ps']}$ ps \\
M2 Reversible TICA Langevin grid & $\mathrm{{rank}} \in {g['tica_rank_grid']}$, $\tau \in {g['tica_tau_grid_ps']}$ ps \\
M3 1D Smoluchowski ($Q_{{\mathrm{{BHE}}}}$) grid & $M \in {g['smoluchowski_M_grid']}$, smooth $\in {g['smoluchowski_smooth_grid']}$, $\tau \in {g['smoluchowski_tau_grid_ps']}$ ps \\
M4 Unconstrained linear SDE grid & $B \in {g['unconstrained_sde_B_grid']}$, $\lambda \in {g['unconstrained_sde_lam_grid']}$ \\
M5 Contact-gated OU grid & $r_c={m5['r_c_nm']:.2f}$ nm, $\ell_{{\mathrm{{seq}}}} \in {m5['lseq_grid']}$, $\beta_{{\mathrm{{cont}}}} \in {m5['bcont_grid']}$, $\alpha_{{\mathrm{{eq}}}} \in {m5['aeq_grid']}$ \\
M6 Tuned ENM / BMRB GNM & Multi-paradigm: $r_c \in {g['r40_M6_enm_rc_nm_grid']}$ nm; BMRB GNM: fixed $r_c = {g['v5_07_bmrb_gnm_rc_nm']:.2f}$ nm \\
Reversible entropy production rate & $\dot{{S}}_{{\mathrm{{irr}}}} \equiv 0.000$ holds \emph{{by construction}} (Theorem~S3) \\
\bottomrule
\end{{tabular}}}}
\end{{table*}}
"""

    # Table S13: End-to-end provenance matrix including v6_01 AND v7_01 with real SHA-256 digests
    pm = list(J62['sampling_and_provenance']['provenance_map'])
    v61_entry = {
        'analysis_script': 'version6_revision/analysis/v6_01_matched_10ns_and_paired_ci.py',
        'script_sha256': sha256_file('version6_revision/analysis/v6_01_matched_10ns_and_paired_ci.py'),
        'output_json': 'version6_revision/results/v6_01_matched_10ns_and_paired_ci.json',
        'output_sha256': sha256_file('version6_revision/results/v6_01_matched_10ns_and_paired_ci.json'),
        'manuscript_targets': ['Table S4b', 'Table S4c', 'Fig. S7', 'Prop. S2b plug-in asym.'],
    }
    v71_entry = {
        'analysis_script': 'version7_revision/analysis/v7_01_true_dag_cholesky_benchmark.py',
        'script_sha256': sha256_file('version7_revision/analysis/v7_01_true_dag_cholesky_benchmark.py'),
        'output_json': 'version7_revision/results/v7_01_true_dag_cholesky_benchmark.json',
        'output_sha256': sha256_file('version7_revision/results/v7_01_true_dag_cholesky_benchmark.json'),
        'manuscript_targets': ['Theorem S2', 'Tables S5a--d', 'Table S5a-ablation', 'Table S12', 'Fig. S8', 'AST screen (12 scripts)'],
    }
    pm_full = pm[:-1] + [v61_entry, pm[-1], v71_entry]

    s13_rows = []
    for p in pm_full:
        sc_name = os.path.basename(p['analysis_script'])
        out_name = os.path.basename(p['output_json'])
        out_sha_raw = str(p['output_sha256'])
        if out_sha_raw.startswith('self') or len(out_sha_raw) < 10:
            out_sha_raw = sha256_file(p['output_json'])
        tgts_list = [
            'Fig. S5b' if (sc_name == 'v5_04_hmr_and_lag_benchmark.py' and t == 'Fig. S6') else t
            for t in p['manuscript_targets']
        ]
        if sc_name == 'v5_06_explicit_thermal_scaling.py' and 'Fig. S6' not in tgts_list:
            tgts_list.append('Fig. S6')
        if sc_name == 'v5_05_explicit_atlas_scaling_and_sparsity.py':
            tgts_list = [t for t in tgts_list if t != 'Table S5']
            if 'Table S4a' not in tgts_list:
                tgts_list.insert(0, 'Table S4a')
        tgts = ', '.join(tgts_list).replace('V6 revision sensitivity tables', 'Sensitivity tables, BMRB metadata')
        s13_rows.append(
            f"\\texttt{{{esc_wrap(sc_name)}}} & \\texttt{{{str(p['script_sha256'])[:10]}\\ldots}} & "
            f"\\texttt{{{esc_wrap(out_name)}}} & \\texttt{{{out_sha_raw[:10]}\\ldots}} & "
            f"{esc(tgts)} \\\\"
        )

    ast12 = J71['ast_screen_12_scripts']

    return rf"""
\section{{Auxiliary 1D Folding Kinetics, Unified Hyperparameter Grids, and End-to-End Provenance Map}}
\label{{sec:S10}}

\subsection{{Auxiliary 1D Folding Kinetics Audit}}
To keep equilibrium structural-operator claims cleanly separated from rare-event folding kinetics, Table~S11 documents the exact pooled $U \leftrightarrow F$ crossing counts and Poisson 95\% confidence intervals on the seven implicit-solvent $Q_{{\mathrm{{BHE}}}}$ ensembles. Only the three smallest implicit peptides (\texttt{{Chignolin}}, \texttt{{Trp-cage}}, \texttt{{BBA5}}) exhibit genuine two-state transitions; \texttt{{Villin HP35}} and \texttt{{WW-FiP35}} probe narrow near-native percentile excursions, and \texttt{{GB1}} and \texttt{{Ubiquitin}} remain fully folded throughout.

\begin{{table*}}[!htbp]
\centering\scriptsize
\caption*{{\textbf{{Table S11}} Exact pooled $U \leftrightarrow F$ crossing counts, core boundaries $[Q_U, Q_F]$, $\mathrm{{MFPT}}_{{U\to F}}$ (ps), and Poisson 95\% CIs across the seven implicit-solvent $Q_{{\mathrm{{BHE}}}}$ ensembles}}
\begin{{tabular}}{{@{{}}l c c c c c l@{{}}}}
\toprule
System & Core Bounds [$Q_U, Q_F$] & $N_{{U\to F}}$ & $N_{{F\to U}}$ & $\mathrm{{MFPT}}_{{U\to F}}$ (ps) & Poisson 95\% CI (ps) & Regime Note \\
\midrule
{chr(10).join(krows)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\subsection{{Unified Hyperparameter Grids}}
{t12_tex}

\subsection{{End-to-End Reproducible Provenance Map and Automated AST Screening}}
Every empirical table cell, confidence interval, and figure plotted in both the main article and this Electronic Supplementary Material is generated programmatically from SHA-256-verified JSON artifacts produced by deterministic Python analysis scripts. Table~S13 provides the complete end-to-end provenance matrix linking every script to its hashed output artifact and downstream manuscript/SI targets.

{{\scriptsize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{longtable}}{{@{{}}>{{\raggedright\arraybackslash}}p{{0.23\textwidth}} >{{\raggedright\arraybackslash}}p{{0.10\textwidth}} >{{\raggedright\arraybackslash}}p{{0.24\textwidth}} >{{\raggedright\arraybackslash}}p{{0.10\textwidth}} >{{\raggedright\arraybackslash}}p{{0.25\textwidth}}@{{}}}}
\caption*{{\textbf{{Table S13}} Complete end-to-end reproducible provenance matrix linking deterministic analysis scripts, SHA-256 digests, output JSON artifacts, and downstream manuscript/SI targets. Automated AST screening across all \textbf{{{ast12['n_scripts_scanned']}}} analysis scripts (\texttt{{v5\_01..v5\_09}}, \texttt{{v6\_01}}, \texttt{{v6\_02}}, \texttt{{v7\_01}}) checks for multi-element literal numeric arrays (length $\ge 4$) and flagged \textbf{{{ast12['n_flagged']}}} arrays; by design, this screening does not by itself rule out scalar constants or shorter literals.}} \\
\toprule
Analysis Script & Script SHA-256 & Output JSON Artifact & Output SHA-256 & Manuscript / SI Targets \\
\midrule
\endfirsthead
\multicolumn{{5}}{{l}}{{\textit{{Table S13 (continued)}}}} \\
\toprule
Analysis Script & Script SHA-256 & Output JSON Artifact & Output SHA-256 & Manuscript / SI Targets \\
\midrule
\endhead
\midrule
\multicolumn{{5}}{{r}}{{\textit{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(s13_rows)}
\end{{longtable}}
}}

\insightbox{{Data-Integrity \& Revision Trace Note}}{{During internal revision verification, earlier preliminary thermal-scaling summary exponents and friction-sweep prose (which originated from mixed implicit-solvent pilot outputs rather than explicit-water trajectories) were identified, traced back to their legacy summary scripts, and \textbf{{withdrawn completely}}. They were replaced by the SHA-256-verified explicit-water \texttt{{TIP3P-FB}} sweeps ($280\text{{--}}340\text{{ K}}$) and sensitivity analyses documented in Section~\ref{{sec:S7}} (Tables~S6a--b, Fig.~S6). Automated AST screening across all {ast12['n_scripts_scanned']} analysis scripts (\texttt{{v5\_01..v5\_09}}, \texttt{{v6\_01}}, \texttt{{v6\_02}}, \texttt{{v7\_01}}) checks for multi-element literal numeric arrays (length $\ge 4$) and flagged \textbf{{{ast12['n_flagged']}}} arrays; by design, this screening does not by itself rule out scalar constants or shorter literals. The \LaTeX\ generator for this Supplement extracts every tabulated empirical entry directly from the SHA-256-verified JSON artifacts listed in Table~S13.}}
"""


# ---------------------------------------------------------------------------
# Assemble full LaTeX document + automated self-audits
# ---------------------------------------------------------------------------
def build_document():
    uniq = J62['sampling_and_provenance']['reconciliation']['unique_dataset_totals']
    s1b_exec = J62['sampling_and_provenance']['reconciliation']['table_s1b_total_executed_during_revision']

    doc = rf"""\documentclass[9pt,letterpaper]{{article}}
\usepackage[top=17mm,bottom=17mm,left=15mm,right=15mm]{{geometry}}
\usepackage{{amsmath,amssymb,amsfonts,amsthm,bm}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage{{caption}}
\usepackage{{enumitem}}
\usepackage{{newtxtext,newtxmath}}
\usepackage{{xurl}}
\usepackage[colorlinks=true,linkcolor=navyblue,urlcolor=navyblue,citecolor=navyblue]{{hyperref}}

\definecolor{{navyblue}}{{HTML}}{{002F6C}}
\definecolor{{slategrey}}{{HTML}}{{4A5568}}
\definecolor{{insightbg}}{{HTML}}{{F3F6FA}}
\definecolor{{insightbar}}{{HTML}}{{1E4E79}}

\captionsetup{{font={{scriptsize}}, justification=justified, singlelinecheck=false}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{4pt}}
\renewcommand{{\baselinestretch}}{{1.12}}

\renewcommand{{\thesection}}{{S\arabic{{section}}}}
\renewcommand{{\thesubsection}}{{S\arabic{{section}}.\arabic{{subsection}}}}

\theoremstyle{{plain}}
\newtheorem*{{theorem}}{{Theorem}}
\newtheorem*{{proposition}}{{Proposition}}

\newcommand{{\insightbox}}[2]{{%
  \par\medskip\noindent
  \fcolorbox{{insightbar}}{{insightbg}}{{%
    \parbox{{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}}{{%
      \vspace{{2pt}}
      {{\sffamily\bfseries\fontsize{{8pt}}{{9.5pt}}\selectfont\textcolor{{insightbar}}{{#1}}}}\par\vspace{{1.5pt}}
      {{\fontsize{{8.2pt}}{{10pt}}\selectfont #2}}\vspace{{2pt}}
    }}%
  }}\par\medskip
}}

\begin{{document}}

% ============================ COVER PAGE ============================
\thispagestyle{{empty}}
\noindent\textcolor{{navyblue}}{{\rule{{\textwidth}}{{2.6pt}}}}\\[10pt]
{{\sffamily\bfseries\fontsize{{10.5pt}}{{12.5pt}}\selectfont\textcolor{{navyblue}}{{ELECTRONIC SUPPLEMENTARY MATERIAL --- JOURNAL OF MOLECULAR MODELING}}}}\\[14pt]
{{\sffamily\bfseries\fontsize{{18pt}}{{21.5pt}}\selectfont\textcolor{{navyblue}}{{Scalable Contact-Gated Stochastic Operators for \mbox{{Macromolecular}} Backbone Dynamics in Explicit Solvent}}}}\\[10pt]
{{\fontsize{{10.5pt}}{{13pt}}\selectfont Mehardeep Singh$^{{\mathrm{{a,*}}}}$ and Gurarpit Singh$^{{\mathrm{{b}}}}$}}\\[4pt]
{{\fontsize{{9pt}}{{11pt}}\selectfont\textcolor{{slategrey}}{{$^{{\mathrm{{a}}}}$Sri Chaitanya Educational Institutions, Chandigarh, India \quad $\cdot$ \quad $^{{\mathrm{{b}}}}$Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India\\
Correspondence: \texttt{{mehardeep.sim@gmail.com}} \quad $\cdot$ \quad Submission ID: \texttt{{e7854994-cf82-45b3-8e51-e9bd5fa6b0fb}}}}}}\\[10pt]
\noindent\textcolor{{navyblue}}{{\rule{{\textwidth}}{{1.0pt}}}}\\[14pt]

\begin{{minipage}}{{\textwidth}}
\fcolorbox{{insightbar}}{{insightbg}}{{%
\parbox{{\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax}}{{
\vspace{{4pt}}
{{\sffamily\bfseries\fontsize{{9.5pt}}{{11pt}}\selectfont\textcolor{{navyblue}}{{About This Extended Electronic Supplementary Material}}}}\\[3pt]
{{\fontsize{{8.7pt}}{{11pt}}\selectfont
This Electronic Supplementary Material provides the complete computational protocols, mathematical proofs, validity limits, exact zero-dense-allocation sparse DAG Cholesky precision benchmarks (Theorem~S2, \texttt{{v7\_01}}), convergence diagnostics, sensitivity analyses, experimental NMR metadata, negative controls, and SHA-256 provenance registry accompanying the manuscript. Every numerical cell in Tables~S1a--S13 is extracted programmatically from verified analysis JSON artifacts without manual transcription. Total unique dataset sampling spans \textbf{{{uniq['grand_total_unique_ns']:,.1f}~ns ({uniq['grand_total_unique_us']:.3f}~$\mu$s)}}, partitioned cleanly into \textbf{{{uniq['unique_explicit_tip3pfb_ns']:.1f}~ns}} of explicit \texttt{{TIP3P-FB}} PME simulations and \textbf{{{uniq['unique_implicit_gbn2_obc2_ns']:.1f}~ns}} of implicit-solvent (\texttt{{GBn2}}/\texttt{{OBC2}}) controls, while {s1b_exec['total_ns']:.1f}~ns ({s1b_exec['total_frames']:,}~frames) of newly executed revision compute are reconciled explicitly against exact-seed recoveries (Table~S1c).
}}
\vspace{{4pt}}
}}}}
\end{{minipage}}\\[14pt]

{{\sffamily\bfseries\fontsize{{9.5pt}}{{11pt}}\selectfont\textcolor{{navyblue}}{{Notation and Abbreviations}}}}\\[4pt]
{{\scriptsize
\begin{{tabular}}{{@{{}}p{{0.24\textwidth}} p{{0.72\textwidth}}@{{}}}}
\toprule
Symbol / Term & Definition \\
\midrule
$d$ & Number of backbone torsion coordinates ($\phi, \psi$ pairs; $d = 2N_{{\mathrm{{res}}}}$ for capped peptides excluding caps, $2(N_{{\mathrm{{res}}}} - 1)$ for uncapped chains) \\
$\bm{{\theta}}(t) \in \mathbb{{S}}^{{d}}$ & Circular backbone torsion vector unwrapped via maximal-gap dPCA+ (Theorem~S1) \\
$\bm{{\Sigma}},\; \bm{{\Omega}} = \bm{{\Sigma}}^{{-1}}$ & Equilibrium covariance and precision (inverse covariance) matrices of backbone fluctuations \\
$\hat{{\bm{{\Omega}}}}_{{\mathcal{{G}}}} = \mathbf{{L}}^\top \mathbf{{D}}_\varepsilon^{{-1}} \mathbf{{L}}$ & Exact sparse directed acyclic contact-graph Cholesky precision estimator (CSR factor $\mathbf{{L}}=\mathbf{{I}}-\mathbf{{B}}$, Theorem~S2) \\
$\hat{{\mathbf{{D}}}}(\tau),\; \bar{{D}}(\tau)$ & Finite-lag apparent diffusion tensor $\operatorname{{Cov}}[\Delta\bm{{\theta}}(\tau)]/(2\tau)$ and its trace average ($\mathrm{{rad}}^2/\mathrm{{ps}}$) \\
$r_{{90}}^{{\mathrm{{cont}}}},\; \mathrm{{PR}}(d),\; r_{{90}}^D$ & Continuous 90\% variance rank, participation ratio $(\sum\lambda_k)^2/\sum\lambda_k^2$, and 90\% mobility rank \\
$\mathrm{{RMSIP}}_K$ & Root mean square inner product over the top $K$ slow PCA eigenvectors between two replicas \\
$Q_{{\mathrm{{BHE}}}}(t)$ & Best--Hummer--Eaton smooth native contact fraction ($Q_{{\mathrm{{BHE}}}} \ge 0.7$ defines folded core) \\
$S^2,\; v_i$ & Lipari--Szabo $^{{15}}$N amide order parameter and flanking $2\times 2$ crankshaft variance proxy (Proposition~S4) \\
HMR & Hydrogen mass repartitioning ($1.5\text{{ amu}}$ H masses paired with $4.0\text{{ fs}}$ integration timestep) \\
LORO / LOPO & Leave-One-Replica-Out (cross-validation) / Leave-One-Protein-Out (zero-shot transfer) \\
FDT & Fluctuation--dissipation theorem ($\mathbf{{A}}\bm{{\Sigma}} = \bm{{\Sigma}}\mathbf{{A}}^\top = -\mathbf{{D}}$ for reversible OU dynamics) \\
$\mathrm{{LL}}/d$ & Held-out Gaussian log-likelihood per coordinate (in nats; higher is better) \\
\bottomrule
\end{{tabular}}}}\\[12pt]

\setcounter{{tocdepth}}{{1}}
{{\renewcommand{{\baselinestretch}}{{0.98}}\selectfont
\small
\makeatletter
\renewcommand{{\l@section}}[2]{{\ifnum \c@tocdepth >\z@ \addpenalty\@secpenalty \addvspace{{0.35em \@plus\p@}} \setlength\@tempdima{{2.3em}} \begingroup \parindent \z@ \rightskip \@pnumwidth \parfillskip -\@pnumwidth \leavevmode \bfseries \advance\leftskip\@tempdima \hskip -\leftskip #1\nobreak\hfil \nobreak\hb@xt@\@pnumwidth{{\hss #2}}\par \endgroup \fi}}
\makeatother
\tableofcontents}}

\clearpage

{build_s1()}
\clearpage
{build_s2()}
\clearpage
{build_s3()}
\clearpage
{build_s4()}
\clearpage
{build_s5()}
\clearpage
{build_s6()}
\clearpage
{build_s7()}
\clearpage
{build_s8()}
\clearpage
{build_s9()}
\clearpage
{build_s10()}

\section*{{Supporting References}}
\addcontentsline{{toc}}{{section}}{{Supporting References}}
{{\fontsize{{8pt}}{{10pt}}\selectfont\normalfont\upshape
\begin{{enumerate}}[leftmargin=1.8em,itemsep=3pt]
\item Amadei A, Ceruso MA, Di Nola A (1999) On the convergence of the conformational coordinates basis set obtained by the essential dynamics analysis of proteins' molecular dynamics simulations. \emph{{Proteins}} 36:419--424. \url{{https://doi.org/10.1002/(sici)1097-0134(19990901)36:4<419::aid-prot5>3.0.co;2-u}}
\item Best RB, Hummer G, Eaton WA (2013) Native contacts determine protein folding mechanisms in atomistic simulations. \emph{{Proc Natl Acad Sci USA}} 110:17874--17879. \url{{https://doi.org/10.1073/pnas.1311599110}}
\item Caro JA, Harpole KW, Kasinath V, Lim J, Granja J, Valentine KG, Sharp KA, Wand AJ (2017) Entropy in molecular recognition by proteins. \emph{{Proc Natl Acad Sci USA}} 114:6563--6568. \url{{https://doi.org/10.1073/pnas.1621154114}}
\item Friedman J, Hastie T, Tibshirani R (2008) Sparse inverse covariance estimation with the graphical lasso. \emph{{Biostatistics}} 9:432--441. \url{{https://doi.org/10.1093/biostatistics/kxm045}}
\item Fu Y, Kasinath V, Moorman VR, Nucci NV, Hilser VJ, Wand AJ (2012) Coupled motion in proteins revealed by pressure perturbation. \emph{{J Am Chem Soc}} 134:8543--8550. \url{{https://doi.org/10.1021/ja3004655}}
\item Gardiner C (2009) \emph{{Stochastic Methods: A Handbook for the Natural and Social Sciences}}, 4th edn. Springer, Berlin.
\item Hopkins CW, Le Grand S, Walker RC, Roitberg AE (2015) Long-time-step molecular dynamics through hydrogen mass repartitioning. \emph{{J Chem Theory Comput}} 11:1864--1874. \url{{https://doi.org/10.1021/ct5010406}}
\item Ledoit O, Wolf M (2004) A well-conditioned estimator for large-dimensional covariance matrices. \emph{{J Multivar Anal}} 88:365--411. \url{{https://doi.org/10.1016/S0047-259X(03)00096-4}}
\item Leimkuhler B, Matthews C (2013) Rational construction of stochastic numerical methods for molecular sampling. \emph{{Appl Math Res Express}} 2013:34--56. \url{{https://doi.org/10.1093/amrx/abs010}}
\item Lindorff-Larsen K, Piana S, Palmo K, Maragakis P, Klepeis JL, Dror RO, Shaw DE (2010) Improved side-chain torsion potentials for the Amber ff99SB protein force field. \emph{{Proteins}} 78:1950--1958. \url{{https://doi.org/10.1002/prot.22711}}
\item Lipari G, Szabo A (1982) Model-free approach to the interpretation of nuclear magnetic resonance relaxation in macromolecules. 1. Theory and range of validity. \emph{{J Am Chem Soc}} 104:4546--4559. \url{{https://doi.org/10.1021/ja00381a009}}
\item Moorman VR, Valentine KG, Wand AJ (2012) The dynamical response of hen egg white lysozyme to the binding of a carbohydrate ligand. \emph{{Protein Sci}} 21:1066--1073. \url{{https://doi.org/10.1002/pro.2092}}
\item Risken H (1996) \emph{{The Fokker--Planck Equation: Methods of Solution and Applications}}, 2nd edn. Springer, Berlin.
\item Sittel F, Filk T, Stock G (2017) Principal component analysis on a torus: theory and application to protein dynamics. \emph{{J Chem Phys}} 147:244101. \url{{https://doi.org/10.1063/1.4998259}}
\item Tjandra N, Feller SE, Pastor RW, Bax A (1995) Rotational diffusion anisotropy of human ubiquitin from $^{{15}}$N NMR relaxation. \emph{{J Am Chem Soc}} 117:12562--12566. \url{{https://doi.org/10.1021/ja00155a020}}
\item Wang LP, Martinez TJ, Pande VS (2014) Building force fields: an automatic, systematic, and reproducible approach. \emph{{J Phys Chem Lett}} 5:1885--1891. \url{{https://doi.org/10.1021/jz500737m}}
\end{{enumerate}}}}

\end{{document}}
"""
    return doc


def audit_banned_strings(tex_str):
    banned_patterns = [
        (r'\bV4\b', 'V4'),
        (r'\bV5\b', 'V5'),
        (r'\bTier\s*A\b', 'Tier A'),
        (r'\br40\b', 'r40'),
        (r'\bbatch[1-4]\b', 'batch1..4'),
        (r'implicit\\_obc2\\_v3|implicit_obc2_v3', 'implicit_obc2_v3'),
        (r'\bverbatim\b', 'verbatim'),
        (r'\bcandid\b', 'candid'),
        (r'\bhonest\b', 'honest'),
        (r'noise\s+floor', 'noise floor'),
        (r'archival/recovered', 'archival/recovered'),
        (r'properly\s+recorded', 'properly recorded'),
        (r'canonical\s+synchronized', 'canonical synchronized'),
        (r'empirical\s+MD\s+ceiling', 'empirical MD ceiling'),
        (r'Rep\.?\s*1\s+MD\s+ceiling', 'Rep 1 MD ceiling'),
        (r'convergence\s+audit', 'convergence audit'),
        (r'\bff14SB\b', 'ff14SB'),
        (r'\bGB3\b', 'GB3'),
        (r'\bDhfr\b', 'Dhfr'),
    ]
    hits = []
    for pat, label in banned_patterns:
        for m in re.finditer(pat, tex_str):
            s = max(0, m.start() - 35)
            e = min(len(tex_str), m.end() + 35)
            hits.append((label, tex_str[s:e].replace('\n', ' ')))
    return hits


def audit_latex_balance(tex_str):
    """Check balanced unescaped braces and \\begin{env}/\\end{env} pairs."""
    issues = []
    # 1. Brace balance (ignoring escaped \{ and \})
    depth = 0
    min_depth = 0
    i = 0
    n = len(tex_str)
    while i < n:
        ch = tex_str[i]
        if ch == '\\' and i + 1 < n and tex_str[i + 1] in ('{', '}', '\\', '%'):
            i += 2
            continue
        if ch == '%':
            nl = tex_str.find('\n', i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth < min_depth:
                min_depth = depth
        i += 1
    if depth != 0 or min_depth < 0:
        issues.append(f'Brace imbalance: final_depth={depth}, min_depth={min_depth}')

    # 2. Environment stack balance (skip comments)
    no_comments = '\n'.join(
        re.sub(r'(?<!\\)%.*$', '', line) for line in tex_str.splitlines()
    )
    stack = []
    for m in re.finditer(r'\\(begin|end)\{([^}]+)\}', no_comments):
        kind, env = m.group(1), m.group(2)
        if kind == 'begin':
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                issues.append(f'Env mismatch: saw \\end{{{env}}}, stack top={stack[-1] if stack else None}')
            else:
                stack.pop()
    if stack:
        issues.append(f'Unclosed environments: {stack}')

    # 3. Check unresolved ?? literals
    if '??' in no_comments:
        issues.append('Found literal "??" in LaTeX source')
    return issues


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tex = build_document()
    hits = audit_banned_strings(tex)
    bal_issues = audit_latex_balance(tex)
    with open(OUT_TEX, 'w', encoding='utf-8') as fh:
        fh.write(tex)

    print(f"Wrote extended SI Appendix -> {OUT_TEX}")
    print(f"Size: {len(tex):,} bytes | Lines: {tex.count(chr(10)) + 1:,}")
    print(f"Sections: {len(re.findall(r'^\\section\{', tex, re.M))} numbered + Supporting References")
    print(f"Tables: {len(re.findall(r'\\textbf\{Table S', tex))} captions")
    print(f"Figures: {len(re.findall(r'\\includegraphics', tex))} embedded (FigS1..FigS8)")
    if hits:
        print(f"Banned-string audit: FAIL ({len(hits)} hits)")
        for lbl, ctx in hits:
            print(f"  [{lbl}] ...{ctx}...")
    else:
        print("Banned-string audit: PASS (0 hits)")
    if bal_issues:
        print(f"LaTeX balance audit: FAIL ({len(bal_issues)} issues)")
        for iss in bal_issues:
            print(f"  - {iss}")
    else:
        print("LaTeX balance audit: PASS (braces=0, envs balanced, zero '??')")


if __name__ == '__main__':
    main()
