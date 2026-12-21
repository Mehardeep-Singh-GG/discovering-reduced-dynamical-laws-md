#!/usr/bin/env python3
"""
version7_revision/figures/build_v7_figures.py
=============================================
Generates ALL V7 Journal of Molecular Modeling (Springer Nature) main figures
(Fig1-Fig8 in .pdf, .eps, 600-DPI .png) and supplementary figures (FigS1-FigS8
in .pdf) directly into manuscripts/JMM_REVISION_V7/, plus 150-DPI QA PNGs for
Fig3, Fig4, Fig8, and FigS8 into version7_revision/qa/.

Zero hardcoded empirical numbers — every updated metric is read programmatically
from version7_revision/results/v7_01_true_dag_cholesky_benchmark.json, with
unchanged panels read from version5_revision/results/*.json and
version4_godtier/results/r40_fair_sota_benchmark_v4.json.

Never modifies version4_godtier/, manuscripts/JMM_REVISION/,
manuscripts/JMM_REVISION_V5/, manuscripts/JMM_REVISION_V6/, or Google Drive.

JMM artwork standards:
  - Embedded TrueType Arial/Helvetica sans-serif (pdf/ps fonttype = 42)
  - Bold lowercase panel labels (a, b, c, d)
  - Colorblind-safe publication palette on pure white backgrounds
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V4_RES = os.path.join(ROOT, 'version4_godtier', 'results')
V5_RES = os.path.join(ROOT, 'version5_revision', 'results')
V7_RES = os.path.join(ROOT, 'version7_revision', 'results')
V6_FIG_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V6')
OUT_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V7')
QA_DIR = os.path.join(ROOT, 'version7_revision', 'qa')

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

# Publication rcParams (Arial / Helvetica sans-serif, TrueType embedding)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.8,
    'axes.labelsize': 8.2,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7.4,
    'ytick.labelsize': 7.4,
    'legend.fontsize': 7.0,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'mathtext.default': 'regular',
})

# Palette (matches V5/V6 exactly)
NAVY = '#002F6C'
SKY = '#3B82F6'
CRIMSON = '#C53030'
CORAL = '#F87171'
TEAL = '#0D9488'
AMBER = '#D97706'
SLATE = '#475569'
GRAY = '#64748B'
LIGHT = '#94A3B8'
PURPLE = '#6D28D9'
GREEN = '#15803D'

PROTEINS_EXPLICIT_10 = [
    'chignolin', 'trpcage', 'bba', 'villin', 'gb1',
    'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp',
]

SHORT_NAME = {
    'ala1': 'Ala1', 'ala2': 'Ala2', 'chignolin': 'Chig.', 'trpcage': 'Trp-cage',
    'bba': 'BBA5', 'villin': 'Villin', 'wwdomain': 'WW-FiP35', 'gb1': 'GB1',
    'bpti': 'BPTI', 'ubiquitin': 'Ubq', 'barnase': 'Barnase', 'lysozyme': 'Lysoz.',
    'dhfr': 'DHFR', 'adk': 'AdK', 'mbp': 'MBP',
}

# Load verified JSON outputs
J2 = json.load(open(os.path.join(V5_RES, 'v5_02_lag_and_kinetics_audit.json')))
J4 = json.load(open(os.path.join(V5_RES, 'v5_04_hmr_and_lag_benchmark.json')))
J5 = json.load(open(os.path.join(V5_RES, 'v5_05_explicit_atlas_scaling_and_sparsity.json')))
R40 = json.load(open(os.path.join(V4_RES, 'r40_fair_sota_benchmark_v4.json')))
V7 = json.load(open(os.path.join(V7_RES, 'v7_01_true_dag_cholesky_benchmark.json')))


def panel_label(ax, label, x=-0.13, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5, fontweight='bold',
            va='bottom', ha='left', color='#0F172A')


def save_main(fig, name, save_qa=True):
    for ext in ('pdf', 'eps'):
        fig.savefig(os.path.join(OUT_DIR, f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.06)
    fig.savefig(os.path.join(OUT_DIR, f'{name}.png'), dpi=600, bbox_inches='tight', pad_inches=0.06)
    if save_qa:
        fig.savefig(os.path.join(QA_DIR, f'{name}_qa.png'), dpi=150, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved {name}.{{pdf,eps,png}}" + (f" + qa/{name}_qa.png" if save_qa else ""), flush=True)


def save_si(fig, name, save_qa=True):
    fig.savefig(os.path.join(OUT_DIR, f'{name}.pdf'), bbox_inches='tight', pad_inches=0.06)
    if save_qa:
        fig.savefig(os.path.join(QA_DIR, f'{name}_qa.png'), dpi=150, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved {name}.pdf" + (f" + qa/{name}_qa.png" if save_qa else ""), flush=True)


def copy_unchanged_v6_figures():
    """Copy spotless unchanged V6 figures into JMM_REVISION_V7/ without modifying V6."""
    main_copy = ['Fig1', 'Fig2', 'Fig5', 'Fig6', 'Fig7']
    si_copy = ['FigS1', 'FigS2', 'FigS3', 'FigS4', 'FigS5', 'FigS6', 'FigS7']
    for name in main_copy:
        for ext in ('pdf', 'eps', 'png'):
            src = os.path.join(V6_FIG_DIR, f'{name}.{ext}')
            dst = os.path.join(OUT_DIR, f'{name}.{ext}')
            shutil.copy2(src, dst)
        print(f"  Copied {name}.{{pdf,eps,png}} from JMM_REVISION_V6", flush=True)
    for name in si_copy:
        src = os.path.join(V6_FIG_DIR, f'{name}.pdf')
        dst = os.path.join(OUT_DIR, f'{name}.pdf')
        shutil.copy2(src, dst)
        print(f"  Copied {name}.pdf from JMM_REVISION_V6", flush=True)


def build_fig3():
    """Fig 3: Crankshaft parity, contact enrichment, TRUE sparse DAG Cholesky LL/d, tracemalloc RAM/stored/runtime."""
    pkeys = PROTEINS_EXPLICIT_10
    p10 = V7['primary_10_proteins_lag1ps']
    loro = V7['loro_3fold_cv_6_proteins']
    ds = np.array([p10[k]['d'] for k in pkeys], dtype=float)
    crank = np.array([J5['uniform_explicit_11'][k]['crankshaft_mean_R'] for k in pkeys])
    x = np.arange(len(pkeys))

    fig = plt.figure(figsize=(10.55, 6.25))
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.28)

    # Panel a: Crankshaft R(psi_i, phi_{i+1}) — identical to V5/V6
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(x, crank, color=NAVY, width=0.68)
    cm = float(np.mean(crank))
    csd = float(np.std(crank, ddof=1))
    ax.axhline(cm, color=CRIMSON, ls='--', lw=1.2, label=f'Mean = {cm:.3f} ± {csd:.3f}')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[k] for k in pkeys], rotation=28, ha='right')
    ax.set_ylim(-0.80, -0.45)
    ax.set_ylabel(r'Crankshaft $\bar{R}(\Delta\psi_i, \Delta\phi_{i+1})$')
    ax.legend(loc='lower left', frameon=False, fontsize=7.0)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'a')

    # Panel b: Contact enrichment across r_c = {0.65, 0.75, 0.85} nm — identical to V5/V6
    ax = fig.add_subplot(gs[0, 1])
    w = 0.26
    for j, (rc, col) in enumerate([('0.65', NAVY), ('0.75', TEAL), ('0.85', AMBER)]):
        vals = [J5['contact_cutoff_sensitivity'][k][rc] for k in pkeys]
        ax.bar(x + (j - 1) * w, vals, w, color=col, label=f'$r_c$ = {rc} nm')
    ax.axhline(1.0, color=SLATE, ls=':', lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[k] for k in pkeys], rotation=28, ha='right')
    ax.set_ylabel(r'Non-local contact enrichment ($|i-j|\geq 4$)')
    ax.set_ylim(0, 9.0)
    ax.legend(loc='upper right', frameon=False, fontsize=6.7, ncol=3)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'b')

    # Panel c: TRUE Sparse DAG Cholesky held-out Rep. 3 Gaussian LL/d (frozen training mean)
    ax = fig.add_subplot(gs[1, 0])
    # Verify dynamically that DHFR, AdK, MBP win 20/20 blocks and 3/3 folds vs Band, Dense, LW
    big3 = ('dhfr', 'adk', 'mbp')
    min_blk = min(
        p10[k]['paired_20block_bootstrap'][cmp_k]['blocks_cg_wins']
        for k in big3
        for cmp_k in ('dag_contact_1e4_minus_dag_band_1e4',
                      'dag_contact_1e4_minus_dense_1e4',
                      'dag_contact_1e4_minus_ledoit_wolf')
    )
    min_fld = min(
        loro[k]['paired_comparisons'][cmp_k]['folds_cg_wins']
        for k in big3
        for cmp_k in ('dag_contact_1e4_minus_dag_band_1e4',
                      'dag_contact_1e4_minus_dense_1e4',
                      'dag_contact_1e4_minus_ledoit_wolf')
    )
    ax.axvspan(286, 860, color='#F1F4F8', zorder=0)
    ax.axvline(286, color=NAVY, ls=':', lw=0.8, alpha=1.0, zorder=1)

    methods = [
        ('dag_contact_1e4', r'DAG Contact ($\lambda=10^{-4}$)', NAVY, 'o', '-', 1.75, 4.6, 6),
        ('dag_band_1e4', r'DAG Band ($\lambda=10^{-4}$)', TEAL, 's', '--', 1.35, 3.9, 5),
        ('dense_1e4', r'Dense ($\lambda=10^{-4}$)', GRAY, 'x', ':', 1.30, 4.6, 4),
        ('ledoit_wolf', 'Ledoit–Wolf', AMBER, '^', '-.', 1.35, 4.2, 4),
        ('graphical_lasso', r'Graphical LASSO ($d\geq 38$)', PURPLE, 'D', ':', 1.25, 3.8, 3),
    ]
    for m, lbl, col, mk, ls, lw, ms, zo in methods:
        xs_m, ys_m = [], []
        for k in pkeys:
            md_d = p10[k]['estimators'].get(m, {})
            val = md_d.get('ll_per_d_frozen_train_mean')
            if val is not None:
                xs_m.append(p10[k]['d'])
                ys_m.append(val)
        ax.plot(xs_m, ys_m, ls=ls, marker=mk, markersize=ms, color=col, lw=lw, label=lbl, zorder=zo)

    # Subtle crossover callout placed cleanly above DHFR/AdK/MBP
    ax.annotate(
        f'DAG wins DHFR, AdK, MBP\n({min_blk}/20 blocks, {min_fld}/3 folds)',
        xy=(426, p10['adk']['estimators']['dag_contact_1e4']['ll_per_d_frozen_train_mean']),
        xytext=(485, 0.354),
        fontsize=6.0, fontweight='bold', color=NAVY, ha='center', va='center',
        arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.75, shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle='round,pad=0.26', facecolor='#F8FAFC', edgecolor='#94A3B8', lw=0.6),
        zorder=7,
    )

    ax.set_xscale('log')
    ax.set_xlim(15, 860)
    ax.set_ylim(0.105, 0.376)
    ax.set_xticks([18, 38, 64, 110, 150, 256, 426, 738])
    ax.set_xticklabels(['18', '38', '64', '110', '150', '256', '426', '738'], fontsize=6.9)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlabel('Backbone dihedral dimension $d$')
    ax.set_ylabel('Held-out Rep. 3 Gaussian LL / $d$ (nats)')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#E2E8F0',
              fontsize=6.05, framealpha=1.0, handlelength=2.3)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'c')

    # Panel d: REAL tracemalloc peak traced heap (KiB) + stored CSR factor (KiB) + wall-clock runtime (s)
    ax = fig.add_subplot(gs[1, 1])
    dag_peak = np.array([p10[k]['estimators']['dag_contact_1e4']['peak_ram_kb'] for k in pkeys])
    dense_peak = np.array([p10[k]['estimators']['dense_1e4']['peak_ram_kb'] for k in pkeys])
    lw_peak = np.array([p10[k]['estimators']['ledoit_wolf']['peak_ram_kb'] for k in pkeys])
    dag_stored = np.array([p10[k]['estimators']['dag_contact_1e4']['stored_model_kb'] for k in pkeys])

    dag_t = np.array([p10[k]['estimators']['dag_contact_1e4']['fit_time_s'] for k in pkeys])
    dense_t = np.array([p10[k]['estimators']['dense_1e4']['fit_time_s'] for k in pkeys])
    gl_xs, gl_t = [], []
    for k in pkeys:
        md_d = p10[k]['estimators'].get('graphical_lasso', {})
        if md_d.get('fit_time_s') is not None:
            gl_xs.append(p10[k]['d'])
            gl_t.append(md_d['fit_time_s'])

    l_lw, = ax.plot(ds, lw_peak, '-.^', markersize=3.8, color=AMBER, lw=1.45,
                    label='LW peak heap (KiB)', zorder=4)
    l_dp, = ax.plot(ds, dense_peak, '--s', markersize=3.6, color=GRAY, lw=1.35,
                    label='Dense peak heap (KiB)', zorder=4)
    l_cp, = ax.plot(ds, dag_peak, '-o', markersize=4.3, color=NAVY, lw=1.8,
                    label='DAG peak heap (KiB)', zorder=6)
    l_cs, = ax.plot(ds, dag_stored, ':v', markersize=3.9, color=NAVY, mfc='white', mec=NAVY,
                    mew=1.0, lw=1.35, label='DAG stored CSR (KiB)', zorder=5)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(15, 860)
    ax.set_ylim(0.8, 3.8e5)
    ax.set_xticks([18, 38, 64, 110, 150, 256, 426, 738])
    ax.set_xticklabels(['18', '38', '64', '110', '150', '256', '426', '738'], fontsize=6.9)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlabel('Backbone dihedral dimension $d$')
    ax.set_ylabel('Peak traced heap & stored factor (KiB)', color=NAVY)
    ax.tick_params(axis='y', colors=NAVY)

    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_color(CRIMSON)
    ax2.spines['right'].set_linewidth(0.8)
    l_gl, = ax2.plot(gl_xs, gl_t, ':D', markersize=3.7, color=PURPLE, lw=1.35,
                     label='GL runtime (s)', zorder=5)
    l_ct, = ax2.plot(ds, dag_t, '-s', markersize=3.6, color=CRIMSON, lw=1.4,
                     label='DAG runtime (s)', zorder=5)
    l_dt, = ax2.plot(ds, dense_t, '--+', markersize=4.6, color=TEAL, lw=1.25,
                     label='Dense runtime (s)', zorder=4)
    ax2.set_yscale('log')
    ax2.set_ylim(1.2e-4, 1.8e3)
    ax2.set_ylabel('Wall-clock runtime (s)', color=CRIMSON)
    ax2.tick_params(axis='y', colors=CRIMSON)

    # Dynamic MBP efficiency callout box
    er = p10['mbp']['efficiency_ratios']
    mbp_d = p10['mbp']['d']
    ax.text(
        0.025, 0.965,
        f"MBP ($d={mbp_d}$):\n"
        f"{er['peak_ram_ratio_dense_over_dag']:.1f}× lower peak heap vs Dense\n"
        f"{er['peak_ram_ratio_lw_over_dag']:.1f}× lower vs LW | {er['stored_ratio_dense_over_dag']:.1f}× smaller CSR\n"
        f"{er['runtime_ratio_gl_over_dag']:.1f}× faster vs GL",
        transform=ax.transAxes, fontsize=5.65, va='top', ha='left', color='#0F172A',
        bbox=dict(boxstyle='round,pad=0.26', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.6),
        zorder=8,
    )

    lines = [l_cp, l_dp, l_lw, l_cs, l_ct, l_gl, l_dt]
    ax.legend(lines, [l.get_label() for l in lines],
              loc='upper center', bbox_to_anchor=(0.50, -0.22),
              ncol=4, frameon=True, facecolor='white', edgecolor='#E2E8F0',
              fontsize=5.6, columnspacing=0.95, handlelength=1.9)
    ax.grid(True, which='major', alpha=0.20, lw=0.5)
    panel_label(ax, 'd')

    save_main(fig, 'Fig3', save_qa=True)


def build_fig4():
    """Fig 4: HMR control ratio, pure explicit D(tau) decay, and TRUE DAG multi-lag LL/d across 8 proteins."""
    fig = plt.figure(figsize=(10.55, 3.45))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.02, 1.24], wspace=0.31)

    # Panel a: HMR / No-HMR ratio with 95% CIs — identical to V5/V6
    ax = fig.add_subplot(gs[0])
    for k, col, mk, lbl in [('chignolin', NAVY, 'o', 'Chignolin (10 ns)'), ('gb1', CRIMSON, 's', 'GB1 (10 ns)')]:
        rows = J4['hmr_controls'][k]['lag_comparison']
        ts = np.array([r['tau_ps'] for r in rows])
        rat = np.array([r['ratio_hmr_over_nohmr'] for r in rows])
        lo = np.array([r['ratio_ci95'][0] for r in rows])
        hi = np.array([r['ratio_ci95'][1] for r in rows])
        ax.errorbar(ts, rat, yerr=[rat - lo, hi - rat], fmt=f'{mk}-', color=col, lw=1.2,
                    markersize=4.0, capsize=2.0, elinewidth=0.8, label=lbl)
    ax.axhline(1.0, ls='--', color=SLATE, lw=0.9)
    ax.axhspan(0.95, 1.05, color='#E9F6F4', zorder=0, label='±5% band')
    ax.set_xscale('log')
    ax.set_ylim(0.78, 1.34)
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Diffusivity ratio $D_{\mathrm{HMR}}(\tau) / D_{\mathrm{noHMR}}(\tau)$')
    ax.legend(loc='upper left', frameon=False, fontsize=6.5)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'a')

    # Panel b: 100% EXPLICIT TIP3P-FB dihedral D(tau) lag decay — identical to V5/V6
    ax = fig.add_subplot(gs[1])
    lags = np.array(J2['lags_ps'], dtype=float)
    sel = [('ala1', SLATE, 'Ala1 (TIP3P-FB)'), ('chignolin', TEAL, 'Chig. (TIP3P-FB)'),
           ('gb1', '#0284C7', 'GB1 (TIP3P-FB)'), ('ubiquitin', PURPLE, 'Ubq (TIP3P-FB)'),
           ('lysozyme', NAVY, 'Lysoz. (TIP3P-FB)'), ('dhfr', '#2563EB', 'DHFR (TIP3P-FB)'),
           ('adk', AMBER, 'AdK (TIP3P-FB)'), ('mbp', CRIMSON, 'MBP (TIP3P-FB)')]
    exp_lc = J2['explicit_tip3pfb_lag_curves']
    for k, col, lbl in sel:
        dc_map = exp_lc[k]['D_circ_rad2_per_ps']
        dc = np.array([dc_map[str(int(t))] for t in lags])
        ax.plot(lags, dc, '-o', markersize=2.4, lw=1.15, color=col, label=lbl)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Mean dihedral $\bar{D}(\tau)$ ($\mathrm{rad}^2/\mathrm{ps}$)')
    ax.legend(loc='lower left', frameon=False, fontsize=5.5)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'b')

    # Panel c: Multi-lag held-out LL/d (frozen training mean) across ALL 8 explicit proteins (DAG Contact vs Dense & LW)
    ax = fig.add_subplot(gs[2])
    ml = V7['multilag_8_proteins']
    mkeys = ['chignolin', 'trpcage', 'gb1', 'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp']
    x = np.arange(len(mkeys))
    w = 0.27

    # Subtle background tint emphasizing DHFR, AdK, MBP where DAG wins 20/20 blocks at all 5 lags
    ax.axvspan(4.52, 7.52, color='#F1F4F8', zorder=0)
    ax.axvline(4.52, color='#8EA1BA', ls=':', lw=0.75, zorder=1)

    for j, (tau, col) in enumerate([('1', NAVY), ('20', TEAL), ('100', AMBER)]):
        dag_ll = [ml[k]['lags_ps'][tau]['estimators']['dag_contact_1e4']['ll_per_d_frozen_train_mean'] for k in mkeys]
        dn_ll = [ml[k]['lags_ps'][tau]['estimators']['dense_1e4']['ll_per_d_frozen_train_mean'] for k in mkeys]
        lw_ll = [ml[k]['lags_ps'][tau]['estimators']['ledoit_wolf']['ll_per_d_frozen_train_mean'] for k in mkeys]
        xp = x + (j - 1) * w
        ax.bar(xp, dag_ll, w, color=col, edgecolor=col, lw=0.25,
               label=rf'DAG $\tau$={tau} ps', zorder=3)
        ax.scatter(xp, dn_ll, s=13, marker='o', facecolors='white', edgecolors=CRIMSON,
                   linewidths=0.85, zorder=6, label=r'Dense ($10^{-4}$)' if j == 0 else None)
        ax.scatter(xp, lw_ll, s=22, marker='_', color='#0F172A', linewidths=1.35, zorder=7,
                   label='LW ref.' if j == 0 else None)

    ax.axhline(0.0, color=SLATE, lw=0.75, zorder=2)
    # Confirm dynamically that DHFR, AdK, MBP win 20/20 against both Dense and LW at tau=1,20,100
    min_w_ml = min(
        ml[k]['lags_ps'][tau]['paired_20block_bootstrap'][ck]['blocks_cg_wins']
        for k in ('dhfr', 'adk', 'mbp')
        for tau in ('1', '20', '100')
        for ck in ('dag_contact_1e4_minus_dense_1e4', 'dag_contact_1e4_minus_ledoit_wolf')
    )
    ax.text(6.02, 0.365, f'DAG > Dense & LW\n({min_w_ml}/20 blocks, all lags)',
            ha='center', va='top', fontsize=5.35, fontweight='bold', color=NAVY,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#F8FAFC', edgecolor='#94A3B8', lw=0.5))

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[k] for k in mkeys], rotation=30, ha='right', fontsize=6.6)
    ax.set_ylim(-0.26, 0.382)
    ax.set_ylabel('Held-out Gaussian LL / $d$ (nats)')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#E2E8F0',
              fontsize=5.35, ncol=2, columnspacing=0.75, handletextpad=0.45, framealpha=1.0)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'c')

    save_main(fig, 'Fig4', save_qa=True)


def build_fig8():
    """Fig 8: Exact transition counts on symlog scale & SOTA scorecard (Panel b label fixed)."""
    fig = plt.figure(figsize=(10.35, 3.45))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.0, 1.05], wspace=0.35)

    # Panel a: Exact pooled crossing counts (symlog so 0 has exact height 0!)
    ax = fig.add_subplot(gs[0])
    kkeys = ['chignolin', 'trpcage', 'bba', 'villin', 'wwdomain', 'gb1', 'ubiquitin']
    raw_uf = [int(J2['kinetics_transition_audit'][k]['pooled_n_uf']) for k in kkeys]
    raw_fu = [int(J2['kinetics_transition_audit'][k]['pooled_n_fu']) for k in kkeys]

    x = np.arange(len(kkeys))
    w = 0.36
    ax.bar(x - w / 2, raw_uf, w, color=NAVY, edgecolor=NAVY, lw=0.4, label=r'$N_{U \to F}$ (pooled)')
    ax.bar(x + w / 2, raw_fu, w, color=TEAL, edgecolor=TEAL, lw=0.4, label=r'$N_{F \to U}$ (pooled)')

    ax.set_yscale('symlog', linthresh=1.0, linscale=0.75)
    ax.set_ylim(0, 1400)
    ax.set_yticks([0, 1, 10, 100, 1000])
    ax.set_yticklabels(['0', '1', '10', '100', '1000'])
    ax.yaxis.set_minor_locator(mticker.NullLocator())

    for xi, k, n_uf, n_fu in zip(x, kkeys, raw_uf, raw_fu):
        if n_uf == 0 and n_fu == 0:
            ax.text(xi, 0.14, '0/0\n(not obs.)', ha='center', va='bottom',
                    fontsize=5.6, fontweight='bold', color=CRIMSON, linespacing=1.08)
        else:
            top = max(n_uf, n_fu)
            lbl = f'{n_uf}*' if k in ('villin', 'wwdomain') else f'{n_uf}'
            y_txt = top * 1.24 if top >= 10 else top + 0.30
            ax.text(xi - w / 2, y_txt, lbl, ha='center', va='bottom',
                    fontsize=6.1, fontweight='bold', color=NAVY)

    xt_labels = [f'{SHORT_NAME[k]}*' if k in ('villin', 'wwdomain') else SHORT_NAME[k] for k in kkeys]
    ax.set_xticks(x)
    ax.set_xticklabels(xt_labels, rotation=28, ha='right', fontsize=6.9)
    ax.set_ylabel('Pooled crossing count (symlog scale)')
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=6.2)
    ax.text(0.985, 0.72, '*Narrow near-native\n$Q$ band ($\\Delta Q < 0.04$)',
            transform=ax.transAxes, ha='right', va='top', fontsize=5.2,
            color=SLATE, bbox=dict(boxstyle='round,pad=0.22', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.5))
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'a')

    # Panel b: Held-out Rep. 3 D rel. Frobenius error (Metric C) — V7 exact wording
    ax = fig.add_subplot(gs[1])
    mc = R40['metric_C_operator_frob_summary']['mean_frob_err']
    items_c = [
        ('M5_V4_GENERIC', 'Contact-gated\nOU (Ours)', NAVY),
        ('M4_UNCONSTRAINED_SDE', 'Unconstr.\npoly SDE', AMBER),
        ('M3_SMOLUCHOWSKI', '1D Smol.\n(diag. null)', TEAL),
        ('M2_TICA_LANGEVIN', 'TICA\nLangevin', LIGHT),
    ]
    xc = np.arange(len(items_c))
    vals_c = [mc[k] for k, _, _ in items_c]
    ax.bar(xc, vals_c, width=0.62, color=[c for _, _, c in items_c])
    for xi, v in zip(xc, vals_c):
        ax.text(xi, v + 0.04, f'{v:.3f}', ha='center', fontsize=6.7, fontweight='bold', color='#0F172A')
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l, _ in items_c], fontsize=6.6)
    ax.set_ylim(0, 2.1)
    ax.set_ylabel(r'Mean held-out Rep. 3 $\mathbf{D}$ rel. Frobenius error', fontsize=7.6)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'b')

    # Panel c: Metric A MFPT log-error + B entropy note — identical to V6
    ax = fig.add_subplot(gs[2])
    ma = R40['metric_A_kinetics_summary']['mean_mfpt_log_err']
    items_a = [
        ('M5_V4_GENERIC', 'CG OU\n(+1D)', NAVY),
        ('M3_SMOLUCHOWSKI', '1D\nSmol.', TEAL),
        ('M4_UNCONSTRAINED_SDE', 'Unconstr.\nSDE*', AMBER),
        ('M2_TICA_LANGEVIN', 'TICA\nLang.', SLATE),
        ('M1_VAMP2_MSM', 'VAMP-2\nMSM', LIGHT),
    ]
    xa = np.arange(len(items_a))
    vals_a = [ma[k] for k, _, _ in items_a]
    ax.bar(xa, vals_a, width=0.62, color=[c for _, _, c in items_a])
    for xi, v in zip(xa, vals_a):
        ax.text(xi, v + 0.08, f'{v:.2f}', ha='center', fontsize=6.6, fontweight='bold', color='#0F172A')
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l, _ in items_a], fontsize=6.4)
    ax.set_ylim(0, 4.4)
    ax.set_ylabel(r'Mean $|\ln(\tau/\tau_{\mathrm{MD}})|$ MFPT error')
    sde_ent = R40['metric_B_thermodynamics_summary']['mean_spurious_entropy_M4_ns_per_d']
    ax.text(0.03, 0.94,
            f"Reversible models: $\\dot{{S}}_{{\\mathrm{{irr}}}} = 0.000$\nby construction; *SDE mean {sde_ent:.1f}",
            transform=ax.transAxes, fontsize=5.8, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFF7ED', edgecolor='#FDBA74', lw=0.6))
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'c')

    save_main(fig, 'Fig8', save_qa=True)


def build_fig_s8():
    """FigS8 (V7): Paired 20-block bootstrap Δ(LL/d) on MBP (TRUE DAG) & Theorem S2 DAG OU finite-lag trace discrepancy."""
    lags = [1, 5, 20, 50, 100]
    lag_strs = [str(t) for t in lags]

    fig = plt.figure(figsize=(10.5, 3.95))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], wspace=0.29)

    # Panel a: Paired 20-block bootstrap Delta(LL/d) = LL_DAG - LL_base on MBP (d=738)
    ax = fig.add_subplot(gs[0])
    mbp_ml = V7['multilag_8_proteins']['mbp']['lags_ps']
    mbp_cv = V7['loro_3fold_cv_6_proteins']['mbp']['paired_comparisons']

    comps = [
        ('dag_contact_1e4_minus_ledoit_wolf', 'vs. Ledoit–Wolf', AMBER, '^', '-.', 0.94),
        ('dag_contact_1e4_minus_dense_1e4', r'vs. Dense ($\lambda=10^{-4}$)', CRIMSON, 's', '--', 1.00),
        ('dag_contact_1e4_minus_dag_band_1e4', r'vs. DAG Band ($\lambda=10^{-4}$)', TEAL, 'o', '-', 1.06),
    ]

    for key, lbl, col, mk, ls, x_jit in comps:
        xs = np.array(lags, dtype=float) * x_jit
        ys = np.array([mbp_ml[t]['paired_20block_bootstrap'][key]['mean_diff'] for t in lag_strs])
        lo = np.array([mbp_ml[t]['paired_20block_bootstrap'][key]['ci95'][0] for t in lag_strs])
        hi = np.array([mbp_ml[t]['paired_20block_bootstrap'][key]['ci95'][1] for t in lag_strs])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt=f'{mk}{ls}', color=col, lw=1.4,
                    ms=4.3, capsize=2.4, elinewidth=0.95, label=lbl, zorder=4)

        # Open diamond at tau=1 ps for 3-fold LORO CV mean +/- SD
        cv_m = mbp_cv[key]['mean_diff']
        cv_sd = mbp_cv[key]['std_diff']
        ax.errorbar([1.0 * x_jit * 1.15], [cv_m], yerr=[cv_sd], fmt='D', color=col,
                    mfc='white', mec=col, mew=1.05, ms=3.9, capsize=1.9, elinewidth=0.85,
                    zorder=6, label=r'3-fold LORO CV ($\tau=1$ ps)' if key == 'dag_contact_1e4_minus_dag_band_1e4' else None)

    ax.axhline(0.0, color=SLATE, ls='--', lw=0.9, zorder=2)

    # Dynamic verification for MBP, AdK, DHFR across ALL 5 lags & LORO folds
    all_20_mbp = all(
        mbp_ml[t]['paired_20block_bootstrap'][k]['blocks_cg_wins'] == 20
        for t in lag_strs for k, *_ in comps
    )
    all_20_adk_dhfr = all(
        V7['multilag_8_proteins'][p]['lags_ps'][t]['paired_20block_bootstrap'][k]['blocks_cg_wins'] == 20
        for p in ('adk', 'dhfr') for t in lag_strs for k, *_ in comps
    )
    cv_all_3 = all(mbp_cv[k]['folds_cg_wins'] == 3 for k, *_ in comps)
    assert all_20_mbp and all_20_adk_dhfr and cv_all_3, "Expected universal 20/20 & 3/3 wins!"

    ax.text(
        0.03, 0.965,
        f"MBP ($d={V7['multilag_8_proteins']['mbp']['d']}$): 20/20 blocks at ALL 5 lags\n"
        "(AdK & DHFR also 20/20 at all 5 lags!)\n"
        r"Open diamonds: 3-fold LORO CV at $\tau=1$ ps (3/3 folds)",
        transform=ax.transAxes, ha='left', va='top', fontsize=5.55, color='#0F172A',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.28', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.6),
        zorder=8,
    )

    ax.set_xscale('log')
    ax.set_xticks(lags)
    ax.set_xticklabels([str(t) for t in lags])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlim(0.80, 128)
    ax.set_ylim(-0.0020, 0.0378)
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Paired $\Delta(\mathrm{LL}/d) = \mathrm{LL}_{\mathrm{DAG}} - \mathrm{LL}_{\mathrm{base}}$ (nats)')
    ax.legend(loc='center right', bbox_to_anchor=(0.985, 0.275), frameon=True,
              facecolor='white', edgecolor='#E2E8F0', fontsize=5.75, framealpha=1.0)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'a', x=-0.14)

    # Panel b: Exact Theorem S2 DAG continuous-time FDT OU vs empirical MD trace ratio
    ax = fig.add_subplot(gs[1])
    ou = V7['ou_discrepancy_dag']
    ou_specs = [
        ('chignolin', 'Chig. (d=18)', GRAY, 'o', 1.05),
        ('gb1', 'GB1 (d=110)', TEAL, 's', 1.15),
        ('ubiquitin', 'Ubq (d=150)', PURPLE, '^', 1.15),
        ('lysozyme', 'Lysoz. (d=256)', SKY, 'v', 1.15),
        ('dhfr', 'DHFR (d=316)', GREEN, 'P', 1.15),
        ('adk', 'AdK (d=426)', AMBER, 'D', 1.25),
        ('mbp', 'MBP (d=738, DAG)', NAVY, 'o', 1.70),
    ]

    tau1_ratios = []
    for sk, slbl, col, mk, lw in ou_specs:
        ys = [ou[sk]['dag_fdt_ou']['per_lag_ps'][t]['trace_ratio_ou_over_md'] for t in lag_strs]
        tau1_ratios.append(ys[0])
        ax.plot(lags, ys, marker=mk, linestyle='-', color=col, lw=lw, ms=3.8, label=slbl, zorder=4)

    # Dashed dense-FDT MBP comparator curve proving discrepancy is NOT DAG sparsity
    mbp_dense = [ou['mbp']['dense_fdt_ou']['per_lag_ps'][t]['trace_ratio_ou_over_md'] for t in lag_strs]
    ax.plot(lags, mbp_dense, marker='X', linestyle='--', color=CRIMSON, lw=1.75, ms=4.5,
            label='MBP (dense FDT OU)', zorder=5)

    ax.axhline(1.0, color='#0F172A', ls=':', lw=1.05, zorder=2, label='Exact match (1.00)')

    # Dynamic annotation of tau=1 ps attenuation range & Markovian over-spreading
    att_lo = (1.0 - max(tau1_ratios)) * 100.0
    att_hi = (1.0 - min(tau1_ratios)) * 100.0
    ax.axvspan(0.82, 1.22, color='#FBF0DD', zorder=1)
    ax.annotate(
        f'{att_lo:.0f}–{att_hi:.0f}% trace\nattenuation\nat τ = 1 ps',
        xy=(1.0, float(np.min(tau1_ratios))), xytext=(1.95, 0.56),
        fontsize=5.55, color='#92400E', fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='#B45309', lw=0.75),
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFBEB', edgecolor='#FCD34D', lw=0.5),
        zorder=7,
    )

    ax.text(
        0.54, 0.965,
        'Markovian over-spreading at τ = 5–100 ps\n(Theorem S2 DAG & dense FDT OU)',
        transform=ax.transAxes, ha='center', va='top', fontsize=5.5, color='#7F1D1D',
        bbox=dict(boxstyle='round,pad=0.24', facecolor='#FEF2F2', edgecolor='#FCA5A5', lw=0.55),
        zorder=7,
    )

    ax.set_xscale('log')
    ax.set_xticks(lags)
    ax.set_xticklabels([str(t) for t in lags])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlim(0.80, 128)
    ax.set_ylim(0.46, 2.26)
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Trace ratio $\mathrm{Tr}(\mathrm{Cov}_{\mathrm{OU}}) \,/\, \mathrm{Tr}(\mathrm{Cov}_{\mathrm{MD}})$')
    ax.legend(loc='lower right', bbox_to_anchor=(0.99, 0.01), ncol=2, frameon=True,
              facecolor='white', edgecolor='#E2E8F0', fontsize=5.3, columnspacing=0.75, framealpha=1.0)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'b', x=-0.12)

    save_si(fig, 'FigS8', save_qa=True)


if __name__ == '__main__':
    print("Building V7 Springer Nature / JMM Figures -> manuscripts/JMM_REVISION_V7/")
    copy_unchanged_v6_figures()
    build_fig3()
    build_fig4()
    build_fig8()
    build_fig_s8()
    print("ALL V7 FIGURES COMPLETE!")
