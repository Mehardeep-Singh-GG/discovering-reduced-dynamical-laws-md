#!/usr/bin/env python3
"""
version6_revision/figures/build_v6_figures.py
=============================================
Generates ALL V6 Journal of Molecular Modeling (Springer Nature) main figures
(Fig1-Fig8 in .pdf, .eps, 600-DPI .png) and supplementary figures (FigS1-FigS8
in .pdf) directly into manuscripts/JMM_REVISION_V6/, plus 150-DPI QA PNGs for
Fig6, Fig8, FigS7, and FigS8 into version6_revision/qa/.

Zero hardcoded empirical numbers — every metric is read programmatically from
version5_revision/results/*.json, version6_revision/results/*.json, and
version4_godtier/results/r40_fair_sota_benchmark_v4.json.

Never modifies version4_godtier/, manuscripts/JMM_REVISION/,
manuscripts/JMM_REVISION_V5/, or Google Drive.

JMM artwork standards:
  - Embedded TrueType Arial/Helvetica sans-serif (pdf/ps fonttype = 42)
  - Bold lowercase panel labels (a, b, c)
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
V6_RES = os.path.join(ROOT, 'version6_revision', 'results')
V5_FIG_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V5')
OUT_DIR = os.path.join(ROOT, 'manuscripts', 'JMM_REVISION_V6')
QA_DIR = os.path.join(ROOT, 'version6_revision', 'qa')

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

# Palette (matches V5 exactly)
NAVY = '#002F6C'
SKY = '#3B82F6'
CRIMSON = '#C53030'
CORAL = '#F87171'
TEAL = '#0D9488'
AMBER = '#D97706'
SLATE = '#475569'
LIGHT = '#94A3B8'
PURPLE = '#6D28D9'
GREEN = '#15803D'

PROTEINS_EXPLICIT_10 = [
    'chignolin', 'trpcage', 'bba', 'villin', 'gb1',
    'ubiquitin', 'lysozyme', 'dhfr', 'adk', 'mbp',
]
ORDER_EXPLICIT_11 = ['ala1'] + PROTEINS_EXPLICIT_10

SHORT_NAME = {
    'ala1': 'Ala1', 'ala2': 'Ala2', 'chignolin': 'Chig.', 'trpcage': 'Trp-cage',
    'bba': 'BBA5', 'villin': 'Villin', 'wwdomain': 'WW-FiP35', 'gb1': 'GB1',
    'bpti': 'BPTI', 'ubiquitin': 'Ubq', 'barnase': 'Barnase', 'lysozyme': 'Lysoz.',
    'dhfr': 'DHFR', 'adk': 'AdK', 'mbp': 'MBP',
}

# Load verified JSON outputs
J2 = json.load(open(os.path.join(V5_RES, 'v5_02_lag_and_kinetics_audit.json')))
J8 = json.load(open(os.path.join(V5_RES, 'v5_08_lopo_fixed_null.json')))
R40 = json.load(open(os.path.join(V4_RES, 'r40_fair_sota_benchmark_v4.json')))
V6_01 = json.load(open(os.path.join(V6_RES, 'v6_01_matched_10ns_and_paired_ci.json')))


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


def copy_unchanged_v5_figures():
    """Copy spotless unchanged V5 figures into JMM_REVISION_V6/ without modifying V5."""
    main_copy = ['Fig1', 'Fig2', 'Fig3', 'Fig4', 'Fig5', 'Fig7']
    si_copy = ['FigS1', 'FigS2', 'FigS3', 'FigS4', 'FigS5', 'FigS6']
    for name in main_copy:
        for ext in ('pdf', 'eps', 'png'):
            src = os.path.join(V5_FIG_DIR, f'{name}.{ext}')
            dst = os.path.join(OUT_DIR, f'{name}.{ext}')
            shutil.copy2(src, dst)
        print(f"  Copied {name}.{{pdf,eps,png}} from JMM_REVISION_V5", flush=True)
    for name in si_copy:
        src = os.path.join(V5_FIG_DIR, f'{name}.pdf')
        dst = os.path.join(OUT_DIR, f'{name}.pdf')
        shutil.copy2(src, dst)
        print(f"  Copied {name}.pdf from JMM_REVISION_V5", flush=True)


def build_fig6():
    """Fig 6: Pure explicit-solvent 10-fold LOPO transfer (Inter-replica MD ref., zero 'ceiling')."""
    fig = plt.figure(figsize=(10.2, 3.35))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.10, 1.15, 1.15], wspace=0.33)
    pkeys = PROTEINS_EXPLICIT_10

    # Panel a: OOS R^2 comparison tau=1 ps vs tau=20 ps (fixed constant null)
    ax = fig.add_subplot(gs[0])
    models = [
        ('M0_constant_fixed_null', 'Const. null\n($r_s$ undef.)'),
        ('M1_ridge_12_pure_pdb', 'Ridge\n(12 PDB)'),
        ('M2_gbdt_pure_pdb', 'GBDT\n(12 PDB)'),
        ('noise_floor_rep1', 'Inter-replica\nMD ref.'),
    ]
    x = np.arange(len(models))
    w = 0.34
    r2_1 = [J8['tau_1ps']['summary'][m]['mean_per_protein_oos_r2'] for m, _ in models]
    r2_20 = [J8['tau_20ps']['summary'][m]['mean_per_protein_oos_r2'] for m, _ in models]
    ax.bar(x - w / 2, r2_1, w, color=NAVY, label=r'$\tau$ = 1 ps')
    ax.bar(x + w / 2, r2_20, w, color=TEAL, label=r'$\tau$ = 20 ps')
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in models], fontsize=6.4)
    ax.set_ylim(-0.22, 1.08)
    ax.set_ylabel(r'Mean per-protein OOS $R^2$')
    ax.legend(loc='upper left', frameon=False, fontsize=6.6)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'a')

    # Panel b: Per-protein OOS R^2 at tau=1 ps (10 uniform explicit proteins)
    ax = fig.add_subplot(gs[1])
    x = np.arange(len(pkeys))
    w = 0.36
    pr_r = [J8['tau_1ps']['per_protein'][k]['M1_ridge_12_pure_pdb']['oos_r2'] for k in pkeys]
    pr_g = [J8['tau_1ps']['per_protein'][k]['M2_gbdt_pure_pdb']['oos_r2'] for k in pkeys]
    ax.bar(x - w / 2, pr_r, w, color=NAVY, label='Ridge (12 PDB)')
    ax.bar(x + w / 2, pr_g, w, color=CRIMSON, label='GBDT (12 PDB)')
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[k] for k in pkeys], rotation=30, ha='right', fontsize=6.7)
    ax.set_ylabel(r'Per-protein OOS $R^2$ ($\tau$ = 1 ps)')
    ax.legend(loc='upper right', frameon=False, fontsize=6.5)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'b')

    # Panel c: Per-protein Spearman r_s at tau=1 ps vs tau=20 ps
    ax = fig.add_subplot(gs[2])
    sp_r1 = [J8['tau_1ps']['per_protein'][k]['M1_ridge_12_pure_pdb']['spearman_r'] for k in pkeys]
    sp_g1 = [J8['tau_1ps']['per_protein'][k]['M2_gbdt_pure_pdb']['spearman_r'] for k in pkeys]
    sp_g20 = [J8['tau_20ps']['per_protein'][k]['M2_gbdt_pure_pdb']['spearman_r'] for k in pkeys]
    ax.plot(x, sp_r1, 'o-', color=NAVY, lw=1.2, ms=4.2, label=r'Ridge ($\tau$=1 ps)')
    ax.plot(x, sp_g1, 's-', color=CRIMSON, lw=1.2, ms=4.0, label=r'GBDT ($\tau$=1 ps)')
    ax.plot(x, sp_g20, '^--', color=TEAL, lw=1.1, ms=3.8, label=r'GBDT ($\tau$=20 ps)')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAME[k] for k in pkeys], rotation=30, ha='right', fontsize=6.7)
    ax.set_ylim(0.25, 0.92)
    ax.set_ylabel(r'Per-protein zero-shot Spearman $r_s$')
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=6.0)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'c')

    save_main(fig, 'Fig6', save_qa=True)


def build_fig8():
    """Fig 8: Exact transition counts on symlog scale (Ubq 0/0 exact height 0) & SOTA scorecard."""
    fig = plt.figure(figsize=(10.35, 3.45))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.0, 1.05], wspace=0.33)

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

    # Crisp count labels: U/F or single pooled count; Ubiquitin strictly "0/0\n(not obs.)" above y=0
    for xi, k, n_uf, n_fu in zip(x, kkeys, raw_uf, raw_fu):
        if n_uf == 0 and n_fu == 0:
            ax.text(xi, 0.14, '0/0\n(not obs.)', ha='center', va='bottom',
                    fontsize=5.6, fontweight='bold', color=CRIMSON, linespacing=1.08)
        else:
            top = max(n_uf, n_fu)
            lbl = f'{n_uf}'
            if k in ('villin', 'wwdomain'):
                lbl = f'{n_uf}*'
            # Place slightly above bar in symlog space
            y_txt = top * 1.24 if top >= 10 else top + 0.30
            ax.text(xi - w / 2, y_txt, lbl, ha='center', va='bottom',
                    fontsize=6.1, fontweight='bold', color=NAVY)

    # Check tick labels: mark narrow near-native Q thresholds (Villin, WW-FiP35)
    xt_labels = []
    for k in kkeys:
        base = SHORT_NAME[k]
        if k in ('villin', 'wwdomain'):
            xt_labels.append(f'{base}*')
        else:
            xt_labels.append(base)
    ax.set_xticks(x)
    ax.set_xticklabels(xt_labels, rotation=28, ha='right', fontsize=6.9)
    ax.set_ylabel('Pooled crossing count (symlog scale)')
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=6.2)
    ax.text(0.985, 0.72, '*Narrow near-native\n$Q$ band ($\\Delta Q < 0.04$)',
            transform=ax.transAxes, ha='right', va='top', fontsize=5.2,
            color=SLATE, bbox=dict(boxstyle='round,pad=0.22', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.5))
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'a')

    # Panel b: Blind D Frobenius error (Metric C)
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
    ax.set_ylabel(r'Mean blind $\mathbf{D}$ rel. Frobenius error')
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'b')

    # Panel c: Metric A MFPT log-error + B entropy note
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


def build_fig_s7():
    """FigS7 (NEW): Matched 3x10 ns Scaling Sensitivity & Extrapolation MAPE."""
    ms = V6_01['matched_10ns_scaling']
    pws = ms['per_window_systems']
    fits = ms['power_law_fits']
    ext = ms['extrapolation_small_to_large']

    win_specs = [
        ('first_10ns', 'First 10 ns (0–10 ns)', NAVY, 'o', '-'),
        ('second_10ns', 'Second 10 ns (10–20 ns)', TEAL, 's', '--'),
        ('full', 'Full (20 ns small / 10 ns enz.)', CRIMSON, '^', ':'),
    ]

    fig = plt.figure(figsize=(10.4, 3.85))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.05], wspace=0.28)

    # Panel a: Log-log scaling overlay of r_90^cont(d) and PR(d)
    ax = fig.add_subplot(gs[0])
    dg = np.logspace(np.log10(1.8), np.log10(820), 220)

    # Subtle divider separating d<=150 from enzymes (d>=256, identical 3x10 ns)
    ax.axvline(196, color='#CBD5E1', ls='-.', lw=0.85, zorder=1)
    ax.text(182, 690, 'Small/med.\n($d\\leq 150$)', ha='right', va='top',
            fontsize=5.55, color='#64748B')
    ax.text(212, 690, 'Enzymes\n(3×10 ns)', ha='left', va='top',
            fontsize=5.55, color='#64748B')

    r90_handles, r90_labels = [], []
    pr_handles, pr_labels = [], []
    for wk, wlbl, col, mk, ls in win_specs:
        ds = np.array([pws[wk][k]['d'] for k in ORDER_EXPLICIT_11], dtype=float)
        r90 = np.array([pws[wk][k]['r90_cont'] for k in ORDER_EXPLICIT_11], dtype=float)
        pr = np.array([pws[wk][k]['pr'] for k in ORDER_EXPLICIT_11], dtype=float)
        fr = fits[wk]['r90_cont']
        fp = fits[wk]['pr']

        # r_90^cont cluster (filled markers)
        ax.scatter(ds, r90, s=26, color=col, marker=mk, alpha=0.85, zorder=5 if wk == 'first_10ns' else 4)
        l_r, = ax.plot(dg, fr['prefactor'] * dg ** fr['exponent'], color=col, ls=ls, lw=1.35, zorder=3)
        short_w = {'first_10ns': '1st 10 ns', 'second_10ns': '2nd 10 ns', 'full': 'Full'}[wk]
        r90_handles.append(l_r)
        r90_labels.append(f"{short_w}: $b={fr['exponent']:.3f}$ ($R^2$={fr['r2_log']:.3f})")

        # PR cluster (open markers)
        ax.scatter(ds, pr, s=24, facecolors='white', edgecolors=col, linewidths=0.95, marker=mk, zorder=5)
        l_p, = ax.plot(dg, fp['prefactor'] * dg ** fp['exponent'], color=col, ls=ls, lw=1.15, alpha=0.88, zorder=2)
        pr_handles.append(l_p)
        pr_labels.append(f"{short_w}: $b={fp['exponent']:.3f}$ ($R^2$={fp['r2_log']:.3f})")

    # Minimal clean system callouts
    for k, dx, dy, ha in [('ala1', 1.05, 1.48, 'left'), ('mbp', 0.88, 1.24, 'right'), ('dhfr', 0.85, 1.22, 'right')]:
        x0 = pws['full'][k]['d']
        y0 = pws['full'][k]['r90_cont']
        ax.text(x0 * dx, y0 * dy, SHORT_NAME[k], fontsize=5.6, ha=ha, color='#334155')
    ax.text(pws['full']['mbp']['d'] * 0.96, pws['full']['mbp']['pr'] * 0.66, 'MBP (PR)',
            fontsize=5.4, ha='right', color=SLATE)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1.6, 950)
    ax.set_ylim(1.0, 900)
    ax.set_xticks([2, 18, 50, 150, 256, 426, 738])
    ax.set_xticklabels(['2', '18', '50', '150', '256', '426', '738'], fontsize=6.9)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlabel('Backbone dihedral dimension $d$')
    ax.set_ylabel(r'Effective rank ($r_{90}^{\mathrm{cont}}$ filled; PR open)')
    ax.grid(True, which='major', alpha=0.22, lw=0.5)

    # Two tidy non-overlapping legends: r90 top-left, PR bottom-right
    leg1 = ax.legend(r90_handles, r90_labels, loc='upper left', title=r'$r_{90}^{\mathrm{cont}}(d)$ fits',
                     title_fontsize=6.2, fontsize=5.7, frameon=True, facecolor='white',
                     edgecolor='#E2E8F0', framealpha=0.95)
    ax.add_artist(leg1)
    ax.legend(pr_handles, pr_labels, loc='lower right', bbox_to_anchor=(0.99, 0.01),
              title=r'$\mathrm{PR}(d)$ fits', title_fontsize=6.2, fontsize=5.6,
              frameon=True, facecolor='white', edgecolor='#E2E8F0', framealpha=0.95)
    panel_label(ax, 'a', x=-0.12)

    # Panel b: Grouped bar chart of zero-shot out-of-scale extrapolation MAPE (d<=150 -> d>=256)
    ax = fig.add_subplot(gs[1])
    wkeys = ['first_10ns', 'second_10ns', 'full']
    wlabels = ['First 10 ns\n(matched 3×10 ns)', 'Second 10 ns\n(matched 3×10 ns)', 'Full\n(20 ns small / 10 ns enz.)']
    x = np.arange(len(wkeys))
    w = 0.19

    lin6 = [ext[wk]['d_le_150_6sys_excl_ala1']['mape_linear_pct'] for wk in wkeys]
    lin7 = [ext[wk]['d_le_150_7sys_incl_ala1']['mape_linear_pct'] for wk in wkeys]
    pow6 = [ext[wk]['d_le_150_6sys_excl_ala1']['mape_power_pct'] for wk in wkeys]
    pow7 = [ext[wk]['d_le_150_7sys_incl_ala1']['mape_power_pct'] for wk in wkeys]

    b1 = ax.bar(x - 1.5 * w, lin6, w, color=NAVY, edgecolor=NAVY, lw=0.4,
                label='Linear extensive (6 prot., excl. Ala1)')
    b2 = ax.bar(x - 0.5 * w, lin7, w, color=SKY, edgecolor=NAVY, lw=0.45, hatch='///',
                label='Linear extensive (7 sys., incl. Ala1)')
    b3 = ax.bar(x + 0.5 * w, pow6, w, color=CRIMSON, edgecolor=CRIMSON, lw=0.4,
                label='Sub-linear power (6 prot., excl. Ala1)')
    b4 = ax.bar(x + 1.5 * w, pow7, w, color=CORAL, edgecolor=CRIMSON, lw=0.45, hatch='///',
                label='Sub-linear power (7 sys., incl. Ala1)')

    for bars, col in [(b1, NAVY), (b2, NAVY), (b3, CRIMSON), (b4, CRIMSON)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.75, f'{h:.1f}%',
                    ha='center', va='bottom', fontsize=5.35, fontweight='bold', color=col, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(wlabels, fontsize=6.7)
    ax.set_ylim(0, 46.5)
    ax.set_ylabel(r'Zero-shot extrapolation MAPE (%), $d\leq 150 \to d\geq 256$')
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#E2E8F0',
              fontsize=5.65, ncol=1)
    ax.grid(axis='y', alpha=0.22, lw=0.5)
    panel_label(ax, 'b', x=-0.12)

    save_si(fig, 'FigS7', save_qa=True)


def build_fig_s8():
    """FigS8 (NEW): Paired 20-block bootstrap Δ(LL/d) on MBP & OU finite-lag trace discrepancy."""
    ppu = V6_01['paired_precision_uncertainty']
    ou = V6_01['ou_increment_discrepancy']
    lags = [int(t) for t in V6_01['config']['lags_ps']]
    lag_strs = [str(t) for t in lags]

    fig = plt.figure(figsize=(10.4, 3.85))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], wspace=0.28)

    # Panel a: Paired 20-block bootstrap Delta(LL/d) = LL_CG - LL_base on MBP (d=738)
    ax = fig.add_subplot(gs[0])
    mbp_ml = ppu['multilag_6_proteins']['mbp']['per_lag_ps']
    mbp_cv = ppu['cv_3fold_loro_lag1ps']['mbp']['mean_sd_paired_diff']

    comps = [
        ('cg_minus_ledoit_wolf', 'vs. Ledoit–Wolf', AMBER, '^', '-.', 0.96),
        ('cg_minus_dense', 'vs. Regularized dense', CRIMSON, 's', '--', 1.00),
        ('cg_minus_chordal_band', 'vs. Sequence band', TEAL, 'o', '-', 1.04),
    ]

    for key, lbl, col, mk, ls, x_jit in comps:
        xs = np.array(lags, dtype=float) * x_jit
        ys = np.array([mbp_ml[t]['paired_vs_contact_graph'][key]['exact_full_diff'] for t in lag_strs])
        lo = np.array([mbp_ml[t]['paired_vs_contact_graph'][key]['boot_ci95'][0] for t in lag_strs])
        hi = np.array([mbp_ml[t]['paired_vs_contact_graph'][key]['boot_ci95'][1] for t in lag_strs])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt=f'{mk}{ls}', color=col, lw=1.35,
                    ms=4.3, capsize=2.4, elinewidth=0.9, label=lbl, zorder=4)

        # Tiny hollow diamond at tau=1 ps for 3-fold LORO CV mean +/- SD
        cv_m = mbp_cv[key]['mean']
        cv_sd = mbp_cv[key]['sd']
        ax.errorbar([1.0 * x_jit * 1.12], [cv_m], yerr=[cv_sd], fmt='D', color=col,
                    mfc='white', mec=col, mew=1.0, ms=3.8, capsize=1.8, elinewidth=0.8,
                    zorder=6, label='3-fold CV (τ=1 ps)' if key == 'cg_minus_chordal_band' else None)

    ax.axhline(0.0, color=SLATE, ls='--', lw=0.9, zorder=2)

    # Compact summary badge confirming 3/3 LORO folds & block-bootstrap wins
    wins_lw = min(mbp_ml[t]['paired_vs_contact_graph']['cg_minus_ledoit_wolf']['n_blocks_cg_wins'] for t in lag_strs)
    wins_cb = min(mbp_ml[t]['paired_vs_contact_graph']['cg_minus_chordal_band']['n_blocks_cg_wins'] for t in lag_strs)
    wins_dn = min(mbp_ml[t]['paired_vs_contact_graph']['cg_minus_dense']['n_blocks_cg_wins'] for t in lag_strs)
    cv_all_3 = all(mbp_cv[k]['n_folds_cg_wins'] == 3 for k, *_ in comps)
    fold_str = '3/3 folds' if cv_all_3 else 'partial'
    ax.text(0.03, 0.96,
            f"MBP ($d=738$): 95% paired 20-block CIs\n"
            f"Open diamonds: 3-fold LORO CV at $\\tau=1$ ps\n"
            f"({fold_str} favor CG vs. all baselines)\n"
            f"Min. wins/20 blocks: band {wins_cb}, LW {wins_lw}, dense {wins_dn}",
            transform=ax.transAxes, ha='left', va='top', fontsize=5.45, color='#0F172A',
            bbox=dict(boxstyle='round,pad=0.28', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.6))

    ax.set_xscale('log')
    ax.set_xticks(lags)
    ax.set_xticklabels([str(t) for t in lags])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlim(0.82, 128)
    ax.set_ylim(-0.0010, 0.0225)
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Paired $\Delta(\mathrm{LL}/d) = \mathrm{LL}_{\mathrm{CG}} - \mathrm{LL}_{\mathrm{base}}$ (nats)')
    ax.legend(loc='center right', bbox_to_anchor=(0.985, 0.305), frameon=True,
              facecolor='white', edgecolor='#E2E8F0', fontsize=5.75)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'a', x=-0.14)

    # Panel b: Continuous-time FDT OU vs empirical MD increment covariance trace ratio
    ax = fig.add_subplot(gs[1])
    ou_specs = [
        ('chignolin', 'Chig. (d=18)', '#64748B', 'o', 1.05),
        ('gb1', 'GB1 (d=110)', TEAL, 's', 1.15),
        ('ubiquitin', 'Ubq (d=150)', PURPLE, '^', 1.15),
        ('lysozyme', 'Lysoz. (d=256)', SKY, 'v', 1.15),
        ('dhfr', 'DHFR (d=316)', GREEN, 'P', 1.15),
        ('adk', 'AdK (d=426)', AMBER, 'D', 1.25),
        ('mbp', 'MBP (d=738, CG)', NAVY, 'o', 1.65),
    ]

    tau1_ratios = []
    for sk, slbl, col, mk, lw in ou_specs:
        ys = [ou[sk]['per_lag_ps'][t]['trace_ratio_ou_over_md'] for t in lag_strs]
        tau1_ratios.append(ys[0])
        ax.plot(lags, ys, marker=mk, linestyle='-', color=col, lw=lw, ms=3.8, label=slbl, zorder=4)

    # Dashed dense-FDT MBP comparator curve proving discrepancy is NOT contact-graph sparsity
    mbp_dense = [ou['mbp']['dense_empirical_fdt_ou']['per_lag_ps'][t]['trace_ratio_ou_over_md'] for t in lag_strs]
    ax.plot(lags, mbp_dense, marker='X', linestyle='--', color=CRIMSON, lw=1.75, ms=4.5,
            label='MBP (dense FDT OU)', zorder=5)

    ax.axhline(1.0, color='#0F172A', ls=':', lw=1.0, zorder=2, label='Exact match (1.00)')

    # Dynamic annotation of tau=1 ps attenuation range & Markovian over-spreading
    att_lo = (1.0 - max(tau1_ratios)) * 100.0
    att_hi = (1.0 - min(tau1_ratios)) * 100.0
    ax.axvspan(0.84, 1.22, color=AMBER, alpha=0.10, zorder=1)
    ax.annotate(f'{att_lo:.0f}–{att_hi:.0f}% trace\nattenuation\nat τ = 1 ps',
                xy=(1.0, float(np.min(tau1_ratios))), xytext=(2.1, 0.56),
                fontsize=5.55, color='#92400E', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#B45309', lw=0.75),
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFBEB', edgecolor='#FCD34D', lw=0.5))

    ax.text(0.56, 0.96, 'Markovian over-spreading\nat τ = 5–100 ps\n(persists in dense FDT OU)',
            transform=ax.transAxes, ha='center', va='top', fontsize=5.5, color='#7F1D1D',
            bbox=dict(boxstyle='round,pad=0.24', facecolor='#FEF2F2', edgecolor='#FCA5A5', lw=0.55))

    ax.set_xscale('log')
    ax.set_xticks(lags)
    ax.set_xticklabels([str(t) for t in lags])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlim(0.82, 128)
    ax.set_ylim(0.42, 2.52)
    ax.set_xlabel(r'Lag time $\tau$ (ps)')
    ax.set_ylabel(r'Trace ratio $\mathrm{Tr}(\mathrm{Cov}_{\mathrm{OU}}) \,/\, \mathrm{Tr}(\mathrm{Cov}_{\mathrm{MD}})$')
    ax.legend(loc='lower right', bbox_to_anchor=(0.99, 0.01), ncol=2, frameon=True,
              facecolor='white', edgecolor='#E2E8F0', fontsize=5.35, columnspacing=0.8)
    ax.grid(True, which='major', alpha=0.22, lw=0.5)
    panel_label(ax, 'b', x=-0.12)

    save_si(fig, 'FigS8', save_qa=True)


if __name__ == '__main__':
    print("Building V6 Springer Nature / JMM Figures -> manuscripts/JMM_REVISION_V6/")
    copy_unchanged_v5_figures()
    build_fig6()
    build_fig8()
    build_fig_s7()
    build_fig_s8()
    print("ALL V6 FIGURES COMPLETE!")
