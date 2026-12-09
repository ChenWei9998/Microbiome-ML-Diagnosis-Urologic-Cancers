"""Generate Figures 1-4 strictly preserving the original R/ggplot2 visual style of the manuscript."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from PIL import Image
try:
    from sklearn.metrics import roc_curve
except ImportError:
    def roc_curve(y_true, y_score):
        y_true = np.asarray(y_true, dtype=int)
        y_score = np.asarray(y_score, dtype=float)
        desc = np.argsort(y_score, kind='mergesort')[::-1]
        y_score = y_score[desc]
        y_true = y_true[desc]
        distinct = np.where(np.diff(y_score))[0]
        t_idxs = np.r_[distinct, y_true.size - 1]
        tps = np.r_[0, np.cumsum(y_true)[t_idxs]]
        fps = np.r_[0, 1 + t_idxs - tps[1:]]
        thresholds = np.r_[np.inf, y_score[t_idxs]]
        opt = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps, thresholds = fps[opt], tps[opt], thresholds[opt]
        return fps / fps[-1], tps / tps[-1], thresholds

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
DEFAULT_OUT = ROOT.parent / '01_投稿终稿与图表' / 'figures'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (DEFAULT_OUT if DEFAULT_OUT.parent.exists() else ROOT / 'figures')
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8.5,
    'axes.linewidth': 0.85,
    'axes.edgecolor': '#000000',
    'xtick.color': '#000000',
    'ytick.color': '#000000',
    'text.color': '#000000',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Exact colors sampled from original manuscript Figures 1-4
GG_CYAN = '#1db5b8'      # Healthy Controls (HC)
GG_SALMON = '#eb746a'    # Cancer group (RCC / BLCA)
GG_VOL_RED = '#e71519'   # Volcano significant & RCC ROC curve
GG_VOL_GREY = '#b3b3b3'  # Volcano non-significant
GG_TILE_BLUE = '#447caa' # Microbe usage 'Used'
GG_BLCA_ORANGE = '#d76137'  # BLCA ROC curve
GG_DIAG_NAVY = '#253b6e'    # ROC diagonal dashed line

MODEL_ROC_ORDER = [
    'Decision tree', 'Linear SVM', 'Logistic regression', 'Naive Bayes',
    'Neural network', 'Radial SVM', 'Random forest', 'XGBoost',
]
MODEL_USAGE_ROWS = [
    'Naive Bayes', 'Decision tree', 'XGBoost', 'Neural network',
    'Random forest', 'Radial SVM', 'Linear SVM', 'Logistic regression',
]
MODEL_HM_X = [
    'Logistic regression', 'Linear SVM', 'Naive Bayes', 'Radial SVM',
    'Decision tree', 'Random forest', 'XGBoost', 'Neural network',
]
ORIG_MODEL_NAMES = {
    'Decision tree': 'Decision_tree',
    'Linear SVM': 'Linear_SVM',
    'Logistic regression': 'Logistic',
    'Naive Bayes': 'Naive_Bayes',
    'Neural network': 'Neural_network',
    'Radial SVM': 'Radial_SVM',
    'Random forest': 'Random_forest',
    'XGBoost': 'XGBoost',
}


def clean_genus(name: str) -> str:
    return name.replace('g__', '').replace(';', '').strip()


def fmt_box_p(p: float) -> str:
    if p < 0.0001:
        return '< 0.0001'
    if p < 0.001:
        return f'{p:.5f}'
    return f'{p:.3f}'


def save_fig(fig: plt.Figure, idx: int) -> None:
    pdf_path = OUT / f'Figure{idx}.pdf'
    png_path = OUT / f'Figure{idx}.png'
    tif_path = OUT / f'Figure{idx}.tif'
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    im = Image.open(png_path).convert('RGB')
    im.save(tif_path, compression='tiff_lzw', dpi=(300, 300))
    plt.close(fig)


def plot_figure1() -> None:
    alpha_vals = pd.read_csv(RES / 'alpha_values.csv')
    alpha_stats = pd.read_csv(RES / 'alpha_stats.csv')
    ord_df = pd.read_csv(RES / 'ordination.csv')
    beta_stats = pd.read_csv(RES / 'beta_stats.csv')

    # Match original 1268x1281 (~1:1.01) aspect ratio
    fig = plt.figure(figsize=(7.6, 7.7))
    gs_top = fig.add_gridspec(2, 3, left=0.075, right=0.98, top=0.955, bottom=0.455, hspace=0.34, wspace=0.35)
    gs_bot = fig.add_gridspec(1, 2, left=0.085, right=0.98, top=0.375, bottom=0.065, wspace=0.26)

    fig.text(0.008, 0.985, 'A', fontsize=14, va='top', ha='left')
    fig.text(0.008, 0.415, 'B', fontsize=14, va='top', ha='left')

    cohorts = [('RCC', 'RCC'), ('BLCA', 'BLCA')]
    metrics = ['Chao1', 'Shannon', 'Simpson']

    for r_idx, (cohort, case_lbl) in enumerate(cohorts):
        for c_idx, metric in enumerate(metrics):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            sub = alpha_vals[(alpha_vals.cohort == cohort) & (alpha_vals['index'] == metric)]
            v0 = sub[sub.case == 0]['value'].to_numpy(float)
            v1 = sub[sub.case == 1]['value'].to_numpy(float)

            # Consistent left=HC (cyan), right=Cancer (salmon) per Reviewer 5 Specific Comment 1
            for pos, vals, fill_col in [(0, v0, GG_CYAN), (1, v1, GG_SALMON)]:
                ax.boxplot(
                    vals, positions=[pos], widths=0.62, showfliers=False, showcaps=False, patch_artist=True,
                    boxprops=dict(facecolor=fill_col, edgecolor='#333333', linewidth=0.85),
                    medianprops=dict(color='#333333', linewidth=1.8),
                    whiskerprops=dict(color='#333333', linewidth=0.85),
                )
                rng = np.random.default_rng(200 + r_idx * 10 + c_idx * 2 + pos)
                jitter = rng.uniform(-0.18, 0.18, size=len(vals))
                ax.scatter(pos + jitter, vals, s=5.5, color='#000000', edgecolors='none', zorder=4)

            all_v = np.concatenate([v0, v1])
            vmin, vmax = float(all_v.min()), float(all_v.max())
            span = max(vmax - vmin, 1e-3)
            y_top = vmax + 0.12 * span
            y_leg = 0.045 * span
            ax.plot([0, 0, 1, 1], [y_top - y_leg, y_top, y_top, y_top - y_leg], color='#000000', lw=0.85)
            pval = float(alpha_stats[(alpha_stats.cohort == cohort) & (alpha_stats['index'] == metric)]['p'].iloc[0])
            ax.text(0.5, y_top - 0.015 * span, fmt_box_p(pval), ha='center', va='top', fontsize=8.0)

            ax.set_ylim(vmin - 0.06 * span, vmax + 0.18 * span)
            ax.set_xlim(-0.6, 1.6)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['HC', case_lbl], fontsize=8.5)
            ax.set_ylabel(metric, fontsize=9.0)
            ax.tick_params(length=2.5, labelsize=8.0)

    for c_idx, (cohort, case_lbl) in enumerate(cohorts):
        ax = fig.add_subplot(gs_bot[0, c_idx])
        sub = ord_df[ord_df.cohort == cohort]
        b_row = beta_stats[beta_stats.cohort == cohort].iloc[0]

        for cls, col, lbl in [(0, GG_CYAN, 'HC'), (1, GG_SALMON, case_lbl)]:
            pts = sub[sub.case == cls]
            ax.scatter(pts.PC1, pts.PC2, s=16, color=col, edgecolors='none', label=lbl)

        ymin_b, ymax_b = float(sub.PC2.min()), float(sub.PC2.max())
        yspan_b = max(ymax_b - ymin_b, 0.1)
        ax.set_ylim(ymin_b - 0.07 * yspan_b, ymax_b + 0.22 * yspan_b)

        ax1 = float(sub.axis1_fraction.iloc[0]) * 100.0
        ax2 = float(sub.axis2_fraction.iloc[0]) * 100.0
        ax.set_xlabel(f'PCoA1({ax1:.2f}%)', fontsize=9.0)
        ax.set_ylabel(f'PCoA2({ax2:.2f}%)', fontsize=9.0)
        p_beta = float(b_row.p)
        p_str = f'{p_beta:.4f}' if p_beta < 0.01 else f'{p_beta:.3f}'
        ax.text(0.04, 0.96, f'{case_lbl}\nP = {p_str}\nF = {b_row.pseudo_F:.2f}',
                transform=ax.transAxes, ha='left', va='top', fontsize=8.5, linespacing=1.25)
        ax.legend(loc='upper right', frameon=False, fontsize=8.0, handletextpad=0.2, markerscale=1.1)
        ax.tick_params(length=2.5, labelsize=8.0)

    save_fig(fig, 1)


def plot_figure2() -> None:
    diff = pd.read_csv(RES / 'genus_differences.csv')
    # Match original two-class ggplot2 volcano style with clean room for both right-hand legends
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.85))
    fig.subplots_adjust(left=0.058, right=0.885, bottom=0.14, top=0.88, wspace=0.54)

    fig.text(0.008, 0.975, 'A', fontsize=14, va='top', ha='left')
    fig.text(0.492, 0.975, 'B', fontsize=14, va='top', ha='left')

    # Non-overlapping label offsets for RCC matching original red ggplot2 text style
    rcc_offsets = {
        'Cutibacterium': (6, -1, 'left'),
        'Burkholderia': (5, -8, 'left'),
        'Sphingomonas_L_486704': (-5, 6, 'right'),
        'Haemophilus_D_735815': (-6, 3, 'right'),
        'Corynebacterium': (-6, -8, 'right'),
        'Phascolarctobacterium_A': (-6, 5, 'right'),
        'Brevundimonas': (-4, 8, 'right'),
        'Paracoccus': (-6, 0, 'right'),
        'Pseudomonas_E_647464': (-16, -6, 'right'),
        'CAG-269': (-3, 5, 'right'),
        'Streptococcus': (-5, -6, 'right'),
        'Acinetobacter': (-5, 0, 'right'),
        'Lawsonibacter': (-6, -1, 'right'),
        'Copromonas': (5, 0, 'left'),
        'Enterocloster': (5, 0, 'left'),
        'Ventrimonas': (5, 0, 'left'),
        'Faecalimonas': (5, 0, 'left'),
        'Alloprevotella': (5, -2, 'left'),
    }

    for ax, cohort, title_txt in [(axes[0], 'RCC', 'RCC'), (axes[1], 'BLCA', 'BLCA')]:
        sub = diff[diff.cohort == cohort].copy()
        sub['y'] = -np.log10(np.clip(sub.q_BH.to_numpy(float), 1e-12, 1.0))
        sub['clean'] = sub.genus.map(clean_genus)

        sig = sub.significant.to_numpy(bool)
        ax.axhline(-np.log10(0.05), color='#000000', ls=(0, (5, 5)), lw=1.0, zorder=2)
        ax.axvline(-1.0, color='#000000', ls=(0, (5, 5)), lw=1.0, zorder=2)
        ax.axvline(1.0, color='#000000', ls=(0, (5, 5)), lw=1.0, zorder=2)

        ax.scatter(sub.loc[~sig, 'log2FC'], sub.loc[~sig, 'y'], s=10, color=GG_VOL_GREY, edgecolors='none', zorder=1)
        ax.scatter(sub.loc[sig, 'log2FC'], sub.loc[sig, 'y'], s=12, color=GG_VOL_RED, edgecolors='none', zorder=3)

        ax.set_title(title_txt, loc='left', fontsize=9.5, pad=4)
        ax.set_xlabel('log2(Fold Change)', fontsize=9.0)
        ax.set_ylabel('−log10(adjusted p-value)', fontsize=9.0)
        ax.tick_params(length=2.5, labelsize=8.0)

        if cohort == 'RCC':
            ax.set_xlim(-14.2, 6.8)
            ax.set_ylim(-0.25, 7.85)
            for gname, (dx, dy, ha_val) in rcc_offsets.items():
                row = sub[sub.clean == gname].iloc[0]
                ax.annotate(
                    gname, (row.log2FC, row.y), xytext=(dx, dy), textcoords='offset points',
                    ha=ha_val, va='center', fontsize=5.8, color=GG_VOL_RED,
                )
        else:
            ax.set_xlim(-6.8, 8.8)
            ax.set_ylim(-0.06, 1.68)
            row = sub[sub.clean == 'Enterococcus_A'].iloc[0]
            ax.annotate(
                'Enterococcus_A (FDR p = 0.032)', (row.log2FC, row.y),
                xytext=(0, 6), textcoords='offset points',
                ha='center', va='bottom', fontsize=6.8, color=GG_VOL_RED,
            )

        leg_handles = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor=GG_VOL_GREY, markersize=4.5, label='Not significant'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor=GG_VOL_RED, markersize=4.5, label='Significant'),
        ]
        ax.legend(handles=leg_handles, loc='center left', bbox_to_anchor=(1.01, 0.50),
                  frameon=False, fontsize=7.0, handletextpad=0.2)

    save_fig(fig, 2)


def draw_orig_style_workflow(ax: plt.Axes) -> None:
    """Match original Figure 3A pastel boxes (#ced797, #48abb1, #b1b1d8, #e0a2c5) and layout."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Left top & bottom rounded capsules
    b_top = FancyBboxPatch((0.055, 0.62), 0.15, 0.24, boxstyle='round,pad=0.02,rounding_size=0.06',
                           facecolor='#ced797', edgecolor='#000000', linewidth=0.9)
    b_bot = FancyBboxPatch((0.055, 0.10), 0.15, 0.24, boxstyle='round,pad=0.02,rounding_size=0.06',
                           facecolor='#48abb1', edgecolor='#000000', linewidth=0.9)
    ax.add_patch(b_top)
    ax.add_patch(b_bot)
    ax.text(0.13, 0.74, 'Microbial\ncomposition', ha='center', va='center', fontsize=8.5)
    ax.text(0.13, 0.48, '×', ha='center', va='center', fontsize=11)
    ax.text(0.13, 0.22, 'Healthy / Cancer\nstatus', ha='center', va='center', fontsize=8.2)

    # Center purple-lavender rectangle (fixing original "Decison tree" typo & noting fold-internal CV)
    b_mid = FancyBboxPatch((0.30, 0.16), 0.37, 0.64, boxstyle='square,pad=0.0',
                           facecolor='#b1b1d8', edgecolor='#000000', linewidth=0.9)
    ax.add_patch(b_mid)
    ax.text(0.485, 0.71, 'Machine learning model (80:20 split & 5×3 CV)', ha='center', va='center', fontsize=8.2)
    left_models = 'Decision tree\nLinear SVM\nLogistic\nNaive Bayes'
    right_models = 'Neural network\nRadial SVM\nRandom forest\nXGBoost'
    ax.text(0.395, 0.41, left_models, ha='center', va='center', fontsize=8.0, linespacing=1.35)
    ax.text(0.575, 0.41, right_models, ha='center', va='center', fontsize=8.0, linespacing=1.35)

    # Right pink rounded capsule
    b_right = FancyBboxPatch((0.76, 0.34), 0.16, 0.26, boxstyle='round,pad=0.02,rounding_size=0.06',
                             facecolor='#e0a2c5', edgecolor='#000000', linewidth=0.9)
    ax.add_patch(b_right)
    ax.text(0.84, 0.47, 'AUROC &\nAccuracy', ha='center', va='center', fontsize=8.5)

    # Crisp black arrows matching original
    ax.annotate('', xy=(0.285, 0.47), xytext=(0.23, 0.47), arrowprops=dict(arrowstyle='->', lw=1.0, color='#000000'))
    ax.annotate('', xy=(0.74, 0.47), xytext=(0.685, 0.47), arrowprops=dict(arrowstyle='->', lw=1.0, color='#000000'))


def plot_ml_figure(task: str, fig_idx: int) -> None:
    perf = pd.read_csv(RES / 'performance.csv')
    pred = pd.read_csv(RES / 'predictions.csv')
    sel = pd.read_csv(RES / 'selected_features.csv')
    pair = pd.read_csv(RES / 'paired_model_auc.csv')

    is_rcc = task == 'RCC'
    roc_col = GG_VOL_RED if is_rcc else GG_BLCA_ORANGE
    fig = plt.figure(figsize=(8.2, 10.3 if is_rcc else 8.1))

    if is_rcc:
        gs_wf = fig.add_gridspec(1, 1, left=0.03, right=0.97, top=0.975, bottom=0.815)
        gs_roc = fig.add_gridspec(2, 4, left=0.06, right=0.985, top=0.770, bottom=0.415, hspace=0.46, wspace=0.33)
        gs_bot = fig.add_gridspec(1, 2, left=0.115, right=0.925, top=0.335, bottom=0.095, width_ratios=[1.15, 1.0], wspace=0.48)
        fig.text(0.010, 0.988, 'A', fontsize=13.5, va='top')
        fig.text(0.010, 0.802, 'B', fontsize=13.5, va='top')
        fig.text(0.010, 0.365, 'C', fontsize=13.5, va='top')
        fig.text(0.515, 0.365, 'D', fontsize=13.5, va='top')
        draw_orig_style_workflow(fig.add_subplot(gs_wf[0, 0]))
    else:
        gs_roc = fig.add_gridspec(2, 4, left=0.06, right=0.985, top=0.950, bottom=0.505, hspace=0.46, wspace=0.33)
        gs_bot = fig.add_gridspec(1, 2, left=0.115, right=0.925, top=0.405, bottom=0.115, width_ratios=[1.15, 1.0], wspace=0.48)
        fig.text(0.010, 0.982, 'A', fontsize=13.5, va='top')
        fig.text(0.010, 0.442, 'B', fontsize=13.5, va='top')
        fig.text(0.515, 0.442, 'C', fontsize=13.5, va='top')

    p_hold = perf[(perf.task == task) & (perf.design == 'fixed_holdout')].set_index('model')
    p_nest = perf[(perf.task == task) & (perf.design == 'development_nested')].set_index('model')
    pr_hold = pred[(pred.task == task) & (pred.design == 'fixed_holdout')]

    # 2x4 ROC panels matching original ggplot2 theme_bw()
    for idx, mname in enumerate(MODEL_ROC_ORDER):
        r, c = divmod(idx, 4)
        ax = fig.add_subplot(gs_roc[r, c])
        sub_p = pr_hold[pr_hold.model == mname].sort_values('sample_id')
        fpr, tpr, _ = roc_curve(sub_p.case, sub_p.score)

        ax.set_axisbelow(True)
        ax.grid(True, which='major', color='#ebebeb', lw=0.6)
        ax.plot([0, 1], [0, 1], ls='--', lw=0.85, color=GG_DIAG_NAVY, zorder=2)
        ax.plot(fpr, tpr, lw=1.8, color=roc_col, zorder=3)

        h_auc = float(p_hold.loc[mname, 'auc'])
        h_acc = float(p_hold.loc[mname, 'accuracy']) * 100.0
        n_auc = float(p_nest.loc[mname, 'auc'])

        ax.set_title(f'{ORIG_MODEL_NAMES[mname]} (AUC = {h_auc:.3f})', loc='left', fontsize=7.5, pad=3.5)
        ax.text(0.96, 0.06, f'Acc = {h_acc:.1f}%\nCV AUC = {n_auc:.3f}',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=5.8, color='#222222')
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ticks_4 = [0.00, 0.25, 0.50, 0.75, 1.00]
        ax.set_xticks(ticks_4)
        ax.set_yticks(ticks_4)
        ax.set_xticklabels(['0.00', '0.25', '0.50', '0.75', '1.00'], fontsize=6.2)
        ax.set_yticklabels(['0.00', '0.25', '0.50', '0.75', '1.00'], fontsize=6.2)
        ax.set_xlabel('False Positive Rate', fontsize=7.0, labelpad=2)
        ax.set_ylabel('True Positive Rate' if c == 0 else '', fontsize=7.0, labelpad=2)
        ax.tick_params(length=2.0)

    # Microbe Usage Matrix matching original Panel C / B
    ax_mat = fig.add_subplot(gs_bot[0, 0])
    sel_t = sel[sel.task == task].copy()
    sel_t['clean'] = sel_t.genus.map(clean_genus)
    genera_order = sel_t['clean'].value_counts().index.tolist()

    mat = np.zeros((len(MODEL_USAGE_ROWS), len(genera_order)), dtype=int)
    for r_i, mname in enumerate(MODEL_USAGE_ROWS):
        used_set = set(sel_t[sel_t.model == mname]['clean'])
        for c_i, gname in enumerate(genera_order):
            mat[r_i, c_i] = 1 if gname in used_set else 0

    cmap_tile = ListedColormap(['#ffffff', GG_TILE_BLUE])
    ax_mat.imshow(mat, cmap=cmap_tile, aspect='auto', vmin=0, vmax=1)
    ax_mat.set_xticks(np.arange(-0.5, len(genera_order), 1), minor=True)
    ax_mat.set_yticks(np.arange(-0.5, len(MODEL_USAGE_ROWS), 1), minor=True)
    ax_mat.grid(which='minor', color='#ffffff', linestyle='-', linewidth=0.8)
    ax_mat.tick_params(which='minor', bottom=False, left=False)

    ax_mat.set_xticks(range(len(genera_order)))
    ax_mat.set_xticklabels(genera_order, rotation=45, ha='right', fontsize=5.6)
    ax_mat.set_yticks(range(len(MODEL_USAGE_ROWS)))
    ax_mat.set_yticklabels([ORIG_MODEL_NAMES[m] for m in MODEL_USAGE_ROWS], fontsize=6.8)
    ax_mat.set_ylabel('Machine Learning Models', fontsize=7.5)
    ax_mat.set_title('Microbe Usage Across Machine Learning Models', fontsize=7.8, pad=5)
    ax_mat.tick_params(length=2.0)
    legend_tiles = [
        Patch(facecolor='#ffffff', edgecolor='#cccccc', label='Not used'),
        Patch(facecolor=GG_TILE_BLUE, edgecolor='none', label='Used'),
    ]
    ax_mat.legend(handles=legend_tiles, loc='center left', bbox_to_anchor=(1.01, 0.42),
                  frameon=False, fontsize=6.5, handlelength=1.1, handleheight=1.1)

    # DeLong P-value Heatmap matching original frameless bottom-left-to-top-right diagonal style
    ax_hm = fig.add_subplot(gs_bot[0, 1])
    pair_t = pair[(pair.task == task) & (pair.design == 'fixed_holdout')]
    n_m = len(MODEL_HM_X)
    model_hm_y = MODEL_HM_X[::-1]  # Top-to-bottom reversed so diagonal runs bottom-left to top-right!
    pmat = np.ones((n_m, n_m), dtype=float)
    for r_i, my in enumerate(model_hm_y):
        for c_i, mx in enumerate(MODEL_HM_X):
            if my == mx:
                pmat[r_i, c_i] = 1.0
            else:
                hit = pair_t[((pair_t.left == my) & (pair_t.right == mx)) | ((pair_t.left == mx) & (pair_t.right == my))]
                pv = float(hit.p_delong.iloc[0]) if len(hit) and pd.notna(hit.p_delong.iloc[0]) else 1.0
                pmat[r_i, c_i] = pv

    cmap_hm = LinearSegmentedColormap.from_list('orig_gnbu', ['#f3f8ea', '#bce2cb', '#68b9b8', '#2a83b2', '#155696'])
    im = ax_hm.imshow(pmat, cmap=cmap_hm, vmin=0.0, vmax=1.0, aspect='equal')
    for sp in ax_hm.spines.values():
        sp.set_visible(False)
    ax_hm.set_xticks(np.arange(-0.5, n_m, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_m, 1), minor=True)
    ax_hm.grid(which='minor', color='#ffffff', linestyle='-', linewidth=1.2)
    ax_hm.tick_params(which='minor', bottom=False, left=False)
    ax_hm.tick_params(which='major', length=0)

    ax_hm.set_xticks(range(n_m))
    ax_hm.set_xticklabels([ORIG_MODEL_NAMES[m] for m in MODEL_HM_X], rotation=45, ha='right', fontsize=6.6)
    ax_hm.set_yticks(range(n_m))
    ax_hm.set_yticklabels([ORIG_MODEL_NAMES[m] for m in model_hm_y], fontsize=6.6)

    for r_i, my in enumerate(model_hm_y):
        for c_i, mx in enumerate(MODEL_HM_X):
            if my != mx and pmat[r_i, c_i] < 0.05:
                ax_hm.text(c_i, r_i, f'{pmat[r_i, c_i]:.3f}', ha='center', va='center', fontsize=6.0, color='#000000')

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.045, pad=0.04, ticks=[0.00, 0.25, 0.50, 0.75, 1.00])
    cbar.outline.set_visible(False)
    cbar.ax.set_title('p value', fontsize=6.8, pad=5, loc='left')
    cbar.ax.set_yticklabels(['0.00', '0.25', '0.50', '0.75', '1.00'], fontsize=6.0)
    cbar.ax.tick_params(length=1.5)

    save_fig(fig, fig_idx)


if __name__ == '__main__':
    plot_figure1()
    plot_figure2()
    plot_ml_figure('RCC', 3)
    plot_ml_figure('BLCA', 4)
    print(f'Original-style Figures 1-4 successfully written to {OUT}')
