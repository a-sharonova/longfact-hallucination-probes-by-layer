from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'runs' / 'figures'
NAVY = '#304C89'
TEAL = '#087F8C'
INK = '#172B4D'
SLATE = '#415573'
GRID = '#DFE7F1'
LAYER_BAND = '#C6D4EC'
WHITE = '#FFFFFF'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 13,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': SLATE,
    'ytick.color': SLATE,
    'axes.titleweight': 'bold',
    'figure.facecolor': WHITE,
    'axes.facecolor': WHITE,
    'savefig.facecolor': WHITE,
})

METRICS = (
    ('auroc', 'auroc_ci_low', 'auroc_ci_high', 'AUROC'),
    ('recall_at_fpr_10', 'recall_ci_low', 'recall_ci_high', 'Recall at FPR ≤ 10%'),
)


def heading(fig, title, subtitle, left=.075, title_size=24):
    fig.text(left, .965, title, va='top', fontsize=title_size, weight='bold')
    fig.text(left, .899, subtitle, va='top', fontsize=13, color=SLATE)


def clean_axes(ax, grid_axis='y', ticksize=14):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=ticksize, pad=6)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=.85)


def layer_panel(ax, data, metric_index):
    metric, lower, upper, _ = METRICS[metric_index]
    clean_axes(ax)
    ax.fill_between(data.index, data[lower], data[upper],
                    facecolor=LAYER_BAND, edgecolor='none', linewidth=0)
    ax.plot(data.index, data[metric], color=NAVY, lw=2.0,
            marker='o', ms=3.1, markeredgewidth=0, zorder=3)
    for block, color, marker in [(14, TEAL, 'D'), (30, INK, 'o')]:
        ax.axvline(block, color=color, lw=1.25, ls=(0, (3, 3)), alpha=.42, zorder=2)
        ax.plot(block, data.loc[block, metric], marker=marker, ms=9, color=color,
                markeredgecolor=WHITE, markeredgewidth=1.45, linestyle='none', zorder=4)

    ax.set(xlim=(-.65, 31.65), xticks=[0, 4, 8, 12, 16, 20, 24, 28, 31])
    if metric_index == 0:
        ax.set(ylim=(.585, .88), yticks=[.60, .65, .70, .75, .80, .85])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    else:
        ax.set(ylim=(.18, .62), yticks=[.20, .30, .40, .50, .60])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def layer_legend(fig):
    fig.legend(handles=[
        Line2D([], [], marker='D', color=TEAL, ls='none', ms=8, label='Block 14'),
        Line2D([], [], marker='o', color=INK, ls='none', ms=8, label='Block 30'),
        Patch(facecolor=LAYER_BAND, label='95% pointwise CI'),
    ], loc='upper left', bbox_to_anchor=(.075, .85), ncol=3, frameon=False,
        fontsize=13, handlelength=1.25, handletextpad=.42, columnspacing=1.5, borderaxespad=0)


def layer_footer(fig, left=.075):
    fig.text(left, .039, 'Intervals use 5,000 bootstrap resamples of whole responses.',
             color=SLATE, fontsize=12, va='center')


def save(fig, output_dir, name):
    fig.savefig(output_dir / name, dpi=280)
    plt.close(fig)


LAYER_TITLE = 'Probe performance across model layers'
LAYER_SUBTITLE = 'Llama 3.1 8B Instruct · LongFact test set · 989 responses · 18,362 entity spans'


def plot_stacked(data, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    fig.subplots_adjust(left=.105, right=.965, bottom=.14, top=.755, hspace=.38)
    heading(fig, LAYER_TITLE, LAYER_SUBTITLE)
    layer_legend(fig)
    for i, (ax, columns) in enumerate(zip(axes, METRICS)):
        layer_panel(ax, data, i)
        ax.set_title(columns[3], loc='left', fontsize=17, pad=9)
    axes[-1].set_xlabel('Transformer block (0-indexed)', fontsize=15, labelpad=8)
    layer_footer(fig)
    save(fig, output_dir, 'longfact_layers_en_stacked.png')


def pp(value):
    return f'{value:+.2f}'.replace('-', '−')


def plot_blocks(pair, timings, savings, output_dir):
    fig = plt.figure(figsize=(8.5, 8.8))
    heading(fig, 'The block 14 vs. block 30 trade-off', 'LongFact · Llama 3.1 8B Instruct')
    fig.text(.075, .838, 'Detection quality', fontsize=18, weight='bold', va='center')
    fig.legend(handles=[
        Line2D([], [], color=NAVY, lw=2.1, label='Simultaneous 95% CI'),
        Line2D([], [], color='#B9CAE7', lw=7.5, label='Pointwise 95% CI'),
    ], loc='upper left', bbox_to_anchor=(.075, .801), ncol=2, frameon=False,
        fontsize=12.5, handlelength=1.65, columnspacing=1.55, borderaxespad=0)

    ax = fig.add_axes([.28, .567, .435, .162])
    clean_axes(ax, grid_axis=None)
    ax.spines['bottom'].set(visible=True, color=GRID)
    ax.axvline(0, color='#93A1B6', lw=1.25, ls=(0, (3, 3)), zorder=1)
    transforms = ax.get_yaxis_transform()
    for y, label, key in [(1, 'AUROC', 'auroc'), (0, 'Recall at\nFPR ≤ 10%', 'recall_at_fpr_0_1')]:
        point = 100 * pair[f'{key}_delta']
        point_lo = 100 * pair[f'{key}_pointwise_95_low']
        point_hi = 100 * pair[f'{key}_pointwise_95_high']
        sim_lo = 100 * pair[f'{key}_simultaneous_95_low']
        sim_hi = 100 * pair[f'{key}_simultaneous_95_high']
        ax.hlines(y, point_lo, point_hi, color='#B9CAE7', lw=7.5, zorder=2)
        ax.errorbar(point, y, xerr=[[point - sim_lo], [sim_hi - point]], fmt='o',
                    color=NAVY, elinewidth=2.1, capsize=4, capthick=1.5, ms=6.5, zorder=3)
        ax.text((.075 - .28) / .435, y, label, transform=transforms,
                va='center', fontsize=14.5, weight='bold', linespacing=1.15)
        ax.text(1.10, y + .14, f'{pp(point)} pp', transform=transforms,
                va='center', fontsize=14.5)
        ax.text(1.10, y - .16, f'[{pp(sim_lo)}, {pp(sim_hi)}]', transform=transforms,
                va='center', fontsize=12.7, color=SLATE)
    lower = 100 * min(pair['auroc_simultaneous_95_low'], pair['recall_at_fpr_0_1_simultaneous_95_low'])
    upper = 100 * max(pair['auroc_simultaneous_95_high'], pair['recall_at_fpr_0_1_simultaneous_95_high'])
    ax.set(xlim=(min(-6.5, lower - .25), max(.7, upper + .25)), ylim=(-.34, 1.34), yticks=[])
    if ax.get_xlim() == (-6.5, .7):
        ax.set_xticks([-6, -4, -2, 0])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Block 14 minus block 30 (pp)', fontsize=13.5, labelpad=8)

    gpu = timings['gpu'].iat[0]
    fig.text(.075, .435, f'Runtime on {gpu}', fontsize=18, weight='bold', va='center')
    fig.text(.075, .404, '24 responses per split', fontsize=13, color=SLATE, va='center')
    fig.legend(handles=[Patch(facecolor=TEAL, label='Block 14'), Patch(facecolor=NAVY, label='Block 30')],
               loc='upper right', bbox_to_anchor=(.945, .425), ncol=2, frameon=False,
               fontsize=12.5, handlelength=1.2, columnspacing=1.25, borderaxespad=0)

    ax = fig.add_axes([.155, .145, .55, .205])
    clean_axes(ax, grid_axis=None)
    ax.spines['bottom'].set(visible=True, color=GRID)
    maximum = timings['total_seconds'].max()
    x_limit = 23 if 16 <= maximum <= 20 else maximum * 1.18
    for split, y in [('Train', 1), ('Test', 0)]:
        for block, dy, color in [(14, .18, TEAL), (30, -.18, NAVY)]:
            timing = timings.loc[f'{split.lower()}_{block}', 'total_seconds']
            ax.barh(y + dy, timing, height=.24, color=color, alpha=.65 if split == 'Train' else 1, zorder=2)
            ax.text(timing + .32 / 23 * x_limit, y + dy, f'{timing:.2f} s', va='center', fontsize=12.5)
        pct = savings.loc[split.lower(), 'total_saved_pct']
        ax.text(1.13, y, f'{pct:.1f}% less time', transform=ax.get_yaxis_transform(),
                va='center', fontsize=13.4, color=TEAL if split == 'Test' else SLATE,
                weight='bold' if split == 'Test' else 'normal')
    ax.set(xlim=(0, x_limit), ylim=(-.48, 1.48))
    if x_limit == 23:
        ax.set_xticks([0, 5, 10, 15, 20])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_yticks([1, 0], ['Train', 'Test'])
    ax.set_xlabel('Runtime (seconds)', fontsize=14, labelpad=8)

    fig.text(.075, .039, 'Timing excludes model loading and dataset preparation.', fontsize=12, color=SLATE)
    save(fig, output_dir, 'longfact_block14_vs30_en_large_text.png')


def render_figures(data_dir=RESULTS, output_dir=FIGURES):
    data = pd.read_csv(data_dir / 'longfact_layer_bootstrap_intervals.csv').set_index('block').sort_index()
    pairs = pd.read_csv(data_dir / 'longfact_layer_pairwise_bootstrap.csv')
    timings = pd.read_csv(data_dir / 'benchmark_timings.csv').set_index('mode')
    savings = pd.read_csv(data_dir / 'benchmark_savings.csv').set_index('split')
    pair = pairs.loc[(pairs.block_a == 14) & (pairs.block_b == 30)]
    assert data.index.tolist() == list(range(32))
    assert len(pair) == 1
    point = pair.iloc[0]
    for index, (metric, low, high, _) in enumerate(METRICS):
        key = ('auroc', 'recall_at_fpr_0_1')[index]
        assert abs(point[f'{key}_delta'] - (data.loc[14, metric] - data.loc[30, metric])) < 1e-7
        assert (data[low] <= data[high]).all()
    for split in ('train', 'test'):
        a, b = (timings.loc[f'{split}_{block}', 'total_seconds'] for block in (14, 30))
        assert round(100 * (1 - a / b), 1) == round(savings.loc[split, 'total_saved_pct'], 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_stacked(data, output_dir)
    plot_blocks(point, timings, savings, output_dir)


if __name__ == '__main__':
    render_figures()
