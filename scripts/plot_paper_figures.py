#!/usr/bin/env python3
"""Create publication-style figures for ttHH DNN analyses.
Run from any directory: python scripts/plot_paper_figures.py
"""
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'Nimbus Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams.update({
    'font.size': 20,
    'axes.titlesize': 30,
    'axes.labelsize': 26,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 19,
    'axes.linewidth': 1.6,
    'savefig.dpi': 600,
})

BLUE = '#0047FF'
RED = '#FF1E1E'
GREEN = '#138A36'
GRAY = '#444444'
SHADE_ALPHA = 0.20


def finish(fig, ax, basename):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', direction='out', length=6, width=1.4)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.17, top=0.87)
    for ext in ('png', 'pdf'):
        path = OUT_DIR / f'{basename}.{ext}'
        fig.savefig(path, dpi=600, bbox_inches='tight')
        print('Saved:', path)
    plt.close(fig)


def plot_fig1():
    with (ROOT / 'results/dnn_allpairs/comparison.json').open() as f:
        models = json.load(f)['models']
    keys = ['A_basic', 'B_bb_pairs', 'C_all_pairs']
    labels = ['Baseline\n(8 features)', '+ b-jet pairs\n(14 features)', 'All-pairs\n(20 features)']
    aucs = [float(models[key]['ttHH_auc']) for key in keys]

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(keys))
    bars = ax.bar(x, aucs, width=0.62, color=[BLUE, '#5973BA', RED], edgecolor='black', linewidth=1.5)
    for rect, value in zip(bars, aucs):
        ax.text(rect.get_x() + rect.get_width()/2, value + 0.0015,
                f'{value:.4f}', ha='center', va='bottom', fontsize=22)
    ax.set_xticks(x, labels)
    ax.set_ylabel('ttHH one-vs-rest ROC-AUC', labelpad=13)
    ax.set_title('Classification Performance by Feature Set', pad=18)
    ax.set_ylim(0.90, 0.965)
    ax.set_yticks(np.arange(0.90, 0.961, 0.01))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='y', alpha=SHADE_ALPHA)
    ax.set_axisbelow(True)
    finish(fig, ax, 'Fig1_feature_comparison')


def plot_fig2():
    with (ROOT / 'results/dnn_multiplicity/multiplicity_auc.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    selections = ['nB=2,nNonB=2', 'nB=2,nNonB=3', 'nB=2,nNonB=4', 'nB=3,nNonB=2']
    selected = []
    for s in selections:
        hits = [r for r in rows if r['selection'] == s and r['background'] == 'HH+ttbar']
        if len(hits) != 1:
            raise ValueError(f'Expected one row for {s} and HH+ttbar, got {len(hits)}')
        selected.append(hits[0])
    baseline = [float(r['auc_basic']) for r in selected]
    allpairs = [float(r['auc_allpairs']) for r in selected]
    x = np.arange(len(selected))
    width = 0.36
    fig, ax = plt.subplots(figsize=(14, 8))
    b1 = ax.bar(x-width/2, baseline, width, label='Baseline (8 features)', color=BLUE,
                edgecolor='black', linewidth=1.4)
    b2 = ax.bar(x+width/2, allpairs, width, label='All-pairs (20 features)', color=RED,
                edgecolor='black', linewidth=1.4)
    for bars in (b1, b2):
        for rect in bars:
            ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+0.003,
                    f'{rect.get_height():.3f}', ha='center', va='bottom', fontsize=18)
    ax.set_xticks(x, ['(2, 2)', '(2, 3)', '(2, 4)', '(3, 2)'])
    ax.set_xlabel('(Number of b-jets, number of non-b-jets)', labelpad=12)
    ax.set_ylabel('ttHH one-vs-rest ROC-AUC', labelpad=13)
    ax.set_title('Performance at Fixed Jet Multiplicities', pad=18)
    ax.set_ylim(0.75, 0.97)
    ax.set_yticks(np.arange(0.75, 0.951, 0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='y', alpha=SHADE_ALPHA)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, fontsize=19)
    finish(fig, ax, 'Fig2_fixed_multiplicity')


def plot_fig3():
    with (ROOT / 'results/dnn_weighted_efficiency/fullmc_efficiency.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(14, 8))
    for sample, color in [('ttHH', BLUE), ('HH', RED), ('ttbar', GREEN)]:
        r = sorted((item for item in rows if item['sample'] == sample),
                   key=lambda item: float(item['threshold']))
        if len(r) != 4:
            raise ValueError(f'{sample}: expected four evaluated thresholds, got {len(r)}')
        thresholds = np.array([float(item['threshold']) for item in r])
        passing = 100 * np.array([float(item['weighted_eff']) for item in r])
        ax.plot(thresholds, passing, 'o-', color=color, linewidth=2.8,
                markersize=9, label=sample)
    ax.axvline(0.561638, color=GRAY, linestyle='--', linewidth=2.5,
               label='Test-set 80% target')
    ax.set_xlabel('ttHH DNN score threshold', labelpad=12)
    ax.set_ylabel('Generator-weighted passing efficiency (%)', labelpad=13)
    ax.set_title('Generator-Weighted Selection Efficiency', pad=18)
    ax.set_yscale('log')
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.1, 120)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major', alpha=SHADE_ALPHA)
    ax.grid(which='minor', axis='y', alpha=0.10)
    ax.legend(loc='lower left', frameon=False, fontsize=19)
    finish(fig, ax, 'Fig3_weighted_efficiency')


if __name__ == '__main__':
    plot_fig1()
    plot_fig2()
    plot_fig3()
