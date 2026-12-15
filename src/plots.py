"""Figures. Every function saves to `path` (if given), optionally shows, and closes the figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def _finish(fig, path, show):
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return path


def eda_rate_hist(per_b, path=None, show=False):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(per_b.to_numpy() * 100, bins=30, color='steelblue')
    ax.set(xlabel='anomalous hours per building (%)', ylabel='buildings', title='Anomaly rate per building')
    return _finish(fig, path, show)


def eda_heatmap(d, path=None, show=False):
    d = d.assign(hour=d['timestamp'].dt.hour, day=d['timestamp'].dt.dayofyear)
    piv = d.pivot_table(index='hour', columns='day', values='meter_reading')
    fig, ax = plt.subplots(figsize=(12, 3))
    im = ax.imshow(piv.to_numpy(), aspect='auto', cmap='viridis')
    fig.colorbar(im, ax=ax, label='meter reading')
    ax.set(xlabel='day (index)', ylabel='hour', title=f'Building {d["building_id"].iloc[0]}: reading by hour and day')
    return _finish(fig, path, show)


def eda_profiles(lab, path=None, show=False):
    z = lab.assign(z=lab['y'] - lab.groupby('building_id')['y'].transform('mean'),
                   how=lab['timestamp'].dt.dayofweek * 24 + lab['timestamp'].dt.hour)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    if 'primary_use' in z.columns:
        top = z['primary_use'].value_counts().head(5).index
        for u in top:
            ax.plot(z[z['primary_use'] == u].groupby('how')['z'].mean(), label=str(u), lw=1)
        ax.legend(fontsize=7)
        ax.set_title('Typical week by primary use (log reading minus building mean)')
    else:
        ax.plot(z.groupby('how')['z'].mean(), lw=1)
        ax.set_title('Typical week (log reading minus building mean)')
    ax.set(xlabel='hour of week (Monday 00:00 = 0)', ylabel='mean deviation')
    return _finish(fig, path, show)


def eda_run_lengths(runs, path=None, show=False):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(np.log10(runs.to_numpy()), bins=30, color='indianred')
    ax.set(xlabel='log10(length of anomalous run, hours)', ylabel='runs', title='Anomaly run lengths')
    return _finish(fig, path, show)


def eda_reading_dist(lab, path=None, show=False):
    z = (lab['y'] - lab.groupby('building_id')['y'].transform('mean')) / (lab.groupby('building_id')['y'].transform('std') + 1e-3)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(-5, 5, 60)
    ax.hist(z[lab['anomaly'] == 0].clip(-5, 5), bins=bins, density=True, alpha=0.6, label='normal')
    ax.hist(z[lab['anomaly'] == 1].clip(-5, 5), bins=bins, density=True, alpha=0.6, label='anomalous')
    ax.set(xlabel='building z-score of log reading', ylabel='density', title='Readings: normal vs anomalous')
    ax.legend()
    return _finish(fig, path, show)


def eda_rate_by(lab, col, path=None, show=False):
    r = lab.groupby(col)['anomaly'].mean() * 100
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(r.index.astype(str), r.to_numpy(), color='slateblue')
    ax.set(xlabel=col, ylabel='anomalous hours (%)', title=f'Anomaly rate by {col}')
    return _finish(fig, path, show)


def plot_building(d, score_col=None, thr=None, path=None, show=False):
    d = d.sort_values('timestamp')
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(d['timestamp'], d['meter_reading'], lw=0.6, color='steelblue')
    true = d[d['anomaly'] == 1]
    ax.scatter(true['timestamp'], true['meter_reading'], s=12, color='red', label='true anomaly', zorder=3)
    if score_col is not None:
        pred = d[d[score_col] >= thr]
        ax.scatter(pred['timestamp'], pred['meter_reading'], s=40, facecolors='none', edgecolors='orange',
                   label='flagged', zorder=4)
    ax.set_title('Building ' + str(d['building_id'].iloc[0]))
    ax.legend(loc='upper right')
    return _finish(fig, path, show)


def plot_pr_curves(final, score_cols: dict, path=None, show=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, col in score_cols.items():
        s = np.nan_to_num(final[col].to_numpy(dtype='float64'))
        p, r, _ = precision_recall_curve(final['anomaly'], s)
        ax.plot(r, p, label=name)
    ax.set(xlabel='recall', ylabel='precision', title='Precision-recall on the held-out buildings')
    ax.legend(fontsize=7)
    return _finish(fig, path, show)


def plot_metric_bars(table, path=None, show=False):
    ax = table[['pr_auc', 'roc_auc', 'f1']].plot(kind='bar', figsize=(8, 4))
    ax.set_title('Held-out buildings')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=7)
    return _finish(ax.figure, path, show)


def plot_importance(imp, top=20, path=None, show=False):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(d['feature'], d['pr_auc_drop'], color='seagreen')
    ax.set(xlabel='drop in PR-AUC when the feature is shuffled', title='Permutation importance')
    return _finish(fig, path, show)
