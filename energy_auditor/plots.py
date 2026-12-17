"""Charts for the report. Every function returns a base64 PNG string, so the report is one self-contained HTML file."""
from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .baseline import DAY_NAMES  # noqa: E402
from .causes import GROUPS  # noqa: E402

INK, MUTED, GRID = '#0f172a', '#64748b', '#e2e8f0'
NORMAL, BAND, ACTUAL = '#0f766e', '#ccfbf1', '#1e293b'
plt.rcParams.update({
    'font.size': 9,
    'font.family': 'sans-serif',
    'axes.edgecolor': GRID,
    'axes.linewidth': 0.8,
    'axes.labelcolor': INK,
    'axes.labelpad': 6,
    'axes.axisbelow': True,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.6,
    'grid.alpha': 0.85,
    'legend.frameon': False,
})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def typical_week(nrm) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    x = np.arange(168)
    ax.fill_between(x, nrm.week_lower, nrm.week_upper, color=BAND, alpha=0.85, label='normal range')
    ax.plot(x, nrm.week_profile, color=NORMAL, lw=1.9, label='typical')
    for d in range(1, 7):
        ax.axvline(d * 24, color=GRID, lw=0.9)
    ax.set_xticks([d * 24 + 12 for d in range(7)], DAY_NAMES)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(0, 167)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('kWh per hour')
    ax.legend(loc='upper right', ncol=2)
    return _png(fig)


def heatmap(nrm) -> str:
    g = nrm.week_profile.reshape(7, 24)
    fig, ax = plt.subplots(figsize=(9.2, 2.7))
    im = ax.imshow(g, aspect='auto', cmap='YlOrRd', vmin=0)
    ax.set_yticks(range(7), DAY_NAMES)
    ax.set_xticks(range(0, 24, 3), [f'{h:02d}:00' for h in range(0, 24, 3)])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, color=MUTED)
    cb.set_label('kWh per hour')
    return _png(fig)


def level(nrm) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 2.4))
    s = pd.Series(100 * np.exp(nrm.level_log), index=nrm.index).resample('D').mean()
    ax.fill_between(s.index, 100, s.values, where=s.values >= 100, color=BAND, alpha=0.55, interpolate=True)
    ax.fill_between(s.index, 100, s.values, where=s.values < 100, color='#f1f5f9', alpha=0.8, interpolate=True)
    ax.plot(s.index, s.values, color=NORMAL, lw=1.8)
    ax.axhline(100, color=MUTED, lw=0.9, ls='--')
    for sh in nrm.level_shifts:
        ax.axvline(sh['date'], color='#d9480f', lw=1.3, ls=':')
        ax.annotate(f"{sh['pct']:+.0f}%", (sh['date'], 0.96), xycoords=('data', 'axes fraction'),
                    xytext=(5, -2), textcoords='offset points', color='#d9480f', fontsize=8.5, fontweight='bold',
                    va='top', bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#ffd8a8', lw=0.7, alpha=0.92))
    ax.set_ylabel('level vs typical (%)')
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    return _png(fig)


def _shade(ax, events, label=False, alpha=0.22, min_width=None):
    """Shade each event; `min_width` (a Timedelta) widens very short events so they stay visible on long timelines."""
    seen = set()
    for e in events:
        a, b = e.start, e.end + pd.Timedelta(hours=1)
        if min_width is not None and (b - a) < min_width:
            pad = (min_width - (b - a)) / 2
            a, b = a - pad, b + pad
        ax.axvspan(a, b, color=GROUPS[e.group][1], alpha=alpha, lw=0,
                   label=(GROUPS[e.group][0] if label and e.group not in seen else None))
        seen.add(e.group)


def timeline(b, events, max_labels: int = 8) -> str:
    n = b.nrm
    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    ax.fill_between(n.index, n.lower, n.upper, color=BAND, alpha=0.75, lw=0, label='normal range')
    ax.plot(n.index, n.reading, color=ACTUAL, lw=0.55, alpha=0.88, label='actual')
    ax.plot(n.index, n.expected, color=NORMAL, lw=0.7, alpha=0.92, label='expected')
    _shade(ax, events, label=True, min_width=(n.index[-1] - n.index[0]) * 0.012)
    top = sorted(events, key=lambda e: -abs(e.excess_kwh))[:max_labels]
    ymax = np.nanpercentile(n.reading, 99.8) if np.isfinite(n.reading).any() else 1
    for k, e in enumerate(sorted(top, key=lambda e: e.start)):          # alternate two heights so neighbours do not collide
        ax.annotate(e.id, (e.start + (e.end - e.start) / 2, ymax * (1.03 if k % 2 == 0 else 1.14)),
                    ha='center', va='bottom', fontsize=7.5, color=INK, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=GRID, lw=0.7, alpha=0.94))
    ax.set_ylim(0, ymax * 1.30)
    ax.set_ylabel('kWh per hour')
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    ax.legend(loc='upper left', ncol=5, fontsize=7.5, bbox_to_anchor=(0, 1.16))
    return _png(fig)


def event_zoom(b, e) -> str:
    n = b.nrm
    pad = int(min(max(36, e.n_hours), 24 * 6))
    lo, hi = max(0, e.i0 - pad), min(len(n.index), e.i1 + pad + 1)
    t = n.index[lo:hi]
    fig, ax = plt.subplots(figsize=(9.2, 2.95))
    ax.fill_between(t, n.lower[lo:hi], n.upper[lo:hi], color=BAND, alpha=0.8, lw=0, label='normal range')
    ax.plot(t, n.expected[lo:hi], color=NORMAL, lw=1.4, ls='--', label='expected')
    ax.plot(t, n.reading[lo:hi], color=ACTUAL, lw=1.5, label='actual', marker='o' if hi - lo <= 96 else None, ms=2.4)
    _shade(ax, [e])
    fm = b.flag_model[lo:hi] & np.isfinite(n.reading[lo:hi])
    fs = b.flag_stat[lo:hi] & np.isfinite(n.reading[lo:hi])
    ymax = np.nanmax(np.r_[n.reading[lo:hi], n.upper[lo:hi]])
    ymax = float(ymax) if np.isfinite(ymax) and ymax > 0 else 1.0
    if fm.any() or fs.any():
        ax.axhline(0, color=GRID, lw=0.9)
    if fm.any():
        ax.scatter(t[fm], np.full(fm.sum(), -0.022 * ymax), marker='^', s=15, color='#dc2626',
                   label='model flagged', zorder=5, clip_on=False)
    if fs.any():
        ax.scatter(t[fs], np.full(fs.sum(), -0.052 * ymax), marker='v', s=15, color='#ea580c',
                   label='deviation from normal', zorder=5, clip_on=False)
    ax.set_ylim(-0.08 * ymax if (fm.any() or fs.any()) else 0, ymax * 1.12)
    if fm.any() or fs.any():
        ax.set_yticks([y for y in ax.get_yticks() if y >= 0])
    ax.set_ylabel('kWh per hour')
    span = (t[-1] - t[0]).total_seconds() / 3600
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%a %d %b\n%H:%M' if span <= 96 else '%d %b'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
    ax.legend(loc='upper left', ncol=5, fontsize=7.5, bbox_to_anchor=(0, 1.18))
    return _png(fig)


def portfolio(per_building: list) -> str:
    rows = [r for r in per_building][:15]
    fig, ax = plt.subplots(figsize=(9.2, max(1.8, 0.40 * len(rows) + 0.8)))
    names = [r['building'] for r in rows][::-1]
    vals = [r['avoidable_kwh'] for r in rows][::-1]
    bars = ax.barh(names, vals, color='#d9480f', alpha=0.88, height=0.62)
    ax.set_xlabel('kWh above normal (possible avoidable consumption)')
    ax.grid(axis='y', visible=False)
    vmax = max(vals) if vals else 0.0
    ax.set_xlim(0, vmax * 1.14 if vmax > 0 else 1.0)
    for bar, v in zip(bars, vals):
        ax.text(v + (vmax * 0.012 if vmax > 0 else 0.02), bar.get_y() + bar.get_height() / 2,
                f'{v:,.0f}', va='center', fontsize=8.2, fontweight='bold', color=INK)
    return _png(fig)
