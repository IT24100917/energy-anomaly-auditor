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

INK, MUTED, GRID = '#1f2933', '#7b8794', '#e4e7eb'
NORMAL, BAND, ACTUAL = '#1c7ed6', '#d0ebff', '#343a40'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'legend.frameon': False})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def typical_week(nrm) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    x = np.arange(168)
    ax.fill_between(x, nrm.week_lower, nrm.week_upper, color=BAND, label='normal range')
    ax.plot(x, nrm.week_profile, color=NORMAL, lw=1.8, label='typical')
    for d in range(1, 7):
        ax.axvline(d * 24, color=GRID, lw=1)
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
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label('kWh per hour')
    return _png(fig)


def level(nrm) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 2.4))
    s = pd.Series(100 * np.exp(nrm.level_log), index=nrm.index).resample('D').mean()
    ax.plot(s.index, s.values, color=NORMAL, lw=1.6)
    ax.axhline(100, color=MUTED, lw=0.8, ls='--')
    for sh in nrm.level_shifts:
        ax.axvline(sh['date'], color='#d9480f', lw=1.2, ls=':')
        ax.annotate(f"{sh['pct']:+.0f}%", (sh['date'], ax.get_ylim()[1]), xytext=(4, -12), textcoords='offset points',
                    color='#d9480f', fontsize=8.5)
    ax.set_ylabel('level vs typical (%)')
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    return _png(fig)


def _shade(ax, events, label=False, alpha=0.28, min_width=None):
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
    ax.fill_between(n.index, n.lower, n.upper, color=BAND, lw=0, label='normal range')
    ax.plot(n.index, n.reading, color=ACTUAL, lw=0.5, label='actual')
    ax.plot(n.index, n.expected, color=NORMAL, lw=0.6, alpha=0.9, label='expected')
    _shade(ax, events, label=True, min_width=(n.index[-1] - n.index[0]) * 0.012)
    top = sorted(events, key=lambda e: -abs(e.excess_kwh))[:max_labels]
    ymax = np.nanpercentile(n.reading, 99.8) if np.isfinite(n.reading).any() else 1
    for k, e in enumerate(sorted(top, key=lambda e: e.start)):          # alternate two heights so neighbours do not collide
        ax.annotate(e.id, (e.start + (e.end - e.start) / 2, ymax * (1.0 if k % 2 == 0 else 1.1)), ha='center', va='bottom',
                    fontsize=7.5, color=INK, fontweight='bold', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.set_ylim(0, ymax * 1.24)
    ax.set_ylabel('kWh per hour')
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    ax.legend(loc='upper left', ncol=5, fontsize=7.5, bbox_to_anchor=(0, 1.16))
    return _png(fig)


def event_zoom(b, e) -> str:
    n = b.nrm
    pad = int(min(max(36, e.n_hours), 24 * 6))
    lo, hi = max(0, e.i0 - pad), min(len(n.index), e.i1 + pad + 1)
    t = n.index[lo:hi]
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    ax.fill_between(t, n.lower[lo:hi], n.upper[lo:hi], color=BAND, lw=0, label='normal range')
    ax.plot(t, n.expected[lo:hi], color=NORMAL, lw=1.3, ls='--', label='expected')
    ax.plot(t, n.reading[lo:hi], color=ACTUAL, lw=1.4, label='actual', marker='o' if hi - lo <= 96 else None, ms=2.2)
    _shade(ax, [e])
    fm = b.flag_model[lo:hi] & np.isfinite(n.reading[lo:hi])
    fs = b.flag_stat[lo:hi] & np.isfinite(n.reading[lo:hi])
    base = np.nanmax(n.upper[lo:hi]) * -0.0
    if fm.any():
        ax.scatter(t[fm], np.full(fm.sum(), base), marker='^', s=14, color='#c92a2a', label='model flagged', zorder=5, clip_on=False)
    if fs.any():
        ax.scatter(t[fs], np.full(fs.sum(), base), marker='v', s=14, color='#e8590c', label='deviation from normal', zorder=5, clip_on=False)
    ymax = np.nanmax(np.r_[n.reading[lo:hi], n.upper[lo:hi]])
    ax.set_ylim(0, ymax * 1.1)
    ax.set_ylabel('kWh per hour')
    span = (t[-1] - t[0]).total_seconds() / 3600
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%a %d %b\n%H:%M' if span <= 96 else '%d %b'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
    ax.legend(loc='upper left', ncol=5, fontsize=7.5, bbox_to_anchor=(0, 1.18))
    return _png(fig)


def portfolio(per_building: list) -> str:
    rows = [r for r in per_building][:15]
    fig, ax = plt.subplots(figsize=(9.2, max(1.8, 0.38 * len(rows) + 0.8)))
    names = [r['building'] for r in rows][::-1]
    vals = [r['avoidable_kwh'] for r in rows][::-1]
    ax.barh(names, vals, color='#d9480f', alpha=0.85)
    ax.set_xlabel('kWh above normal (possible avoidable consumption)')
    ax.grid(axis='y', visible=False)
    for i, v in enumerate(vals):
        ax.text(v, i, f' {v:,.0f}', va='center', fontsize=8, color=INK)
    return _png(fig)
