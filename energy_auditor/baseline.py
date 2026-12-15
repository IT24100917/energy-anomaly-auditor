"""STEP 1 - learn the normal pattern of one building from its own history.

expected(t) = typical week shape [hour-of-week]  x  slowly moving level [follows season / new operating regime]

* Everything is median based, so a few bad hours cannot drag the baseline towards themselves.
* On the second pass the hours already flagged as abnormal are left out of the fit.
* The slow level is a centred rolling median: it ignores bursts shorter than about half its window (a faulty week)
  but follows a permanent step, which is then reported as a *regime change* instead of hundreds of 'anomalies'.
* Public holidays (when a calendar is given) are treated as Sundays.
Work is done in log1p(kWh), the same scale the detection model uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import AuditConfig

DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


@dataclass
class NormalPattern:
    name: str
    index: pd.DatetimeIndex
    reading: np.ndarray                 # kWh per hour, NaN = missing
    expected: np.ndarray                # kWh
    lower: np.ndarray                   # lower edge of the normal range (kWh)
    upper: np.ndarray
    expected_y: np.ndarray              # log1p scale
    sigma: np.ndarray                   # robust spread on the log scale
    z: np.ndarray                       # (log reading - log expected) / sigma
    daytype: np.ndarray                 # 0..6, public holidays count as 6 (Sunday)
    is_holiday: np.ndarray
    fit_mask: np.ndarray                # hours that defined 'normal'
    level_log: np.ndarray               # slow level, log units, 0 = typical
    week_profile: np.ndarray            # 168 values, kWh at the typical level
    week_lower: np.ndarray
    week_upper: np.ndarray
    level_shifts: list = field(default_factory=list)
    kpis: dict = field(default_factory=dict)
    low_load_cut: float = 0.0           # expected kWh below this = a 'low-load' hour (night / weekend)
    always_on: bool = False             # flat profile (e.g. telecom exchange): after-hours logic does not apply


def _fill_profile(P: np.ndarray) -> np.ndarray:
    P = P.copy()
    grid = P.reshape(7, 24)
    for h in range(24):
        col = grid[:, h]
        if np.isnan(col).any():
            fallback = np.nanmedian(col) if np.isfinite(col).any() else np.nan
            col[np.isnan(col)] = fallback
    flat = grid.reshape(-1)
    if np.isnan(flat).any():
        flat[np.isnan(flat)] = np.nanmedian(flat) if np.isfinite(flat).any() else 0.0
    return flat


def _runs_to_text(mask24: np.ndarray) -> str:
    if not mask24.any():
        return 'base load only'
    if mask24.all():
        return 'all day'
    out, h = [], 0
    while h < 24:
        if mask24[h]:
            s = h
            while h < 24 and mask24[h]:
                h += 1
            out.append(f'{s:02d}:00-{h % 24:02d}:00')
        else:
            h += 1
    return ', '.join(out)


def _refine_step(resid: np.ndarray, index: pd.DatetimeIndex, day: pd.Timestamp) -> int:
    """Hour position at which the raw residual steps: the largest jump between the medians of the 72 h before and after."""
    r = pd.Series(resid)
    left = r.rolling(72, min_periods=36).median()
    right = r[::-1].rolling(72, min_periods=36).median()[::-1]
    jump = (right - left.shift(1)).abs()
    c = int(index.get_indexer([day], method='nearest')[0])
    lo, hi = max(72, c - 168), min(len(r) - 72, c + 168)
    if hi <= lo or jump.iloc[lo:hi].dropna().empty:
        return c
    return int(jump.iloc[lo:hi].idxmax())


def detect_steps(resid: np.ndarray, index: pd.DatetimeIndex, min_pct: float, win_days: int = 14, gap_days: int = 3) -> list:
    """Hour positions where the building's level steps by at least min_pct and STAYS there: the median daily residual of
    the `win_days` after the step differs from the `win_days` before it (a gap of a few days skips the transition).
    Requiring both sides to persist is what separates a regime change from a fault (a fault ends within days)."""
    rd = pd.Series(resid, index=index).resample('D').median()
    if len(rd) < 2 * (win_days + gap_days) + 2:
        return []
    m = max(5, win_days // 2)
    left = rd.rolling(win_days, min_periods=m).median().shift(gap_days + 1)
    right = rd[::-1].rolling(win_days, min_periods=m).median()[::-1].shift(-gap_days)
    delta = (right - left)
    cand = delta[delta.abs() >= np.log(1 + min_pct / 100.0)].dropna()
    if cand.empty:
        return []
    groups, cur = [], [cand.index[0]]
    for d in cand.index[1:]:
        if (d - cur[-1]).days <= 10:
            cur.append(d)
        else:
            groups.append(cur)
            cur = [d]
    groups.append(cur)
    out = []
    for g in groups:
        day = delta.loc[g].abs().idxmax()
        out.append(_refine_step(resid, index, day))
    return sorted(set(out))


def describe_steps(cps: list, expected: np.ndarray, index: pd.DatetimeIndex) -> list:
    ed = pd.Series(expected, index=index).resample('D').mean()
    out = []
    for c in cps:
        d = index[c].normalize()
        pre = ed[max(ed.index[0], d - pd.Timedelta(days=21)): d - pd.Timedelta(days=3)]      # skip the transition itself
        post = ed[d + pd.Timedelta(days=3): d + pd.Timedelta(days=21)]
        if len(pre) < 3 or len(post) < 3:
            continue
        b, a = float(pre.median()), float(post.median())
        out.append({'date': index[c], 'before_kwh': b, 'after_kwh': a, 'pct': float((a / max(b, 1e-9) - 1) * 100),
                    'direction': 'up' if a > b else 'down'})
    return out


def learn_normal_pattern(name: str, index: pd.DatetimeIndex, reading, holiday_mask=None, exclude=None,
                         cfg: Optional[AuditConfig] = None, calendar_mask=None) -> NormalPattern:
    cfg = cfg or AuditConfig()
    n = len(index)
    reading = np.asarray(reading, dtype='float64')
    valid = np.isfinite(reading)
    y = np.full(n, np.nan)
    y[valid] = np.log1p(np.clip(reading[valid], 0, None))
    hol = np.zeros(n, bool) if holiday_mask is None else np.asarray(holiday_mask, bool)      # treated as Sundays in the profile
    cal = hol if calendar_mask is None else np.asarray(calendar_mask, bool)                   # public holidays on the calendar
    daytype = np.where(hol, 6, index.dayofweek.to_numpy())
    hour = index.hour.to_numpy()
    how = daytype * 24 + hour

    fit = valid.copy()
    if valid.any() and (reading[valid] <= 0).mean() < 0.2:
        fit &= reading > 0                                  # exact zeros are outages, not 'normal'
    if exclude is not None:
        keep = fit & ~np.asarray(exclude, bool)
        if keep.sum() >= 0.5 * fit.sum() and keep.sum() >= 24 * 14:
            fit = keep                                       # never throw away more than half the history

    W = cfg.level_window_days * 24
    level = np.zeros(n)
    P = np.zeros(168)
    cps: list = []
    for _ in range(3):
        adj = y - level
        P = np.full(168, np.nan)
        for c in range(168):
            m = fit & (how == c)
            if m.sum() >= 3:
                P[c] = np.median(adj[m])
        P = _fill_profile(P)
        r = np.where(fit, y - P[how], np.nan)
        cps = detect_steps(r, index, cfg.level_shift_min_pct)
        bounds = [0] + cps + [n]
        level = np.zeros(n)
        for lo, hi in zip(bounds[:-1], bounds[1:]):          # each regime gets its own slow level; the step stays a hard edge
            seg = pd.Series(r[lo:hi]).rolling(W, center=True, min_periods=min(168, max(24, (hi - lo) // 2))).median()
            level[lo:hi] = seg.interpolate(limit_direction='both').fillna(0.0).to_numpy()
        shift = float(np.median(level[fit])) if fit.any() else 0.0
        level, P = level - shift, P + shift                  # 'typical' level is 0 by definition
    expected_y = P[how] + level

    # spread of normal behaviour, per (weekday / Saturday / Sunday-holiday) x hour
    resid = y - expected_y
    d3 = np.where(daytype < 5, 0, np.where(daytype == 5, 1, 2))
    cell = np.full((3, 24), np.nan)
    for a in range(3):
        for h in range(24):
            m = fit & (d3 == a) & (hour == h)
            if m.sum() >= 20:
                rr = resid[m]
                cell[a, h] = 1.4826 * np.median(np.abs(rr - np.median(rr)))
    pooled = np.array([1.4826 * np.median(np.abs(resid[fit & (hour == h)] - np.median(resid[fit & (hour == h)])))
                       if (fit & (hour == h)).sum() >= 20 else np.nan for h in range(24)])
    glob = np.nanmedian(pooled) if np.isfinite(pooled).any() else 0.05
    for a in range(3):
        bad = np.isnan(cell[a])
        cell[a, bad] = np.where(np.isfinite(pooled[bad]), pooled[bad], glob)
    floor = max(0.04, 0.5 * float(np.nanmedian(cell)))
    cell = np.maximum(cell, floor)
    sigma = cell[d3, hour]
    z = (y - expected_y) / sigma

    k = cfg.band_k
    expected = np.expm1(expected_y)
    lower, upper = np.expm1(expected_y - k * sigma), np.expm1(expected_y + k * sigma)

    week_profile = np.expm1(P)
    hh = np.arange(168)
    wd3 = np.where(hh // 24 < 5, 0, np.where(hh // 24 == 5, 1, 2))
    wsig = cell[wd3, hh % 24]
    week_lower, week_upper = np.expm1(P - k * wsig), np.expm1(P + k * wsig)

    shifts = describe_steps(cps, expected, index)
    kp = _kpis(week_profile, reading, valid, index, level, name, has_shift=bool(shifts))
    base, peak = kp['base_load_kwh'], kp['peak_load_kwh']
    always_on = bool(peak / max(base, 1e-9) < 1.30)
    kp['always_on'] = always_on
    low_cut = base + 0.30 * (peak - base)
    return NormalPattern(name=name, index=index, reading=reading, expected=expected, lower=lower, upper=upper,
                         expected_y=expected_y, sigma=sigma, z=z, daytype=daytype, is_holiday=cal, fit_mask=fit,
                         level_log=level, week_profile=week_profile, week_lower=week_lower, week_upper=week_upper,
                         level_shifts=shifts, kpis=kp, low_load_cut=low_cut, always_on=always_on)


def _kpis(W: np.ndarray, reading: np.ndarray, valid: np.ndarray, index: pd.DatetimeIndex, level: np.ndarray, name: str,
          has_shift: bool = False) -> dict:
    g = W.reshape(7, 24)
    base, peak, mean = float(np.percentile(W, 10)), float(np.percentile(W, 95)), float(W.mean())
    thr = base + 0.30 * (peak - base)
    weekday = g[:5].mean(axis=0)
    ranges = {'Mon-Fri': _runs_to_text(weekday >= thr), 'Sat': _runs_to_text(g[5] >= thr), 'Sun': _runs_to_text(g[6] >= thr)}
    if peak / max(base, 1e-9) < 1.30:
        ranges = {k: 'always on (flat load)' for k in ranges}
    monthly = pd.Series(level, index=index).resample('MS').mean()
    monthly = monthly[pd.Series(valid, index=index).resample('MS').mean() > 0.5]
    swing = None
    if len(monthly) >= 3 and not has_shift:               # a lasting step would be mistaken for seasonality
        swing = float((np.exp(monthly.max() - monthly.min()) - 1) * 100)
    total = float(np.nansum(reading))
    n_days = valid.sum() / 24.0
    return {
        'base_load_kwh': base, 'peak_load_kwh': peak, 'mean_load_kwh': mean,
        'load_factor': float(mean / peak) if peak > 0 else None,
        'weekend_vs_weekday': float(g[5:].mean() / weekday.mean()) if weekday.mean() > 0 else None,
        'night_vs_day': float(g[:5, 0:6].mean() / max(g[:5, 9:17].mean(), 1e-9)),
        'operating_hours': ranges,
        'seasonal_swing_pct': swing,
        'total_kwh': total,
        'avg_daily_kwh': float(total / n_days) if n_days else None,
        'coverage_pct': float(100 * valid.mean()),
        'first': str(index[0]), 'last': str(index[-1]),
        'days': float(len(index) / 24.0),
    }
