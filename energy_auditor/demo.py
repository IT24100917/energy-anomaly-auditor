"""Synthetic meter data with *known, labelled faults*, for tests and demos.

Not a model of any real building: the point is to have ground truth ("a heater was left on from Saturday 19:00 to
Sunday 07:00") so the three steps (normal pattern -> detect -> explain) can be checked automatically.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _office_occupancy(hour, dow, shift_h=0.0):
    h = hour - shift_h
    wk = _sig((h - 7.5) / 0.7) * (1 - _sig((h - 18.0) / 0.8))
    sat = 0.35 * _sig((h - 8.0) / 0.7) * (1 - _sig((h - 13.0) / 0.6))
    return np.where(dow < 5, wk, np.where(dow == 5, sat, 0.0))


def _clean_load(kind, idx, rng, peak, holiday_mask, noise_scale=1.0):
    hour, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    eff_dow = np.where(holiday_mask, 6, dow)
    season = 1 + 0.10 * np.sin(2 * np.pi * (doy - 100) / 365)
    ar = np.zeros(len(idx))
    e = rng.normal(0, 0.022 * noise_scale, len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.6 * ar[i - 1] + e[i]
    if kind == 'office':
        base = 0.33
        occ = _office_occupancy(hour, eff_dow)
        load = peak * (base + (1 - base) * occ) * season
    elif kind == 'telecom':          # always-on exchange: flat, mild cooling swing with the hour of day
        load = peak * (0.88 + 0.07 * np.sin(2 * np.pi * (hour - 9) / 24)) * (1 + 0.05 * (season - 1) / 0.10)
    else:
        raise ValueError(kind)
    return load * np.exp(ar + rng.normal(0, 0.012 * noise_scale, len(idx))), occ if kind == 'office' else None


def make_building(kind: str = 'office', days: int = 300, seed: int = 0, start: str = '2025-01-06',
                  peak: float = 300.0, events: Optional[list] = None, holiday_country: str = '',
                  missing_rate: float = 0.004, regime_change: bool = False, noise_scale: float = 1.0):
    """Return (DataFrame[timestamp, meter_reading], truth list). `events` is a list of dicts
    {kind, day, hour, hours, ...}; day counts from `start` (a Monday)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq='h')
    hol = np.zeros(len(idx), bool)
    if holiday_country:
        import holidays as _h
        cal = _h.country_holidays(holiday_country, years=sorted(set(idx.year)))
        hol = np.array([d.date() in cal for d in idx])
    load, _ = _clean_load(kind, idx, rng, peak, hol, noise_scale)
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    truth = []

    def span(day, hr, n):
        a = int(day * 24 + hr)
        return a, min(a + int(n), len(idx))

    for ev in (events or []):
        k = ev['kind']
        a, b = span(ev['day'], ev.get('hour', 0), ev.get('hours', 0))
        if k == 'AFTER_HOURS_LOAD':          # equipment left running outside the schedule
            occ_full = peak * (0.33 + 0.67 * 0.95)
            load[a:b] = np.maximum(load[a:b], occ_full * np.exp(rng.normal(0, 0.03, b - a)))
        elif k == 'SUSTAINED_HIGH':          # continuous extra load, e.g. a stuck valve or a new device
            load[a:b] *= ev.get('factor', 1.35)
        elif k == 'DROPOUT':
            load[a:b] = 0.0
        elif k == 'STUCK_READING':
            load[a:b] = round(float(load[a - 1]), 1)
        elif k == 'SPIKE':
            load[a:b] *= ev.get('factor', 4.0)
        elif k == 'SCHEDULE_SHIFT':          # the whole weekday schedule runs `shift` hours earlier
            sh = ev.get('shift', -3.0)
            for d in range(int(ev['days'])):
                lo = (ev['day'] + d) * 24
                sl = slice(lo, lo + 24)
                occ = _office_occupancy(hour[sl], dow[sl], shift_h=sh)
                load[sl] = peak * (0.33 + 0.67 * occ) * np.exp(rng.normal(0, 0.02, 24))
            a, b = ev['day'] * 24, (ev['day'] + int(ev['days'])) * 24
        elif k == 'REDUCED_LOAD':            # daytime plant switched off on several days
            for d in range(int(ev['days'])):
                lo = (ev['day'] + d) * 24
                sl = slice(lo, lo + 24)
                day_part = (hour[sl] >= 8) & (hour[sl] < 18)
                load[sl] = np.where(day_part, load[sl] * ev.get('factor', 0.55), load[sl])
            a, b = ev['day'] * 24 + 8, (ev['day'] + int(ev['days']) - 1) * 24 + 18
        else:
            raise ValueError(k)
        truth.append({'cause': k, 'start': idx[a], 'end': idx[b - 1], 'hours': b - a, 'note': ev.get('note', '')})

    if regime_change:                         # permanent new operating level (not an anomaly)
        cut = int(days * 0.68) * 24
        load[cut:] *= 0.65
        truth.append({'cause': 'LEVEL_SHIFT', 'start': idx[cut], 'end': idx[-1], 'hours': len(idx) - cut,
                      'note': 'permanent -35% step'})

    df = pd.DataFrame({'timestamp': idx, 'meter_reading': np.round(load, 2)})
    keep = rng.random(len(idx)) > missing_rate
    df = df[keep].reset_index(drop=True)
    return df, truth


def demo_portfolio(days: int = 300, seed: int = 7, holiday_country: str = '', noise_scale: float = 1.0):
    """Four buildings. 'HQ Office' and 'Exchange A' carry labelled faults; 'Branch Office' is clean;
    'Warehouse' is clean but changes its normal level for good (a regime change, not an anomaly)."""
    wk = lambda week, weekday: week * 7 + weekday                      # day offset from a Monday start
    ev_office = [
        {'kind': 'AFTER_HOURS_LOAD', 'day': wk(5, 5), 'hour': 19, 'hours': 12, 'note': 'Sat 19:00 -> Sun 07:00'},
        {'kind': 'SUSTAINED_HIGH', 'day': wk(10, 1), 'hour': 0, 'hours': 96, 'factor': 1.35, 'note': '4 days, +35%'},
        {'kind': 'DROPOUT', 'day': wk(14, 2), 'hour': 10, 'hours': 6},
        {'kind': 'STUCK_READING', 'day': wk(17, 3), 'hour': 9, 'hours': 18},
        {'kind': 'SPIKE', 'day': wk(20, 3), 'hour': 13, 'hours': 2, 'factor': 4.0},
        {'kind': 'SCHEDULE_SHIFT', 'day': wk(22, 0), 'days': 4, 'shift': -3.0},
        {'kind': 'REDUCED_LOAD', 'day': wk(26, 0), 'days': 3, 'factor': 0.5},
        {'kind': 'AFTER_HOURS_LOAD', 'day': wk(30, 5), 'hour': 20, 'hours': 10, 'note': 'second Saturday-night event'},
        {'kind': 'AFTER_HOURS_LOAD', 'day': wk(36, 5), 'hour': 19, 'hours': 11, 'note': 'third Saturday-night event'},
    ]
    ev_tel = [
        {'kind': 'DROPOUT', 'day': wk(8, 4), 'hour': 2, 'hours': 5},
        {'kind': 'SUSTAINED_HIGH', 'day': wk(14, 2), 'hour': 0, 'hours': 72, 'factor': 1.22, 'note': 'cooling fault?'},
        {'kind': 'SPIKE', 'day': wk(18, 4), 'hour': 22, 'hours': 3, 'factor': 1.8},
        {'kind': 'STUCK_READING', 'day': wk(24, 3), 'hour': 4, 'hours': 20},
    ]
    parts, truth = [], {}
    spec = [('HQ Office', 'office', ev_office, 300.0, False), ('Exchange A', 'telecom', ev_tel, 180.0, False),
            ('Branch Office', 'office', [], 120.0, False),          # clean: any alert here is a false alarm
            ('Warehouse', 'office', [], 90.0, True)]                # clean, but its normal level drops 35% for good
    for i, (name, kind, ev, peak, regime) in enumerate(spec):
        df, tr = make_building(kind, days, seed + i, peak=peak, events=ev, holiday_country=holiday_country,
                               regime_change=regime, noise_scale=noise_scale)
        df.insert(0, 'building_id', name)
        parts.append(df)
        truth[name] = tr
    return pd.concat(parts, ignore_index=True), truth


def score_against_truth(res, truth: dict) -> dict:
    """Compare an AuditResult with the injected faults. A truth event counts as found if a (confident) finding covers at
    least half of it (or 3 hours, for very short ones); 'cause_ok' if that finding also names the right pattern."""
    H = pd.Timedelta(hours=1)
    n_truth = found = cause_ok = false_find = fragments = 0
    missed, wrong = [], []
    for b in res.buildings:
        fs = [e for e in b.events if e.confidence != 'low']
        used = set()
        for t in truth.get(b.name, []):
            if t['cause'] == 'LEVEL_SHIFT':
                continue
            n_truth += 1
            best, best_ov, bk = None, 0.0, -1
            for k, e in enumerate(fs):
                ov = (min(t['end'] + H, e.end + H) - max(t['start'], e.start)) / H
                if ov > best_ov:
                    best, best_ov, bk = e, ov, k
            if best is not None and best_ov >= min(0.5 * t['hours'], 3):
                found += 1
                used.add(bk)
                if best.cause == t['cause']:
                    cause_ok += 1
                else:
                    wrong.append((b.name, str(t['start'])[:13], t['cause'], best.cause))
            else:
                missed.append((b.name, str(t['start'])[:13], t['cause']))
        for k, e in enumerate(fs):
            if k in used:
                continue
            touches = any(min(t['end'] + H, e.end + H) - max(t['start'], e.start) > pd.Timedelta(0)
                          for t in truth.get(b.name, []) if t['cause'] != 'LEVEL_SHIFT')
            if touches:
                fragments += 1                      # a second finding for a fault that was already found
            else:
                false_find += 1                     # nothing was injected here
    return {'truth': n_truth, 'found': found, 'recall': found / max(n_truth, 1), 'cause_ok': cause_ok,
            'cause_accuracy': cause_ok / max(found, 1), 'false_findings': false_find, 'fragments': fragments,
            'missed': missed, 'wrong_cause': wrong}
