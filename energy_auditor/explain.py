"""STEP 3 - explain each abnormal period.

Three layers, kept separate on purpose:
  1. WHAT happened      measured facts: how far from normal, for how long, how much energy, when (night / weekend / holiday)
  2. WHAT KIND of event a transparent rule cascade on those facts -> a named pattern, with the numbers used as evidence
  3. WHY THE MODEL FLAGGED IT   the top SHAP drivers of the LightGBM score (only where the model flagged the hours)

A meter alone cannot prove a physical cause, so layer 2 gives the usual explanations and an inspection checklist for the
pattern (see causes.py); it never claims certainty.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .baseline import DAY_NAMES, NormalPattern
from .causes import CALENDAR_FEATURES, CAUSES, driver_text
from .config import AuditConfig

PRIORITY_EXCLUDE_FROM_WASTE = {'DROPOUT', 'STUCK_READING', 'HOLIDAY_CLOSURE'}


@dataclass
class BuildingContext:
    name: str
    bid: int
    nrm: NormalPattern
    score: np.ndarray
    flag_model: np.ndarray
    flag_stat: np.ndarray
    repeat: np.ndarray                  # reading == previous reading (exactly)
    flat_prevalence: float
    contrib_pos: np.ndarray
    contrib_mat: np.ndarray
    features: list
    holiday_names: dict
    cfg: AuditConfig


@dataclass
class Event:
    building: str
    bid: int
    i0: int
    i1: int
    start: pd.Timestamp
    end: pd.Timestamp                    # last abnormal hour (the period ends one hour later)
    n_hours: int
    n_valid: int
    n_abnormal: int
    detected_by: str
    model_peak: Optional[float]
    mean_abs_z: float
    peak_z: float
    actual_kwh: float
    expected_kwh: float
    excess_kwh: float
    ratio: float
    direction: str
    severity: str
    confidence: str
    cause: str
    cause_label: str
    group: str
    match: str
    meaning: str
    evidence: list = field(default_factory=list)
    likely: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    drivers: list = field(default_factory=list)
    summary: str = ''
    recurring: bool = False
    recurrence_note: str = ''
    cost: Optional[float] = None
    cost_currency: str = ''
    tariff_per_kwh: Optional[float] = None
    alert_assessment: str = 'finding'
    alert_assessment_note: str = ''
    rank: int = 0
    id: str = ''

    def to_row(self) -> dict:
        return {
            'id': self.id, 'rank': self.rank, 'building': self.building,
            'start': self.start, 'end_exclusive': self.end + pd.Timedelta(hours=1), 'duration_h': self.n_hours,
            'abnormal_hours': self.n_abnormal,
            'severity': self.severity, 'confidence': self.confidence, 'detected_by': self.detected_by,
            'cause': self.cause, 'cause_label': self.cause_label, 'group': self.group, 'cause_match': self.match,
            'direction': self.direction, 'actual_kwh': round(self.actual_kwh, 1), 'expected_kwh': round(self.expected_kwh, 1),
            'excess_kwh': round(self.excess_kwh, 1), 'ratio_vs_normal': round(self.ratio, 2),
            'mean_abs_z': round(self.mean_abs_z, 1), 'model_peak_score': None if self.model_peak is None else round(self.model_peak, 3),
            'cost': None if self.cost is None else round(self.cost, 2),
            'cost_status': 'estimated_value_delta' if self.cost is not None else 'not_calculated_no_tariff',
            'cost_currency': self.cost_currency or None, 'tariff_per_kwh': self.tariff_per_kwh,
            'alert_assessment': self.alert_assessment, 'alert_assessment_note': self.alert_assessment_note,
            'tags': '; '.join(self.tags),
            'recurring': self.recurring, 'summary': self.summary,
            'evidence': ' | '.join(self.evidence), 'what_to_check': ' | '.join(self.checks),
            'model_drivers': '; '.join(d['text'] for d in self.drivers),
        }


# ------------------------------------------------------------------ small formatting helpers
def fmt_duration(h: float) -> str:
    h = int(round(h))
    if h < 48:
        return f'{h} h'
    d = h / 24
    return f'{d:.1f} days' if d < 10 else f'{d:.0f} days'


def fmt_when(start: pd.Timestamp, end: pd.Timestamp) -> str:
    e = end + pd.Timedelta(hours=1)
    return f"{start:%a %d %b %Y %H:%M} \u2192 {e:%a %d %b %H:%M}" if start.year != e.year else \
        f"{start:%a %d %b %H:%M} \u2192 {e:%a %d %b %H:%M}"


def _kwh(x: float) -> str:
    return f'{abs(x):,.0f} kWh'


# ------------------------------------------------------------------ measuring a period
def _shift_test(i0: int, i1: int, nrm: NormalPattern, mask=None, max_shift: int = 6):
    """Does moving the normal daily curve by a few hours explain the deviation? Returns (shift_h, error_ratio)."""
    y_a = np.log1p(np.clip(nrm.reading, 0, None))
    y_e = nrm.expected_y
    n = len(y_e)
    idx = np.arange(i0, i1 + 1)
    ok0 = np.isfinite(y_a[idx]) & (mask[idx] if mask is not None else True)
    if ok0.sum() < 8:
        return 0, 1.0
    mse0 = float(np.mean((y_a[idx][ok0] - y_e[idx][ok0]) ** 2))
    if mse0 < 0.05:
        return 0, 1.0
    best_s, best = 0, mse0
    for s in range(-max_shift, max_shift + 1):
        if s == 0:
            continue
        j = idx - s
        ok = ok0 & (j >= 0) & (j < n)
        if ok.sum() < 8:
            continue
        mse = float(np.mean((y_a[idx[ok]] - y_e[j[ok]]) ** 2))
        if mse < best:
            best_s, best = s, mse
    return best_s, best / mse0


def _stats(i0: int, i1: int, ctx: BuildingContext, mask=None) -> dict:
    nrm, sl = ctx.nrm, slice(i0, i1 + 1)
    a_all, e_all, z_all = nrm.reading[sl], nrm.expected[sl], nrm.z[sl]
    v = np.isfinite(a_all) & (mask[sl] if mask is not None else True)
    a, e, z = a_all[v], np.maximum(e_all[v], 1e-6), z_all[v]
    idx = nrm.index[sl][v]
    dt, hol = nrm.daytype[sl][v], nrm.is_holiday[sl][v]
    hr = idx.hour.to_numpy()
    A, E = float(a.sum()), float(e.sum())
    direction = 'above' if A >= E else 'below'
    low = (e <= nrm.low_load_cut) if not nrm.always_on else np.zeros(len(e), bool)
    sig = np.abs(z) >= 2
    s = {
        'n': i1 - i0 + 1, 'n_valid': int(v.sum()), 'A': A, 'E': E, 'excess': A - E, 'ratio': A / max(E, 1e-9),
        'direction': direction, 'a_mean': float(a.mean()), 'e_mean': float(e.mean()),
        'mean_abs_z': float(np.mean(np.abs(z))), 'peak_z': float(np.max(np.abs(z))),
        'near_zero_share': float(np.mean(a <= np.maximum(1.0, 0.02 * e))),
        'flat_share': float(ctx.repeat[sl][v].mean()),
        'low_share': float(low.mean()), 'weekend_share': float(np.mean(dt >= 5)), 'holiday_share': float(hol.mean()),
        'night_share': float(np.mean((hr >= 22) | (hr < 6))), 'peak_ratio': float(np.max(a / e)),
        'pos_share': float(np.mean(z[sig] > 0)) if sig.sum() >= 4 else None,
        'base_ratio': float(a[low].sum() / max(e[low].sum(), 1e-9)) if low.sum() >= 3 else None,
        'a_med': float(np.median(a)), 'closure_like': False, 'shift_h': 0, 'shift_err': 1.0,
    }
    if direction == 'below' and not nrm.always_on and np.mean(dt < 5) >= 0.8 and s['n_valid'] >= 8:
        P = np.log1p(nrm.week_profile)
        ysun = P[6 * 24 + hr] + nrm.level_log[sl][v]
        s['closure_like'] = bool(np.median(np.abs(np.log1p(a) - ysun)) <= 0.25)
    if s['n_valid'] >= 8:
        s['shift_h'], s['shift_err'] = _shift_test(i0, i1, nrm, mask)
    return s


# ------------------------------------------------------------------ naming the pattern
def _when_desc(s: dict) -> str:
    if s['holiday_share'] >= 0.6:
        return 'on public holidays'
    if s['weekend_share'] >= 0.6:
        return 'over the weekend'
    if s['night_share'] >= 0.6:
        return 'overnight'
    return 'outside the normal operating hours'


def classify(s: dict, ctx: BuildingContext, holiday_text: str) -> tuple:
    """Rule cascade. Returns (cause_key, match, evidence list). First rule that fits wins; order matters."""
    nrm = ctx.nrm
    n, nv, d = s['n'], s['n_valid'], s['direction']
    ev: list = []
    if d == 'below' and s['near_zero_share'] >= 0.6:
        ev.append(f"{s['near_zero_share']:.0%} of the hours read close to zero, while about {s['e_mean']:.0f} kWh per hour was expected.")
        return 'DROPOUT', 'strong' if s['near_zero_share'] >= 0.9 else 'moderate', ev
    if s['flat_share'] >= 0.8 and nv >= 4:
        ev.append(f"{s['flat_share']:.0%} of the hours repeat the previous reading exactly (about {s['a_med']:.1f} kWh each).")
        match = 'strong' if (s['flat_share'] >= 0.95 and nv >= 8) else 'moderate'
        if ctx.flat_prevalence >= 0.05:
            ev.append(f"Repeated readings are common for this meter ({ctx.flat_prevalence:.0%} of all hours), so this may be normal "
                      f"for its resolution rather than a fault.")
            match = 'weak'
        return 'STUCK_READING', match, ev
    if d == 'above' and n <= 3 and s['peak_ratio'] >= 1.5:
        ev.append(f"Peaked at {s['peak_ratio']:.1f}\u00d7 the normal level for {fmt_duration(n)}, then returned to normal.")
        return 'SPIKE', 'strong' if s['peak_ratio'] >= 2.5 else 'moderate', ev
    if d == 'below' and (s['holiday_share'] >= 0.5 or s['closure_like']):
        if s['holiday_share'] >= 0.5:
            ev.append(f"Falls on a public holiday{holiday_text}: low consumption is expected.")
            return 'HOLIDAY_CLOSURE', 'strong', ev
        ev.append("Consumption matches this building's normal Sunday level, but on a weekday.")
        return 'HOLIDAY_CLOSURE', 'moderate', ev
    if nv >= 8 and s['shift_h'] != 0 and s['shift_err'] <= 0.35:
        k = abs(s['shift_h'])
        ev.append(f"The normal daily curve fits much better when moved {k} h {'earlier' if s['shift_h'] < 0 else 'later'} "
                  f"(the error drops by {1 - s['shift_err']:.0%}).")
        return 'SCHEDULE_SHIFT', 'strong' if s['shift_err'] <= 0.2 else 'moderate', ev
    if nv >= 6 and s['pos_share'] is not None and min(s['pos_share'], 1 - s['pos_share']) >= 0.3:
        ev.append(f"Of the clearly abnormal hours, {s['pos_share']:.0%} were above normal and {1 - s['pos_share']:.0%} below.")
        return 'ERRATIC', 'moderate', ev
    if d == 'above':
        if not nrm.always_on and s['low_share'] >= 0.6:
            ev.append(f"{s['low_share']:.0%} of the hours fall in periods that are normally low-load ({_when_desc(s)}).")
            ev.append(f"Average {s['a_mean']:.0f} kWh per hour against {s['e_mean']:.0f} expected ({s['ratio']:.1f}\u00d7).")
            return 'AFTER_HOURS_LOAD', 'strong' if (s['low_share'] >= 0.85 and s['ratio'] >= 1.5) else 'moderate', ev
        if n >= 12 or (nrm.always_on and n >= 6):
            ev.append(f"Consumption was {s['ratio']:.1f}\u00d7 normal for {fmt_duration(n)}.")
            if s['base_ratio'] is not None and s['base_ratio'] >= 1.15:
                ev.append(f"Even the normally quiet hours ran {s['base_ratio'] - 1:.0%} above normal, so the extra load is continuous.")
                return 'SUSTAINED_HIGH', 'strong' if n >= 24 else 'moderate', ev
            return 'SUSTAINED_HIGH', 'moderate', ev
        ev.append(f"Consumption was {s['ratio']:.1f}\u00d7 normal for {fmt_duration(n)} during normal operating hours.")
        return 'SHORT_HIGH', 'moderate' if s['ratio'] >= 1.4 else 'weak', ev
    ev.append(f"Consumption was {s['ratio']:.0%} of the normal level for {fmt_duration(n)}.")
    return 'REDUCED_LOAD', 'moderate' if n >= 6 else 'weak', ev


def _severity(mean_abs_z: float, n_valid: int, impact_days: float) -> str:
    z_rank = 2 if mean_abs_z >= 10 else 1 if mean_abs_z >= 5 else 0
    if n_valid <= 3:
        z_rank = min(z_rank, 1)
    i_rank = 2 if impact_days >= 0.5 else 1 if impact_days >= 0.15 else 0
    return ('low', 'medium', 'high')[max(z_rank, i_rank)]


def _summary(cause: str, s: dict, when: str, dur: str) -> str:
    label = CAUSES[cause]['label']
    if cause == 'DROPOUT':
        tail = f"The meter read about zero; roughly {_kwh(-s['excess'])} of normal consumption was not recorded."
    elif cause == 'STUCK_READING':
        tail = f"The reading stayed at about {s['a_med']:.1f} kWh; the values are probably not real measurements."
    elif cause == 'SCHEDULE_SHIFT':
        tail = f"The daily pattern ran {abs(s['shift_h'])} h {'earlier' if s['shift_h'] < 0 else 'later'} than normal."
    elif cause == 'ERRATIC':
        tail = 'Consumption swung above and below normal.'
    elif s['direction'] == 'above':
        tail = f"Consumption was {s['ratio']:.1f}\u00d7 the normal level, about {_kwh(s['excess'])} more than expected."
    else:
        tail = f"Consumption was {s['ratio']:.0%} of the normal level, about {_kwh(s['excess'])} less than expected."
    return f'{when} ({dur}): {label}. {tail}'


def model_drivers(ctx: BuildingContext, i0: int, i1: int, k: int = 3) -> list:
    if ctx.contrib_pos.size == 0:
        return []
    lo, hi = np.searchsorted(ctx.contrib_pos, [i0, i1 + 1])
    if hi <= lo:
        return []
    mean = ctx.contrib_mat[lo:hi].mean(axis=0)
    pos_total = float(mean[mean > 0].sum()) or 1.0
    out = []
    for j in np.argsort(-mean):
        f = ctx.features[j]
        if mean[j] < 0.2:
            break
        if f in CALENDAR_FEATURES:
            continue
        out.append({'feature': f, 'text': driver_text(f), 'weight': float(mean[j]), 'share': float(mean[j] / pos_total)})
        if len(out) == k:
            break
    return out


# ------------------------------------------------------------------ main entry
MERGEABLE = {'SCHEDULE_SHIFT', 'REDUCED_LOAD', 'AFTER_HOURS_LOAD', 'SUSTAINED_HIGH', 'SHORT_HIGH', 'ERRATIC'}
MERGE_GAP_H = 16          # same-pattern periods closer than this (e.g. consecutive days) are reported as one finding


def assess_alert(confidence: str, detected_by: str, mean_abs_z: float, ratio: float, cfg: AuditConfig) -> tuple:
    if confidence != 'low':
        return 'finding', ''
    if detected_by != 'model':
        return 'review_candidate', 'Low-confidence alert; review the data and context before acting.'
    if mean_abs_z <= cfg.weak_alert_max_z and abs(ratio - 1.0) <= cfg.weak_alert_ratio_tolerance:
        return ('weak_non_actionable',
                f'Model-only alert is near the normal pattern (mean |z| {mean_abs_z:.1f}, ratio {ratio:.2f}x); '
                'retained for transparency, but not actionable on its own.')
    return 'review_candidate', 'Low-confidence, model-only alert; the normal-pattern check gives limited support.'


def _make_event(ctx: BuildingContext, i0: int, i1: int, mask=None) -> Optional[Event]:
    nrm, cfg = ctx.nrm, ctx.cfg
    avg_day = max(float(nrm.kpis.get('avg_daily_kwh') or 1.0), 1e-6)
    s = _stats(i0, i1, ctx, mask)
    if s['n_valid'] == 0:
        return None
    names = sorted({ctx.holiday_names[d] for d in nrm.index[i0:i1 + 1].date if d in ctx.holiday_names})
    hol_text = f" ({', '.join(names[:2])})" if names else ''
    cause, match, evidence = classify(s, ctx, hol_text)
    cat = CAUSES[cause]
    fm, fs = ctx.flag_model[i0:i1 + 1], ctx.flag_stat[i0:i1 + 1]
    by = 'both' if (fm.any() and fs.any()) else ('model' if fm.any() else 'statistical')
    mp = float(np.nanmax(ctx.score[i0:i1 + 1])) if np.isfinite(ctx.score[i0:i1 + 1]).any() else None
    if by == 'both':
        conf = 'high'
    elif by == 'statistical':
        conf = 'high' if s['mean_abs_z'] >= 6 else 'medium'
    else:                                      # the model alone, and the building's own normal pattern does not back it up
        conf = 'medium' if s['mean_abs_z'] >= 4.5 else 'low'
    if cause == 'STUCK_READING':               # a long run of identical readings is evidence in itself, whatever the level
        conf = {'strong': 'high', 'moderate': 'medium', 'weak': 'low'}[match]
    alert_assessment, alert_note = assess_alert(conf, by, s['mean_abs_z'], s['ratio'], cfg)
    start, end = nrm.index[i0], nrm.index[i1]
    tags = []
    if s['holiday_share'] >= 0.5:
        tags.append('public holiday')
    elif s['weekend_share'] >= 0.6:
        tags.append('weekend')
    if s['night_share'] >= 0.6:
        tags.append('overnight')
    for sh in nrm.level_shifts:
        if start - pd.Timedelta(days=5) <= sh['date'] <= end + pd.Timedelta(days=5):
            tags.append('near a change of normal level')
            evidence.append(f"Close to a change in this building's normal level on {sh['date']:%d %b %Y} "
                            f"({sh['pct']:+.0f}%); the new normal may explain part of it.")
            on_step = start - pd.Timedelta(hours=36) <= sh['date'] <= end + pd.Timedelta(hours=36)
            if on_step and s['n_valid'] <= 12 and (s['direction'] == 'above') == (sh['direction'] == 'up'):
                conf = 'low'
                evidence.append('A short deviation exactly at the change of level: most likely the transition itself, '
                                'not a separate problem.')
            break
    drivers = model_drivers(ctx, i0, i1) if by != 'statistical' else []
    sev = _severity(s['mean_abs_z'], s['n_valid'], abs(s['excess']) / avg_day)
    ev = Event(
        building=ctx.name, bid=ctx.bid, i0=i0, i1=i1, start=start, end=end, n_hours=i1 - i0 + 1, n_valid=s['n_valid'],
        n_abnormal=s['n_valid'], detected_by=by, model_peak=mp, mean_abs_z=s['mean_abs_z'], peak_z=s['peak_z'],
        actual_kwh=s['A'], expected_kwh=s['E'], excess_kwh=s['excess'], ratio=s['ratio'], direction=s['direction'],
        severity=sev, confidence=conf, cause=cause, cause_label=cat['label'], group=cat['group'], match=match,
        meaning=cat['meaning'], evidence=evidence, likely=list(cat['likely']), checks=list(cat['checks']),
        tags=tags, drivers=drivers, summary=_summary(cause, s, fmt_when(start, end), fmt_duration(i1 - i0 + 1)),
        cost_currency=cfg.currency, tariff_per_kwh=cfg.tariff_per_kwh,
        alert_assessment=alert_assessment, alert_assessment_note=alert_note)
    if cfg.tariff_per_kwh is not None:
        ev.cost = ev.excess_kwh * cfg.tariff_per_kwh
    return ev


def _consolidate(ctx: BuildingContext, events: list) -> list:
    """Periods of the same kind a few hours apart (a schedule shift on four consecutive days, after-hours load on both
    weekend nights) are one finding for the auditor. Statistics are pooled over the abnormal hours only."""
    events = sorted(events, key=lambda e: e.start)
    out: list = []
    group: list = []

    def flush():
        if len(group) == 1:
            out.append(group[0])
        elif group:
            mask = np.zeros(len(ctx.nrm.index), bool)
            for g in group:
                mask[g.i0:g.i1 + 1] = True
            merged = _make_event(ctx, group[0].i0, group[-1].i1, mask)
            out.extend([merged] if merged is not None else group)
        group.clear()

    for e in events:
        if group and e.cause == group[-1].cause and e.cause in MERGEABLE and e.confidence != 'low' and group[-1].confidence != 'low' \
                and (e.start - (group[-1].end + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1) <= MERGE_GAP_H:
            group.append(e)
        else:
            flush()
            group.append(e)
    flush()
    return out


def _merge_schedule_shifts(ctx: BuildingContext, events: list) -> list:
    """A schedule that runs hours early or late for several days shows up as separate pieces (an early ramp that looks like
    'after-hours load', an early finish that looks like 'closure'). Pool neighbouring periods and keep the merge only if the
    pooled hours are best explained as a shifted schedule."""
    events = sorted(events, key=lambda e: e.start)
    distinct = {'DROPOUT', 'STUCK_READING', 'SPIKE'}
    out: list = []
    i = 0
    while i < len(events):
        j = i
        while (j + 1 < len(events) and events[j].confidence != 'low' and events[j + 1].confidence != 'low'
               and events[j].cause not in distinct and events[j + 1].cause not in distinct
               and (events[j + 1].start - (events[j].end + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1) <= MERGE_GAP_H):
            j += 1
        run = events[i:j + 1]
        merged = None
        if len(run) >= 2:
            for sub in (run, run[1:], run[:-1]):
                if len(sub) < 2:
                    continue
                mask = np.zeros(len(ctx.nrm.index), bool)
                for g in sub:
                    mask[g.i0:g.i1 + 1] = True
                cand = _make_event(ctx, sub[0].i0, sub[-1].i1, mask)
                if cand is not None and cand.cause == 'SCHEDULE_SHIFT' and cand.confidence != 'low':
                    merged, used = cand, sub
                    break
        if merged is not None:
            out.extend([e for e in run if e not in used])
            out.append(merged)
        else:
            out.extend(run)
        i = j + 1
    return sorted(out, key=lambda e: e.start)


def describe_events(ctx: BuildingContext, spans: list) -> list:
    events = [e for e in (_make_event(ctx, i0, i1) for i0, i1 in spans) if e is not None]
    events = _consolidate(ctx, events)
    events = _merge_schedule_shifts(ctx, events)
    _mark_recurrence(events)
    _mark_after_outage(events)
    return events


def _mark_recurrence(events: list) -> None:
    groups = defaultdict(list)
    for e in events:
        if e.confidence != 'low':
            groups[(e.cause, e.start.dayofweek, e.start.hour // 3)].append(e)
    for (cause, dow, h3), evs in groups.items():
        if len(evs) >= 3 and cause != 'UNCLASSIFIED':
            hrs = int(np.median([e.start.hour for e in evs]))
            note = f"The same pattern appeared {len(evs)} times, usually starting on {DAY_NAMES[dow]} around {hrs:02d}:00."
            for e in evs:
                e.recurring, e.recurrence_note = True, note
                e.tags.append('recurring')
                e.evidence.append(note + ' A repeating pattern usually points to a schedule or control setting, not a one-off.')


def _mark_after_outage(events: list) -> None:
    drops = [e for e in events if e.cause == 'DROPOUT' and e.confidence != 'low']
    for e in events:
        if e.cause == 'DROPOUT' or e.direction != 'above' or e.confidence == 'low':
            continue
        for d in drops:
            gap = (e.start - (d.end + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1)
            if 0 <= gap <= 8:
                e.tags.append('follows a power loss')
                e.evidence.append(f"Starts {gap:.0f} h after a power-loss / dropout period: this may be a recovery surge "
                                  f"(equipment restarting together, batteries recharging).")
                break
