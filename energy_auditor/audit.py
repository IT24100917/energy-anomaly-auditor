"""Run a complete audit: file in, findings out. This is the one function the CLI and the AWS Lambda both call."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src import features as F

from . import __version__
from .baseline import NormalPattern, learn_normal_pattern
from .causes import GROUPS
from .config import AuditConfig
from .detect import build_periods, dilate, runs, stat_flags
from .explain import BuildingContext, Event, describe_events
from .ingest import IngestError, IngestResult, ingest
from .model import ModelBundle

CHUNK = 25                    # buildings featurised at a time (keeps memory flat for big portfolios)
MAX_EXPANDED_HOURS = 2_000_000
FLAG_RATE_WARN = 0.15         # model flags more than this share of hours -> probably not like the training data


@dataclass
class BuildingAudit:
    name: str
    bid: int
    nrm: NormalPattern
    flag_model: np.ndarray
    flag_stat: np.ndarray
    events: list
    quality: dict
    warnings: list = field(default_factory=list)
    hourly: Optional[pd.DataFrame] = None          # per-hour table for the CSV output; dropped after writing


@dataclass
class AuditResult:
    cfg: AuditConfig
    model_info: Optional[dict]
    notes: list
    warnings: list
    skipped: dict
    mapping: dict
    buildings: list
    events: list
    summary: dict
    seconds: float = 0.0


def holiday_lookup(country: str, years: list) -> tuple:
    """Return ({date: name}, warnings)."""
    if not country:
        return {}, []
    try:
        import holidays as H
        try:
            cal = H.country_holidays(country, years=years, language='en_US')
        except Exception:  # noqa: BLE001
            cal = H.country_holidays(country, years=years)
        cls = getattr(H, country, None)
        end = getattr(cls, 'end_year', None) if cls is not None else None
        warn = []
        if end is not None and max(years) > end:
            warn.append(f'The holiday calendar for {country} only covers up to {end}, so holidays in '
                        f'{", ".join(str(y) for y in years if y > end)} are not taken into account. Closures on those '
                        f'dates may appear as anomalies.')
        elif len(cal) == 0:
            warn.append(f'No public holidays were found for "{country}" in {years}. Check the country code (e.g. LK).')
        return {d: n for d, n in cal.items()}, warn
    except Exception as e:  # noqa: BLE001
        return {}, [f'Holiday calendar for "{country}" could not be loaded ({type(e).__name__}); holidays were ignored.']


def holiday_effect(index: pd.DatetimeIndex, reading: np.ndarray, cal: np.ndarray) -> tuple:
    """Do public holidays that fall on weekdays look like Sundays for this building? Returns (use_as_sunday, explanation).
    A 24/7 site (telecom exchange, hospital) does not close on holidays; trusting the calendar blindly would flag every
    holiday as 'after-hours load'."""
    df = pd.DataFrame({'d': index.normalize(), 'r': reading, 'dow': index.dayofweek, 'hol': cal}).dropna(subset=['r'])
    g = df.groupby('d').agg(n=('r', 'size'), m=('r', 'mean'), dow=('dow', 'first'), hol=('hol', 'first'))
    g = g[g['n'] >= 18]
    wk, sun, hd = g[(g.dow < 5) & ~g.hol]['m'], g[(g.dow == 6) & ~g.hol]['m'], g[(g.dow < 5) & g.hol]['m']
    if len(hd) < 3 or len(wk) < 10 or len(sun) < 4:
        return False, 'too few public holidays on weekdays in this data to tell how the building behaves on them, so they were not treated specially'
    w, s_, h = float(wk.median()), float(sun.median()), float(hd.median())
    if w - s_ < 0.10 * w:
        return False, 'the load hardly differs between weekdays and Sundays here (an always-on site), so public holidays were not treated specially'
    frac = (w - h) / (w - s_)
    if frac >= 0.5:
        return True, f'on {len(hd)} weekday holidays the load fell {frac:.0%} of the way from a weekday to a Sunday, so holidays were treated as Sundays'
    return False, (f'on {len(hd)} weekday holidays the load fell only {frac:.0%} of the way from a weekday to a Sunday, '
                   f'so the building is not treated as closed on holidays and holidays were handled as ordinary days')


def _data_quality(name: str, nrm: NormalPattern, flat_prev: float, n_neg: int) -> dict:
    valid = np.isfinite(nrm.reading)
    miss = ~valid
    valid_hours = int(valid.sum())
    expected_hours = int(len(valid))
    gaps = [(nrm.index[s], e - s + 1) for s, e in runs(miss) if e - s + 1 >= 6]
    gaps.sort(key=lambda g: -g[1])
    zeros = int(np.sum(nrm.reading[valid] <= 0))
    return {'coverage_pct': float(100 * valid_hours / expected_hours) if expected_hours else 0.0,
            'valid_hours': valid_hours, 'expected_hours': expected_hours, 'missing_hours': int(miss.sum()),
            'gaps_ge_6h': [{'start': str(t), 'hours': int(h)} for t, h in gaps[:8]], 'n_gaps_ge_6h': len(gaps),
            'zero_hours': zeros, 'negative_hours': n_neg, 'repeat_share_pct': float(100 * flat_prev)}


def _analyse_building(name: str, bid: int, index: pd.DatetimeIndex, reading: np.ndarray, X: Optional[pd.DataFrame],
                      model: Optional[ModelBundle], cfg: AuditConfig, holiday_names: dict, warnings_out: list) -> BuildingAudit:
    n = len(index)
    valid = np.isfinite(reading)
    score = np.full(n, np.nan)
    flag_model = np.zeros(n, bool)
    contrib_pos, contrib_mat = np.zeros(0, int), np.zeros((0, 0))
    use_model = model is not None and cfg.detector in ('hybrid', 'model')
    if model is not None and X is not None:
        score[valid] = model.predict(X.loc[valid])
        if use_model:
            flag_model = np.isfinite(score) & (score >= model.threshold_for(cfg.sensitivity))
            if flag_model.any():
                rows = np.flatnonzero(flag_model)
                if len(rows) > 20000:                         # bound the SHAP work on pathological inputs
                    rows = rows[np.linspace(0, len(rows) - 1, 20000).astype(int)]
                pos_in_valid = np.searchsorted(np.flatnonzero(valid), rows)
                contrib_mat = model.contributions(X.loc[valid].iloc[pos_in_valid]).astype('float32')
                contrib_pos = rows
            if flag_model.mean() > FLAG_RATE_WARN:
                warnings_out.append(f'{name}: the model flags {100 * flag_model.mean():.0f}% of all hours. That is far more than '
                                    f'normal; the data probably differs from what the model was trained on (unit, very flat '
                                    f'meter, or different building type). Rely on the normal-pattern evidence.')
    cal = np.array([d in holiday_names for d in index.date]) if holiday_names else np.zeros(n, bool)
    hol, hol_note = cal, ''
    if cal.any():
        use, why = holiday_effect(index, reading, cal)
        hol, hol_note = (cal if use else np.zeros(n, bool)), f'Public holidays for {name}: {why}.'

    # The building's normal pattern is learned from its own data only. The model's flags must not shape it: if they did,
    # a wrong model flag would be 'confirmed' by a baseline that refuses to adapt (seen with the demo model on a step-change building).
    nrm = learn_normal_pattern(name, index, reading, hol, exclude=None, cfg=cfg, calendar_mask=cal)
    first = stat_flags(nrm, cfg)
    nrm = learn_normal_pattern(name, index, reading, hol, exclude=dilate(first, 2), cfg=cfg, calendar_mask=cal)   # pass 2: without the abnormal hours
    flag_stat = stat_flags(nrm, cfg)                                  # always computed: it corroborates (or not) the model
    flagged = flag_model | (flag_stat if cfg.detector in ('hybrid', 'statistical') else np.zeros(n, bool))
    spans = build_periods(flagged, nrm, cfg)

    rep = np.zeros(n, bool)
    rep[1:] = valid[1:] & valid[:-1] & (reading[1:] == reading[:-1])
    flat_prev = float(rep[valid].mean()) if valid.any() else 0.0
    ctx = BuildingContext(name=name, bid=bid, nrm=nrm, score=score, flag_model=flag_model, flag_stat=flag_stat, repeat=rep,
                          flat_prevalence=flat_prev, contrib_pos=contrib_pos, contrib_mat=contrib_mat,
                          features=model.features if model is not None else [], holiday_names=holiday_names, cfg=cfg)
    events = describe_events(ctx, spans)
    q = _data_quality(name, nrm, flat_prev, int(np.sum(reading[valid] < 0)))
    q['holiday_note'] = hol_note
    q['holidays_as_sunday'] = bool(hol.any())
    bw: list = []
    if model is not None and np.isfinite(np.nanmedian(reading)):
        w = model.scale_warning(float(np.nanmedian(reading)))
        if w:
            bw.append(f'{name}: {w} Current input conversion settings: unit={cfg.unit}, reading_type={cfg.reading_type}.')
    if q['coverage_pct'] < 90:
        bw.append(f"{name}: only {q['coverage_pct']:.0f}% of the hours have a reading.")
    hp = pd.DataFrame({'building': name, 'timestamp': index, 'meter_reading': reading,
                       'expected_kwh': nrm.expected, 'normal_low_kwh': nrm.lower, 'normal_high_kwh': nrm.upper,
                       'z': nrm.z, 'model_score': score, 'flag_model': flag_model, 'flag_stat': flag_stat})
    return BuildingAudit(name=name, bid=bid, nrm=nrm, flag_model=flag_model, flag_stat=flag_stat, events=events, quality=q,
                         warnings=bw, hourly=hp)


def _summarise(buildings: list, events: list, cfg: AuditConfig) -> dict:
    main = [e for e in events if e.confidence != 'low']
    total = float(sum(b.nrm.kpis['total_kwh'] for b in buildings))
    by_group = {g: {'events': 0, 'hours': 0, 'excess_kwh': 0.0} for g in GROUPS}
    for e in main:
        d = by_group[e.group]
        d['events'] += 1
        d['hours'] += e.n_abnormal
        d['excess_kwh'] += e.excess_kwh
    waste = sum(e.excess_kwh for e in main if e.group == 'waste' and e.excess_kwh > 0)
    per_building = []
    for b in buildings:
        ev = [e for e in b.events if e.confidence != 'low']
        per_building.append({
            'building': b.name, 'events': len(ev), 'high': sum(e.severity == 'high' for e in ev),
            'low_confidence': len(b.events) - len(ev), 'abnormal_hours': int(sum(e.n_abnormal for e in ev)),
            'avoidable_kwh': float(sum(e.excess_kwh for e in ev if e.group == 'waste' and e.excess_kwh > 0)),
            'total_kwh': b.nrm.kpis['total_kwh'], 'coverage_pct': b.quality['coverage_pct'],
            'valid_hours': b.quality['valid_hours'], 'expected_hours': b.quality['expected_hours'],
            'missing_hours': b.quality['missing_hours'],
            'period_start': str(b.nrm.kpis['first']), 'period_end': str(b.nrm.kpis['last']),
            'regime_changes': len(b.nrm.level_shifts)})
    return {
        'buildings': len(buildings), 'events': len(main), 'low_confidence_events': len(events) - len(main),
        'total_kwh': total, 'avoidable_kwh': float(waste), 'avoidable_pct': float(100 * waste / total) if total else 0.0,
        'avoidable_cost': None if cfg.tariff_per_kwh is None else float(waste * cfg.tariff_per_kwh),
        'by_group': by_group,
        'by_severity': {s: sum(e.severity == s for e in main) for s in ('high', 'medium', 'low')},
        'by_cause': {k: int(v) for k, v in pd.Series([e.cause for e in main]).value_counts().items()} if main else {},
        'regime_changes': sum(len(b.nrm.level_shifts) for b in buildings),
        'per_building': sorted(per_building, key=lambda r: -r['avoidable_kwh']),
    }


def run_audit(source, filename: str = '', cfg: Optional[AuditConfig] = None, model: Optional[ModelBundle] = None,
              progress: Optional[Callable[[str], None]] = None) -> AuditResult:
    t0 = time.time()
    cfg = (cfg or AuditConfig()).validate()
    say = progress or (lambda m: None)
    say('Reading the file')
    ing: IngestResult = ingest(source, filename, cfg)
    spans = ing.frame.groupby('building_id')['timestamp'].agg(['min', 'max'])
    expanded_hours = int((((spans['max'] - spans['min']) // pd.Timedelta(hours=1)) + 1).sum())
    if expanded_hours > MAX_EXPANDED_HOURS:
        raise IngestError(
            f'The data spans {expanded_hours:,} hourly slots after filling gaps; the audit limit is '
            f'{MAX_EXPANDED_HOURS:,}. Check for incorrect timestamps or split the file by building or period.'
        )
    notes, warnings = list(ing.notes), list(ing.warnings)
    if model is None and cfg.detector != 'statistical':
        warnings.append('No detection model was available, so only the statistical check against the normal pattern was used.')
        cfg.detector = 'statistical'
    if model is not None and model.is_demo:
        warnings.append('DEMO MODEL: the detection model was trained on synthetic data. Do not rely on these results for real decisions.')
    if cfg.detector == 'statistical':
        notes.append('Detection method: deviation from the normal pattern only (no trained model).')

    years = sorted(set(int(y) for y in ing.frame['timestamp'].dt.year.unique()))
    hol_names, hol_warn = holiday_lookup(cfg.holiday_country, years)
    warnings += hol_warn
    if cfg.holiday_country and hol_names:
        notes.append(f'A {cfg.holiday_country} public-holiday calendar was used; each building decides from its own data whether holidays behave like Sundays.')

    ids = list(ing.names)
    buildings: list = []
    for c0 in range(0, len(ids), CHUNK):
        chunk_ids = ids[c0:c0 + CHUNK]
        say(f'Learning normal patterns and checking buildings {c0 + 1}-{c0 + len(chunk_ids)} of {len(ids)}')
        hourly = F.complete_hours(ing.frame[ing.frame['building_id'].isin(chunk_ids)])
        feat = F.build_features(hourly, window=model.window) if model is not None else None
        for bid, g in (feat if feat is not None else hourly).groupby('building_id', sort=True):
            name = ing.names[int(bid)]
            index = pd.DatetimeIndex(g['timestamp'])
            reading = g['meter_reading'].to_numpy('float64')
            X = g if feat is not None else None
            ba = _analyse_building(name, int(bid), index, reading, X, model, cfg, hol_names, warnings)
            warnings += ba.warnings
            buildings.append(ba)
        del hourly, feat

    events = [e for b in buildings for e in b.events]
    main = sorted([e for e in events if e.confidence != 'low'], key=lambda e: -abs(e.excess_kwh))
    low = sorted([e for e in events if e.confidence == 'low'], key=lambda e: -abs(e.excess_kwh))
    for r, e in enumerate(main, 1):
        e.rank, e.id = r, f'E{r:02d}' if len(main) < 100 else f'E{r:03d}'
    for r, e in enumerate(low, 1):
        e.rank, e.id = len(main) + r, f'A{r:02d}' if len(low) < 100 else f'A{r:03d}'
    events = main + low
    for b in buildings:
        b.events.sort(key=lambda e: e.rank)
    summary = _summarise(buildings, events, cfg)
    say('Done')
    return AuditResult(cfg=cfg, model_info=model.describe() if model is not None else None, notes=notes, warnings=warnings,
                       skipped=ing.skipped, mapping=ing.mapping, buildings=buildings, events=events, summary=summary,
                       seconds=time.time() - t0)
