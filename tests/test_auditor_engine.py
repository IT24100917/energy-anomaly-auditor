"""The three steps, checked against synthetic buildings with KNOWN injected faults."""
import numpy as np
import pandas as pd
import pytest

from energy_auditor import demo
from energy_auditor.audit import run_audit
from energy_auditor.baseline import learn_normal_pattern
from energy_auditor.config import AuditConfig, ConfigError
from energy_auditor.explain import assess_alert
from energy_auditor.ingest import IngestError
from energy_auditor.report import events_frame


def _nrm(df):
    s = df.set_index('timestamp').meter_reading
    idx = pd.date_range(s.index.min(), s.index.max(), freq='h')
    return learn_normal_pattern('b', idx, s.reindex(idx).to_numpy(), cfg=AuditConfig())


# ---------------------------------------------------------------- step 1: normal pattern
def test_normal_pattern_recovers_the_weekly_rhythm():
    df, _ = demo.make_building('office', days=200, seed=3, peak=120.0)
    n = _nrm(df)
    k = n.kpis
    assert 35 < k['base_load_kwh'] < 48            # truth: 0.33 * 120 * season ~ 40
    assert 105 < k['peak_load_kwh'] < 135          # truth: ~120
    assert k['operating_hours']['Mon-Fri'].startswith('07:00-') or k['operating_hours']['Mon-Fri'].startswith('06:00-')
    assert k['operating_hours']['Sun'] == 'base load only'
    assert not n.always_on


def test_flat_telecom_profile_is_recognised_as_always_on():
    df, _ = demo.make_building('telecom', days=200, seed=3, peak=180.0)
    assert _nrm(df).always_on


def test_clean_building_stays_quiet():
    for seed in range(4):
        df, _ = demo.make_building('office', days=250, seed=seed)
        n = _nrm(df)
        v = np.isfinite(n.z)
        assert (np.abs(n.z[v]) > 4).mean() < 0.002


def test_permanent_step_is_a_regime_change_not_a_flood_of_anomalies(portfolio_result):
    res, truth = portfolio_result
    wh = next(b for b in res.buildings if b.name == 'Warehouse')
    assert len(wh.nrm.level_shifts) == 1
    sh = wh.nrm.level_shifts[0]
    assert -40 < sh['pct'] < -30
    assert abs((sh['date'] - pd.Timestamp('2025-07-29')).days) <= 1
    assert [e for e in wh.events if e.confidence != 'low'] == []


# ---------------------------------------------------------------- steps 2 and 3: detect + explain
def test_every_injected_fault_is_found_and_named_correctly(portfolio_result):
    res, truth = portfolio_result
    m = demo.score_against_truth(res, truth)
    assert m['truth'] == 13
    assert m['recall'] >= 0.95, m['missed']
    assert m['cause_accuracy'] >= 0.95, m['wrong_cause']
    assert m['false_findings'] <= 1


def test_clean_buildings_have_no_findings(portfolio_result):
    res, _ = portfolio_result
    for name in ('Branch Office', 'Warehouse'):
        b = next(b for b in res.buildings if b.name == name)
        assert not [e for e in b.events if e.confidence != 'low'], name


def test_repeating_saturday_night_pattern_is_flagged_as_recurring(portfolio_result):
    res, _ = portfolio_result
    hq = next(b for b in res.buildings if b.name == 'HQ Office')
    ah = [e for e in hq.events if e.cause == 'AFTER_HOURS_LOAD' and e.confidence != 'low']
    assert len(ah) == 3 and all(e.recurring for e in ah)
    assert all(e.start.dayofweek == 5 for e in ah)


def test_timing_is_accurate_to_the_hour_for_a_clean_fault(portfolio_result):
    res, truth = portfolio_result
    hq = next(b for b in res.buildings if b.name == 'HQ Office')
    t = next(t for t in truth['HQ Office'] if t['cause'] == 'SUSTAINED_HIGH')
    e = next(e for e in hq.events if e.cause == 'SUSTAINED_HIGH')
    assert abs((e.start - t['start']) / pd.Timedelta(hours=1)) <= 1
    assert abs((e.end - t['end']) / pd.Timedelta(hours=1)) <= 1
    assert e.excess_kwh > 0 and e.group == 'waste'


def test_dropout_is_not_counted_as_avoidable_waste(portfolio_result):
    res, _ = portfolio_result
    drops = [e for e in res.events if e.cause == 'DROPOUT']
    assert drops and all(e.group == 'data' and e.excess_kwh < 0 for e in drops)
    # only findings the building's own pattern supports count; low-confidence alerts never inflate the total
    waste_total = sum(e.excess_kwh for e in res.events if e.group == 'waste' and e.excess_kwh > 0 and e.confidence != 'low')
    assert res.summary['avoidable_kwh'] == pytest.approx(waste_total)
    assert any(e.confidence == 'low' and e.group == 'waste' and e.excess_kwh > 0 for e in res.events)


def test_tariff_exports_signed_value_delta_for_each_event(model):
    df, _ = demo.make_building('office', days=120, seed=2, events=[
        {'kind': 'AFTER_HOURS_LOAD', 'day': 40, 'hour': 19, 'hours': 12},
        {'kind': 'DROPOUT', 'day': 60, 'hour': 3, 'hours': 3},
    ])
    res = run_audit(df.to_csv(index=False).encode(), 'tariff.csv', AuditConfig(tariff_per_kwh=45.0), model)
    assert res.events
    assert all(e.cost == pytest.approx(e.excess_kwh * 45.0) for e in res.events)
    rows = events_frame(res)
    assert rows['cost'].notna().all()
    assert set(rows['cost_status']) == {'estimated_value_delta'}
    assert set(rows['cost_currency']) == {'LKR'}


def test_near_normal_model_only_alerts_are_labeled_weak_and_thresholds_configurable():
    default = AuditConfig()
    assert assess_alert('low', 'model', 0.7, 1.04, default)[0] == 'weak_non_actionable'
    assert assess_alert('low', 'model', 0.7, 1.2, default)[0] == 'review_candidate'
    strict = AuditConfig(weak_alert_max_z=0.5, weak_alert_ratio_tolerance=0.05)
    assert assess_alert('low', 'model', 0.7, 1.04, strict)[0] == 'review_candidate'


@pytest.mark.parametrize(('hours', 'factor', 'detected'), [(1, 0.85, False), (1, 0.60, True), (8, 0.70, True)])
def test_short_reduction_policy_varies_by_magnitude_and_duration(hours, factor, detected):
    frame, _ = demo.make_building('office', days=120, seed=19, start='2025-01-06')
    start = pd.Timestamp('2025-02-07 03:00')
    mask = frame['timestamp'].between(start, start + pd.Timedelta(hours=hours - 1))
    frame.loc[mask, 'meter_reading'] *= factor
    result = run_audit(frame.to_csv(index=False).encode(), 'reduction.csv',
                       AuditConfig(detector='statistical'), None)
    overlapping = [e for e in result.events if e.start <= start + pd.Timedelta(hours=hours - 1) and e.end >= start]
    assert bool(overlapping) is detected
    if overlapping:
        assert all(e.confidence != 'low' for e in overlapping)


def test_single_hour_threshold_is_validated():
    with pytest.raises(ConfigError, match='stat_single_hour_z'):
        AuditConfig(stat_single_hour_z=1.0).validate()


def test_evidence_and_checklist_are_attached(portfolio_result):
    res, _ = portfolio_result
    for e in res.events:
        if e.confidence == 'low':
            continue
        assert e.evidence and e.checks and e.likely and e.summary
    ah = next(e for e in res.events if e.cause == 'AFTER_HOURS_LOAD')
    assert ah.drivers, 'model drivers should be listed for model-flagged periods'


def test_hybrid_beats_statistical_alone_on_stuck_readings(model):
    df, truth = demo.demo_portfolio(days=300, seed=104, noise_scale=3.0)
    csv = df.to_csv(index=False).encode()
    hy = demo.score_against_truth(run_audit(csv, 'p.csv', AuditConfig(), model), truth)
    st = demo.score_against_truth(run_audit(csv, 'p.csv', AuditConfig(detector='statistical'), None), truth)
    assert hy['recall'] >= st['recall']


def test_works_without_a_model():
    df, truth = demo.demo_portfolio(days=300, seed=7)
    res = run_audit(df.to_csv(index=False).encode(), 'p.csv', AuditConfig(), None)
    assert res.cfg.detector == 'statistical'
    assert any('No detection model' in w for w in res.warnings)
    assert demo.score_against_truth(res, truth)['recall'] >= 0.85


def test_leap_year_event_at_final_hour_does_not_index_past_series():
    idx = pd.date_range('2024-01-01', periods=8784, freq='h')
    rng = np.random.default_rng(42)
    reading = np.asarray(100 + 15 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, len(idx)))
    reading[-12:] *= 2
    frame = pd.DataFrame({'timestamp': idx, 'meter_reading': reading})

    result = run_audit(frame.to_csv(index=False).encode(), 'leap.csv',
                       AuditConfig(detector='statistical'), None)

    assert len(result.buildings[0].nrm.index) == 8784
    assert any(event.i1 == 8783 for event in result.events)


def test_audit_rejects_timestamp_spans_that_expand_to_too_many_hours():
    idx = pd.date_range('2025-01-01', periods=28 * 24, freq='h')
    frame = pd.DataFrame({'timestamp': idx, 'meter_reading': 100.0})
    frame.loc[len(frame)] = [pd.Timestamp('2300-01-01'), 100.0]

    with pytest.raises(IngestError, match='hourly slots.*Check for incorrect timestamps'):
        run_audit(frame.to_csv(index=False).encode(), 'long-span.csv',
                  AuditConfig(detector='statistical'), None)


@pytest.mark.parametrize('seed,noise', [(1, 1.0), (2, 1.0), (3, 2.0)])
def test_robust_across_seeds_and_noise(model, seed, noise):
    df, truth = demo.demo_portfolio(days=300, seed=100 + seed, noise_scale=noise)
    m = demo.score_against_truth(run_audit(df.to_csv(index=False).encode(), 'p.csv', AuditConfig(), model), truth)
    assert m['recall'] >= 0.9, m['missed']
    assert m['cause_accuracy'] >= 0.9, m['wrong_cause']
    assert m['false_findings'] <= 2


# ---------------------------------------------------------------- holidays: the data decides
def test_holiday_calendar_is_ignored_for_a_building_that_does_not_close(model):
    df, _ = demo.make_building('office', days=300, seed=5, events=[{'kind': 'AFTER_HOURS_LOAD', 'day': 40, 'hour': 19, 'hours': 12}])
    res = run_audit(df.to_csv(index=False).encode(), 'b.csv', AuditConfig(holiday_country='LK', building_name='b'), model)
    assert 'ordinary days' in res.buildings[0].quality['holiday_note']
    assert res.summary['events'] == 1 and res.summary['by_cause'] == {'AFTER_HOURS_LOAD': 1}


def test_holiday_calendar_is_used_for_a_building_that_closes(model):
    df, _ = demo.make_building('office', days=300, seed=5, holiday_country='LK',
                               events=[{'kind': 'AFTER_HOURS_LOAD', 'day': 40, 'hour': 19, 'hours': 12}])
    res = run_audit(df.to_csv(index=False).encode(), 'b.csv', AuditConfig(holiday_country='LK', building_name='b'), model)
    assert 'treated as Sundays' in res.buildings[0].quality['holiday_note']
    assert res.summary['events'] == 1
    off = run_audit(df.to_csv(index=False).encode(), 'b.csv', AuditConfig(building_name='b'), model)
    closures = [e for e in off.events if e.cause == 'HOLIDAY_CLOSURE']
    assert len(closures) >= 10 and all(e.group == 'expected' for e in closures)      # without a calendar they are 'probably expected', not waste


def test_year_outside_the_holiday_calendar_gives_a_warning(model):
    df, _ = demo.make_building('office', days=120, seed=2, start='2028-01-03')
    res = run_audit(df.to_csv(index=False).encode(), 'b.csv', AuditConfig(holiday_country='LK', building_name='b'), model)
    assert any('only covers up to' in w for w in res.warnings)


# ---------------------------------------------------------------- config
def test_config_validation_messages_are_readable():
    with pytest.raises(ConfigError, match='detector'):
        AuditConfig(detector='magic').validate()
    with pytest.raises(ConfigError, match='number'):
        AuditConfig.from_mapping({'tariff-per-kwh': 'cheap'})
    c = AuditConfig.from_mapping({'Holiday-Country': 'lk', 'tariff-per-kwh': '45', 'unknown-key': 'x', 'unit': ' KWH '})
    assert c.holiday_country == 'LK' and c.tariff_per_kwh == 45.0 and c.unit == 'kwh'
