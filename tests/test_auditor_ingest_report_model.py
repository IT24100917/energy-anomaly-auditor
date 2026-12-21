import io
import json

import numpy as np
import pandas as pd
import pytest

from energy_auditor import demo
from energy_auditor.audit import run_audit
from energy_auditor.config import AuditConfig
from energy_auditor.ingest import IngestError, ingest
from energy_auditor.model import ModelBundle, ModelError
from energy_auditor.report import source_revision, write_outputs


@pytest.fixture(scope='module')
def hq():
    return demo.make_building('office', days=120, seed=1)[0]


# ---------------------------------------------------------------- ingestion
def test_day_first_dates_semicolons_and_odd_column_names(hq):
    d = pd.DataFrame({'Date Time': hq.timestamp.dt.strftime('%d/%m/%Y %H:%M'), 'Consumption (kWh)': hq.meter_reading})
    r = ingest(d.to_csv(index=False, sep=';').encode(), 'hq_office.csv')
    assert r.frame.timestamp.min() == hq.timestamp.min() and list(r.names.values()) == ['hq_office']


def test_short_and_long_histories_have_expected_seasonal_warning():
    short, _ = demo.make_building('office', days=45, seed=3)
    long, _ = demo.make_building('office', days=200, seed=3)
    short_result = ingest(short.to_csv(index=False).encode(), 'short.csv')
    long_result = ingest(long.to_csv(index=False).encode(), 'long.csv')
    assert any('Less than 6 months' in warning for warning in short_result.warnings)
    assert not any('Less than 6 months' in warning for warning in long_result.warnings)


def test_genuinely_ambiguous_dates_resolve_to_day_first():
    idx = pd.date_range('2025-01-01', periods=12 * 24, freq='h')       # 1-12 Jan: every day <= 12
    d = pd.DataFrame({'timestamp': idx.strftime('%d/%m/%Y %H:%M'), 'meter_reading': 100.0 + idx.hour})
    r = ingest(d.to_csv(index=False).encode(), 'a.csv', AuditConfig(min_days=7))
    assert r.frame.timestamp.min() == pd.Timestamp('2025-01-01') and r.frame.timestamp.max() == pd.Timestamp('2025-01-12 23:00')


def test_fifteen_minute_energy_is_summed_to_hours():
    q = pd.DataFrame({'timestamp': pd.date_range('2025-01-06', periods=120 * 24 * 4, freq='15min'), 'kwh': 10.0})
    r = ingest(q.to_csv(index=False).encode(), 'q.csv')
    assert np.allclose(r.frame.meter_reading.dropna(), 40.0)


def test_power_readings_are_averaged_not_summed():
    q = pd.DataFrame({'timestamp': pd.date_range('2025-01-06', periods=120 * 24 * 4, freq='15min'), 'power_kw': 50.0})
    r = ingest(q.to_csv(index=False).encode(), 'q.csv', AuditConfig(unit='kw'))
    assert np.allclose(r.frame.meter_reading.dropna(), 50.0)


def test_wide_excel_file_becomes_one_building_per_column(hq):
    w = pd.DataFrame({'Timestamp': hq.timestamp, 'Meter 101': hq.meter_reading, 'Meter 102': hq.meter_reading * 0.5})
    buf = io.BytesIO()
    w.to_excel(buf, index=False)
    r = ingest(buf.getvalue(), 'wide.xlsx')
    assert sorted(r.names.values()) == ['Meter 101', 'Meter 102']


def test_cumulative_register_is_converted_to_consumption():
    c = pd.DataFrame({'timestamp': pd.date_range('2025-01-06', periods=120 * 24, freq='h')})
    c['reading'] = np.cumsum(np.random.default_rng(0).uniform(5, 15, len(c))) + 5000
    r = ingest(c.to_csv(index=False).encode(), 'cum.csv')
    assert 4 < r.frame.meter_reading.median() < 16 and any('cumulative' in n for n in r.notes)


def test_unit_conversion_and_separate_date_time_columns(hq):
    d = pd.DataFrame({'Date': hq.timestamp.dt.strftime('%Y-%m-%d'), 'Time': hq.timestamp.dt.strftime('%H:%M:%S'),
                      'Wh': hq.meter_reading * 1000})
    r = ingest(d.to_csv(index=False).encode(), 'x.csv', AuditConfig(unit='wh'))
    assert r.frame.timestamp.min() == hq.timestamp.min()
    assert r.frame.meter_reading.median() == pytest.approx(hq.meter_reading.median())


def test_duplicates_are_dropped_not_double_counted(hq):
    dup = pd.concat([hq, hq.iloc[100:200]])
    r = ingest(dup.to_csv(index=False).encode(), 'd.csv')
    assert len(r.frame) == len(hq) and any('duplicate' in n for n in r.notes)


@pytest.mark.parametrize('blob,name,needle', [
    (b'', 'x.csv', 'empty'),
    (b'a,b\n1,2\n3,4\n', 'x.csv', 'date/time column'),
    (b'timestamp,kwh\nfoo,1\nbar,2\nbaz,3\n', 'g.csv', 'could not be understood'),
])
def test_unusable_files_give_readable_errors(blob, name, needle):
    with pytest.raises(IngestError, match=needle):
        ingest(blob, name)


def test_missing_timestamp_error_lists_available_columns():
    with pytest.raises(IngestError, match='Columns found: row_id, anomaly'):
        ingest(b'row_id,anomaly\n0,0\n1,1\n', 'sample_submission.csv')


def test_daily_data_and_too_little_data_are_rejected(hq):
    daily = pd.DataFrame({'timestamp': pd.date_range('2025-01-01', periods=200, freq='D'), 'kwh': 5.0})
    with pytest.raises(IngestError, match='daily'):
        ingest(daily.to_csv(index=False).encode(), 'd.csv')
    with pytest.raises(IngestError, match='too little data|at least'):
        ingest(hq.head(24 * 10).to_csv(index=False).encode(), 's.csv')


# ---------------------------------------------------------------- report and outputs
def test_outputs_are_complete_and_machine_readable(portfolio_result, tmp_path):
    res, _ = portfolio_result
    files = write_outputs(res, tmp_path, 'portfolio.csv')
    assert set(files) == {'report', 'events', 'normal_pattern', 'hourly', 'summary'}
    for f in files.values():
        assert (tmp_path / f).stat().st_size > 0
    s = json.loads((tmp_path / 'summary.json').read_text())
    assert s['headline']['events'] == res.summary['events'] and s['headline']['buildings'] == 4
    ev = pd.read_csv(tmp_path / 'events.csv')
    assert {'id', 'building', 'start', 'end_exclusive', 'cause', 'excess_kwh', 'what_to_check', 'confidence'} <= set(ev.columns)
    assert ev['cost_status'].eq('not_calculated_no_tariff').all()
    assert ev['model_is_demo'].all() and ev['model_notice'].str.contains('DEMO MODEL').all()
    assert ev['analysis_warnings'].str.contains('DEMO MODEL').all()
    assert ev['source_revision'].eq(source_revision()).all()
    hourly = pd.read_csv(tmp_path / 'hourly.csv.gz')
    assert {'expected_kwh', 'normal_low_kwh', 'normal_high_kwh', 'z', 'flag_model', 'flag_stat'} <= set(hourly.columns)
    assert hourly['model_is_demo'].all() and hourly['model_notice'].str.contains('DEMO MODEL').all()
    assert hourly['analysis_warnings'].str.contains('DEMO MODEL').all()
    normal = pd.read_csv(tmp_path / 'normal_pattern.csv')
    assert normal['model_is_demo'].all() and normal['model_notice'].str.contains('DEMO MODEL').all()
    assert normal['analysis_warnings'].str.contains('DEMO MODEL').all()
    assert normal['source_revision'].eq(source_revision()).all()
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert {'period_start', 'period_end'} <= set(summary['buildings'][0])
    assert summary['source_revision'] == source_revision()
    quality = summary['buildings'][0]['data_quality']
    assert quality['valid_hours'] + quality['missing_hours'] == quality['expected_hours']
    assert quality['coverage_pct'] == pytest.approx(100 * quality['valid_hours'] / quality['expected_hours'])


def test_report_is_self_contained_and_shows_the_three_steps(portfolio_result, tmp_path):
    res, _ = portfolio_result
    write_outputs(res, tmp_path, 'portfolio.csv')
    html = (tmp_path / 'report.html').read_text(encoding='utf-8')
    assert 'DEMO MODEL' in html                                    # the bundled model is a demo and says so
    assert 'estimated event value delta' in html
    assert f'source commit {source_revision()}' in html
    assert 'first through last timestamp' in html and 'nonnumeric and absent readings' in html
    for needle in ('1 &middot; The normal pattern', '2 &middot; Abnormal periods', '3 &middot; Why: finding by finding', 'What to check'):
        assert needle in html
    assert 'http://' not in html.replace('http://www.w3.org', '') and 'https://' not in html     # no external resources


def test_hostile_text_in_the_file_cannot_inject_html(model, tmp_path):
    evil = '<script>alert(1)</script>'
    df, _ = demo.make_building('office', days=120, seed=1, events=[{'kind': 'AFTER_HOURS_LOAD', 'day': 40, 'hour': 19, 'hours': 12}])
    df.insert(0, 'building_id', evil)
    res = run_audit(df.to_csv(index=False).encode(), '"><img src=x onerror=alert(2)>.csv', AuditConfig(), model)
    write_outputs(res, tmp_path, '"><img src=x onerror=alert(2)>.csv')
    html = (tmp_path / 'report.html').read_text(encoding='utf-8')
    assert evil not in html and '<img src=x' not in html and '&lt;script&gt;' in html


# ---------------------------------------------------------------- model bundle
def test_model_bundle_detects_tampering(model, tmp_path):
    for n in ('model.txt', 'meta.json'):
        (tmp_path / n).write_bytes((model.path / n).read_bytes())
    ModelBundle.load(tmp_path)                                      # intact: fine
    (tmp_path / 'model.txt').write_text((tmp_path / 'model.txt').read_text() + '\n# tampered')
    with pytest.raises(ModelError, match='does not match'):
        ModelBundle.load(tmp_path)


def test_missing_model_gives_a_readable_error(tmp_path):
    with pytest.raises(ModelError, match='train_export'):
        ModelBundle.load(tmp_path)


def test_model_scores_are_probabilities_and_contributions_have_the_right_shape(model):
    from src import features as F
    df, _ = demo.make_building('office', days=60, seed=2)
    df.insert(0, 'building_id', 0)
    feat = F.build_features(F.complete_hours(df), window='centered')
    X = feat[feat.meter_reading.notna()]
    p, c = model.predict(X), model.contributions(X.head(40))
    assert p.min() >= 0 and p.max() <= 1 and c.shape == (40, len(model.features))


def test_scale_warning_for_data_in_the_wrong_unit(model):
    warning = model.scale_warning(5.1)
    assert warning is not None and 'after unit conversion' in warning
    assert 'smaller meter or sub-meter can be valid' in warning and 'reading type' in warning
    assert model.scale_warning(0.2) is not None and model.scale_warning(2_000_000.0) is not None
    assert model.scale_warning(150.0) is None
