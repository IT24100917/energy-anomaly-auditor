"""Smoke and leakage tests. Run:  python tests/test_smoke.py   (or: pytest -q)
They use small synthetic data in the real Kaggle file layout, so they need no downloads."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data as D, features as F, models as M, pipeline as PL, synthetic  # noqa: E402

_CACHE = {}


def synth():
    if 'dir' not in _CACHE:
        d = Path(tempfile.mkdtemp())
        synthetic.make_synthetic(d, n_train=14, n_test=4, n_hours=900, seed=1)
        _CACHE['dir'] = d
    return _CACHE['dir']


def hourly():
    if 'hourly' not in _CACHE:
        raw, _ = D.load_split(synth(), 'train')
        _CACHE['hourly'] = F.complete_hours(raw)
    return _CACHE['hourly']


def test_file_merge_keeps_rows_and_adds_columns():
    raw, extra = D.load_split(synth(), 'train')
    n = len(pd.read_csv(synth() / 'train.csv'))
    assert len(raw) == n and 'primary_use' in extra and raw['anomaly'].isin([0, 1]).all()
    test, _ = D.load_split(synth(), 'test')
    assert 'row_id' in test.columns and 'anomaly' not in test.columns


def test_complete_hours_inserts_missing_rows_as_nan():
    h = hourly()
    counts = h.groupby('building_id').size()
    assert counts.nunique() == 1                                   # every building has the same, complete range
    missing = h['meter_reading'].isna()
    assert missing.sum() > 0 and h.loc[missing, 'anomaly'].isna().all()
    assert h['building_id'].notna().all()


def test_lag_24_means_24_hours_even_with_gaps():
    f = F.build_features(hourly(), 'past')
    b = f[f['building_id'] == f['building_id'].iloc[0]].set_index('timestamp')
    t = b.index[300]
    expected = b['y'].get(t - pd.Timedelta(hours=24))
    assert np.isclose(b.loc[t, 'lag_24'], expected, equal_nan=True)


def test_past_window_features_do_not_see_the_future():
    h = hourly()
    b = h['building_id'].iloc[0]
    t0 = h.loc[h['building_id'] == b, 'timestamp'].iloc[450]
    h2 = h.copy()
    later = (h2['building_id'] == b) & (h2['timestamp'] > t0)
    h2.loc[later, 'meter_reading'] = h2.loc[later, 'meter_reading'] * 7 + 3
    f1, f2 = F.build_features(h, 'centered'), F.build_features(h2, 'centered')
    m = (f1['building_id'] == b) & (f1['timestamp'] <= t0)
    for c in F.STRICT_PAST:
        assert np.allclose(f1.loc[m, c].to_numpy(float), f2.loc[m, c].to_numpy(float), equal_nan=True), c
    # the checks can fail: centred-window and whole-year context features DO change
    assert not np.allclose(f1.loc[m, 'lead_diff_1'].to_numpy(float), f2.loc[m, 'lead_diff_1'].to_numpy(float), equal_nan=True)
    assert not np.allclose(f1.loc[m, 'bld_z'].to_numpy(float), f2.loc[m, 'bld_z'].to_numpy(float), equal_nan=True)


def test_split_is_by_building_and_saved():
    h = hourly()
    with tempfile.TemporaryDirectory() as tmp:
        ids = PL.split_buildings(h, 4, 42, tmp)
        assert ids == PL.split_buildings(h, 4, 7, tmp)              # second call reuses the saved list
        try:
            PL.split_buildings(h, 9, 42, tmp)                        # a different size is refused, not silently reused
        except ValueError:
            pass
        else:
            raise AssertionError('mismatching saved split was accepted')
        fs = PL.featurize(h, ids, log=lambda *a: None)
        assert not set(fs['dev']['building_id']) & set(fs['final']['building_id'])
        assert set(fs['final']['building_id']) == set(ids)
        assert 'building_id' not in fs['features'] and 'anomaly' not in fs['features']


def test_shuffled_labels_give_chance_level_scores():
    h = hourly()
    ids = PL.split_buildings(h, 3, 42, tempfile.mkdtemp())
    fs = PL.featurize(h, ids, log=lambda *a: None)
    dev = fs['dev'].copy()
    rate = dev['anomaly'].mean()
    dev['anomaly'] = np.random.RandomState(0).permutation(dev['anomaly'].to_numpy())
    pr, _ = PL.cv_oof(dict(M.DEFAULTS, n_estimators=40), dev, fs['features'], n_splits=3, backend='sklearn')
    assert pr < 2.5 * rate, (pr, rate)                              # a leak would push this far above the base rate


def test_submission_validation():
    sample = pd.DataFrame({'row_id': np.arange(10), 'anomaly': 0})
    ok = pd.DataFrame({'row_id': np.arange(10)[::-1], 'anomaly': np.linspace(0, 1, 10)})
    D.check_submission(ok.sort_values('row_id'), sample)
    for bad in (ok.iloc[:-1], ok.assign(anomaly=np.nan), ok.assign(row_id=ok['row_id'] + 1)):
        try:
            D.check_submission(bad, sample)
        except ValueError:
            continue
        raise AssertionError('invalid submission accepted')


def test_test_file_variants_still_load():
    """Real test.csv may lack row_id, or the readings may sit in test_features.csv."""
    import shutil
    d = Path(tempfile.mkdtemp())
    for f in ('train.csv', 'train_features.csv', 'test.csv', 'test_features.csv'):
        shutil.copy(synth() / f, d / f)
    t = pd.read_csv(d / 'test.csv')
    tf = pd.read_csv(d / 'test_features.csv')
    # (a) no row_id column: position is used
    t.drop(columns='row_id').to_csv(d / 'test.csv', index=False)
    test, _ = D.load_split(d, 'test')
    assert (test['row_id'].to_numpy() == np.arange(len(test))).all()
    # (b) readings only in the features file
    t[['row_id', 'building_id', 'timestamp']].to_csv(d / 'test.csv', index=False)
    tf.merge(t[['building_id', 'timestamp', 'meter_reading']], on=['building_id', 'timestamp']).to_csv(d / 'test_features.csv', index=False)
    test, extra = D.load_split(d, 'test')
    assert test['meter_reading'].notna().all() and 'meter_reading' not in extra
    # (c) a missing required column gives a readable error
    t[['row_id', 'building_id']].to_csv(d / 'test.csv', index=False)
    tf.drop(columns=['timestamp']).to_csv(d / 'test_features.csv', index=False)
    try:
        D.load_split(d, 'test')
    except ValueError as e:
        assert 'available' in str(e) or 'cannot join' in str(e)
    else:
        raise AssertionError('missing columns not reported')


def test_unusable_extra_columns_are_skipped_and_names_sanitised():
    df = pd.DataFrame({'a b-c': [1.0, 2, 3, 4], 'when': pd.date_range('2016-01-01', periods=4, freq='h'),
                       'const': 1, 'ok': [1, 2, 3, 4], 'building_id': 1})
    D.sanitize_columns(df)
    assert list(df.columns)[0] == 'a_b_c'
    assert F.usable_features(df) == ['a_b_c', 'ok']
    wide = pd.DataFrame({'txt': pd.Categorical([f'v{i}' for i in range(300)]), 'ok': np.arange(300.0)})
    with warnings_catch():
        assert F.usable_features(wide) == ['ok']
    assert D.suspicious_extra_columns(['gte_building_id', 'air_temperature_mean_lag7', 'square_feet']) == \
        ['gte_building_id', 'air_temperature_mean_lag7']


def test_trial_run_shrinks_the_final_set_instead_of_failing():
    h = hourly()
    with tempfile.TemporaryDirectory() as tmp, warnings_catch():
        ids = PL.split_buildings(h, 40, 42, tmp)             # only 14 labelled buildings exist
        assert 1 <= len(ids) < 14
        assert PL.split_buildings(h, 40, 42, tmp) == ids     # and a rerun with the same arguments reuses the list


class warnings_catch:
    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter('ignore')
    def __exit__(self, *a):
        self._cm.__exit__(*a)


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print('FAIL', name, repr(e))
    sys.exit(1 if failed else 0)
