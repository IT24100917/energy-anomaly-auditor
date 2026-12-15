"""Feature engineering for LEAD.

Step 1  complete_hours : one row per hour per building, so shift(24)/shift(168) really mean 24/168 hours.
Step 2  build_features : calendar, lags, rolling statistics, building context, zero/flat-line flags.

Two feature sets come out of one call:
  * past-window features  - every lag/rolling feature uses earlier hours only
  * centred-window extras - names start with lead_ / fut_ / ctx_ and also use LATER hours.
                            Fine for offline review of a finished year, not for live alerts.
Building-context features (bld_z, bld_ratio_median, dev_hour_of_week) use whole-year statistics of the
same building, so BOTH sets are offline detectors. Say so in the report.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

PASS_THROUGH = ('meter_reading', 'anomaly', 'row_id')          # stay NaN on inserted hours
NON_FEATURES = {'anomaly', 'timestamp', 'meter_reading', 'building_id', 'row_id'}
FUTURE_PREFIXES = ('lead_', 'fut_', 'ctx_')
LAGS = (1, 2, 24, 168)
EPS = 1e-2                                                       # in log units
STRICT_PAST = ['lag_1', 'lag_2', 'lag_24', 'lag_168', 'roll24_mean', 'roll24_std', 'roll168_mean',
               'diff_1', 'diff_2', 'diff_24', 'diff_week', 'dev_roll24', 'flat_run', 'zero_flag', 'one_flag']
OFFLINE_CONTEXT = ['bld_z', 'bld_ratio_median', 'dev_hour_of_week']


def complete_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Give every building one row per hour. meter_reading, anomaly and row_id stay NaN on inserted hours;
    metadata and weather columns are forward then backward filled."""
    parts, n_dup = [], 0
    for b, d in df.groupby('building_id', sort=True):
        dup = d['timestamp'].duplicated()
        if dup.any():
            n_dup += int(dup.sum())
            d = d[~dup]
        idx = pd.date_range(d['timestamp'].min(), d['timestamp'].max(), freq='h', name='timestamp')
        d = d.set_index('timestamp').reindex(idx)
        fill = [c for c in d.columns if c not in PASS_THROUGH and c != 'building_id']
        if fill:
            d[fill] = d[fill].ffill().bfill()
        d['building_id'] = b
        parts.append(d.reset_index())
    if n_dup:
        print(f'complete_hours: dropped {n_dup} duplicate (building, timestamp) rows')
    out = pd.concat(parts, ignore_index=True)
    return out[['building_id', 'timestamp'] + [c for c in out.columns if c not in ('building_id', 'timestamp')]]


def _roll_past(g, w, fn, minp):
    return g.transform(lambda s: getattr(s.shift(1).rolling(w, min_periods=minp), fn)()).astype('float32')


def _roll_future(g, w, fn, minp):
    def f(s):
        r = s.iloc[::-1].shift(1).rolling(w, min_periods=minp)
        return getattr(r, fn)().iloc[::-1]
    return g.transform(f).astype('float32')


def build_features(df: pd.DataFrame, window: str = 'centered') -> pd.DataFrame:
    """window='past' returns past-window features only; 'centered' adds the lead_/fut_/ctx_ extras."""
    if window not in ('past', 'centered', 'centred'):
        raise ValueError("window must be 'past' or 'centered'")
    df = df.sort_values(['building_id', 'timestamp'], kind='stable').reset_index(drop=True)
    mr = df['meter_reading'].astype('float32')
    df['y'] = np.log1p(mr.clip(lower=0)).astype('float32')       # log(x + 1)
    bid = df['building_id']
    g = df.groupby('building_id')['y']

    # calendar
    ts = df['timestamp']
    df['hour'] = ts.dt.hour.astype('int8')
    df['dow'] = ts.dt.dayofweek.astype('int8')
    df['month'] = ts.dt.month.astype('int8')
    df['weekend'] = (df['dow'] >= 5).astype('int8')

    # past values. Differences of log readings are log-ratios, so no separate ratio features are needed.
    for k in LAGS:
        df[f'lag_{k}'] = g.shift(k)
    df['roll24_mean'] = _roll_past(g, 24, 'mean', 12)
    df['roll24_std'] = _roll_past(g, 24, 'std', 12)
    df['roll168_mean'] = _roll_past(g, 168, 'mean', 84)
    df['diff_1'] = df['y'] - df['lag_1']
    df['diff_2'] = df['y'] - df['lag_2']
    df['diff_24'] = df['y'] - df['lag_24']
    df['diff_week'] = df['y'] - df['lag_168']
    df['dev_roll24'] = (df['y'] - df['roll24_mean']) / (df['roll24_std'] + EPS)

    # building context (whole-year statistics of the same building: offline use)
    df['bld_z'] = (df['y'] - g.transform('mean')) / (g.transform('std') + EPS)
    df['bld_ratio_median'] = df['y'] - g.transform('median')
    df['dev_hour_of_week'] = df['y'] - df.groupby(['building_id', 'dow', 'hour'])['y'].transform('median')

    # flags: zero reading, reading of exactly 1, run length of an unchanged value
    df['zero_flag'] = (mr == 0).astype('int8')
    df['one_flag'] = (mr == 1).astype('int8')
    same = (df['y'] == df['lag_1']).astype('int32')
    run_id = (same == 0).astype('int32').groupby(bid).cumsum()
    df['flat_run'] = same.groupby([bid, run_id]).cumsum().clip(upper=32000).astype('int16')

    if window != 'past':
        for k in LAGS:
            df[f'lead_diff_{k}'] = df['y'] - g.shift(-k)
        df['fut_roll24_mean'] = _roll_future(g, 24, 'mean', 12)
        df['fut_dev24'] = df['y'] - df['fut_roll24_mean']
        df['ctx_dev24'] = df['y'] - 0.5 * (df['roll24_mean'] + df['fut_roll24_mean'])

    for c in list(df.columns):
        s = df[c]
        if c == 'timestamp':
            continue
        if pd.api.types.is_float_dtype(s):
            s = s.astype('float32')
            if np.isinf(s.to_numpy()).any():
                s = s.replace([np.inf, -np.inf], np.nan)
            df[c] = s
        elif not (pd.api.types.is_numeric_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)):
            df[c] = s.astype('category')
    return df


def usable_features(df: pd.DataFrame, max_rows: int = 200_000, max_categories: int = 100) -> list[str]:
    """Every column that is not an id, timestamp or label, is not constant, is not a date and is not a
    text column with more than max_categories different values."""
    cols = [c for c in df.columns if c not in NON_FEATURES]
    s = df.sample(max_rows, random_state=0) if len(df) > max_rows else df
    keep = []
    for c in cols:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if isinstance(df[c].dtype, pd.CategoricalDtype) and len(df[c].cat.categories) > max_categories:
            warnings.warn(f'column {c} has {len(df[c].cat.categories)} categories; not used as a feature')
            continue
        if s[c].nunique(dropna=True) > 1:
            keep.append(c)
    return keep


def past_only(cols) -> list[str]:
    return [c for c in cols if not c.startswith(FUTURE_PREFIXES)]


def get_categories(df: pd.DataFrame) -> dict:
    return {c: df[c].cat.categories for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)}


def set_categories(df: pd.DataFrame, cats: dict) -> pd.DataFrame:
    """Give a new frame (for example the test set) the category levels learned on the training frame."""
    for c, cat in cats.items():
        if c in df.columns:
            df[c] = pd.Categorical(df[c].astype(object), categories=cat)
    return df
