"""Synthetic LEAD-like data in the SAME file layout as the Kaggle competition.

Purpose: test the pipeline without the real files. The numbers it produces say nothing about real
performance: synthetic anomalies are far easier to find than real ones.
Writes train.csv, train_features.csv, test.csv, test_features.csv, sample_submission.csv and
test_labels.csv (synthetic only; the real competition does not ship test labels).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

USES = ['Education', 'Office', 'Lodging/residential', 'Entertainment/public assembly',
        'Public services', 'Healthcare', 'Retail', 'Parking']


def _profile(use, hour, dow):
    weekday = dow < 5
    if use in ('Office', 'Education', 'Public services'):
        day = 0.45 + 0.55 * np.exp(-((hour - 13) / 4.5) ** 2)
        return np.where(weekday, day, 0.55 * day + 0.2)
    if use == 'Lodging/residential':
        return 0.6 + 0.4 * np.exp(-((hour - 20) / 3.0) ** 2) + 0.1 * (~weekday)
    if use == 'Retail':
        return 0.4 + 0.6 * np.exp(-((hour - 15) / 4.0) ** 2)
    return 0.9 + 0.1 * np.sin(2 * np.pi * hour / 24)


def make_synthetic(out_dir, n_train=60, n_test=20, n_hours=2400, seed=0, start='2016-01-01', events=5):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_hours, freq='h')
    hour, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    n_sites = 6
    weather = {}
    for s in range(n_sites):
        air = (rng.uniform(8, 26) + rng.uniform(4, 12) * np.sin(2 * np.pi * (doy - 110) / 366)
               + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
               + np.convolve(rng.normal(0, 1.2, n_hours), np.ones(6) / 6, mode='same'))
        w = pd.DataFrame({
            'air_temperature': air,
            'dew_temperature': air - rng.uniform(3, 9) + rng.normal(0, 0.5, n_hours),
            'cloud_coverage': rng.integers(0, 9, n_hours).astype(float),
            'precip_depth_1_hr': np.where(rng.random(n_hours) < 0.05, rng.uniform(0, 12, n_hours), 0.0),
            'sea_level_pressure': 1013 + np.cumsum(rng.normal(0, 0.15, n_hours)) - np.linspace(0, 0, n_hours),
            'wind_direction': rng.uniform(0, 360, n_hours),
            'wind_speed': np.abs(rng.normal(3, 1.5, n_hours))})
        w['air_temperature_mean_lag7'] = w['air_temperature'].rolling(168, min_periods=1).mean().shift(1).bfill()
        weather[s] = w

    def building(bid, r):
        use, site = str(r.choice(USES)), int(r.integers(0, n_sites))
        sqft = float(np.exp(r.normal(10.8, 0.7)))
        w = weather[site]
        t = w['air_temperature'].to_numpy()
        load = (sqft * r.uniform(0.002, 0.01) * _profile(use, hour, dow)
                * (1 + 0.03 * np.maximum(t - 20, 0) + 0.02 * np.maximum(10 - t, 0))
                * np.exp(r.normal(0, 0.06, n_hours)))
        a = np.zeros(n_hours, dtype=np.int8)
        for _ in range(r.poisson(events)):
            kind = r.choice(['spike', 'drop', 'zero', 'flat', 'step'], p=[0.3, 0.2, 0.15, 0.15, 0.2])
            st = int(r.integers(200, n_hours - 120))
            if kind == 'spike':
                L = int(r.integers(1, 4)); load[st:st + L] *= r.uniform(2.5, 6)
            elif kind == 'drop':
                L = int(r.integers(6, 49)); load[st:st + L] *= r.uniform(0.05, 0.3)
            elif kind == 'zero':
                L = int(r.integers(6, 73)); load[st:st + L] = 0.0
            elif kind == 'flat':
                L = int(r.integers(12, 49)); load[st:st + L] = load[st - 1]
            else:
                L = int(r.integers(24, 97)); load[st:st + L] *= r.uniform(1.4, 2.0)
            a[st:st + L] = 1
        keep = r.random(n_hours) > 0.003
        base = pd.DataFrame({'building_id': bid, 'timestamp': idx, 'meter_reading': load, 'anomaly': a})[keep]
        feats = pd.DataFrame({'building_id': bid, 'timestamp': idx, 'site_id': site, 'primary_use': use,
                              'square_feet': sqft,
                              'year_built': float(r.integers(1950, 2015)) if r.random() > 0.4 else np.nan,
                              'floor_count': float(r.integers(1, 12)) if r.random() > 0.6 else np.nan})
        feats = pd.concat([feats, w.reset_index(drop=True)], axis=1)[keep]
        return base, feats

    def many(ids, seed_off):
        bs, fs = [], []
        for bid in ids:
            b, f = building(bid, np.random.default_rng(seed * 1000 + seed_off + bid))
            bs.append(b); fs.append(f)
        return pd.concat(bs, ignore_index=True), pd.concat(fs, ignore_index=True)

    tr, trf = many(range(1, n_train + 1), 0)
    te, tef = many(range(n_train + 1, n_train + n_test + 1), 500)
    te.insert(0, 'row_id', np.arange(len(te)))
    tef = tef.merge(te[['row_id', 'building_id', 'timestamp']], on=['building_id', 'timestamp'])
    labels = te[['row_id', 'anomaly']]
    te = te.drop(columns='anomaly')
    tr.to_csv(out / 'train.csv', index=False)
    trf.to_csv(out / 'train_features.csv', index=False)
    te.to_csv(out / 'test.csv', index=False)
    tef.drop(columns='row_id').to_csv(out / 'test_features.csv', index=False)
    pd.DataFrame({'row_id': te['row_id'], 'anomaly': 0}).to_csv(out / 'sample_submission.csv', index=False)
    labels.to_csv(out / 'test_labels.csv', index=False)
    return {'train_rows': len(tr), 'test_rows': len(te), 'train_anomaly_rate': float(tr['anomaly'].mean())}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='data/raw')
    ap.add_argument('--n-train', type=int, default=60)
    ap.add_argument('--n-test', type=int, default=20)
    ap.add_argument('--hours', type=int, default=2400)
    a = ap.parse_args()
    print(make_synthetic(a.out, a.n_train, a.n_test, a.hours))
