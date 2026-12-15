"""Simple detectors the boosting model has to beat. All scores: higher = more anomalous."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def zscore(d):
    """Distance from the building's own average, in standard deviations (log readings)."""
    return d['bld_z'].abs()


def hour_of_week(d):
    """Distance from the building's usual value at that hour of that weekday, scaled by the MAD."""
    g = d.groupby('building_id')['dev_hour_of_week']
    mad = g.transform(lambda s: (s - s.median()).abs().median()) * 1.4826 + 1e-3
    return (d['dev_hour_of_week'] / mad).abs()


def iqr(d):
    """How far the reading falls outside the building's interquartile range."""
    g = d.groupby('building_id')['y']
    q1 = g.transform(lambda s: s.quantile(0.25))
    q3 = g.transform(lambda s: s.quantile(0.75))
    return np.maximum(q1 - d['y'], d['y'] - q3) / (q3 - q1 + 1e-3)


def fit_iso(dev, cols, sample: int = 200_000, seed: int = 0):
    X = dev[cols]
    if len(X) > sample:
        X = X.sample(sample, random_state=seed)
    return IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X.fillna(0))


def iso_score(model, d, cols):
    return -model.score_samples(d[cols].fillna(0))
