"""One set of metrics for every model, so the comparison is fair."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)


def _clean(score):
    s = np.asarray(score, dtype='float64')
    bad = ~np.isfinite(s)
    if bad.any():
        s = s.copy()
        s[bad] = np.nanmin(s[~bad]) if (~bad).any() else 0.0
    return s


def best_threshold(y_true, score) -> float:
    """Threshold that maximises F1. Always choose it on development data, never on the final test."""
    y_true, score = np.asarray(y_true), _clean(score)
    p, r, th = precision_recall_curve(y_true, score)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    return float(th[np.nanargmax(f1)])


def evaluate(y_true, score, thr: float) -> dict:
    y_true, score = np.asarray(y_true), _clean(score)
    pred = (score >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, average='binary', zero_division=0)
    try:
        roc = roc_auc_score(y_true, score)
    except ValueError:
        roc = float('nan')
    return {'pr_auc': average_precision_score(y_true, score), 'roc_auc': roc,
            'precision': p, 'recall': r, 'f1': f, 'flagged_%': 100 * pred.mean(),
            'true_anomaly_%': 100 * y_true.mean()}


def per_building(df: pd.DataFrame, score_col: str, label_col: str = 'anomaly') -> pd.DataFrame:
    rows = []
    for b, d in df.groupby('building_id'):
        n_pos = int(d[label_col].sum())
        if n_pos == 0 or n_pos == len(d):
            continue
        rows.append({'building_id': b, 'hours': len(d), 'anomalies': n_pos,
                     'pr_auc': average_precision_score(d[label_col], d[score_col]),
                     'roc_auc': roc_auc_score(d[label_col], d[score_col])})
    return pd.DataFrame(rows).sort_values('pr_auc').reset_index(drop=True)
