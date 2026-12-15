"""Explain the boosting model: permutation importance (global) and per-hour reasons (local).

Local method, in order of preference:
  1. LightGBM contributions (pred_contrib=True, i.e. SHAP values) when the LightGBM backend is used
  2. occlusion otherwise: replace one feature by the typical (median) value and see how much the
     flag score falls. Simple, model-agnostic, but not the same quantity as SHAP.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MEANING = {
    'dev_hour_of_week': "the reading is far from the building's usual level at that hour of the week",
    'diff_week': 'the reading changed a lot compared with the same hour last week',
    'diff_24': 'the reading changed a lot compared with the same hour yesterday',
    'diff_1': 'the reading jumped from the previous hour',
    'diff_2': 'the reading changed sharply over the last two hours',
    'lead_diff_1': 'the reading differs sharply from the next hour',
    'lead_diff_2': 'the reading differs sharply from two hours later',
    'lead_diff_24': 'the reading differs a lot from the same hour tomorrow',
    'lead_diff_168': 'the reading differs a lot from the same hour next week',
    'bld_z': 'the reading is unusual for this building overall',
    'bld_ratio_median': "the reading is far from this building's typical level",
    'zero_flag': 'the reading is zero',
    'one_flag': 'the reading equals exactly 1',
    'flat_run': 'the reading stayed at exactly the same value for several hours',
    'dev_roll24': 'the reading is far from the previous 24 hours',
    'ctx_dev24': 'the reading is far from the 24 hours before and after it',
    'fut_dev24': 'the reading is far from the following 24 hours',
    'y': 'the absolute consumption level is unusual',
    'roll24_mean': 'the average of the last 24 hours is unusual',
    'roll24_std': 'the last 24 hours were unusually stable or unstable',
    'roll168_mean': 'the average of the last week is unusual',
}
WEATHER_WORDS = ('temperature', 'wind', 'cloud', 'precip', 'pressure', 'dew', 'humidity')
CALENDAR = ('hour', 'dow', 'month', 'weekend')


def meaning(feature: str) -> str:
    if feature in MEANING:
        return MEANING[feature]
    if feature.startswith('lag_'):
        return f'the reading {feature[4:]} hours ago is unusual'
    if any(w in feature for w in WEATHER_WORDS):
        return f'the weather ({feature}) does not explain the reading'
    if feature in CALENDAR:
        return 'the time of day or week matters for this reading'
    return f'the feature {feature} has an unusual value'


def permutation_importance_pr(model, X: pd.DataFrame, y, n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """Drop in PR-AUC when one feature is shuffled (larger drop = more important)."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    if len(X) > n:
        idx = np.sort(rng.choice(len(X), n, replace=False))
        X, y = X.iloc[idx], y[idx]
    X = X.reset_index(drop=True)
    base = average_precision_score(y, model.predict_proba(X))
    rows = []
    for c in X.columns:
        Xp = X.copy()
        Xp[c] = X[c].sample(frac=1.0, random_state=int(rng.randint(0, 2**31 - 1))).reset_index(drop=True)
        rows.append((c, float(base - average_precision_score(y, model.predict_proba(Xp)))))
    return (pd.DataFrame(rows, columns=['feature', 'pr_auc_drop'])
            .sort_values('pr_auc_drop', ascending=False).reset_index(drop=True))


def _logit(p):
    p = np.clip(np.asarray(p, dtype='float64'), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def attributions(model, rows: pd.DataFrame, ref: pd.Series):
    """Return (flag scores, DataFrame of per-feature contributions, method name)."""
    rows = rows.reset_index(drop=True)
    base = model.predict_proba(rows)
    if getattr(model, 'backend', '') == 'lightgbm':
        try:
            contrib = model.model_.booster_.predict(rows[model.columns_], pred_contrib=True)[:, :-1]
            return base, pd.DataFrame(contrib, columns=model.columns_), 'LightGBM contributions (SHAP values, log-odds)'
        except Exception:
            pass
    contrib = pd.DataFrame(0.0, index=rows.index, columns=rows.columns)
    base_logit = _logit(base)
    for c in rows.columns:
        if isinstance(rows[c].dtype, pd.CategoricalDtype) or c not in ref.index or pd.isna(ref[c]):
            continue
        Xm = rows.copy()
        Xm[c] = ref[c]
        contrib[c] = base_logit - _logit(model.predict_proba(Xm))
    return base, contrib, 'occlusion (change in the log-odds of the flag when one feature is set to its median)'


def explain_rows(model, rows: pd.DataFrame, ref: pd.Series, k: int = 3, min_effect: float = 0.1):
    """Plain-language reasons for each row. Returns (method, list of text blocks).
    Effects are in log-odds. Features with an effect below min_effect are not listed."""
    rows = rows.reset_index(drop=True)
    base, contrib, method = attributions(model, rows, ref)
    texts = []
    for i in range(len(rows)):
        s = contrib.iloc[i]
        top = [f for f in s.abs().sort_values(ascending=False).head(k).index if abs(s[f]) >= min_effect]
        if not top:
            texts.append(f'Flag score {base[i]:.2f}. No single feature dominates: several features carry the '
                         f'same signal, so removing any one of them does not change the flag.')
            continue
        parts = []
        for f in top:
            v = rows.iloc[i][f]
            vs = f'{v:.2f}' if isinstance(v, (float, np.floating)) else str(v)
            parts.append(f'{meaning(f)} ({f} = {vs}; {"raised" if s[f] > 0 else "lowered"} '
                         f'the log-odds by {abs(s[f]):.1f})')
        texts.append(f'Flag score {base[i]:.2f}. Main reasons: ' + '; '.join(parts) + '.')
    return method, texts


def shap_summary_plot(model, X: pd.DataFrame, path) -> bool:
    """Optional SHAP summary plot (needs the shap package and the LightGBM backend)."""
    if getattr(model, 'backend', '') != 'lightgbm':
        return False
    try:
        import matplotlib.pyplot as plt
        import shap
        sv = shap.TreeExplainer(model.model_)(X[model.columns_])
        vals = sv.values if sv.values.ndim == 2 else sv.values[:, :, 1]
        shap.summary_plot(vals, X[model.columns_], show=False)
        plt.tight_layout()
        plt.savefig(path, dpi=130)
        plt.close()
        return True
    except Exception as e:
        print('SHAP summary skipped:', repr(e))
        return False
