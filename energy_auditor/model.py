"""The trained detection model, as shipped to production.

A bundle is a folder with two plain files (no pickle, so nothing can execute when it is loaded and it does not
depend on the library version that trained it):
    model.txt   LightGBM booster in text format
    meta.json   feature list, thresholds, training facts, SHA-256 of model.txt
Create one with scripts/train_export.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1


class ModelError(RuntimeError):
    """The model bundle is missing, damaged or incompatible."""


class ModelBundle:
    def __init__(self, booster, meta: dict, path: Path):
        self.booster = booster
        self.meta = meta
        self.path = path
        self.features: list = list(meta['features'])

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path) -> 'ModelBundle':
        path = Path(path)
        mp, jp = path / 'model.txt', path / 'meta.json'
        if not mp.is_file() or not jp.is_file():
            raise ModelError(f'No model found in {path}. Expected model.txt and meta.json. '
                             f'Create them with scripts/train_export.py.')
        try:
            meta = json.loads(jp.read_text(encoding='utf-8'))
        except json.JSONDecodeError as e:
            raise ModelError(f'meta.json is not valid JSON ({e}).') from None
        if meta.get('schema_version') != SCHEMA_VERSION:
            raise ModelError(f"Model bundle schema {meta.get('schema_version')} is not supported (need {SCHEMA_VERSION}).")
        digest = hashlib.sha256(mp.read_bytes()).hexdigest()
        if meta.get('model_sha256') and meta['model_sha256'] != digest:
            raise ModelError('model.txt does not match meta.json (different training runs, or the file was changed). '
                             'Export the bundle again.')
        if meta.get('categorical_features'):
            raise ModelError('Models that use categorical features are not supported for uploads (they only carry '
                             'timestamp and meter reading). Train with --no-extra-features.')
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(mp))
        if booster.num_feature() != len(meta['features']):
            raise ModelError('Feature count in model.txt and meta.json differ.')
        return cls(booster, meta, path)

    # ------------------------------------------------------------------ properties
    @property
    def is_demo(self) -> bool:
        return bool(self.meta.get('is_demo'))

    @property
    def window(self) -> str:
        return self.meta.get('window', 'centered')

    def threshold_for(self, sensitivity: str) -> float:
        th = self.meta['thresholds']
        return float(th.get(sensitivity, th['balanced']))

    def describe(self) -> dict:
        m = self.meta
        return {'trained_on': m.get('trained_on'), 'is_demo': self.is_demo, 'window': self.window,
                'created': m.get('created'), 'cv_pr_auc': m.get('cv_pr_auc'), 'thresholds': m.get('thresholds'),
                'threshold_stats': m.get('threshold_stats'), 'n_features': len(self.features),
                'n_train_buildings': m.get('n_train_buildings'), 'lightgbm_version': m.get('lightgbm_version')}

    # ------------------------------------------------------------------ scoring
    def _x(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ModelError(f'Feature columns missing: {missing[:5]}. The feature code and the model are out of sync.')
        return X[self.features]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Probability that each hour is anomalous, on the same (class-weighted) scale the thresholds were chosen on."""
        return np.asarray(self.booster.predict(self._x(X)), dtype='float64')

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature SHAP contributions (log-odds), shape (rows, features). Positive pushes towards 'anomaly'."""
        c = np.asarray(self.booster.predict(self._x(X), pred_contrib=True), dtype='float64')
        return c[:, :-1]

    # ------------------------------------------------------------------ guard: is this upload like the training data?
    def scale_warning(self, median_kwh: float) -> Optional[str]:
        ref = self.meta.get('reference') or {}
        lo, hi = ref.get('y_median_p01'), ref.get('y_median_p99')
        if lo is None or hi is None or not np.isfinite(median_kwh) or median_kwh <= 0:
            return None
        y = float(np.log1p(median_kwh))
        if y < lo - 0.7 or y > hi + 0.7:
            return (f'MODEL SCALE WARNING: the median reading after unit conversion is {median_kwh:,.1f} kWh per hour; '
                f'the model training reference for a building median is {np.expm1(lo):,.0f}-'
                f'{np.expm1(hi):,.0f} kWh per hour. This is a comparison with LEAD training buildings, not a '
                f'required minimum: a smaller meter or sub-meter can be valid. Verify the selected unit, '
                f'reading type, and whether values are interval energy or a cumulative register. The building-specific '
                f'statistical check still applies, but model scores are less reliable at this scale.')
        return None
