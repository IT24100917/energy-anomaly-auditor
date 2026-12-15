"""Boosted-tree classifier. Uses LightGBM when it is installed; otherwise scikit-learn's
HistGradientBoostingClassifier (same idea: histogram-based gradient boosting), so the pipeline always runs.
The backend that was really used is stored in .backend and written to reports/run_config.json."""
from __future__ import annotations

import warnings

import numpy as np

DEFAULTS = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=20)


class BoostedClassifier:
    def __init__(self, backend: str = 'auto', random_state: int = 0, **params):
        self.params = {**DEFAULTS, **params}
        self.random_state = random_state
        self.backend = self._resolve(backend)
        self.model_ = None
        self.columns_ = None
        self.pos_weight_ = 1.0

    @staticmethod
    def _resolve(backend: str) -> str:
        if backend in ('auto', 'lightgbm'):
            try:
                import lightgbm  # noqa: F401
                return 'lightgbm'
            except Exception:
                if backend == 'lightgbm':
                    raise
        return 'sklearn'

    @property
    def label(self) -> str:
        return 'LightGBM' if self.backend == 'lightgbm' else 'HistGradientBoosting (sklearn)'

    def _fit_lightgbm(self, X, y):
        import lightgbm as lgb
        p = self.params
        self.model_ = lgb.LGBMClassifier(
            n_estimators=p['n_estimators'], learning_rate=p['learning_rate'], num_leaves=p['num_leaves'],
            min_child_samples=p['min_child_samples'], scale_pos_weight=self.pos_weight_,
            random_state=self.random_state, n_jobs=-1, verbose=-1,
            deterministic=True, force_row_wise=True)
        self.model_.fit(X, y)

    def _fit_sklearn(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        p = self.params
        self.model_ = HistGradientBoostingClassifier(
            max_iter=p['n_estimators'], learning_rate=p['learning_rate'], max_leaf_nodes=p['num_leaves'],
            min_samples_leaf=p['min_child_samples'], categorical_features='from_dtype',
            early_stopping=False, random_state=self.random_state)
        self.model_.fit(X, y, sample_weight=np.where(y == 1, self.pos_weight_, 1.0))

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.pos_weight_ = int((y == 0).sum()) / max(int((y == 1).sum()), 1)   # class weight for rare anomalies
        self.columns_ = list(X.columns)
        if self.backend == 'lightgbm':
            try:
                self._fit_lightgbm(X, y)
                return self
            except Exception as e:  # not exercised in the sandbox where lightgbm is missing
                warnings.warn(f'LightGBM failed ({e!r}); falling back to scikit-learn HistGradientBoosting.')
                self.backend = 'sklearn'
        self._fit_sklearn(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probability that each row is anomalous (1-D array)."""
        return self.model_.predict_proba(X[self.columns_])[:, 1]
