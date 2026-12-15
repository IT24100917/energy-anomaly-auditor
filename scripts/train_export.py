"""Train the detection model with YOUR pipeline and export it as a deployable bundle (model.txt + meta.json).

    python scripts/train_export.py --data data/raw --out model_bundle              # real LEAD data (about 10 min)
    python scripts/train_export.py --synthetic --quick --out model_bundle          # DEMO model, for testing the deployment

What it does, in order (all functions are the ones in src/pipeline.py, unchanged):
  prepare_hourly (no extra Kaggle columns: an upload only has timestamp + reading) -> featurize (centred window, offline)
  -> train_main (cross-validated by building, F1-optimal threshold) -> extra thresholds for 'strict'/'sensitive'
  -> refit on ALL labelled buildings -> export -> check the exported file reproduces the in-memory model.

The 40 held-out test buildings are NOT evaluated here (so the number of times they have been looked at stays what your
report says). Their results stay in reports_without/results.csv; this script records cross-validation figures instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_auditor.model import SCHEMA_VERSION, ModelBundle  # noqa: E402


def thresholds_from_oof(y, oof, balanced: float) -> tuple[dict, dict]:
    from sklearn.metrics import precision_recall_curve
    p, r, th = precision_recall_curve(y, oof)
    p, r = p[:-1], r[:-1]
    ok = np.where(p >= 0.90)[0]
    strict = float(th[ok[0]]) if len(ok) else float(th[int(np.argmax(p))])
    ok = np.where(r >= 0.90)[0]
    sensitive = float(th[ok[-1]]) if len(ok) else float(th[0])
    strict, sensitive = max(strict, balanced), min(sensitive, balanced)
    out = {'sensitive': sensitive, 'balanced': float(balanced), 'strict': strict}
    stats = {}
    for k, t in out.items():
        pred = oof >= t
        tp = float((pred & (y == 1)).sum())
        stats[k] = {'precision': float(tp / max(pred.sum(), 1)), 'recall': float(tp / max((y == 1).sum(), 1)),
                    'flagged_share': float(pred.mean())}
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/raw', help='folder with the Kaggle-layout LEAD files')
    ap.add_argument('--out', default='model_bundle')
    ap.add_argument('--proc', default='data/processed_export', help='scratch folder (kept apart from your other runs)')
    ap.add_argument('--n-final', type=int, default=40, help='buildings kept out of training for cross-checking, as in your report')
    ap.add_argument('--max-buildings', type=int, default=None)
    ap.add_argument('--quick', action='store_true', help='smaller tuning grid')
    ap.add_argument('--no-tune', action='store_true', help='skip tuning, use the default parameters')
    ap.add_argument('--no-refit-all', action='store_true', help='export the model trained on the development buildings only')
    ap.add_argument('--synthetic', action='store_true', help='train a DEMO model on generated data (is_demo=true)')
    ap.add_argument('--note', default='', help='free text stored in meta.json (e.g. the held-out PR-AUC from your report)')
    a = ap.parse_args()

    from src import features as F
    from src import models as M
    from src import pipeline as PL

    t0 = time.time()
    tmp = None
    data_dir = a.data
    if a.synthetic:
        from src.synthetic import make_synthetic
        tmp = tempfile.TemporaryDirectory()
        data_dir = tmp.name
        print('Generating synthetic training data (DEMO only) ...')
        make_synthetic(data_dir, n_train=60, n_test=5, n_hours=5000, seed=3, events=6)
        a.n_final = min(a.n_final, 12)

    hourly, _ = PL.prepare_hourly(data_dir, a.proc, with_extra=False, max_buildings=a.max_buildings)
    test_ids = PL.split_buildings(hourly, n_final=a.n_final, proc_dir=a.proc)
    data = PL.featurize(hourly, test_ids, window='centered')
    dev, final, features = data['dev'], data['final'], data['features']
    if any(str(dev[c].dtype) == 'category' for c in features):
        sys.exit('A feature is categorical. Run with the no-extra-features data (this script already does).')

    print('Training with cross-validation by building ...')
    bundle = PL.train_main(dev, features, backend='lightgbm', quick=a.quick, tune=not a.no_tune)
    thresholds, stats = thresholds_from_oof(dev['anomaly'].to_numpy(), bundle['oof'], bundle['thr'])
    print('Operating points on cross-validation predictions:',
          {k: {m: round(v, 3) for m, v in s.items()} for k, s in stats.items()})

    if a.no_refit_all:
        model, train = bundle['model'], dev
    else:
        print('Refitting on all labelled buildings ...')
        train = pd.concat([dev, final], ignore_index=True)
        model = M.BoostedClassifier(backend='lightgbm', **bundle['params']).fit(train[features], train['anomaly'])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    booster = model.model_.booster_
    booster.save_model(str(out / 'model.txt'))
    digest = hashlib.sha256((out / 'model.txt').read_bytes()).hexdigest()

    med = train.groupby('building_id')['y'].median()
    flat = train.assign(_f=(train['flat_run'] >= 3)).groupby('building_id')['_f'].mean() if 'flat_run' in train else None
    import lightgbm
    gain = pd.Series(booster.feature_importance('gain'), index=features).sort_values(ascending=False)
    meta = {
        'schema_version': SCHEMA_VERSION,
        'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'is_demo': bool(a.synthetic),
        'trained_on': ('SYNTHETIC DEMO DATA - not for real decisions' if a.synthetic else
                       f'LEAD (labelled buildings: {train["building_id"].nunique()})'),
        'window': 'centered',
        'features': list(features),
        'categorical_features': [],
        'thresholds': thresholds,
        'threshold_stats': stats,
        'cv_pr_auc': round(float(bundle['cv_pr_auc']), 4),
        'params': {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in bundle['params'].items()},
        'n_train_buildings': int(train['building_id'].nunique()),
        'n_train_rows': int(len(train)),
        'train_anomaly_rate': round(float(train['anomaly'].mean()), 5),
        'reference': {
            'y_median_p01': float(np.percentile(med, 1)), 'y_median_p05': float(np.percentile(med, 5)),
            'y_median_p50': float(np.percentile(med, 50)), 'y_median_p95': float(np.percentile(med, 95)),
            'y_median_p99': float(np.percentile(med, 99)),
            'flat_share_p50': None if flat is None else float(np.percentile(flat, 50)),
            'flat_share_p95': None if flat is None else float(np.percentile(flat, 95)),
        },
        'top_features_by_gain': {k: round(float(v), 1) for k, v in gain.head(15).items()},
        'lightgbm_version': lightgbm.__version__,
        'model_sha256': digest,
        'note': a.note,
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    # --- the exported file must give the same answers as the model that was just trained
    sample = train.sample(min(5000, len(train)), random_state=0)
    ref = model.predict_proba(sample[features])
    got = ModelBundle.load(out).predict(sample)
    diff = float(np.max(np.abs(ref - got)))
    print(f'Export check: max |difference| between the trained model and the exported file = {diff:.2e}')
    if diff > 1e-6:
        sys.exit('EXPORT CHECK FAILED: the exported model does not reproduce the trained model.')
    print(f'Wrote {out}/model.txt and meta.json in {time.time() - t0:.0f}s. Top features by gain: '
          f'{list(gain.head(5).index)}')
    if a.synthetic:
        print('NOTE: this is a DEMO model. Reports will carry a warning. Re-run without --synthetic on LEAD for real use.')
    if tmp:
        tmp.cleanup()


if __name__ == '__main__':
    main()
