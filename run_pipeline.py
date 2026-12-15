#!/usr/bin/env python
"""End-to-end pipeline for the LEAD energy anomaly detection project.

    python run_pipeline.py --data data/raw --out reports          # full run
    python run_pipeline.py --data data/raw --out reports_smoke --proc data/processed_smoke --quick --max-buildings 40
Add --submit to also write Kaggle late-submission files.
"""
import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

from src import pipeline as PL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/raw', help='folder with the Kaggle CSV files')
    ap.add_argument('--out', default='reports')
    ap.add_argument('--proc', default='data/processed')
    ap.add_argument('--n-final', type=int, default=None,
                    help='buildings held out for the one-time final test (default 40, or 20%% of --max-buildings)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--backend', default='auto', choices=['auto', 'lightgbm', 'sklearn'])
    ap.add_argument('--quick', action='store_true', help='tiny tuning grid and fewer trees (smoke test)')
    ap.add_argument('--no-tune', action='store_true')
    ap.add_argument('--no-extra-features', action='store_true', help='ignore train_features.csv / test_features.csv')
    ap.add_argument('--max-buildings', type=int, default=None, help='use a random subset of labelled buildings')
    ap.add_argument('--past-only', action='store_true', help='skip the centred-window model')
    ap.add_argument('--submit', action='store_true', help='also write Kaggle submission files')
    args = ap.parse_args()

    t0 = time.time()

    def log(*a):
        print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

    out, proc = Path(args.out), Path(args.proc)
    n_final = args.n_final or (max(2, round(0.2 * args.max_buildings)) if args.max_buildings else 40)
    with_extra = not args.no_extra_features

    log('Step 1: load, merge and complete the hourly series')
    hourly, extra_cols = PL.prepare_hourly(args.data, proc, with_extra, args.max_buildings, args.seed, log)
    log('Step 2: exploratory data analysis')
    PL.eda(hourly, out, log=log)
    log(f'Step 3: choose the final test buildings (saved as {proc / "test_buildings.json"}) and hold them out')
    test_ids = PL.split_buildings(hourly, n_final, args.seed, proc)
    log('Step 4: features')
    fs = PL.featurize(hourly, test_ids, log=log)
    del hourly
    features_map = {'past': fs['features_past'], 'centered': fs['features']}
    log('Step 5: baselines (development buildings only)')
    base = PL.run_baselines(fs['dev'], fs['features_past'], log)
    log('Step 6: main model (cross-validation by building, threshold from development data)')
    windows = ['past'] if args.past_only else ['past', 'centered']
    bundles = {}
    for w in windows:
        log(f' window = {w}')
        bundles[w] = PL.train_main(fs['dev'], features_map[w], args.backend, args.quick, not args.no_tune, log=log)
        if not bundles[w]['tuning'].empty:
            bundles[w]['tuning'].to_csv(out / f'tuning_{w}.csv', index=False)
    log('Step 7: one-time final test on the held-out buildings')
    table, final = PL.final_test(bundles, fs['final'], base, features_map, out, log)
    base['dev_table'].to_csv(out / 'baselines_dev.csv')
    log('Step 8: error analysis, figures, explanations')
    main_w = windows[0]
    PL.error_analysis(final, f'score_{main_w}', bundles[main_w]['thr'], out, log)
    PL.make_figures(final, table, bundles, out)
    PL.explain(bundles[main_w], final, fs['dev'], features_map[main_w], f'score_{main_w}', out, log=log)
    if args.submit:
        log('Step 9: Kaggle submission files')
        PL.make_kaggle_submissions(args.data, fs['dev'], final, bundles, features_map, fs['cats'], with_extra, out, log)
    cfg = {'args': vars(args), 'n_final_used': n_final, 'python': sys.version.split()[0], 'platform': platform.platform(),
           'packages': PL.pkg_versions(), 'backend_used': {w: b['model'].backend for w, b in bundles.items()},
           'model_params': {w: b['params'] for w, b in bundles.items()},
           'thresholds': {w: b['thr'] for w, b in bundles.items()},
           'cv_pr_auc': {w: b['cv_pr_auc'] for w, b in bundles.items()},
           'extra_columns_from_features_file': extra_cols, 'final_test_buildings': test_ids,
           'seconds': round(time.time() - t0)}
    (out / 'run_config.json').write_text(json.dumps(cfg, indent=2, default=str), encoding='utf-8')
    log('Done. Results: ' + str(out / 'results.csv'))


if __name__ == '__main__':
    warnings.filterwarnings('default')
    main()
