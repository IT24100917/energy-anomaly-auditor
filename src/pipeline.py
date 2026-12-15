"""Pipeline steps shared by run_pipeline.py and the notebooks (roughly one function per day of the plan)."""
from __future__ import annotations

import json
import time
import warnings
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from . import baselines as B
from . import data as D
from . import evaluate as E
from . import explain as X
from . import features as F
from . import models as M
from . import plots as P

SEED = 42
DEFAULT_GRID = [dict(num_leaves=nl, learning_rate=lr, n_estimators=ne)
                for nl in (31, 63) for lr in (0.05, 0.1) for ne in (200, 400)]
QUICK_GRID = [dict(num_leaves=15, learning_rate=0.1, n_estimators=100),
              dict(num_leaves=31, learning_rate=0.1, n_estimators=150)]
WINDOW_LABEL = {'past': 'past window', 'centered': 'centred window (offline)'}


# ------------------------------------------------------------------ small helpers
def save_frame(df: pd.DataFrame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq = path.with_suffix('.parquet')
    try:
        df.to_parquet(pq)
        return pq
    except Exception:                       # pyarrow missing: fall back to pickle
        if pq.exists():
            pq.unlink()
        pk = path.with_suffix('.pkl')
        df.to_pickle(pk)
        return pk


def load_frame(path) -> pd.DataFrame:
    path = Path(path)
    found = [p for p in (path.with_suffix('.parquet'), path.with_suffix('.pkl')) if p.exists()]
    if not found:
        raise FileNotFoundError(f'{path}(.parquet/.pkl) not found; run the earlier step first')
    p = max(found, key=lambda q: q.stat().st_mtime)
    return pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_pickle(p)


def save_obj(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_obj(path):
    return joblib.load(path)


# ------------------------------------------------------------------ Day 1: data
def prepare_hourly(data_dir, proc_dir='data/processed', with_extra=True, max_buildings=None, seed=SEED, log=print):
    """Read train.csv (+ train_features.csv), give every building one row per hour, save to proc_dir."""
    proc_dir = Path(proc_dir)
    log('Files found:\n' + D.describe_files(data_dir).to_string(index=False))
    raw, extra_cols = D.load_split(data_dir, 'train', with_extra)
    if max_buildings:
        ids = raw['building_id'].unique()
        keep = np.random.RandomState(seed).choice(ids, min(max_buildings, len(ids)), replace=False)
        raw = raw[raw['building_id'].isin(keep)]
        log(f'Using a random subset of {len(keep)} buildings (--max-buildings)')
    sus = D.suspicious_extra_columns(extra_cols)
    log(f'{len(extra_cols)} extra columns from train_features.csv. Names that suggest they may be built from the '
        f'readings (lags, differences, or gte_* group averages of the readings; check by hand before claiming a '
        f'past-only model, and consider reporting results with and without them): {sus if sus else "none"}')
    hourly = complete_hours_timed(raw, log)
    save_frame(hourly, proc_dir / 'hourly')
    save_obj({'extra_cols': extra_cols}, proc_dir / 'meta.joblib')
    return hourly, extra_cols


def complete_hours_timed(raw, log=print):
    t = time.time()
    hourly = F.complete_hours(raw)
    log(f'complete_hours: {len(raw):,} rows -> {len(hourly):,} rows ({time.time() - t:.0f}s); '
        f'{int(hourly["meter_reading"].isna().sum()):,} hours were missing')
    return hourly


# ------------------------------------------------------------------ Day 3: EDA
def eda(hourly: pd.DataFrame, out_dir='reports', show=False, log=print) -> dict:
    out_dir = Path(out_dir)
    figs = out_dir / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    n_missing = int(hourly['meter_reading'].isna().sum())
    lab = hourly[hourly['anomaly'].notna() & hourly['meter_reading'].notna()].copy()
    lab['anomaly'] = lab['anomaly'].astype('int8')
    lab['y'] = np.log1p(lab['meter_reading'].clip(lower=0)).astype('float32')
    lab = lab.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
    lab['hour'] = lab['timestamp'].dt.hour
    lab['month'] = lab['timestamp'].dt.month

    rate = float(lab['anomaly'].mean())
    per_b = lab.groupby('building_id')['anomaly'].mean()
    zero = lab['meter_reading'] == 0
    n_zero = int(zero.sum())
    p_anom_zero = float(lab.loc[zero, 'anomaly'].mean()) if n_zero else float('nan')
    p_zero_anom = float(zero[lab['anomaly'] == 1].mean()) if rate > 0 else float('nan')
    chg = (lab['anomaly'] != lab.groupby('building_id')['anomaly'].shift()).cumsum()
    is_a = lab['anomaly'] == 1
    runs = lab[is_a].groupby(chg[is_a]).size()

    def share(lo, hi):
        return float(runs[(runs >= lo) & (runs <= hi)].sum() / max(int(runs.sum()), 1))

    by_use = (lab.groupby('primary_use', observed=True)['anomaly'].mean().sort_values(ascending=False)
              if 'primary_use' in lab.columns else None)
    by_hour = lab.groupby('hour')['anomaly'].mean()
    by_month = lab.groupby('month')['anomaly'].mean()
    stats = {'buildings': int(lab['building_id'].nunique()), 'labelled_hours': len(lab),
             'missing_hours': n_missing, 'zero_readings': n_zero, 'anomaly_rate_pct': 100 * rate,
             'median_building_rate_pct': 100 * float(per_b.median()),
             'buildings_without_anomaly': int((per_b == 0).sum()),
             'median_run_hours': float(runs.median()) if len(runs) else float('nan'),
             'share_hours_point_like': share(1, 1), 'share_hours_short_run': share(2, 23),
             'share_hours_long_run': share(24, 10**9), 'p_anomaly_given_zero': p_anom_zero,
             'p_zero_given_anomaly': p_zero_anom}

    top_b = lab.groupby('building_id')['anomaly'].sum().sort_values(ascending=False).head(3).index
    P.eda_rate_hist(per_b, figs / 'eda_anomaly_rate_hist.png', show)
    P.eda_heatmap(lab[lab['building_id'] == top_b[0]], figs / 'eda_heatmap_building.png', show)
    for b in top_b:
        P.plot_building(lab[lab['building_id'] == b], path=figs / f'eda_top_building_{b}.png', show=show)
    P.eda_profiles(lab, figs / 'eda_weekly_profile.png', show)
    if len(runs):
        P.eda_run_lengths(runs, figs / 'eda_run_lengths.png', show)
    P.eda_reading_dist(lab, figs / 'eda_reading_dist.png', show)
    P.eda_rate_by(lab, 'hour', figs / 'eda_rate_by_hour.png', show)
    P.eda_rate_by(lab, 'month', figs / 'eda_rate_by_month.png', show)

    md = ['# EDA summary (auto-generated from the labelled buildings)', '',
          f'- Buildings: {stats["buildings"]}; labelled hourly readings: {stats["labelled_hours"]:,}; '
          f'hours missing from the raw file: {n_missing:,}; zero readings: {n_zero:,}',
          '', '## Findings', '',
          f'1. Overall {stats["anomaly_rate_pct"]:.2f}% of readings are anomalous (median building: '
          f'{stats["median_building_rate_pct"]:.2f}%); {stats["buildings_without_anomaly"]} of {stats["buildings"]} '
          f'buildings have no anomaly at all.',
          f'2. Anomalous runs have a median length of {stats["median_run_hours"]:.0f} h. By hours covered: '
          f'{100 * stats["share_hours_point_like"]:.1f}% sit in 1-hour runs, '
          f'{100 * stats["share_hours_short_run"]:.1f}% in runs of 2-23 h and '
          f'{100 * stats["share_hours_long_run"]:.1f}% in runs of 24 h or more '
          f'(derived from the labels; this is not the dataset\'s own point/sequential column).',
          f'3. Zero readings: P(anomaly | reading is zero) = {p_anom_zero:.2f}; '
          f'P(reading is zero | anomaly) = {p_zero_anom:.2f}.']
    if by_use is not None and len(by_use):
        md.append(f'4. Building type with the highest anomaly rate: {by_use.index[0]} ({100 * by_use.iloc[0]:.2f}%).')
    md.append(f'5. Highest anomaly rate by hour of day: {int(by_hour.idxmax())}:00 ({100 * by_hour.max():.2f}%); '
              f'by month: {int(by_month.idxmax())} ({100 * by_month.max():.2f}%).')
    (out_dir / 'eda_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    log('EDA done: ' + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}))
    return stats


# ------------------------------------------------------------------ Day 4: split and features
def split_buildings(hourly, n_final=40, seed=SEED, proc_dir='data/processed'):
    """Choose the final test buildings ONCE and save the list; later runs reuse it."""
    proc_dir = Path(proc_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    path = proc_dir / 'test_buildings.json'
    labelled = np.sort(hourly.loc[hourly['anomaly'].notna(), 'building_id'].unique())
    if n_final >= len(labelled):                      # small trial runs: hold out about 20% instead of failing
        new_n = max(1, len(labelled) // 5)
        warnings.warn(f'n_final={n_final} but only {len(labelled)} labelled buildings; holding out {new_n} instead')
        n_final = new_n
    if path.exists():
        with open(path) as fh:
            ids = json.load(fh)
        if len(ids) != n_final:
            raise ValueError(f'{path} holds {len(ids)} held-out buildings but n_final={n_final}. It probably comes from an '
                             f'earlier trial run. Use a separate --proc folder for trials, or delete this file to draw a new split.')
        missing = set(ids) - set(labelled.tolist())
        if missing:
            raise ValueError(f'{path} lists buildings that are not in the data ({len(missing)}). '
                             f'Delete it only if you changed the data on purpose.')
        return ids
    ids = [int(i) for i in np.random.RandomState(seed).choice(labelled, n_final, replace=False)]
    with open(path, 'w') as fh:
        json.dump(ids, fh)
    return ids


def featurize(hourly, test_ids, window='centered', log=print) -> dict:
    t = time.time()
    feat = F.build_features(hourly, window=window)
    feat = feat[feat['anomaly'].notna() & feat['meter_reading'].notna()]
    feat = feat.assign(anomaly=feat['anomaly'].astype('int8')).reset_index(drop=True)
    is_final = feat['building_id'].isin(test_ids).to_numpy()
    dev = feat[~is_final].reset_index(drop=True)
    final = feat[is_final].reset_index(drop=True)
    del feat
    assert not (set(dev['building_id'].unique()) & set(final['building_id'].unique())), 'building in both sets'
    features = F.usable_features(dev)
    log(f'features built in {time.time() - t:.0f}s: dev {len(dev):,} rows / {dev["building_id"].nunique()} buildings '
        f'(anomaly {100 * dev["anomaly"].mean():.2f}%), final {len(final):,} rows / '
        f'{final["building_id"].nunique()} buildings (anomaly {100 * final["anomaly"].mean():.2f}%); '
        f'{len(features)} usable features ({len(F.past_only(features))} past-window)')
    return {'dev': dev, 'final': final, 'features': features, 'features_past': F.past_only(features),
            'cats': F.get_categories(dev)}


# ------------------------------------------------------------------ Day 5: baselines
def score_baselines(iso, num_cols, d) -> dict:
    return {'z-score': B.zscore(d).to_numpy(dtype='float64'),
            'IQR': B.iqr(d).to_numpy(dtype='float64'),
            'hour-of-week MAD': B.hour_of_week(d).to_numpy(dtype='float64'),
            'Isolation Forest': B.iso_score(iso, d, num_cols)}


def run_baselines(dev, features_past, log=print) -> dict:
    num_cols = [c for c in features_past if not isinstance(dev[c].dtype, pd.CategoricalDtype)]
    iso = B.fit_iso(dev, num_cols)
    sc = score_baselines(iso, num_cols, dev)
    thr = {k: E.best_threshold(dev['anomaly'], v) for k, v in sc.items()}
    table = pd.DataFrame({k: E.evaluate(dev['anomaly'], sc[k], thr[k]) for k in sc}).T.round(4)
    log('Baselines on the development buildings:\n' + table.to_string())
    return {'iso': iso, 'num_cols': num_cols, 'thr': thr, 'dev_table': table}


# ------------------------------------------------------------------ Day 6-7: main model
def cv_oof(params, data, features, n_splits=5, backend='auto'):
    """Cross-validation by building. Returns (PR-AUC, out-of-fold scores)."""
    X, t, g = data[features], data['anomaly'].to_numpy(), data['building_id'].to_numpy()
    n_splits = max(2, min(n_splits, len(np.unique(g))))
    oof = np.zeros(len(data), dtype='float64')
    for tr, va in GroupKFold(n_splits=n_splits).split(X, t, g):
        m = M.BoostedClassifier(backend=backend, **params).fit(X.iloc[tr], t[tr])
        oof[va] = m.predict_proba(X.iloc[va])
    return average_precision_score(t, oof), oof


def train_main(dev, features, backend='auto', quick=False, tune=True, n_splits=5, seed=0, log=print) -> dict:
    ids = dev['building_id'].unique()
    best = dict(M.DEFAULTS)
    tuning = []
    if tune:
        sub_ids = np.random.RandomState(seed).choice(ids, min(50, len(ids)), replace=False)
        sub = dev[dev['building_id'].isin(sub_ids)]
        for p in (QUICK_GRID if quick else DEFAULT_GRID):
            pr, _ = cv_oof(p, sub, features, n_splits=2 if quick else 3, backend=backend)
            tuning.append({**p, 'cv_pr_auc': pr})
            log(f'  tuning {p}: PR-AUC {pr:.4f}')
        top = max(tuning, key=lambda r: r['cv_pr_auc'])
        best.update({k: top[k] for k in ('num_leaves', 'learning_rate', 'n_estimators')})
    pr, oof = cv_oof(best, dev, features, n_splits=n_splits, backend=backend)
    thr = E.best_threshold(dev['anomaly'], oof)
    model = M.BoostedClassifier(backend=backend, **best).fit(dev[features], dev['anomaly'])
    log(f'  {model.label}: cross-validated PR-AUC {pr:.4f}, threshold {thr:.4f}, params {best}')
    return {'model': model, 'params': best, 'thr': thr, 'cv_pr_auc': pr, 'oof': oof, 'tuning': pd.DataFrame(tuning)}


def final_test(bundles, final, base, features_map, out_dir='reports', log=print):
    """Evaluate every model once on the held-out buildings and write reports/results.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = final.copy()
    res = {}
    for k, s in score_baselines(base['iso'], base['num_cols'], final).items():
        final['s_' + k] = s
        res[k] = E.evaluate(final['anomaly'], s, base['thr'][k])
    for w, b in bundles.items():
        label = f"{b['model'].label}, {WINDOW_LABEL[w]}"
        s = b['model'].predict_proba(final[features_map[w]])
        final[f'score_{w}'] = s
        res[label] = E.evaluate(final['anomaly'], s, b['thr'])
    table = pd.DataFrame(res).T.sort_values('pr_auc', ascending=False).round(4)
    table.index.name = 'model'
    table.to_csv(out_dir / 'results.csv')
    entry = pd.DataFrame([{'time': pd.Timestamp.now().isoformat(timespec='seconds'),
                           'buildings': final['building_id'].nunique(), 'rows': len(final),
                           'best_model': table.index[0], 'best_pr_auc': table['pr_auc'].iloc[0]}])
    lp = out_dir / 'final_test_log.csv'
    hist = pd.concat([pd.read_csv(lp), entry], ignore_index=True) if lp.exists() else entry
    hist.to_csv(lp, index=False)
    if len(hist) > 1:
        warnings.warn(f'The final test buildings have now been evaluated {len(hist)} times. '
                      f'Do not tune anything on them; state this number in the report.')
    log('Final test (held-out buildings, evaluated once per run):\n' + table.to_string())
    return table, final


def error_analysis(final, score_col, thr, out_dir='reports', log=print) -> dict:
    out_dir = Path(out_dir)
    pb = E.per_building(final, score_col)
    pb.to_csv(out_dir / 'per_building.csv', index=False)
    d = final.sort_values(['building_id', 'timestamp']).copy()
    d['pred'] = (d[score_col] >= thr).astype(int)
    d['fp'] = ((d['pred'] == 1) & (d['anomaly'] == 0)).astype(int)
    d['fn'] = ((d['pred'] == 0) & (d['anomaly'] == 1)).astype(int)
    chg = (d['anomaly'] != d.groupby('building_id')['anomaly'].shift()).cumsum()
    d['run_len'] = np.where(d['anomaly'] == 1, d.groupby(chg)['anomaly'].transform('size'), 0)
    a = d[d['anomaly'] == 1]
    kind = pd.cut(a['run_len'], [0, 1, 23, 10**9], labels=['point-like (1 h)', 'short run (2-23 h)', 'long run (24+ h)'])
    recall_by_kind = a.groupby(kind, observed=True)['pred'].agg(['mean', 'size']).rename(
        columns={'mean': 'recall', 'size': 'anomalous_hours'})
    by_hour = d.groupby('hour')[['fp', 'fn', 'anomaly']].sum()
    bld = d.groupby('building_id').agg(hours=('anomaly', 'size'), anomalies=('anomaly', 'sum'),
                                       flagged=('pred', 'sum'), false_alarms=('fp', 'sum'), missed=('fn', 'sum'))
    bld['flagged_%'] = 100 * bld['flagged'] / bld['hours']
    most_flagged = bld.sort_values('flagged', ascending=False).head(10)
    by_use = None
    if 'primary_use' in d.columns:
        by_use = d.groupby('primary_use', observed=True)[['fp', 'fn', 'anomaly', 'pred']].sum()
    lines = ['# Error analysis (held-out buildings; model scored with its development threshold)', '',
             f'Hours flagged: {int(d["pred"].sum()):,}; false alarms: {int(d["fp"].sum()):,}; '
             f'missed anomalous hours: {int(d["fn"].sum()):,}', '',
             '## Recall by kind of anomaly (kind derived from the length of the labelled run)', '```',
             recall_by_kind.round(3).to_string(), '```', '',
             '## Weakest buildings (lowest PR-AUC, buildings with at least one anomaly)', '```',
             pb.head(5).round(3).to_string(index=False), '```', '',
             '## Most-flagged buildings', '```', most_flagged.round(2).to_string(), '```', '',
             '## False alarms and misses by hour of day', '```', by_hour.to_string(), '```']
    if by_use is not None:
        lines += ['', '## By primary use', '```', by_use.to_string(), '```']
    (out_dir / 'error_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    most_flagged.to_csv(out_dir / 'most_flagged_buildings.csv')
    log('Error analysis written to error_analysis.md')
    return {'per_building': pb, 'recall_by_kind': recall_by_kind, 'most_flagged': most_flagged}


def make_figures(final, table, bundles, out_dir='reports', show=False):
    figs = Path(out_dir) / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    cols = {'z-score': 's_z-score', 'hour-of-week MAD': 's_hour-of-week MAD'}
    for w, b in bundles.items():
        cols[f"{b['model'].label}, {WINDOW_LABEL[w]}"] = f'score_{w}'
    P.plot_pr_curves(final, cols, figs / 'pr_curve.png', show)
    P.plot_metric_bars(table, figs / 'metrics.png', show)
    w = 'past' if 'past' in bundles else next(iter(bundles))
    pb = E.per_building(final, f'score_{w}')
    for b in pb.head(3)['building_id'].astype(int):
        P.plot_building(final[final['building_id'] == b], f'score_{w}', bundles[w]['thr'],
                        figs / f'building_weak_{b}.png', show)
    if len(pb):
        b = int(pb['building_id'].iloc[-1])
        P.plot_building(final[final['building_id'] == b], f'score_{w}', bundles[w]['thr'],
                        figs / f'building_best_{b}.png', show)
    return pb


# ------------------------------------------------------------------ Day 8: explanations
def explain(bundle, final, dev, features, score_col, out_dir='reports', n_true=4, n_false=1, show=False, log=print):
    out_dir = Path(out_dir)
    figs = out_dir / 'figures'
    model, thr = bundle['model'], bundle['thr']
    imp = X.permutation_importance_pr(model, final[features], final['anomaly'])
    imp.to_csv(out_dir / 'feature_importance.csv', index=False)
    P.plot_importance(imp, path=figs / 'importance.png', show=show)
    shap_ok = X.shap_summary_plot(model, final[features].sample(min(5000, len(final)), random_state=0),
                                  figs / 'shap_summary.png')
    flagged = final[final[score_col] >= thr]
    tp, fp = flagged[flagged['anomaly'] == 1], flagged[flagged['anomaly'] == 0]
    pick = pd.concat([tp.sample(min(n_true, len(tp)), random_state=0), fp.sample(min(n_false, len(fp)), random_state=0)])
    method, texts = 'none', []
    if len(pick):
        ref = dev[features].median(numeric_only=True)
        method, texts = X.explain_rows(model, pick[features], ref)
    lines = ['# Why were these hours flagged?', '', f'Method: {method}', '',
             'The first rows are correctly flagged anomalies; a last row (if present) is a false alarm.', '']
    for (_, r), t in zip(pick.iterrows(), texts):
        lines.append(f'- Building {int(r["building_id"])}, {r["timestamp"]}, true label {int(r["anomaly"])}. {t}')
    lines += ['', '## Most important features (drop in PR-AUC when shuffled)', '```', imp.head(10).round(4).to_string(index=False), '```']
    (out_dir / 'explanations.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    log(f'Explanations written (method: {method}; SHAP summary plot: {"yes" if shap_ok else "no"})')
    return imp, texts


# ------------------------------------------------------------------ optional: Kaggle late submission
def make_kaggle_submissions(data_dir, dev, final, bundles, features_map, cats, with_extra=True,
                            out_dir='reports', log=print) -> dict:
    """Refit on ALL labelled buildings and score test.csv. Writes reports/submission_<window>.csv."""
    out_dir = Path(out_dir)
    allrows = pd.concat([dev, final], ignore_index=True)
    test_raw, _ = D.load_split(data_dir, 'test', with_extra)
    test_f = F.build_features(F.complete_hours(test_raw), 'centered')
    test_f = F.set_categories(test_f[test_f['row_id'].notna()].copy(), cats)
    row_ids = test_f['row_id'].astype('int64').to_numpy()
    paths = {}
    for w, b in bundles.items():
        m = M.BoostedClassifier(backend=b['model'].backend, **b['params']).fit(allrows[features_map[w]], allrows['anomaly'])
        paths[w] = out_dir / f'submission_{w}.csv'
        D.make_submission(row_ids, m.predict_proba(test_f[features_map[w]]), Path(data_dir) / 'sample_submission.csv', paths[w])
        log(f'wrote {paths[w]} ({len(row_ids):,} rows, validated against sample_submission.csv)')
    return paths


def pkg_versions() -> dict:
    out = {}
    for p in ('pandas', 'numpy', 'scikit-learn', 'lightgbm', 'shap', 'pyarrow', 'matplotlib'):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = 'not installed'
    return out
