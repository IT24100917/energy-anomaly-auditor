"""Load and merge the LEAD files from the Kaggle competition; write and validate a submission.

Kaggle competition "energy-anomaly-detection" ships five CSV files:
  train.csv             building_id, timestamp, meter_reading, anomaly       (200 labelled buildings)
  train_features.csv    building_id, timestamp + extra feature columns        (winners' GEPIII features)
  test.csv              row_id (expected), building_id, timestamp, meter_reading   (206 buildings, no labels)
  test_features.csv     building_id, timestamp + the same extra columns
  sample_submission.csv row_id, anomaly
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ['building_id', 'timestamp']


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 and ints to the smallest integer type (the real files are ~1.3 GB)."""
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_float_dtype(s):
            df[c] = s.astype('float32')
        elif pd.api.types.is_integer_dtype(s):
            df[c] = pd.to_numeric(s, downcast='integer')
    return df


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """LightGBM rejects some characters in feature names; keep letters, digits and underscores."""
    new, seen = [], set()
    for c in df.columns:
        name = re.sub(r'[^0-9a-zA-Z_]', '_', str(c).strip())
        while name in seen:
            name += '_dup'
        seen.add(name)
        new.append(name)
    df.columns = new
    return df


def read_csv_small(path, chunksize: int = 500_000) -> pd.DataFrame:
    parts = [downcast(ch) for ch in pd.read_csv(path, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True)
    sanitize_columns(df)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def _merge_keys(base: pd.DataFrame, feats: pd.DataFrame) -> list[str]:
    if all(k in base.columns and k in feats.columns for k in KEYS):
        return list(KEYS)
    if 'row_id' in base.columns and 'row_id' in feats.columns:
        return ['row_id']
    raise ValueError('cannot join the features file: both files need building_id and timestamp (or row_id). '
                     f'Main file columns: {list(base.columns)}; features file columns: {list(feats.columns)}')


def load_split(data_dir, split: str, with_extra: bool = True):
    """Read train.csv or test.csv and left-join <split>_features.csv (on building_id + timestamp, or row_id).

    Returns (frame, extra_cols) where extra_cols are the columns that came from the features file.
    """
    data_dir = Path(data_dir)
    path = data_dir / f'{split}.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Put the Kaggle files in {data_dir} (see README).')
    base = read_csv_small(path)
    if split == 'test' and 'row_id' not in base.columns:
        warnings.warn('test.csv has no row_id column; using the row position (0..n-1) as row_id.')
        base.insert(0, 'row_id', np.arange(len(base), dtype='int32'))
    extra_cols: list[str] = []
    fpath = data_dir / f'{split}_features.csv'
    if with_extra and fpath.exists():
        feats = read_csv_small(fpath)
        keys = _merge_keys(base, feats)
        dup = [c for c in feats.columns if c in base.columns and c not in keys]
        feats = feats.drop(columns=dup).drop_duplicates(keys)
        extra_cols = [c for c in feats.columns if c not in keys]
        n = len(base)
        base = base.merge(feats, on=keys, how='left')
        if len(base) != n:
            raise ValueError('merge with the features file changed the row count; check duplicate keys')
        if extra_cols:
            cover = float(base[extra_cols[0]].notna().mean())
            if cover < 0.99:
                warnings.warn(f'only {cover:.1%} of {split} rows matched the features file')
    elif with_extra:
        warnings.warn(f'{fpath.name} not found: using only the columns of {path.name}')
    need = ['building_id', 'timestamp', 'meter_reading'] + (['anomaly'] if split == 'train' else [])
    missing = [c for c in need if c not in base.columns]
    if missing:
        raise ValueError(f'{split} data lacks columns {missing}; available: {list(base.columns)}. '
                         f'Print the columns of every file (describe_files) and adapt src/data.py.')
    return base, [c for c in extra_cols if c not in need]


def _count_lines(path) -> int:
    n = 0
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(1 << 22), b''):
            n += buf.count(b'\n')
    return n


def describe_files(data_dir) -> pd.DataFrame:
    """Blueprint Step 2 checkpoint: every CSV with its row count and columns."""
    rows = []
    for f in sorted(Path(data_dir).rglob('*.csv')):
        head = pd.read_csv(f, nrows=3)
        rows.append({'file': str(f.relative_to(data_dir)), 'rows': _count_lines(f) - 1,
                     'n_columns': head.shape[1], 'columns': ', '.join(map(str, head.columns))})
    return pd.DataFrame(rows)


def suspicious_extra_columns(cols) -> list[str]:
    """Columns of the features file that may be built from the meter readings (check them by hand).
    gte_* are group target encodings, that is, averages of the readings over a whole building, site or use."""
    pat = re.compile(r'(lag|lead|roll|diff|shift|gte|meter_reading|value)', re.I)
    return [c for c in cols if pat.search(c)]


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    problems = []
    if list(sub.columns) != list(sample.columns):
        problems.append(f'columns {list(sub.columns)} != {list(sample.columns)}')
    if len(sub) != len(sample):
        problems.append(f'{len(sub)} rows, expected {len(sample)}')
    if sub['row_id'].duplicated().any():
        problems.append('duplicate row_id values')
    miss = set(sample['row_id']) - set(sub['row_id'])
    extra = set(sub['row_id']) - set(sample['row_id'])
    if miss:
        problems.append(f'{len(miss)} row_id values missing')
    if extra:
        problems.append(f'{len(extra)} unexpected row_id values')
    if not np.isfinite(sub['anomaly'].to_numpy(dtype=float)).all():
        problems.append('non-finite scores')
    if problems:
        raise ValueError('invalid submission: ' + '; '.join(problems))


def make_submission(row_id, score, sample_path, out_path) -> pd.DataFrame:
    """Write row_id,anomaly (anomaly = probability; the competition metric is AUC-ROC) and validate it
    against sample_submission.csv."""
    sample = pd.read_csv(sample_path)
    sub = pd.DataFrame({'row_id': np.asarray(row_id).astype('int64'),
                        'anomaly': np.asarray(score, dtype='float64')})
    check_submission(sub, sample)
    sub = sub.sort_values('row_id').reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False, float_format='%.6g')
    return sub
