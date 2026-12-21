"""Read an uploaded meter file and return one clean hourly table.

Handles the things that go wrong with real exports: unknown column names, day-first dates, 15/30-minute data,
one column per meter ("wide" files), Excel files, cumulative meter registers, kW vs kWh, duplicate rows.
Everything it assumes or changes is written to `notes` / `warnings`, which end up in the report.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import UNITS, AuditConfig


class IngestError(ValueError):
    """The file cannot be analysed. The message tells the person what to fix."""


_TS_EXACT = ['timestamp', 'datetime', 'date_time', 'date_and_time', 'date_time_stamp', 'time_stamp', 'reading_time',
             'read_time', 'interval_start', 'start_time', 'local_time', 'ts', 'time', 'date', 'period', 'dt']
_BLD_EXACT = ['building_id', 'building', 'building_name', 'site_id', 'site', 'site_name', 'meter_id', 'meter',
              'meter_no', 'meter_number', 'facility', 'facility_id', 'asset_id', 'asset', 'location', 'premise',
              'account', 'account_no', 'msn', 'exchange', 'node_id']
# priority order: energy columns beat power columns
_VAL_EXACT = ['meter_reading', 'kwh', 'energy_kwh', 'energy', 'consumption', 'electricity', 'usage', 'reading',
              'value', 'active_energy', 'load', 'demand', 'power_kw', 'power', 'kw']
_VAL_CONTAINS = ['kwh', 'energy', 'consum', 'reading', 'usage', 'electric', 'load', 'demand', 'power']
_AUX = re.compile(r'temp|humid|weather|price|cost|tariff|rain|precip|wind|cloud|pressure|dew|occup|flag|status|'
                  r'quality|year|floor|sqft|square|area|lat|lon|index|^id$|_id$|^no$|serial', re.I)
_MISSING_TOKENS = {'', 'na', 'n/a', 'nan', 'null', 'none', '-', '--', '#n/a', '#value!', '#ref!', '?'}


@dataclass
class IngestResult:
    frame: pd.DataFrame                      # building_id (int), timestamp, meter_reading (kWh per hour, or kW)
    names: dict                              # building_id -> display name
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)      # display name -> reason
    mapping: dict = field(default_factory=dict)
    raw_rows: int = 0
    step_minutes: dict = field(default_factory=dict)  # display name -> detected native step in minutes


def _norm(name) -> str:
    return re.sub(r'[^0-9a-z]+', '_', str(name).strip().lower()).strip('_')


# ------------------------------------------------------------------ reading the file
def read_table(source, filename: str = '') -> pd.DataFrame:
    """source: path or bytes. CSV / TSV / TXT (also .gz) and Excel (.xlsx) are supported."""
    name = (filename or (str(source) if isinstance(source, (str, Path)) else '')).lower()
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if not raw.strip():
        raise IngestError('The file is empty.')
    if name.endswith('.gz'):
        import gzip
        raw = gzip.decompress(raw)
        name = name[:-3]
    if raw[:2] == b'PK' or name.endswith(('.xlsx', '.xlsm')):
        try:
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine='openpyxl')
        except Exception as e:  # noqa: BLE001
            raise IngestError(f'Could not open the Excel file ({type(e).__name__}). Save it as .xlsx or .csv and try again.') from None
        sheets = {k: v for k, v in sheets.items() if v.shape[0] > 1 and v.shape[1] > 1}
        if not sheets:
            raise IngestError('The Excel file has no sheet with data.')
        first = next(iter(sheets))
        df = sheets[first]
        df.attrs['sheet'] = first
        df.attrs['n_sheets'] = len(sheets)
        return df
    if name.endswith(('.xls',)):
        raise IngestError('Old .xls files are not supported. Save the file as .xlsx or .csv.')
    if name.endswith('.parquet'):
        raise IngestError('Parquet is not supported in this version. Export the data as .csv or .xlsx.')
    text = None
    for enc in ('utf-8-sig', 'utf-16', 'latin-1'):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    if text is None:
        raise IngestError('Could not decode the text file. Save it as UTF-8 CSV.')
    head = '\n'.join(text.splitlines()[:5])
    sep = max([',', ';', '\t', '|'], key=lambda c: head.count(c))
    if head.count(sep) == 0:
        raise IngestError('Could not find columns in the file. Expected a CSV with a header row '
                          '(e.g. timestamp,meter_reading).')
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
    except Exception as e:  # noqa: BLE001
        raise IngestError(f'Could not parse the CSV ({type(e).__name__}: {str(e)[:120]}).') from None


# ------------------------------------------------------------------ column detection
def _pick_by_name(cols_norm: dict, exact: list):
    for want in exact:
        for orig, n in cols_norm.items():
            if n == want:
                return orig
    return None


def _to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype('float64')
    t = s.astype(str).str.strip()
    t = t.mask(t.str.lower().isin(_MISSING_TOKENS))
    t = t.str.replace(r'(?<=\d),(?=\d{3}(\D|$))', '', regex=True).str.replace(r'\s+', '', regex=True)
    return pd.to_numeric(t, errors='coerce')


def _is_mostly_numeric(s: pd.Series, threshold: float = 0.9) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return s.notna().mean() > 0.5
    sample = s.dropna().head(2000)
    if sample.empty:
        return False
    return _to_numeric(sample).notna().mean() >= threshold


def _regularity(t: pd.Series) -> float:
    u = pd.Series(t.dropna().unique()).sort_values()
    d = u.diff().dropna()
    if d.empty:
        return 0.0
    return float((d == d.mode().iloc[0]).mean())


_DMY = ['%d/%m/%Y %H:%M:%S', '%d/%m/%Y %H:%M', '%d-%m-%Y %H:%M:%S', '%d-%m-%Y %H:%M', '%d.%m.%Y %H:%M:%S',
        '%d.%m.%Y %H:%M', '%d/%m/%Y %I:%M:%S %p', '%d/%m/%Y %I:%M %p', '%d-%m-%Y %I:%M %p', '%d/%m/%Y', '%d-%m-%Y',
        '%d.%m.%Y', '%d/%m/%y %H:%M', '%d-%b-%Y %H:%M', '%d-%b-%Y', '%d %b %Y %H:%M']
_MDY = ['%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M', '%m-%d-%Y %H:%M:%S', '%m-%d-%Y %H:%M', '%m/%d/%Y %I:%M:%S %p',
        '%m/%d/%Y %I:%M %p', '%m/%d/%Y', '%m-%d-%Y', '%m/%d/%y %H:%M']
_OTHER = ['%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M', '%Y%m%d%H%M', '%Y%m%d %H:%M', '%H:%M']


def _try_formats(txt: pd.Series, formats):
    """Return {format: parsed Series} for every format that reads >= 98% of a sample."""
    sample = txt.dropna().head(600)
    out = {}
    for f in formats:
        if pd.to_datetime(sample, format=f, errors='coerce').notna().mean() >= 0.98:
            out[f] = None
    for f in out:
        out[f] = pd.to_datetime(txt, format=f, errors='coerce')
    return out


def parse_timestamps(s: pd.Series, date_order: str = 'auto', tz: str = 'Asia/Colombo'):
    """Return (naive local timestamps, note). Day-first vs month-first is decided by which reading gives a regular series;
    on a tie, day-first wins (Sri Lanka)."""
    note = ''
    if pd.api.types.is_datetime64_any_dtype(s):
        t = s
    elif pd.api.types.is_numeric_dtype(s) and s.dropna().median() > 1e8:          # Unix epoch
        unit = 'ms' if s.dropna().median() > 1e11 else 's'
        t = pd.to_datetime(s, unit=unit, utc=True, errors='coerce')
        note = f'Numeric timestamps were read as Unix time ({unit}).'
    else:
        txt = s.astype(str).str.strip()
        if txt.str.match(r'^\d{4}-\d{1,2}-\d{1,2}').mean() > 0.9:
            try:
                t = pd.to_datetime(txt, errors='coerce', format='ISO8601')
            except (ValueError, TypeError):
                t = pd.to_datetime(txt, errors='coerce', utc=True)
        else:
            dmy, mdy = _try_formats(txt, _DMY), _try_formats(txt, _MDY)
            other = _try_formats(txt, _OTHER)
            if date_order == 'dmy':
                mdy = {}
            elif date_order == 'mdy':
                dmy = {}
            pool = [(True, f, v) for f, v in dmy.items()] + [(False, f, v) for f, v in mdy.items()]
            if pool:
                best = max(pool, key=lambda c: (round(c[2].notna().mean(), 2), _regularity(c[2]), c[0]))
                t = best[2]
                note = f"Dates were read as {'day/month/year' if best[0] else 'month/day/year'}."
            elif other:
                t = next(iter(other.values()))
            else:                                    # last resort: slow, element by element
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    dayfirst = date_order != 'mdy'
                    t = pd.to_datetime(txt, errors='coerce', dayfirst=dayfirst)
                note = 'Dates were in an unusual format and were interpreted automatically; please check the first rows of the report.'
    if getattr(t.dt, 'tz', None) is not None:
        t = t.dt.tz_convert(tz).dt.tz_localize(None)
    return t, note


def _detect_columns(df: pd.DataFrame, cfg: AuditConfig):
    cols = {c: _norm(c) for c in df.columns}
    ts = cfg.timestamp_col if cfg.timestamp_col in df.columns else _pick_by_name(cols, _TS_EXACT)
    if cfg.timestamp_col and cfg.timestamp_col not in df.columns:
        raise IngestError(f"Timestamp column '{cfg.timestamp_col}' was not found. Columns in the file: {list(df.columns)}")
    combined = None
    dcol = _pick_by_name(cols, ['date', 'day'])
    tcol = _pick_by_name(cols, ['time', 'hour', 'hh_mm', 'timeofday', 'time_of_day'])
    if dcol is not None and tcol is not None and dcol != tcol and df[dcol].nunique(dropna=True) < 0.6 * len(df):
        combined, ts = (dcol, tcol), dcol            # one date repeated over many rows + a time-of-day column
    elif ts is None or (not pd.api.types.is_datetime64_any_dtype(df[ts]) and parse_timestamps(df[ts].head(500), 'auto')[0].notna().mean() < 0.9):
        for c in df.columns:
            if df[c].dtype == object or pd.api.types.is_datetime64_any_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
                if parse_timestamps(df[c].head(500), 'auto')[0].notna().mean() >= 0.9:
                    ts = c
                    break
    if ts is None:
        columns = ', '.join(map(str, df.columns))
        raise IngestError(
            'Could not find a date/time column. Name it "timestamp" (e.g. 2026-03-01 13:00) or set timestamp_col. '
            f'Columns found: {columns}.'
        )

    bld = None
    if cfg.building_col:
        if cfg.building_col not in df.columns:
            raise IngestError(f"Building column '{cfg.building_col}' was not found. Columns in the file: {list(df.columns)}")
        bld = cfg.building_col
    else:
        cand = _pick_by_name(cols, _BLD_EXACT)
        if cand is not None and cand != ts and df[cand].nunique(dropna=True) < max(2, len(df) // 20):
            bld = cand

    used = {ts, bld} | ({combined[1]} if combined else set())
    others = [c for c in df.columns if c not in used and c is not None]
    val, wide = None, []
    if cfg.value_col:
        if cfg.value_col not in df.columns:
            raise IngestError(f"Value column '{cfg.value_col}' was not found. Columns in the file: {list(df.columns)}")
        val = cfg.value_col
    else:
        numeric = [c for c in others if _is_mostly_numeric(df[c])]
        named = [c for c in numeric if _pick_by_name({c: cols[c]}, _VAL_EXACT)]
        contains = [c for c in numeric if any(k in cols[c] for k in _VAL_CONTAINS) and not _AUX.search(cols[c])]
        if named:
            val = min(named, key=lambda c: _VAL_EXACT.index(cols[c]))
        elif contains:
            val = contains[0]
        else:
            clean = [c for c in numeric if not _AUX.search(cols[c])]
            if len(clean) == 1:
                val = clean[0]
            elif len(clean) > 1 and bld is None:
                wide = clean
            elif len(clean) > 1:
                raise IngestError('Found several numeric columns and could not tell which one is the energy reading: '
                                  f'{clean}. Set value_col to the right name.')
    if val is None and not wide:
        raise IngestError('Could not find the energy reading column. Name it "meter_reading" or "kWh", or set value_col. '
                          f'Columns in the file: {list(df.columns)}')
    return ts, combined, bld, val, wide


# ------------------------------------------------------------------ per-building cleaning
def _looks_cumulative(x: pd.Series) -> bool:
    x = x.dropna()
    if len(x) < 100:
        return False
    d = x.diff().dropna()
    return bool((d >= 0).mean() >= 0.98 and (d > 0).mean() >= 0.5 and x.iloc[-1] >= 1.2 * max(x.iloc[0], 1e-9))


def _clean_one(name: str, t: pd.Series, v: pd.Series, cfg: AuditConfig, res: IngestResult) -> Optional[pd.Series]:
    kind, factor = UNITS[cfg.unit]
    s = pd.Series(v.to_numpy(dtype='float64'), index=pd.DatetimeIndex(t)).dropna()
    s = s[~s.index.isna()].sort_index()
    n_dup = int(s.index.duplicated().sum())
    if n_dup:
        s = s[~s.index.duplicated(keep='first')]
        res.notes.append(f'{name}: dropped {n_dup:,} duplicate timestamps (kept the first).')
    if len(s) < 48:
        res.skipped[name] = f'only {len(s)} readings'
        return None
    diffs = s.index.to_series().diff().dropna()
    step = diffs.mode().iloc[0] if len(diffs) else pd.Timedelta(hours=1)
    step_min = step.total_seconds() / 60
    res.step_minutes[name] = step_min
    if step_min > 61:
        label = 'daily' if step_min >= 1380 else f'{step_min / 60:.0f}-hour'
        res.skipped[name] = f'readings are {label}; at least hourly data is needed'
        return None
    is_cum = (cfg.reading_type == 'cumulative') or (cfg.reading_type == 'auto' and kind == 'energy' and _looks_cumulative(s))
    if is_cum:
        if kind != 'energy':
            res.warnings.append(f'{name}: reading_type=cumulative only makes sense for energy units (kWh); ignored.')
        else:
            s = s.diff()
            n_reset = int((s < 0).sum())
            s[s < 0] = np.nan
            res.notes.append(f'{name}: the values only ever increase, so they were treated as a cumulative meter register '
                             f'and converted to consumption per interval' + (f' ({n_reset} meter resets ignored).' if n_reset else '.'))
    s = s * factor
    n_neg = int((s < 0).sum())
    if n_neg and n_neg / max(len(s), 1) > 0.005:
        res.warnings.append(f'{name}: {n_neg:,} negative readings ({100 * n_neg / len(s):.1f}%). Net metering or solar export? '
                            f'They are treated as 0 by the model.')
    hour = s.index.floor('h')
    g = s.groupby(hour)
    if step_min < 59:
        need = max(1, int(np.ceil(0.75 * 60 / max(step_min, 1))))
        out = (g.sum(min_count=1) if kind == 'energy' else g.mean())
        out[g.count() < need] = np.nan
        res.notes.append(f'{name}: {step_min:.0f}-minute readings were combined into hours '
                         f'({"summed" if kind == "energy" else "averaged"}).')
    else:
        out = g.mean() if g.size().max() > 1 else s.groupby(hour).first()
    out.index.name = 'timestamp'
    return out


def ingest(source, filename: str = '', cfg: Optional[AuditConfig] = None) -> IngestResult:
    cfg = (cfg or AuditConfig()).validate()
    df = read_table(source, filename)
    res = IngestResult(frame=pd.DataFrame(), names={}, raw_rows=len(df))
    if len(df) > cfg.max_rows:
        raise IngestError(f'The file has {len(df):,} rows; the limit is {cfg.max_rows:,}. Split it by period or building.')
    df.columns = [str(c).strip() for c in df.columns]
    if df.attrs.get('n_sheets', 1) > 1:
        res.notes.append(f"The Excel file has several sheets; only the first with data ('{df.attrs['sheet']}') was used.")
    ts_col, combined, bld_col, val_col, wide_cols = _detect_columns(df, cfg)

    if combined:
        raw_ts = df[combined[0]].astype(str).str.strip() + ' ' + df[combined[1]].astype(str).str.strip()
        res.mapping['timestamp'] = f'{combined[0]} + {combined[1]}'
    else:
        raw_ts = df[ts_col]
        res.mapping['timestamp'] = ts_col
    ts, note = parse_timestamps(raw_ts, cfg.date_order, cfg.timezone)
    if note:
        res.notes.append(note)
    bad = ts.isna()
    if bad.mean() > 0.2:
        raise IngestError(f'{100 * bad.mean():.0f}% of the dates in "{res.mapping["timestamp"]}" could not be understood. '
                          f'Example: {raw_ts[bad].iloc[0]!r}. Use a format like 2026-03-01 13:00.')
    if bad.any():
        res.warnings.append(f'{int(bad.sum()):,} rows with an unreadable date were ignored.')

    groups: list[tuple[str, pd.Series, pd.Series]] = []
    if wide_cols:
        res.mapping['value'] = f'{len(wide_cols)} meter columns (one per building)'
        res.notes.append(f'One column per meter detected: {", ".join(map(str, wide_cols[:8]))}'
                         f'{"..." if len(wide_cols) > 8 else ""}. Each column is analysed as a separate building.')
        for c in wide_cols:
            groups.append((str(c), ts[~bad], _to_numeric(df.loc[~bad, c])))
    else:
        res.mapping['value'] = val_col
        vals = _to_numeric(df[val_col])
        n_bad_val = int((vals.isna() & df[val_col].notna()).sum())
        if n_bad_val:
            res.warnings.append(f'{n_bad_val:,} values in "{val_col}" were not numbers and were treated as missing.')
        if bld_col is not None:
            res.mapping['building'] = bld_col
            key = df[bld_col].astype(str).str.strip()
            for b, idx in key[~bad].groupby(key[~bad]).groups.items():
                groups.append((str(b), ts.loc[idx], vals.loc[idx]))
        else:
            nm = cfg.building_name or (Path(filename).stem if filename else 'building')
            nm = re.sub(r'\.(csv|xlsx|gz)$', '', nm, flags=re.I) or 'building'
            groups.append((nm, ts[~bad], vals[~bad]))
    if not wide_cols and 'value' in res.mapping:
        res.notes.insert(0, f'Using column "{res.mapping["value"]}" as the energy reading and '
                            f'"{res.mapping["timestamp"]}" as the time.')

    parts, names = [], {}
    for name, t, v in groups:
        out = _clean_one(name, t, v, cfg, res)
        if out is None:
            continue
        bid = len(names)
        names[bid] = name
        parts.append(pd.DataFrame({'building_id': bid, 'timestamp': out.index, 'meter_reading': out.to_numpy('float64')}))
    if not parts:
        why = '; '.join(f'{k}: {v}' for k, v in list(res.skipped.items())[:5])
        raise IngestError(f'No building could be analysed ({why}).')
    frame = pd.concat(parts, ignore_index=True)

    # drop buildings with too little history for a trustworthy normal pattern
    keep = []
    for bid, g in frame.groupby('building_id'):
        span_days = (g['timestamp'].max() - g['timestamp'].min()).total_seconds() / 86400 + 1 / 24
        valid_h = int(g['meter_reading'].notna().sum())
        if span_days < cfg.min_days or valid_h < cfg.min_days * 24 * 0.6:
            res.skipped[names[bid]] = (f'only {span_days:.0f} days of data ({valid_h} valid hours); '
                                       f'at least {cfg.min_days} days are needed to learn a normal pattern')
        else:
            keep.append(bid)
    if not keep:
        raise IngestError('Every building has too little data. ' + '; '.join(f'{k}: {v}' for k, v in list(res.skipped.items())[:5]))
    frame = frame[frame['building_id'].isin(keep)].reset_index(drop=True)
    names = {b: names[b] for b in keep}
    res.frame, res.names = frame, names
    short = [names[b] for b in keep if (frame.loc[frame['building_id'] == b, 'timestamp'].agg(['min', 'max']).diff().iloc[-1]).days < 180]
    if short:
        res.warnings.append(f'Less than 6 months of data for {len(short)} building(s) ({", ".join(short[:4])}'
                            f'{"..." if len(short) > 4 else ""}). The normal pattern cannot reflect the full seasonal cycle; '
                            f'treat results as indicative.')
    return res
