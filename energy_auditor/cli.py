"""Command line:  python -m energy_auditor analyze FILE | demo | selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .audit import run_audit
from .config import AuditConfig, ConfigError
from .ingest import IngestError
from .model import ModelBundle, ModelError
from .report import write_outputs

PKG_ROOT = Path(__file__).resolve().parents[1]


def default_model_dir() -> Path:
    return Path(os.environ.get('AUDITOR_MODEL_DIR') or PKG_ROOT / 'model_bundle')


def load_model(path=None, required: bool = False):
    p = Path(path) if path else default_model_dir()
    if not (p / 'model.txt').exists():
        if required:
            raise ModelError(f'No model in {p}. Run scripts/train_export.py first.')
        return None
    return ModelBundle.load(p)


def _cfg_from_args(a) -> AuditConfig:
    raw = {}
    if a.config:
        raw.update(json.loads(Path(a.config).read_text(encoding='utf-8')))
    for k in ('detector', 'sensitivity', 'unit', 'holiday_country', 'tariff_per_kwh', 'currency', 'building_name',
              'timestamp_col', 'value_col', 'building_col', 'date_order', 'reading_type'):
        v = getattr(a, k, None)
        if v is not None:
            raw[k] = v
    for kv in a.set or []:
        k, _, v = kv.partition('=')
        raw[k.strip()] = v.strip()
    return AuditConfig.from_mapping(raw)


def cmd_analyze(a) -> int:
    cfg = _cfg_from_args(a)
    model = None if a.no_model else load_model(a.model)
    if model is None and not a.no_model:
        print('Note: no model bundle found; using the statistical check only. '
              'Create one with scripts/train_export.py.', file=sys.stderr)
    src = Path(a.file)
    res = run_audit(src.read_bytes(), src.name, cfg, model, progress=lambda m: print(' ', m, file=sys.stderr))
    out = Path(a.out or f'reports_audit/{src.stem}')
    files = write_outputs(res, out, src.name)
    s = res.summary
    print(f"\n{s['buildings']} building(s), {s['events']} abnormal period(s) "
          f"({s['by_severity']['high']} high), {s['low_confidence_events']} low-confidence alert(s); "
          f"~{s['avoidable_kwh']:,.0f} kWh above normal in possible-waste periods ({s['avoidable_pct']:.1f}%).")
    for w in dict.fromkeys(res.warnings):
        print('  WARNING:', w)
    print(f"Open {out / files['report']}")
    return 0


def cmd_demo(a) -> int:
    from . import demo
    df, truth = demo.demo_portfolio(days=300, seed=7)
    out = Path(a.out or 'reports_audit/demo')
    out.mkdir(parents=True, exist_ok=True)
    csv = out / 'demo_portfolio.csv'
    df.to_csv(csv, index=False)
    (out / 'demo_truth.json').write_text(json.dumps(
        {b: [{**t, 'start': str(t['start']), 'end': str(t['end'])} for t in v] for b, v in truth.items()}, indent=2))
    res = run_audit(csv.read_bytes(), csv.name, AuditConfig(tariff_per_kwh=45.0), load_model(a.model))
    write_outputs(res, out / 'results', csv.name)
    print(f"Demo data: {csv}\nInjected faults (the answer key): {out / 'demo_truth.json'}\nReport: {out / 'results' / 'report.html'}")
    return 0


def cmd_selftest(a) -> int:
    """Fast end-to-end check used during the Docker build: tiny synthetic building, real engine, real model, real report."""
    from . import demo
    ev = [{'kind': 'AFTER_HOURS_LOAD', 'day': 8 * 7 + 5, 'hour': 19, 'hours': 12},
          {'kind': 'DROPOUT', 'day': 10 * 7 + 2, 'hour': 10, 'hours': 6}]
    df, _ = demo.make_building('office', days=120, seed=1, events=ev)
    cfg = AuditConfig(building_name='selftest')
    model = load_model(a.model)
    res = run_audit(df.to_csv(index=False).encode(), 'selftest.csv', cfg, model)
    causes = {e.cause for e in res.events if e.confidence != 'low'}
    assert {'AFTER_HOURS_LOAD', 'DROPOUT'} <= causes, f'selftest: expected after-hours + dropout, got {causes}'
    with tempfile.TemporaryDirectory() as d:
        files = write_outputs(res, d, 'selftest.csv')
        assert (Path(d) / 'report.html').stat().st_size > 50_000, 'report too small'
        assert set(files) >= {'report', 'events', 'summary', 'hourly', 'normal_pattern'}
    print(f"selftest OK ({'model ' + str(model.meta.get('trained_on')) if model else 'no model: statistical only'}; "
          f"{len(res.events)} periods in {res.seconds:.1f}s)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='energy_auditor', description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('analyze', help='audit one meter file (csv / xlsx)')
    p.add_argument('file')
    p.add_argument('--out')
    p.add_argument('--model', help='model bundle folder (default: ./model_bundle or $AUDITOR_MODEL_DIR)')
    p.add_argument('--no-model', action='store_true', help='statistical check only')
    p.add_argument('--config', help='JSON file with any setting')
    p.add_argument('--set', action='append', metavar='KEY=VALUE', help='any setting, e.g. --set min_days=14')
    for k in ('detector', 'sensitivity', 'unit', 'holiday_country', 'currency', 'building_name', 'timestamp_col',
              'value_col', 'building_col', 'date_order', 'reading_type'):
        p.add_argument('--' + k.replace('_', '-'), dest=k)
    p.add_argument('--tariff', dest='tariff_per_kwh', type=float, help='price per kWh, to show costs')
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser('demo', help='generate demo data with injected faults and audit it')
    p.add_argument('--out')
    p.add_argument('--model')
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser('selftest', help='quick end-to-end check')
    p.add_argument('--model')
    p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (IngestError, ConfigError, ModelError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
