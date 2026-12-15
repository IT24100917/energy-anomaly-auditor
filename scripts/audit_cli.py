"""Upload a meter file to your deployed Energy Auditor, wait for the audit, download the results.

    python scripts/audit_cli.py my_meter.csv --bucket energyauditor-data-abc123 --open
    python scripts/audit_cli.py my_meter.xlsx --bucket BUCKET --holiday-country LK --tariff 45 --unit kwh

The bucket name is printed at the end of `cdk deploy` (output "DataBucketName"). Uses your normal AWS credentials
(`aws configure` / AWS_PROFILE). The same thing can be done by dropping the file into s3://BUCKET/uploads/ in the console.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boto3  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402

from energy_auditor.jobs import UPLOAD_PREFIX, job_id, result_prefix  # noqa: E402

META_FLAGS = {'unit': 'unit', 'holiday_country': 'holiday-country', 'tariff': 'tariff-per-kwh', 'currency': 'currency',
              'detector': 'detector', 'sensitivity': 'sensitivity', 'building_name': 'building-name',
              'date_order': 'date-order', 'reading_type': 'reading-type', 'timestamp_col': 'timestamp-col',
              'value_col': 'value-col', 'building_col': 'building-col'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('--bucket', required=True)
    ap.add_argument('--out', help='where to save the results (default reports_audit/<file>, which your .gitignore already excludes)')
    ap.add_argument('--open', action='store_true', help='open report.html when finished')
    ap.add_argument('--timeout-min', type=int, default=20)
    ap.add_argument('--profile')
    ap.add_argument('--region')
    for k in META_FLAGS:
        ap.add_argument('--' + k.replace('_', '-'), dest=k)
    a = ap.parse_args(argv)

    src = Path(a.file)
    if not src.is_file():
        print(f'File not found: {src}', file=sys.stderr)
        return 2
    session = boto3.Session(profile_name=a.profile, region_name=a.region)
    s3 = session.client('s3')
    meta = {META_FLAGS[k]: str(getattr(a, k)) for k in META_FLAGS if getattr(a, k) is not None}
    key = f'{UPLOAD_PREFIX}{datetime.now():%Y%m%d-%H%M%S}/{src.name}'
    print(f'Uploading {src.name} ({src.stat().st_size / 1e6:.1f} MB) to s3://{a.bucket}/{key}')
    s3.upload_file(str(src), a.bucket, key, ExtraArgs={'Metadata': meta} if meta else None)
    etag = s3.head_object(Bucket=a.bucket, Key=key)['ETag']
    jid = job_id(key, etag)
    prefix = result_prefix(jid)
    print(f'Job {jid}. Waiting for the audit (usually under a minute) ...')

    deadline = time.time() + a.timeout_min * 60
    status, last = {}, ''
    while time.time() < deadline:
        try:
            status = json.loads(s3.get_object(Bucket=a.bucket, Key=prefix + 'status.json')['Body'].read())
        except ClientError:
            status = {}
        cur = status.get('status', 'WAITING')
        if cur != last:
            print(f'  {cur}')
            last = cur
        if cur in ('DONE', 'FAILED'):
            break
        time.sleep(3)
    else:
        print(f'Gave up after {a.timeout_min} minutes. Check the function log in CloudWatch.', file=sys.stderr)
        return 3
    if status['status'] == 'FAILED':
        print(f"\nThe audit could not run: {status.get('message')}", file=sys.stderr)
        return 1

    out = Path(a.out or f'reports_audit/{src.stem}')
    out.mkdir(parents=True, exist_ok=True)
    for name in status['files']:
        s3.download_file(a.bucket, prefix + name, str(out / name))
    h = status['headline']
    print(f"\n{h['buildings']} building(s), {h['events']} abnormal period(s) ({h['high_severity']} high), "
          f"~{h['avoidable_kwh']:,.0f} kWh above normal in possible-waste periods ({h['avoidable_pct']:.1f}%).")
    for w in status.get('warnings', []):
        print('  WARNING:', w)
    print(f"Saved to {out}/  ->  {out / 'report.html'}")
    if a.open:
        webbrowser.open((out / 'report.html').resolve().as_uri())
    return 0


if __name__ == '__main__':
    sys.exit(main())
