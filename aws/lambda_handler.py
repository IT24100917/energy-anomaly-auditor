"""AWS Lambda entry point: a file lands in s3://<bucket>/uploads/...  ->  an audit appears in s3://<bucket>/results/<job>/.

Per-upload settings can be attached to the file as S3 object metadata (see README), e.g.
    aws s3 cp meter.csv s3://BUCKET/uploads/ --metadata holiday-country=LK,tariff-per-kwh=45,unit=kwh
Defaults come from Lambda environment variables named AUDITOR_<SETTING> (set by the CDK stack).
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import traceback
import urllib.parse
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from energy_auditor.audit import run_audit
from energy_auditor.config import AuditConfig, ConfigError
from energy_auditor.ingest import IngestError
from energy_auditor.jobs import RESULT_PREFIX, SUPPORTED_SUFFIXES, UPLOAD_PREFIX, job_id, result_prefix
from energy_auditor.model import ModelBundle, ModelError
from energy_auditor.report import write_outputs

log = logging.getLogger()
log.setLevel(logging.INFO)

MAX_BYTES = int(os.environ.get('MAX_UPLOAD_MB', '150')) * 1024 * 1024
TOPIC_ARN = os.environ.get('TOPIC_ARN', '')
MODEL_DIR = os.environ.get('AUDITOR_MODEL_DIR', '/var/task/model_bundle')
MODEL_S3_URI = os.environ.get('MODEL_S3_URI', '')        # optional: s3://bucket/prefix/ holding model.txt + meta.json
CONTENT_TYPES = {'.html': 'text/html; charset=utf-8', '.json': 'application/json', '.csv': 'text/csv; charset=utf-8',
                 '.gz': 'application/gzip'}

_s3 = None
_sns = None
_model = None
_model_loaded = False


def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client('s3')
    return _s3


def sns():
    global _sns
    if _sns is None:
        _sns = boto3.client('sns')
    return _sns


def get_model():
    """Loaded once per container (cold start), reused by later invocations."""
    global _model, _model_loaded
    if _model_loaded:
        return _model
    path = Path(MODEL_DIR)
    if MODEL_S3_URI:
        bucket, _, prefix = MODEL_S3_URI.removeprefix('s3://').partition('/')
        path = Path('/tmp/model_bundle')
        path.mkdir(parents=True, exist_ok=True)
        for name in ('model.txt', 'meta.json'):
            s3().download_file(bucket, prefix.rstrip('/') + '/' + name, str(path / name))
    _model = ModelBundle.load(path) if (path / 'model.txt').exists() else None
    _model_loaded = True
    log.info('model loaded: %s', _model.meta.get('trained_on') if _model else 'none (statistical only)')
    return _model


def env_defaults() -> dict:
    return {k[len('AUDITOR_'):].lower(): v for k, v in os.environ.items()
            if k.startswith('AUDITOR_') and k != 'AUDITOR_MODEL_DIR' and v != ''}


def put_status(bucket: str, prefix: str, **fields) -> None:
    body = json.dumps({'updated': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **fields}, indent=2, default=str)
    s3().put_object(Bucket=bucket, Key=prefix + 'status.json', Body=body.encode(), ContentType='application/json')


def notify(subject: str, message: str) -> None:
    if not TOPIC_ARN:
        return
    try:
        sns().publish(TopicArn=TOPIC_ARN, Subject=subject[:100], Message=message)
    except Exception:  # noqa: BLE001  a failed email must not fail the audit
        log.exception('could not publish notification')


def console_url(bucket: str, key: str) -> str:
    region = os.environ.get('AWS_REGION', 'us-east-1')
    return f'https://s3.console.aws.amazon.com/s3/object/{bucket}?region={region}&prefix={urllib.parse.quote(key)}'


def already_done(bucket: str, prefix: str) -> bool:
    try:
        obj = s3().get_object(Bucket=bucket, Key=prefix + 'status.json')
        return json.loads(obj['Body'].read()).get('status') == 'DONE'
    except ClientError:
        return False
    except Exception:  # noqa: BLE001
        return False


def process(bucket: str, key: str, size: int, etag: str, request_id: str = '') -> dict:
    if not key.startswith(UPLOAD_PREFIX) or key.endswith('/'):
        return {'key': key, 'status': 'IGNORED', 'reason': f'not under {UPLOAD_PREFIX}'}
    jid = job_id(key, etag)
    prefix = result_prefix(jid)
    if already_done(bucket, prefix):
        log.info('duplicate event for %s, already done', key)
        return {'key': key, 'job': jid, 'status': 'SKIPPED', 'reason': 'already processed'}
    t0 = time.time()
    base = {'job_id': jid, 'source_key': key, 'request_id': request_id}
    put_status(bucket, prefix, status='RUNNING', started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **base)
    fname = Path(key).name
    try:
        if not key.lower().endswith(SUPPORTED_SUFFIXES):
            raise IngestError(f'Unsupported file type. Upload one of: {", ".join(SUPPORTED_SUFFIXES)}.')
        if size and size > MAX_BYTES:
            raise IngestError(f'The file is {size / 1e6:.0f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB. Split it by period or building.')
        head = s3().head_object(Bucket=bucket, Key=key)
        cfg = AuditConfig.from_mapping({**env_defaults(), **{k: v for k, v in head.get('Metadata', {}).items()}})
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            src = Path(tmp) / 'input'
            s3().download_file(bucket, key, str(src))
            res = run_audit(src.read_bytes(), fname, cfg, get_model())
            out_dir = Path(tmp) / 'out'
            files = write_outputs(res, out_dir, fname)
            for name in sorted(p.name for p in out_dir.iterdir()):
                ext = Path(name).suffix.lower()
                s3().upload_file(str(out_dir / name), bucket, prefix + name,
                                 ExtraArgs={'ContentType': CONTENT_TYPES.get(ext, 'application/octet-stream')})
        s = res.summary
        headline = {k: s[k] for k in ('buildings', 'events', 'low_confidence_events', 'avoidable_kwh', 'avoidable_pct', 'total_kwh')}
        headline['high_severity'] = s['by_severity']['high']
        put_status(bucket, prefix, status='DONE', seconds=round(time.time() - t0, 1), files=sorted(files.values()),
                   report=prefix + 'report.html', headline=headline, warnings=list(dict.fromkeys(res.warnings))[:10], **base)
        notify(f'Energy audit finished: {fname}',
               f"{fname}: {s['buildings']} building(s), {s['events']} abnormal period(s) ({s['by_severity']['high']} high severity), "
               f"about {s['avoidable_kwh']:,.0f} kWh above normal in possible-waste periods ({s['avoidable_pct']:.1f}%).\n"
               + ('\n'.join(f'WARNING: {w}' for w in list(dict.fromkeys(res.warnings))[:5]) + '\n' if res.warnings else '')
               + f"\nReport: {console_url(bucket, prefix + 'report.html')}\nAll files: s3://{bucket}/{prefix}")
        log.info('done %s in %.1fs: %s', key, time.time() - t0, headline)
        return {'key': key, 'job': jid, 'status': 'DONE', **headline}
    except (IngestError, ConfigError, ModelError) as e:         # the person can fix these: say what is wrong, do not retry
        log.warning('rejected %s: %s', key, e)
        put_status(bucket, prefix, status='FAILED', message=str(e), **base)
        notify(f'Energy audit could not run: {fname}', f'{fname} was not analysed.\nReason: {e}\n\nFix the file and upload it again.')
        return {'key': key, 'job': jid, 'status': 'FAILED', 'message': str(e)}
    except Exception as e:  # noqa: BLE001  unexpected: record, tell the owner, and re-raise so the error alarm and dead-letter queue see it
        log.error('unexpected failure for %s\n%s', key, traceback.format_exc())
        put_status(bucket, prefix, status='FAILED', message=f'Unexpected error ({type(e).__name__}). The operator has been notified '
                   f'(request {request_id}).', **base)
        notify(f'Energy audit FAILED unexpectedly: {fname}', f'Request {request_id}: {type(e).__name__}. See the CloudWatch log of the function.')
        raise


def handler(event, context):
    rid = getattr(context, 'aws_request_id', '')
    out = []
    for rec in event.get('Records', []):
        if rec.get('eventSource') != 'aws:s3':
            continue
        o = rec['s3']['object']
        out.append(process(rec['s3']['bucket']['name'], urllib.parse.unquote_plus(o['key']), int(o.get('size', 0)),
                           o.get('eTag', ''), rid))
    return {'processed': out}
