"""The Lambda handler and the upload helper, run against moto (a faithful in-memory S3 / SNS / SQS)."""
import importlib
import json
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

ROOT = Path(__file__).resolve().parents[1]
REGION = 'ap-southeast-1'
BUCKET = 'energy-auditor-test-data'


@pytest.fixture
def aws(monkeypatch, portfolio):
    for k, v in {'AWS_ACCESS_KEY_ID': 'testing', 'AWS_SECRET_ACCESS_KEY': 'testing', 'AWS_SESSION_TOKEN': 'testing',
                 'AWS_DEFAULT_REGION': REGION, 'AWS_REGION': REGION}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv('AUDITOR_MODEL_DIR', str(ROOT / 'model_bundle'))
    monkeypatch.setenv('AUDITOR_HOLIDAY_COUNTRY', 'LK')
    with mock_aws():
        s3 = boto3.client('s3', region_name=REGION)
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={'LocationConstraint': REGION})
        sns, sqs = boto3.client('sns', region_name=REGION), boto3.client('sqs', region_name=REGION)
        topic = sns.create_topic(Name='notify')['TopicArn']
        q = sqs.create_queue(QueueName='inbox')['QueueUrl']
        sns.subscribe(TopicArn=topic, Protocol='sqs', Endpoint=sqs.get_queue_attributes(QueueUrl=q, AttributeNames=['QueueArn'])['Attributes']['QueueArn'])
        monkeypatch.setenv('TOPIC_ARN', topic)
        sys.modules.pop('aws.lambda_handler', None)
        mod = importlib.import_module('aws.lambda_handler')
        mod = importlib.reload(mod)
        mod._s3 = mod._sns = None
        mod._model, mod._model_loaded = None, False
        yield {'mod': mod, 's3': s3, 'sqs': sqs, 'queue': q, 'df': portfolio[0]}


def event_for(s3, key, size=None):
    h = s3.head_object(Bucket=BUCKET, Key=key)
    return {'Records': [{'eventSource': 'aws:s3', 's3': {'bucket': {'name': BUCKET},
            'object': {'key': urllib.parse.quote_plus(key), 'size': size if size is not None else h['ContentLength'], 'eTag': h['ETag']}}}]}


def put(s3, key, body, **meta):
    s3.put_object(Bucket=BUCKET, Key=key, Body=body, Metadata=meta)
    return key


def status(s3, job):
    return json.loads(s3.get_object(Bucket=BUCKET, Key=f'results/{job}/status.json')['Body'].read())


def messages(a):
    out = []
    for m in a['sqs'].receive_message(QueueUrl=a['queue'], MaxNumberOfMessages=10).get('Messages', []):
        out.append(json.loads(m['Body']))
    return out


def test_upload_produces_a_complete_audit_and_an_email(aws):
    key = put(aws['s3'], 'uploads/2026/portfolio.csv', aws['df'].to_csv(index=False).encode(), **{'tariff-per-kwh': '45', 'currency': 'LKR'})
    out = aws['mod'].handler(event_for(aws['s3'], key), None)['processed'][0]
    assert out['status'] == 'DONE' and out['buildings'] == 4 and out['events'] >= 12
    job = out['job']
    keys = {o['Key'].split('/')[-1] for o in aws['s3'].list_objects_v2(Bucket=BUCKET, Prefix=f'results/{job}/')['Contents']}
    assert keys == {'status.json', 'report.html', 'events.csv', 'hourly.csv.gz', 'normal_pattern.csv', 'summary.json'}
    st = status(aws['s3'], job)
    assert st['status'] == 'DONE' and st['report'] == f'results/{job}/report.html' and st['headline']['events'] == out['events']
    assert aws['s3'].head_object(Bucket=BUCKET, Key=f'results/{job}/report.html')['ContentType'].startswith('text/html')
    summary = json.loads(aws['s3'].get_object(Bucket=BUCKET, Key=f'results/{job}/summary.json')['Body'].read())
    assert summary['config']['tariff_per_kwh'] == 45.0 and summary['config']['holiday_country'] == 'LK'   # metadata + env default
    msg = messages(aws)
    assert len(msg) == 1 and 'Energy audit finished' in msg[0]['Subject'] and f'results/{job}/report.html' in msg[0]['Message']
    assert 'DEMO MODEL' in msg[0]['Message']


def test_a_bad_file_gets_a_readable_message_and_does_not_crash_the_function(aws):
    key = put(aws['s3'], 'uploads/x/broken.csv', b'foo,bar\n1,2\n3,4\n')
    out = aws['mod'].handler(event_for(aws['s3'], key), None)['processed'][0]       # must return, not raise
    assert out['status'] == 'FAILED' and 'date/time column' in out['message']
    assert status(aws['s3'], out['job'])['status'] == 'FAILED'
    assert 'could not run' in messages(aws)[0]['Subject']


def test_duplicate_s3_events_do_not_process_twice(aws):
    key = put(aws['s3'], 'uploads/x/p.csv', aws['df'].to_csv(index=False).encode())
    ev = event_for(aws['s3'], key)
    first = aws['mod'].handler(ev, None)['processed'][0]
    second = aws['mod'].handler(ev, None)['processed'][0]
    assert first['status'] == 'DONE' and second['status'] == 'SKIPPED' and first['job'] == second['job']
    assert len(messages(aws)) == 1                                                  # one email, not two


def test_results_written_by_the_function_can_never_retrigger_it(aws):
    put(aws['s3'], 'results/abc/report.html', b'<html></html>')
    out = aws['mod'].handler(event_for(aws['s3'], 'results/abc/report.html'), None)['processed'][0]
    assert out['status'] == 'IGNORED'
    assert 'Contents' not in aws['s3'].list_objects_v2(Bucket=BUCKET, Prefix='results/abc/status')


def test_unsupported_type_and_oversize_are_rejected_clearly(aws):
    key = put(aws['s3'], 'uploads/x/photo.png', b'\x89PNG....')
    assert 'Unsupported file type' in aws['mod'].handler(event_for(aws['s3'], key), None)['processed'][0]['message']
    key = put(aws['s3'], 'uploads/x/huge.csv', b'timestamp,kwh\n')
    big = aws['mod'].handler(event_for(aws['s3'], key, size=10 ** 9), None)['processed'][0]
    assert big['status'] == 'FAILED' and 'limit' in big['message']


def test_keys_with_spaces_and_unicode_are_handled(aws):
    key = put(aws['s3'], 'uploads/my folder/Colombo HQ (2025) \u00e9.csv', aws['df'][aws['df'].building_id == 'HQ Office'].drop(columns='building_id').to_csv(index=False).encode())
    out = aws['mod'].handler(event_for(aws['s3'], key), None)['processed'][0]
    assert out['status'] == 'DONE' and out['buildings'] == 1


def test_unexpected_errors_are_recorded_without_leaking_details_then_raised(aws, monkeypatch):
    key = put(aws['s3'], 'uploads/x/p.csv', aws['df'].to_csv(index=False).encode())
    monkeypatch.setattr(aws['mod'], 'run_audit', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('secret internal detail')))
    with pytest.raises(RuntimeError):                                               # re-raised so the alarm / dead-letter queue see it
        aws['mod'].handler(event_for(aws['s3'], key), None)
    job = next(o['Key'].split('/')[1] for o in aws['s3'].list_objects_v2(Bucket=BUCKET, Prefix='results/')['Contents'])
    st = status(aws['s3'], job)
    assert st['status'] == 'FAILED' and 'secret internal detail' not in json.dumps(st)


def test_upload_helper_end_to_end(aws, tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import audit_cli
    src = tmp_path / 'meter.csv'
    src.write_bytes(aws['df'][aws['df'].building_id == 'HQ Office'].drop(columns='building_id').to_csv(index=False).encode())

    def fake_trigger():                                    # moto does not run S3 -> Lambda notifications, so do it by hand
        for _ in range(100):
            objs = aws['s3'].list_objects_v2(Bucket=BUCKET, Prefix='uploads/').get('Contents', [])
            if objs:
                aws['mod'].handler(event_for(aws['s3'], objs[0]['Key']), None)
                return
            time.sleep(0.1)

    t = threading.Thread(target=fake_trigger)
    t.start()
    real_sleep = time.sleep
    monkeypatch.setattr(audit_cli.time, 'sleep', lambda s: real_sleep(0.2))        # poll faster than every 3 s
    rc = audit_cli.main([str(src), '--bucket', BUCKET, '--out', str(tmp_path / 'got'), '--region', REGION, '--tariff', '45'])
    t.join()
    assert rc == 0 and (tmp_path / 'got' / 'report.html').stat().st_size > 50_000
    assert json.loads((tmp_path / 'got' / 'summary.json').read_text())['config']['tariff_per_kwh'] == 45.0
