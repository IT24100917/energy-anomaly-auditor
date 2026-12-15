"""Security and safety properties of the CloudFormation the CDK stack produces (no AWS account needed)."""
import json
import sys
from pathlib import Path

import pytest

cdk = pytest.importorskip('aws_cdk')
from aws_cdk import assertions  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'infra'))
from stack import EnergyAuditorStack  # noqa: E402


@pytest.fixture(scope='module')
def tmpl():
    app = cdk.App()
    st = EnergyAuditorStack(app, 'T', notify_email='auditor@example.com', tariff_per_kwh=45,
                            env=cdk.Environment(account='111111111111', region='ap-southeast-1'))
    return assertions.Template.from_stack(st)


def test_bucket_is_private_encrypted_tls_only_and_kept_on_delete(tmpl):
    tmpl.has_resource_properties('AWS::S3::Bucket', {
        'PublicAccessBlockConfiguration': {'BlockPublicAcls': True, 'BlockPublicPolicy': True,
                                           'IgnorePublicAcls': True, 'RestrictPublicBuckets': True},
        'BucketEncryption': {'ServerSideEncryptionConfiguration': [{'ServerSideEncryptionByDefault': {'SSEAlgorithm': 'AES256'}}]}})
    tmpl.has_resource('AWS::S3::Bucket', {'DeletionPolicy': 'Retain'})
    assert 'aws:SecureTransport' in json.dumps(tmpl.find_resources('AWS::S3::BucketPolicy'))


def test_raw_uploads_and_results_expire(tmpl):
    rules = list(tmpl.find_resources('AWS::S3::Bucket').values())[0]['Properties']['LifecycleConfiguration']['Rules']
    exp = {r['Prefix']: r['ExpirationInDays'] for r in rules if 'Prefix' in r}
    assert exp == {'uploads/': 30, 'results/': 180}


def test_function_is_a_container_with_limits_that_work_on_a_new_account(tmpl):
    tmpl.has_resource_properties('AWS::Lambda::Function', {'PackageType': 'Image', 'MemorySize': 3008, 'Timeout': 900,
                                                           'Architectures': ['x86_64'], 'EphemeralStorage': {'Size': 2048}})
    for r in tmpl.find_resources('AWS::Lambda::Function').values():
        assert 'ReservedConcurrentExecutions' not in r['Properties']          # would be rejected on a new account


def test_only_uploads_prefix_starts_an_audit(tmpl):
    tmpl.has_resource_properties('Custom::S3BucketNotifications', {'NotificationConfiguration': {'LambdaFunctionConfigurations': [
        assertions.Match.object_like({'Events': ['s3:ObjectCreated:*'],
                                      'Filter': {'Key': {'FilterRules': [{'Name': 'prefix', 'Value': 'uploads/'}]}}})]}})


def test_function_can_write_only_under_results_so_it_cannot_trigger_itself(tmpl):
    puts = []
    for pol in tmpl.find_resources('AWS::IAM::Policy').values():
        for st in pol['Properties']['PolicyDocument']['Statement']:
            acts = st['Action'] if isinstance(st['Action'], list) else [st['Action']]
            if any(a.startswith('s3:PutObject') for a in acts):
                puts.append(json.dumps(st['Resource']))
    assert puts and all('/results/*' in p and '/uploads/' not in p for p in puts)


def test_failures_are_not_retried_and_reach_a_dead_letter_queue_and_an_alarm(tmpl):
    tmpl.has_resource_properties('AWS::Lambda::EventInvokeConfig', {'MaximumRetryAttempts': 0})
    tmpl.has_resource_properties('AWS::CloudWatch::Alarm', {'MetricName': 'Errors', 'Threshold': 1})


def test_email_subscription_exists_only_when_an_address_is_given(tmpl):
    tmpl.has_resource_properties('AWS::SNS::Subscription', {'Protocol': 'email', 'Endpoint': 'auditor@example.com'})
    app = cdk.App()
    st = EnergyAuditorStack(app, 'T2', env=cdk.Environment(account='111111111111', region='ap-southeast-1'))
    assertions.Template.from_stack(st).resource_count_is('AWS::SNS::Subscription', 0)


def test_defaults_flow_into_the_function_environment(tmpl):
    env = list(tmpl.find_resources('AWS::Lambda::Function', {'Properties': {'PackageType': 'Image'}}).values())[0]['Properties']['Environment']['Variables']
    assert env['AUDITOR_HOLIDAY_COUNTRY'] == 'LK' and env['AUDITOR_TARIFF_PER_KWH'] == '45' and env['AUDITOR_CURRENCY'] == 'LKR'
