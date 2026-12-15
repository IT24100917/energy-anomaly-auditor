"""Everything the Energy Auditor needs on AWS. No servers, no VPC, no public endpoints:

    you / a script --> s3://<bucket>/uploads/...  --(S3 event)-->  Lambda (container: engine + model)
                                                                       |--> s3://<bucket>/results/<job>/ (report.html, csv, json)
                                                                       |--> SNS email "audit finished" (optional)
                                                                       '--> on failure: status.json says why, alarm + dead-letter queue
"""
from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Size, Stack, Tags
from aws_cdk import aws_cloudwatch as cw
from aws_cdk import aws_cloudwatch_actions as cw_actions
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_lambda_destinations as destinations
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_notifications as s3n
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subs
from aws_cdk import aws_sqs as sqs
from constructs import Construct

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXCLUDES = ['infra', 'cdk.out', '.git', '.venv', 'venv', 'tests', 'docs', 'notebooks', 'reports', 'data', '*.zip',
                  '*.docx', '**/__pycache__', '.pytest_cache', 'reports_*']


class EnergyAuditorStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, notify_email=None, holiday_country='LK', tariff_per_kwh=None,
                 currency='LKR', retain_data=True, memory_mb=3008, upload_days=30, results_days=180, max_upload_mb=150,
                 **kwargs):
        super().__init__(scope, construct_id, **kwargs)
        keep = RemovalPolicy.RETAIN if retain_data else RemovalPolicy.DESTROY

        # ---------------------------------------------------------------- storage (private, encrypted, TLS only)
        bucket = s3.Bucket(
            self, 'Data',
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            object_ownership=s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
            removal_policy=keep,
            auto_delete_objects=not retain_data,
            lifecycle_rules=[
                s3.LifecycleRule(id='expire-uploads', prefix='uploads/', expiration=Duration.days(upload_days)),
                s3.LifecycleRule(id='expire-results', prefix='results/', expiration=Duration.days(results_days)),
                s3.LifecycleRule(id='abort-partial-uploads', abort_incomplete_multipart_upload_after=Duration.days(7)),
            ],
        )

        # ---------------------------------------------------------------- notifications and failure handling
        topic = sns.Topic(self, 'Notify', display_name='Energy Auditor', enforce_ssl=True)
        if notify_email:
            topic.add_subscription(subs.EmailSubscription(str(notify_email)))
        dead_letters = sqs.Queue(self, 'FailedEvents', retention_period=Duration.days(14), enforce_ssl=True,
                                 encryption=sqs.QueueEncryption.SQS_MANAGED)

        # ---------------------------------------------------------------- the analyser
        env = {'TOPIC_ARN': topic.topic_arn, 'MAX_UPLOAD_MB': str(max_upload_mb), 'AUDITOR_HOLIDAY_COUNTRY': str(holiday_country or ''),
               'AUDITOR_CURRENCY': str(currency)}
        if tariff_per_kwh is not None:
            env['AUDITOR_TARIFF_PER_KWH'] = str(tariff_per_kwh)
        fn = _lambda.DockerImageFunction(
            self, 'Analyzer',
            code=_lambda.DockerImageCode.from_image_asset(str(PROJECT_ROOT), file='Dockerfile',
                                                          platform=ecr_assets.Platform.LINUX_AMD64, exclude=IMAGE_EXCLUDES),
            architecture=_lambda.Architecture.X86_64,
            memory_size=memory_mb,                    # 3008 MB works on a brand-new AWS account (new accounts start with a lower cap)
            timeout=Duration.minutes(15),
            ephemeral_storage_size=Size.gibibytes(2),
            environment=env,
            log_group=logs.LogGroup(self, 'AnalyzerLogs', retention=logs.RetentionDays.ONE_MONTH, removal_policy=RemovalPolicy.DESTROY),
            retry_attempts=0,                         # a bad file would fail the same way again; failures are reported, not retried
            on_failure=destinations.SqsDestination(dead_letters),
            description='Energy Auditor: normal pattern, abnormal periods and likely causes for one uploaded meter file',
        )
        bucket.grant_read(fn, 'uploads/*')
        bucket.grant_read(fn, 'results/*')            # to recognise a duplicate event
        bucket.grant_put(fn, 'results/*')             # results can only be written to results/, never back into uploads/
        topic.grant_publish(fn)

        # an upload under uploads/ starts an audit. The function writes only under results/, so it cannot trigger itself.
        bucket.add_event_notification(s3.EventType.OBJECT_CREATED, s3n.LambdaDestination(fn),
                                      s3.NotificationKeyFilter(prefix='uploads/'))

        alarm = cw.Alarm(self, 'AnalyzerErrors', metric=fn.metric_errors(period=Duration.minutes(5)), threshold=1,
                         evaluation_periods=1, treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
                         alarm_description='The Energy Auditor function failed unexpectedly (not just a bad file).')
        alarm.add_alarm_action(cw_actions.SnsAction(topic))

        Tags.of(self).add('app', 'energy-auditor')

        CfnOutput(self, 'DataBucketName', value=bucket.bucket_name, description='Upload meter files to uploads/ in this bucket')
        CfnOutput(self, 'UploadCommand', value=f's3://{bucket.bucket_name}/uploads/', description='aws s3 cp <file> <this>')
        CfnOutput(self, 'FunctionName', value=fn.function_name)
        CfnOutput(self, 'DeadLetterQueue', value=dead_letters.queue_name, description='Events the function could not handle')
