#!/usr/bin/env python3
"""CDK app. Settings are passed with -c, for example:
    cdk deploy -c notify_email=you@company.com -c tariff_per_kwh=45 -c holiday_country=LK
"""
import os

import aws_cdk as cdk

from stack import EnergyAuditorStack

app = cdk.App()


def ctx(name, default=None):
    v = app.node.try_get_context(name)
    return default if v is None or v == '' else v


EnergyAuditorStack(
    app, 'EnergyAuditor',
    notify_email=ctx('notify_email'),
    holiday_country=str(ctx('holiday_country', '')),
    tariff_per_kwh=ctx('tariff_per_kwh'),
    currency=str(ctx('currency', 'LKR')),
    retain_data=str(ctx('retain_data', 'true')).lower() == 'true',
    memory_mb=int(ctx('memory_mb', 3008)),
    upload_days=int(ctx('upload_days', 30)),
    results_days=int(ctx('results_days', 180)),
    max_upload_mb=int(ctx('max_upload_mb', 150)),
    env=cdk.Environment(account=os.getenv('CDK_DEFAULT_ACCOUNT'), region=os.getenv('CDK_DEFAULT_REGION')),
    description='Energy Auditor: upload meter data to S3, get an audit (normal pattern, abnormal periods, likely causes).',
)
app.synth()
