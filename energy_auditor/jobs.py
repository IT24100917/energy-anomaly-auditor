"""Shared by the Lambda and the upload helper so both compute the same job id for the same upload."""
from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath

UPLOAD_PREFIX = 'uploads/'
RESULT_PREFIX = 'results/'          # must differ from UPLOAD_PREFIX: results written under the trigger prefix would loop forever
SUPPORTED_SUFFIXES = ('.csv', '.csv.gz', '.tsv', '.txt', '.xlsx', '.xlsm')


def job_id(key: str, etag: str) -> str:
    """Deterministic: S3 can deliver the same event twice, and both deliveries must land in the same results folder."""
    name = PurePosixPath(key).name
    stem = re.sub(r'\.(csv\.gz|csv|tsv|txt|xlsx|xlsm)$', '', name, flags=re.I)
    slug = re.sub(r'[^A-Za-z0-9]+', '-', stem).strip('-')[:40] or 'upload'
    digest = hashlib.sha1(f'{key}|{etag.strip(chr(34))}'.encode()).hexdigest()[:8]
    return f'{slug}-{digest}'


def result_prefix(jid: str) -> str:
    return f'{RESULT_PREFIX}{jid}/'
