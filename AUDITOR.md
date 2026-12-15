# Energy Auditor: from your LEAD project to a deployable AWS application

Upload a meter file. Get back an audit that answers three questions, in this order:

1. **What is normal for this building?** (its typical week, base load, peak, operating hours, how the level drifts)
2. **When was it abnormal?** (periods with a start and an end, not isolated hours)
3. **Why might it have happened?** (what the pattern looks like, the usual causes, what to inspect, and why the model flagged it)

Your research code is unchanged. `src/features.py` is still the single source of truth for features, so training and serving cannot drift apart. Everything new lives in `energy_auditor/` (engine), `aws/` and `infra/` (deployment), `scripts/` (training export, upload helper).

---

## 1. Read this first: what is proven and what is not

Your own results shape the design, so they are stated plainly.

| Your finding | What it means for this tool |
|---|---|
| Shuffling `one_flag` (reading exactly 1) costs 0.47 PR-AUC and `flat_run` 0.19 (`feature_importance.csv`); 45.7% of LEAD anomalies are `reading == 1` and you flag it as probably a dataset artefact | The LightGBM model mostly recognises **data-quality patterns**, not ordinary energy waste. So the building's **own normal pattern** (step 1) is a first-class detector here, not just a decoration. The default detector is `hybrid`: an hour is flagged if the model says so **or** it is far outside the building's normal range. |
| Building 293 (PR-AUC 0.068): a late-year shift to a much lower operating level; the model may confuse the new low regime with normal behaviour | The tool learns the normal level **per regime**. A lasting change is detected, reported as a regime change, and later hours are judged against the new normal. Whether this rescues buildings like 293 on real data is untested. (On my synthetic step-change building the *demo model* did the opposite and flagged the whole new regime, so model-only alerts that the normal pattern does not support are kept out of the findings and listed separately as low-confidence.) |
| Building 801 (17.6-20.9% of its year flagged, 1,661 false alarms) from recurring flat / low-variance intervals | A "stuck reading" finding is downgraded to low confidence when repeated readings are common for that meter (5% of hours or more). |
| LEAD is not SLT-MOBITEL data | **Run a pilot before trusting any number** (section 8). |

**The model bundled in this zip is a DEMO trained on synthetic data.** Every report made with it carries a red banner saying so. Section 3 replaces it with the real LEAD model.

### What I verified, and what I could not

Verified by automated tests (64 passing, `pytest tests`):
- The engine finds injected faults in synthetic buildings and names them correctly (table below).
- Ingestion handles day-first dates, 15-minute data, Excel, one-column-per-meter files, cumulative registers, units, duplicates, and gives readable errors.
- Hostile text in a CSV cannot inject HTML into the report.
- The Lambda handler, run against a simulated S3/SNS: success, bad file, duplicate events, unsupported/oversized files, unicode names, unexpected errors, and "cannot re-trigger itself".
- The CloudFormation template (synthesised, `cfn-lint` clean, security properties asserted).
- The engine runs in a clean environment containing only the Lambda's dependencies, laid out exactly as in the container.
- Every pinned dependency resolves to a **binary wheel for the Lambda's platform** (Amazon Linux 2023, glibc 2.34, Python 3.12, x86_64), so the image needs no compiler.

**Not verified** (I have no AWS account and no Docker in my environment):
- The Docker image build and an actual `cdk deploy` (the least certain line is the `libgomp` install, which LightGBM needs on the minimal base image; the Dockerfile tries both `dnf` and `microdnf`). The Dockerfile runs `python -m energy_auditor selftest` at build time, so a broken image fails **on your machine during the build** with a clear error, not silently in the cloud.
- A real S3 upload triggering a real Lambda; real email delivery.
- Accuracy on real buildings. Results on synthetic buildings (13 injected faults + 2 clean buildings per run, 5 random seeds):

| Noise (× the base level) | Faults found | Right pattern named | Unrelated false findings per run |
|---|---|---|---|
| 1× | 100% | 100% | 0.4 |
| 2× | 100% | 98% | 0.8 |
| 3× | 94% | 97% | 0.4 |

These faults have clean signatures by construction. Real buildings are messier. Treat the table as a regression guard, not a promise. `python scripts/evaluate_synthetic.py` reproduces it.

---

## 2. Try it locally in 2 minutes

```powershell
# Windows PowerShell, from the project folder (use a path WITHOUT spaces, e.g. C:\dev\energy-anomaly: Docker and CDK dislike spaces)
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m energy_auditor demo            # builds 4 demo buildings with hidden faults, audits them, tells you where the answer key is
python -m energy_auditor analyze my_meter.csv --holiday-country LK --tariff 45
```
(Linux/macOS: `source .venv/bin/activate`.) Open `report.html` in the output folder. `reports_audit/demo/demo_truth.json` is the answer key for the demo. Outputs go to `reports_audit/`, which your `.gitignore` already excludes (audit results derived from SLT data should not be committed).

Accepted files: `.csv`, `.csv.gz`, `.xlsx` with a timestamp column and an energy column (any reasonable names), optionally a building/meter column, or one column per meter. Hourly or finer (15/30-minute data is summed to hours). Day-first dates (`03/04/2026`) are understood. **At least 28 days are required; 6-12 months is what makes the normal pattern trustworthy.**

---

## 3. Train the real model (replaces the demo)

```powershell
python scripts/train_export.py --data data/raw --out model_bundle     # about 10 minutes on LEAD
```
It wraps your own `prepare_hourly -> featurize -> train_main` (no extra Kaggle columns, centred window, because an upload only has timestamp and reading), adds `strict` / `sensitive` thresholds from cross-validation, refits on all 200 labelled buildings, writes `model.txt` + `meta.json`, and **checks that the exported file reproduces the trained model** (it must print a difference of about `0`). It does not touch your 40 held-out buildings, so your report's "times the held-out set was used" stays true. Add `--note "held-out PR-AUC 0.827"` to record your report's number in the bundle.

The bundle is plain text + JSON (no pickle): it cannot run code when loaded, and a SHA-256 check refuses a model that does not match its metadata.

---

## 4. Deploy to AWS

Needs: an AWS account where you may create IAM roles and Lambda (CDK creates them, so ask your cloud team if unsure), AWS CLI configured (`aws configure` or SSO), Node.js (current LTS), Docker Desktop (Linux containers), and Python 3.11 or newer (3.12 matches the Lambda image; the pinned pandas 3.x needs 3.11+).

```powershell
npm install -g aws-cdk
cd infra
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:CDK_DEFAULT_REGION = "ap-southeast-1"        # nearest regions to Sri Lanka: ap-south-1 (Mumbai), ap-southeast-1 (Singapore)
cdk bootstrap                                      # once per account and region
cdk deploy -c notify_email=you@company.com -c holiday_country=LK -c tariff_per_kwh=45 -c currency=LKR
```
Confirm the subscription email AWS sends. The deploy prints `DataBucketName`. The first deploy builds the image (several minutes). Settings you can pass with `-c`: `notify_email`, `holiday_country`, `tariff_per_kwh`, `currency`, `memory_mb` (default 3008), `max_upload_mb` (150), `upload_days` (30), `results_days` (180), `retain_data` (`true`; use `false` only for throw-away trials).

**Before real SLT-MOBITEL data goes anywhere near AWS: get written approval** (your README already says this for Kaggle/Colab/GitHub; the same applies here), and check data-residency rules for the region you choose.

### What gets created (and nothing else: no servers, no VPC, no public endpoint)
- **S3 bucket** (private, all public access blocked, encrypted, TLS only). `uploads/` expires after 30 days, `results/` after 180.
- **Lambda function** (container: engine + model; 3008 MB, 15 min). Triggered only by new objects under `uploads/`. It can write **only** under `results/`, so it cannot trigger itself in a loop. Retries are off (a bad file would fail again); failures are written to `status.json` and a dead-letter queue.
- **SNS topic** with an optional email subscription ("audit finished" with a console link, or "could not run" with the reason), plus a CloudWatch alarm on unexpected function errors.

```
 you / audit_cli.py --> s3://BUCKET/uploads/  --(S3 event)--> Lambda --> s3://BUCKET/results/<job>/{report.html, events.csv, ...}
                                                                |--> SNS email
                                                                '--> status.json + alarm + dead-letter queue on failure
```

---

## 5. Using it

```powershell
# one command: upload, wait, download, open the report
python scripts/audit_cli.py my_meter.csv --bucket YOUR-BUCKET --holiday-country LK --open

# or just drop the file in the console / use the CLI
aws s3 cp my_meter.csv s3://YOUR-BUCKET/uploads/ --metadata holiday-country=LK,tariff-per-kwh=45
```
Results appear in `s3://YOUR-BUCKET/results/<file>-<id>/`:

| File | What it is |
|---|---|
| `report.html` | The audit: summary, normal pattern, timeline, one card per finding (what the data shows, usual causes, what to check, why the model flagged it). One self-contained file: open, print or email it. |
| `events.csv` | Every abnormal period (also the low-confidence alerts): start, end, duration, pattern, severity, confidence, kWh difference, cost, evidence, checklist. |
| `hourly.csv.gz` | Every hour: reading, expected, normal range, z-score, model score, flags. |
| `normal_pattern.csv` | The typical week (168 hours) with its normal range, per building. |
| `summary.json`, `status.json` | Machine-readable summary; job state (`RUNNING` / `DONE` / `FAILED` + reason). |

Per-upload settings go on the file as S3 object metadata (names with hyphens): `unit` (kwh, wh, mwh, kw, w, mw), `holiday-country`, `tariff-per-kwh`, `currency`, `detector` (hybrid, model, statistical), `sensitivity` (strict, balanced, sensitive), `building-name`, `date-order` (dmy, mdy), `reading-type` (interval, cumulative), `timestamp-col`, `value-col`, `building-col`, and any other `AuditConfig` field. Defaults come from the stack's `-c` settings.

---

## 6. How to read the result

- **Findings** are periods the building's own normal pattern supports (confidence high or medium). **Low-confidence alerts** are model-only flags the normal pattern does not support. They are listed separately and never counted in totals.
- **Patterns and groups.** *Possible avoidable consumption*: after-hours load, sustained high load, short high period. *Equipment/operations*: spike, schedule shift, reduced load, erratic. *Metering/data*: power loss or dropout, stuck reading. *Probably expected*: closure or holiday. Only the first group counts as "kWh above normal in possible-waste periods".
- **Every cause is a hypothesis.** One meter shows what and when; the checklist says where to look. Weather and occupancy are not used, so a hot spell can look like a sustained rise.
- **Holidays:** if a calendar is set, each building decides from its own data whether holidays behave like Sundays (a 24/7 telecom site usually does not close). Years outside the calendar's coverage (for Sri Lanka, after 2026) produce a warning.
- **Regime changes** (the normal level moves by roughly a quarter or more and stays there for at least two weeks) are reported under "The normal pattern", not as anomalies. Shorter changes are treated as faults.

---

## 7. Cost and limits

Compute is effectively free at this scale. Measured here: one building-year ≈ 1 s and 250 MB; 50 buildings ≈ 20 s and 470 MB (linear beyond that, so a 200-building LEAD-sized file is about 80 s). At 3 GB that is a few tens of GB-seconds per audit; Lambda's monthly free tier (400,000 GB-seconds, 1 million requests) covers thousands. What you will actually pay for is the container image in ECR and S3 storage: cents per month. AWS pricing and free-tier terms change; check the pricing pages for your region.

Limits: 15 minutes per file; 150 MB per file by default (`max_upload_mb`); a new AWS account may have a lower Lambda memory cap until AWS raises it automatically (the default 3008 MB works on new accounts). 6 million rows maximum per file.

---

## 8. Pilot before you rely on it (the decision gate)

1. Get approval; take **one site with a year of hourly data** and an engineer who knows its history.
2. Ask the engineer to list 10-20 real events (outages, equipment faults, schedule changes, known waste) **without seeing the report**.
3. Run the audit. Count: how many known events were found, how many findings are real, how many are noise. Compare `--detector hybrid`, `model`, `statistical` and `--sensitivity strict|balanced|sensitive`.
4. Decide thresholds from that, not from LEAD. Telecom exchanges are flat, always-on loads: expect most value from base-load rise, dropouts, stuck readings and schedule/outage patterns, and little from "after-hours".

If you can, add weather (an outdoor temperature column) in a later version; it is the biggest missing explanation.

---

## 9. Operations

- **Logs:** CloudWatch log group of the function (retained one month). Unexpected failures also raise the alarm and land in the dead-letter queue.
- **New model:** retrain, export to `model_bundle/`, run `cdk deploy` again (a new image is built). The report header shows which model made each audit.
- **Remove everything:** `cdk destroy`. With the default `retain_data=true` the bucket and its data are kept on purpose; delete it yourself when you are sure.
- **Tests:** `pytest tests`. `python scripts/evaluate_synthetic.py` shows how detection degrades with noise.

## 10. Troubleshooting

| Message | Cause and fix |
|---|---|
| "Could not find a date/time column" | Name it `timestamp`, or set `timestamp-col`. |
| "readings are daily; at least hourly data is needed" | Export hourly or finer data. |
| "only N days of data ... at least 28 are needed" | Upload a longer period. |
| Report shows a red DEMO MODEL banner | You are using the demo bundle: run section 3, redeploy. |
| "typical hourly reading ... is far outside the range of the buildings the model was trained on" | Unit mismatch (Wh vs kWh vs kW): set `unit`. |
| "the model flags N% of all hours" | The data differs from LEAD; rely on the normal-pattern evidence, and run the pilot. |
| `cdk deploy` fails at the image build | Docker Desktop must be running in Linux-container mode; the error from the Dockerfile's self-test says what is missing. |
| Nothing happens after upload | The file must be under `uploads/` and end in `.csv`, `.csv.gz`, `.xlsx` (check `results/<job>/status.json` and the function log). |

## 11. Next steps, if the pilot goes well

A small web page with login (Cognito + API Gateway) so non-technical auditors can upload without AWS access; weather normalisation; sub-meter/BMS inputs to narrow the causes; a "past-window" model for near-real-time monitoring (your pipeline already trains one); retraining the model on SLT-MOBITEL events labelled during the pilot.
