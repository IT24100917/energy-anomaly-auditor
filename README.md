# Energy anomaly detection on LEAD (SLT-MOBITEL internship project)

A pipeline that reads hourly electricity readings of a building, flags the hours that look abnormal,
compares a boosting model with simple baselines **on buildings the model has never seen**, and explains
each flag in words. The public LEAD dataset stands in for SLT-MOBITEL meter data; the same code can later be
pointed at real facility data once that is approved.

> **Status.** Everything here was built and tested on *synthetic* data that has the exact Kaggle file layout.
> It has **not** been run on the real LEAD files, so there are no real results yet. Run it on your machine or
> Colab (see below) and use the numbers it writes to `reports/`. See "What was tested" at the end.

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/test_smoke.py                                # 10 checks, about 10 seconds, no data needed
```

**Data.** Accept the rules on the Kaggle competition page (Data tab), then:

```bash
kaggle competitions download -c energy-anomaly-detection -p data/raw
python -m zipfile -e data/raw/energy-anomaly-detection.zip data/raw
```

The competition page lists five files; the two features files are by far the largest. Plan for roughly 8 GB of RAM
(my estimate, not measured on the real data). The pipeline expects exactly these names in `data/raw/`:

| File | Content |
|---|---|
| `train.csv` | `building_id, timestamp, meter_reading, anomaly` for 200 labelled buildings |
| `train_features.csv` | extra columns for the same rows (the features used by the GEPIII winners, up to 57) |
| `test.csv` | readings of 206 other buildings, **no labels**. The Kaggle page text I could read lists `row_id` and `building_id`; `timestamp` and `meter_reading` are needed too and I could not confirm them. The loader also accepts readings that sit in `test_features.csv`, and uses the row position if `row_id` is missing |
| `test_features.csv` | the same extra columns for the test rows |
| `sample_submission.csv` | `row_id, anomaly` (1,800,567 rows) |

If Kaggle will not let you join (the competition dates from 2022), the GitHub repository
`samy101/lead-dataset` is the fallback; its file layout may differ, in which case adapt `src/data.py`
(`load_split`). Print the columns first: `python -c "from src.data import describe_files; print(describe_files('data/raw'))"`.
The GAN-LSTM paper scored the 206 test buildings with labels, so labels for them may exist in the GitHub release.
If you find them, keep them as an extra untouched test set (blueprint, Day 1).

**Run everything**

```bash
python run_pipeline.py --data data/raw --out reports                       # full run
python run_pipeline.py --data data/raw --out reports_smoke --proc data/processed_smoke --quick --max-buildings 40   # short trial on a subset
python run_pipeline.py --data data/raw --out reports --submit              # also write Kaggle late-submission files
```

If LightGBM will not install on your machine, add `--backend sklearn` (scikit-learn's histogram boosting, same idea, slightly different numbers).
Always give trial runs their own `--out` and `--proc` folders (as above): the held-out building list is saved in the `--proc` folder and reused, and the pipeline refuses to reuse a list of a different size.
Every evaluation of the held-out buildings is logged in `reports/final_test_log.csv`.
Time: the trial command takes a few minutes. A full run with the default tuning grid will probably take an hour or more
even with LightGBM (not timed on the real data); `--quick` or `--no-tune` shortens it.

or work step by step in `notebooks/` (run in this order; each saves its state under `data/processed/`):
`01_eda` -> `02_features` -> `03_baselines` -> `04_model` -> `05_explain`.
On Colab: clone the repo, `pip install -r requirements.txt`, upload the five CSVs to `data/raw/`, open the notebooks.

## 2. What you get in `reports/`

| File | What it is |
|---|---|
| `results.csv` | **the results table**: one row per model on the held-out buildings (PR-AUC, ROC-AUC, precision, recall, F1, % flagged) |
| `baselines_dev.csv`, `tuning_*.csv`, `run_config.json` | development-set baselines, tuning scores, package versions, backend used, thresholds, the held-out building ids |
| `eda_summary.md`, `figures/eda_*.png` | EDA findings (numbers computed from your data) and 10 plots |
| `error_analysis.md`, `per_building.csv`, `most_flagged_buildings.csv` | which buildings, hours and anomaly kinds fail; false alarms |
| `explanations.md`, `feature_importance.csv`, `figures/importance.png` | permutation importance and plain-language reasons for 5 flagged hours |
| `figures/pr_curve.png`, `metrics.png`, `building_weak_*.png`, `building_best_*.png` | charts with true anomalies in red and flagged hours circled |
| `final_test_log.csv` | one line per evaluation of the held-out buildings (state this count in the report) |
| `submission_past.csv`, `submission_centered.csv` | only with `--submit`: scores for `test.csv`, validated against `sample_submission.csv` |
| `literature_matrix.xlsx` | the literature comparison (2020 onwards), with how deeply each paper was read |

## 3. How the plan maps to the code

| Plan day | Where |
|---|---|
| 1 data access | `src/data.py`, notebook 01 (`describe_files`) |
| 2 literature | `reports/literature_matrix.xlsx` |
| 3 EDA | `src/pipeline.py: eda`, notebook 01 |
| 4 splits and features | `src/features.py`, `split_buildings`, notebook 02 |
| 5 baselines and metrics | `src/baselines.py`, `src/evaluate.py`, notebook 03 |
| 6-7 main model, tuning, final test, error analysis | `src/models.py`, `train_main`, `final_test`, `error_analysis`, notebook 04 |
| 8 explanation and figures | `src/explain.py`, `src/plots.py`, notebook 05 |
| 9-10 report, demo, handover | this README, `reports/`, run order above |

## 4. Design decisions (and where they differ from the blueprint)

* **Real file layout.** The blueprint assumed a `train_label.csv`; the competition has none. Labels are in
  `train.csv`, and `train_features.csv` / `test_features.csv` hold extra columns. They are merged on
  `(building_id, timestamp)` in `src/data.py`.
* **Split by building, never by row.** 40 of the 200 labelled buildings are chosen once (seed 42), saved to
  `data/processed/test_buildings.json` and reused. Cross-validation by building on the other 160 picks the model
  and the threshold; the 40 are evaluated once per run (every evaluation is logged).
* **Complete hourly series first.** Raw files skip hours, so each building is re-indexed to one row per hour;
  missing readings stay NaN (and unlabelled) and are dropped before modelling.
* **Two windows.** *Past-window* features use only earlier hours (could run live). *Centred-window* features
  also use later hours (`lead_*`, `fut_*`, `ctx_*`), which the literature finds very informative, but only work offline.
  Both are reported. Building-context features (`bld_z`, `bld_ratio_median`, `dev_hour_of_week`) use whole-year
  statistics of the same building, so **both models are offline detectors**; say so.
* **Additions to the blueprint's feature list:** the log reading `y` itself, a flag for a reading of exactly 1,
  differences of log readings at 1, 2, 24 and 168 h (these are log-ratios, so no separate ratio features), and
  a small epsilon of 0.01 in log units when dividing by a standard deviation.
* **Check the extra columns, and report results with and without them.** `train_features.csv` and
  `test_features.csv` hold up to 57 columns of original measurements and engineered features of the GEPIII winners
  (Buaprakhong et al.). Papers that use them name group target encodings of the readings (`gte_building_id`,
  `gte_site_id`, ...), lagged weather statistics (`air_temperature_mean_lag7`, ...), calendar columns and building
  metadata. Group averages of the readings use the whole year, so a model that uses them is not a pure past-window
  detector. Two public Kaggle notebooks by different authors show a private AUC of about 0.87 with `train.csv` alone
  and about 0.98 with the features files; they differ in other ways too, but the gap is a reason to measure it
  yourself. Run the pipeline twice, once with `--no-extra-features` and once without, each with its own `--proc` and
  `--out` folder; the held-out buildings are the same in both runs because the seed is fixed. The pipeline prints the
  column names that look derived from the readings (lag, diff, gte, ...).
* **Boosting backend.** LightGBM when installed (`scale_pos_weight` for the imbalance, deterministic settings);
  otherwise scikit-learn's HistGradientBoosting with the same class weights. `reports/run_config.json` records which one ran.
* **Explanations.** SHAP values (LightGBM contributions) with LightGBM; otherwise occlusion (set one feature to its
  median and watch the flag's log-odds). Occlusion can understate features that duplicate each other; name the method.
* **Not included (optional in the blueprint):** an XGBoost comparison and PyOD's LOF.

## 5. Reading the results

* PR-AUC is the headline metric (anomalies are rare; a detector that flags nothing is 98% accurate).
  ROC-AUC is reported because it is the Kaggle metric.
* Expect far lower scores than the synthetic ones. Published numbers use different protocols and are context only:
  Cansever and Konyar (2026, building-wise split of the 200 labelled buildings, after dropping buildings with long gaps)
  report F1 about 0.57 and PR-AUC about 0.54 for one global boosted model; the dataset paper's eight unsupervised
  detectors score F1 0.40 to 0.43 on 24-hour windows; the GAN-LSTM paper reports F1 0.89 on 60-hour windows, where
  roughly 45% of the test windows seem to be positive (my back-calculation from its precision, recall and specificity);
  Buaprakhong et al. report AUC-ROC 0.952 and precision 0.98 on a set that is about half anomalous. Compare your
  models with each other first.
* If scores look too good (F1 above 0.95), suspect leakage first: `python tests/test_smoke.py` checks that
  past-window features do not change when the future changes, and that shuffled labels give chance-level scores.
* If PR-AUC is close to the anomaly rate, check that `train.csv` labels merged correctly.

## 6. Data handling and licences

* Use only public data in this project. Do not upload SLT-MOBITEL data to Kaggle, Colab or GitHub without written approval.
* **Dataset licence is not confirmed here.** One summary site reports CC BY 4.0; the copy of the dataset paper in
  the SMU repository is CC BY-NC-ND 4.0, which covers the paper, not necessarily the data. Read the Kaggle competition
  rules and the `LICENSE` in `samy101/lead-dataset`, copy the licence text here, and cite the sources below.
* Cite: Gulati and Arjunan, "LEAD1.0: a large-scale annotated dataset for energy anomaly detection in commercial
  buildings", e-Energy '22, pp. 485-488, doi 10.1145/3538637.3539761 (arXiv 2203.17256); Miller et al., "The ASHRAE Great
  Energy Predictor III competition: overview and results", Sci Technol Built Environ 26(10), 2020, doi 10.1080/23744731.2020.1795514;
  and every paper in `reports/literature_matrix.xlsx` that you use.
* Treat the output as a prototype. LEAD buildings are not SLT-MOBITEL facilities, so re-test before any operational use.

## 7. What was tested

* Tested (on synthetic data in the real file layout): the 10 checks in `tests/test_smoke.py` (merge, complete hours,
  lag arithmetic, no-future-leakage with a control that can fail, split by building, shuffled-label chance level,
  submission validation, unusual test-file layouts, unusable columns, trial-size splits); a full `run_pipeline.py --quick`
  run, including the trial command above (about 100 s on one CPU with the scikit-learn backend); a run with `--submit` whose scores match the hidden
  synthetic test labels (AUC-ROC about 1.0 versus 0.50 for a deliberately misaligned control); all five notebooks cell by cell;
  `make_submission` against the real `sample_submission.csv` (1,800,567 rows), including its error cases.
* **Not tested:** the real LEAD files; the LightGBM and SHAP code paths (neither package was installed in the build
  environment, so the scikit-learn fallback ran); training time at full size (feature building took about 0.3 s per
  step at 527k rows and 260 MB peak memory; boosting time depends on your machine).
