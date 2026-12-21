"""Turn an AuditResult into files: report.html, events.csv, hourly.csv.gz, normal_pattern.csv, summary.json."""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, select_autoescape

from . import __version__
from . import plots
from .baseline import DAY_NAMES
from .causes import GROUPS

MAX_HOURLY_ROWS = 1_500_000


def source_revision() -> str:
    for key in ('SOURCE_COMMIT', 'COMMIT_SHA', 'GITHUB_SHA', 'STREAMLIT_GIT_SHA'):
        value = os.environ.get(key, '').strip().lower()
        if re.fullmatch(r'[0-9a-f]{7,40}', value):
            return value[:12]
    try:
        result = subprocess.run(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                                check=True, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return 'unavailable'
    revision = result.stdout.strip().lower()
    return revision if re.fullmatch(r'[0-9a-f]{7,12}', revision) else 'unavailable'


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Energy audit - {{ title }}</title>
<style>
:root{--ink:#0f172a;--mut:#475569;--soft:#64748b;--line:#e2e8f0;--bg:#f6f8fa;--surface:#ffffff;--acc:#0f766e;--acc-soft:#f0fdfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:1060px;margin:0 auto;padding:28px 24px 64px}
header.report-head{background:var(--surface);border:1px solid var(--line);border-top:4px solid var(--acc);border-radius:12px;padding:20px 24px;box-shadow:0 1px 3px rgba(15,23,42,.04)}
h1{font-size:26px;font-weight:750;letter-spacing:-.02em;margin:0 0 8px;color:var(--ink)}
h2{font-size:20px;font-weight:700;letter-spacing:-.01em;margin:38px 0 12px;padding:16px 0 6px;border-top:1px solid var(--line);color:var(--ink)}
h3{font-size:16.5px;font-weight:700;margin:26px 0 8px;color:var(--ink)}
h4{font-size:14.5px;font-weight:650;margin:0 0 8px;color:var(--ink)}
h5{font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--soft);margin:0 0 6px}
p{margin:6px 0}.mut{color:var(--mut)}.small{font-size:13px}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.meta{color:var(--mut);font-size:13px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.meta b{color:var(--ink);font-weight:600}
.warn{background:#fffbeb;border:1px solid #fde68a;border-left:5px solid #d97706;border-radius:10px;padding:12px 16px;margin:18px 0;color:#78350f}
.warn ul{margin:6px 0 0 18px;padding:0}.warn li{margin:4px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px;box-shadow:0 1px 2px rgba(15,23,42,.03)}
.kpi b{display:block;font-size:21px;font-weight:700;line-height:1.25;font-variant-numeric:tabular-nums;color:var(--ink)}
.kpi span{display:block;font-size:12px;color:var(--soft);margin-top:3px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:12px 0;box-shadow:0 1px 2px rgba(15,23,42,.03)}
img{max-width:100%;height:auto;display:block;border-radius:6px}
.chart-box{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--surface);margin:10px 0}
table{border-collapse:separate;border-spacing:0;width:100%;background:var(--surface);font-size:13.5px}
.table-wrap table{margin:0;border:none;border-radius:0}
table:not(.table-wrap table){border:1px solid var(--line);border-radius:10px;overflow:hidden;margin:10px 0}
th,td{border-bottom:1px solid var(--line);padding:8px 11px;text-align:left;vertical-align:top}
tr:last-child td{border-bottom:none}
th{background:#f1f5f9;font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);font-weight:650}
tbody tr:hover td{background:#f8fafc}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.chip{display:inline-block;color:#fff;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600;white-space:nowrap}
.tag{display:inline-block;background:#f1f5f9;border:1px solid var(--line);border-radius:999px;padding:1px 8px;font-size:11.5px;margin-right:4px;color:var(--mut)}
.sev-high{color:#b91c1c;background:#fef2f2;border:1px solid #fecaca;border-radius:999px;padding:1px 9px;font-size:12px;font-weight:700;display:inline-block}
.sev-medium{color:#b45309;background:#fffbeb;border:1px solid #fde68a;border-radius:999px;padding:1px 9px;font-size:12px;font-weight:700;display:inline-block}
.sev-low{color:var(--mut);background:#f1f5f9;border:1px solid var(--line);border-radius:999px;padding:1px 9px;font-size:12px;font-weight:600;display:inline-block}
td.sev-high,td.sev-medium,td.sev-low{background:transparent;border:none;border-bottom:1px solid var(--line);border-radius:0;display:table-cell;padding:8px 11px;font-size:13.5px}
.card{background:var(--surface);border:1px solid var(--line);border-left:5px solid var(--line);border-radius:10px;padding:16px 18px;margin:16px 0;page-break-inside:avoid;box-shadow:0 1px 3px rgba(15,23,42,.04)}
.card.g-waste{border-left-color:#d9480f}.card.g-operations{border-left-color:#e8a317}.card.g-data{border-left-color:#6c5ce7}.card.g-expected{border-left-color:#2f9e44}.card.g-unknown{border-left-color:#868e96}
.card header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px}
.id{font-weight:800;font-size:15px;color:var(--ink);background:#f1f5f9;border-radius:6px;padding:1px 8px;font-variant-numeric:tabular-nums}.card .sum{font-size:15.5px;margin:6px 0 10px;color:var(--ink)}
.facts{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:13.5px;margin:8px 0 12px;padding:8px 12px;background:#f8fafc;border:1px solid var(--line);border-radius:8px}
.facts b{font-variant-numeric:tabular-nums;color:var(--ink)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-top:12px}
.cols>div{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.cols ul,.cols ol{margin:0;padding-left:18px}.cols li{margin:4px 0;font-size:13.5px}
.model{background:var(--acc-soft);border:1px solid #ccfbf1;border-radius:8px;padding:9px 12px;font-size:13.5px;margin-top:12px;color:#134e4a}
.bar{display:inline-block;height:8px;background:var(--acc);border-radius:999px;vertical-align:middle;margin-left:6px}
details{margin:12px 0;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
summary{cursor:pointer;font-weight:650;color:var(--acc)}
details[open] summary{margin-bottom:8px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.demo{background:#991b1b;color:#fff;padding:8px 16px;font-size:12.5px;font-weight:700;text-align:center;letter-spacing:.04em}
@media print{body{background:#fff}main{max-width:none;padding:0}header.report-head,.card,.kpi,.panel,.chart-box{box-shadow:none}.card{break-inside:avoid}details>*{display:block}details summary{display:none}h2{break-before:page}}
</style></head><body>
{% if demo %}<div class="demo">DEMO MODEL - trained on synthetic data - not for real decisions</div>{% endif %}
<main>
<header class="report-head">
<h1>Energy audit report</h1>
<div class="meta"><span>File: <b>{{ source or '-' }}</b></span><span>&middot;</span><span>Generated <b>{{ generated }}</b></span><span>&middot;</span><span>Energy Auditor {{ version }}</span><span>&middot;</span><span>source commit {{ revision }}</span>{% if model %}<span>&middot;</span><span>Model: <b>{{ model.trained_on }}</b></span>{% endif %}</div>
</header>

{% if warnings %}<aside class="warn"><b>Read first</b><ul>{% for w in warnings %}<li>{{ w }}</li>{% endfor %}</ul></aside>{% endif %}

<section id="summary">
<h2>Summary</h2>
<div class="kpis">
<div class="kpi"><b>{{ s.buildings }}</b><span>building{{ '' if s.buildings == 1 else 's' }} analysed</span></div>
<div class="kpi"><b>{{ period }}</b><span>period covered</span></div>
<div class="kpi"><b>{{ s.total_kwh|kwh }}</b><span>kWh used in total</span></div>
<div class="kpi"><b>{{ s.events }}</b><span>abnormal period{{ '' if s.events == 1 else 's' }}{% if s.by_severity.high %} &middot; {{ s.by_severity.high }} high{% endif %}</span></div>
<div class="kpi"><b>{{ s.avoidable_kwh|kwh }}</b><span>kWh above normal in possible-waste periods ({{ '%.1f'|format(s.avoidable_pct) }}%){% if s.avoidable_cost is not none %} &middot; {{ currency }} {{ s.avoidable_cost|kwh }}{% endif %}</span></div>
</div>
<p>{{ lead }}</p>
{% if top %}<h4>Largest findings</h4>
<div class="table-wrap"><table><tr><th>#</th><th>Building</th><th>When</th><th>What it looks like</th><th class="n">Difference from normal</th></tr>
{% for e in top %}<tr><td><a href="#{{ e.id }}">{{ e.id }}</a></td><td>{{ e.building }}</td><td>{{ e.start|dtm }} ({{ e.n_hours|dur }})</td>
<td><span class="chip" style="background:{{ gcol[e.group] }}">{{ e.cause_label }}</span></td><td class="n">{{ e.excess_kwh|signed }} kWh</td></tr>{% endfor %}</table></div>{% endif %}
{% if s.regime_changes %}<p class="small mut">{{ s.regime_changes }} lasting change{{ '' if s.regime_changes == 1 else 's' }} of a building's normal level found (reported under "The normal pattern", not counted as abnormal periods).</p>{% endif %}
{% if s.low_confidence_events %}<p class="small mut">{{ s.low_confidence_events }} further low-confidence alert{{ '' if s.low_confidence_events == 1 else 's' }} (mostly one-hour, near-zero impact) are kept out of the findings; they are listed per building and in events.csv.</p>{% endif %}
<details><summary>How to read this report</summary><div class="small">
<p><b>1 &middot; The normal pattern.</b> For each building the tool learns, from its own history, what a typical week looks like (and how that level drifts with the season). Everything is judged against that, not against fixed limits.</p>
<p><b>2 &middot; Abnormal periods.</b> Hours are flagged when they sit far outside the building's own normal range and/or the trained model scores them as anomalous. Neighbouring flagged hours are merged into periods with a start and end.</p>
<p><b>3 &middot; Why.</b> Each period is described (how far from normal, how long, night/weekend/holiday), named by the pattern it matches, and given the usual causes and an inspection checklist. These are <b>hypotheses from one meter's data</b>: they tell you where to look, they do not prove the cause.</p></div></details>
</section>

{% if multi %}<section id="portfolio"><h2>Buildings compared</h2>
<div class="chart-box"><img alt="Possible avoidable consumption by building" src="data:image/png;base64,{{ portfolio_img }}"></div>
<div class="table-wrap"><table><tr><th>Building</th><th class="n">Findings</th><th class="n">High</th><th class="n">Abnormal hours</th><th class="n">kWh above normal (possible waste)</th><th class="n">Total kWh</th><th class="n">Data coverage</th><th class="n">Low-conf. alerts</th></tr>
{% for r in s.per_building %}<tr><td>{{ r.building }}</td><td class="n">{{ r.events }}</td><td class="n">{{ r.high }}</td><td class="n">{{ r.abnormal_hours }}</td><td class="n">{{ r.avoidable_kwh|kwh }}</td><td class="n">{{ r.total_kwh|kwh }}</td><td class="n">{{ '%.0f'|format(r.coverage_pct) }}%</td><td class="n">{{ r.low_confidence }}</td></tr>{% endfor %}</table></div>
{% if hidden_buildings %}<p class="small mut">Detailed pages are shown for the {{ buildings|length }} buildings with the most findings; the other {{ hidden_buildings }} are in the table and in events.csv.</p>{% endif %}
</section>{% endif %}

{% for b in buildings %}
<section class="building" id="b{{ loop.index }}">
<h2>{{ b.name }}</h2>

<h3>1 &middot; The normal pattern</h3>
<p class="mut small">What this building normally does, learned from {{ b.kpis.days|round|int }} days of its own data ({{ '%.0f'|format(b.kpis.coverage_pct) }}% of hours have a reading).{% if b.holiday_note %} {{ b.holiday_note }}{% endif %}</p>
<div class="kpis">
<div class="kpi"><b>{{ b.kpis.base_load_kwh|kwh }}</b><span>base load, kWh/h (quietest hours)</span></div>
<div class="kpi"><b>{{ b.kpis.peak_load_kwh|kwh }}</b><span>typical peak, kWh/h</span></div>
<div class="kpi"><b>{{ '%.2f'|format(b.kpis.load_factor) }}</b><span>load factor (average / peak)</span></div>
<div class="kpi"><b>{{ '%.0f'|format(b.kpis.weekend_vs_weekday * 100) }}%</b><span>weekend load vs weekday</span></div>
<div class="kpi"><b>{{ b.kpis.avg_daily_kwh|kwh }}</b><span>average kWh per day</span></div>
{% if b.kpis.seasonal_swing_pct is not none %}<div class="kpi"><b>{{ '%.0f'|format(b.kpis.seasonal_swing_pct) }}%</b><span>seasonal swing of the normal level</span></div>{% endif %}
</div>
<table style="max-width:560px"><tr><th>Day</th><th>Normally busy hours</th></tr>
{% for k, v in b.kpis.operating_hours.items() %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}</table>
<div class="chart-box"><h4 style="margin-top:2px">A typical week (line) and the range counted as normal (band)</h4>
<img alt="Typical week" src="data:image/png;base64,{{ b.img_week }}"></div>
<div class="grid2"><div class="chart-box"><h4 style="margin-top:2px">Load by day and hour</h4><img alt="Heatmap" src="data:image/png;base64,{{ b.img_heat }}"></div>
<div class="chart-box"><h4 style="margin-top:2px">How the normal level moves over time</h4><img alt="Level" src="data:image/png;base64,{{ b.img_level }}"></div></div>
{% if b.shifts %}<div class="panel"><h4>Lasting changes of the normal level</h4><ul>{% for sh in b.shifts %}
<li><b>{{ sh.date|dt }}</b>: average load moved from about {{ sh.before_kwh|kwh }} to {{ sh.after_kwh|kwh }} kWh/h ({{ '%+.0f'|format(sh.pct) }}%). The tool treats the new level as the new normal. If nobody knows why it changed, that is worth asking: a new load, a closed floor, a failed system or a completed saving project.</li>{% endfor %}</ul></div>{% endif %}

<h3>2 &middot; Abnormal periods</h3>
{% if b.findings %}
<div class="chart-box"><img alt="Timeline" src="data:image/png;base64,{{ b.img_timeline }}"></div>
<div class="table-wrap"><table><tr><th>#</th><th>Start</th><th class="n">Hours</th><th>Pattern</th><th>Severity</th><th class="n">vs normal</th><th class="n">kWh diff.</th><th>Found by</th></tr>
{% for e in b.findings %}<tr><td><a href="#{{ e.id }}">{{ e.id }}</a></td><td>{{ e.start|dtm }}</td><td class="n">{{ e.n_hours }}</td>
<td><span class="chip" style="background:{{ gcol[e.group] }}">{{ e.cause_label }}</span>{% for t in e.tags %} <span class="tag">{{ t }}</span>{% endfor %}</td>
<td class="sev-{{ e.severity }}">{{ e.severity|title }}</td><td class="n">{{ '%.1f'|format(e.ratio) }}&times;</td><td class="n">{{ e.excess_kwh|signed }}</td><td>{{ e.detected_by }}</td></tr>{% endfor %}</table></div>
{% else %}<div class="panel">No abnormal period was found that the building's own normal pattern supports.</div>{% endif %}

{% if b.findings %}<h3>3 &middot; Why: finding by finding</h3>
<p class="mut small">The causes below are the usual explanations for each pattern, ordered as an inspection checklist. One meter cannot prove a cause. Sub-meters, BMS logs, weather and occupancy would narrow it down.</p>
{% for e in b.cards %}
<article class="card g-{{ e.group }}" id="{{ e.id }}">
<header><span class="id">{{ e.id }}</span><span class="chip" style="background:{{ gcol[e.group] }}">{{ e.cause_label }}</span>
<span class="sev-{{ e.severity }}">{{ e.severity|title }} severity</span><span class="mut small">&middot; {{ e.confidence }} confidence &middot; pattern match: {{ e.match }}</span>{% for t in e.tags %}<span class="tag">{{ t }}</span>{% endfor %}</header>
<p class="sum">{{ e.summary }}</p>
<div class="facts"><span>Actual <b>{{ e.actual_kwh|kwh }}</b> kWh</span><span>Expected <b>{{ e.expected_kwh|kwh }}</b> kWh</span><span>Difference <b>{{ e.excess_kwh|signed }}</b> kWh</span><span>Abnormal hours <b>{{ e.n_abnormal }}</b> of {{ e.n_hours }}</span>{% if e.cost is not none %}<span>Estimated value delta <b>{{ currency }} {{ '%+.2f'|format(e.cost) }}</b></span>{% endif %}</div>
<img alt="{{ e.id }} in context" src="data:image/png;base64,{{ e.img }}">
<div class="cols">
<div><h5>What the data shows</h5><ul>{% for x in e.evidence %}<li>{{ x }}</li>{% endfor %}</ul></div>
<div><h5>Usual causes of this pattern</h5><p class="small mut">{{ e.meaning }}</p><ul>{% for x in e.likely %}<li>{{ x }}</li>{% endfor %}</ul></div>
<div><h5>What to check</h5><ol>{% for x in e.checks %}<li>{{ x }}</li>{% endfor %}</ol></div></div>
{% if e.drivers %}<div class="model"><b>Why the trained model flagged it:</b> {% for d in e.drivers %}{{ d.text }}<span class="bar" style="width:{{ (d.share * 80)|round|int }}px"></span>{{ '; ' if not loop.last }}{% endfor %}.</div>
{% elif e.detected_by == 'statistical' %}<div class="model"><b>Found by the normal-pattern check only.</b> The trained model scored these hours below its alert threshold{% if e.model_peak is not none %} (highest {{ '%.2f'|format(e.model_peak) }}){% endif %}.</div>{% endif %}
</article>{% endfor %}
{% if b.more_findings %}<p class="small mut">{{ b.more_findings }} further finding{{ '' if b.more_findings == 1 else 's' }} are in the table above and in events.csv.</p>{% endif %}{% endif %}

{% if b.alerts %}<details><summary>{{ b.alerts|length }} low-confidence alert{{ '' if b.alerts|length == 1 else 's' }} (model-only, not supported by the normal pattern)</summary>
<p class="small mut">The trained model scored these hours as unusual, but the hours sit inside this building's normal range, so they are not counted as findings. They can occur, for example, right after a lasting change of level, because the model compares each hour with statistics of the whole record.</p>
<div class="table-wrap"><table><tr><th>#</th><th>Start</th><th class="n">Hours</th><th>Looks like</th><th>Assessment</th><th class="n">kWh diff.</th><th class="n">Model score</th></tr>
{% for e in b.alerts[:60] %}<tr><td>{{ e.id }}</td><td>{{ e.start|dtm }}</td><td class="n">{{ e.n_hours }}</td><td>{{ e.cause_label }}</td><td>{{ e.alert_assessment|replace('_', ' ')|title }}{% if e.alert_assessment_note %}<br><span class="small mut">{{ e.alert_assessment_note }}</span>{% endif %}</td><td class="n">{{ '%+.0f'|format(e.excess_kwh) }}</td><td class="n">{{ '%.2f'|format(e.model_peak) if e.model_peak is not none else '-' }}</td></tr>{% endfor %}</table></div>
{% if b.alerts|length > 60 %}<p class="small mut">First 60 shown; all are in events.csv.</p>{% endif %}</details>{% endif %}

<details><summary>Data quality for this building</summary><div class="small">
<p>Coverage <b>{{ '%.1f'|format(b.q.coverage_pct) }}%</b> ({{ b.q.valid_hours }} valid of {{ b.q.expected_hours }} hourly slots; {{ b.q.missing_hours }} missing). The denominator spans the first through last timestamp; unreported leading or trailing periods are not inferred. Blank, nonnumeric and absent readings inside that span count as missing. Zero readings: <b>{{ b.q.zero_hours }}</b> &middot; negative readings: <b>{{ b.q.negative_hours }}</b> &middot; hours repeating the previous reading exactly: <b>{{ '%.1f'|format(b.q.repeat_share_pct) }}%</b></p>
{% if b.q.gaps_ge_6h %}<p>Longest gaps in the data (missing hours are never scored):</p><ul>{% for g in b.q.gaps_ge_6h[:6] %}<li>{{ g.start }} &mdash; {{ g.hours }} h</li>{% endfor %}</ul>{% endif %}</div></details>
</section>
{% endfor %}

<section id="method"><h2>Method and limits</h2>
<div class="panel small">
<p><b>Normal pattern.</b> Typical week (168 hourly values, median of the building's own history) &times; a slowly moving level (28-day rolling median). Holidays count as Sundays when a calendar is set. The normal range is &plusmn;{{ cfg.band_k|round(1) }} robust standard deviations, measured separately for weekdays, Saturdays and Sundays/holidays by hour. Hours already judged abnormal are left out when the pattern is re-learned. Bursts shorter than about two weeks do not move the level; a lasting step does and is reported as a change of level.</p>
<p><b>Detection ({{ cfg.detector }}).</b> {% if cfg.detector == 'hybrid' %}An hour is flagged if the trained model's score is above its {{ cfg.sensitivity }} threshold, <i>or</i> if it is at least {{ cfg.z_effective|round(1) }} robust standard deviations from normal for {{ cfg.stat_min_run_h }} or more hours in a row (or at least {{ cfg.stat_single_hour_z|round|int }} for a single hour).{% elif cfg.detector == 'model' %}An hour is flagged if the trained model's score is above its {{ cfg.sensitivity }} threshold.{% else %}An hour is flagged if it is at least {{ cfg.z_effective|round(1) }} robust standard deviations from normal for {{ cfg.stat_min_run_h }} or more hours in a row.{% endif %} Flagged hours separated by up to {{ cfg.merge_gap_h }} unflagged hours are grouped. Edges can extend by up to six hours while still at least half the threshold from normal. Similar findings within 16 hours can be consolidated. Thus the reported duration can exceed the number of abnormal hours; the event table shows both. A model-only flag that the normal pattern does not support is a low-confidence alert, not a finding.</p>
<p><b>Explanation.</b> Rule-based: each period is measured (distance from normal, share of zero or repeated readings, share in low-load hours, weekday/holiday, whether shifting the normal daily curve by a few hours explains it) and matched to the first fitting pattern. The numbers used are shown as evidence. "Why the model flagged it" lists the largest SHAP contributions of the trained model.</p>
<p><b>What this cannot do.</b></p>
<ul>
<li>It cannot prove a cause. A single meter shows <i>what</i> and <i>when</i>; the causes listed are the usual ones for that pattern.</li>
<li>Weather and occupancy are not used. A hot spell can look like after-hours load or a sustained rise.</li>
<li>With a tariff, estimated event value delta is the signed kWh difference multiplied by that tariff. A negative value is not proof of savings; it may reflect reduced use or under-recorded consumption. This is not a bill calculation.</li>
<li>Less than about six months of data cannot show the seasonal cycle. Changes lasting more than about two weeks are absorbed into the normal level and reported as a change of level.</li>
<li>The detection model was trained on the public LEAD buildings. Its accuracy on other building types, such as telecom exchanges, has to be measured in a pilot with labelled periods before the model's score is relied on; the normal-pattern evidence does not depend on it.</li>
<li>Times are the hour of the reading; a period runs from the start of its first hour to the end of its last.</li></ul></div>
<details><summary>Settings used</summary><div class="small"><table style="max-width:560px">{% for k, v in cfg_rows %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}</table></div></details>
</section>
</main></body></html>
"""


def _env() -> Environment:
    env = Environment(autoescape=select_autoescape(default=True, default_for_string=True), trim_blocks=False)
    env.filters['kwh'] = lambda v: '-' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{float(v):,.0f}'
    env.filters['signed'] = lambda v: f'{float(v):+,.0f}'
    env.filters['dtm'] = lambda t: f'{t:%a %d %b %Y %H:%M}'
    env.filters['dt'] = lambda t: f'{t:%d %b %Y}'
    env.filters['dur'] = lambda h: f'{int(h)} h' if h < 48 else f'{h / 24:.1f} days'
    return env


def _lead(res, s: dict) -> str:
    g = s['by_group']
    parts = [f"{s['events']} abnormal period{'' if s['events'] == 1 else 's'} {'was' if s['events'] == 1 else 'were'} found"
             + (f", {s['by_severity']['high']} of them high severity" if s['by_severity']['high'] else '') + '.']
    if g['waste']['events']:
        c = f" ({res.cfg.currency} {s['avoidable_cost']:,.0f})" if s['avoidable_cost'] is not None else ''
        parts.append(f"{g['waste']['events']} look like possible avoidable consumption, using about {s['avoidable_kwh']:,.0f} kWh "
                     f"({s['avoidable_pct']:.1f}% of all consumption) above the normal pattern{c}.")
    if g['operations']['events']:
        parts.append(f"{g['operations']['events']} point to equipment or operating-schedule problems.")
    if g['data']['events']:
        parts.append(f"{g['data']['events']} look like metering or data problems (power loss, stuck readings) that should be fixed before the numbers are used.")
    if g['expected']['events']:
        parts.append(f"{g['expected']['events']} probably reflect closures or holidays.")
    if s['events'] == 0:
        parts = ['No abnormal period was found that the buildings\' own normal patterns support.']
    return ' '.join(parts)


def build_html(res, source: str = '') -> str:
    s = res.summary
    cfg = res.cfg
    gcol = {k: v[1] for k, v in GROUPS.items()}
    all_main = [e for e in res.events if e.confidence != 'low']
    top = sorted(all_main, key=lambda e: -abs(e.excess_kwh))[:5]
    by_name = {r['building']: r for r in s['per_building']}
    order = sorted(res.buildings, key=lambda b: (-len([e for e in b.events if e.confidence != 'low']), b.name))
    shown = order[:cfg.max_buildings_detail]
    fig_budget = cfg.max_event_figures

    bl = []
    for b in shown:
        main = [e for e in b.events if e.confidence != 'low']
        alerts = [e for e in b.events if e.confidence == 'low']
        take = min(len(main), cfg.max_events_detail, fig_budget)
        fig_budget -= take
        cards = main[:take]
        for e in cards:
            e.img = plots.event_zoom(b, e)
        sh = [{'date': x['date'], 'before_kwh': x['before_kwh'], 'after_kwh': x['after_kwh'], 'pct': x['pct']} for x in b.nrm.level_shifts]
        bl.append({'name': b.name, 'kpis': b.nrm.kpis, 'q': b.quality, 'shifts': sh, 'findings': main, 'cards': cards,
                   'more_findings': len(main) - take, 'alerts': alerts, 'holiday_note': b.quality.get('holiday_note', ''),
                   'img_week': plots.typical_week(b.nrm), 'img_heat': plots.heatmap(b.nrm), 'img_level': plots.level(b.nrm),
                   'img_timeline': plots.timeline(b, main) if main else ''})
    firsts = min(pd.Timestamp(b.nrm.kpis['first']) for b in res.buildings)
    lasts = max(pd.Timestamp(b.nrm.kpis['last']) for b in res.buildings)
    cfg_rows = [(k, str(v)) for k, v in cfg.to_dict().items() if v not in ('', None)] + [('z threshold used', f'{cfg.z_effective:g}')]
    warnings = list(dict.fromkeys(res.warnings))
    if res.skipped:
        warnings.append('Skipped: ' + '; '.join(f'{k} ({v})' for k, v in list(res.skipped.items())[:6]))
    html = _env().from_string(TEMPLATE).render(
        title=source or 'report', source=source, generated=datetime.now().strftime('%d %b %Y %H:%M'), version=__version__,
        revision=source_revision(),
        model=res.model_info, demo=bool(res.model_info and res.model_info.get('is_demo')), warnings=warnings, s=s,
        period=f'{firsts:%d %b %Y} - {lasts:%d %b %Y}', lead=_lead(res, s), top=top, gcol=gcol, multi=len(res.buildings) > 1,
        portfolio_img=plots.portfolio(s['per_building']) if len(res.buildings) > 1 else '', buildings=bl,
        hidden_buildings=len(res.buildings) - len(shown), currency=cfg.currency, cfg=cfg, cfg_rows=cfg_rows)
    return html


# ------------------------------------------------------------------ files
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    return o


def _model_notice(res) -> str:
    if res.model_info and res.model_info.get('is_demo'):
        return 'DEMO MODEL: trained on synthetic data; not validated for real decisions.'
    if not res.model_info:
        return 'No trained model was used; statistical detection only.'
    return f"Model trained on {res.model_info.get('trained_on') or 'an unspecified dataset'}; site suitability is not established by this report."


def _analysis_warnings(res) -> str:
    return ' | '.join(dict.fromkeys(res.warnings))


def events_frame(res) -> pd.DataFrame:
    rows = [e.to_row() for e in res.events]
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['id', 'building', 'start', 'cause'])
    frame['model_is_demo'] = bool(res.model_info and res.model_info.get('is_demo'))
    frame['model_notice'] = _model_notice(res)
    frame['analysis_warnings'] = _analysis_warnings(res)
    frame['source_revision'] = source_revision()
    return frame


def write_outputs(res, out_dir, source: str = '', progress=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    if progress:
        progress('Building visual report')
    (out / 'report.html').write_text(build_html(res, source), encoding='utf-8')
    files['report'] = 'report.html'
    if progress:
        progress('Writing findings CSV')
    events_frame(res).to_csv(out / 'events.csv', index=False)
    files['events'] = 'events.csv'

    if progress:
        progress('Writing normal-pattern CSV')
    prof = []
    for b in res.buildings:
        n = b.nrm
        prof.append(pd.DataFrame({'building': b.name, 'day': np.repeat(DAY_NAMES, 24), 'hour': np.tile(np.arange(24), 7),
                      'expected_kwh': n.week_profile, 'normal_low_kwh': n.week_lower, 'normal_high_kwh': n.week_upper,
                      'model_is_demo': bool(res.model_info and res.model_info.get('is_demo')),
                                  'model_notice': _model_notice(res), 'analysis_warnings': _analysis_warnings(res),
                                  'source_revision': source_revision()}))
    pd.concat(prof).round(2).to_csv(out / 'normal_pattern.csv', index=False)
    files['normal_pattern'] = 'normal_pattern.csv'

    if progress:
        progress('Writing hourly export')
    total_rows = sum(len(b.hourly) for b in res.buildings if b.hourly is not None)
    if total_rows:
        hourly_path = out / 'hourly.csv.gz'
        notice = _model_notice(res)
        analysis_warnings = _analysis_warnings(res)
        revision = source_revision()
        with gzip.open(hourly_path, 'wt', encoding='utf-8', newline='') as stream:
            header = next(b.hourly for b in res.buildings if b.hourly is not None).iloc[:0].copy()
            header['model_is_demo'] = bool(res.model_info and res.model_info.get('is_demo'))
            header['model_notice'] = notice
            header['analysis_warnings'] = analysis_warnings
            header['source_revision'] = revision
            header.to_csv(stream, index=False)
            for b in res.buildings:
                h = b.hourly
                if h is None:
                    continue
                keep = None
                if total_rows > MAX_HOURLY_ROWS:
                    keep = np.zeros(len(h), bool)
                    for e in b.events:
                        keep[max(0, e.i0 - 24): e.i1 + 25] = True
                for start in range(0, len(h), 100_000):
                    end = min(start + 100_000, len(h))
                    chunk = h.iloc[start:end]
                    if keep is not None:
                        chunk = chunk.loc[keep[start:end]]
                        if chunk.empty:
                            continue
                    chunk = chunk.copy()
                    for c in ('meter_reading', 'expected_kwh', 'normal_low_kwh', 'normal_high_kwh', 'z', 'model_score'):
                        chunk[c] = chunk[c].round(3)
                    chunk['model_is_demo'] = bool(res.model_info and res.model_info.get('is_demo'))
                    chunk['model_notice'] = notice
                    chunk['analysis_warnings'] = analysis_warnings
                    chunk['source_revision'] = revision
                    chunk.to_csv(stream, index=False, header=False)
                b.hourly = None
        files['hourly'] = 'hourly.csv.gz'
    else:
        for b in res.buildings:
            b.hourly = None

    if progress:
        progress('Writing summary JSON')
    s = res.summary
    summary = {
        'tool_version': __version__, 'generated': datetime.now().isoformat(timespec='seconds'), 'source_file': source,
        'source_revision': source_revision(),
        'seconds': round(res.seconds, 1),
        'headline': {k: s[k] for k in ('buildings', 'events', 'low_confidence_events', 'total_kwh', 'avoidable_kwh',
                                       'avoidable_pct', 'avoidable_cost', 'regime_changes', 'by_severity', 'by_group', 'by_cause')},
        'warnings': list(dict.fromkeys(res.warnings)), 'notes': res.notes, 'skipped': res.skipped, 'mapping': res.mapping,
        'config': res.cfg.to_dict(), 'model': res.model_info,
        'buildings': [{'name': b.name, 'kpis': b.nrm.kpis,
                       'period_start': str(b.nrm.kpis['first']), 'period_end': str(b.nrm.kpis['last']),
                       'regime_changes': [{'date': x['date'], 'pct': x['pct'], 'before_kwh': x['before_kwh'], 'after_kwh': x['after_kwh']} for x in b.nrm.level_shifts],
                       'data_quality': b.quality, 'findings': sum(e.confidence != 'low' for e in b.events),
                       'low_confidence_alerts': sum(e.confidence == 'low' for e in b.events)} for b in res.buildings],
        'events': [e.to_row() for e in res.events if e.confidence != 'low'],
        'files': files,
    }
    (out / 'summary.json').write_text(json.dumps(_jsonable(summary), indent=2), encoding='utf-8')
    files['summary'] = 'summary.json'
    return files
