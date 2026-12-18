from __future__ import annotations

import base64
import html
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from energy_auditor import demo, plots
from energy_auditor.audit import run_audit
from energy_auditor.causes import GROUPS
from energy_auditor.cli import load_model
from energy_auditor.config import AuditConfig, ConfigError
from energy_auditor.ingest import IngestError
from energy_auditor.model import ModelError
from energy_auditor.report import events_frame, source_revision, write_outputs


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_ROWS = 6_000_000

SEVERITY_BADGE = {
    'high': ('#B91C1C', '#FEF2F2', '#FECACA'),
    'medium': ('#B45309', '#FFFBEB', '#FDE68A'),
    'low': ('#475569', '#F1F5F9', '#E2E8F0'),
}

EXPORT_META = {
    'report': ('Audit Report (HTML)', 'HTML', 'Self-contained executive report with charts, normal patterns, and checklists.'),
    'events': ('Findings & Alerts (CSV)', 'CSV', 'Every abnormal period and low-confidence alert with metrics and evidence.'),
    'normal_pattern': ('Normal Weekly Pattern (CSV)', 'CSV', '168-hour baseline profile and normal bounds for each building.'),
    'hourly': ('Hourly Annotated Series (CSV.GZ)', 'GZ', 'Complete hourly time series with expected values, z-scores, and flags.'),
    'summary': ('Audit Summary (JSON)', 'JSON', 'Machine-readable portfolio totals, KPIs, data quality, and settings.'),
}


st.set_page_config(page_title='Energy Auditor', page_icon='⚡', layout='wide')
BUILD_REVISION = source_revision()


@st.cache_resource
def get_model():
    return load_model()


def clear_previous_audit() -> None:
    st.session_state.pop('audit', None)


def build_config(values: dict) -> AuditConfig:
    return AuditConfig.from_mapping({**values, 'max_rows': MAX_ROWS})


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _html_block(markup: str) -> None:
    compact = '\n'.join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _fmt_bytes(size: int) -> str:
    if size < 1024:
        return f'{size} B'
    if size < 1024 * 1024:
        return f'{size / 1024:.1f} KB'
    return f'{size / (1024 * 1024):.2f} MB'


def _chart_bytes(audit: dict, key: str, builder: Callable[[], str]) -> bytes:
    charts = audit.setdefault('charts', {})
    if key not in charts:
        charts[key] = base64.b64decode(builder())
    return charts[key]


def _inject_css() -> None:
    _html_block(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        [data-testid="stSidebarContent"] {
            padding-top: 1.25rem;
        }
        .ea-hero {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F766E;
            border-radius: 14px;
            padding: 1.25rem 1.45rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
        }
        .ea-hero-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem 1rem;
        }
        .ea-title {
            font-size: 1.75rem;
            font-weight: 760;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0;
            line-height: 1.2;
        }
        .ea-sub {
            color: #475569;
            font-size: 0.96rem;
            margin: 0.35rem 0 0;
            line-height: 1.45;
        }
        .ea-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
        }
        .ea-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid #E2E8F0;
            background: #F8FAFC;
            color: #334155;
            text-decoration: none;
            white-space: nowrap;
        }
        .ea-pill-teal {
            background: #F0FDFA;
            border-color: #99F6E4;
            color: #0F766E;
        }
        a.ea-pill:hover {
            border-color: #0F766E;
            color: #0F766E;
        }
        .ea-notice {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 10px;
            padding: 0.78rem 1rem;
            color: #78350F;
            font-size: 0.87rem;
            line-height: 1.48;
            margin-bottom: 1rem;
        }
        .ea-notice strong {
            color: #713F12;
        }
        .ea-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.75rem;
            margin: 0.5rem 0 0.75rem;
        }
        .ea-step {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .ea-step-num {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #0F766E;
            margin-bottom: 0.2rem;
        }
        .ea-step-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.2rem;
        }
        .ea-step-desc {
            font-size: 0.82rem;
            color: #64748B;
            line-height: 1.4;
        }
        .ea-sidebar-sec {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin: 0.85rem 0 0.35rem;
            padding-top: 0.65rem;
            border-top: 1px solid #E2E8F0;
        }
        .ea-sidebar-sec:first-child {
            margin-top: 0.15rem;
            padding-top: 0;
            border-top: none;
        }
        .ea-run-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem 1rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            margin: 0.25rem 0 0.85rem;
        }
        .ea-run-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
        }
        .ea-run-meta {
            font-size: 0.82rem;
            color: #64748B;
            font-variant-numeric: tabular-nums;
        }
        .ea-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.75rem;
            margin: 0.5rem 0 0.95rem;
        }
        .ea-kpi {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .ea-kpi-accent {
            border-top: 3px solid #0F766E;
        }
        .ea-kpi-warn {
            border-top: 3px solid #D9480F;
        }
        .ea-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .ea-kpi-value {
            font-size: 1.42rem;
            font-weight: 750;
            color: #0F172A;
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
        }
        .ea-kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }
        .ea-group-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.7rem;
            margin: 0.5rem 0 0.9rem;
        }
        .ea-group-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        .ea-group-name {
            font-size: 0.82rem;
            font-weight: 650;
            color: #1E293B;
            margin-bottom: 0.2rem;
        }
        .ea-group-stats {
            font-size: 0.84rem;
            color: #475569;
            font-variant-numeric: tabular-nums;
        }
        .ea-finding-head {
            border-left: 4px solid #CBD5E1;
            padding-left: 0.85rem;
            margin-bottom: 0.5rem;
        }
        .ea-finding-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }
        .ea-id {
            font-weight: 800;
            font-size: 0.88rem;
            background: #F1F5F9;
            color: #0F172A;
            border-radius: 6px;
            padding: 0.12rem 0.5rem;
            font-variant-numeric: tabular-nums;
        }
        .ea-chip {
            display: inline-block;
            color: #FFFFFF;
            border-radius: 999px;
            padding: 0.14rem 0.6rem;
            font-size: 0.76rem;
            font-weight: 650;
        }
        .ea-sev {
            display: inline-block;
            border-radius: 999px;
            padding: 0.12rem 0.55rem;
            font-size: 0.74rem;
            font-weight: 700;
            border: 1px solid transparent;
        }
        .ea-tag {
            display: inline-block;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            color: #475569;
            border-radius: 999px;
            padding: 0.1rem 0.5rem;
            font-size: 0.73rem;
        }
        .ea-finding-sum {
            font-size: 0.94rem;
            color: #0F172A;
            margin: 0.2rem 0 0.5rem;
            line-height: 1.45;
        }
        .ea-facts {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem 1.25rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.5rem 0.8rem;
            font-size: 0.82rem;
            color: #475569;
            font-variant-numeric: tabular-nums;
        }
        .ea-facts b {
            color: #0F172A;
        }
        .ea-driver-row {
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            border-radius: 8px;
            padding: 0.55rem 0.85rem;
            font-size: 0.84rem;
            color: #134E4A;
            margin-top: 0.5rem;
        }
        .ea-export-meta {
            margin-bottom: 0.45rem;
        }
        .ea-export-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.25rem;
        }
        .ea-export-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.3;
        }
        .ea-export-desc {
            font-size: 0.81rem;
            color: #64748B;
            line-height: 1.38;
            min-height: 3.35rem;
        }
        .ea-footer {
            margin-top: 1.5rem;
            padding-top: 0.9rem;
            border-top: 1px solid #E2E8F0;
            font-size: 0.8rem;
            color: #64748B;
            line-height: 1.5;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 0.95rem;
            font-weight: 600;
        }
        </style>
        """
    )


def _render_hero() -> None:
    if BUILD_REVISION == 'unavailable':
        commit_badge = '<span class="ea-pill">Commit unavailable</span>'
    else:
        url = f'https://github.com/IT24100917/energy-anomaly-auditor/commit/{_esc(BUILD_REVISION)}'
        commit_badge = f'<a class="ea-pill" href="{url}" target="_blank" rel="noopener noreferrer">Commit {_esc(BUILD_REVISION)}</a>'

    _html_block(
        f"""
        <div class="ea-hero">
            <div class="ea-hero-top">
                <div>
                    <h1 class="ea-title">⚡ Energy Auditor</h1>
                    <p class="ea-sub">A building-specific normal pattern, abnormal periods, and practical inspection leads.</p>
                </div>
                <div class="ea-badges">
                    <span class="ea-pill ea-pill-teal">3-Step Meter Audit</span>
                    {commit_badge}
                </div>
            </div>
        </div>
        <div class="ea-notice">
            <strong>Demonstration Notice:</strong> The bundled detection model is trained on synthetic data.
            This is a demonstration, not a basis for real decisions. Do not upload confidential meter data
            unless your organization has approved processing it on Streamlit Community Cloud.
        </div>
        """
    )


def _render_sidebar() -> tuple[dict, bool]:
    with st.sidebar:
        st.header('Audit settings')
        st.markdown('<div class="ea-sidebar-sec">Detection engine</div>', unsafe_allow_html=True)
        detector = st.selectbox(
            'Detector',
            ['hybrid', 'statistical', 'model'],
            help='Hybrid combines the model and the building-specific statistical check.',
        )
        sensitivity = st.selectbox('Sensitivity', ['balanced', 'strict', 'sensitive'])

        with st.expander('Weak model-only alert labels'):
            weak_alert_max_z = st.number_input(
                'Maximum mean |z| to label near-normal',
                min_value=0.0,
                max_value=20.0,
                value=2.0,
                step=0.5,
            )
            weak_alert_ratio_tolerance = st.number_input(
                'Maximum ratio difference from 1.0',
                min_value=0.0,
                max_value=1.0,
                value=0.10,
                step=0.05,
                format='%.2f',
            )
        with st.expander('Short reduction policy'):
            stat_min_run_h = st.number_input(
                'Minimum consecutive statistical-alert hours',
                min_value=1,
                max_value=48,
                value=2,
                step=1,
                help='Default: at least two consecutive hours must exceed the selected sensitivity threshold.',
            )
            stat_single_hour_z = st.number_input(
                'Single-hour extreme threshold (|z|)',
                min_value=1.5,
                max_value=20.0,
                value=8.0,
                step=0.5,
                help='Default: a single hour is flagged statistically only at this extreme deviation or above.',
            )

        st.markdown('<div class="ea-sidebar-sec">Meter file & calendar</div>', unsafe_allow_html=True)
        unit = st.selectbox('Reading unit', ['kwh', 'wh', 'mwh', 'kw', 'w', 'mw'])
        reading_type = st.selectbox('Reading type', ['auto', 'interval', 'cumulative'])
        date_order = st.selectbox('Ambiguous date order', ['auto', 'dmy', 'mdy'])
        holiday_country = st.text_input('Holiday country code', value='LK', max_chars=2)

        with st.expander('Column & building overrides'):
            building_name = st.text_input('Building name (optional)')
            timestamp_col = st.text_input('Timestamp column (optional)')
            value_col = st.text_input('Reading column (optional)')
            building_col = st.text_input('Building/meter column (optional)')

        st.markdown('<div class="ea-sidebar-sec">Cost valuation</div>', unsafe_allow_html=True)
        include_cost = st.checkbox('Calculate estimated cost')
        c1, c2 = st.columns([2, 1])
        with c1:
            tariff = st.number_input(
                'Tariff per kWh',
                min_value=0.0,
                value=45.0,
                step=1.0,
                disabled=not include_cost,
            )
        with c2:
            currency = st.text_input(
                'Currency',
                value='LKR',
                max_chars=8,
                disabled=not include_cost,
            )

        st.markdown('')
        sidebar_submit = st.button('Analyze uploaded file', key='sidebar_analyze', width='stretch')

    settings = {
        'detector': detector,
        'sensitivity': sensitivity,
        'unit': unit,
        'reading_type': reading_type,
        'date_order': date_order,
        'holiday_country': holiday_country,
        'building_name': building_name,
        'timestamp_col': timestamp_col,
        'value_col': value_col,
        'building_col': building_col,
        'tariff_per_kwh': tariff if include_cost else None,
        'currency': currency,
        'weak_alert_max_z': weak_alert_max_z,
        'weak_alert_ratio_tolerance': weak_alert_ratio_tolerance,
        'stat_min_run_h': stat_min_run_h,
        'stat_single_hour_z': stat_single_hour_z,
    }
    return settings, sidebar_submit


def run_and_store(source: bytes, filename: str, cfg: AuditConfig) -> None:
    model = get_model()
    with st.status(f'Running energy audit on {filename}...', expanded=True) as status:
        status_line = st.empty()

        def on_progress(message: str) -> None:
            status_line.caption(f'Current step: {message}')

        try:
            result = run_audit(source, filename, cfg, model, progress=on_progress)
            status_line.caption('Current step: Building visual report and downloadable exports...')
            with tempfile.TemporaryDirectory() as output_dir:
                files = write_outputs(result, output_dir, filename)
                downloads = {
                    key: (name, (Path(output_dir) / name).read_bytes())
                    for key, name in files.items()
                }
        except Exception:
            status.update(label='Audit could not be completed', state='error', expanded=False)
            raise

        st.session_state['audit'] = {
            'summary': result.summary,
            'warnings': list(dict.fromkeys(result.warnings)),
            'notes': list(result.notes),
            'model_info': result.model_info,
            'downloads': downloads,
            'events': events_frame(result),
            'buildings': result.buildings,
            'event_objs': result.events,
            'charts': {},
            'filename': filename,
            'generated': datetime.now().astimezone().isoformat(timespec='minutes'),
            'config': cfg.to_dict(),
        }
        status.update(label=f'Audit complete — {result.summary["events"]} findings across {result.summary["buildings"]} building(s)', state='complete', expanded=False)


def _render_kpis(audit: dict) -> None:
    summary = audit['summary']
    cfg = audit['config']
    high_cnt = summary['by_severity'].get('high', 0)
    shifts = summary.get('regime_changes', 0)

    cards = [
        (
            'Buildings',
            f"{summary['buildings']:,}",
            f"{shifts} level shift{'s' if shifts != 1 else ''} detected" if shifts else 'No lasting level shifts',
            'ea-kpi-accent',
        ),
        (
            'Abnormal periods',
            f"{summary['events']:,}",
            f"{high_cnt} high severity · {summary.get('low_confidence_events', 0)} low-conf."
            if high_cnt else f"{summary.get('low_confidence_events', 0)} low-confidence alerts",
            'ea-kpi-accent',
        ),
        (
            'Total use',
            f"{summary['total_kwh']:,.0f} kWh",
            'Measured across active meter span',
            'ea-kpi-accent',
        ),
        (
            'Possible-waste excess',
            f"{summary['avoidable_kwh']:,.0f} kWh",
            f"{summary.get('avoidable_pct', 0.0):.1f}% of total consumption",
            'ea-kpi-warn' if summary['avoidable_kwh'] > 0 else 'ea-kpi-accent',
        ),
    ]
    if cfg.get('tariff_per_kwh') is not None:
        cost = summary['avoidable_cost'] or 0.0
        cards.append((
            'Est. value (possible waste)',
            f"{_esc(cfg['currency'])} {cost:,.2f}",
            f"At {cfg['tariff_per_kwh']:g} {_esc(cfg['currency'])}/kWh",
            'ea-kpi-warn' if cost > 0 else 'ea-kpi-accent',
        ))

    html_cards = ''.join(
        f"""
        <div class="ea-kpi {cls}">
            <div class="ea-kpi-label">{_esc(label)}</div>
            <div class="ea-kpi-value">{value}</div>
            <div class="ea-kpi-sub">{sub}</div>
        </div>
        """
        for label, value, sub, cls in cards
    )
    _html_block(f'<div class="ea-kpi-grid">{html_cards}</div>')
    if cfg.get('tariff_per_kwh') is not None:
        st.caption('Event CSV value deltas use signed kWh difference × tariff; negative amounts are not verified savings or bill amounts.')


def _render_overview_tab(audit: dict) -> None:
    summary = audit['summary']
    per_building = pd.DataFrame(summary['per_building'])

    by_group = summary.get('by_group', {})
    group_cards = []
    for key, (label, color) in GROUPS.items():
        stats = by_group.get(key)
        if not stats:
            continue
        if key == 'unknown' and stats['events'] == 0:
            continue
        group_cards.append(
            f"""
            <div class="ea-group-card" style="border-left-color:{_esc(color)}">
                <div class="ea-group-name">{_esc(label)}</div>
                <div class="ea-group-stats">
                    <b>{stats['events']}</b> finding{'s' if stats['events'] != 1 else ''}
                    · {stats['hours']:,} h · {stats['excess_kwh']:+,.0f} kWh
                </div>
            </div>
            """
        )
    if group_cards:
        _html_block(f'<div class="ea-group-grid">{"".join(group_cards)}</div>')

    if len(summary['per_building']) > 1:
        with st.container(border=True):
            st.markdown('**Possible avoidable consumption by building**')
            png = _chart_bytes(audit, 'portfolio', lambda: plots.portfolio(summary['per_building']))
            st.image(png, width='stretch')

    if not per_building.empty:
        st.markdown('**Buildings summary**')
        display_df = per_building.rename(columns={'period_start': 'data_start', 'period_end': 'data_end'}).copy()
        display_df['avoidable_kwh'] = display_df['avoidable_kwh'].round(0)
        display_df['total_kwh'] = display_df['total_kwh'].round(0)
        st.dataframe(
            display_df,
            width='stretch',
            hide_index=True,
            column_order=[
                'building', 'events', 'high', 'avoidable_kwh', 'total_kwh',
                'abnormal_hours', 'coverage_pct', 'regime_changes', 'low_confidence',
                'data_start', 'data_end',
            ],
            column_config={
                'building': st.column_config.TextColumn('Building'),
                'events': st.column_config.NumberColumn('Findings', format='%d'),
                'high': st.column_config.NumberColumn('High Sev.', format='%d'),
                'avoidable_kwh': st.column_config.NumberColumn('Above Normal (kWh)', format='localized'),
                'total_kwh': st.column_config.NumberColumn('Total (kWh)', format='localized'),
                'abnormal_hours': st.column_config.NumberColumn('Abnormal (h)', format='localized'),
                'coverage_pct': st.column_config.ProgressColumn('Coverage', format='%.1f%%', min_value=0, max_value=100),
                'regime_changes': st.column_config.NumberColumn('Level Shifts', format='%d'),
                'low_confidence': st.column_config.NumberColumn('Low-Conf.', format='%d'),
                'data_start': st.column_config.TextColumn('Data Start'),
                'data_end': st.column_config.TextColumn('Data End'),
            },
        )


def _format_event_table(df: pd.DataFrame, has_cost: bool, is_alert: bool = False) -> tuple[pd.DataFrame, list[str], dict]:
    out = df.copy()
    if 'excess_kwh' in out.columns:
        out['excess_kwh'] = out['excess_kwh'].round(0)
    if 'actual_kwh' in out.columns:
        out['actual_kwh'] = out['actual_kwh'].round(0)
    if 'expected_kwh' in out.columns:
        out['expected_kwh'] = out['expected_kwh'].round(0)
    if 'start' in out.columns:
        out['start'] = out['start'].astype(str).str.slice(0, 16)
    if is_alert and 'alert_assessment' in out.columns:
        out['alert_assessment'] = out['alert_assessment'].astype(str).str.replace('_', ' ').str.title()

    if is_alert:
        order = ['id', 'building', 'cause_label', 'alert_assessment', 'start', 'duration_h',
                 'mean_abs_z', 'ratio_vs_normal', 'excess_kwh', 'model_peak_score', 'alert_assessment_note']
    else:
        order = ['id', 'building', 'cause_label', 'severity', 'confidence', 'start', 'duration_h',
                 'abnormal_hours', 'ratio_vs_normal', 'excess_kwh']
        if has_cost:
            order.append('cost')
        order.extend(['detected_by', 'summary'])

    order = [c for c in order if c in out.columns]
    config = {
        'id': st.column_config.TextColumn('ID', width='small'),
        'building': st.column_config.TextColumn('Building'),
        'cause_label': st.column_config.TextColumn('Pattern'),
        'severity': st.column_config.TextColumn('Severity', width='small'),
        'confidence': st.column_config.TextColumn('Confidence', width='small'),
        'alert_assessment': st.column_config.TextColumn('Assessment'),
        'start': st.column_config.TextColumn('Start'),
        'duration_h': st.column_config.NumberColumn('Hours', format='%d'),
        'abnormal_hours': st.column_config.NumberColumn('Abnormal (h)', format='%d'),
        'mean_abs_z': st.column_config.NumberColumn('Mean |z|', format='%.1f'),
        'ratio_vs_normal': st.column_config.NumberColumn('vs Normal', format='%.2fx'),
        'excess_kwh': st.column_config.NumberColumn('kWh Diff', format='localized'),
        'cost': st.column_config.NumberColumn('Est. Value', format='localized'),
        'model_peak_score': st.column_config.NumberColumn('Model Score', format='%.2f'),
        'detected_by': st.column_config.TextColumn('Found By'),
        'summary': st.column_config.TextColumn('Summary', width='large'),
        'alert_assessment_note': st.column_config.TextColumn('Note', width='large'),
    }
    return out, order, config


def _render_finding_card(audit: dict, event_obj, building_map: dict, currency: str, expanded_default: bool) -> None:
    group_label, group_color = GROUPS.get(event_obj.group, ('Unclear', '#868E96'))
    sev_fg, sev_bg, sev_border = SEVERITY_BADGE.get(event_obj.severity, SEVERITY_BADGE['low'])
    tags_html = ''.join(f'<span class="ea-tag">{_esc(t)}</span>' for t in event_obj.tags)
    cost_fact = (
        f'<span>Est. value delta <b>{_esc(currency)} {event_obj.cost:+,.2f}</b></span>'
        if event_obj.cost is not None else ''
    )

    with st.container(border=True):
        _html_block(
            f"""
            <div class="ea-finding-head" style="border-left-color:{_esc(group_color)}">
                <div class="ea-finding-top">
                    <span class="ea-id">{_esc(event_obj.id)}</span>
                    <span class="ea-chip" style="background:{_esc(group_color)}">{_esc(event_obj.cause_label)}</span>
                    <span class="ea-sev" style="color:{sev_fg};background:{sev_bg};border-color:{sev_border}">{_esc(event_obj.severity.title())} severity</span>
                    <span class="ea-tag">{_esc(event_obj.building)}</span>
                    <span class="ea-tag">{_esc(event_obj.confidence)} confidence · match: {_esc(event_obj.match)} · via {_esc(event_obj.detected_by)}</span>
                    {tags_html}
                </div>
                <div class="ea-finding-sum">{_esc(event_obj.summary)}</div>
                <div class="ea-facts">
                    <span>Actual <b>{event_obj.actual_kwh:,.0f}</b> kWh</span>
                    <span>Expected <b>{event_obj.expected_kwh:,.0f}</b> kWh</span>
                    <span>Difference <b>{event_obj.excess_kwh:+,.0f}</b> kWh</span>
                    <span>Ratio <b>{event_obj.ratio:.2f}×</b></span>
                    <span>Abnormal hours <b>{event_obj.n_abnormal}</b> of {event_obj.n_hours}</span>
                    {cost_fact}
                </div>
            </div>
            """
        )

        with st.expander(f'Inspect context chart, causes & checklist ({event_obj.id})', expanded=expanded_default):
            b_obj = building_map.get(event_obj.building)
            if b_obj is not None:
                png = _chart_bytes(
                    audit,
                    f'event:{event_obj.id}',
                    lambda bo=b_obj, eo=event_obj: plots.event_zoom(bo, eo),
                )
                st.image(png, width='stretch')

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('**What the data shows**')
                for item in event_obj.evidence:
                    st.markdown(f'- {item}')
            with c2:
                st.markdown('**Usual causes of this pattern**')
                st.caption(event_obj.meaning)
                for item in event_obj.likely:
                    st.markdown(f'- {item}')
            with c3:
                st.markdown('**What to check**')
                for idx, item in enumerate(event_obj.checks, 1):
                    st.markdown(f'{idx}. {item}')

            if event_obj.drivers:
                parts = ', '.join(f"{_esc(d['text'])} ({d['share']:.0%})" for d in event_obj.drivers)
                st.markdown(
                    f'<div class="ea-driver-row"><b>Why the trained model flagged it:</b> {parts}.</div>',
                    unsafe_allow_html=True,
                )
            elif event_obj.detected_by == 'statistical':
                extra = f' (highest {event_obj.model_peak:.2f})' if event_obj.model_peak is not None else ''
                st.markdown(
                    f'<div class="ea-driver-row"><b>Found by normal-pattern check only.</b> '
                    f'Model score stayed below threshold{_esc(extra)}.</div>',
                    unsafe_allow_html=True,
                )


def _render_findings_tab(audit: dict) -> None:
    events = audit['events']
    event_objs = audit.get('event_objs', [])
    buildings = audit.get('buildings', [])
    building_map = {b.name: b for b in buildings}
    has_cost = audit['config'].get('tariff_per_kwh') is not None
    currency = audit['config'].get('currency', 'LKR')

    if events.empty:
        st.info('No abnormal periods or alerts were recorded for this meter file.')
        return

    primary_events = events[events['confidence'] != 'low']
    alerts = events[events['confidence'] == 'low']
    primary_objs = [e for e in event_objs if e.confidence != 'low']

    if primary_events.empty:
        st.info('No abnormal periods supported by the building-specific normal pattern were found.')
    else:
        f1, f2, f3, f4 = st.columns([1.8, 1.15, 1.7, 1.45])
        with f1:
            bld_choices = ['All buildings'] + sorted({e.building for e in primary_objs})
            sel_bld = st.selectbox('Building', bld_choices, key='flt_bld')
        with f2:
            sev_choices = ['All', 'High', 'Medium', 'Low']
            sel_sev = st.selectbox('Severity', sev_choices, key='flt_sev')
        with f3:
            grp_present = sorted({e.group for e in primary_objs})
            grp_labels = {'All groups': None, **{GROUPS[g][0]: g for g in grp_present if g in GROUPS}}
            sel_grp = st.selectbox('Pattern group', list(grp_labels.keys()), key='flt_grp')
        with f4:
            view_mode = st.radio('View', ['Cards', 'Table'], horizontal=True, key='findings_view')

        filtered_objs = [
            e for e in primary_objs
            if (sel_bld == 'All buildings' or e.building == sel_bld)
            and (sel_sev == 'All' or e.severity == sel_sev.lower())
            and (grp_labels[sel_grp] is None or e.group == grp_labels[selGrp])
        ]

        st.caption(f'Showing {len(filtered_objs)} of {len(primary_objs)} finding(s), ranked by kWh difference from normal.')

        if not filtered_objs:
            st.info('No findings match the selected filters.')
        elif view_mode == 'Cards':
            for idx, ev in enumerate(filtered_objs):
                _render_finding_card(audit, ev, building_map, currency, expanded_default=(idx == 0))
        else:
            ids = {e.id for e in filtered_objs}
            sub_df = primary_events[primary_events['id'].isin(ids)]
            formatted, order, col_cfg = _format_event_table(sub_df, has_cost=has_cost, is_alert=False)
            st.dataframe(formatted, width='stretch', hide_index=True, column_order=order, column_config=col_cfg)

    st.info(
        f"Event periods can be wider than the planted anomaly: flagged hours separated by up to "
        f"{audit['config']['merge_gap_h']} unflagged hours are grouped. Edges can extend up to 6 hours while "
        "the deviation remains at least half the detection threshold; repeated events of the same pattern may also be combined. "
        "CSV start/end and duration describe the full reported window; abnormal_hours and the actual/expected totals describe included event hours."
    )

    weak_alerts = alerts[alerts['alert_assessment'] == 'weak_non_actionable']
    review_alerts = alerts[alerts['alert_assessment'] != 'weak_non_actionable']
    if not review_alerts.empty:
        with st.expander(f'{len(review_alerts)} low-confidence alerts to review'):
            formatted, order, col_cfg = _format_event_table(review_alerts, has_cost=has_cost, is_alert=True)
            st.dataframe(formatted, width='stretch', hide_index=True, column_order=order, column_config=col_cfg)
    if not weak_alerts.empty:
        with st.expander(f'{len(weak_alerts)} weak, near-normal alerts (non-actionable candidates)'):
            st.caption('Retained for transparency. Adjust the z-score and ratio cutoffs in Audit settings; these alerts should not prompt action on their own.')
            formatted, order, col_cfg = _format_event_table(weak_alerts, has_cost=has_cost, is_alert=True)
            st.dataframe(formatted, width='stretch', hide_index=True, column_order=order, column_config=col_cfg)


def _render_patterns_tab(audit: dict) -> None:
    buildings = audit.get('buildings', [])
    if not buildings:
        st.info('No building pattern data is available.')
        return

    names = [b.name for b in buildings]
    selected_name = st.selectbox('Select building to inspect', names, key='pattern_building_sel') if len(names) > 1 else names[0]
    b = next(item for item in buildings if item.name == selected_name)
    k = b.nrm.kpis
    q = b.quality

    holiday_note = q.get('holiday_note', '')
    st.caption(
        f"Learned from {k['days']:.0f} days ({q['coverage_pct']:.1f}% valid hourly readings). "
        + (holiday_note if holiday_note else '')
    )

    cards = [
        ('Base load', f"{k['base_load_kwh']:,.0f} kWh/h", 'Quietest hours (10th pct.)'),
        ('Typical peak', f"{k['peak_load_kwh']:,.0f} kWh/h", 'Busy hours (95th pct.)'),
        ('Load factor', f"{k['load_factor']:.2f}" if k['load_factor'] is not None else '-', 'Average / peak ratio'),
        ('Weekend vs weekday', f"{k['weekend_vs_weekday'] * 100:.0f}%" if k['weekend_vs_weekday'] is not None else '-', 'Relative weekend level'),
        ('Average daily use', f"{k['avg_daily_kwh']:,.0f} kWh" if k['avg_daily_kwh'] is not None else '-', 'Mean daily consumption'),
    ]
    if k.get('seasonal_swing_pct') is not None:
        cards.append(('Seasonal swing', f"{k['seasonal_swing_pct']:.0f}%", 'Slow level min-to-max'))

    html_cards = ''.join(
        f"""
        <div class="ea-kpi ea-kpi-accent">
            <div class="ea-kpi-label">{_esc(lbl)}</div>
            <div class="ea-kpi-value">{_esc(val)}</div>
            <div class="ea-kpi-sub">{_esc(sub)}</div>
        </div>
        """
        for lbl, val, sub in cards
    )
    _html_block(f'<div class="ea-kpi-grid">{html_cards}</div>')

    main_events = [e for e in b.events if e.confidence != 'low']
    with st.container(border=True):
        st.markdown(
            '**Full timeline with flagged abnormal periods**'
            if main_events else '**Full period: actual vs expected normal range**'
        )
        png_tl = _chart_bytes(audit, f'timeline:{b.name}', lambda bo=b, evs=main_events: plots.timeline(bo, evs))
        st.image(png_tl, width='stretch')

    with st.container(border=True):
        st.markdown('**Typical week (solid line) and normal range (shaded band)**')
        png_wk = _chart_bytes(audit, f'week:{b.name}', lambda bo=b: plots.typical_week(bo.nrm))
        st.image(png_wk, width='stretch')

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown('**Load by day and hour**')
            png_hm = _chart_bytes(audit, f'heat:{b.name}', lambda bo=b: plots.heatmap(bo.nrm))
            st.image(png_hm, width='stretch')
    with c2:
        with st.container(border=True):
            st.markdown('**Long-term normal level vs typical (%)**')
            png_lv = _chart_bytes(audit, f'level:{b.name}', lambda bo=b: plots.level(bo.nrm))
            st.image(png_lv, width='stretch')

    op_col, qual_col = st.columns(2)
    with op_col:
        with st.container(border=True):
            st.markdown('**Normally busy operating hours**')
            op_df = pd.DataFrame([{'Day': day, 'Normally busy hours': hours} for day, hours in k['operating_hours'].items()])
            st.dataframe(op_df, width='stretch', hide_index=True)
    with qual_col:
        with st.container(border=True):
            st.markdown('**Data quality & regime shifts**')
            st.markdown(
                f"- **Coverage:** `{q['coverage_pct']:.1f}%` ({q['valid_hours']:,} valid of {q['expected_hours']:,} hourly slots; {q['missing_hours']:,} missing)\n"
                f"- **Zero readings:** `{q['zero_hours']:,}` · **Negative:** `{q['negative_hours']:,}` · **Exact repeats:** `{q['repeat_share_pct']:.1f}%`"
            )
            if b.nrm.level_shifts:
                for sh in b.nrm.level_shifts:
                    st.markdown(
                        f"- **Level shift ({sh['date']:%d %b %Y}):** `{sh['before_kwh']:,.0f}` → `{sh['after_kwh']:,.0f} kWh/h` (`{sh['pct']:+.0f}%`)"
                    )
            if q['gaps_ge_6h']:
                gaps_txt = ', '.join(f"{g['start'][:13]} ({g['hours']} h)" for g in q['gaps_ge_6h'][:4])
                st.caption(f'Longest gaps (≥ 6 h): {gaps_txt}')


def _render_exports_tab(audit: dict) -> None:
    mime_types = {
        'report': 'text/html',
        'events': 'text/csv',
        'normal_pattern': 'text/csv',
        'hourly': 'application/gzip',
        'summary': 'application/json',
    }
    items = list(audit['downloads'].items())
    for start in range(0, len(items), 3):
        row_items = items[start:start + 3]
        cols = st.columns(len(row_items))
        for col, (key, (fname, data)) in zip(cols, row_items):
            title, ext_badge, desc = EXPORT_META.get(
                key, (key.replace('_', ' ').title(), 'FILE', 'Audit output artifact.')
            )
            with col:
                with st.container(border=True):
                    _html_block(
                        f"""
                        <div class="ea-export-meta">
                            <div class="ea-export-top">
                                <span class="ea-export-title">{_esc(title)}</span>
                                <span class="ea-pill">{_esc(ext_badge)} · {_esc(_fmt_bytes(len(data)))}</span>
                            </div>
                            <div class="ea-export-desc">{_esc(desc)}</div>
                        </div>
                        """
                    )
                    btn_labels = {
                        'report': 'Download Report',
                        'events': 'Download Events',
                        'normal_pattern': 'Download Baseline',
                        'hourly': 'Download Hourly',
                        'summary': 'Download Summary',
                    }
                    st.download_button(
                        btn_labels.get(key, f'Download {key.replace("_", " ").title()}'),
                        data,
                        file_name=fname,
                        mime=mime_types.get(key, 'application/octet-stream'),
                        key=f'dl_{key}',
                        width='stretch',
                    )

    if 'report' in audit['downloads']:
        st.markdown('**Interactive report preview**')
        report_html = audit['downloads']['report'][1].decode('utf-8', errors='replace')
        with st.container(border=True):
            components.html(report_html, height=760, scrolling=True)


def _render_results(audit: dict) -> None:
    summary = audit['summary']
    run_config = AuditConfig.from_mapping(audit['config'])
    starts = [row['period_start'] for row in summary['per_building']]
    ends = [row['period_end'] for row in summary['per_building']]
    coverage = [row['coverage_pct'] for row in summary['per_building']]
    window_str = f'{min(starts)} to {max(ends)}' if starts and ends else '-'
    cov_str = f'{min(coverage):.1f}%–{max(coverage):.1f}%' if coverage else '-'

    _html_block(
        f"""
        <div class="ea-run-bar">
            <div class="ea-run-title">📄 {_esc(audit['filename'])}</div>
            <div class="ea-run-meta">
                Analyzed {_esc(audit['generated'])} · Window {_esc(window_str)} · Coverage {_esc(cov_str)}
            </div>
        </div>
        """
    )

    for warning in audit['warnings']:
        if 'MODEL SCALE WARNING:' in warning:
            st.error(warning)
        else:
            st.warning(warning)

    _render_kpis(audit)

    if audit['model_info'] and audit['model_info'].get('is_demo'):
        st.error('DEMO MODEL: model-based alerts are synthetic-data demonstrations. Validate the tool on a pilot before relying on findings.')

    with st.expander('Coverage denominator & short-reduction policy for this run'):
        st.markdown(
            f"- **Data window:** `{window_str}` (coverage `{cov_str}` across buildings)\n"
            "- **Coverage:** `valid numeric hourly readings / hourly slots` from each meter's first through last timestamp. "
            "Blank, nonnumeric, and missing hours inside that span count as missing; leading/trailing unreported time is not inferred.\n"
            f"- **Short-reduction rule:** statistical alerts need `{run_config.stat_min_run_h}` consecutive hours at `|z| ≥ {run_config.z_effective:g}`, "
            f"or one hour at `|z| ≥ {run_config.stat_single_hour_z:g}`. So moderate single-hour dips may be omitted; a severe isolated dip can still qualify."
        )

    tab_overview, tab_findings, tab_patterns, tab_exports = st.tabs([
        '📊 Overview',
        f"🔍 Findings ({summary['events']})",
        '🏢 Building Patterns',
        '📄 Report & Exports',
    ])
    with tab_overview:
        _render_overview_tab(audit)
    with tab_findings:
        _render_findings_tab(audit)
    with tab_patterns:
        _render_patterns_tab(audit)
    with tab_exports:
        _render_exports_tab(audit)


_inject_css()
_render_hero()
settings, sidebar_submit = _render_sidebar()

with st.container(border=True):
    uploaded = st.file_uploader(
        'Meter data',
        type=['csv', 'gz', 'xlsx'],
        key='meter_upload',
        on_change=clear_previous_audit,
        help='CSV, CSV.GZ, or XLSX. Hourly or finer data; at least 28 days.',
    )
    act1, act2 = st.columns(2)
    with act1:
        main_submit = st.button(
            'Analyze uploaded file',
            type='primary' if uploaded is not None else 'secondary',
            width='stretch',
        )
    with act2:
        demo_clicked = st.button(
            'Run synthetic demo',
            type='secondary' if uploaded is not None else 'primary',
            width='stretch',
        )

submitted = main_submit or sidebar_submit
if submitted or demo_clicked:
    clear_previous_audit()

try:
    config = build_config(settings)
    if demo_clicked:
        demo_frame, _ = demo.demo_portfolio(days=300, seed=7)
        demo_bytes = demo_frame.to_csv(index=False).encode('utf-8')
        run_and_store(demo_bytes, 'synthetic_demo.csv', config)
    elif submitted:
        if uploaded is None:
            st.error('Choose a meter file first.')
        elif not uploaded.name.lower().endswith(('.csv', '.csv.gz', '.xlsx')):
            st.error('Supported formats are CSV, CSV.GZ, and XLSX.')
        elif uploaded.size > MAX_UPLOAD_BYTES:
            st.error('This Streamlit deployment accepts files up to 200 MB.')
        else:
            run_and_store(uploaded.getvalue(), uploaded.name, config)
except (ConfigError, IngestError, ModelError) as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f'The audit could not be completed ({type(exc).__name__}): {exc}')

audit = st.session_state.get('audit')
if audit:
    _render_results(audit)
else:
    _html_block(
        """
        <div class="ea-steps">
            <div class="ea-step">
                <div class="ea-step-num">Step 1 · Normal pattern</div>
                <div class="ea-step-title">Learn building rhythm</div>
                <div class="ea-step-desc">Models each building's 168-hour weekly shape, slow seasonal drift, and lasting regime shifts from its own history.</div>
            </div>
            <div class="ea-step">
                <div class="ea-step-num">Step 2 · Detect</div>
                <div class="ea-step-title">Flag abnormal periods</div>
                <div class="ea-step-desc">Combines the ML detector with building-specific statistical bounds and groups neighbouring hours into clean periods.</div>
            </div>
            <div class="ea-step">
                <div class="ea-step-num">Step 3 · Explain</div>
                <div class="ea-step-title">Prioritize inspection leads</div>
                <div class="ea-step-desc">Matches each period to likely causes, quantifies kWh and optional tariff deltas, and builds actionable checklists.</div>
            </div>
        </div>
        """
    )

_html_block(
    """
    <div class="ea-footer">
        At least 28 days are required; 6–12 months gives a more reliable normal pattern. Results are hypotheses from meter data, not proof of cause.<br>
        Short dips: statistical alerts need the configured consecutive-hour minimum, except a single reading that exceeds the extreme |z| threshold. Model-only suggestions remain low-confidence.
    </div>
    """
)
