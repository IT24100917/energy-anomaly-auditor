from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from energy_auditor import demo
from energy_auditor.audit import run_audit
from energy_auditor.cli import load_model
from energy_auditor.config import AuditConfig, ConfigError
from energy_auditor.ingest import IngestError
from energy_auditor.model import ModelError
from energy_auditor.report import events_frame, source_revision, write_outputs


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ROWS = 500_000


st.set_page_config(page_title='Energy Auditor', page_icon='⚡', layout='wide')
BUILD_REVISION = source_revision()


@st.cache_resource
def get_model():
    return load_model()


def clear_previous_audit() -> None:
    st.session_state.pop('audit', None)


def build_config(values: dict) -> AuditConfig:
    return AuditConfig.from_mapping({**values, 'max_rows': MAX_ROWS})


def run_and_store(source: bytes, filename: str, cfg: AuditConfig) -> None:
    model = get_model()
    progress = st.empty()
    with st.spinner('Reading the meter file and building its normal pattern...'):
        result = run_audit(source, filename, cfg, model, progress=lambda message: progress.info(message))
        with tempfile.TemporaryDirectory() as output_dir:
            files = write_outputs(result, output_dir, filename)
            downloads = {
                key: (name, (Path(output_dir) / name).read_bytes())
                for key, name in files.items()
            }
        st.session_state['audit'] = {
            'summary': result.summary,
            'warnings': list(dict.fromkeys(result.warnings)),
            'model_info': result.model_info,
            'downloads': downloads,
            'events': events_frame(result),
            'filename': filename,
            'generated': datetime.now().astimezone().isoformat(timespec='minutes'),
            'config': cfg.to_dict(),
        }
    progress.empty()


st.title('Energy Auditor')
st.caption('A building-specific normal pattern, abnormal periods, and practical inspection leads.')
if BUILD_REVISION == 'unavailable':
    st.caption('Build commit: unavailable in this runtime')
else:
    st.caption(f'[Build commit {BUILD_REVISION}](https://github.com/IT24100917/energy-anomaly-auditor/commit/{BUILD_REVISION})')
st.warning(
    'The bundled detection model is trained on synthetic data. This is a demonstration, not a basis for real decisions. '
    'Do not upload confidential meter data unless your organization has approved processing it on Streamlit Community Cloud.'
)

with st.sidebar:
    st.header('Audit settings')
    with st.form('audit_settings'):
        detector = st.selectbox('Detector', ['hybrid', 'statistical', 'model'], help='Hybrid combines the model and the building-specific statistical check.')
        sensitivity = st.selectbox('Sensitivity', ['balanced', 'strict', 'sensitive'])
        with st.expander('Weak model-only alert labels'):
            weak_alert_max_z = st.number_input('Maximum mean |z| to label near-normal', min_value=0.0, max_value=20.0,
                                               value=2.0, step=0.5)
            weak_alert_ratio_tolerance = st.number_input('Maximum ratio difference from 1.0', min_value=0.0, max_value=1.0,
                                                         value=0.10, step=0.05, format='%.2f')
        with st.expander('Short reduction detection policy'):
            stat_min_run_h = st.number_input('Minimum consecutive statistical-alert hours', min_value=1, max_value=48,
                                             value=2, step=1,
                                             help='Default: at least two consecutive hours must exceed the selected sensitivity threshold.')
            stat_single_hour_z = st.number_input('Single-hour extreme threshold (|z|)', min_value=1.5, max_value=20.0,
                                                 value=8.0, step=0.5,
                                                 help='Default: a single hour is flagged statistically only at this extreme deviation or above.')
        unit = st.selectbox('Reading unit', ['kwh', 'wh', 'mwh', 'kw', 'w', 'mw'])
        reading_type = st.selectbox('Reading type', ['auto', 'interval', 'cumulative'])
        date_order = st.selectbox('Ambiguous date order', ['auto', 'dmy', 'mdy'])
        holiday_country = st.text_input('Holiday country code', value='LK', max_chars=2)
        building_name = st.text_input('Building name (optional)')
        timestamp_col = st.text_input('Timestamp column (optional)')
        value_col = st.text_input('Reading column (optional)')
        building_col = st.text_input('Building/meter column (optional)')
        include_cost = st.checkbox('Calculate estimated cost')
        tariff = st.number_input('Tariff per kWh', min_value=0.0, value=45.0, step=1.0, disabled=not include_cost)
        currency = st.text_input('Currency', value='LKR', max_chars=8)
        submitted = st.form_submit_button('Analyze uploaded file', type='primary', width='stretch')

uploaded = st.file_uploader('Meter data', type=['csv', 'gz', 'xlsx'], key='meter_upload', on_change=clear_previous_audit,
                            help='CSV, CSV.GZ, or XLSX. Hourly or finer data; at least 28 days.')
demo_clicked = st.button('Run synthetic demo', width='stretch')
if submitted or demo_clicked:
    clear_previous_audit()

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
            st.error('This Streamlit deployment accepts files up to 25 MB.')
        else:
            run_and_store(uploaded.getvalue(), uploaded.name, config)
except (ConfigError, IngestError, ModelError) as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f'The audit could not be completed ({type(exc).__name__}): {exc}')

audit = st.session_state.get('audit')
if audit:
    summary = audit['summary']
    st.divider()
    st.caption(f"Results for {audit['filename']} · analyzed {audit['generated']}")
    for warning in audit['warnings']:
        if 'MODEL SCALE WARNING:' in warning:
            st.error(warning)
        else:
            st.warning(warning)

    starts = [row['period_start'] for row in summary['per_building']]
    ends = [row['period_end'] for row in summary['per_building']]
    coverage = [row['coverage_pct'] for row in summary['per_building']]
    if starts and ends:
        st.caption(f"Data window: {min(starts)} to {max(ends)} · coverage {min(coverage):.1f}%–{max(coverage):.1f}% across buildings")
        st.caption('Coverage = valid numeric hourly readings / hourly slots from each meter’s first through last timestamp. Blank, nonnumeric, and missing hours inside that span count as missing; leading/trailing unreported time is not inferred.')
    run_config = AuditConfig.from_mapping(audit['config'])
    st.caption(
        f"Short-reduction rule for this run: statistical alerts need {run_config.stat_min_run_h} consecutive hours "
        f"at |z| ≥ {run_config.z_effective:g}, or one hour at |z| ≥ {run_config.stat_single_hour_z:g}. "
        "So moderate single-hour dips may be omitted; a severe isolated dip can still qualify."
    )

    st.subheader('Audit summary')
    metrics = st.columns(5 if audit['config']['tariff_per_kwh'] is not None else 4)
    metrics[0].metric('Buildings', summary['buildings'])
    metrics[1].metric('Abnormal periods', summary['events'])
    metrics[2].metric('Total use', f"{summary['total_kwh']:,.0f} kWh")
    metrics[3].metric('Above normal in possible-waste periods', f"{summary['avoidable_kwh']:,.0f} kWh")
    if audit['config']['tariff_per_kwh'] is not None:
        cost = summary['avoidable_cost'] or 0.0
        metrics[4].metric('Estimated value of possible-waste use', f"{audit['config']['currency']} {cost:,.2f}")
        st.caption('Event CSV value deltas use signed kWh difference × tariff; negative amounts are not verified savings or bill amounts.')

    if audit['model_info'] and audit['model_info'].get('is_demo'):
        st.error('DEMO MODEL: model-based alerts are synthetic-data demonstrations. Validate the tool on a pilot before relying on findings.')

    per_building = pd.DataFrame(summary['per_building'])
    if not per_building.empty:
        st.subheader('Buildings')
        st.dataframe(per_building.rename(columns={'period_start': 'data_start', 'period_end': 'data_end'}),
                 width='stretch', hide_index=True)

    events = audit['events']
    if not events.empty:
        primary_events = events[events['confidence'] != 'low']
        alerts = events[events['confidence'] == 'low']
        st.subheader('Findings')
        if primary_events.empty:
            st.info('No abnormal periods supported by the building-specific normal pattern were found.')
        else:
            st.dataframe(primary_events, width='stretch', hide_index=True)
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
                st.dataframe(review_alerts, width='stretch', hide_index=True)
        if not weak_alerts.empty:
            with st.expander(f'{len(weak_alerts)} weak, near-normal alerts (non-actionable candidates)'):
                st.caption('Retained for transparency. Adjust the z-score and ratio cutoffs in Audit settings; these alerts should not prompt action on their own.')
                st.dataframe(weak_alerts, width='stretch', hide_index=True)

    st.subheader('Downloads')
    download_columns = st.columns(len(audit['downloads']))
    mime_types = {
        'report': 'text/html', 'events': 'text/csv', 'normal_pattern': 'text/csv',
        'hourly': 'application/gzip', 'summary': 'application/json',
    }
    for column, (key, (filename, data)) in zip(download_columns, audit['downloads'].items()):
        column.download_button(
            key.replace('_', ' ').title(), data, file_name=filename,
            mime=mime_types.get(key, 'application/octet-stream'), width='stretch',
        )

st.caption('At least 28 days are required; 6–12 months gives a more reliable normal pattern. Results are hypotheses from meter data, not proof of cause.')
st.caption('Short dips: statistical alerts need the configured consecutive-hour minimum, except a single reading that exceeds the extreme |z| threshold. Model-only suggestions remain low-confidence.')