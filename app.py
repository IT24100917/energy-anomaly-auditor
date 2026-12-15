from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from energy_auditor import demo
from energy_auditor.audit import run_audit
from energy_auditor.cli import load_model
from energy_auditor.config import AuditConfig, ConfigError
from energy_auditor.ingest import IngestError
from energy_auditor.model import ModelError
from energy_auditor.report import build_html, events_frame, write_outputs


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ROWS = 500_000


st.set_page_config(page_title='Energy Auditor', page_icon='⚡', layout='wide')


@st.cache_resource
def get_model():
    return load_model()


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
            report_html = (Path(output_dir) / files['report']).read_text(encoding='utf-8')
        st.session_state['audit'] = {
            'summary': result.summary,
            'warnings': list(dict.fromkeys(result.warnings)),
            'model_info': result.model_info,
            'report_html': report_html,
            'downloads': downloads,
            'events': events_frame(result),
        }
    progress.empty()


st.title('Energy Auditor')
st.caption('A building-specific normal pattern, abnormal periods, and practical inspection leads.')
st.warning(
    'The bundled detection model is trained on synthetic data. This is a demonstration, not a basis for real decisions. '
    'Do not upload confidential meter data unless your organization has approved processing it on Streamlit Community Cloud.'
)

with st.sidebar:
    st.header('Audit settings')
    with st.form('audit_settings'):
        detector = st.selectbox('Detector', ['hybrid', 'statistical', 'model'], help='Hybrid combines the model and the building-specific statistical check.')
        sensitivity = st.selectbox('Sensitivity', ['balanced', 'strict', 'sensitive'])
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

uploaded = st.file_uploader('Meter data', type=['csv', 'gz', 'xlsx'], help='CSV, CSV.GZ, or XLSX. Hourly or finer data; at least 28 days.')
demo_clicked = st.button('Run synthetic demo', width='stretch')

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
    st.subheader('Audit summary')
    metrics = st.columns(4)
    metrics[0].metric('Buildings', summary['buildings'])
    metrics[1].metric('Abnormal periods', summary['events'])
    metrics[2].metric('Total use', f"{summary['total_kwh']:,.0f} kWh")
    metrics[3].metric('Above normal in possible-waste periods', f"{summary['avoidable_kwh']:,.0f} kWh")

    if audit['model_info'] and audit['model_info'].get('is_demo'):
        st.error('DEMO MODEL: model-based alerts are synthetic-data demonstrations. Validate the tool on a pilot before relying on findings.')
    for warning in audit['warnings']:
        st.warning(warning)

    per_building = pd.DataFrame(summary['per_building'])
    if not per_building.empty:
        st.subheader('Buildings')
        st.dataframe(per_building, width='stretch', hide_index=True)

    events = audit['events']
    if not events.empty:
        primary_events = events[events['confidence'] != 'low']
        alerts = events[events['confidence'] == 'low']
        st.subheader('Findings')
        if primary_events.empty:
            st.info('No abnormal periods supported by the building-specific normal pattern were found.')
        else:
            st.dataframe(primary_events, width='stretch', hide_index=True)
        if not alerts.empty:
            with st.expander(f'{len(alerts)} low-confidence alerts'):
                st.dataframe(alerts, width='stretch', hide_index=True)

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