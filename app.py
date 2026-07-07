from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from data_service import (
    CURRENT_YEAR,
    LAP_NUMBER_SESSION_CODES,
    MIN_TELEMETRY_YEAR,
    SESSION_OPTIONS,
    available_lap_numbers,
    format_event,
    get_corners,
    get_driver_names,
    get_schedule,
    load_session,
)
from plots import telemetry_live_component_html
from race_control import race_control_summary
from telemetry_service import lap_extra_info, sector_times_table, telemetry_for_driver, telemetry_snapshot_table


st.set_page_config(page_title='F1 Telemetria 1.4.4', layout='wide')
st.title('F1 telemetria összehasonlító 1.4.4')

st.markdown('''
<style>
.stApp { background: #0b0f14; color: #e5e7eb; }
[data-testid="stSidebar"] { background: #0f172a; }
.block-container { padding-top: 5.4rem; }
section.main > div { padding-top: 1rem; }
[data-testid="stHeader"] { background: rgba(11, 15, 20, 0.96); }
.cursor-panel { margin-top: .2rem; margin-bottom: .1rem; color: #e5e7eb; }
.stSlider { padding-top: 0 !important; }
</style>
''', unsafe_allow_html=True)


DEFAULT_DRIVER_COLORS = [
    '#3b82f6', '#f97316', '#ef4444', '#22c55e', '#a855f7',
    '#eab308', '#06b6d4', '#ec4899', '#84cc16', '#f59e0b',
]

# 1. Ev
season_options = list(range(MIN_TELEMETRY_YEAR, CURRENT_YEAR + 1))
with st.sidebar:
    st.header('Beállítások')
    year = st.selectbox('1. Év', season_options, index=season_options.index(CURRENT_YEAR))

schedule = get_schedule(year)
if schedule.empty:
    st.error(f'Nem találtam {year}-os versenynaptárt a FastF1-ben.')
    st.stop()

available_events = schedule[schedule['Elérhető']].copy()
future_events = schedule[~schedule['Elérhető']].copy()
if available_events.empty:
    st.warning(f'Még nincs ténylegesen elérhető {year}-os futamadat.')
    st.stop()

available_event_labels = [format_event(row) for _, row in available_events.iterrows()]

with st.sidebar:
    selected_label = st.selectbox('2. Pálya / futam', available_event_labels, index=max(0, len(available_event_labels) - 1))
    selected_index = available_event_labels.index(selected_label)
    selected_event = available_events.iloc[selected_index]

    session_name = st.selectbox('3. Session', list(SESSION_OPTIONS.keys()), index=0)
    session_code = SESSION_OPTIONS[session_name]

with st.spinner('Session betöltése. Első alkalommal lassú lehet, mert a FastF1 cache-t épít. A türelem állítólag erény, bár ezt emberek találták ki.'):
    try:
        session = load_session(year, int(selected_event['RoundNumber']), session_code)
    except Exception as exc:
        st.error(f'Ezt a sessiont nem sikerült betölteni: {exc}')
        st.stop()

with st.sidebar:
    driver_mapping = get_driver_names(session)
    if not driver_mapping:
        st.error('Nem találtam pilótákat ehhez a sessionhöz.')
        st.stop()
    selected_drivers_readable = st.multiselect('4. Pilóták', list(driver_mapping.keys()), default=list(driver_mapping.keys())[:2])
    selected_drivers = [driver_mapping[name] for name in selected_drivers_readable]

    lap_mode_options = ['Leggyorsabb kör', 'Utolsó kör']
    if session_code in LAP_NUMBER_SESSION_CODES:
        lap_mode_options.append('Konkrét körszám')
    lap_mode = st.radio('5. Melyik kört rajzoljam?', lap_mode_options)

    selected_lap_number = None
    if selected_drivers and lap_mode == 'Konkrét körszám':
        lap_numbers = available_lap_numbers(session, selected_drivers)
        if not lap_numbers:
            st.error('Nem találtam választható körszámokat.')
            st.stop()
        selected_lap_number = st.select_slider('Konkrét körszám', options=lap_numbers, value=lap_numbers[0])

    x_axis_mode = st.radio('X tengely', ['Távolság', 'Idő', 'Kör %'], horizontal=False)

if future_events.shape[0] > 0:
    with st.expander('Jövőbeli futamok, tiltva'):
        for _, row in future_events.iterrows():
            st.checkbox(format_event(row), value=False, disabled=True)

if len(selected_drivers) < 1:
    st.info('Válassz legalább egy pilótát.')
    st.stop()

st.success(f'Betöltve: {year} - {selected_event["EventName"]} - {session_name}')

telemetry_map: dict[str, pd.DataFrame] = {}
label_meta: dict[str, tuple[str, int]] = {}
errors = []
for driver in selected_drivers:
    try:
        tel, label, lap_no = telemetry_for_driver(session, driver, lap_mode, selected_lap_number)
        telemetry_map[label] = tel
        label_meta[label] = (driver, lap_no)
    except Exception as exc:
        errors.append(str(exc))
for error in errors:
    st.warning(error)
if not telemetry_map:
    st.error('Nincs kirajzolható telemetria a kiválasztott pilótákhoz.')
    st.stop()

# Pilótánként szabadon állítható színek. A kulcs a pilótakód, így körváltásnál sem felejti el.
with st.sidebar:
    st.markdown('---')
    st.subheader('6. Pilóta színek')
    st.caption('Ezeket használja az összes telemetria grafikon. Igen, végre nem kell beletörődni a véletlen színkavalkádba.')

    driver_color_by_code: dict[str, str] = {}
    for idx, driver in enumerate(selected_drivers):
        default_color = DEFAULT_DRIVER_COLORS[idx % len(DEFAULT_DRIVER_COLORS)]
        color_key = f'driver_color_{driver}'
        if color_key not in st.session_state:
            st.session_state[color_key] = default_color
        driver_color_by_code[driver] = st.color_picker(driver, st.session_state[color_key], key=color_key)

color_map: dict[str, str] = {}
for label, (driver, _lap_no) in label_meta.items():
    color_map[label] = driver_color_by_code.get(driver, DEFAULT_DRIVER_COLORS[len(color_map) % len(DEFAULT_DRIVER_COLORS)])

max_distance = max([pd.to_numeric(t.get('Distance'), errors='coerce').max() for t in telemetry_map.values() if 'Distance' in t.columns] or [0])
if pd.isna(max_distance) or max_distance <= 0:
    max_distance = 5000

st.subheader('Szektoridők')
sector_df = sector_times_table(session, label_meta)
if sector_df.empty:
    st.info('Nem találtam rendes S1/S2/S3 szektoridőket ehhez a kiválasztott körhöz.')
else:
    st.dataframe(sector_df, use_container_width=True, hide_index=True)

st.subheader('Egymásra rakott telemetria')

# 1.4.3: különálló, nagy grafikonok, de a kurzor/hover és zoom kliensoldalon szinkronizált.
# Így nincs lassú Streamlit újrarajzolás minden egérmozdulatnál. Végre az egér nem vár a szerverre, micsoda technológiai luxus.
st.caption('Mozgasd az egeret bármelyik telemetria grafikonon: az összes grafikon ugyanarra a pontra ugrik, és a vonal mellett azonnal megjelennek az értékek. Zoomoláskor a többi grafikon is ugyanarra a tartományra vált.')
html = telemetry_live_component_html(telemetry_map, session, x_axis_mode, color_map)
chart_height = 390 * (6 if len(telemetry_map) >= 2 else 5) + 80
components.html(html, height=chart_height, scrolling=True)

extra_rows = []
for label, (driver, lap_no) in label_meta.items():
    extra_rows.append(lap_extra_info(session, driver, lap_no))
if extra_rows:
    with st.expander('Gumik, stint és box jelzések', expanded=True):
        st.dataframe(pd.DataFrame(extra_rows), use_container_width=True, hide_index=True)

try:
    weather = session.weather_data
    if weather is not None and not weather.empty:
        with st.expander('Időjárás', expanded=False):
            cols = [c for c in ['Time', 'AirTemp', 'TrackTemp', 'Humidity', 'Pressure', 'WindSpeed', 'WindDirection', 'Rainfall'] if c in weather.columns]
            st.dataframe(weather[cols].tail(12), use_container_width=True, hide_index=True)
except Exception:
    pass

rc_df = race_control_summary(session)
if not rc_df.empty:
    with st.expander('Race Control / SC / VSC / zászlók', expanded=False):
        st.dataframe(rc_df, use_container_width=True, hide_index=True)
else:
    with st.expander('Race Control / SC / VSC / zászlók', expanded=False):
        st.info('Nincs megjeleníthető Race Control adat ehhez a sessionhöz.')

with st.expander('Nyers adatok letöltése CSV-ként'):
    combined = []
    for label, tel in telemetry_map.items():
        df = tel.copy()
        df.insert(0, 'PilotaKor', label)
        combined.append(df)
    out = pd.concat(combined, ignore_index=True)
    st.download_button('CSV letöltése', out.to_csv(index=False).encode('utf-8'), file_name='f1_telemetria.csv', mime='text/csv')
