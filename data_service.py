from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Dict

import fastf1
import pandas as pd
import streamlit as st

CACHE_DIR = Path('/tmp/fastf1_cache') if Path('/mount/src').exists() else Path('cache')
CACHE_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE_DIR))

CURRENT_YEAR = dt.date.today().year
MIN_TELEMETRY_YEAR = 2018

SESSION_OPTIONS = {
    'Időmérő': 'Q',
    'Verseny': 'R',
    'Sprint időmérő': 'SQ',
    'Sprint verseny': 'S',
    'Szabadedzés 1': 'FP1',
    'Szabadedzés 2': 'FP2',
    'Szabadedzés 3': 'FP3',
}
LAP_NUMBER_SESSION_CODES = {'Q', 'R', 'SQ', 'S'}

@st.cache_data(ttl=60 * 60)
def get_schedule(year: int) -> pd.DataFrame:
    schedule = fastf1.get_event_schedule(year, include_testing=False).copy()
    now = pd.Timestamp.now(tz=None)
    schedule['EventDateParsed'] = pd.to_datetime(schedule.get('EventDate'), errors='coerce')
    schedule['Elérhető'] = schedule['EventDateParsed'] <= now
    return schedule


def _clear_fastf1_cache() -> None:
    try:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(CACHE_DIR))
    except Exception:
        pass


def _loaded_laps(session) -> pd.DataFrame:
    """Return loaded laps without trusting FastF1's property error handling too much."""
    laps = getattr(session, '_laps', None)
    if laps is not None and not laps.empty:
        return laps
    try:
        laps = session.laps
        if laps is not None and not laps.empty:
            return laps
    except Exception:
        pass
    return pd.DataFrame()

@st.cache_resource(show_spinner=False)
def load_session(year: int, round_number: int, session_code: str):
    """Load a FastF1 session robustly on Streamlit Cloud.

    Streamlit Cloud + FastF1 néha úgy csinál, mintha a session.load lefutott volna,
    aztán a session.laps mégis DataNotLoadedError-t dob. Az ember erre feltalálta
    az újrapróbálást, mert a civilizáció néha csak egy while ciklus.
    """
    attempts = [
        {'laps': True, 'telemetry': True, 'weather': True, 'messages': True},
        {'laps': True, 'telemetry': True, 'weather': False, 'messages': False},
        {'laps': True, 'telemetry': False, 'weather': False, 'messages': False},
    ]
    last_error: Exception | None = None

    for idx, kwargs in enumerate(attempts, start=1):
        if idx > 1:
            _clear_fastf1_cache()
        try:
            session = fastf1.get_session(year, round_number, session_code)
            session.load(**kwargs)
            laps = _loaded_laps(session)
            if laps.empty:
                raise RuntimeError('A FastF1 session.load lefutott, de köradat nem került a sessionbe.')
            return session
        except Exception as exc:
            last_error = exc

    # Utolsó esély: más session azonosítóval próbáljuk, mert sprintes hétvégéknél
    # egyes FastF1/verzió kombinációk érzékenyek az aliasokra. Természetesen.
    alias_map = {
        'Q': ['Qualifying'],
        'R': ['Race'],
        'SQ': ['Sprint Qualifying', 'Sprint Shootout'],
        'S': ['Sprint'],
        'FP1': ['Practice 1'],
        'FP2': ['Practice 2'],
        'FP3': ['Practice 3'],
    }
    for alias in alias_map.get(session_code, []):
        try:
            _clear_fastf1_cache()
            session = fastf1.get_session(year, round_number, alias)
            session.load(laps=True, telemetry=True, weather=False, messages=False)
            laps = _loaded_laps(session)
            if laps.empty:
                raise RuntimeError('Aliasos betöltés után sincs köradat.')
            return session
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        'A FastF1 köradatok nem töltődtek be ehhez a sessionhöz. '
        f'Próbált betöltés: {year}, {round_number}. futam, {session_code}. '
        f'Eredeti hiba: {last_error}'
    )

def format_event(row: pd.Series) -> str:
    date = pd.to_datetime(row.get('EventDate'), errors='coerce')
    date_txt = date.strftime('%Y-%m-%d') if pd.notna(date) else 'ismeretlen dátum'
    return f"{int(row['RoundNumber'])}. {row['EventName']} - {date_txt}"

def get_driver_names(session) -> Dict[str, str]:
    laps = _loaded_laps(session)
    if laps.empty or 'Driver' not in laps.columns:
        return {}
    drivers = sorted(laps['Driver'].dropna().unique().tolist())
    mapping: Dict[str, str] = {}
    for code in drivers:
        try:
            info = session.get_driver(code)
            name = info.get('FullName') or info.get('BroadcastName') or code
            mapping[f'{code} - {name}'] = code
        except Exception:
            mapping[code] = code
    return mapping

def get_corners(session) -> pd.DataFrame | None:
    try:
        circuit_info = session.get_circuit_info()
        corners = circuit_info.corners
        if corners is None or corners.empty or 'Distance' not in corners.columns:
            return None
        corners = corners.copy()
        corners['Distance'] = pd.to_numeric(corners['Distance'], errors='coerce')
        return corners.dropna(subset=['Distance'])
    except Exception:
        return None

def available_lap_numbers(session, drivers: list[str]) -> list[int]:
    laps_all = _loaded_laps(session)
    if laps_all.empty:
        return []
    numbers: set[int] = set()
    for driver in drivers:
        try:
            laps = laps_all.pick_drivers(driver)
        except Exception:
            laps = laps_all[laps_all.get('Driver') == driver]
        if laps is None or laps.empty:
            continue
        for value in laps['LapNumber'].dropna().tolist():
            try:
                numbers.add(int(value))
            except Exception:
                pass
    return sorted(numbers)
