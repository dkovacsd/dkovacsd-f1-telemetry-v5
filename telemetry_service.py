from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def format_timedelta_ms(value) -> str:
    """Format FastF1/Pandas lap times to mm:ss.mmm, because nine decimals is not telemetry, it is punishment."""
    if value is None or pd.isna(value):
        return ''
    try:
        seconds = pd.to_timedelta(value).total_seconds()
    except Exception:
        return str(value)
    if not np.isfinite(seconds):
        return ''
    minutes = int(seconds // 60)
    rem = seconds - minutes * 60
    return f'{minutes}:{rem:06.3f}'


def prepare_axis_columns(tel: pd.DataFrame) -> pd.DataFrame:
    tel = tel.copy()
    if 'Distance' not in tel.columns:
        try:
            tel = tel.add_distance()
        except Exception:
            tel['Distance'] = pd.NA
    if 'Time' in tel.columns and len(tel) > 0:
        try:
            start_time = tel['Time'].iloc[0]
            tel['LapSeconds'] = (tel['Time'] - start_time).dt.total_seconds()
        except Exception:
            tel['LapSeconds'] = np.arange(len(tel), dtype=float)
    elif 'SessionTime' in tel.columns and len(tel) > 0:
        try:
            start_time = tel['SessionTime'].iloc[0]
            tel['LapSeconds'] = (tel['SessionTime'] - start_time).dt.total_seconds()
        except Exception:
            tel['LapSeconds'] = np.arange(len(tel), dtype=float)
    else:
        tel['LapSeconds'] = np.arange(len(tel), dtype=float)
    max_distance = pd.to_numeric(tel.get('Distance'), errors='coerce').max()
    if pd.notna(max_distance) and float(max_distance) > 0:
        tel['LapPercent'] = pd.to_numeric(tel['Distance'], errors='coerce') / float(max_distance) * 100
    else:
        max_seconds = pd.to_numeric(tel.get('LapSeconds'), errors='coerce').max()
        tel['LapPercent'] = pd.to_numeric(tel['LapSeconds'], errors='coerce') / float(max_seconds) * 100 if pd.notna(max_seconds) and float(max_seconds) > 0 else 0
    return tel


def laps_for_driver(session, driver: str) -> pd.DataFrame:
    laps = session.laps.pick_drivers(driver)
    if laps.empty:
        return laps
    laps = laps.copy()
    laps = laps[pd.notna(laps['LapNumber'])]
    return laps.sort_values('LapNumber')


def telemetry_for_driver(session, driver: str, mode: str, lap_number: int | None = None) -> tuple[pd.DataFrame, str, int]:
    all_laps = laps_for_driver(session, driver)
    if all_laps.empty:
        raise ValueError(f'Nincs köradat ehhez a pilótához: {driver}')
    quick_laps = all_laps.pick_quicklaps()
    if mode == 'Leggyorsabb kör':
        laps = quick_laps if not quick_laps.empty else all_laps
        lap = laps.pick_fastest()
    elif mode == 'Konkrét körszám':
        if lap_number is None:
            raise ValueError('Nincs kiválasztott körszám.')
        laps = all_laps[all_laps['LapNumber'].astype(int) == int(lap_number)]
        if laps.empty:
            raise ValueError(f'{driver}: nincs adat a(z) {lap_number}. körhöz.')
        lap = laps.iloc[0]
    else:
        lap = all_laps.iloc[-1]
    tel = prepare_axis_columns(lap.get_car_data().add_distance())
    if tel.empty:
        raise ValueError(f'{driver}: ehhez a körhöz nincs autó-telemetria.')
    # DRS teljes eltavolitasa, hogy veletlenul se jelenjen meg.
    if 'DRS' in tel.columns:
        tel = tel.drop(columns=['DRS'])
    lap_no = int(lap['LapNumber']) if pd.notna(lap['LapNumber']) else -1
    lap_time = lap['LapTime']
    label = f'{driver} - kör {lap_no}'
    lap_time_txt = format_timedelta_ms(lap_time)
    if lap_time_txt:
        label += f' ({lap_time_txt})'
    return tel, label, lap_no


def nearest_row_by_distance(tel: pd.DataFrame, distance: float) -> pd.Series | None:
    if tel is None or tel.empty or 'Distance' not in tel.columns:
        return None
    tmp = tel.copy()
    tmp['_distdiff'] = (pd.to_numeric(tmp['Distance'], errors='coerce') - float(distance)).abs()
    tmp = tmp.dropna(subset=['_distdiff'])
    if tmp.empty:
        return None
    return tmp.loc[tmp['_distdiff'].idxmin()]


def delta_at_distance(telemetry_map: Dict[str, pd.DataFrame], label: str, distance: float) -> float | None:
    labels = list(telemetry_map.keys())
    if not labels or label not in telemetry_map:
        return None
    ref_label = labels[0]
    ref_row = nearest_row_by_distance(telemetry_map[ref_label], distance)
    row = nearest_row_by_distance(telemetry_map[label], distance)
    if ref_row is None or row is None:
        return None
    try:
        return float(row.get('LapSeconds')) - float(ref_row.get('LapSeconds'))
    except Exception:
        return None


def lap_extra_info(session, driver: str, lap_number: int | None) -> dict[str, Any]:
    if lap_number is None:
        return {'Pilóta': driver}
    try:
        laps = laps_for_driver(session, driver)
        lap = laps[laps['LapNumber'].astype(int) == int(lap_number)].iloc[0]
        return {
            'Pilóta': driver,
            'Kör': int(lap_number),
            'Gumi': lap.get('Compound', ''),
            'Gumiélet': lap.get('TyreLife', ''),
            'Stint': lap.get('Stint', ''),
            'Box be': 'igen' if pd.notna(lap.get('PitInTime', pd.NaT)) else '',
            'Box ki': 'igen' if pd.notna(lap.get('PitOutTime', pd.NaT)) else '',
        }
    except Exception:
        return {'Pilóta': driver, 'Kör': lap_number}


def corner_name_for_distance(corners: pd.DataFrame | None, distance: float | None) -> str:
    if corners is None or corners.empty or distance is None or pd.isna(distance):
        return ''
    try:
        idx = (corners['Distance'] - float(distance)).abs().idxmin()
        corner = corners.loc[idx]
        return f"T{corner.get('Number', '')}{corner.get('Letter', '')}"
    except Exception:
        return ''


def telemetry_snapshot_table(telemetry_map: Dict[str, pd.DataFrame], session, corners: pd.DataFrame | None, distance: float) -> pd.DataFrame:
    rows = []
    for label, tel in telemetry_map.items():
        row = nearest_row_by_distance(tel, distance)
        if row is None:
            continue
        try:
            driver = label.split(' - ')[0]
            lap_no = int(label.split('kör ')[1].split()[0])
        except Exception:
            driver = label
            lap_no = None
        extra = lap_extra_info(session, driver, lap_no)
        dist_val = float(row.get('Distance', distance)) if pd.notna(row.get('Distance', distance)) else float(distance)
        delta = delta_at_distance(telemetry_map, label, dist_val)
        brake = row.get('Brake', 0)
        try:
            brake_txt = int(bool(brake)) * 100
        except Exception:
            brake_txt = brake
        rows.append({
            'Pilóta/kör': label,
            'Kanyar': corner_name_for_distance(corners, dist_val),
            'Távolság (m)': round(dist_val, 1),
            'Sebesség': round(float(row.get('Speed')), 1) if pd.notna(row.get('Speed')) else '',
            'Gáz %': round(float(row.get('Throttle')), 1) if pd.notna(row.get('Throttle')) else '',
            'Fék %': brake_txt,
            'Fokozat': int(row.get('nGear')) if pd.notna(row.get('nGear')) else '',
            'RPM': int(row.get('RPM')) if pd.notna(row.get('RPM')) else '',
            'Delta (s)': round(delta, 3) if delta is not None else '0.000',
            'Gumi': extra.get('Gumi', ''),
            'Gumiélet': extra.get('Gumiélet', ''),
            'Stint': extra.get('Stint', ''),
        })
    return pd.DataFrame(rows)


def _interp_lap_seconds_at_distance(tel: pd.DataFrame, distance: float) -> float | None:
    if tel is None or tel.empty or 'Distance' not in tel.columns or 'LapSeconds' not in tel.columns:
        return None
    tmp = tel[['Distance', 'LapSeconds']].copy()
    tmp['Distance'] = pd.to_numeric(tmp['Distance'], errors='coerce')
    tmp['LapSeconds'] = pd.to_numeric(tmp['LapSeconds'], errors='coerce')
    tmp = tmp.dropna().sort_values('Distance')
    tmp = tmp.drop_duplicates(subset=['Distance'], keep='first')
    if len(tmp) < 2:
        return None
    x = tmp['Distance'].to_numpy(dtype=float)
    y = tmp['LapSeconds'].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
    if len(x) < 2 or distance < x.min() or distance > x.max():
        return None
    return float(np.interp(float(distance), x, y))


def _format_sector_value(value) -> str:
    """Format sector times as seconds with millisecond precision."""
    if value is None or pd.isna(value):
        return ''
    try:
        seconds = pd.to_timedelta(value).total_seconds()
    except Exception:
        return ''
    if not np.isfinite(seconds):
        return ''
    return f'{seconds:.3f}'


def _sector_diff(value, best) -> str:
    if value is None or best is None or pd.isna(value) or pd.isna(best):
        return ''
    try:
        seconds = pd.to_timedelta(value).total_seconds()
        best_seconds = pd.to_timedelta(best).total_seconds()
    except Exception:
        return ''
    if not (np.isfinite(seconds) and np.isfinite(best_seconds)):
        return ''
    diff = seconds - best_seconds
    return '0.000' if abs(diff) < 0.0005 else f'+{diff:.3f}'


def sector_times_table(session, label_meta: Dict[str, tuple[str, int]]) -> pd.DataFrame:
    """Create a proper Sector 1/2/3 timing table from FastF1 lap columns."""
    if not label_meta:
        return pd.DataFrame()

    sector_cols = ['Sector1Time', 'Sector2Time', 'Sector3Time']
    rows = []
    lap_by_label: dict[str, pd.Series] = {}

    for label, (driver, lap_no) in label_meta.items():
        try:
            laps = laps_for_driver(session, driver)
            if laps.empty:
                continue
            lap = laps[laps['LapNumber'].astype(int) == int(lap_no)].iloc[0]
            lap_by_label[label] = lap
        except Exception:
            continue

    if not lap_by_label:
        return pd.DataFrame()

    for idx, sector_col in enumerate(sector_cols, start=1):
        values = {label: lap.get(sector_col, pd.NaT) for label, lap in lap_by_label.items()}
        valid_values = [v for v in values.values() if v is not None and pd.notna(v)]
        best = min(valid_values) if valid_values else None
        winner = ''
        if best is not None:
            for label, value in values.items():
                if value is not None and pd.notna(value):
                    try:
                        if abs(pd.to_timedelta(value).total_seconds() - pd.to_timedelta(best).total_seconds()) < 0.0005:
                            winner = label.split(' - ')[0]
                            break
                    except Exception:
                        pass

        row: dict[str, Any] = {'Szektor': f'S{idx}', 'Legjobb': winner}
        for label, value in values.items():
            code = label.split(' - ')[0]
            row[f'{code} idő'] = _format_sector_value(value)
            row[f'{code} diff'] = _sector_diff(value, best)
        rows.append(row)

    # Add whole-lap row too, because apparently useful things must be explicitly requested by mortals.
    lap_values = {label: lap.get('LapTime', pd.NaT) for label, lap in lap_by_label.items()}
    valid_laps = [v for v in lap_values.values() if v is not None and pd.notna(v)]
    best_lap = min(valid_laps) if valid_laps else None
    lap_winner = ''
    if best_lap is not None:
        for label, value in lap_values.items():
            if value is not None and pd.notna(value):
                try:
                    if abs(pd.to_timedelta(value).total_seconds() - pd.to_timedelta(best_lap).total_seconds()) < 0.0005:
                        lap_winner = label.split(' - ')[0]
                        break
                except Exception:
                    pass
    total_row: dict[str, Any] = {'Szektor': 'Köridő', 'Legjobb': lap_winner}
    for label, value in lap_values.items():
        code = label.split(' - ')[0]
        total_row[f'{code} idő'] = format_timedelta_ms(value)
        total_row[f'{code} diff'] = _sector_diff(value, best_lap)
    rows.append(total_row)

    return pd.DataFrame(rows)
