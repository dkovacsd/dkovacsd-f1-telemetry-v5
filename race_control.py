from __future__ import annotations

import re
import pandas as pd


def _native_lap(row: pd.Series):
    for col in row.index:
        if 'lap' in str(col).lower() and pd.notna(row[col]):
            try:
                return int(row[col])
            except Exception:
                return row[col]
    return None


def _lap_from_text(text) -> int | None:
    if text is None:
        return None
    m = re.search(r'\bLAP\s*(\d+)\b', str(text), flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def _leader_lap_from_time(session, message_time):
    try:
        laps = session.laps
        if laps is None or laps.empty:
            return None
        t = pd.to_datetime(message_time, errors='coerce')
        td = pd.to_timedelta(message_time, errors='coerce')
        if pd.notna(t) and 'LapStartDate' in laps.columns:
            starts = laps[['LapNumber', 'LapStartDate']].dropna().copy()
            starts['LapStartDate'] = pd.to_datetime(starts['LapStartDate'], errors='coerce')
            starts = starts.dropna(subset=['LapStartDate'])
            if not starts.empty:
                grouped = starts.groupby('LapNumber', as_index=False)['LapStartDate'].min().sort_values('LapStartDate')
                before = grouped[grouped['LapStartDate'] <= t]
                if not before.empty:
                    return int(before.iloc[-1]['LapNumber'])
        if pd.notna(td) and 'LapStartTime' in laps.columns:
            starts = laps[['LapNumber', 'LapStartTime']].dropna().copy()
            starts['LapStartTime'] = pd.to_timedelta(starts['LapStartTime'], errors='coerce')
            starts = starts.dropna(subset=['LapStartTime'])
            if not starts.empty:
                grouped = starts.groupby('LapNumber', as_index=False)['LapStartTime'].min().sort_values('LapStartTime')
                before = grouped[grouped['LapStartTime'] <= td]
                if not before.empty:
                    return int(before.iloc[-1]['LapNumber'])
    except Exception:
        return None
    return None


def race_control_summary(session) -> pd.DataFrame:
    try:
        m = session.race_control_messages
        if m is None or m.empty:
            return pd.DataFrame()
        wanted = [c for c in ['Time', 'Category', 'Message', 'Status', 'Flag'] if c in m.columns]
        df = m[wanted].copy()
        laps = []
        for _, row in m.iterrows():
            lap = _native_lap(row)
            if lap is None:
                lap = _lap_from_text(row.get('Message'))
            if lap is None:
                lap = _leader_lap_from_time(session, row.get('Time'))
            laps.append(lap if lap is not None else '-')
        df.insert(1, 'Aktuális kör', laps)
        if 'Message' in df.columns:
            mask = df['Message'].astype(str).str.contains('SAFETY|VSC|YELLOW|RED|GREEN|PIT|TRACK LIMIT|BLACK|BLUE|CHEQUERED', case=False, na=False)
            df = df[mask]
        return df.tail(40)
    except Exception:
        return pd.DataFrame()
