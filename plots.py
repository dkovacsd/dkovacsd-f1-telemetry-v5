from __future__ import annotations

from typing import Dict
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data_service import get_corners
from telemetry_service import corner_name_for_distance


def axis_config(x_axis_mode: str) -> tuple[str, str]:
    if x_axis_mode == 'Idő':
        return 'LapSeconds', 'Idő a körön belül (s)'
    if x_axis_mode == 'Kör %':
        return 'LapPercent', 'Kör teljesítése (%)'
    return 'Distance', 'Távolság a körön belül (m)'




def cursor_x_from_distance(telemetry_map: Dict[str, pd.DataFrame], x_axis_mode: str, cursor_distance: float | None) -> float | None:
    if cursor_distance is None:
        return None
    if x_axis_mode == 'Távolság':
        return float(cursor_distance)
    if x_axis_mode == 'Kör %':
        max_dist = max([
            pd.to_numeric(t.get('Distance'), errors='coerce').max()
            for t in telemetry_map.values()
            if 'Distance' in t.columns
        ] or [0])
        return float(cursor_distance) / float(max_dist) * 100 if pd.notna(max_dist) and float(max_dist) > 0 else float(cursor_distance)
    if x_axis_mode == 'Idő':
        # A kurzor távolságalapú, ezért idő tengelynél az első pilóta körében interpoláljuk az időt.
        for tel in telemetry_map.values():
            if tel is None or tel.empty or 'Distance' not in tel.columns or 'LapSeconds' not in tel.columns:
                continue
            tmp = tel[['Distance', 'LapSeconds']].copy()
            tmp['Distance'] = pd.to_numeric(tmp['Distance'], errors='coerce')
            tmp['LapSeconds'] = pd.to_numeric(tmp['LapSeconds'], errors='coerce')
            tmp = tmp.dropna().sort_values('Distance').drop_duplicates(subset=['Distance'], keep='first')
            if len(tmp) < 2:
                continue
            x = tmp['Distance'].to_numpy(dtype=float)
            y = tmp['LapSeconds'].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            x, y = x[mask], y[mask]
            if len(x) >= 2 and x.min() <= float(cursor_distance) <= x.max():
                return float(np.interp(float(cursor_distance), x, y))
    return None



def plot_cursor_guide(session, max_distance: float, cursor_distance: float):
    """Small distance ruler for the shared telemetry cursor, with corner markers aligned to the charts."""
    corners = get_corners(session)
    fig = go.Figure()
    max_distance = float(max_distance) if pd.notna(max_distance) and float(max_distance) > 0 else 1.0
    cursor_distance = max(0.0, min(float(cursor_distance), max_distance))

    fig.add_trace(
        go.Scatter(
            x=[0, max_distance],
            y=[0, 0],
            mode='lines',
            line=dict(width=5, color='rgba(148, 163, 184, 0.38)'),
            hoverinfo='skip',
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[cursor_distance],
            y=[0],
            mode='markers+text',
            marker=dict(size=14, color='#ef4444'),
            text=[f'{cursor_distance:.0f} m'],
            textposition='top center',
            textfont=dict(color='#f87171', size=12),
            hovertemplate='Távolság: %{x:.0f} m<extra></extra>',
            showlegend=False,
        )
    )
    fig.add_vline(x=cursor_distance, line_width=2, line_color='#ef4444', opacity=0.85)

    if corners is not None and not corners.empty and 'Distance' in corners.columns:
        for _, corner in corners.iterrows():
            distance = pd.to_numeric(corner.get('Distance'), errors='coerce')
            if pd.isna(distance):
                continue
            x_value = float(distance)
            if x_value < 0 or x_value > max_distance:
                continue
            number = corner.get('Number', '')
            letter = corner.get('Letter', '')
            fig.add_vline(x=x_value, line_width=1, line_dash='dot', line_color='rgba(148, 163, 184, 0.35)')
            fig.add_annotation(
                x=x_value,
                y=0.45,
                xref='x',
                yref='y',
                text=f'T{number}{letter}',
                showarrow=False,
                textangle=-90,
                font=dict(size=10, color='#cbd5e1'),
                opacity=0.95,
            )

    fig.update_layout(
        height=110,
        margin=dict(l=20, r=20, t=10, b=20),
        plot_bgcolor='#111827',
        paper_bgcolor='#111827',
        font=dict(color='#e5e7eb'),
        xaxis=dict(range=[0, max_distance], showgrid=False, zeroline=False, title=None, tickfont=dict(size=10)),
        yaxis=dict(range=[-0.25, 0.65], visible=False),
        dragmode=False,
    )
    return fig

def _short_label(label: str) -> str:
    return label.split(' - ')[0]


def _nearest_value_at_distance(tel: pd.DataFrame, y_column: str, distance: float) -> float | int | None:
    if tel is None or tel.empty or 'Distance' not in tel.columns or y_column not in tel.columns:
        return None
    tmp = tel[['Distance', y_column]].copy()
    tmp['Distance'] = pd.to_numeric(tmp['Distance'], errors='coerce')
    tmp = tmp.dropna(subset=['Distance'])
    if tmp.empty:
        return None
    idx = (tmp['Distance'] - float(distance)).abs().idxmin()
    value = tmp.loc[idx, y_column]
    if pd.isna(value):
        return None
    try:
        if y_column in ['nGear', 'RPM']:
            return int(value)
        if y_column == 'Brake':
            return int(bool(value)) * 100
        return round(float(value), 1)
    except Exception:
        return None


def _unit_suffix(y_column: str, y_title: str) -> str:
    if y_column == 'Brake':
        return '%'
    if y_column == 'Throttle':
        return '%'
    if y_column == 'Speed':
        return ' km/h'
    if y_column == 'RPM':
        return ''
    return f' {y_title}' if y_title else ''


def _annotation_side(cursor_x: float | None, x_min: float | None, x_max: float | None) -> tuple[str, int]:
    if cursor_x is None or x_min is None or x_max is None or not np.isfinite([cursor_x, x_min, x_max]).all() or x_max <= x_min:
        return 'left', 10
    frac = (float(cursor_x) - float(x_min)) / (float(x_max) - float(x_min))
    if frac > 0.72:
        return 'right', -10
    return 'left', 10


def _x_range_for_column(telemetry_map: Dict[str, pd.DataFrame], x_col: str) -> tuple[float | None, float | None]:
    values = []
    for tel in telemetry_map.values():
        if tel is None or tel.empty or x_col not in tel.columns:
            continue
        vals = pd.to_numeric(tel[x_col], errors='coerce').dropna()
        if not vals.empty:
            values.append((float(vals.min()), float(vals.max())))
    if not values:
        return None, None
    return min(v[0] for v in values), max(v[1] for v in values)


def add_cursor_value_box(fig: go.Figure, title: str, y_column: str, telemetry_map: Dict[str, pd.DataFrame], cursor_distance: float | None, y_title: str, color_map: Dict[str, str] | None = None, cursor_x: float | None = None, x_min: float | None = None, x_max: float | None = None):
    if cursor_distance is None or cursor_x is None:
        return
    color_map = color_map or {}
    lines = []
    suffix = _unit_suffix(y_column, y_title)
    for label, tel in telemetry_map.items():
        value = _nearest_value_at_distance(tel, y_column, float(cursor_distance))
        if value is None:
            continue
        color = color_map.get(label, '#e5e7eb')
        lines.append(f"<span style='color:{color}'><b>{_short_label(label)}</b>: {value}{suffix}</span>")
    if not lines:
        return
    xanchor, xshift = _annotation_side(cursor_x, x_min, x_max)
    fig.add_annotation(
        x=cursor_x,
        y=0.965,
        xref='x',
        yref='paper',
        xanchor=xanchor,
        yanchor='top',
        xshift=xshift,
        align='left',
        text=f"<b>{title}</b><br>" + '<br>'.join(lines),
        showarrow=False,
        bordercolor='rgba(148, 163, 184, 0.45)',
        borderwidth=1,
        bgcolor='rgba(15, 23, 42, 0.90)',
        font=dict(size=11, color='#e5e7eb'),
    )

def add_delta_value_box(fig: go.Figure, telemetry_map: Dict[str, pd.DataFrame], cursor_distance: float | None, color_map: Dict[str, str] | None = None, cursor_x: float | None = None, x_min: float | None = None, x_max: float | None = None):
    if cursor_distance is None or cursor_x is None:
        return
    from telemetry_service import delta_at_distance
    color_map = color_map or {}
    lines = []
    for label in telemetry_map.keys():
        delta = delta_at_distance(telemetry_map, label, float(cursor_distance))
        if delta is None:
            continue
        txt = '0.000' if abs(delta) < 0.0005 else f'{delta:+.3f}'
        color = color_map.get(label, '#e5e7eb')
        lines.append(f"<span style='color:{color}'><b>{_short_label(label)}</b>: {txt} s</span>")
    if not lines:
        return
    xanchor, xshift = _annotation_side(cursor_x, x_min, x_max)
    fig.add_annotation(
        x=cursor_x,
        y=0.965,
        xref='x',
        yref='paper',
        xanchor=xanchor,
        yanchor='top',
        xshift=xshift,
        align='left',
        text='<b>Delta</b><br>' + '<br>'.join(lines),
        showarrow=False,
        bordercolor='rgba(148, 163, 184, 0.45)',
        borderwidth=1,
        bgcolor='rgba(15, 23, 42, 0.90)',
        font=dict(size=11, color='#e5e7eb'),
    )

def add_corner_markers(fig: go.Figure, session, x_axis_mode: str, y: float | None = None):
    corners = get_corners(session)
    if corners is None:
        return
    for _, corner in corners.iterrows():
        distance = corner.get('Distance')
        if pd.isna(distance):
            continue
        if x_axis_mode == 'Kör %':
            max_distance = corners['Distance'].max()
            x_value = float(distance) / float(max_distance) * 100 if max_distance else float(distance)
        elif x_axis_mode == 'Idő':
            continue
        else:
            x_value = float(distance)
        number = corner.get('Number', '')
        letter = corner.get('Letter', '')
        fig.add_vline(x=x_value, line_width=1, line_dash='dot', opacity=0.25)
        fig.add_annotation(x=x_value, y=y if y is not None else 1, yref='y' if y is not None else 'paper', text=f'T{number}{letter}', showarrow=False, textangle=-90, font=dict(size=10), opacity=0.75)


def plot_overlay(title: str, y_column: str, telemetry_map: Dict[str, pd.DataFrame], session, y_title: str, x_axis_mode: str, cursor_distance: float | None = None, color_map: Dict[str, str] | None = None):
    x_col, x_title = axis_config(x_axis_mode)
    fig = go.Figure()
    color_map = color_map or {}
    max_y = None
    corners = get_corners(session)
    for label, tel in telemetry_map.items():
        if y_column not in tel.columns or x_col not in tel.columns:
            continue
        y = tel[y_column]
        if y_column == 'Brake':
            y = y.astype(int) * 100
        corner_labels = [corner_name_for_distance(corners, d) for d in pd.to_numeric(tel.get('Distance'), errors='coerce')]
        customdata = pd.DataFrame({
            'distance': pd.to_numeric(tel.get('Distance'), errors='coerce').round(1),
            'seconds': pd.to_numeric(tel.get('LapSeconds'), errors='coerce').round(3),
            'percent': pd.to_numeric(tel.get('LapPercent'), errors='coerce').round(1),
            'corner': corner_labels,
        })
        fig.add_trace(go.Scatter(x=tel[x_col], y=y, mode='lines+markers', name=label, line=dict(color=color_map.get(label), width=2), marker=dict(size=4, opacity=0.01, color=color_map.get(label)), customdata=customdata, hovertemplate=f'<b>{label}</b><br>Távolság: %{{customdata[0]}} m<br>Idő: %{{customdata[1]}} s<br>Kör: %{{customdata[2]}} %<br>Kanyar: %{{customdata[3]}}<br>{title}: %{{y}} {y_title}<extra></extra>'))
        try:
            candidate = float(pd.Series(y).max())
            max_y = candidate if max_y is None else max(max_y, candidate)
        except Exception:
            pass
    add_corner_markers(fig, session, x_axis_mode, y=max_y)
    cursor_x = cursor_x_from_distance(telemetry_map, x_axis_mode, cursor_distance)
    x_min, x_max = _x_range_for_column(telemetry_map, x_col)
    if cursor_x is not None:
        fig.add_vline(x=cursor_x, line_width=2, opacity=0.75)
    add_cursor_value_box(fig, title, y_column, telemetry_map, cursor_distance, y_title, color_map, cursor_x, x_min, x_max)
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, hovermode='x unified', height=300, margin=dict(l=20, r=20, t=50, b=30), plot_bgcolor='#111827', paper_bgcolor='#111827', font=dict(color='#e5e7eb'))
    fig.update_xaxes(gridcolor='#263241', zerolinecolor='#263241')
    fig.update_yaxes(gridcolor='#263241', zerolinecolor='#263241')
    return fig


def plot_delta(telemetry_map: Dict[str, pd.DataFrame], x_axis_mode: str, cursor_distance: float | None = None, color_map: Dict[str, str] | None = None):
    x_col, x_title = axis_config(x_axis_mode)
    labels = list(telemetry_map.keys())
    color_map = color_map or {}
    fig = go.Figure()
    if len(labels) < 2:
        fig.update_layout(title='Delta idő', height=300)
        return fig
    ref_label = labels[0]
    ref = telemetry_map[ref_label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
    ref_x = pd.to_numeric(ref[x_col], errors='coerce').to_numpy()
    ref_t = pd.to_numeric(ref['LapSeconds'], errors='coerce').to_numpy()
    mask = np.isfinite(ref_x) & np.isfinite(ref_t)
    ref_x, ref_t = ref_x[mask], ref_t[mask]
    if len(ref_x) < 5:
        return fig
    for label in labels[1:]:
        tel = telemetry_map[label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
        x = pd.to_numeric(tel[x_col], errors='coerce').to_numpy()
        t = pd.to_numeric(tel['LapSeconds'], errors='coerce').to_numpy()
        mask = np.isfinite(x) & np.isfinite(t)
        x, t = x[mask], t[mask]
        if len(x) < 5:
            continue
        lo, hi = max(ref_x.min(), x.min()), min(ref_x.max(), x.max())
        common_x = np.linspace(lo, hi, 350)
        fig.add_trace(go.Scatter(x=common_x, y=np.interp(common_x, x, t) - np.interp(common_x, ref_x, ref_t), mode='lines+markers', name=f'{label} vs {ref_label}', line=dict(color=color_map.get(label), width=2), marker=dict(size=4, opacity=0.01, color=color_map.get(label))))
    fig.add_hline(y=0, line_dash='dot', opacity=0.5)
    cursor_x = cursor_x_from_distance(telemetry_map, x_axis_mode, cursor_distance)
    x_min, x_max = _x_range_for_column(telemetry_map, x_col)
    if cursor_x is not None:
        fig.add_vline(x=cursor_x, line_width=2, opacity=0.75)
    add_delta_value_box(fig, telemetry_map, cursor_distance, color_map, cursor_x, x_min, x_max)
    fig.update_layout(title='Delta idő az első kiválasztott pilótához képest', xaxis_title=x_title, yaxis_title='mp', height=300, hovermode='x unified', margin=dict(l=20, r=20, t=50, b=30), plot_bgcolor='#111827', paper_bgcolor='#111827', font=dict(color='#e5e7eb'))
    return fig

from plotly.subplots import make_subplots


def _metric_rows(include_delta: bool) -> list[tuple[str, str, str]]:
    rows = [
        ('Sebesség', 'Speed', 'km/h'),
        ('Gázpedál állás', 'Throttle', '%'),
        ('Fékpedál állás', 'Brake', '%'),
        ('Sebességi fokozat', 'nGear', 'fokozat'),
        ('RPM', 'RPM', 'fordulat/perc'),
    ]
    if include_delta:
        rows.append(('Delta', '__delta__', 'mp'))
    return rows


def _format_metric_value(y_column: str, value) -> str:
    if value is None or pd.isna(value):
        return ''
    try:
        if y_column == 'Speed':
            return f'{float(value):.1f} km/h'
        if y_column == 'Throttle':
            return f'{float(value):.0f}%'
        if y_column == 'Brake':
            return f'{int(bool(value)) * 100}%'
        if y_column == 'nGear':
            return f'{int(value)}'
        if y_column == 'RPM':
            return f'{int(value)}'
        if y_column == '__delta__':
            return '0.000 s' if abs(float(value)) < 0.0005 else f'{float(value):+.3f} s'
        return str(value)
    except Exception:
        return str(value)


def _nearest_raw_value(tel: pd.DataFrame, y_column: str, distance: float):
    if tel is None or tel.empty or 'Distance' not in tel.columns or y_column not in tel.columns:
        return None
    tmp = tel[['Distance', y_column]].copy()
    tmp['Distance'] = pd.to_numeric(tmp['Distance'], errors='coerce')
    tmp = tmp.dropna(subset=['Distance'])
    if tmp.empty:
        return None
    idx = (tmp['Distance'] - float(distance)).abs().idxmin()
    return tmp.loc[idx, y_column]


def _add_row_cursor_box(fig: go.Figure, row: int, title: str, y_column: str, telemetry_map: Dict[str, pd.DataFrame], cursor_distance: float | None, color_map: Dict[str, str], cursor_x: float | None, x_min: float | None, x_max: float | None):
    if cursor_distance is None or cursor_x is None:
        return
    lines = []
    if y_column == '__delta__':
        from telemetry_service import delta_at_distance
        for label in telemetry_map.keys():
            value = delta_at_distance(telemetry_map, label, float(cursor_distance))
            if value is None:
                continue
            color = color_map.get(label, '#e5e7eb')
            lines.append(f"<span style='color:{color}'><b>{_short_label(label)}</b>: {_format_metric_value(y_column, value)}</span>")
    else:
        for label, tel in telemetry_map.items():
            value = _nearest_raw_value(tel, y_column, float(cursor_distance))
            if value is None:
                continue
            color = color_map.get(label, '#e5e7eb')
            lines.append(f"<span style='color:{color}'><b>{_short_label(label)}</b>: {_format_metric_value(y_column, value)}</span>")
    if not lines:
        return
    xanchor, xshift = _annotation_side(cursor_x, x_min, x_max)
    fig.add_annotation(
        x=cursor_x,
        y=0.98,
        xref=f'x{row}' if row > 1 else 'x',
        yref=f'y{row} domain' if row > 1 else 'y domain',
        xanchor=xanchor,
        yanchor='top',
        xshift=xshift,
        align='left',
        text=f"<b>{title}</b><br>" + '<br>'.join(lines),
        showarrow=False,
        bordercolor='rgba(148, 163, 184, 0.45)',
        borderwidth=1,
        bgcolor='rgba(15, 23, 42, 0.92)',
        font=dict(size=11, color='#e5e7eb'),
    )


def _add_corner_markers_to_stack(fig: go.Figure, session, x_axis_mode: str, row_count: int, yref_prefix: str = 'paper'):
    corners = get_corners(session)
    if corners is None or corners.empty or 'Distance' not in corners.columns:
        return
    max_corner_distance = pd.to_numeric(corners['Distance'], errors='coerce').max()
    for _, corner in corners.iterrows():
        distance = pd.to_numeric(corner.get('Distance'), errors='coerce')
        if pd.isna(distance):
            continue
        if x_axis_mode == 'Idő':
            continue
        if x_axis_mode == 'Kör %':
            x_value = float(distance) / float(max_corner_distance) * 100 if pd.notna(max_corner_distance) and float(max_corner_distance) > 0 else float(distance)
        else:
            x_value = float(distance)
        number = corner.get('Number', '')
        letter = corner.get('Letter', '')
        for row in range(1, row_count + 1):
            fig.add_vline(x=x_value, row=row, col=1, line_width=1, line_dash='dot', line_color='rgba(148, 163, 184, 0.25)')
            fig.add_annotation(
                x=x_value,
                y=0.95,
                xref=f'x{row}' if row > 1 else 'x',
                yref=f'y{row} domain' if row > 1 else 'y domain',
                text=f'T{number}{letter}',
                showarrow=False,
                textangle=-90,
                font=dict(size=9, color='#cbd5e1'),
                opacity=0.85,
            )


def _x_value_to_distance_for_stack(x_value: np.ndarray, x_axis_mode: str, telemetry_map: Dict[str, pd.DataFrame]) -> np.ndarray:
    if x_axis_mode == 'Távolság':
        return x_value
    max_dist = max([
        pd.to_numeric(t.get('Distance'), errors='coerce').max()
        for t in telemetry_map.values()
        if 'Distance' in t.columns
    ] or [0])
    if x_axis_mode == 'Kör %':
        return x_value / 100.0 * float(max_dist) if pd.notna(max_dist) and float(max_dist) > 0 else x_value
    return x_value


def plot_telemetry_stack(telemetry_map: Dict[str, pd.DataFrame], session, x_axis_mode: str, cursor_distance: float | None = None, color_map: Dict[str, str] | None = None):
    """One shared-x telemetry figure.

    This replaces separate Plotly charts so browser zoom/pan applies to every telemetry row at once.
    Humanity survives another synchronized-axis problem. Barely.
    """
    color_map = color_map or {}
    x_col, x_title = axis_config(x_axis_mode)
    include_delta = len(telemetry_map) >= 2
    rows = _metric_rows(include_delta)
    fig = make_subplots(
        rows=len(rows),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        subplot_titles=[r[0] for r in rows],
    )
    corners = get_corners(session)

    for row_idx, (title, y_column, y_title) in enumerate(rows, start=1):
        if y_column == '__delta__':
            labels = list(telemetry_map.keys())
            ref_label = labels[0]
            ref = telemetry_map[ref_label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
            ref_x = pd.to_numeric(ref[x_col], errors='coerce').to_numpy()
            ref_t = pd.to_numeric(ref['LapSeconds'], errors='coerce').to_numpy()
            mask = np.isfinite(ref_x) & np.isfinite(ref_t)
            ref_x, ref_t = ref_x[mask], ref_t[mask]
            if len(ref_x) >= 5:
                for label in labels[1:]:
                    tel = telemetry_map[label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
                    x = pd.to_numeric(tel[x_col], errors='coerce').to_numpy()
                    t = pd.to_numeric(tel['LapSeconds'], errors='coerce').to_numpy()
                    mask = np.isfinite(x) & np.isfinite(t)
                    x, t = x[mask], t[mask]
                    if len(x) < 5:
                        continue
                    lo, hi = max(ref_x.min(), x.min()), min(ref_x.max(), x.max())
                    common_x = np.linspace(lo, hi, 350)
                    y = np.interp(common_x, x, t) - np.interp(common_x, ref_x, ref_t)
                    custom_distance = _x_value_to_distance_for_stack(common_x, x_axis_mode, telemetry_map)
                    fig.add_trace(
                        go.Scatter(
                            x=common_x,
                            y=y,
                            mode='lines+markers',
                            name=f'{label} vs {ref_label}',
                            legendgroup=label,
                            line=dict(color=color_map.get(label), width=2),
                            marker=dict(size=4, opacity=0.01, color=color_map.get(label)),
                            customdata=np.column_stack([np.round(custom_distance, 1)]),
                            hovertemplate='<b>%{fullData.name}</b><br>Távolság: %{customdata[0]} m<br>Delta: %{y:.3f} s<extra></extra>',
                            showlegend=True,
                        ),
                        row=row_idx,
                        col=1,
                    )
            fig.add_hline(y=0, row=row_idx, col=1, line_dash='dot', opacity=0.45)
        else:
            for label, tel in telemetry_map.items():
                if y_column not in tel.columns or x_col not in tel.columns:
                    continue
                y = tel[y_column]
                if y_column == 'Brake':
                    y = y.astype(int) * 100
                corner_labels = [corner_name_for_distance(corners, d) for d in pd.to_numeric(tel.get('Distance'), errors='coerce')]
                customdata = pd.DataFrame({
                    'distance': pd.to_numeric(tel.get('Distance'), errors='coerce').round(1),
                    'seconds': pd.to_numeric(tel.get('LapSeconds'), errors='coerce').round(3),
                    'percent': pd.to_numeric(tel.get('LapPercent'), errors='coerce').round(1),
                    'corner': corner_labels,
                })
                fig.add_trace(
                    go.Scatter(
                        x=tel[x_col],
                        y=y,
                        mode='lines+markers',
                        name=label,
                        legendgroup=label,
                        line=dict(color=color_map.get(label), width=2),
                        marker=dict(size=4, opacity=0.01, color=color_map.get(label)),
                        customdata=customdata,
                        hovertemplate=(
                            f'<b>{label}</b><br>'
                            'Távolság: %{customdata[0]} m<br>'
                            'Idő: %{customdata[1]} s<br>'
                            'Kör: %{customdata[2]} %<br>'
                            'Kanyar: %{customdata[3]}<br>'
                            f'{title}: %{{y}} {y_title}<extra></extra>'
                        ),
                        showlegend=(row_idx == 1),
                    ),
                    row=row_idx,
                    col=1,
                )

        fig.update_yaxes(title_text=y_title, row=row_idx, col=1, gridcolor='#263241', zerolinecolor='#263241')

    _add_corner_markers_to_stack(fig, session, x_axis_mode, len(rows))

    cursor_x = cursor_x_from_distance(telemetry_map, x_axis_mode, cursor_distance)
    x_min, x_max = _x_range_for_column(telemetry_map, x_col)
    if cursor_x is not None:
        for row_idx, (title, y_column, y_title) in enumerate(rows, start=1):
            fig.add_vline(x=cursor_x, row=row_idx, col=1, line_width=2, opacity=0.75)
            _add_row_cursor_box(fig, row_idx, title, y_column, telemetry_map, cursor_distance, color_map, cursor_x, x_min, x_max)

    fig.update_xaxes(title_text=x_title, row=len(rows), col=1, gridcolor='#263241', zerolinecolor='#263241')
    for row_idx in range(1, len(rows)):
        fig.update_xaxes(showticklabels=False, row=row_idx, col=1, gridcolor='#263241', zerolinecolor='#263241')

    fig.update_layout(
        height=max(920, 185 * len(rows)),
        hovermode='x unified',
        dragmode='zoom',
        margin=dict(l=24, r=24, t=48, b=42),
        plot_bgcolor='#111827',
        paper_bgcolor='#111827',
        font=dict(color='#e5e7eb'),
        legend=dict(orientation='v', x=1.01, y=1.0),
        title='Telemetria - közös zoom',
    )
    return fig



def telemetry_live_component_html(telemetry_map: Dict[str, pd.DataFrame], session, x_axis_mode: str, color_map: Dict[str, str] | None = None) -> str:
    """Client-side synchronized telemetry charts.

    Streamlit reruns are too slow for live mousemove cursor syncing. This component keeps the
    interaction in the browser: hover, cursor labels and zoom are handled by Plotly.js directly.
    """
    color_map = color_map or {}
    x_col, x_title = axis_config(x_axis_mode)
    corners = get_corners(session)

    metrics = [
        {'title': 'Sebesség', 'column': 'Speed', 'unit': 'km/h', 'format': 'speed'},
        {'title': 'Gázpedál állás', 'column': 'Throttle', 'unit': '%', 'format': 'percent'},
        {'title': 'Fékpedál állás', 'column': 'Brake', 'unit': '%', 'format': 'brake'},
        {'title': 'Sebességi fokozat', 'column': 'nGear', 'unit': 'fokozat', 'format': 'gear'},
        {'title': 'RPM', 'column': 'RPM', 'unit': 'fordulat/perc', 'format': 'rpm'},
    ]
    if len(telemetry_map) >= 2:
        metrics.append({'title': 'Delta idő', 'column': '__delta__', 'unit': 's', 'format': 'delta'})

    def clean_number_list(series):
        vals = pd.to_numeric(series, errors='coerce')
        return [None if pd.isna(v) else float(v) for v in vals]

    def axis_x_values(tel: pd.DataFrame):
        if x_col in tel.columns:
            return clean_number_list(tel[x_col])
        return []

    labels = list(telemetry_map.keys())
    max_dist = max([
        pd.to_numeric(t.get('Distance'), errors='coerce').max()
        for t in telemetry_map.values()
        if 'Distance' in t.columns
    ] or [0])
    if pd.isna(max_dist) or float(max_dist) <= 0:
        max_dist = 1.0
    max_dist = float(max_dist)

    # Delta data on the same x-axis as the current view, using the first selected driver as reference.
    delta_series = {}
    if len(labels) >= 2:
        ref_label = labels[0]
        ref = telemetry_map[ref_label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
        ref_x = pd.to_numeric(ref[x_col], errors='coerce').to_numpy()
        ref_t = pd.to_numeric(ref['LapSeconds'], errors='coerce').to_numpy()
        mask = np.isfinite(ref_x) & np.isfinite(ref_t)
        ref_x, ref_t = ref_x[mask], ref_t[mask]
        if len(ref_x) >= 5:
            for label in labels[1:]:
                tel = telemetry_map[label].dropna(subset=[x_col, 'LapSeconds']).sort_values(x_col)
                cur_x = pd.to_numeric(tel[x_col], errors='coerce').to_numpy()
                cur_t = pd.to_numeric(tel['LapSeconds'], errors='coerce').to_numpy()
                mask = np.isfinite(cur_x) & np.isfinite(cur_t)
                cur_x, cur_t = cur_x[mask], cur_t[mask]
                if len(cur_x) < 5:
                    continue
                lo, hi = max(ref_x.min(), cur_x.min()), min(ref_x.max(), cur_x.max())
                common_x = np.linspace(lo, hi, 450)
                common_y = np.interp(common_x, cur_x, cur_t) - np.interp(common_x, ref_x, ref_t)
                if x_axis_mode == 'Távolság':
                    common_d = common_x
                elif x_axis_mode == 'Kör %':
                    common_d = common_x / 100.0 * max_dist
                else:
                    # Time mode: use current driver's distance by lap seconds.
                    dist_source = telemetry_map[label][['LapSeconds', 'Distance']].dropna().sort_values('LapSeconds')
                    if len(dist_source) >= 2:
                        common_d = np.interp(common_x, pd.to_numeric(dist_source['LapSeconds'], errors='coerce'), pd.to_numeric(dist_source['Distance'], errors='coerce'))
                    else:
                        common_d = common_x
                delta_series[label] = {
                    'x': [float(v) for v in common_x],
                    'distance': [float(v) for v in common_d],
                    'y': [float(v) for v in common_y],
                }

    traces_by_metric = []
    snapshot_data = {}
    for metric in metrics:
        metric_traces = []
        col = metric['column']
        if col == '__delta__':
            for label, values in delta_series.items():
                metric_traces.append({
                    'label': f'{_short_label(label)} vs {_short_label(labels[0])}',
                    'baseLabel': label,
                    'x': values['x'],
                    'distance': values['distance'],
                    'y': values['y'],
                    'color': color_map.get(label, '#e5e7eb'),
                })
        else:
            for label, tel in telemetry_map.items():
                if col not in tel.columns or x_col not in tel.columns or 'Distance' not in tel.columns:
                    continue
                y_series = tel[col]
                if col == 'Brake':
                    y_values = [int(bool(v)) * 100 if pd.notna(v) else None for v in y_series]
                else:
                    y_values = clean_number_list(y_series)
                metric_traces.append({
                    'label': label,
                    'baseLabel': label,
                    'x': axis_x_values(tel),
                    'distance': clean_number_list(tel['Distance']),
                    'y': y_values,
                    'color': color_map.get(label, '#e5e7eb'),
                })
        traces_by_metric.append({'metric': metric, 'traces': metric_traces})

    # Snapshot source is always original telemetry, so value boxes can show all drivers on every metric.
    for label, tel in telemetry_map.items():
        snapshot_data[label] = {
            'short': _short_label(label),
            'color': color_map.get(label, '#e5e7eb'),
            'distance': clean_number_list(tel.get('Distance', pd.Series(dtype=float))),
            'Speed': clean_number_list(tel.get('Speed', pd.Series(dtype=float))) if 'Speed' in tel.columns else [],
            'Throttle': clean_number_list(tel.get('Throttle', pd.Series(dtype=float))) if 'Throttle' in tel.columns else [],
            'Brake': [int(bool(v)) * 100 if pd.notna(v) else None for v in tel.get('Brake', pd.Series(dtype=float))] if 'Brake' in tel.columns else [],
            'nGear': clean_number_list(tel.get('nGear', pd.Series(dtype=float))) if 'nGear' in tel.columns else [],
            'RPM': clean_number_list(tel.get('RPM', pd.Series(dtype=float))) if 'RPM' in tel.columns else [],
            'LapSeconds': clean_number_list(tel.get('LapSeconds', pd.Series(dtype=float))) if 'LapSeconds' in tel.columns else [],
        }

    if corners is not None and not corners.empty and 'Distance' in corners.columns:
        corner_payload = []
        max_corner_distance = pd.to_numeric(corners['Distance'], errors='coerce').max()
        for _, c in corners.iterrows():
            d = pd.to_numeric(c.get('Distance'), errors='coerce')
            if pd.isna(d):
                continue
            if x_axis_mode == 'Idő':
                continue
            if x_axis_mode == 'Kör %':
                x_val = float(d) / float(max_corner_distance) * 100 if pd.notna(max_corner_distance) and float(max_corner_distance) > 0 else float(d)
            else:
                x_val = float(d)
            corner_payload.append({'x': x_val, 'distance': float(d), 'text': f"T{c.get('Number', '')}{c.get('Letter', '')}"})
    else:
        corner_payload = []

    payload = {
        'xTitle': x_title,
        'xAxisMode': x_axis_mode,
        'maxDistance': max_dist,
        'metrics': metrics,
        'charts': traces_by_metric,
        'snapshot': snapshot_data,
        'corners': corner_payload,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    return f"""
<!doctype html>
<html>
<head>
  <meta charset='utf-8'>
  <script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>
  <style>
    html, body {{ margin:0; padding:0; background:#0b0f14; color:#e5e7eb; font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }}
    .hint {{ color:#94a3b8; font-size:13px; margin: 0 0 12px 0; }}
    .chart {{ width:100%; height:360px; margin: 0 0 16px 0; border-radius: 10px; overflow:hidden; background:#111827; }}
    .chart-title {{ font-weight:700; margin: 10px 0 6px 0; color:#f8fafc; }}
  </style>
</head>
<body>
  <div class='hint'>Mozgasd az egeret bármelyik grafikonon: minden telemetriaablak ugyanarra a pontra ugrik, értékdobozzal. Zoomoláskor a többi grafikon is követi. Igen, ez végre nem szerveroldali csiga.</div>
  <div id='charts'></div>
<script>
const DATA = {payload_json};
const chartsRoot = document.getElementById('charts');
let chartIds = [];
let syncingZoom = false;
let lastDistance = null;

function fmt(value, format) {{
  if (value === null || value === undefined || Number.isNaN(value)) return '';
  if (format === 'speed') return Number(value).toFixed(1) + ' km/h';
  if (format === 'percent') return Number(value).toFixed(0) + '%';
  if (format === 'brake') return Number(value).toFixed(0) + '%';
  if (format === 'gear') return String(Math.round(Number(value)));
  if (format === 'rpm') return String(Math.round(Number(value)));
  if (format === 'delta') {{
    const n = Number(value);
    if (Math.abs(n) < 0.0005) return '0.000 s';
    return (n > 0 ? '+' : '') + n.toFixed(3) + ' s';
  }}
  return String(value);
}}

function nearestIndex(arr, target) {{
  if (!arr || arr.length === 0) return -1;
  let best = -1, bestDiff = Infinity;
  for (let i = 0; i < arr.length; i++) {{
    const v = arr[i];
    if (v === null || v === undefined || Number.isNaN(v)) continue;
    const d = Math.abs(Number(v) - Number(target));
    if (d < bestDiff) {{ best = i; bestDiff = d; }}
  }}
  return best;
}}

function distanceToX(distance, chartIndex) {{
  const mode = DATA.xAxisMode;
  if (mode === 'Távolság') return distance;
  if (mode === 'Kör %') return distance / DATA.maxDistance * 100.0;
  const firstTrace = DATA.charts[chartIndex]?.traces?.[0];
  if (!firstTrace) return distance;
  const idx = nearestIndex(firstTrace.distance, distance);
  if (idx < 0) return distance;
  return firstTrace.x[idx];
}}

function metricValueLines(metric) {{
  let lines = [];
  if (metric.column === '__delta__') {{
    const refLabel = Object.keys(DATA.snapshot)[0];
    const ref = DATA.snapshot[refLabel];
    const refIdx = nearestIndex(ref.distance, lastDistance);
    const refTime = refIdx >= 0 ? ref.LapSeconds[refIdx] : null;
    for (const [label, s] of Object.entries(DATA.snapshot)) {{
      const idx = nearestIndex(s.distance, lastDistance);
      if (idx < 0 || refTime === null || s.LapSeconds.length === 0) continue;
      const value = s.LapSeconds[idx] - refTime;
      lines.push(`<span style="color:${{s.color}}"><b>${{s.short}}</b>: ${{fmt(value, 'delta')}}</span>`);
    }}
    return lines;
  }}
  for (const [label, s] of Object.entries(DATA.snapshot)) {{
    const idx = nearestIndex(s.distance, lastDistance);
    if (idx < 0) continue;
    const arr = s[metric.column];
    if (!arr || arr.length <= idx) continue;
    lines.push(`<span style="color:${{s.color}}"><b>${{s.short}}</b>: ${{fmt(arr[idx], metric.format)}}</span>`);
  }}
  return lines;
}}

function boxAnnotation(chartIndex, metric, xVal) {{
  const lines = metricValueLines(metric);
  if (!lines.length) return null;
  const gd = document.getElementById(chartIds[chartIndex]);
  let xr = gd.layout.xaxis.range || gd._fullLayout.xaxis.range;
  let frac = 0.5;
  if (xr && xr.length >= 2) frac = (xVal - xr[0]) / (xr[1] - xr[0]);
  const leftSide = frac > 0.68;
  return {{
    x: xVal,
    y: 0.96,
    xref: 'x',
    yref: 'paper',
    xanchor: leftSide ? 'right' : 'left',
    yanchor: 'top',
    xshift: leftSide ? -12 : 12,
    align: 'left',
    text: `<b>${{metric.title}}</b><br>` + lines.join('<br>'),
    showarrow: false,
    bordercolor: 'rgba(148,163,184,0.45)',
    borderwidth: 1,
    bgcolor: 'rgba(15,23,42,0.92)',
    font: {{size: 11, color: '#e5e7eb'}}
  }};
}}

function cornerShapesAndAnnotations() {{
  let shapes = [];
  let annotations = [];
  for (const c of DATA.corners) {{
    shapes.push({{type:'line', x0:c.x, x1:c.x, y0:0, y1:1, xref:'x', yref:'paper', line:{{color:'rgba(148,163,184,0.25)', width:1, dash:'dot'}}}});
    annotations.push({{x:c.x, y:0.96, xref:'x', yref:'paper', text:c.text, showarrow:false, textangle:-90, font:{{size:10, color:'#cbd5e1'}}, opacity:0.85}});
  }}
  return [shapes, annotations];
}}

function updateAll(distance) {{
  lastDistance = Number(distance);
  for (let i = 0; i < chartIds.length; i++) {{
    const gd = document.getElementById(chartIds[i]);
    const metric = DATA.metrics[i];
    const xVal = distanceToX(lastDistance, i);
    const [cornerShapes, cornerAnns] = cornerShapesAndAnnotations();
    const cursorShape = {{type:'line', x0:xVal, x1:xVal, y0:0, y1:1, xref:'x', yref:'paper', line:{{color:'rgba(248,250,252,0.85)', width:2}}}};
    const box = boxAnnotation(i, metric, xVal);
    const annotations = box ? cornerAnns.concat([box]) : cornerAnns;
    Plotly.relayout(gd, {{shapes: cornerShapes.concat([cursorShape]), annotations: annotations}});
  }}
}}

function makeLayout(metric) {{
  const [cornerShapes, cornerAnns] = cornerShapesAndAnnotations();
  return {{
    title: {{text: metric.title, font: {{color:'#e5e7eb', size:16}}}},
    height: 360,
    margin: {{l:56, r:28, t:50, b:48}},
    plot_bgcolor:'#111827', paper_bgcolor:'#111827',
    font: {{color:'#e5e7eb'}},
    hovermode:'x unified',
    dragmode:'zoom',
    xaxis: {{title: DATA.xTitle, gridcolor:'#263241', zerolinecolor:'#263241'}},
    yaxis: {{title: metric.unit, gridcolor:'#263241', zerolinecolor:'#263241'}},
    legend: {{orientation:'v', x:1.01, y:1}},
    shapes: cornerShapes,
    annotations: cornerAnns,
  }};
}}

function build() {{
  DATA.charts.forEach((chart, idx) => {{
    const div = document.createElement('div');
    const id = 'telemetry-chart-' + idx;
    div.id = id;
    div.className = 'chart';
    chartsRoot.appendChild(div);
    chartIds.push(id);

    const traces = chart.traces.map(t => ({{
      x: t.x,
      y: t.y,
      customdata: t.distance.map(d => [d]),
      mode: 'lines+markers',
      type: 'scattergl',
      name: t.label,
      line: {{color: t.color, width: 2}},
      marker: {{size: 5, opacity: 0.001, color: t.color}},
      hovertemplate: `<b>%{{fullData.name}}</b><br>Távolság: %{{customdata[0]:.1f}} m<br>Érték: %{{y}}<extra></extra>`
    }}));
    Plotly.newPlot(id, traces, makeLayout(chart.metric), {{responsive:true, displaylogo:false, scrollZoom:true}});

    const gd = document.getElementById(id);
    gd.on('plotly_hover', ev => {{
      if (!ev || !ev.points || !ev.points.length) return;
      const cd = ev.points[0].customdata;
      const d = Array.isArray(cd) ? cd[0] : cd;
      if (d !== null && d !== undefined && !Number.isNaN(Number(d))) updateAll(Number(d));
    }});
    gd.on('plotly_click', ev => {{
      if (!ev || !ev.points || !ev.points.length) return;
      const cd = ev.points[0].customdata;
      const d = Array.isArray(cd) ? cd[0] : cd;
      if (d !== null && d !== undefined && !Number.isNaN(Number(d))) updateAll(Number(d));
    }});
    gd.on('plotly_relayout', ev => {{
      if (syncingZoom) return;
      const r0 = ev['xaxis.range[0]'];
      const r1 = ev['xaxis.range[1]'];
      const auto = ev['xaxis.autorange'];
      if ((r0 === undefined || r1 === undefined) && auto === undefined) return;
      syncingZoom = true;
      const updates = auto ? {{'xaxis.autorange': true}} : {{'xaxis.range': [r0, r1]}};
      Promise.all(chartIds.filter(other => other !== id).map(other => Plotly.relayout(other, updates))).finally(() => {{ syncingZoom = false; }});
    }});
  }});
}}

if (window.Plotly) build();
else chartsRoot.innerHTML = '<div style="color:#f87171;padding:16px">A Plotly.js nem töltődött be. A böngésző vagy hálózat megint úgy döntött, hogy kalandot csinál egy grafikonból.</div>';
</script>
</body>
</html>
"""
