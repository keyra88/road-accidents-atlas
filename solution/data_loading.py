import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_records(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
        records = payload.get("features")
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Ожидается GeoJSON FeatureCollection или список записей.")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Выгрузка должна содержать список объектов JSON.")
    return records


def properties(record: dict) -> dict:
    if record.get("type") == "Feature":
        value = record.get("properties")
        return value if isinstance(value, dict) else {}
    return record


def audit_and_prepare_coordinates(
        frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return frame.copy(), frame.copy(), frame.copy()

    lat_min = 55.0 + 9.0 / 60.0
    lat_max = 56.0 + 47.0 / 60.0
    lon_min = 38.0 + 17.0 / 60.0
    lon_max = 42.0 + 58.0 / 60.0

    df_c = frame.copy()
    zero_mask = (
            ((df_c["latitude"] == 0) & (df_c["longitude"] == 0))
            | df_c["latitude"].isna()
            | df_c["longitude"].isna()
    )

    df_c["coord_issue"] = "Корректные"
    df_c.loc[zero_mask, "coord_issue"] = "Пропуск координат (0, 0)"

    in_bbox = df_c["latitude"].between(lat_min, lat_max) & df_c["longitude"].between(lon_min, lon_max)
    outlier_mask = ~in_bbox & ~zero_mask
    df_c.loc[outlier_mask, "coord_issue"] = "Выброс / вне границ региона"

    valid_mask = in_bbox & ~zero_mask
    df_c["map_valid"] = valid_mask

    valid_df = df_c[valid_mask].copy()
    invalid_df = df_c[~valid_mask].copy()
    return valid_df, invalid_df, df_c


def records_to_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for index, record in enumerate(records):
        props = properties(record)
        row = {
            key: props.get(key)
            for key in (
                "id", "datetime", "region", "category", "severity", "light", "weather",
                "participants_count", "injured_count", "dead_count",
            )
        }
        row["source_row"] = index
        geometry = record.get("geometry")
        geometry = geometry if isinstance(geometry, dict) else {}
        coords = geometry.get("coordinates")
        if geometry.get("type") == "Point" and isinstance(coords, list) and len(coords) >= 2:
            row["longitude"], row["latitude"] = coords[:2]
        else:
            point = props.get("point")
            point = point if isinstance(point, dict) else {}
            row["longitude"], row["latitude"] = point.get("long"), point.get("lat")

        driver_exps = []
        for veh in props.get("vehicles", []):
            if isinstance(veh, dict):
                for part in veh.get("participants", []):
                    if isinstance(part, dict) and part.get("role") == "Водитель":
                        exp = part.get("years_of_driving_experience")
                        if exp is not None:
                            try:
                                driver_exps.append(int(exp))
                            except (ValueError, TypeError):
                                pass
        exp_str = ", ".join(map(str, driver_exps)) if driver_exps else None
        row["driving_experience"] = exp_str
        row["driver_experience"] = exp_str
        row["experience"] = exp_str
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["datetime_raw"] = frame["datetime"]
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce", format="mixed")
    for name in ("longitude", "latitude", "participants_count", "injured_count", "dead_count"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce").fillna(0)
    _, _, frame = audit_and_prepare_coordinates(frame)
    return frame


def compute_hexbins(points: pd.DataFrame, n_bins: int = 35) -> pd.DataFrame:
    if points.empty:
        return pd.DataFrame()
    lons = points["longitude"].values
    lats = points["latitude"].values
    x_min, x_max = float(lons.min()), float(lons.max())
    y_min, y_max = float(lats.min()), float(lats.max())
    if x_min == x_max or y_min == y_max:
        temp = points.copy()
        temp["hex_lat"] = temp["latitude"]
        temp["hex_lon"] = temp["longitude"]
        return temp.groupby(["hex_lat", "hex_lon"]).agg(
            dtp_count=("id", "count"), dead_count=("dead_count", "sum"), injured_count=("injured_count", "sum")
        ).reset_index()

    lat_factor = float(np.cos(np.radians(56.0)))
    dx = (x_max - x_min) / max(n_bins, 5)
    dy = dx * np.sqrt(3) / 2 / lat_factor

    i0 = np.round((lons - x_min) / dx)
    j0 = np.round((lats - y_min) / (dy * 2))
    c0_x = x_min + i0 * dx
    c0_y = y_min + j0 * dy * 2

    i1 = np.round((lons - x_min - 0.5 * dx) / dx)
    j1 = np.round((lats - y_min - dy) / (dy * 2))
    c1_x = x_min + (i1 + 0.5) * dx
    c1_y = y_min + (j1 + 0.5) * dy * 2

    dist0_sq = ((lons - c0_x) * lat_factor) ** 2 + (lats - c0_y) ** 2
    dist1_sq = ((lons - c1_x) * lat_factor) ** 2 + (lats - c1_y) ** 2

    use_1 = dist1_sq < dist0_sq
    temp = points.copy()
    temp["hex_lon"] = np.round(np.where(use_1, c1_x, c0_x), 5)
    temp["hex_lat"] = np.round(np.where(use_1, c1_y, c0_y), 5)

    hex_agg = temp.groupby(["hex_lat", "hex_lon"]).agg(
        dtp_count=("id", "count"),
        dead_count=("dead_count", "sum"),
        injured_count=("injured_count", "sum"),
    ).reset_index()
    hex_agg["lethality"] = (hex_agg["dead_count"] / hex_agg["dtp_count"] * 100).round(2)
    return hex_agg


def compute_territories(points: pd.DataFrame) -> pd.DataFrame:
    if points.empty:
        return pd.DataFrame()
    reg_agg = points.groupby("region").agg(
        dtp_count=("id", "count"),
        dead_count=("dead_count", "sum"),
        injured_count=("injured_count", "sum"),
        participants_count=("participants_count", "sum"),
        lat=("latitude", "median"),
        lon=("longitude", "median"),
    ).reset_index()
    reg_agg["lethality"] = (reg_agg["dead_count"] / reg_agg["dtp_count"] * 100).round(2)
    reg_agg["victims_count"] = reg_agg["dead_count"] + reg_agg["injured_count"]
    return reg_agg
