import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from data_loading import load_records, records_to_frame
from pages import (
    render_overview,
    render_weather,
    render_light,
    render_drivers,
    render_geography,
    render_territories,
    render_source,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
FILTER_PREFIX = "filter_"
LABELS = {"region": "Территория", "category": "Тип ДТП", "severity": "Последствия"}

st.set_page_config(page_title="Атлас аварийности", page_icon="🗺️", layout="wide")


@st.cache_data(show_spinner="Читаем выгрузку…")
def read_data(path: str, modified_ns: int, size: int) -> tuple[list[dict], pd.DataFrame]:
    records = load_records(Path(path))
    return records, records_to_frame(records)


def reset_filters() -> None:
    for key in list(st.session_state):
        if str(key).startswith(FILTER_PREFIX):
            del st.session_state[key]


def main() -> None:
    st.title("Атлас аварийности")
    files = sorted(DATA_DIR.glob("*.geojson")) + sorted(DATA_DIR.glob("*.json"))
    files = [p for p in files if not p.name.endswith(".source.json")]
    if not files:
        st.warning("В `data/raw` пока нет выгрузки. Скачайте GeoJSON нужного региона с «Карты ДТП» и импортируйте его.")
        st.code(
            "python data/import_data.py /path/to/region.geojson.zip",
            language="bash",
        )
        st.link_button("Открыть открытые данные «Карты ДТП»", "https://dtp-stat.ru/opendata/")
        st.markdown("Подробная инструкция по загрузке и структуре данных — в `data/README.md`.")
        return

    selected_path = st.sidebar.selectbox(
        "Выгрузка", files, format_func=lambda p: p.name,
        key="source_file", on_change=reset_filters,
    )
    try:
        stat = selected_path.stat()
        records, frame = read_data(str(selected_path), stat.st_mtime_ns, stat.st_size)
    except (ValueError, OSError, TypeError) as error:
        st.error(f"Не удалось прочитать выгрузку: {error}")
        return
    if frame.empty:
        st.warning("Файл содержит пустой список записей.")
        return

    invalid_dates = int(frame["datetime"].isna().sum())
    invalid_coords_total = int((~frame["map_valid"]).sum())
    duplicate_ids = int(frame.loc[frame["id"].notna(), "id"].duplicated().sum())
    st.sidebar.caption(f"Исходных записей: {len(frame):,}")
    st.sidebar.caption(
        f"Без распознанной даты: {invalid_dates:,}. "
        f"С невалидными геоданными: {invalid_coords_total:,}. "
        f"Повторных непустых ID: {duplicate_ids:,}. Дубликаты не удалены."
    )
    dated = frame[frame["datetime"].notna()]
    if dated.empty:
        st.error("Нет распознанных дат. Проверьте исходный формат и загрузчик.")
        st.dataframe(frame.head(20), hide_index=True)
        return

    first, last = dated["datetime"].min().date(), dated["datetime"].max().date()
    st.sidebar.button("Сбросить фильтры", on_click=reset_filters)
    period = st.sidebar.date_input(
        "Период", value=(first, last), min_value=first, max_value=last,
        key="filter_period",
    )
    if len(period) != 2:
        st.info("Выберите начало и конец периода.")
        return
    start, end = period
    filtered_slice = dated[
        (dated["datetime"] >= pd.Timestamp(start))
        & (dated["datetime"] < pd.Timestamp(end) + pd.Timedelta(days=1))
    ].copy()
    for column, title in list(LABELS.items())[:2]:
        include_all = st.sidebar.checkbox(
            "Все территории" if column == "region" else "Все типы ДТП",
            value=True, key=f"filter_all_{column}",
        )
        if include_all:
            continue
        values = frame[column]
        options = sorted(values.dropna().astype(str).unique().tolist())
        if values.isna().any():
            options.append(None)
        selected = st.sidebar.multiselect(
            title, options, default=[],
            format_func=lambda value: "〈значение отсутствует〉" if value is None else value,
            key=f"filter_{column}",
        )
        mask = filtered_slice[column].astype("string").isin([v for v in selected if v is not None])
        if None in selected:
            mask |= filtered_slice[column].isna()
        filtered_slice = filtered_slice[mask].copy()

    current = filtered_slice[filtered_slice["map_valid"]].copy()
    current_invalid = filtered_slice[~filtered_slice["map_valid"]].copy()

    st.caption(
        f"Период: {start:%d.%m.%Y} - {end:%d.%m.%Y}. "
        "Ниже показаны данные с учётом фильтров."
    )
    if invalid_dates:
        st.warning(f"Из фильтра по времени исключено записей без даты: {invalid_dates:,}.")
    if current.empty:
        st.warning("В выбранном срезе нет записей с валидными координатами. Измените или сбросьте фильтры.")
        return
    a, b, c = st.columns(3)
    a.metric("Записей в срезе", f"{len(current):,}")
    b.metric("Уникальных непустых ID", f"{current['id'].nunique():,}")
    c.metric("Отфильтровано невалидных геоданных", f"{len(current_invalid):,}")
    if len(current) < 30:
        st.warning(
            "В выборке меньше 30 записей. Посмотрите, как отдельные ДТП влияют на результат. "
            "Число 30 здесь выбрано для напоминания, а не как критерий надёжности."
        )

    overview, weather_tab, light_tab, drivers_tab, geography, pca_tab, source = st.tabs([
        "Динамика", "Погодные условия", "Освещение", "Опыт вождения", "Карта", "Профили территорий", "Исходные записи"
    ])
    with overview:
        render_overview(current, start, end)
    with weather_tab:
        render_weather(current)
    with light_tab:
        render_light(current)
    with drivers_tab:
        render_drivers(current)
    with geography:
        render_geography(current, current_invalid)
    with pca_tab:
        render_territories(current)
    with source:
        render_source(current, records)


if __name__ == "__main__":
    main()
