import pandas as pd
import streamlit as st


def render_source(current: pd.DataFrame, records: list[dict]) -> None:
    columns = [
        "source_row", "id", "datetime", "region", "category", "severity", "weather",
        "light", "driving_experience",
        "participants_count", "injured_count", "dead_count", "latitude", "longitude",
    ]
    cols_to_use = [c for c in columns if c in current.columns]
    st.dataframe(current[cols_to_use].head(500), hide_index=True, width="stretch")
    st.caption("Первые 500 записей текущего среза; CSV содержит весь срез.")
    st.download_button(
        "Скачать текущий срез CSV",
        current[cols_to_use].to_csv(index=False).encode("utf-8-sig"),
        file_name="selected_records.csv",
        mime="text/csv",
    )
    if "source_row" in current.columns and records:
        lookup = current.set_index("source_row")
        chosen = st.selectbox(
            "Открыть исходную запись",
            current["source_row"].tolist(),
            format_func=lambda index: f"Строка {index} · ID {lookup.at[index, 'id']}",
        )
        st.json(records[int(chosen)], expanded=False)
