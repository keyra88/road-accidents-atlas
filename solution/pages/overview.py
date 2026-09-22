import pandas as pd
import plotly.express as px
import streamlit as st


def render_overview(current: pd.DataFrame, start: pd.Timestamp | str, end: pd.Timestamp | str) -> None:
    st.subheader("Динамика аварийности по месяцам")
    st.caption("Исследование временного ряда ДТП во Владимирской области с редизайном.")

    counts = current.set_index("datetime").resample("MS").size().rename("records")
    months = pd.date_range(
        pd.Timestamp(start).to_period("M").start_time,
        pd.Timestamp(end).to_period("M").start_time,
        freq="MS",
    )
    counts = counts.reindex(months, fill_value=0).rename_axis("month").reset_index()
    counts["rolling_12m"] = counts["records"].rolling(window=12, min_periods=1, center=True).mean().round(1)

    fig_before = px.line(
        counts,
        x="month",
        y="records",
        markers=True,
        labels={"month": "Месяц", "records": "Число исходных записей"},
    )
    fig_before.update_layout(yaxis_title="Число исходных записей")

    fig_after = px.line(
        counts,
        x="month",
        y="records",
        markers=True,
        labels={"month": "Месяц", "records": "Число ДТП"},
    )
    fig_after.update_traces(
        name="Число ДТП за месяц (фактическое)",
        line=dict(color="#8E9AA8", width=1.5),
        marker=dict(size=4),
        showlegend=True,
    )
    fig_after.add_scatter(
        x=counts["month"],
        y=counts["rolling_12m"],
        mode="lines",
        name="Скользящее среднее (12 мес., долгосрочный тренд)",
        line=dict(color="#1F4E79", width=3.5),
        showlegend=True,
    )
    fig_after.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="Число ДТП",
    )

    ts_view_mode = st.radio(
        "Вариант оформления графика:",
        options=[
            "Версия «После»",
            "Версия «До»",
            "«До» и «После» на одном экране",
        ],
        index=0,
        horizontal=True,
        key="ts_design_mode",
    )

    if ts_view_mode == "Версия «До»":
        st.plotly_chart(fig_before, width="stretch")
        st.caption(
            "**Версия «До»:** отображаются только сырые помесячные колебания. Из-за выраженной сезонности "
            "график сильно зашумлён, трудно понять, снижается ли "
            "число ДТП или остаётся постоянным."
        )
    elif ts_view_mode == "Версия «После»":
        st.plotly_chart(fig_after, width="stretch")
        st.caption(
            "**Версия «После»:** добавлено 12-месячное скользящее среднее. "
            "Исходный помесячный ряд визуально приглушён серым тоном."
        )
    else:
        col_b, col_a = st.columns(2)
        with col_b:
            st.markdown("#### Версия «До»")
            st.plotly_chart(fig_before, width="stretch")
            st.caption(
                "**Проблемы «До»:** визуальный шум, перепады скрывают общий тренд, нет легенды."
            )
        with col_a:
            st.markdown("#### Версия «После»")
            st.plotly_chart(fig_after, width="stretch")
            st.caption(
                "**Преимущества «После»:** введено 12-месячное скользящее среднее контрастного цвета, "
                "позволяющее увидеть устойчивую динамику снижения аварийности."
            )
