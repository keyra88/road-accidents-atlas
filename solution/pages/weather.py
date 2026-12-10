import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import chi2_contingency
import streamlit as st


def render_weather(current: pd.DataFrame) -> None:
    st.subheader("Погодные условия: структура аварийности и проверка гипотезы")
    st.caption(
        "Многомерное исследование погодных факторов: матрица рисков по категориям ДТП "
        "и статистическая проверка влияния погодных условий на летальность исходов."
    )

    w_col = current["weather"] if "weather" in current.columns else pd.Series(dtype=object)
    w_df = current[w_col.notna()].copy() if not w_col.empty else pd.DataFrame()

    if w_df.empty:
        st.info("В выбранном срезе нет информации о погодных условиях.")
        return

    w_exploded = w_df.explode("weather").reset_index(drop=True)
    w_exploded = w_exploded[
        w_exploded["weather"].notna()
        & (w_exploded["weather"] != "")
        & (w_exploded["weather"] != "Не указано")
    ].copy()

    if w_exploded.empty:
        st.info("В выбранном срезе нет распознанных погодных условий.")
        return

    min_samples = 5 if len(w_exploded) > 300 else 1
    counts_by_w = w_exploded["weather"].value_counts()
    valid_weather = counts_by_w[counts_by_w >= min_samples].index.tolist()
    w_sub = w_exploded[w_exploded["weather"].isin(valid_weather)].copy().reset_index(drop=True)

    w_sub["is_dead"] = (w_sub["dead_count"] > 0) | (w_sub["severity"] == "С погибшими")

    fatal_series = w_sub.groupby("weather")["is_dead"].mean() * 100
    top_fatal_name = fatal_series.idxmax() if not fatal_series.empty else "—"
    top_fatal_val = fatal_series.max() if not fatal_series.empty else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Учтено ДТП с погодой", f"{len(w_exploded):,}")
    m2.metric("Видов погоды в срезе", f"{len(valid_weather)}")
    m3.metric("Максимальная летальность", f"{top_fatal_name} ({top_fatal_val:.1f}%)")

    st.markdown("---")
    ct_pct = (
        pd.crosstab(w_sub["weather"], w_sub["severity"], normalize="index") * 100
    ).reset_index().melt(id_vars="weather", var_name="severity", value_name="percentage")

    fig_stack = px.bar(
        ct_pct,
        x="percentage",
        y="weather",
        color="severity",
        orientation="h",
        title="Структура исходов по погоде",
        labels={
            "percentage": "Доля внутри типа погоды (%)",
            "weather": "Погода",
            "severity": "Тяжесть",
        },
        color_discrete_map={
            "Легкий": "#3579B8", "Тяжёлый": "#C18A16", "С погибшими": "#B33440"
        },
        category_orders={"severity": ["Легкий", "Тяжёлый", "С погибшими"]},
        height=420,
    )
    fig_stack.update_layout(barmode="stack", xaxis_ticksuffix="%")
    st.plotly_chart(fig_stack, width="stretch")
    st.caption("Показывает соотношение долей тяжести внутри каждой категории погоды.")
    st.markdown("---")

    st.subheader("Heatmap: Тип ДТП × Погодные условия")
    st.caption(
        "Матрица риска гибели: в ячейках отображается доля смертельных ДТП (летальность, %) "
        "относительно общего количества происшествий данного типа при соответствующей погоде."
    )

    col_w1, col_w2, col_w3 = st.columns([2, 2, 2])
    with col_w1:
        wt_cat_mode = st.selectbox(
            "Отображаемые типы ДТП",
            options=["Топ-8 основных категорий", "Все категории (с редкими)"],
            index=0,
            key="wt_hm_cat_mode",
        )
    with col_w2:
        wt_palette = st.selectbox(
            "Цветовая шкала",
            options=["YlOrRd (теплая шкала риска)", "Reds (шкала опасности)", "Viridis (научная)", "Magma"],
            index=0,
            key="wt_hm_palette",
        )
    with col_w3:
        wt_min_sample = st.number_input(
            "Мин. ДТП в ячейке (порог)",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="Ячейки с числом ДТП меньше N затеняются (NaN), чтобы исключить искажения от малых выборок.",
            key="wt_hm_min_sample",
        )

    wt_scale_name = wt_palette.split()[0]

    top_counts_w = w_sub["category"].value_counts()
    wt_chosen_cats = (
        top_counts_w.head(8).index.tolist()
        if wt_cat_mode.startswith("Топ-8")
        else top_counts_w.index.tolist()
    )

    wt_hm_df = w_sub[
        w_sub["category"].isin(wt_chosen_cats) & w_sub["weather"].isin(valid_weather)
    ].copy().reset_index(drop=True)

    ct_w_tot = pd.crosstab(wt_hm_df["category"], wt_hm_df["weather"]).reindex(
        index=wt_chosen_cats, columns=valid_weather, fill_value=0
    )
    ct_w_dead = pd.crosstab(
        wt_hm_df["category"], wt_hm_df["weather"], values=wt_hm_df["is_dead"], aggfunc="sum"
    ).fillna(0).reindex(index=wt_chosen_cats, columns=valid_weather, fill_value=0)
    ct_w_rate = np.where(ct_w_tot > 0, (ct_w_dead / ct_w_tot * 100), 0.0).round(1)

    wt_customdata = np.dstack((ct_w_dead.values, ct_w_tot.values, ct_w_rate))

    wt_plot_matrix = ct_w_rate.copy()
    if wt_min_sample > 1:
        wt_plot_matrix = np.where(ct_w_tot >= wt_min_sample, wt_plot_matrix, np.nan)
    wt_color_label = "Летальность (%)"
    wt_text_template = "%{z:.1f}%"
    wt_hover = (
        "<b>%{y}</b><br>Погода: %{x}<br>Летальность: <b>%{z:.1f}%</b><br>"
        "Погибшие: %{customdata[0]:.0f} из %{customdata[1]:.0f} ДТП<extra></extra>"
    )

    wt_chart_height = max(460, len(wt_chosen_cats) * 45)
    fig_wt_hm = px.imshow(
        wt_plot_matrix,
        labels=dict(x="Погодные условия", y="Тип ДТП", color=wt_color_label),
        x=valid_weather,
        y=wt_chosen_cats,
        color_continuous_scale=wt_scale_name,
        aspect="auto",
        height=wt_chart_height,
        title="Heatmap: Тип ДТП × Погодные условия",
    )
    fig_wt_hm.update_traces(
        customdata=wt_customdata,
        hovertemplate=wt_hover,
        texttemplate=wt_text_template,
    )
    fig_wt_hm.update_xaxes(side="bottom", tickangle=-15)
    fig_wt_hm.update_layout(
        margin=dict(l=10, r=10, t=40, b=50),
        coloraxis_colorbar=dict(title=wt_color_label),
    )
    st.plotly_chart(fig_wt_hm, width="stretch")

    st.markdown("---")
    st.subheader("Проверка статистической гипотезы: Влияние погодных условий на тяжесть ДТП")
    st.markdown(
        r"""
        * **Исследовательский вопрос:** Правда ли, что неблагоприятные погодные условия приводят
         к статистически значимому изменению распределения тяжести последствий ДТП по сравнению с ясной погодой?
        * **Группы сравнения:**
          - **«Только ясно»**: происшествия, зафиксированные исключительно при ясной погоде без признаков непогоды.
          - **«Плохая погода»**: происшествия при наличии хотя бы одного неблагоприятного фактора и без указания «ясно».
          При наличии нескольких признаков ДТП учитывается **строго один раз**.
        * **Нулевая гипотеза ($H_0$):** Распределение тяжести последствий ДТП не зависит от погодных условий ($p_{ij} = p_i \cdot p_j$, структура тяжести одинакова при ясной и плохой погоде).
        * **Альтернативная гипотеза ($H_1$):** Распределение тяжести последствий ДТП статистически значимо различается между ясной и плохой погодой.
        """
    )

    bad_weather_tags = {"Дождь", "Снегопад", "Туман", "Метель", "Пасмурно"}

    def classify_weather_group(val):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        if isinstance(val, (list, set, tuple)):
            w_set = set(val)
        elif isinstance(val, str):
            w_set = {s.strip() for s in val.split(",") if s.strip()}
        else:
            return None
        has_bad = bool(w_set & bad_weather_tags)
        has_clear = "Ясно" in w_set
        if has_clear and not has_bad:
            return "Только ясно"
        if has_bad and not has_clear:
            return "Плохая погода"
        return None

    w_hypo_df = current[current["weather"].notna()].copy()
    w_hypo_df["weather_group"] = w_hypo_df["weather"].apply(classify_weather_group)
    w_hypo_df = w_hypo_df[w_hypo_df["weather_group"].notna()].copy()

    if not w_hypo_df.empty:
        ct_weather_sev = pd.crosstab(w_hypo_df["weather_group"], w_hypo_df["severity"])
        sev_order = [s for s in ["Легкий", "Тяжёлый", "С погибшими"] if s in ct_weather_sev.columns]
        ct_weather_sev = ct_weather_sev.reindex(columns=sev_order)

        if ct_weather_sev.shape[0] >= 2 and ct_weather_sev.shape[1] >= 2:
            chi2_val_w, p_val_w, dof_val_w, _ = chi2_contingency(ct_weather_sev)
            n_tot_w = len(w_hypo_df)
            k_min_w = min(ct_weather_sev.shape)
            cramers_v_w = np.sqrt(chi2_val_w / (n_tot_w * (k_min_w - 1))) if (n_tot_w > 0 and k_min_w > 1) else 0.0

            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            stat_col1.metric("Критерий χ²", f"{chi2_val_w:.2f}")
            stat_col2.metric("Число ст. свободы (df)", f"{dof_val_w}")
            stat_col3.metric("p-value", f"{p_val_w:.4e}" if p_val_w < 0.0001 else f"{p_val_w:.4f}")
            stat_col4.metric("V Крамера (сила связи)", f"{cramers_v_w:.3f}")

            if p_val_w < 0.05:
                st.success(
                    f"**Результат теста χ²: H0 отвергается (p = {p_val_w:.4e} < 0.05).** "
                    "Взаимосвязь между погодными условиями («Только ясно» vs «Плохая погода») и тяжестью последствий ДТП "
                    "является статистически достоверной."
                )
            else:
                st.info(
                    f"**Результат теста χ²: H0 не отвергается (p = {p_val_w:.4f} >= 0.05).** "
                    "Статистически значимых различий в распределении тяжести между ясной и плохой погодой не обнаружено."
                )

            n_clear = int((w_hypo_df["weather_group"] == "Только ясно").sum())
            n_bad = int((w_hypo_df["weather_group"] == "Плохая погода").sum())

            fat_clear = float((w_hypo_df[w_hypo_df["weather_group"] == "Только ясно"]["severity"] == "С погибшими").mean() * 100) if n_clear > 0 else 0.0
            fat_bad = float((w_hypo_df[w_hypo_df["weather_group"] == "Плохая погода"]["severity"] == "С погибшими").mean() * 100) if n_bad > 0 else 0.0
            sev_bad = float((w_hypo_df[w_hypo_df["weather_group"] == "Плохая погода"]["severity"] == "Тяжёлый").mean() * 100) if n_bad > 0 else 0.0
            sev_clear = float((w_hypo_df[w_hypo_df["weather_group"] == "Только ясно"]["severity"] == "Тяжёлый").mean() * 100) if n_clear > 0 else 0.0

            c1, c2, c3 = st.columns(3)
            c1.metric("Группа «Только ясно»", f"{n_clear:,} ДТП", f"Летальность: {fat_clear:.2f}% | Тяжёлые: {sev_clear:.1f}%")
            c2.metric("Группа «Плохая погода»", f"{n_bad:,} ДТП", f"Летальность: {fat_bad:.2f}% | Тяжёлые: {sev_bad:.1f}%")
            diff_fat = fat_bad - fat_clear
            c3.metric(
                "Разница летальности (Δ)",
                f"{'+' if diff_fat >= 0 else ''}{diff_fat:.2f} п.п.",
                f"рост в {fat_bad / fat_clear:.2f} раза" if (fat_clear > 0 and fat_bad >= fat_clear) else "",
            )

            pct_sev = (
                pd.crosstab(w_hypo_df["weather_group"], w_hypo_df["severity"], normalize="index") * 100
            ).reindex(columns=sev_order).reset_index().melt(
                id_vars="weather_group", var_name="severity", value_name="percentage"
            )

            fig_weather_sev = px.bar(
                pct_sev,
                x="weather_group",
                y="percentage",
                color="severity",
                barmode="stack",
                text="percentage",
                title="Сравнение структуры исходов: Только ясно vs Плохая погода",
                labels={
                    "weather_group": "Группа погоды",
                    "percentage": "Доля внутри группы (%)",
                    "severity": "Тяжесть последствий",
                },
                color_discrete_map={
                    "Легкий": "#3579B8", "Тяжёлый": "#C18A16", "С погибшими": "#B33440"
                },
                category_orders={"severity": ["Легкий", "Тяжёлый", "С погибшими"]},
                height=420,
            )
            fig_weather_sev.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
            fig_weather_sev.update_layout(yaxis_ticksuffix="%")
            st.plotly_chart(fig_weather_sev, width="stretch")
            st.caption(
                "Каждое происшествие включено строго в одну категорию. "
                "Наблюдения взаимно независимы, "
                "поэтому предпосылки критерия независимости χ² соблюдены в полной мере."
            )
        else:
            st.info("Недостаточно категорий для расчета критерия Хи-квадрат.")
    else:
        st.info("Нет данных для формирования групп «Только ясно» и «Плохая погода»."
        )
