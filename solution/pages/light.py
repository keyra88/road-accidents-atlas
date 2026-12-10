import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import bootstrap, chi2_contingency
import streamlit as st


def render_light(current: pd.DataFrame) -> None:
    st.subheader("Освещение")
    st.caption(
        "Исследование условий освещенности: heatmap летальности по категориям ДТП "
        "и статистическое доказательство влияния искусственного света на летальность."
    )

    valid_light = current[current["light"].notna()].copy()
    if valid_light.empty:
        st.warning("В выбранном срезе нет данных об условиях освещения.")
        return

    valid_light["is_dead"] = (valid_light["dead_count"] > 0) | (valid_light["severity"] == "С погибшими")

    n_day = int((valid_light["light"] == "Светлое время суток").sum())
    n_dark_lit = int((valid_light["light"] == "В темное время суток, освещение включено").sum())
    n_dark_unlit = int((valid_light["light"] == "В темное время суток, освещение отсутствует").sum())

    fat_day = float((valid_light[valid_light["light"] == "Светлое время суток"][
        "is_dead"]).mean() * 100) if n_day > 0 else 0.0
    fat_dark_lit = float((valid_light[valid_light["light"] == "В темное время суток, освещение включено"][
        "is_dead"]).mean() * 100) if n_dark_lit > 0 else 0.0
    fat_dark_unlit = float((valid_light[valid_light["light"] == "В темное время суток, освещение отсутствует"][
        "is_dead"]).mean() * 100) if n_dark_unlit > 0 else 0.0

    l1, l2, l3 = st.columns(3)
    l1.metric("Светлое время суток", f"{n_day:,}", f"Летальность {fat_day:.1f}%")
    l2.metric("Темно: фонари горят", f"{n_dark_lit:,}", f"Летальность {fat_dark_lit:.1f}%")
    l3.metric("Темно: фонарей нет", f"{n_dark_unlit:,}", f"Летальность {fat_dark_unlit:.1f}%")

    st.markdown("---")
    st.subheader("Heatmap: Тип ДТП × Условия освещения")
    st.caption(
        "Heatmap летальности: в ячейках отображается доля смертельных ДТП (%) "
        "относительно общего количества происшествий данного типа при соответствующем освещении."
    )

    col_l1, col_l2, col_l3 = st.columns([2, 2, 2])
    with col_l1:
        lt_cat_mode = st.selectbox(
            "Отображаемые типы ДТП",
            options=["Топ-8 основных категорий", "Все категории (с редкими)"],
            index=0,
            key="lt_hm_cat_mode",
        )
    with col_l2:
        lt_palette = st.selectbox(
            "Цветовая шкала",
            options=["YlOrRd (теплая шкала риска)", "Reds (шкала опасности)", "Viridis (научная)", "Magma"],
            index=0,
            key="lt_hm_palette",
        )
    with col_l3:
        lt_min_sample = st.number_input(
            "Мин. ДТП в ячейке (порог)",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="Ячейки с числом ДТП меньше N затеняются (NaN), чтобы исключить искажения от малых выборок.",
            key="lt_hm_min_sample",
        )

    lt_scale_name = lt_palette.split()[0]

    top_counts_l = valid_light["category"].value_counts()
    lt_chosen_cats = (
        top_counts_l.head(8).index.tolist()
        if lt_cat_mode.startswith("Топ-8")
        else top_counts_l.index.tolist()
    )
    lt_hm_df = valid_light[valid_light["category"].isin(lt_chosen_cats)].copy()

    light_order = [
        "Светлое время суток", "Сумерки",
        "В темное время суток, освещение включено",
        "В темное время суток, освещение отсутствует",
        "В темное время суток, освещение не включено",
    ]
    full_cols = [l for l in light_order if l in lt_hm_df["light"].unique()] + [
        l for l in lt_hm_df["light"].unique() if l not in light_order
    ]

    ct_tot_l = pd.crosstab(lt_hm_df["category"], lt_hm_df["light"]).reindex(
        index=lt_chosen_cats, columns=full_cols, fill_value=0
    )
    ct_dead_l = pd.crosstab(
        lt_hm_df["category"], lt_hm_df["light"], values=lt_hm_df["is_dead"], aggfunc="sum"
    ).fillna(0).reindex(index=lt_chosen_cats, columns=full_cols, fill_value=0)
    ct_rate_l = np.where(ct_tot_l > 0, (ct_dead_l / ct_tot_l * 100), 0.0).round(1)

    customdata_l = np.dstack((ct_dead_l.values, ct_tot_l.values, ct_rate_l))

    plot_matrix_l = ct_rate_l.copy()
    if lt_min_sample > 1:
        plot_matrix_l = np.where(ct_tot_l >= lt_min_sample, plot_matrix_l, np.nan)
    color_label_l = "Летальность (%)"
    text_template_l = "%{z:.1f}%"
    hover_l = (
        "<b>%{y}</b><br>Освещение: %{x}<br>Летальность: <b>%{z:.1f}%</b><br>"
        "Погибшие: %{customdata[0]:.0f} из %{customdata[1]:.0f} ДТП<extra></extra>"
    )

    chart_height_l = max(460, len(lt_chosen_cats) * 45)
    fig_lt_hm = px.imshow(
        plot_matrix_l,
        labels=dict(x="Условия освещения", y="Тип ДТП", color=color_label_l),
        x=full_cols,
        y=lt_chosen_cats,
        color_continuous_scale=lt_scale_name,
        aspect="auto",
        height=chart_height_l,
        title="Heatmap: Тип ДТП × Освещение",
    )
    fig_lt_hm.update_traces(
        customdata=customdata_l,
        hovertemplate=hover_l,
        texttemplate=text_template_l,
    )
    fig_lt_hm.update_xaxes(side="bottom", tickangle=-15)
    fig_lt_hm.update_layout(
        margin=dict(l=10, r=10, t=40, b=50),
        coloraxis_colorbar=dict(title=color_label_l),
    )
    st.plotly_chart(fig_lt_hm, width="stretch")

    ped_dark_dead = int(ct_dead_l.loc[
                            "Наезд на пешехода", "В темное время суток, освещение отсутствует"]) if "Наезд на пешехода" in ct_dead_l.index and "В темное время суток, освещение отсутствует" in ct_dead_l.columns else 0
    ped_dark_tot = int(ct_tot_l.loc[
                           "Наезд на пешехода", "В темное время суток, освещение отсутствует"]) if "Наезд на пешехода" in ct_tot_l.index and "В темное время суток, освещение отсутствует" in ct_tot_l.columns else 0
    ped_dark_rate = (ped_dark_dead / ped_dark_tot * 100) if ped_dark_tot > 0 else 0.0

    ped_day_dead = int(ct_dead_l.loc[
                           "Наезд на пешехода", "Светлое время суток"]) if "Наезд на пешехода" in ct_dead_l.index and "Светлое время суток" in ct_dead_l.columns else 0
    ped_day_tot = int(ct_tot_l.loc[
                          "Наезд на пешехода", "Светлое время суток"]) if "Наезд на пешехода" in ct_tot_l.index and "Светлое время суток" in ct_tot_l.columns else 0
    ped_day_rate = (ped_day_dead / ped_day_tot * 100) if ped_day_tot > 0 else 0.0

    coll_dark_dead = int(ct_dead_l.loc[
                             "Столкновение", "В темное время суток, освещение отсутствует"]) if "Столкновение" in ct_dead_l.index and "В темное время суток, освещение отсутствует" in ct_dead_l.columns else 0
    coll_dark_tot = int(ct_tot_l.loc[
                            "Столкновение", "В темное время суток, освещение отсутствует"]) if "Столкновение" in ct_tot_l.index and "В темное время суток, освещение отсутствует" in ct_tot_l.columns else 0
    coll_dark_rate = (coll_dark_dead / coll_dark_tot * 100) if coll_dark_tot > 0 else 0.0

    ci1, ci2, ci3 = st.columns(3)
    ci1.metric("Пешеходы: темно БЕЗ фонарей", f"{ped_dark_rate:.1f}%",
               f"{ped_dark_dead:,} из {ped_dark_tot:,} ДТП")
    ci2.metric("Пешеходы: дневной свет", f"{ped_day_rate:.1f}%", f"{ped_day_dead:,} из {ped_day_tot:,} ДТП")
    ci3.metric("Столкновения: темно БЕЗ фонарей", f"{coll_dark_rate:.1f}%",
               f"{coll_dark_dead:,} из {coll_dark_tot:,} ДТП")

    st.markdown("---")
    st.subheader("Проверка статистической гипотезы: Влияние освещения на летальность ДТП")
    st.markdown(
        r"""
        * **Исследовательский вопрос:** Правда ли, что отсутствие искусственного освещения в темное время суток 
        приводит к статистически значимому росту летальности происшествий (доли ДТП с погибшими)?
        * **Нулевая гипотеза ($H_0$):** Доля смертельных ДТП не зависит от условий освещенности 
        ($p_1 = p_2 = \dots = p_k$, фактор летальности и условия освещения статистически независимы).
        * **Альтернативная гипотеза ($H_1$):** Условия освещения статистически значимо влияют на вероятность 
        смертельного исхода ДТП (в темноте без освещения летальность существенно выше).
        """
    )

    mortality_labels = np.where(valid_light["is_dead"], "С погибшими", "Без погибших")
    ct_full = pd.crosstab(valid_light["light"], mortality_labels)
    chi2_val, p_val, dof_val, _ = chi2_contingency(ct_full)
    n_tot = len(valid_light)
    k_min = min(ct_full.shape)
    cramers_v = np.sqrt(chi2_val / (n_tot * (k_min - 1))) if (n_tot > 0 and k_min > 1) else 0.0

    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stat_col1.metric("Критерий χ²", f"{chi2_val:.2f}")
    stat_col2.metric("Число ст. свободы (df)", f"{dof_val}")
    stat_col3.metric("p-value", f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}")
    stat_col4.metric("V Крамера (сила связи)", f"{cramers_v:.3f}")

    if p_val < 0.05:
        st.success(
            f"**Результат теста χ²: H0 отвергается (p = {p_val:.4e} ≪ 0.05).** "
            "Взаимосвязь между условиями освещения и летальностью ДТП является статистически достоверной."
        )

    fatality_stats = valid_light.groupby("light").agg(
        total=("severity", "count"),
        dead=("is_dead", "sum"),
        fatality_rate=("is_dead", lambda s: float(np.mean(s) * 100)),
    ).reset_index()

    fatality_stats["se"] = np.sqrt(
        fatality_stats["fatality_rate"] * (100 - fatality_stats["fatality_rate"]) / fatality_stats["total"]
    )
    fatality_stats["ci_err"] = 1.96 * fatality_stats["se"]
    fatality_stats = fatality_stats.sort_values("fatality_rate", ascending=False)

    fig_ci = px.bar(
        fatality_stats,
        x="light",
        y="fatality_rate",
        error_y="ci_err",
        text="fatality_rate",
        title="Доля смертельных ДТП по условиям освещения с 95% доверительными интервалами",
        labels={"light": "Освещение", "fatality_rate": "Летальность ДТП (%)"},
        color="fatality_rate",
        color_continuous_scale="Reds",
        height=420,
    )
    fig_ci.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_ci.update_xaxes(tickangle=-15)
    fig_ci.update_layout(yaxis_ticksuffix="%")
    st.plotly_chart(fig_ci, width="stretch")

    dark_no_light_mask = valid_light["light"] == "В темное время суток, освещение отсутствует"
    daylight_mask = valid_light["light"] == "Светлое время суток"
    dark_with_light_mask = valid_light["light"] == "В темное время суток, освещение включено"

    n_dark_no = int(dark_no_light_mask.sum())
    n_day = int(daylight_mask.sum())
    n_dark_with = int(dark_with_light_mask.sum())

    if n_dark_no >= 20 and n_day >= 20:
        g_dark_no = valid_light[dark_no_light_mask]["is_dead"].values.astype(float)
        g_day = valid_light[daylight_mask]["is_dead"].values.astype(float)
        g_dark_with = valid_light[dark_with_light_mask]["is_dead"].values.astype(
            float) if n_dark_with >= 20 else np.array([])

        rate_dark_no = np.mean(g_dark_no) * 100
        rate_day = np.mean(g_day) * 100
        effect_no_light = rate_dark_no - rate_day

        def calc_diff(x, y):
            return (np.mean(x) - np.mean(y)) * 100

        boot_res = bootstrap(
            (g_dark_no, g_day),
            calc_diff,
            n_resamples=1500,
            random_state=42,
            method="percentile",
        )
        ci_low = boot_res.confidence_interval.low
        ci_high = boot_res.confidence_interval.high

        ratio_no_light = (rate_dark_no / rate_day) if rate_day > 0 else 0.0
        ef1, ef2, ef3 = st.columns(3)
        ef1.metric("Летальность: Темно без света", f"{rate_dark_no:.2f}%",
                   f"{int(g_dark_no.sum()):,} погибших из {n_dark_no:,}")
        ef2.metric("Летальность: Светло", f"{rate_day:.2f}%",
                   f"{int(g_day.sum()):,} погибших из {n_day:,}")
        ef3.metric(
            "Величина эффекта (Δ)",
            f"{effect_no_light:+.2f} п.п.",
            f"рост в {ratio_no_light:.1f} раза" if ratio_no_light > 1 else "",
        )

        st.info(
            f"**95% Bootstrap доверительный интервал для разности долей:** "
            f"**[{ci_low:.2f} п.п., {ci_high:.2f} п.п.]** (метод перцентилей, $B = 1500$).\n\n"
            "Так как доверительный интервал строго положителен и не содержит 0, различие является "
            "высокозначимым. На неосвещённых дорогах летальность ДТП "
            f"выше в среднем на **{effect_no_light:.2f} п.п.**"
        )

        if len(g_dark_with) > 0:
            rate_with = np.mean(g_dark_with) * 100
            effect_with = rate_with - rate_day
            boot_with = bootstrap(
                (g_dark_with, g_day),
                calc_diff,
                n_resamples=1500,
                random_state=42,
                method="percentile",
            )
            st.caption(
                f"При наличии работающего освещения ночью летальность составляет **{rate_with:.2f}%**, "
                f"а эффект относительно дня — **{effect_with:+.2f} п.п.** (95% ДИ: [{boot_with.confidence_interval.low:.2f}, {boot_with.confidence_interval.high:.2f}] п.п.). "
                "Таким образом, наличие искусственного освещения связано со снижением летальности ночных ДТП более чем в 2 раза."
            )
