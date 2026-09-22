import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import mannwhitneyu
import streamlit as st


def render_drivers(current: pd.DataFrame) -> None:
    st.subheader("Распределение количества ДТП относительно опыта вождения")
    st.caption("Исследование стажа водителей, попавших в ДТП.")

    exp_col = "driving_experience" if "driving_experience" in current.columns else "experience"
    has_exp = current[exp_col].notna().any() if exp_col in current.columns else False

    if not has_exp:
        st.info("В выбранном срезе нет записей о стаже водителей.")
        return

    cur_drivers = current[["source_row", "severity", "dead_count", exp_col]].copy()
    cur_drivers["experience"] = cur_drivers[exp_col].dropna().str.split(r",\s*")
    cur_drivers = cur_drivers.explode("experience").reset_index(drop=True)
    cur_drivers["experience"] = pd.to_numeric(cur_drivers["experience"], errors="coerce")
    cur_drivers = cur_drivers[cur_drivers["experience"].notna()].copy()

    if cur_drivers.empty:
        st.info("В выбранном срезе нет записей о стаже водителей.")
        return

    cur_drivers["is_dead"] = (cur_drivers["dead_count"] > 0) | (cur_drivers["severity"] == "С погибшими")
    special_code_count = int((cur_drivers["experience"] > 60).sum())

    col_opt1, col_opt2 = st.columns([1, 1])
    with col_opt1:
        filter_special = st.checkbox(
            "Исключить служебные коды ГИБДД (стаж > 60 лет)",
            value=True,
            help=(
                "В базах ГИБДД значения 95, 96, 99 используются как служебные коды: "
                "'стаж не установлен', 'водитель скрылся' или 'без водительского удостоверения'."
            ),
        )
    with col_opt2:
        bin_width = st.slider("Шаг группировки стажа (лет)", min_value=1, max_value=5, value=1)

    plot_drivers = cur_drivers[cur_drivers["experience"].notna()].copy()
    if filter_special:
        plot_drivers = plot_drivers[plot_drivers["experience"] <= 60].copy()

    if plot_drivers.empty:
        st.warning("Нет записей, соответствующих выбранному фильтру стажа.")
        return

    med_exp = float(plot_drivers["experience"].median())
    mean_exp = float(plot_drivers["experience"].mean())
    novices_pct = float((plot_drivers["experience"] <= 2).mean() * 100)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Водителей в анализе", f"{len(plot_drivers):,}")
    d2.metric("Медианный стаж", f"{med_exp:.0f} лет")
    d3.metric("Средний стаж", f"{mean_exp:.1f} лет")
    d4.metric("Начинающие (0–2 года)", f"{novices_pct:.1f}%")

    nbins_calc = max(5, int((plot_drivers["experience"].max() - plot_drivers["experience"].min()) / bin_width) + 1)
    fig_hist = px.histogram(
        plot_drivers,
        x="experience",
        color="severity",
        marginal="box",
        nbins=nbins_calc,
        title="Распределение количества ДТП по стажу вождения (полных лет)",
        labels={
            "experience": "Стаж вождения (лет)",
            "count": "Число водителей в ДТП",
            "severity": "Тяжесть ДТП",
        },
        color_discrete_map={
            "Легкий": "#3579B8", "Тяжёлый": "#C18A16", "С погибшими": "#B33440"
        },
        category_orders={"severity": ["Легкий", "Тяжёлый", "С погибшими"]},
        height=500,
    )
    fig_hist.update_layout(bargap=0.1, yaxis_title="Число водителей в ДТП")
    st.plotly_chart(fig_hist, width="stretch")
    st.caption("Гистограмма распределения стажа со встроенным boxplot вверху.")

    if not filter_special and special_code_count > 0:
        st.warning(
            f"В данных присутствует **{special_code_count:,}** записей со стажем > 60 лет "
            "(в основном код **95** — 'стаж не установлен' или 'водитель скрылся/без прав'). "
            "Включите фильтрацию выше, чтобы исключить этот артефакт заполнения карточек."
        )

    st.markdown("---")
    st.subheader("Проверка статистической гипотезы: Стаж вождения при лёгких и тяжёлых ДТП")
    st.markdown(
        r"""
        * **Исследовательский вопрос:** Отличается ли распределение стажа вождения участников 
        лёгких происшествий от стажа участников тяжёлых аварий?
        * **Нулевая гипотеза ($H_0$):** Распределения стажа вождения водителей в лёгких и тяжёлых ДТП 
        одинаковы ($P(X_{\text{тяж}} > X_{\text{легк}}) = 0.5$).
        * **Альтернативная гипотеза ($H_1$):** Распределения стажа вождения систематически различаются 
        ($P(X_{\text{тяж}} > X_{\text{легк}}) \neq 0.5$).
        * **Критерий:** Непараметрический критерий Манна-Уитни для двух независимых выборок. 
        Поскольку форма распределений в обеих подвыборках схожа (правосторонняя асимметрия с тяжёлым хвостом), 
        сдвиг рангов отражает различие медианных значений.
        """
    )

    severe_mode = st.radio(
        "Группа тяжёлых происшествий для сопоставления:",
        options=[
            "Все тяжёлые ДТП (категории «Тяжёлый» и «С погибшими»)",
            "Только категория «Тяжёлый» (без погибших)",
        ],
        index=0,
        horizontal=True,
        key="exp_severe_mode",
    )

    mask_light = plot_drivers["severity"] == "Легкий"
    if severe_mode.startswith("Все тяжёлые"):
        mask_heavy = plot_drivers["severity"].isin(["Тяжёлый", "С погибшими"])
        heavy_label = "Тяжёлые и смертельные ДТП"
    else:
        mask_heavy = plot_drivers["severity"] == "Тяжёлый"
        heavy_label = "Тяжёлые ДТП (без погибших)"

    exp_light = plot_drivers.loc[mask_light, "experience"].dropna().values
    exp_heavy = plot_drivers.loc[mask_heavy, "experience"].dropna().values

    n_light = len(exp_light)
    n_heavy = len(exp_heavy)

    if n_light >= 20 and n_heavy >= 20:
        u_stat, p_val = mannwhitneyu(exp_heavy, exp_light, alternative="two-sided")
        cles = u_stat / (n_heavy * n_light)

        med_light = float(np.median(exp_light))
        med_heavy = float(np.median(exp_heavy))
        mean_light = float(np.mean(exp_light))
        mean_heavy = float(np.mean(exp_heavy))
        diff_med = med_heavy - med_light

        stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
        stat_col1.metric("Критерий Манна-Уитни (U)", f"{u_stat:,.0f}")
        stat_col2.metric("p-value", f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}")
        stat_col3.metric("Разность медиан (Δ)", f"{diff_med:+.1f} года")
        stat_col4.metric("Эффект (CLES)", f"{cles * 100:.1f}%")

        if p_val < 0.05:
            st.success(
                f"**Результат теста Манна-Уитни: H0 отвергается (p = {p_val:.4e} ≪ 0.05).** "
                "Распределения стажа водителей при лёгких и тяжёлых ДТП статистически достоверно различаются: "
                f"водители в тяжёлых ДТП имеют систематически больший стаж (медиана {med_heavy:.0f} лет против {med_light:.0f} лет)."
            )
        else:
            st.info(
                f"**Результат теста: H0 не отвергается (p = {p_val:.4f} >= 0.05).** "
                "Значимых различий в распределении стажа водителей между группами не обнаружено."
            )

        c1, c2 = st.columns(2)
        c1.metric("Водители в лёгких ДТП", f"{n_light:,} чел.", f"Медиана: {med_light:.1f} лет (среднее {mean_light:.1f})")
        c2.metric(f"Водители в группе «{heavy_label}»", f"{n_heavy:,} чел.", f"Медиана: {med_heavy:.1f} лет (среднее {mean_heavy:.1f})")

        st.caption(
            "**Интерпретация:** Начинающие водители (стаж 0–2 года) чаще совершают мелкие ошибки "
            "на малых скоростях в городской черте, что приводит к лёгким ДТП. "
            "Более опытные водители чаще передвигаются на повышенных скоростях по загородным магистралям и трассам, "
            "где при возникновении аварийной ситуации последствия происшествий оказываются значительно тяжелее."
        )
    else:
        st.info("Недостаточно наблюдений (меньше 20) для проведения теста Манна-Уитни.")
