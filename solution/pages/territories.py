import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import streamlit as st


def render_territories(current: pd.DataFrame) -> None:
    st.subheader("Профили территорий: анализ структуры аварийности (PCA и t-SNE)")
    st.caption(
        "Проекции муниципальных образований Владимирской области в пространство пониженной размерности "
        "для выявления кластеров и типологии дорожной безопасности."
    )

    with st.expander("Объекты, признаки и подготовка данных", expanded=False):
        st.markdown(
            """
            - **Объекты анализа:** Муниципальные образования Владимирской области (городские округа и муниципальные районы).
            - **Пространство признаков:**
              1. `pedestrian_pct` — Доля наездов на пешеходов (`%`).
              2. `collision_pct` — Доля столкновений транспортных средств (`%`).
              3. `rollover_pct` — Доля опрокидываний и съездов с дороги (`%`).
              4. `dark_unlit_pct` — Доля происшествий в темноте без освещения (`%`).
              5. `lethality_pct` — Уровень летальности (`%` ДТП со смертельным исходом).
              6. `mean_injured` — Среднее количество пострадавших на одно ДТП.
              7. `mean_participants` — Среднее количество участников на одно ДТП.
            - **Подготовка данных:** Все признаки центрированы и масштабированы с помощью `StandardScaler` ($z = (x - \\mu)/\\sigma$).
              Масштабирование необходимо, так как проценты и средние имеют несопоставимые масштабы и дисперсии.
            """
        )

    color_choice = st.selectbox(
        "Атрибут представления:",
        [
            "Тип территории (Городской округ / Район)",
            "Летальность (% ДТП с погибшими)",
            "Доля пешеходных ДТП (%)",
            "Доля столкновений ТС (%)",
            "Доля съездов и опрокидываний (%)",
            "Доля ДТП в темноте без фонарей (%)",
            "Число ДТП в выборке",
        ],
    )

    valid_pca_data = current[current["map_valid"]].copy()
    valid_pca_data["region_clean"] = valid_pca_data["region"].replace({"Владимирская область": "Владимир"})

    group_field = "region_clean"
    min_records = 10

    g = valid_pca_data.groupby(group_field)
    prof_df = pd.DataFrame(index=g.size().index)
    prof_df["territory"] = prof_df.index
    prof_df["dtp_count"] = g.size()
    prof_df["dead_count"] = g["dead_count"].sum()
    prof_df["injured_count"] = g["injured_count"].sum()
    prof_df["pedestrian_pct"] = (g["category"].apply(lambda s: (s == "Наезд на пешехода").mean()) * 100).round(2)
    prof_df["collision_pct"] = (g["category"].apply(lambda s: (s == "Столкновение").mean()) * 100).round(2)
    prof_df["rollover_pct"] = (g["category"].apply(lambda s: s.str.contains("Опрокидывание|Съезд", case=False, na=False).mean()) * 100).round(2)
    prof_df["dark_unlit_pct"] = (g["light"].apply(lambda s: s.str.contains("освещение отсутствует|освещение не включено", case=False, na=False).mean()) * 100).round(2)
    prof_df["lethality_pct"] = ((g["dead_count"].apply(lambda s: (s > 0).mean())) * 100).round(2)
    prof_df["mean_injured"] = g["injured_count"].mean().round(3)
    prof_df["mean_participants"] = g["participants_count"].mean().round(3)

    prof_df = prof_df[prof_df["dtp_count"] >= min_records].copy()

    urban_centers = {"Владимир", "Ковров", "Муром", "Гусь-Хрустальный", "Радужный"}
    prof_df["territory_type"] = prof_df["territory"].apply(
        lambda t: "Городской округ / Город" if any(u == str(t) for u in urban_centers) else "Муниципальный район"
    )

    if len(prof_df) < 4:
        st.warning("В текущем срезе данных недостаточно наблюдений (менее 4 территорий). Ослабьте фильтры на боковой панели.")
        return

    feature_cols = [
        "pedestrian_pct", "collision_pct", "rollover_pct",
        "dark_unlit_pct", "lethality_pct", "mean_injured", "mean_participants"
    ]
    feature_names = {
        "pedestrian_pct": "Доля пешеходных ДТП (%)",
        "collision_pct": "Доля столкновений ТС (%)",
        "rollover_pct": "Доля опрокидываний/съездов (%)",
        "dark_unlit_pct": "Доля ДТП в темноте без освещения (%)",
        "lethality_pct": "Летальность (%)",
        "mean_injured": "Среднее число раненых",
        "mean_participants": "Среднее число участников",
    }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(prof_df[feature_cols])

    pca = PCA(n_components=2)
    coords_pca = pca.fit_transform(X_scaled)
    prof_df["PC1"] = coords_pca[:, 0]
    prof_df["PC2"] = coords_pca[:, 1]

    ev1 = float(pca.explained_variance_ratio_[0] * 100)
    ev2 = float(pca.explained_variance_ratio_[1] * 100)
    ev_total = ev1 + ev2

    st.markdown("---")
    st.markdown("### 1. Метод главных компонент (PCA)")
    st.caption(
        "Линейное проецирование 7 признаков в 2 ортогональные оси, максимизирующие сохранённую дисперсию данных."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Объяснённая дисперсия PC1", f"{ev1:.2f}%")
    k2.metric("Объяснённая дисперсия PC2", f"{ev2:.2f}%")
    k3.metric("Суммарная 2D дисперсия", f"{ev_total:.2f}%")

    color_col = "territory_type"
    c_scale = None
    if color_choice == "Летальность (% ДТП с погибшими)":
        color_col = "lethality_pct"
        c_scale = "Reds"
    elif color_choice == "Доля пешеходных ДТП (%)":
        color_col = "pedestrian_pct"
        c_scale = "Teal"
    elif color_choice == "Доля столкновений ТС (%)":
        color_col = "collision_pct"
        c_scale = "Blues"
    elif color_choice == "Доля съездов и опрокидываний (%)":
        color_col = "rollover_pct"
        c_scale = "Oranges"
    elif color_choice == "Доля ДТП в темноте без фонарей (%)":
        color_col = "dark_unlit_pct"
        c_scale = "Purples"
    elif color_choice == "Число ДТП в выборке":
        color_col = "dtp_count"
        c_scale = "Turbo"

    fig_pca = px.scatter(
        prof_df,
        x="PC1",
        y="PC2",
        text="territory",
        color=color_col,
        color_continuous_scale=c_scale,
        hover_name="territory",
        hover_data={
            "PC1": ":.2f",
            "PC2": ":.2f",
            "dtp_count": True,
            "lethality_pct": ":.2f",
            "pedestrian_pct": ":.2f",
            "collision_pct": ":.2f",
            "rollover_pct": ":.2f",
            "dark_unlit_pct": ":.2f",
            "mean_injured": ":.2f",
            "mean_participants": ":.2f",
            "territory": False,
        },
        height=540,
    )
    fig_pca.update_traces(
        textposition="top center",
        textfont=dict(size=11),
        marker=dict(size=12, line=dict(width=1.2, color="#333333")),
    )
    fig_pca.update_layout(
        xaxis_title=f"PC1 - {ev1:.1f}% дисперсии)",
        yaxis_title=f"PC2 - {ev2:.1f}% дисперсии)",
        margin=dict(t=30, b=30, l=30, r=20),
    )
    st.plotly_chart(fig_pca, width="stretch")

    loadings_df = pd.DataFrame({
        "Признак": [feature_names[c] for c in feature_cols],
        "Код": feature_cols,
        "PC1": pca.components_[0],
        "PC2": pca.components_[1],
    })
    which_pc = st.radio(
        "Нагрузки признаков:",
        ["PC1", "PC2", "Обе компоненты"],
        horizontal=True,
    )
    if "PC1" in which_pc:
        load_sorted = loadings_df.sort_values("PC1", ascending=True)
        fig_load = px.bar(
            load_sorted,
            x="PC1",
            y="Признак",
            orientation="h",
            text="PC1",
            color="PC1",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            height=460,
        )
        fig_load.update_traces(texttemplate="%{x:.3f}", textposition="outside")
        fig_load.update_layout(
            margin=dict(t=20, b=20, l=10, r=30),
            coloraxis_showscale=False,
            xaxis_title="Коэффициент нагрузки в первой компоненте",
            yaxis_title="",
        )
        st.plotly_chart(fig_load, width="stretch")
    elif "PC2" in which_pc:
        load_sorted = loadings_df.sort_values("PC2", ascending=True)
        fig_load = px.bar(
            load_sorted,
            x="PC2",
            y="Признак",
            orientation="h",
            text="PC2",
            color="PC2",
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            height=460,
        )
        fig_load.update_traces(texttemplate="%{x:.3f}", textposition="outside")
        fig_load.update_layout(
            margin=dict(t=20, b=20, l=10, r=30),
            coloraxis_showscale=False,
            xaxis_title="Коэффициент нагрузки во второй компоненте",
            yaxis_title="",
        )
        st.plotly_chart(fig_load, width="stretch")
    else:
        st.dataframe(
            loadings_df[["Признак", "PC1", "PC2"]].style.format({"PC1": "{:.4f}", "PC2": "{:.4f}"}),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Интерпретация компонент PCA и физический смысл осей", expanded=True):
        st.markdown(
            f"""
            - **PC1 ({ev1:.1f}% дисперсии) — «Ось урбанизации»:**
              - *Положительный полюс (нагрузка `+{loadings_df.loc[loadings_df['Код']=='pedestrian_pct', 'PC1'].values[0]:.3f}`):* 
              доминирует доля наездов на пешеходов (`pedestrian_pct`). Сюда попадают крупнейшие городские округа — 
              **Владимир, Ковров, Муром, Гусь-Хрустальный**.
              - *Отрицательный полюс:* ДТП в темноте без освещения (`dark_unlit_pct`, 
              `{loadings_df.loc[loadings_df['Код']=='dark_unlit_pct', 'PC1'].values[0]:.3f}`), 
              летальность (`lethality_pct`, `{loadings_df.loc[loadings_df['Код']=='lethality_pct', 'PC1'].values[0]:.3f}`) 
              и опрокидывания в кювет (`rollover_pct`, `{loadings_df.loc[loadings_df['Код']=='rollover_pct', 'PC1'].values[0]:.3f}`). 
              Это сельские районы и районы, через которые производятся перевозки.
               Для них характерные высокие скорости и дефицит освещения
                (**Юрьев-Польский, Александровский, Кольчугинский, Судогодский**).
              - *Вывод:* Первая компонента объясняет больше половины вариации территорий ({ev1:.1f}%) и 
              разделяет регион на две принципиально разные части: урбанизированную и необорудованную.
            - **PC2 ({ev2:.1f}% дисперсии) — «Ось характера трафика»:**
              - *Положительный полюс:* столкновения транспортных средств 
              (`collision_pct`, `+{loadings_df.loc[loadings_df['Код']=='collision_pct', 'PC2'].values[0]:.3f}`) 
              и среднее число участников (`mean_participants`, `+{loadings_df.loc[loadings_df['Код']=='mean_participants', 'PC2'].values[0]:.3f}`).
              Сюда смещены районы, через которые проходит скоростная магистраль М-7 с интенсивным потоком
               (**Собинский, Петушинский, Суздальский, Александровский**).
              - *Отрицательный полюс:* опрокидывания (`rollover_pct`, `{loadings_df.loc[loadings_df['Код']=='rollover_pct', 'PC2'].values[0]:.3f}`) 
              при низком числе участников на периферийных второстепенных дорогах (**Меленковский, Селивановский, Юрьев-Польский районы**).
              - *Вывод:* вторая компонента объясняет {ev2:.1f}% дисперсии и разделяет территории на районы 
              с необорудованными участками трасс и районы с высоким трафиком и массовыми авариями.  
            """
        )

    st.markdown("---")
    st.markdown("### 2. t-SNE: Нелинейное снижение размерности и топология сходства")
    st.caption(
        "Метод сохраняет локальные расстояния между ближайшими соседями. "
        "Cопоставим два запуска с разным значением perplexity при фиксированном seed."
    )

    n_samples = len(prof_df)
    max_perp = max(2, n_samples - 1)

    t_ctrl1, t_ctrl2, t_ctrl3 = st.columns([1, 1, 1])
    with t_ctrl1:
        perp_1 = st.slider(
            "Perplexity запуска 1 (локальная топология):",
            min_value=2,
            max_value=max_perp,
            value=min(3, max_perp),
            step=1,
        )
    with t_ctrl2:
        perp_2 = st.slider(
            "Perplexity запуска 2 (глобальная топология):",
            min_value=2,
            max_value=max_perp,
            value=min(8, max_perp),
            step=1,
        )
    with t_ctrl3:
        tsne_seed = st.number_input("Фиксированный random_state (seed):", value=42, step=1)

    tsne1 = TSNE(
        n_components=2,
        perplexity=perp_1,
        random_state=int(tsne_seed),
        init="random",
        learning_rate=200.0,
    )
    emb1 = tsne1.fit_transform(X_scaled)
    prof_df["tSNE1_run1"] = emb1[:, 0]
    prof_df["tSNE2_run1"] = emb1[:, 1]

    tsne2 = TSNE(
        n_components=2,
        perplexity=perp_2,
        random_state=int(tsne_seed),
        init="random",
        learning_rate=200.0,
    )
    emb2 = tsne2.fit_transform(X_scaled)
    prof_df["tSNE1_run2"] = emb2[:, 0]
    prof_df["tSNE2_run2"] = emb2[:, 1]

    st.markdown(f"**Запуск 1: Perplexity = {perp_1}, Seed = {int(tsne_seed)}**")
    fig_ts1 = px.scatter(
        prof_df,
        x="tSNE1_run1",
        y="tSNE2_run1",
        text="territory",
        color=color_col,
        color_continuous_scale=c_scale,
        hover_name="territory",
        hover_data={
            "dtp_count": True,
            "lethality_pct": ":.2f",
            "pedestrian_pct": ":.2f",
            "collision_pct": ":.2f",
            "rollover_pct": ":.2f",
            "dark_unlit_pct": ":.2f",
            "tSNE1_run1": False,
            "tSNE2_run1": False,
            "territory": False,
        },
        height=520,
    )
    fig_ts1.update_traces(
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(size=12, line=dict(width=1.2, color="#333333")),
    )
    fig_ts1.update_layout(
        xaxis_title="t-SNE Измерение 1",
        yaxis_title="t-SNE Измерение 2",
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_ts1, width="stretch")

    st.markdown(f"**Запуск 2: Perplexity = {perp_2}, Seed = {int(tsne_seed)}**")
    fig_ts2 = px.scatter(
        prof_df,
        x="tSNE1_run2",
        y="tSNE2_run2",
        text="territory",
        color=color_col,
        color_continuous_scale=c_scale,
        hover_name="territory",
        hover_data={
            "dtp_count": True,
            "lethality_pct": ":.2f",
            "pedestrian_pct": ":.2f",
            "collision_pct": ":.2f",
            "rollover_pct": ":.2f",
            "dark_unlit_pct": ":.2f",
            "tSNE1_run2": False,
            "tSNE2_run2": False,
            "territory": False,
        },
        height=520,
    )
    fig_ts2.update_traces(
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(size=12, line=dict(width=1.2, color="#333333")),
    )
    fig_ts2.update_layout(
        xaxis_title="t-SNE Измерение 1",
        yaxis_title="t-SNE Измерение 2",
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_ts2, width="stretch")

    with st.expander("Сравнение запусков t-SNE и выявленные кластеры сходства", expanded=True):
        st.markdown(
            f"""
            - **Параметры:**
              - Запуск 1: `perplexity = {perp_1}`, `random_state = {int(tsne_seed)}`, `learning_rate = 200.0`, `init = 'random'`.
              - Запуск 2: `perplexity = {perp_2}`, `random_state = {int(tsne_seed)}`, `learning_rate = 200.0`, `init = 'random'`.
            - **Что изменилось при увеличении Perplexity с {perp_1} до {perp_2}:**
              - При малой perplexity ({perp_1}) алгоритм концентрируется на сверхлокальных связях, 
              разбивая объекты на изолированные микро-группы.
              - При повышении perplexity до {perp_2} радиус внимания расширяется, отражая более общие связи данных.
              Отчетливо наблюдаем два кластера, структура ДТП в которых действительно различается кардинально: 
              городские округа и муниципальные районы.
            - **Три устойчивых кластера профилей территорий при малом perplexity:**
            Наблюдаем 4 различимых кластера, схожие с кластерами в PCA:
              1. **Городской кластер (г. Владимир, Ковров, Муром, Радужный, Гусь-Хрустальный):** 
              минимальная летальность ($4–5\\%$), высокая доля наездов на пешеходов ($>30\\%$) 
              и минимальная доля съездов в кювет ($<8\\%$).
              2. **Магистральный кластер М-7 (Собинский, Муромский Ковровский районы):** 
              высокая интенсивность движения, высокая доля столкновений транспортных средств ($45–50\\%$), 
              высокое среднее число участников на ДТП ($>2.45$), повышенная летальность ($14–16\\%$).
              3. **Сельский кластер (Селивановский, Меленковский, Юрьев-Польский районы):** 
              преобладание съездов с дороги и опрокидываний ($40–50\\%$), 
              частые ДТП в темноте без освещения ($>40\\%$) и наименьшее число участников на ДТП ($2.1–2.2$).
              4. **Слабо урбанизированный интенсивный кластер (Гоховецкий, Вязниковский, Петушинский районы):**
              Нечто среднее по всем параметрам между всеми остальными кластерами. Стоит особняков как в t-SNE, так и в PCA.
            """
        )
