import pandas as pd
import plotly.express as px
import streamlit as st

from data_loading import compute_hexbins, compute_territories

LABELS = {"region": "Территория", "category": "Тип ДТП", "severity": "Последствия"}


def render_geography(current: pd.DataFrame, current_invalid: pd.DataFrame) -> None:
    st.subheader("Карта распределения ДТП на территории Владимирской области")
    st.caption(
        "Интерактивная карта Владимирской области с проверкой качества координат, "
        "переключением представлений (точки, сглаженная плотность, гексагоны, районы) "
        "и анализом пространственных закономерностей аварийности."
    )

    backdrop = st.checkbox("Показывать подложку карты", value=True)

    valid_points = current
    invalid_points = current_invalid

    valid_cnt = len(valid_points)
    invalid_cnt = len(invalid_points)
    total_cnt = valid_cnt + invalid_cnt
    pct_valid = (valid_cnt / total_cnt * 100) if total_cnt > 0 else 0.0
    pct_invalid = (invalid_cnt / total_cnt * 100) if total_cnt > 0 else 0.0

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Всего в текущем срезе", f"{total_cnt:,}")
    kpi2.metric("Отображено на карте", f"{valid_cnt:,}", f"{pct_valid:.2f}%")
    kpi3.metric(
        "Не удалось отобразить",
        f"{invalid_cnt:,}",
        f"{pct_invalid:.2f}%" if invalid_cnt > 0 else "0%",
        delta_color="inverse" if invalid_cnt > 0 else "normal",
    )

    with st.expander("Что не удалось отобразить:"):
        st.markdown(
            r"""
            **Невалидные координаты:** 
            Для Владимирской области установлены уточнённые географические границы: 
            широта от $55^\circ 09'$ до $56^\circ 47'$ с.ш., 
            долгота от $38^\circ 17'$ до $42^\circ 58'$ в.д. 
            Все, что находится вне этих границ, считаем выбросами и отфильтровываем изначально для обеспечения чистоты выборки во всех разделах.
            
            **Пропуски координат:**
            Хотя бы одна из координат NaN / 0.

            **Инвертированные координаты:**
            Записи с перепутанными местами широтой и долготой автоматически скорректированы при первичной загрузке.
            """
        )
        if invalid_cnt > 0:
            st.write(f"**Список записей, не отображенных на карте ({invalid_cnt}):**")
            cols_to_show = ["id", "datetime_raw", "region", "category", "latitude", "longitude", "coord_issue"]
            st.dataframe(
                invalid_points[[c for c in cols_to_show if c in invalid_points.columns]],
                hide_index=True,
                width="stretch",
            )
        else:
            st.success("Все записи текущего среза содержат корректные географические координаты!")

    if valid_points.empty:
        st.warning("В текущем срезе нет записей с валидными координатами для отображения на карте.")
        return

    st.markdown("---")
    st.markdown("### Интерактивная карта")
    view_mode = st.radio(
        "Выберите режим представления:",
        [
            "Точки (Scatter)",
            "Сглаженная интенсивность (Heatmap)",
            "Гексагоны (Hexbin)",
            "По территориям (Районы)",
        ],
        horizontal=True,
        key="map_view_mode",
    )

    map_center = {
        "lat": float(valid_points["latitude"].median()),
        "lon": float(valid_points["longitude"].median()),
    }
    basemap_style = "open-street-map" if backdrop else "white-bg"

    if view_mode == "Точки (Scatter)":
        c_p1, c_p2, c_p3 = st.columns([1, 1, 1])
        with c_p1:
            color_by = st.selectbox(
                "Атрибут отображения:",
                ["Последствия (severity)", "Тип ДТП (category)", "Освещение (light)"],
            )
        with c_p2:
            opacity = st.slider("Прозрачность точек", min_value=0.1, max_value=1.0, value=0.6, step=0.05)
        with c_p3:
            point_size = st.slider("Размер маркеров", min_value=2, max_value=12, value=5, step=1)

        show_points = valid_points.copy()
        if len(show_points) > 5000:
            c_s1, c_s2 = st.columns([1, 1])
            with c_s1:
                sample_all = st.checkbox("Отобразить все точки без подвыборки (может замедлить рендер)", value=False)
            with c_s2:
                sample_size = st.slider(
                    "Размер выборки для быстрого просмотра",
                    min_value=1000,
                    max_value=min(len(show_points), 25000),
                    value=5000,
                    step=1000,
                    disabled=sample_all,
                )
            if not sample_all:
                show_points = show_points.sample(min(sample_size, len(show_points)), random_state=42)
                st.info(f"Отображается случайная выборка из {len(show_points):,} точек (из {valid_cnt:,} доступных).")

        if color_by == "Последствия (severity)":
            show_points["color_val"] = show_points["severity"].fillna("〈значение отсутствует〉")
            color_map = {
                "Легкий": "#3579B8",
                "Тяжёлый": "#E69F00",
                "С погибшими": "#D55E00",
                "〈значение отсутствует〉": "#8D939C",
            }
            cat_orders = {"color_val": ["Легкий", "Тяжёлый", "С погибшими"]}
            legend_title = "Тяжесть последствий"
        elif color_by == "Тип ДТП (category)":
            show_points["color_val"] = show_points["category"].fillna("〈значение отсутствует〉")
            color_map = None
            cat_orders = None
            legend_title = "Тип происшествия"
        else:
            show_points["color_val"] = show_points["light"].fillna("〈значение отсутствует〉")
            color_map = None
            cat_orders = None
            legend_title = "Условия освещения"

        fig = px.scatter_map(
            show_points,
            lat="latitude",
            lon="longitude",
            color="color_val",
            color_discrete_map=color_map,
            category_orders=cat_orders,
            hover_data={
                "latitude": ":.4f",
                "longitude": ":.4f",
                "id": True,
                "datetime_raw": True,
                "category": True,
                "severity": True,
                "region": True,
                "dead_count": True,
                "injured_count": True,
                "color_val": False,
            },
            labels={
                "color_val": legend_title,
                "datetime_raw": "Дата и время",
                "dead_count": "Погибших",
                "injured_count": "Раненых",
                **LABELS,
            },
            opacity=opacity,
            zoom=7,
            center=map_center,
            map_style=basemap_style,
            height=580,
        )
        fig.update_traces(marker=dict(size=point_size))
        fig.update_layout(margin=dict(t=30, b=10, l=10, r=10), legend=dict(title=legend_title))
        st.plotly_chart(fig, width="stretch")

    elif view_mode == "Сглаженная интенсивность (Heatmap)":
        c_h1, c_h2, c_h3 = st.columns([1, 1, 1])
        with c_h1:
            heat_metric = st.selectbox(
                "Атрибут отображения:",
                ["Число ДТП (все происшествия)", "Число погибших (летальные исходы)",
                 "Число пострадавших (раненые + погибшие)"],
            )
        with c_h2:
            radius = st.slider(
                "Масштаб сглаживания (радиус ядра, px):",
                min_value=5,
                max_value=40,
                value=14,
                step=1,
                help="Меньший радиус выделяет локальные перекрестки и очаги, больший — показывает общерегиональные кластеры.",
            )
        with c_h3:
            palette = st.selectbox("Цветовая шкала:", ["Inferno", "Turbo", "Hot", "Plasma", "Reds"])

        heat_df = valid_points.copy()
        if "погибших" in heat_metric:
            heat_df["z_val"] = heat_df["dead_count"]
            z_label = "Плотность погибших"
        elif "пострадавших" in heat_metric:
            heat_df["z_val"] = heat_df["dead_count"] + heat_df["injured_count"]
            z_label = "Плотность пострадавших"
        else:
            heat_df["z_val"] = 1
            z_label = "Плотность ДТП"

        fig = px.density_map(
            heat_df,
            lat="latitude",
            lon="longitude",
            z="z_val",
            radius=radius,
            zoom=7,
            center=map_center,
            color_continuous_scale=palette,
            map_style=basemap_style,
            height=580,
            labels={"z_val": z_label, **LABELS},
        )
        fig.update_layout(
            margin=dict(t=30, b=10, l=10, r=10),
            coloraxis_colorbar=dict(title=z_label),
        )
        st.plotly_chart(fig, width="stretch")

    elif view_mode == "Гексагоны (Hexbin)":
        c_hx1, c_hx2, c_hx3 = st.columns([1, 1, 1])
        with c_hx1:
            n_hex_bins = st.slider(
                "Масштаб агрегации (число ячеек по ширине):",
                min_value=15,
                max_value=60,
                value=35,
                step=5,
                help="Определяет размер шестиугольной ячейки (от ~2 км при 60 до ~12 км при 15).",
            )
        with c_hx2:
            hex_metric = st.selectbox(
                "Атрибут отображения:",
                ["Число ДТП", "Число погибших", "Число раненых", "Летальность (%)"],
            )
        with c_hx3:
            hex_cmap = st.selectbox("Цветовая палитра:", ["Turbo", "Plasma", "Viridis", "YlOrRd", "Inferno"])

        hex_data = compute_hexbins(valid_points, n_bins=n_hex_bins)
        metric_col_map = {
            "Число ДТП": "dtp_count",
            "Число погибших": "dead_count",
            "Число раненых": "injured_count",
            "Летальность (%)": "lethality",
        }
        m_col = metric_col_map[hex_metric]

        fig = px.scatter_map(
            hex_data,
            lat="hex_lat",
            lon="hex_lon",
            color=m_col,
            size="dtp_count",
            size_max=22,
            color_continuous_scale=hex_cmap,
            zoom=7,
            center=map_center,
            map_style=basemap_style,
            height=580,
            hover_data={
                "hex_lat": ":.3f",
                "hex_lon": ":.3f",
                "dtp_count": True,
                "dead_count": True,
                "injured_count": True,
                "lethality": ":.2f",
            },
            labels={
                "hex_lat": "Широта центра ячейки",
                "hex_lon": "Долгота центра ячейки",
                "dtp_count": "Количество ДТП",
                "dead_count": "Погибших",
                "injured_count": "Раненых",
                "lethality": "Летальность (%)",
                m_col: hex_metric,
            },
        )
        fig.update_layout(
            margin=dict(t=30, b=10, l=10, r=10),
            coloraxis_colorbar=dict(title=hex_metric),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"Гексагональная сетка построена по {len(hex_data):,} ячейкам. "
            f"Размер маркера пропорционален числу ДТП в гексагоне, цвет отражает: {hex_metric.lower()}."
        )

    elif view_mode == "По территориям (Районы)":
        c_t1, c_t2 = st.columns([1, 1])
        with c_t1:
            terr_metric = st.selectbox(
                "Атрибут отображения:",
                ["Число ДТП", "Число погибших", "Число раненых", "Летальность (%)"],
                key="terr_metric_sel",
            )
        with c_t2:
            terr_cmap = st.selectbox("Цветовая палитра:", ["YlOrRd", "Turbo", "Plasma", "Viridis"],
                                     key="terr_cmap_sel")

        terr_data = compute_territories(valid_points)
        metric_col_map = {
            "Число ДТП": "dtp_count",
            "Число погибших": "dead_count",
            "Число раненых": "injured_count",
            "Летальность (%)": "lethality",
        }
        m_col = metric_col_map[terr_metric]

        col_map_view, col_bar_view = st.columns([1.2, 1])
        with col_map_view:
            fig_terr = px.scatter_map(
                terr_data,
                lat="lat",
                lon="lon",
                color=m_col,
                size="dtp_count",
                size_max=32,
                color_continuous_scale=terr_cmap,
                zoom=7,
                center=map_center,
                map_style=basemap_style,
                height=560,
                hover_name="region",
                hover_data={
                    "dtp_count": True,
                    "dead_count": True,
                    "injured_count": True,
                    "lethality": ":.2f",
                    "lat": False,
                    "lon": False,
                },
                labels={
                    "region": "Территория",
                    "dtp_count": "Всего ДТП",
                    "dead_count": "Погибших",
                    "injured_count": "Раненых",
                    "lethality": "Летальность (%)",
                    m_col: terr_metric,
                },
            )
            fig_terr.update_layout(
                margin=dict(t=30, b=10, l=10, r=10),
                coloraxis_colorbar=dict(title=terr_metric),
            )
            st.plotly_chart(fig_terr, width="stretch")

        with col_bar_view:
            sorted_terr = terr_data.sort_values(m_col, ascending=True)
            fig_bar = px.bar(
                sorted_terr,
                x=m_col,
                y="region",
                orientation="h",
                color=m_col,
                color_continuous_scale=terr_cmap,
                text=m_col,
                height=560,
                labels={"region": "Район / Город", m_col: terr_metric},
                title=f"Рейтинг районов по показателю «{terr_metric}»",
            )
            if "%" in terr_metric:
                fig_bar.update_traces(texttemplate="%{x:.2f}%", textposition="outside")
            else:
                fig_bar.update_traces(texttemplate="%{x:,}", textposition="outside")
            fig_bar.update_layout(
                margin=dict(t=40, b=10, l=10, r=20),
                coloraxis_showscale=False,
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_bar, width="stretch")

    st.caption("ДТП сосредоточены на трассах Владимирской области, "
               "летальные ДТП сосредоточены на оживленных трассах и непосредственно во Владимире.")
