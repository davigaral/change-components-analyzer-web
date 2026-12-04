import io
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.io import MemoryFile

from calculations import (
    build_transition_matrix,
    calculate_extent_components,
    calculate_alternation_components,
    components_to_dataframe,
    matrix_to_dataframe,
)

st.set_page_config(
    page_title="Change Components Analyzer",
    page_icon="🌍",
    layout="wide",
)

st.title("Change Components Analyzer")
st.caption(
    "Análisis de componentes de cambio en series temporales de mapas categóricos "
    "según Pontius y Fonseca."
)

with st.expander("Acerca del método", expanded=False):
    st.markdown(
        """
        La herramienta calcula cinco componentes:
        **Quantity, Allocation Exchange, Allocation Shift,
        Alternation Exchange y Alternation Shift**.

        - Los tres primeros se calculan a partir de la matriz de extensión del periodo.
        - Los dos componentes de alternancia se calculan conservando la trayectoria
          de cada píxel a lo largo de las fechas seleccionadas.
        - Para calcular alternancia hacen falta al menos tres fechas (dos intervalos).
        """
    )

st.header("1. Cargar mapas GeoTIFF")
uploaded_files = st.file_uploader(
    "Selecciona los GeoTIFF (un archivo por fecha). El año debe aparecer en el nombre.",
    type=["tif", "tiff"],
    accept_multiple_files=True,
    help="Ejemplos: CLC_1990.tif, CLC_2000.tif, CLC_2006.tif.",
)

treat_zero_as_nodata = st.checkbox(
    "Excluir también los píxeles con valor 0 (tratarlos como NoData)",
    value=True,
    help="El procedimiento original del repositorio excluye los valores 0, NULL y NA. "
         "Desmarca esta opción si 0 es una clase válida en tus mapas.",
)

if not uploaded_files:
    st.info("Carga al menos dos mapas GeoTIFF para comenzar.")
    st.stop()

def extract_year(filename):
    matches = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", filename)
    if not matches:
        return None
    return int(matches[-1])

file_records = []
for uploaded in uploaded_files:
    year = extract_year(uploaded.name)
    if year is None:
        st.error(
            f"No se ha podido identificar el año en «{uploaded.name}». "
            "Incluye el año de cuatro cifras en el nombre del archivo."
        )
        st.stop()
    file_records.append((year, uploaded))

file_records.sort(key=lambda x: x[0])
years = [item[0] for item in file_records]

if len(set(years)) != len(years):
    st.error("Hay dos o más archivos con el mismo año. Cada fecha debe ser única.")
    st.stop()

if len(file_records) < 2:
    st.warning("Necesitas al menos dos fechas para calcular cambios.")
    st.stop()

st.subheader("Orden temporal detectado")
st.dataframe(
    pd.DataFrame(
        [{"Año": year, "Archivo": uploaded.name} for year, uploaded in file_records]
    ),
    use_container_width=True,
    hide_index=True,
)

st.header("2. Validación y lectura de los mapas")

@st.cache_data(show_spinner=False)
def read_rasters(file_payloads, zero_is_nodata):
    arrays = []
    metadata = []
    for filename, payload in file_payloads:
        with MemoryFile(payload) as memfile:
            with memfile.open() as src:
                if src.count != 1:
                    raise ValueError(
                        f"{filename}: el archivo tiene {src.count} bandas. "
                        "Esta versión requiere GeoTIFF de una sola banda."
                    )
                arr = src.read(1, masked=False)
                valid = np.isfinite(arr)
                if src.nodata is not None:
                    valid &= arr != src.nodata
                if zero_is_nodata:
                    valid &= arr != 0
                arrays.append(arr)
                metadata.append({
                    "filename": filename,
                    "crs": src.crs.to_string() if src.crs else None,
                    "transform": tuple(src.transform),
                    "width": src.width,
                    "height": src.height,
                    "nodata": src.nodata,
                    "dtype": str(arr.dtype),
                    "valid": valid,
                })
    return arrays, metadata

payloads = [(u.name, u.getvalue()) for _, u in file_records]

try:
    with st.spinner("Leyendo y comprobando los GeoTIFF..."):
        raster_arrays, raster_meta = read_rasters(payloads, treat_zero_as_nodata)
except Exception as exc:
    st.error(f"No se han podido leer los archivos: {exc}")
    st.stop()

reference = raster_meta[0]
errors = []
for meta in raster_meta[1:]:
    if meta["width"] != reference["width"] or meta["height"] != reference["height"]:
        errors.append(f"{meta['filename']}: dimensiones diferentes.")
    if meta["crs"] != reference["crs"]:
        errors.append(f"{meta['filename']}: CRS diferente.")
    if meta["transform"] != reference["transform"]:
        errors.append(f"{meta['filename']}: transformación/posición de píxel diferente.")

if errors:
    st.error("Los mapas no están perfectamente alineados:")
    for error in errors:
        st.write(f"- {error}")
    st.warning(
        "Reproyecta y alinea previamente todos los mapas en QGIS o ArcGIS Pro. "
        "La aplicación no remuestrea automáticamente los datos."
    )
    st.stop()

common_valid = np.logical_and.reduce([meta["valid"] for meta in raster_meta])
valid_count = int(common_valid.sum())

if valid_count == 0:
    st.error("No quedan píxeles válidos después de aplicar la máscara común.")
    st.stop()

class_values = np.unique(
    np.concatenate([arr[common_valid].ravel() for arr in raster_arrays])
)
if not np.all(np.equal(class_values, np.floor(class_values))):
    st.error("Se han detectado valores no enteros. Los mapas deben ser categóricos.")
    st.stop()

class_values = class_values.astype(np.int64)
if len(class_values) < 2:
    st.warning("Solo se ha detectado una clase en los mapas.")
if len(class_values) > 250:
    st.warning(
        f"Se han detectado {len(class_values)} clases. El cálculo de trayectorias "
        "puede requerir bastante memoria y tiempo."
    )

st.success("Los mapas tienen la misma geometría y se han podido leer correctamente.")
c1, c2, c3 = st.columns(3)
c1.metric("Fechas", len(years))
c2.metric("Clases detectadas", len(class_values))
c3.metric("Píxeles válidos", f"{valid_count:,}")
st.caption(
    f"CRS: {reference['crs'] or 'No definido'} · "
    f"Dimensiones: {reference['width']} × {reference['height']} píxeles"
)

st.header("3. Seleccionar modalidad de análisis")
mode = st.radio(
    "Tipo de análisis",
    [
        "Serie temporal completa",
        "Intervalos independientes",
    ],
    horizontal=True,
)

if mode == "Serie temporal completa":
    selected_indices = list(range(len(years)))
    st.write(
        f"Se analizará toda la serie: **{years[0]}–{years[-1]}**, "
        f"con {len(years)} fechas y {len(years)-1} intervalos."
    )
else:
    if len(years) < 2:
        st.stop()
    interval_options = [
        f"{years[i]}–{years[j]}"
        for i in range(len(years) - 1)
        for j in range(i + 1, len(years))
    ]
    chosen = st.multiselect(
        "Selecciona uno o varios intervalos para comparar",
        interval_options,
        default=[f"{years[i]}–{years[i+1]}" for i in range(len(years)-1)],
    )
    if not chosen:
        st.info("Selecciona al menos un intervalo.")
        st.stop()
    interval_pairs = []
    for label in chosen:
        start, end = [int(x) for x in label.split("–")]
        interval_pairs.append((years.index(start), years.index(end)))
    selected_indices = sorted(set([idx for pair in interval_pairs for idx in pair]))

st.header("4. Ejecutar análisis")

if st.button("Calcular componentes de cambio", type="primary", use_container_width=True):
    try:
        selected_arrays = [raster_arrays[i][common_valid] for i in selected_indices]
        selected_years = [years[i] for i in selected_indices]

        # In complete-series mode, use every date in its original order.
        # In interval mode, each selected pair is calculated independently.
        results = []
        matrices = {}
        progress = st.progress(0)

        if mode == "Serie temporal completa":
            interval_matrices = []
            for i in range(len(selected_arrays) - 1):
                mat = build_transition_matrix(
                    selected_arrays[i], selected_arrays[i + 1], class_values
                )
                interval_matrices.append(mat)
                matrices[f"transicion_{selected_years[i]}_{selected_years[i+1]}"] = mat

            extent = build_transition_matrix(
                selected_arrays[0], selected_arrays[-1], class_values
            )
            sum_matrix = np.sum(np.stack(interval_matrices), axis=0)
            alternation_matrix = sum_matrix - extent

            extent_df = calculate_extent_components(extent, class_values)
            alternation_df = calculate_alternation_components(
                selected_arrays, class_values
            )

            for df in (extent_df, alternation_df):
                df["Periodo"] = f"{selected_years[0]}–{selected_years[-1]}"
                results.append(df)

            matrices["extension"] = extent
            matrices["suma_intervalos"] = sum_matrix
            matrices["alternancia_agregada"] = alternation_matrix

            for i, mat in enumerate(interval_matrices):
                comp = calculate_extent_components(mat, class_values)
                comp["Periodo"] = f"{selected_years[i]}–{selected_years[i+1]}"
                comp["Tipo de análisis"] = "Intervalo"
                results.append(comp)

            result_df = pd.concat(results, ignore_index=True)
            st.session_state["cca_result"] = result_df
            st.session_state["cca_matrices"] = matrices
            st.session_state["cca_years"] = selected_years
            st.session_state["cca_mode"] = mode
            progress.progress(100)

        else:
            for n, (start_idx, end_idx) in enumerate(interval_pairs):
                a = raster_arrays[years.index(years[start_idx])][common_valid]
                b = raster_arrays[years.index(years[end_idx])][common_valid]
                mat = build_transition_matrix(a, b, class_values)
                comp = calculate_extent_components(mat, class_values)
                comp["Periodo"] = f"{years[start_idx]}–{years[end_idx]}"
                comp["Tipo de análisis"] = "Intervalo independiente"
                results.append(comp)
                matrices[f"transicion_{years[start_idx]}_{years[end_idx]}"] = mat
                progress.progress(int((n + 1) / len(interval_pairs) * 100))

            result_df = pd.concat(results, ignore_index=True)
            st.session_state["cca_result"] = result_df
            st.session_state["cca_matrices"] = matrices
            st.session_state["cca_years"] = years
            st.session_state["cca_mode"] = mode

        st.success("Análisis finalizado.")
    except Exception as exc:
        st.exception(exc)

if "cca_result" in st.session_state:
    result_df = st.session_state["cca_result"]
    matrices = st.session_state["cca_matrices"]

    st.header("5. Resultados")
    component_order = [
        "Quantity",
        "Allocation Exchange",
        "Allocation Shift",
        "Alternation Exchange",
        "Alternation Shift",
    ]

    available_components = result_df["Componente"].dropna().unique().tolist()
    result_view = result_df.copy()
    result_view["Componente"] = pd.Categorical(
        result_view["Componente"],
        categories=component_order,
        ordered=True,
    )
    result_view = result_view.sort_values(["Periodo", "Clase", "Componente"])

    # Prepare the period summary used by both the charts and the export.
    summary = (
        result_df.groupby(["Periodo", "Componente"], observed=False)[
            ["Ganancia", "Pérdida"]
        ]
        .sum()
        .reset_index()
    )

    # The complete-series result is the only row set that contains all five
    # components. Interval rows contain the three extent components only.
    full_period = None
    if st.session_state["cca_mode"] == "Serie temporal completa":
        first_year = st.session_state["cca_years"][0]
        last_year = st.session_state["cca_years"][-1]
        full_period = f"{first_year}–{last_year}"
    else:
        full_period = None

    chart_colors = {
        "Quantity": "#1f77b4",
        "Allocation Exchange": "#ffd400",
        "Allocation Shift": "#2ca02c",
        "Alternation Exchange": "#ff7f7f",
        "Alternation Shift": "#990099",
    }

    st.subheader("5.1. Resumen global: cambio por componentes")
    if full_period and full_period in result_df["Periodo"].astype(str).unique():
        global_data = (
            result_df[result_df["Periodo"].astype(str) == full_period]
            .groupby("Componente", observed=False)["Ganancia"]
            .sum()
            .reindex(component_order)
            .fillna(0)
        )
        global_data = global_data[global_data.abs() > 0]

        if not global_data.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            bottom = 0.0
            for component in component_order:
                value = float(global_data.get(component, 0.0))
                if value == 0:
                    continue
                ax.bar(
                    ["Cambio total"],
                    [value],
                    bottom=bottom,
                    label=component,
                    color=chart_colors[component],
                    edgecolor="white",
                    linewidth=0.5,
                )
                bottom += value
            ax.set_ylabel("Cambio (píxeles)")
            ax.set_title(f"Componentes del cambio total ({full_period})")
            ax.legend(title="Componente", bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption(
                "El gráfico representa una sola vez las ganancias atribuidas a cada "
                "componente en el periodo completo. No se suman los intervalos "
                "intermedios para evitar duplicar el cambio."
            )
        else:
            st.info("No hay valores distintos de cero para representar en el resumen global.")
    else:
        st.info(
            "El resumen global de cinco componentes requiere el análisis de la serie "
            "temporal completa. En intervalos independientes se muestran los tres "
            "componentes de extensión disponibles para cada periodo."
        )

    st.subheader("5.2. Componentes del cambio por clase")
    if full_period and full_period in result_df["Periodo"].astype(str).unique():
        class_chart_data = result_df[
            result_df["Periodo"].astype(str) == full_period
        ].copy()
    else:
        # In interval mode, display the first selected interval by default;
        # the user can choose another one below.
        class_periods = result_df["Periodo"].astype(str).drop_duplicates().tolist()
        selected_class_period = st.selectbox(
            "Periodo para el gráfico por clase",
            class_periods,
            key="class_chart_period",
        )
        class_chart_data = result_df[
            result_df["Periodo"].astype(str) == selected_class_period
        ].copy()

    if not class_chart_data.empty:
        class_chart_data["Clase"] = class_chart_data["Clase"].astype(str)
        class_chart_data["Componente"] = class_chart_data["Componente"].astype(str)
        classes_order = class_chart_data["Clase"].drop_duplicates().tolist()

        fig, ax = plt.subplots(figsize=(max(10, len(classes_order) * 0.65), 6))
        x = np.arange(len(classes_order))
        positive_bottom = np.zeros(len(classes_order), dtype=float)
        negative_bottom = np.zeros(len(classes_order), dtype=float)

        for component in component_order:
            component_data = (
                class_chart_data[class_chart_data["Componente"] == component]
                .set_index("Clase")
                .reindex(classes_order)
            )
            if component_data.empty:
                continue
            gains = component_data["Ganancia"].fillna(0).to_numpy(dtype=float)
            losses = component_data["Pérdida"].fillna(0).to_numpy(dtype=float)

            ax.bar(
                x,
                gains,
                bottom=positive_bottom,
                label=component,
                color=chart_colors[component],
                edgecolor="white",
                linewidth=0.35,
            )
            ax.bar(
                x,
                losses,
                bottom=negative_bottom,
                color=chart_colors[component],
                edgecolor="white",
                linewidth=0.35,
            )
            positive_bottom += gains
            negative_bottom += losses

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(classes_order, rotation=45, ha="right")
        ax.set_ylabel("Ganancia (+) y pérdida (−), en píxeles")
        ax.set_xlabel("Clase")
        ax.set_title(f"Componentes del cambio por clase ({class_chart_data['Periodo'].iloc[0]})")
        ax.legend(title="Componente", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("No hay datos disponibles para generar el gráfico por clase.")

    st.subheader("5.3. Componentes del cambio por intervalo temporal")
    interval_summary = summary[
        summary["Componente"].isin(
            ["Quantity", "Allocation Exchange", "Allocation Shift"]
        )
    ].copy()

    if not interval_summary.empty:
        # Exclude the full-series aggregate; this chart is specifically for
        # the independently calculated consecutive intervals.
        if full_period:
            interval_summary = interval_summary[
                interval_summary["Periodo"].astype(str) != full_period
            ]
        interval_order = interval_summary["Periodo"].astype(str).drop_duplicates().tolist()
        interval_pivot = (
            interval_summary.pivot(
                index="Periodo", columns="Componente", values="Ganancia"
            )
            .reindex(index=interval_order)
            .reindex(columns=["Quantity", "Allocation Exchange", "Allocation Shift"])
            .fillna(0)
        )

        if not interval_pivot.empty:
            fig, ax = plt.subplots(figsize=(11, 5))
            bottom = np.zeros(len(interval_pivot), dtype=float)
            for component in ["Quantity", "Allocation Exchange", "Allocation Shift"]:
                values = interval_pivot[component].to_numpy(dtype=float)
                ax.bar(
                    interval_pivot.index.astype(str),
                    values,
                    bottom=bottom,
                    label=component,
                    color=chart_colors[component],
                    edgecolor="white",
                    linewidth=0.5,
                )
                bottom += values
            ax.set_ylabel("Cambio (píxeles)")
            ax.set_xlabel("Intervalo temporal")
            ax.set_title("Componentes del cambio por intervalo")
            ax.legend(title="Componente", bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("No hay intervalos temporales independientes que representar.")
    else:
        st.info("No hay resultados por intervalo temporal disponibles.")

    st.header("6. Tablas y matrices")
    tab1, tab2, tab3 = st.tabs(
        ["Resultados por clase", "Resumen por periodo", "Matrices"]
    )

    with tab1:
        st.dataframe(
            result_view,
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Descargar resultados CSV",
            data=result_view.to_csv(index=False).encode("utf-8-sig"),
            file_name="change_components_by_class.csv",
            mime="text/csv",
        )

    with tab2:
        st.dataframe(summary, use_container_width=True, hide_index=True)

    with tab3:
        matrix_names = list(matrices.keys())
        selected_matrix_name = st.selectbox("Matriz", matrix_names)
        matrix_df = matrix_to_dataframe(matrices[selected_matrix_name], class_values)
        st.dataframe(matrix_df, use_container_width=True)
        st.download_button(
            "Descargar matriz CSV",
            data=matrix_df.to_csv(index=True).encode("utf-8-sig"),
            file_name=f"{selected_matrix_name}.csv",
            mime="text/csv",
            key="download_matrix",
        )

    # Create an Excel workbook containing result tables and all generated matrices.
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        result_view.to_excel(writer, sheet_name="Componentes_por_clase", index=False)
        summary.to_excel(writer, sheet_name="Resumen_periodos", index=False)
        for name, matrix in matrices.items():
            safe_name = re.sub(r"[^A-Za-z0-9_]", "_", name)[:31]
            matrix_to_dataframe(matrix, class_values).to_excel(
                writer, sheet_name=safe_name
            )

    st.download_button(
        "Descargar todos los resultados en Excel",
        data=excel_buffer.getvalue(),
        file_name="change_components_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

st.divider()
st.caption(
    "Change Components Analyzer · Versión inicial de desarrollo. "
    "Comprueba siempre la alineación espacial y la codificación de NoData."
)

