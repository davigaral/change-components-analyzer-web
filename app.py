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
        summary = (
            result_df.groupby(["Periodo", "Componente"], observed=False)[
                ["Ganancia", "Pérdida"]
            ]
            .sum()
            .reset_index()
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)

        if not summary.empty:
            pivot = summary.pivot(
                index="Periodo", columns="Componente", values="Ganancia"
            ).fillna(0)
            fig, ax = plt.subplots(figsize=(11, 5))
            pivot.plot(kind="bar", stacked=True, ax=ax)
            ax.set_ylabel("Cambio (píxeles)")
            ax.set_xlabel("Periodo")
            ax.set_title("Componentes de cambio por periodo")
            ax.legend(title="Componente", bbox_to_anchor=(1.02, 1), loc="upper left")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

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
