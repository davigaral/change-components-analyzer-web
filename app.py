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

