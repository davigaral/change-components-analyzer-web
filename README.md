# Change Components Analyzer

Aplicación Streamlit para calcular componentes de cambio a partir de una serie de GeoTIFF categóricos.

## Archivos
- `app.py`: interfaz Streamlit.
- `calculations.py`: construcción de matrices y cálculo de componentes.
- `requirements.txt`: dependencias.

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Entrada
Un GeoTIFF de una banda por fecha. El año debe aparecer en el nombre, por ejemplo:
- `CLC_1990.tif`
- `CLC_2000.tif`
- `CLC_2006.tif`

Todos los mapas deben estar previamente alineados: mismo CRS, dimensiones, transformación y resolución.

## Método
Quantity, Allocation Exchange y Allocation Shift se calculan con la matriz de extensión de cada periodo.
Alternation Exchange y Alternation Shift se calculan siguiendo las ecuaciones 6-10 de Pontius y Fonseca (2025), a partir de las trayectorias por píxel.

Referencia:
Pontius Jr, R. G., & Fonseca, A. V. (2025). A GIS Method to Summarize Changes Among Classes During a Time Series With an Application to Land Cover in Western Bahia, Brazil. Transactions in GIS. https://doi.org/10.1111/tgis.70136

## Estado
Versión inicial de desarrollo. Debe validarse con los datos de ejemplo y con los resultados publicados antes de utilizarse en investigación.
