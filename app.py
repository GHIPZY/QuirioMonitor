from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "dataset_maestro_horario_47278214.csv"
STATION = {"name": "Estación automática 47278214 (referencia)", "lat": -11.929861, "lon": -76.689639}
FEATURES = ["lluvia_1h", "lluvia_3h", "lluvia_6h", "lluvia_24h"]

st.set_page_config(page_title="Quirio Monitor", page_icon="🌧️", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1450px;}
    .hero {padding: 1.2rem 1.4rem; border-radius: 14px; background: linear-gradient(110deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
    .hero h1 {margin:0; font-size:2rem; color:white;}
    .hero p {margin:.35rem 0 0 0; color:#e6f3f7;}
    .small-note {font-size:.85rem; color:#64748b;}
    div[data-testid="stMetric"] {background:#f7fafc; border:1px solid #e5eaf0; padding:12px; border-radius:10px;}
    .status {padding: .8rem 1rem; border-radius:10px; font-weight:600;}
</style>
<div class="hero">
  <h1>🌧️ Quirio Monitor</h1>
  <p>Sistema experimental de monitoreo hidrometeorológico y alertas estadísticas · Quebrada Quirio, Chosica</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Cargando registros hidrometeorológicos...")
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    required = {"fecha_hora", "precipitacion_mm_h", "nivel_agua_m"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas necesarias: {', '.join(sorted(missing))}")
    df["fecha_hora"] = pd.to_datetime(df["fecha_hora"], errors="coerce")
    for col in ["precipitacion_mm_h", "nivel_agua_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["fecha_hora"]).sort_values("fecha_hora").drop_duplicates("fecha_hora")
    return df.reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construye acumulados solo dentro de tramos con continuidad horaria."""
    work = df[["fecha_hora", "precipitacion_mm_h"]].copy().sort_values("fecha_hora")
    work["precipitacion_mm_h"] = work["precipitacion_mm_h"].where(work["precipitacion_mm_h"] >= 0)
    # Reinicia los acumulados cuando hay saltos temporales mayores a una hora.
    segment = work["fecha_hora"].diff().gt(pd.Timedelta(hours=1)).cumsum()
    for hours, name in [(1, "lluvia_1h"), (3, "lluvia_3h"), (6, "lluvia_6h"), (24, "lluvia_24h")]:
        work[name] = work.groupby(segment, sort=False)["precipitacion_mm_h"].transform(
            lambda s: s.rolling(hours, min_periods=hours).sum()
        )
    return work


@st.cache_resource(show_spinner="Entrenando detector experimental de anomalías...")
def train_detector(_features: pd.DataFrame, contamination: float):
    x = _features[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 100:
        raise ValueError("No hay suficientes registros completos para entrenar el detector.")
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", IsolationForest(n_estimators=250, contamination=contamination,
                                  random_state=42, n_jobs=-1))
    ])
    pipeline.fit(x)
    return pipeline, len(x)

try:
    raw = load_data()
    feature_data = build_features(raw)
except Exception as exc:
    st.error(f"No se pudo preparar la información: {exc}")
    st.stop()

# Sidebar: filtros de demostración
with st.sidebar:
    st.header("Panel de control")
    st.caption("Reproducción de registros históricos; no es telemetría en vivo.")
    years = sorted(raw["fecha_hora"].dt.year.dropna().unique().astype(int).tolist())
    year_options = ["Todos"] + [str(y) for y in years]
    selected_year = st.selectbox("Periodo de consulta", year_options, index=len(year_options)-2 if len(year_options)>1 else 0)
    contamination = st.select_slider("Sensibilidad del detector", options=[0.01, 0.02, 0.03, 0.05], value=0.02,
                                     format_func=lambda x: f"{x:.0%}")
    st.divider()
    st.markdown("**Modo de demostración**")
    demo_window = st.selectbox("Ventana para reproducir", [24, 48, 72, 168], index=2,
                               format_func=lambda x: f"Últimos {x} registros horarios disponibles")
    st.caption("Puedes cambiar el periodo para mostrar distintos tramos históricos.")

if selected_year == "Todos":
    period_df = raw.copy()
    period_features = feature_data.copy()
else:
    year = int(selected_year)
    mask = raw["fecha_hora"].dt.year.eq(year)
    period_df = raw.loc[mask].copy()
    period_features = feature_data.loc[mask].copy()

valid_rain = period_df["precipitacion_mm_h"].dropna()
valid_level = period_df["nivel_agua_m"].dropna()
latest = period_df.dropna(subset=["precipitacion_mm_h"]).tail(1)
latest_time = latest["fecha_hora"].iloc[0] if not latest.empty else None
latest_rain = float(latest["precipitacion_mm_h"].iloc[0]) if not latest.empty else np.nan

# Indicadores principales
m1, m2, m3, m4 = st.columns(4)
m1.metric("Registros del periodo", f"{len(period_df):,}")
m2.metric("Lluvia disponible", f"{period_df['precipitacion_mm_h'].notna().mean():.1%}" if len(period_df) else "—")
m3.metric("Nivel disponible", f"{period_df['nivel_agua_m'].notna().mean():.1%}" if len(period_df) else "—")
m4.metric("Última lluvia registrada", f"{latest_rain:.2f} mm/h" if pd.notna(latest_rain) else "Sin dato")

st.caption(f"Cobertura del dataset: {raw['fecha_hora'].min():%d/%m/%Y %H:%M} a {raw['fecha_hora'].max():%d/%m/%Y %H:%M}. Estación de referencia: código 47278214.")

# Tabs
monitor, model_tab, map_tab, about_tab = st.tabs(["📊 Monitoreo", "🧠 Modelo y alertas", "📍 Ubicación", "ℹ️ Acerca del prototipo"])

with monitor:
    st.subheader("Comportamiento hidrometeorológico")
    st.write("Los gráficos muestran los registros disponibles para el periodo seleccionado. Los espacios sin medición se conservan como faltantes.")
    rain_chart = period_df[["fecha_hora", "precipitacion_mm_h"]].dropna()
    if not rain_chart.empty:
        fig = px.line(rain_chart, x="fecha_hora", y="precipitacion_mm_h", labels={"fecha_hora":"Fecha y hora", "precipitacion_mm_h":"Precipitación (mm/h)"},
                      title="Precipitación horaria observada")
        fig.update_traces(line=dict(color="#168aad", width=1.5))
        fig.update_layout(height=340, margin=dict(l=10,r=10,t=50,b=10), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No hay registros de precipitación en el periodo seleccionado.")

    level_chart = period_df[["fecha_hora", "nivel_agua_m"]].dropna()
    if not level_chart.empty:
        fig2 = px.line(level_chart, x="fecha_hora", y="nivel_agua_m", labels={"fecha_hora":"Fecha y hora", "nivel_agua_m":"Nivel reportado (m)"},
                       title="Nivel de agua reportado (cuando existe medición)")
        fig2.update_traces(line=dict(color="#7b2cbf", width=1.4))
        fig2.update_layout(height=300, margin=dict(l=10,r=10,t=50,b=10), hovermode="x unified")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No hay mediciones válidas de nivel de agua para este periodo.")

    with st.expander("Ver registros del periodo"):
        display_cols = [c for c in ["fecha_hora", "precipitacion_mm_h", "nivel_agua_m", "codigo_estacion", "fuente_archivo", "calidad_precipitacion", "calidad_nivel"] if c in period_df.columns]
        st.dataframe(period_df[display_cols].tail(500), use_container_width=True, hide_index=True)
        st.download_button("Descargar registros filtrados (CSV)", period_df[display_cols].to_csv(index=False).encode("utf-8-sig"),
                           file_name="registros_quirio_filtrados.csv", mime="text/csv")

with model_tab:
    st.subheader("Detección experimental de anomalías")
    st.info("El modelo Isolation Forest identifica patrones estadísticamente inusuales en acumulados de precipitación. Una anomalía no confirma un huaico ni equivale por sí sola a un nivel oficial de riesgo.")
    try:
        all_features = build_features(raw)
        model, training_rows = train_detector(all_features, contamination)
        model_input = period_features.copy()
        model_input[FEATURES] = model_input[FEATURES].replace([np.inf, -np.inf], np.nan)
        complete_mask = model_input[FEATURES].notna().all(axis=1)
        model_input["estado_modelo"] = "Datos insuficientes"
        model_input["score_anomalia"] = np.nan
        if complete_mask.any():
            x = model_input.loc[complete_mask, FEATURES]
            pred = model.predict(x)
            scores = model.decision_function(x)
            model_input.loc[complete_mask, "estado_modelo"] = np.where(pred == -1, "Anomalía estadística", "Dentro del patrón aprendido")
            model_input.loc[complete_mask, "score_anomalia"] = scores

        anomalies = model_input[model_input["estado_modelo"].eq("Anomalía estadística")]
        latest_complete = model_input.loc[complete_mask].tail(1)
        if latest_complete.empty:
            alert_state = "Datos insuficientes"
            st.warning("No hay una ventana completa de precipitación para emitir una evaluación experimental.")
        else:
            alert_state = latest_complete["estado_modelo"].iloc[0]
            if alert_state == "Anomalía estadística":
                st.error("⚠️ ALERTA EXPERIMENTAL: se detectó un patrón inusual de precipitación en el último registro evaluable.")
            else:
                st.success("✓ SIN ANOMALÍA: el último registro evaluable se encuentra dentro del patrón aprendido por el modelo.")
        a, b, c = st.columns(3)
        a.metric("Registros usados en entrenamiento", f"{training_rows:,}")
        b.metric("Anomalías en el periodo", f"{len(anomalies):,}")
        c.metric("Última evaluación", alert_state)

        plot_df = model_input.dropna(subset=["lluvia_1h"]).tail(2500)
        if not plot_df.empty:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=plot_df["fecha_hora"], y=plot_df["lluvia_1h"], mode="lines", name="Lluvia 1h", line=dict(color="#168aad", width=1.2)))
            anomaly_plot = plot_df[plot_df["estado_modelo"].eq("Anomalía estadística")]
            fig3.add_trace(go.Scatter(x=anomaly_plot["fecha_hora"], y=anomaly_plot["lluvia_1h"], mode="markers", name="Anomalía", marker=dict(color="#e63946", size=8, symbol="x")))
            fig3.update_layout(title="Precipitación horaria y observaciones señaladas por el modelo", xaxis_title="Fecha y hora", yaxis_title="Acumulado (mm)", height=360, margin=dict(l=10,r=10,t=50,b=10))
            st.plotly_chart(fig3, use_container_width=True)

        st.markdown("**Reproducción de registros históricos (simulación de telemetría)**")
        replay = model_input.dropna(subset=["precipitacion_mm_h"]).tail(demo_window).copy()
        if not replay.empty:
            replay_fig = px.line(replay, x="fecha_hora", y="precipitacion_mm_h",
                                 labels={"fecha_hora":"Fecha y hora", "precipitacion_mm_h":"Precipitación (mm/h)"},
                                 title=f"Secuencia histórica reproducida · {len(replay)} registros")
            replay_fig.update_traces(line=dict(color="#168aad", width=2))
            replay_fig.update_layout(height=260, margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(replay_fig, use_container_width=True)
            st.caption("La secuencia representa cómo podrían visualizarse observaciones recibidas por nodos virtuales. No es transmisión en tiempo real.")
        else:
            st.info("No hay registros de precipitación para reproducir en este periodo.")

        st.markdown("**Últimas evaluaciones del modelo**")
        view = model_input[["fecha_hora"] + FEATURES + ["estado_modelo", "score_anomalia"]].tail(30).sort_values("fecha_hora", ascending=False)
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("Descargar resultados del modelo (CSV)", model_input.to_csv(index=False).encode("utf-8-sig"),
                           file_name="evaluacion_anomalias_quirio.csv", mime="text/csv")
        st.caption(f"Configuración: Isolation Forest · 250 árboles · contaminación configurada: {contamination:.0%} · semilla fija: 42. La sensibilidad es experimental y debe justificarse/validarse en la investigación.")
    except Exception as exc:
        st.error(f"No fue posible ejecutar el modelo: {exc}")

with map_tab:
    st.subheader("Referencia geográfica")
    st.write("Se muestra la estación hidrometeorológica de referencia asociada al conjunto de registros. No representa un sensor instalado dentro de la quebrada ni el límite oficial de la microcuenca.")
    try:
        import folium
        from streamlit_folium import st_folium
        fmap = folium.Map(location=[STATION["lat"], STATION["lon"]], zoom_start=14, control_scale=True)
        folium.Marker([STATION["lat"], STATION["lon"]], tooltip=STATION["name"],
                      popup=f"{STATION['name']}<br>Lat: {STATION['lat']}<br>Lon: {STATION['lon']}",
                      icon=folium.Icon(color="blue", icon="cloud")).add_to(fmap)
        st_folium(fmap, width=None, height=430, returned_objects=[])
    except Exception:
        st.map(pd.DataFrame({"lat":[STATION["lat"]], "lon":[STATION["lon"]]}), zoom=13)
    st.markdown(f"**Estación:** {STATION['name']}  \n**Coordenadas:** {STATION['lat']}, {STATION['lon']}  \n**Uso en el prototipo:** referencia de procedencia de datos, no ubicación confirmada de nodos IoT virtuales.")
    st.warning("La delimitación cartográfica de la quebrada y la ubicación de nodos virtuales deben incorporarse cuando se disponga de una capa geográfica oficial validada. No se dibujan límites ni sensores ficticios.")

with about_tab:
    st.subheader("Alcance y consideraciones")
    st.markdown("""
    **Qué demuestra este prototipo**
    - Carga y consulta de observaciones hidrometeorológicas históricas.
    - Visualización de precipitación y nivel de agua disponible.
    - Cálculo de acumulados móviles de precipitación en ventanas de 1, 3, 6 y 24 horas, únicamente dentro de tramos horarios continuos.
    - Detección estadística experimental de anomalías con Isolation Forest.
    - Generación de estados informativos: anomalía, dentro del patrón aprendido o datos insuficientes.

    **Qué no demuestra**
    - No recibe datos de sensores físicos ni transmite telemetría en tiempo real.
    - No predice con certeza la ocurrencia de huaicos.
    - No emite alertas oficiales ni sustituye a SENAMHI, ANA, INDECI o autoridades competentes.
    - No utiliza el nivel de agua como variable del modelo en esta versión, debido a faltantes y valores que requieren validación adicional.

    **Procedencia de datos**
    Dataset maestro horario de la estación 47278214, con registros reportados entre 2009 y 2026. La estación es una referencia regional para el estudio; no debe describirse como sensor instalado en la quebrada Quirio.
    """)

st.divider()
st.markdown("<div class='small-note'>Quirio Monitor · Prototipo académico de simulación · Uso demostrativo y de investigación. Las alertas son experimentales y no operativas.</div>", unsafe_allow_html=True)
