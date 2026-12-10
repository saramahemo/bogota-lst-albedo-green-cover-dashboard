"""
Dashboard comparativo de LST, Albedo y coberturas verdes en Bogotá
(Landsat 8/9 + AlphaEarth + GEE).

Pestañas:
1. LST y Albedo: mapas lado a lado, fichas por UPZ, tabla y descarga CSV.
2. Coberturas: extracción de coberturas (incluidas las verdes) desde los embeddings de
   AlphaEarth, clasificados con un Random Forest entrenado con ESA WorldCover como referencia.
3. Comparativa: cruce de LST y Albedo con las coberturas verdes (por UPZ y por píxel).

Ejecutar:  streamlit run app.py
"""

from branca.colormap import LinearColormap
import altair as alt
import ee
import json
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# =====================================================================
# CONFIGURACIÓN: ajusta estos valores antes de ejecutar
# =====================================================================
GEE_PROJECT = "tiglstalbedo"
UPZ_ASSET = "projects/tiglstalbedo/assets/EPT_UPZ"
UPZ_NAME_FIELD = "NOMBRE"

SEASONS = {
    "Seca (dic-feb y jul-ago)": [12, 1, 2, 7, 8],
    "Lluviosa (mar-may y sep-nov)": [3, 4, 5, 9, 10, 11],
}

MONTH_NAMES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}

LANDSAT_COLLECTIONS = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]
MAP_CENTER = [4.65, -74.10]

LST_VIS = {
    "min": 12,
    "max": 32,
    "palette": ["2c7bb6", "abd9e9", "ffffbf", "fdae61", "d7191c"],
}

ALBEDO_VIS = {
    "min": 0.05,
    "max": 0.35,
    "palette": ["1a1a2e", "4a4e69", "9a8c98", "c9ada7", "f2e9e4"],
}

# ---- AlphaEarth y coberturas ----
ALPHAEARTH = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
AE_BANDS = [f"A{i:02d}" for i in range(64)]
AE_YEARS = list(range(2017, 2026))  # si un año aún no existe en GEE, la app lo avisa
AE_DEFAULT_YEAR = 2024

# ESA WorldCover v200 (año 2021) se usa como etiqueta de referencia para entrenar el clasificador.
WORLDCOVER = "ESA/WorldCover/v200"
TRAIN_YEAR = 2021
WC_FROM = [10, 20, 30, 40, 50, 60, 80, 90]
WC_TO = [1, 2, 3, 4, 5, 6, 7, 7]

COVER_CLASSES = {
    1: "Arbolado",
    2: "Arbustal",
    3: "Pastizal / césped",
    4: "Cultivos",
    5: "Construido",
    6: "Suelo desnudo",
    7: "Agua / humedal",
}
COVER_COLORS = {
    1: "1b5e20", 2: "7cb342", 3: "c6e08b", 4: "f2c94c",
    5: "8d8d8d", 6: "c19a6b", 7: "2b8cbe",
}
COVER_VIS = {"min": 1, "max": 7, "palette": [COVER_COLORS[k] for k in COVER_CLASSES]}
DEFAULT_GREEN = [1, 2, 3]
FRAC_SCALE = 10  # escala (m) para calcular fracciones por UPZ

FONT = "Roboto"


# =====================================================================
# TIPOGRAFÍA (Roboto)
# =====================================================================
FONT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');
.stApp,
.stApp :is(h1, h2, h3, h4, h5, h6, p, label, li, td, th, button, input, textarea, select,
           [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricDelta"]),
.stApp span:not([data-testid="stIconMaterial"]) {
    font-family: 'Roboto', sans-serif !important;
}
</style>
"""

MAP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');
.leaflet-container, .leaflet-control, .legend, .caption, .leaflet-control-layers {
    font-family: 'Roboto', sans-serif !important;
}
</style>
"""


# =====================================================================
# EARTH ENGINE
# =====================================================================
@st.cache_resource
def init_ee():
    """Inicializa Earth Engine: cuenta de servicio en la nube (st.secrets) o sesión local en tu computador.

    En local, la primera vez corre `earthengine authenticate` en la terminal.
    """
    try:
        has_secret = "gee_service_account" in st.secrets
    except Exception:  # no existe secrets.toml en local
        has_secret = False

    if has_secret:
        info = dict(st.secrets["gee_service_account"])
        creds = ee.ServiceAccountCredentials(info["client_email"], key_data=json.dumps(info))
        ee.Initialize(creds, project=GEE_PROJECT)
    else:
        ee.Initialize(project=GEE_PROJECT)


def mask_clouds(img):
    """Enmascara nube, sombra, cirro y nube dilatada con la banda QA_PIXEL (Landsat Collection 2)."""
    qa = img.select("QA_PIXEL")
    bad = (
        qa.bitwiseAnd(1 << 1).neq(0)      # nube dilatada
        .Or(qa.bitwiseAnd(1 << 2).neq(0))  # cirro
        .Or(qa.bitwiseAnd(1 << 3).neq(0))  # nube
        .Or(qa.bitwiseAnd(1 << 4).neq(0))  # sombra de nube
    )
    return img.updateMask(bad.Not())


def add_lst_and_albedo(img):
    """Calcula LST (°C) desde ST_B10 y Albedo desde reflectancia de superficie (SR_B2..SR_B7)."""
    lst = (
        img.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("LST")
    )

    sr = img.select(["SR_B2", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
    b2 = sr.select("SR_B2")  # Blue
    b4 = sr.select("SR_B4")  # Red
    b5 = sr.select("SR_B5")  # NIR
    b6 = sr.select("SR_B6")  # SWIR1
    b7 = sr.select("SR_B7")  # SWIR2

    albedo = (
        b2.multiply(0.356)
        .add(b4.multiply(0.130))
        .add(b5.multiply(0.373))
        .add(b6.multiply(0.085))
        .add(b7.multiply(0.072))
        .subtract(0.0018)
        .clamp(0.0, 1.0)
        .rename("Albedo")
    )

    return lst.addBands(albedo).copyProperties(img, ["system:time_start"])


def lst_albedo_collection(aoi, year_month_pairs, max_cloud):
    """Filtra colecciones Landsat por pares (año, mes) y calcula LST y Albedo."""
    per_pair_filters = [
        ee.Filter.And(
            ee.Filter.calendarRange(int(y), int(y), "year"),
            ee.Filter.calendarRange(int(m), int(m), "month"),
        )
        for y, m in year_month_pairs
    ]
    ym_filter = ee.Filter.Or(*per_pair_filters)

    years = [int(y) for y, _ in year_month_pairs]
    start_date = f"{min(years)}-01-01"
    end_date = f"{max(years) + 1}-01-01"

    def one(collection_id):
        return (
            ee.ImageCollection(collection_id)
            .filterBounds(aoi)
            .filterDate(start_date, end_date)
            .filter(ym_filter)
            .filter(ee.Filter.lt("CLOUD_COVER", max_cloud))
        )

    merged = one(LANDSAT_COLLECTIONS[0]).merge(one(LANDSAT_COLLECTIONS[1]))
    return merged.map(mask_clouds).map(add_lst_and_albedo)


@st.cache_data(show_spinner="Consultando Earth Engine...")
def build_products(year_month_pairs_tuple, max_cloud):
    """Calcula compuestos de LST y Albedo recortados a UPZ, URLs de teselas y tabla."""
    init_ee()
    upz = ee.FeatureCollection(UPZ_ASSET)
    upz_geom = upz.geometry()
    bbox = upz_geom.bounds()

    pairs = list(year_month_pairs_tuple)
    if not pairs:
        return {"n_scenes": 0}

    col = lst_albedo_collection(bbox, pairs, max_cloud)
    n_scenes = col.size().getInfo()
    if n_scenes == 0:
        return {"n_scenes": 0}

    med = col.median().clip(upz_geom)
    lst_comp = med.select("LST").rename("LST")
    alb_comp = med.select("Albedo").rename("Albedo")
    n_obs = col.select("LST").count().rename("n_obs").clip(upz_geom)

    lst_tile_url = lst_comp.getMapId(LST_VIS)["tile_fetcher"].url_format
    alb_tile_url = alb_comp.getMapId(ALBEDO_VIS)["tile_fetcher"].url_format

    outline = ee.Image().byte().paint(upz, 0, 1)
    outline_url = outline.getMapId({"palette": ["000000"]})["tile_fetcher"].url_format

    stats = lst_comp.addBands(alb_comp).addBands(n_obs).reduceRegions(
        collection=upz,
        reducer=ee.Reducer.mean(),
        scale=30,
        tileScale=4,
    )
    data = stats.select([UPZ_NAME_FIELD, "LST", "Albedo", "n_obs"], retainGeometry=False).getInfo()
    df = pd.DataFrame([f["properties"] for f in data["features"]])

    if df.empty or UPZ_NAME_FIELD not in df.columns:
        raise ValueError(f"No se encontraron datos o el campo '{UPZ_NAME_FIELD}' no existe en el asset.")

    df = df.rename(
        columns={
            UPZ_NAME_FIELD: "UPZ",
            "LST": "LST media (°C)",
            "Albedo": "Albedo medio",
            "n_obs": "Obs. válidas (media)",
        }
    )
    for col_name in ["LST media (°C)", "Albedo medio", "Obs. válidas (media)"]:
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")

    df = df.dropna(subset=["UPZ", "LST media (°C)", "Albedo medio"]).reset_index(drop=True)

    mean_lst = df["LST media (°C)"].mean()
    mean_alb = df["Albedo medio"].mean()
    df["Anomalía LST (°C)"] = df["LST media (°C)"] - mean_lst
    df["Anomalía Albedo"] = df["Albedo medio"] - mean_alb
    df = df.sort_values("LST media (°C)", ascending=False).reset_index(drop=True)

    # Orden de columnas solicitado
    ordered_cols = [
        "UPZ",
        "LST media (°C)",
        "Albedo medio",
        "Anomalía LST (°C)",
        "Anomalía Albedo",
        "Obs. válidas (media)",
    ]
    df = df[ordered_cols]

    return {
        "n_scenes": n_scenes,
        "lst_tile_url": lst_tile_url,
        "alb_tile_url": alb_tile_url,
        "outline_url": outline_url,
        "df": df,
    }


# =====================================================================
# ALPHAEARTH: COBERTURAS
# =====================================================================
def get_embedding(year, geom):
    """Mosaico anual de embeddings de AlphaEarth (64 bandas) sobre el área de interés."""
    return (
        ee.ImageCollection(ALPHAEARTH)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(geom)
        .mosaic()
        .select(AE_BANDS)
    )


def classified_image(year, n_per_class, geom):
    """
    Clasifica los embeddings de AlphaEarth de `year` en las clases de COVER_CLASSES.

    El Random Forest se entrena con los embeddings de TRAIN_YEAR y las etiquetas de ESA WorldCover
    (2021), y luego se aplica a los embeddings del año elegido. Devuelve la imagen clasificada
    (banda "clase") y la matriz de confusión sobre el 20 % de puntos reservados para validar.
    """
    wc = ee.ImageCollection(WORLDCOVER).first().select("Map")
    labels = wc.remap(WC_FROM, WC_TO).rename("clase").toByte()

    train_emb = get_embedding(TRAIN_YEAR, geom)
    sample = train_emb.addBands(labels).stratifiedSample(
        numPoints=int(n_per_class),
        classBand="clase",
        region=geom,
        scale=10,
        seed=42,
        dropNulls=True,
        tileScale=4,
        geometries=False,
    )
    sample = sample.randomColumn("rnd", 42)
    train = sample.filter(ee.Filter.lt("rnd", 0.8))
    test = sample.filter(ee.Filter.gte("rnd", 0.8))

    clf = ee.Classifier.smileRandomForest(numberOfTrees=150, seed=42).train(
        features=train, classProperty="clase", inputProperties=AE_BANDS
    )
    classified = get_embedding(year, geom).classify(clf).rename("clase").toByte()
    cm = test.classify(clf).errorMatrix("clase", "classification")
    return classified, cm


@st.cache_data(show_spinner="Clasificando embeddings de AlphaEarth (puede tardar unos minutos)...")
def build_green(year, n_per_class):
    """Clasifica coberturas con AlphaEarth y calcula la fracción de cada clase por UPZ."""
    init_ee()
    upz = ee.FeatureCollection(UPZ_ASSET)
    geom = upz.geometry()

    n_img = (
        ee.ImageCollection(ALPHAEARTH)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(geom)
        .size()
        .getInfo()
    )
    if n_img == 0:
        return {"ok": False}

    classified, cm = classified_image(year, n_per_class, geom)
    classified = classified.clip(geom)

    tile_url = classified.getMapId(COVER_VIS)["tile_fetcher"].url_format
    outline = ee.Image().byte().paint(upz, 0, 1)
    outline_url = outline.getMapId({"palette": ["000000"]})["tile_fetcher"].url_format

    indicators = ee.Image.cat([classified.eq(k).rename(f"f{k}") for k in COVER_CLASSES])
    stats = indicators.reduceRegions(
        collection=upz,
        reducer=ee.Reducer.mean(),
        scale=FRAC_SCALE,
        tileScale=8,
    )
    data = stats.select(
        [UPZ_NAME_FIELD] + [f"f{k}" for k in COVER_CLASSES], retainGeometry=False
    ).getInfo()
    df = pd.DataFrame([f["properties"] for f in data["features"]])
    if df.empty or UPZ_NAME_FIELD not in df.columns:
        raise ValueError("No se pudieron calcular fracciones de cobertura por UPZ.")

    df = df.rename(columns={UPZ_NAME_FIELD: "UPZ"})
    for k, name in COVER_CLASSES.items():
        df[f"{name} (%)"] = pd.to_numeric(df[f"f{k}"], errors="coerce") * 100
    df = df.drop(columns=[f"f{k}" for k in COVER_CLASSES])
    df = df.dropna(subset=["UPZ"]).reset_index(drop=True)

    return {
        "ok": True,
        "tile_url": tile_url,
        "outline_url": outline_url,
        "df": df,
        "accuracy": cm.accuracy().getInfo(),
        "kappa": cm.kappa().getInfo(),
        "confusion": cm.array().getInfo(),
    }


def export_classification(year, n_per_class):
    """Lanza una tarea de exportación de la clasificación a Google Drive (GeoTIFF, 10 m)."""
    init_ee()
    geom = ee.FeatureCollection(UPZ_ASSET).geometry()
    classified, _ = classified_image(year, n_per_class, geom)
    task = ee.batch.Export.image.toDrive(
        image=classified.clip(geom),
        description=f"coberturas_alphaearth_bogota_{year}",
        folder="GEE_coberturas",
        fileNamePrefix=f"coberturas_alphaearth_bogota_{year}",
        region=geom.bounds(),
        scale=10,
        crs="EPSG:4326",
        maxPixels=1e10,
    )
    task.start()
    return task


@st.cache_data(show_spinner="Cruzando coberturas con LST y Albedo...")
def build_pixel_sample(year_month_pairs_tuple, max_cloud, year, n_per_class, n_sample):
    """Muestra estratificada por cobertura de píxeles con LST, Albedo y clase (30 m)."""
    init_ee()
    upz_geom = ee.FeatureCollection(UPZ_ASSET).geometry()
    bbox = upz_geom.bounds()

    col = lst_albedo_collection(bbox, list(year_month_pairs_tuple), max_cloud)
    med = col.median().clip(upz_geom).select(["LST", "Albedo"])
    classified, _ = classified_image(year, n_per_class, upz_geom)

    img = med.addBands(classified.clip(upz_geom))
    sample = img.stratifiedSample(
        numPoints=int(n_sample),
        classBand="clase",
        region=upz_geom,
        scale=30,
        seed=7,
        dropNulls=True,
        tileScale=8,
        geometries=False,
    )
    data = sample.getInfo()
    df = pd.DataFrame([f["properties"] for f in data["features"]])
    if df.empty:
        return df
    df["clase"] = df["clase"].astype(int)
    df["cobertura"] = df["clase"].map(COVER_CLASSES)
    return df[["LST", "Albedo", "clase", "cobertura"]]


# =====================================================================
# MAPAS
# =====================================================================
def _base_map():
    m = folium.Map(location=MAP_CENTER, zoom_start=11, tiles="OpenStreetMap")
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    return m


def make_map(tile_url, layer_name, outline_url, opacity, palette, vmin, vmax, caption):
    """Crea un mapa Folium centrado en Bogotá con capa temática, límites UPZ y leyenda."""
    m = _base_map()
    folium.raster_layers.TileLayer(
        tiles=tile_url,
        attr="Google Earth Engine / USGS Landsat",
        name=layer_name,
        overlay=True,
        control=True,
        opacity=opacity / 100.0,
    ).add_to(m)
    folium.raster_layers.TileLayer(
        tiles=outline_url,
        attr="UPZ",
        name="Límites UPZ",
        overlay=True,
        control=True,
    ).add_to(m)

    colormap = LinearColormap(
        colors=[f"#{c}" for c in palette],
        vmin=vmin,
        vmax=vmax,
        caption=caption,
    )
    colormap.add_to(m)
    folium.LayerControl().add_to(m)
    return m


def make_cover_map(tile_url, outline_url, opacity):
    """Mapa de coberturas (AlphaEarth) con leyenda categórica."""
    m = _base_map()
    folium.raster_layers.TileLayer(
        tiles=tile_url,
        attr="Google Earth Engine / AlphaEarth / ESA WorldCover",
        name="Coberturas (AlphaEarth)",
        overlay=True,
        control=True,
        opacity=opacity / 100.0,
    ).add_to(m)
    folium.raster_layers.TileLayer(
        tiles=outline_url,
        attr="UPZ",
        name="Límites UPZ",
        overlay=True,
        control=True,
    ).add_to(m)

    items = "".join(
        f"<div style='margin:2px 0'><span style='background:#{COVER_COLORS[k]};width:12px;height:12px;"
        f"display:inline-block;margin-right:6px;border:1px solid #555'></span>{name}</div>"
        for k, name in COVER_CLASSES.items()
    )
    legend = (
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:white;color:#222;"
        "padding:8px 10px;border-radius:6px;font-size:12px;box-shadow:0 0 6px rgba(0,0,0,.3)'>"
        f"<b>Coberturas</b>{items}</div>"
    )
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl().add_to(m)
    return m


# =====================================================================
# UTILIDADES DE ANÁLISIS
# =====================================================================
def describe_r(r):
    a = abs(r)
    if a < 0.2:
        fuerza = "muy débil"
    elif a < 0.4:
        fuerza = "débil"
    elif a < 0.6:
        fuerza = "moderada"
    elif a < 0.8:
        fuerza = "fuerte"
    else:
        fuerza = "muy fuerte"
    sentido = "negativa" if r < 0 else "positiva"
    return f"{fuerza} {sentido}"


def linfit(x, y):
    """Pendiente, intercepto, r y R² de una regresión lineal simple."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return slope, intercept, r, r ** 2


def themed(chart):
    return chart.configure(font=FONT)


# =====================================================================
# PESTAÑA 1: LST Y ALBEDO
# =====================================================================
def render_lst_albedo(result, df, opacity):
    mean_lst = df["LST media (°C)"].mean()
    mean_alb = df["Albedo medio"].mean()
    max_alb_row = df.sort_values("Albedo medio", ascending=False).iloc[0]

    # Resumen urbano comparativo en recuadros individuales
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        with st.container(border=True):
            st.metric("Escenas utilizadas", result["n_scenes"])
    with m2:
        with st.container(border=True):
            st.metric("LST media urbana (°C)", f"{mean_lst:.1f}")
    with m3:
        with st.container(border=True):
            st.metric("Albedo medio urbano", f"{mean_alb:.3f}")
    with m4:
        with st.container(border=True):
            st.metric("UPZ más cálida", df.loc[0, "UPZ"], f"{df.loc[0, 'LST media (°C)']:.1f} °C")

    if result["n_scenes"] < 5:
        st.warning("Pocas escenas: el compuesto puede no ser representativo del periodo elegido.")

    # Mapas lado a lado: LST y Albedo
    map_left, map_right = st.columns(2)

    with map_left:
        st.subheader("Temperatura superficial (LST)")
        m_lst = make_map(
            tile_url=result["lst_tile_url"],
            layer_name="LST (°C)",
            outline_url=result["outline_url"],
            opacity=opacity,
            palette=LST_VIS["palette"],
            vmin=LST_VIS["min"],
            vmax=LST_VIS["max"],
            caption="LST mediana (°C)",
        )
        st_folium(m_lst, height=500, width="stretch", returned_objects=[], key="map_lst")

    with map_right:
        st.subheader("Albedo superficial")
        m_alb = make_map(
            tile_url=result["alb_tile_url"],
            layer_name="Albedo",
            outline_url=result["outline_url"],
            opacity=opacity,
            palette=ALBEDO_VIS["palette"],
            vmin=ALBEDO_VIS["min"],
            vmax=ALBEDO_VIS["max"],
            caption="Albedo mediano",
        )
        st_folium(m_alb, height=500, width="stretch", returned_objects=[], key="map_albedo")

    # Fichas comparativas por UPZ en contenedores con borde sencillo
    st.markdown("---")
    st.subheader("Ficha comparativa por UPZ")
    selected_upz = st.selectbox("Selecciona una UPZ", df["UPZ"].tolist())
    row = df[df["UPZ"] == selected_upz].iloc[0]

    comp_lst, comp_alb = st.columns(2)

    with comp_lst:
        with st.container(border=True):
            st.markdown("#### LST (°C)")
            l1, l2, l3 = st.columns(3)
            l1.metric("LST media UPZ", f"{row['LST media (°C)']:.2f} °C")
            l2.metric("Anomalía LST", f"{row['Anomalía LST (°C)']:+.2f} °C")
            l3.metric("Obs. válidas", f"{row['Obs. válidas (media)']:.1f}")

    with comp_alb:
        with st.container(border=True):
            st.markdown("#### Albedo")
            a1, a2, a3 = st.columns(3)
            a1.metric("Albedo medio UPZ", f"{row['Albedo medio']:.3f}")
            a2.metric("Anomalía Albedo", f"{row['Anomalía Albedo']:+.3f}")
            a3.metric("Mayor albedo urbano", f"{max_alb_row['Albedo medio']:.3f}", max_alb_row["UPZ"])

    # Tabla completa y gráficos comparativos
    st.markdown("---")
    st.subheader("Estadísticas por UPZ")
    st.caption(
        "Las anomalías se calculan frente al promedio de todas las UPZ. "
        "No constituye isla de calor urbana estricta al no emplear un referente rural."
    )

    tab_left, tab_right = st.columns([3, 2])
    with tab_left:
        st.dataframe(df.round(3), width="stretch", height=420, hide_index=True)
        st.download_button(
            "Descargar CSV",
            df.round(4).to_csv(index=False).encode("utf-8"),
            file_name="lst_albedo_por_upz.csv",
            mime="text/csv",
        )
    with tab_right:
        st.markdown("**Top 15 UPZ por LST media (°C)**")
        st.bar_chart(df.head(15).set_index("UPZ")["LST media (°C)"], width="stretch")
        st.markdown("**Top 15 UPZ por Albedo medio**")
        st.bar_chart(
            df.sort_values("Albedo medio", ascending=False).head(15).set_index("UPZ")["Albedo medio"],
            width="stretch",
        )


# =====================================================================
# PESTAÑA 2: COBERTURAS (ALPHAEARTH)
# =====================================================================
def render_coberturas(opacity):
    st.subheader("Coberturas verdes desde AlphaEarth")
    st.caption(
        "AlphaEarth entrega embeddings anuales de 64 dimensiones (10 m), no clases de cobertura. "
        "Aquí se clasifican con un Random Forest para extraer las coberturas verdes de Bogotá."
    )

    with st.expander("¿Cómo se extraen las coberturas?"):
        st.markdown(
            f"""
1. Se toman los embeddings de AlphaEarth del año {TRAIN_YEAR} y se muestrean puntos por clase
   usando **ESA WorldCover v200** ({TRAIN_YEAR}) como etiqueta de referencia
   (arbolado, arbustal, pastizal, cultivos, construido, suelo desnudo, agua/humedal).
2. Se entrena un **Random Forest** (150 árboles) con el 80 % de los puntos y se valida con el 20 % restante.
3. El clasificador se aplica a los embeddings del **año que elijas** y se calcula la fracción de cada
   cobertura por UPZ.
4. Las **clases verdes** (por defecto arbolado, arbustal y pastizal) las defines tú abajo y alimentan la pestaña Comparativa.

**Limitaciones:** la "exactitud" mide la concordancia con WorldCover, que tiene sus propios errores,
y la validación aleatoria es optimista por autocorrelación espacial. Para un resultado publicable
conviene entrenar con tus propios polígonos de referencia (por ejemplo, el arbolado del SIGAU).
"""
        )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        year = c1.selectbox("Año de AlphaEarth", AE_YEARS, index=AE_YEARS.index(AE_DEFAULT_YEAR))
        n_per_class = c2.slider("Puntos de entrenamiento por clase", 200, 2000, 600, step=100)
        c3.multiselect(
            "Clases verdes",
            options=list(COVER_CLASSES),
            default=DEFAULT_GREEN,
            format_func=lambda k: COVER_CLASSES[k],
            key="green_classes",
        )
        if st.button("Extraer coberturas", type="primary"):
            st.session_state["green_params"] = (int(year), int(n_per_class))

    params = st.session_state.get("green_params")
    if params is None:
        st.info("Elige los parámetros y pulsa **Extraer coberturas** para clasificar AlphaEarth.")
        return

    try:
        g = build_green(*params)
    except Exception as e:
        st.error(f"No se pudo clasificar AlphaEarth: {e}")
        return

    if not g["ok"]:
        st.warning(f"No hay embeddings de AlphaEarth para {params[0]} sobre Bogotá en Earth Engine.")
        return

    green_sel = st.session_state.get("green_classes", DEFAULT_GREEN)
    if not green_sel:
        st.warning("Selecciona al menos una clase verde.")
        return

    df_g = g["df"].copy()
    green_cols = [f"{COVER_CLASSES[k]} (%)" for k in green_sel]
    df_g["Verde (%)"] = df_g[green_cols].sum(axis=1)
    df_g = df_g.sort_values("Verde (%)", ascending=False).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        with st.container(border=True):
            st.metric("Año clasificado", params[0])
    with m2:
        with st.container(border=True):
            st.metric("Concordancia con WorldCover", f"{g['accuracy'] * 100:.1f} %")
    with m3:
        with st.container(border=True):
            st.metric("Kappa", f"{g['kappa']:.2f}")
    with m4:
        with st.container(border=True):
            st.metric("Verde medio por UPZ", f"{df_g['Verde (%)'].mean():.1f} %")

    st.markdown("**Mapa de coberturas**")
    m_cov = make_cover_map(g["tile_url"], g["outline_url"], opacity)
    st_folium(m_cov, height=560, width="stretch", returned_objects=[], key="map_cover")

    with st.expander("Matriz de confusión (validación)"):
        arr = np.array(g["confusion"])
        labels = [COVER_CLASSES.get(i, str(i)) for i in range(arr.shape[0])]
        cm_df = pd.DataFrame(arr, index=[f"Ref: {n}" for n in labels], columns=[f"Pred: {n}" for n in labels])
        cm_df = cm_df.iloc[1:, 1:]  # la clase 0 no existe
        st.dataframe(cm_df, width="stretch")

    st.markdown("---")
    st.subheader("Cobertura por UPZ")
    t_left, t_right = st.columns([3, 2])
    with t_left:
        show_cols = ["UPZ", "Verde (%)"] + [f"{n} (%)" for n in COVER_CLASSES.values()]
        st.dataframe(df_g[show_cols].round(2), width="stretch", height=420, hide_index=True)
        st.download_button(
            "Descargar CSV de coberturas",
            df_g[show_cols].round(3).to_csv(index=False).encode("utf-8"),
            file_name=f"coberturas_alphaearth_{params[0]}_por_upz.csv",
            mime="text/csv",
        )
    with t_right:
        st.markdown("**Top 15 UPZ por cobertura verde (%)**")
        st.bar_chart(df_g.head(15).set_index("UPZ")["Verde (%)"], width="stretch")
        st.markdown("**15 UPZ con menos cobertura verde (%)**")
        st.bar_chart(df_g.tail(15).set_index("UPZ")["Verde (%)"], width="stretch")

    st.markdown("---")
    st.markdown("**Exportar la clasificación (GeoTIFF, 10 m) a Google Drive**")
    if st.button("Iniciar exportación"):
        try:
            task = export_classification(*params)
            st.success(
                f"Tarea iniciada ({task.id}). Sigue el avance en la pestaña Tasks de code.earthengine.google.com; "
                "el archivo quedará en la carpeta GEE_coberturas de tu Drive."
            )
        except Exception as e:
            st.error(f"No se pudo iniciar la exportación: {e}")


# =====================================================================
# PESTAÑA 3: COMPARATIVA
# =====================================================================
def render_comparativa(df_lst, pairs, max_cloud):
    st.subheader("Cómo actúan LST y Albedo frente a las coberturas verdes")

    params = st.session_state.get("green_params")
    if params is None:
        st.info("Primero extrae las coberturas en la pestaña **Coberturas**.")
        return

    green_sel = st.session_state.get("green_classes", DEFAULT_GREEN)
    if not green_sel:
        st.warning("Selecciona al menos una clase verde en la pestaña Coberturas.")
        return

    try:
        g = build_green(*params)
    except Exception as e:
        st.error(f"No se pudo obtener la clasificación: {e}")
        return
    if not g["ok"]:
        st.warning("No hay clasificación disponible para ese año.")
        return

    green_names = ", ".join(COVER_CLASSES[k] for k in green_sel)
    st.caption(
        f"Coberturas verdes: **{green_names}** · AlphaEarth {params[0]} · "
        "LST y Albedo con los filtros de la barra lateral."
    )

    df_g = g["df"].copy()
    df_g["Verde (%)"] = df_g[[f"{COVER_CLASSES[k]} (%)" for k in green_sel]].sum(axis=1)

    # ------------------------------------------------------------------
    # A. Nivel UPZ
    # ------------------------------------------------------------------
    st.markdown("### A. Por UPZ")
    dfm = df_lst.merge(df_g[["UPZ", "Verde (%)"]], on="UPZ", how="inner")
    plot_df = pd.DataFrame(
        {
            "UPZ": dfm["UPZ"],
            "verde": dfm["Verde (%)"],
            "lst": dfm["LST media (°C)"],
            "albedo": dfm["Albedo medio"],
        }
    ).dropna()

    if len(plot_df) < 3:
        st.warning("No hay suficientes UPZ con datos de LST, Albedo y cobertura para comparar.")
        return

    s_l, _, r_l, r2_l = linfit(plot_df["verde"], plot_df["lst"])
    s_a, _, r_a, r2_a = linfit(plot_df["verde"], plot_df["albedo"])
    rho_l = plot_df["verde"].corr(plot_df["lst"], method="spearman")
    rho_a = plot_df["verde"].corr(plot_df["albedo"], method="spearman")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("r (Verde vs LST)", f"{r_l:.2f}", f"Spearman {rho_l:.2f}", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("r (Verde vs Albedo)", f"{r_a:.2f}", f"Spearman {rho_a:.2f}", delta_color="off")
    with k3:
        with st.container(border=True):
            st.metric("LST por +10 pp de verde", f"{s_l * 10:+.2f} °C", f"R² {r2_l:.2f}", delta_color="off")
    with k4:
        with st.container(border=True):
            st.metric("Albedo por +10 pp de verde", f"{s_a * 10:+.3f}", f"R² {r2_a:.2f}", delta_color="off")

    st.markdown(
        f"En esta selección, la relación entre cobertura verde y LST es **{describe_r(r_l)}** "
        f"(r = {r_l:.2f}) y con el albedo es **{describe_r(r_a)}** (r = {r_a:.2f})."
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        base = alt.Chart(plot_df).encode(
            x=alt.X("verde:Q", title="Cobertura verde (%)"),
            y=alt.Y("lst:Q", title="LST media (°C)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("UPZ:N"),
                alt.Tooltip("verde:Q", title="Verde (%)", format=".1f"),
                alt.Tooltip("lst:Q", title="LST (°C)", format=".2f"),
            ],
        )
        pts = base.mark_circle(size=70, opacity=0.7, color="#d7191c")
        line = base.transform_regression("verde", "lst").mark_line(color="#333", strokeDash=[5, 3])
        st.altair_chart(themed((pts + line).properties(height=340, title="Verde vs LST")), width="stretch")
    with ch2:
        base = alt.Chart(plot_df).encode(
            x=alt.X("verde:Q", title="Cobertura verde (%)"),
            y=alt.Y("albedo:Q", title="Albedo medio", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("UPZ:N"),
                alt.Tooltip("verde:Q", title="Verde (%)", format=".1f"),
                alt.Tooltip("albedo:Q", title="Albedo", format=".3f"),
            ],
        )
        pts = base.mark_circle(size=70, opacity=0.7, color="#4a4e69")
        line = base.transform_regression("verde", "albedo").mark_line(color="#333", strokeDash=[5, 3])
        st.altair_chart(themed((pts + line).properties(height=340, title="Verde vs Albedo")), width="stretch")

    ch3, ch4 = st.columns(2)
    with ch3:
        sc = (
            alt.Chart(plot_df)
            .mark_circle(size=80, opacity=0.85)
            .encode(
                x=alt.X("albedo:Q", title="Albedo medio", scale=alt.Scale(zero=False)),
                y=alt.Y("lst:Q", title="LST media (°C)", scale=alt.Scale(zero=False)),
                color=alt.Color("verde:Q", title="Verde (%)", scale=alt.Scale(scheme="greens")),
                tooltip=[
                    alt.Tooltip("UPZ:N"),
                    alt.Tooltip("verde:Q", title="Verde (%)", format=".1f"),
                    alt.Tooltip("lst:Q", title="LST (°C)", format=".2f"),
                    alt.Tooltip("albedo:Q", title="Albedo", format=".3f"),
                ],
            )
            .properties(height=340, title="Albedo vs LST (color = % verde)")
        )
        st.altair_chart(themed(sc), width="stretch")
    with ch4:
        try:
            plot_df["grupo"] = pd.qcut(
                plot_df["verde"],
                4,
                labels=["Q1 (menos verde)", "Q2", "Q3", "Q4 (más verde)"],
            )
            grp = plot_df.groupby("grupo", observed=True)[["lst", "albedo"]].mean().round(3)
            grp.index = grp.index.astype(str)
            st.markdown("**LST media por cuartil de cobertura verde (°C)**")
            st.bar_chart(grp["lst"], width="stretch", height=140)
            st.markdown("**Albedo medio por cuartil de cobertura verde**")
            st.bar_chart(grp["albedo"], width="stretch", height=140)
        except ValueError:
            st.info("No hay suficiente variación en la cobertura verde para formar cuartiles.")

    # ------------------------------------------------------------------
    # B. Nivel píxel (por clase de cobertura)
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### B. Por clase de cobertura (píxeles de 30 m)")
    n_sample = st.slider(
        "Píxeles por clase en la muestra", 100, 700, 600, step=100,
        help="Muestra estratificada: cada clase aporta, como máximo, este número de píxeles. "
             "Se limita a 700 porque getInfo() de Earth Engine falla con más de 5000 elementos (7 clases x 700).",
    )

    try:
        px = build_pixel_sample(tuple(pairs), max_cloud, params[0], params[1], int(n_sample))
    except Exception as e:
        st.error(f"No se pudo muestrear los píxeles: {e}")
        return
    if px.empty:
        st.warning("La muestra de píxeles quedó vacía.")
        return

    px = px.rename(columns={"LST": "lst", "Albedo": "albedo"})
    px["verde"] = np.where(px["clase"].isin(green_sel), "Verde", "No verde")

    summary = (
        px.groupby(["clase", "cobertura"])
        .agg(
            n=("lst", "size"),
            lst_media=("lst", "mean"),
            lst_mediana=("lst", "median"),
            lst_sd=("lst", "std"),
            alb_media=("albedo", "mean"),
            alb_mediana=("albedo", "median"),
            alb_sd=("albedo", "std"),
        )
        .reset_index()
    )

    ref = summary[summary["clase"] == 5]
    if not ref.empty:
        summary["Δ LST vs construido (°C)"] = summary["lst_media"] - float(ref["lst_media"].iloc[0])
        summary["Δ Albedo vs construido"] = summary["alb_media"] - float(ref["alb_media"].iloc[0])

    summary["Verde"] = np.where(summary["clase"].isin(green_sel), "Sí", "No")
    nice = summary.drop(columns=["clase"]).rename(
        columns={
            "cobertura": "Cobertura",
            "n": "Píxeles",
            "lst_media": "LST media (°C)",
            "lst_mediana": "LST mediana (°C)",
            "lst_sd": "LST desv.",
            "alb_media": "Albedo medio",
            "alb_mediana": "Albedo mediano",
            "alb_sd": "Albedo desv.",
        }
    )
    first = ["Cobertura", "Verde", "Píxeles"]
    nice = nice[first + [c for c in nice.columns if c not in first]]
    st.dataframe(nice.round(3), width="stretch", hide_index=True)
    st.download_button(
        "Descargar resumen por cobertura (CSV)",
        nice.round(4).to_csv(index=False).encode("utf-8"),
        file_name="lst_albedo_por_cobertura.csv",
        mime="text/csv",
    )

    order = [COVER_CLASSES[k] for k in COVER_CLASSES if COVER_CLASSES[k] in set(px["cobertura"])]
    colors = [f"#{COVER_COLORS[k]}" for k in COVER_CLASSES if COVER_CLASSES[k] in set(px["cobertura"])]
    color_enc = alt.Color("cobertura:N", scale=alt.Scale(domain=order, range=colors), legend=None)

    b1, b2 = st.columns(2)
    with b1:
        box_l = (
            alt.Chart(px)
            .mark_boxplot(extent=1.5)
            .encode(
                x=alt.X("cobertura:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("lst:Q", title="LST (°C)", scale=alt.Scale(zero=False)),
                color=color_enc,
            )
            .properties(height=360, title="LST por cobertura")
        )
        st.altair_chart(themed(box_l), width="stretch")
    with b2:
        box_a = (
            alt.Chart(px)
            .mark_boxplot(extent=1.5)
            .encode(
                x=alt.X("cobertura:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("albedo:Q", title="Albedo", scale=alt.Scale(zero=False)),
                color=color_enc,
            )
            .properties(height=360, title="Albedo por cobertura")
        )
        st.altair_chart(themed(box_a), width="stretch")

    st.caption(
        "Lectura con cautela: la muestra es estratificada (misma cantidad de píxeles por clase), por lo que "
        "no refleja el área real de cada cobertura. Las coberturas verdes de Bogotá se concentran en zonas "
        "de mayor altitud (cerros orientales) y en la sabana húmeda, de modo que parte de la diferencia térmica "
        "se debe al gradiente altitudinal y no solo a la vegetación. Correlación no implica causalidad. "
        "La clase de cada píxel proviene de AlphaEarth a 10 m y se muestrea en la rejilla de 30 m de Landsat."
    )


# =====================================================================
# INTERFAZ
# =====================================================================
st.set_page_config(page_title="LST, Albedo y Coberturas · Bogotá", layout="wide")
st.markdown(FONT_CSS, unsafe_allow_html=True)
st.title("En relación a lo "verde" ¿De que manera de comporta la temperatura de la superficie y el albedo en Bogotá?")
st.caption(
    "Landsat 8 y 9, Collection 2 Level 2 · AlphaEarth · Google Earth Engine · Comparativa por UPZ"
)

with st.sidebar:
    st.header("Parámetros")
    season_name = st.selectbox("Temporada", list(SEASONS.keys()))
    season_months = SEASONS[season_name]

    years = st.slider("Años", 2013, 2026, (2022, 2026))
    selected_months = st.multiselect(
        "Meses a incluir",
        options=season_months,
        default=season_months,
        format_func=lambda m: f"{m:02d} - {MONTH_NAMES[m]}",
    )

    per_year_custom = st.checkbox("Personalizar meses por cada año", value=False)
    year_month_pairs = []

    if not selected_months:
        st.info("Selecciona al menos un mes para consultar.")
    elif per_year_custom:
        with st.expander("Meses por año", expanded=True):
            for y in range(years[0], years[1] + 1):
                m_for_y = st.multiselect(
                    f"Año {y}",
                    options=season_months,
                    default=selected_months,
                    format_func=lambda m: f"{m:02d} - {MONTH_NAMES[m]}",
                    key=f"months_{season_name}_{y}",
                )
                for m in m_for_y:
                    year_month_pairs.append((y, m))
    else:
        for y in range(years[0], years[1] + 1):
            for m in selected_months:
                year_month_pairs.append((y, m))

    max_cloud = st.slider("Nubosidad máxima por escena (%)", 10, 100, 60, step=5)
    opacity = st.slider("Transparencia de capas (%)", 0, 100, 75, step=5)
    st.markdown("---")
    st.caption(
        "Landsat pasa cerca de las 10:00 a.m. hora local. Las nubes y sombras se enmascaran por píxel "
        "con QA_PIXEL."
    )

# Consulta de LST y Albedo (alimenta las pestañas 1 y 3). Si falla, el mensaje se muestra en esas pestañas.
lst_msg = None
result = None
df_lst = None

if not year_month_pairs:
    lst_msg = "No hay meses seleccionados para el rango de años elegido."
else:
    try:
        result = build_products(tuple(year_month_pairs), max_cloud)
    except Exception as e:
        lst_msg = f"No se pudo consultar Earth Engine: {e}"
    else:
        if result["n_scenes"] == 0:
            lst_msg = "No hay escenas para esa combinación de temporada, meses y años."
        else:
            df_lst = result["df"]
            if df_lst.empty:
                lst_msg = "Se encontraron escenas, pero no hay valores válidos dentro de las UPZ."

tab_lst_alb, tab_coberturas, tab_comparativa = st.tabs(["LST y Albedo", "Coberturas", "Comparativa"])

with tab_lst_alb:
    if lst_msg:
        st.warning(lst_msg)
    else:
        render_lst_albedo(result, df_lst, opacity)

with tab_coberturas:
    render_coberturas(opacity)

with tab_comparativa:
    if lst_msg:
        st.warning(lst_msg)
    else:
        render_comparativa(df_lst, year_month_pairs, max_cloud)
