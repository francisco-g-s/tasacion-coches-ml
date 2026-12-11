import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

# Rutas base del proyecto (compatibles con ejecución desde cualquier directorio)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "modelo_tasacion_coches.cbm"
DATA_PATH = BASE_DIR / "data" / "dataset_coches_ml_final.csv"

# Configuración de página
st.set_page_config(page_title="Tasador de Coches España 2026", page_icon="🚗", layout="wide")


# Cargar modelo y catálogo de marcas/modelos en caché
@st.cache_resource
def cargar_modelo():
    modelo = CatBoostRegressor()
    modelo.load_model(str(MODEL_PATH))
    return modelo


@st.cache_data
def cargar_catalogo():
    df = pd.read_csv(
        DATA_PATH,
        usecols=["make", "model", "province", "fuel", "shift", "color_limpio"],
    )
    marcas_modelos = df.groupby("make")["model"].unique().apply(sorted).to_dict()
    provincias = sorted(df["province"].dropna().unique().tolist())
    combustibles = sorted(df["fuel"].dropna().unique().tolist())
    cambios = sorted(df["shift"].dropna().unique().tolist())
    colores = sorted(df["color_limpio"].dropna().unique().tolist())
    return marcas_modelos, provincias, combustibles, cambios, colores


modelo = cargar_modelo()
marcas_modelos, provincias, combustibles, cambios, colores = cargar_catalogo()
lista_marcas = sorted(marcas_modelos.keys())


# --- FUNCIÓN DE EXTRACCIÓN AUTOMÁTICA DE TEXTO ---
def extraer_datos_anuncio(texto_pegado):
    datos = {}
    lineas = [l.strip() for l in texto_pegado.splitlines() if l.strip()]
    texto_limpio = " ".join(lineas)

    # 1. Detectar Marca
    for marca in sorted(lista_marcas, key=len, reverse=True):
        if re.search(r"\b" + re.escape(marca) + r"\b", texto_limpio, flags=re.IGNORECASE):
            datos["make"] = marca
            # 2. Detectar Modelo dentro de esa marca
            for mod in sorted(marcas_modelos[marca], key=len, reverse=True):
                if re.search(r"\b" + re.escape(mod) + r"\b", texto_limpio, flags=re.IGNORECASE):
                    datos["model"] = mod
                    break
            break

    # 3. Detectar Año (entre 1995 y 2026)
    match_year = re.search(r"\b(199\d|20[0-2]\d)\b", texto_limpio)
    if match_year:
        datos["year"] = int(match_year.group(1))

    # 4. Detectar Kilómetros
    match_kms = re.search(
        r"(\d{1,3}(?:[\.,]\d{3})+|\d+)\s*(?:km|kilómetros|kilometros)\b",
        texto_limpio,
        flags=re.IGNORECASE,
    )
    if match_kms:
        kms_val = int(match_kms.group(1).replace(".", "").replace(",", ""))
        if 0 <= kms_val <= 600000:
            datos["kms"] = kms_val

    # 5. Detectar Potencia en CV
    match_cv = re.search(r"\b(\d{2,3})\s*(?:cv|caballos)\b", texto_limpio, flags=re.IGNORECASE)
    if match_cv:
        cv_val = int(match_cv.group(1))
        if 40 <= cv_val <= 800:
            datos["power"] = cv_val

    # 6. Detectar Combustible
    if re.search(r"\b(di[eé]sel|tdi|hdi|cdti|dci|tdci)\b", texto_limpio, flags=re.IGNORECASE):
        datos["fuel"] = "Diésel"
    elif re.search(r"\b(h[ií]brido enchufable|phev)\b", texto_limpio, flags=re.IGNORECASE):
        datos["fuel"] = "Híbrido enchufable"
    elif re.search(r"\b(h[ií]brido|hybrid)\b", texto_limpio, flags=re.IGNORECASE):
        datos["fuel"] = "Híbrido"
    elif re.search(r"\b(el[eé]ctrico|ev)\b", texto_limpio, flags=re.IGNORECASE):
        datos["fuel"] = "Eléctrico"
    elif re.search(r"\b(gasolina|tsi|tfsi|puretech|ecoboost|vti)\b", texto_limpio, flags=re.IGNORECASE):
        datos["fuel"] = "Gasolina"

    # 7. Detectar Caja de cambios
    if re.search(
        r"\b(autom[aá]tico|dsg|s-tronic|stronic|tiptronic|multitronic|eat6|eat8|powershift)\b",
        texto_limpio,
        flags=re.IGNORECASE,
    ):
        datos["shift"] = "Automático"
    elif re.search(r"\b(manual)\b", texto_limpio, flags=re.IGNORECASE):
        datos["shift"] = "Manual"

    # 8. Detectar Puertas (incluye formatos como "(5 puertas)" o "5p")
    match_doors = re.search(r"\b([2-5])\s*(?:p\.?|puertas)\b", texto_limpio, flags=re.IGNORECASE)
    if match_doors:
        datos["doors"] = int(match_doors.group(1))

    # 8b. Detectar Color
    mapa_colores = {
        "blanco": "Blanco",
        "negro": "Negro",
        "gris": "Gris",
        "plata": "Plata",
        "plateado": "Plata",
        "azul": "Azul",
        "rojo": "Rojo",
        "verde": "Verde",
        "marrón": "Marrón/Beige",
        "marron": "Marrón/Beige",
        "beige": "Marrón/Beige",
    }
    for col_txt, col_cat in mapa_colores.items():
        if re.search(r"\b" + col_txt + r"\b", texto_limpio, flags=re.IGNORECASE):
            datos["color_limpio"] = col_cat
            break

    # 9. Detectar Provincia
    for prov in sorted(provincias, key=len, reverse=True):
        if re.search(r"\b" + re.escape(prov) + r"\b", texto_limpio, flags=re.IGNORECASE):
            datos["province"] = prov
            break

    # 10. Detectar Tipo de vendedor
    if re.search(
        r"\b(profesional|concesionario|garant[ií]a de 12 meses|iva deducible)\b",
        texto_limpio,
        flags=re.IGNORECASE,
    ):
        datos["vendedor"] = "Profesional / Concesionario"
    elif re.search(r"\b(particular)\b", texto_limpio, flags=re.IGNORECASE):
        datos["vendedor"] = "Particular"

    # 11. Detectar Precio del anuncio (€)
    match_price = re.search(r"(\d{1,3}(?:[\.,]\d{3})+|\d{4,6})\s*€", texto_limpio)
    if match_price:
        datos["precio_anuncio"] = int(match_price.group(1).replace(".", "").replace(",", ""))

    # 12. EXTRAER VERSIÓN / ACABADO EXACTO
    if "make" in datos:
        marca_str = datos["make"]
        modelo_str = datos.get("model", "")
        candidata_version = None

        for l in lineas:
            if ">" in l or "€" in l or len(l) < 4 or len(l) > 75:
                continue
            if re.search(r"\b" + re.escape(marca_str) + r"\b", l, flags=re.IGNORECASE) or (
                modelo_str and re.search(r"\b" + re.escape(modelo_str) + r"\b", l, flags=re.IGNORECASE)
            ):
                candidata_version = l
                break

        if candidata_version:
            datos["version"] = candidata_version
        else:
            partes = [marca_str, modelo_str]
            if "power" in datos:
                partes.append(f"{datos['power']}CV")
            if "doors" in datos:
                partes.append(f"{datos['doors']}p.")
            datos["version"] = " ".join([p for p in partes if p]).strip()

    return datos


# --- INICIALIZAR VALORES POR DEFECTO EN SESSION_STATE ---
defaults = {
    "make": "VOLKSWAGEN" if "VOLKSWAGEN" in lista_marcas else lista_marcas[0],
    "model": (
        "Golf"
        if "VOLKSWAGEN" in marcas_modelos and "Golf" in marcas_modelos["VOLKSWAGEN"]
        else marcas_modelos[lista_marcas[0]][0]
    ),
    "version": "VOLKSWAGEN Golf 2.0 TDI 150CV",
    "year": 2019,
    "kms": 85000,
    "power": 150,
    "fuel": "Diésel" if "Diésel" in combustibles else combustibles[0],
    "shift": "Manual" if "Manual" in cambios else cambios[0],
    "province": "Madrid" if "Madrid" in provincias else provincias[0],
    "color_limpio": "Blanco" if "Blanco" in colores else colores[0],
    "doors": 5,
    "vendedor": "Particular",
    "photos": 12,
    "precio_anuncio": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- INTERFAZ PRINCIPAL ---
st.title("🚗 Tasador Inteligente de Vehículos de Ocasión (España 2026)")
st.markdown(
    "Calcula el valor de mercado estimado mediante Machine Learning (CatBoost) entrenado con más de 47.000 anuncios reales (2020–2021) y calibrado a la dinámica de mercado de 2026."
)

if "texto_anuncio" not in st.session_state:
    st.session_state["texto_anuncio"] = ""


def limpiar_texto_anuncio():
    st.session_state["texto_anuncio"] = ""
    st.session_state["precio_anuncio"] = None


# --- PANEL AUTO-RELLENAR DESDE WALLAPOP ---
with st.expander("⚡ Auto-rellenar desde anuncio (Copia y pega el texto de Wallapop / Coches.net)", expanded=True):
    st.text_area(
        "Pega aquí el texto seleccionado del anuncio (Ctrl+A / Ctrl+C en la página del coche):",
        height=110,
        key="texto_anuncio",
        placeholder="Ejemplo: Volkswagen Golf 2.0 TDI Sport 150cv 5p. 11.500 € · Madrid · 2017 · 135.000 km · Diésel · Manual...",
    )

    btn_col1, btn_col2 = st.columns([3, 1])

    with btn_col1:
        extraer_pulsado = st.button("✨ Extraer y Rellenar Formulario Automáticamente", use_container_width=True)
    with btn_col2:
        st.button("🗑️ Limpiar texto", on_click=limpiar_texto_anuncio, use_container_width=True)

    if extraer_pulsado:
        texto_actual = st.session_state["texto_anuncio"]
        if texto_actual.strip():
            extraidos = extraer_datos_anuncio(texto_actual)
            if extraidos:
                if "make" in extraidos:
                    st.session_state["make"] = extraidos["make"]
                    if "model" in extraidos and extraidos["model"] in marcas_modelos[extraidos["make"]]:
                        st.session_state["model"] = extraidos["model"]
                    else:
                        # Corrección: asignar el primer modelo válido (string), no la lista completa
                        st.session_state["model"] = marcas_modelos[extraidos["make"]][0]
                for campo in [
                    "version",
                    "year",
                    "kms",
                    "power",
                    "fuel",
                    "shift",
                    "doors",
                    "province",
                    "vendedor",
                    "color_limpio",
                ]:
                    if campo in extraidos:
                        st.session_state[campo] = extraidos[campo]
                st.session_state["precio_anuncio"] = extraidos.get("precio_anuncio", None)
                st.success(f"✅ Detectados {len(extraidos)} campos automáticamente. Revisa los datos abajo y pulsa en Calcular.")
            else:
                st.warning("⚠️ No se reconocieron datos claros en el texto pegado.")


# --- BARRA LATERAL ---
st.sidebar.header("⚙️ Calibración de Mercado 2026")
modo_ajuste = st.sidebar.radio(
    "Modo de ajuste temporal (2020 → 2026)",
    ["Automático Inteligente (Por segmento y etiqueta)", "Manual Fijo"],
    index=0,
)

if modo_ajuste == "Automático Inteligente (Por segmento y etiqueta)":
    sesgo_mercado = st.sidebar.slider(
        "Ajuste fino global del mercado",
        min_value=0.85,
        max_value=1.15,
        value=1.00,
        step=0.01,
        help="1.00 aplica la curva estándar de inflación 2020-2026 por segmento. Súbelo a 1.05 si ves los precios de tu zona algo más caros.",
    )
    st.sidebar.info(
        "📈 **Curva dinámica activa:**\n"
        "- Económicos (<4k € base): **+55%**\n"
        "- Compactos/Medios (4k-15k €): **+32% a +42%**\n"
        "- Gama alta (>15k € base): **+18% a +24%**\n"
        "- Penalización diésel sin etiqueta (<2006): **-10%**\n"
        "- Bonus etiqueta ECO / Cero: **+4%**"
    )
else:
    factor_manual = st.sidebar.slider(
        "Multiplicador manual fijo",
        min_value=1.00,
        max_value=1.70,
        value=1.32,
        step=0.01,
    )

# --- FORMULARIO EN COLUMNAS ---
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. Identificación")
    make = st.selectbox("Marca", lista_marcas, key="make")
    modelos_disponibles = marcas_modelos[make]
    if st.session_state["model"] not in modelos_disponibles:
        st.session_state["model"] = modelos_disponibles[0]
    model = st.selectbox("Modelo", modelos_disponibles, key="model")
    version = st.text_input("Versión / Acabado exacto", key="version", help="Ej: Golf 2.0 TDI Sport 5p., Ibiza 1.0 TSI Style...")
    year = st.number_input("Año de matriculación", min_value=1995, max_value=2026, step=1, key="year")

with col2:
    st.subheader("2. Mecánica y Uso")
    kms = st.number_input("Kilómetros actuales", min_value=0, max_value=600000, step=5000, key="kms")
    power = st.number_input("Potencia (CV)", min_value=40, max_value=800, step=5, key="power")
    fuel = st.selectbox("Combustible", combustibles, key="fuel")
    shift = st.selectbox("Cambio", cambios, key="shift")

with col3:
    st.subheader("3. Detalles del Anuncio")
    province = st.selectbox("Provincia", provincias, key="province")
    color_limpio = st.selectbox("Color", colores, key="color_limpio")
    doors = st.selectbox("Número de puertas", [2, 3, 4, 5], key="doors")
    vendedor = st.radio("Tipo de vendedor", ["Profesional / Concesionario", "Particular"], horizontal=True, key="vendedor")
    photos = st.slider("Nº de fotos en el anuncio", min_value=0, max_value=40, key="photos")

# --- BOTÓN DE TASACIÓN ---
st.markdown("---")
if st.button("🔍 Calcular Tasación Estimada", type="primary", use_container_width=True):
    antiguedad = max(0, 2026 - year)
    kms_por_anyo = round(kms / (antiguedad + 1), 1)
    tiene_fotos = 1 if photos > 0 else 0
    is_professional = True if vendedor == "Profesional / Concesionario" else False

    if photos <= 1:
        rango_fotos = "0-1_sin_fotos"
    elif photos <= 5:
        rango_fotos = "2-5_basico"
    elif photos <= 12:
        rango_fotos = "6-12_estandar"
    elif photos <= 20:
        rango_fotos = "13-20_detallado"
    else:
        rango_fotos = "20+_profesional"

    patron_deportivo = r"\b(?:amg|m-sport|m sport|s-line|s line|gti|gtd|rs|cupra|r-line|r line|fr|st|type-r|type r|abarth|nismo|vrs)\b"
    es_acabado_deportivo = 1 if re.search(patron_deportivo, version, flags=re.IGNORECASE) else 0

    marcas_premium = {
        "BMW",
        "MERCEDES-BENZ",
        "AUDI",
        "PORSCHE",
        "LEXUS",
        "VOLVO",
        "JAGUAR",
        "LAND ROVER",
        "TESLA",
        "MASERATI",
        "INFINITI",
    }
    es_marca_premium = 1 if make.upper() in marcas_premium else 0

    es_eco_cero = 1 if fuel in ["Eléctrico", "Híbrido", "Híbrido enchufable", "GLP", "GNC"] else 0

    ratio_potencia_antiguedad = round(power / (antiguedad + 1), 2)
    make_model = f"{make}_{model}"
    desgaste_total = kms * (antiguedad + 1)

    datos_entrada = pd.DataFrame(
        [
            {
                "make": str(make),
                "model": str(model),
                "version": str(version),
                "fuel": str(fuel),
                "kms": kms,
                "power": float(power),
                "doors": doors,
                "shift": str(shift),
                "photos": photos,
                "is_professional": is_professional,
                "province": str(province),
                "es_acabado_deportivo": es_acabado_deportivo,
                "es_marca_premium": es_marca_premium,
                "es_eco_cero": es_eco_cero,
                "antiguedad": float(antiguedad),
                "kms_por_anyo": kms_por_anyo,
                "tiene_fotos": tiene_fotos,
                "rango_fotos": str(rango_fotos),
                "ratio_potencia_antiguedad": ratio_potencia_antiguedad,
                "color_limpio": str(color_limpio),
                "make_model": str(make_model),
                "desgaste_total": float(desgaste_total),
            }
        ]
    )

    datos_entrada = datos_entrada[modelo.feature_names_]

    pred_log = modelo.predict(datos_entrada)[0]
    precio_base_2020 = np.expm1(pred_log)

    if modo_ajuste == "Automático Inteligente (Por segmento y etiqueta)":
        if precio_base_2020 < 4000:
            factor_base = 1.55
        elif precio_base_2020 < 8000:
            factor_base = 1.42
        elif precio_base_2020 < 15000:
            factor_base = 1.32
        elif precio_base_2020 < 28000:
            factor_base = 1.24
        else:
            factor_base = 1.18

        if fuel == "Diésel" and year < 2006:
            factor_base -= 0.10
        elif fuel in ["Híbrido", "Híbrido enchufable", "Eléctrico", "GLP", "GNC"]:
            factor_base += 0.04

        factor_aplicado = factor_base * sesgo_mercado
    else:
        factor_aplicado = factor_manual

    precio_estimado_2026 = precio_base_2020 * factor_aplicado

    precio_min = precio_estimado_2026 * 0.92
    precio_max = precio_estimado_2026 * 1.08

    st.success("✅ Tasación completada con éxito")
    res1, res2, res3 = st.columns(3)
    res1.metric("💰 Valor Estimado 2026", f"{precio_estimado_2026:,.0f} €", delta=f"+{(factor_aplicado-1)*100:.1f}% ajuste mercado")
    res2.metric("📊 Horquilla Recomendada", f"{precio_min:,.0f} € - {precio_max:,.0f} €")
    res3.metric("🕰️ Valor Base Histórico (2020)", f"{precio_base_2020:,.0f} €")

    precio_real = st.session_state.get("precio_anuncio")
    if precio_real:
        diferencia = precio_real - precio_estimado_2026
        pct_dif = (diferencia / precio_estimado_2026) * 100
        st.markdown("### 🏷️ Análisis frente al precio del anuncio")
        if pct_dif < -8:
            st.info(
                f"🔥 **POSIBLE CHOLLO:** El anuncio pide **{precio_real:,.0f} €**, es decir, **{abs(diferencia):,.0f} € ({abs(pct_dif):.1f}%) por debajo** de su valor estimado."
            )
        elif pct_dif > 8:
            st.warning(
                f"⚠️ **PRECIO ELEVADO:** El anuncio pide **{precio_real:,.0f} €**, un **{pct_dif:.1f}% ({diferencia:,.0f} €) por encima** de la tasación de mercado."
            )
        else:
            st.success(
                f"⚖️ **PRECIO JUSTO DE MERCADO:** El anuncio pide **{precio_real:,.0f} €** (desviación de solo {pct_dif:+.1f}% respecto a la estimación)."
            )
            
