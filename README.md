# 🚗 Sistema de Tasación Inteligente de Vehículos de Ocasión en España (ML End-to-End)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Regressor-FFCC00?logo=scikitlearn&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat-square&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4C72B0?style=flat-square&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

Solución *end-to-end* de **Data Science y Machine Learning** entrenada con **47.345 anuncios reales del mercado automovilístico español (2020–2021)** y desplegada en una aplicación web interactiva (**Streamlit**) capaz de valorar anuncios actuales de **2026** (por ejemplo, de **Coches.net** o **Wallapop**), detectar oportunidades de compra y calibrar las estimaciones a la dinámica actual del mercado.

> ### 🌐 Demo Interactiva en Vivo (Streamlit Cloud)
> **👉 Probar aplicación:** [Abrir Tasador de Coches en Streamlit Cloud](https://tasacion-coches-ml.streamlit.app/)  
> **🔗 URL de acceso:** `https://tasacion-coches-ml.streamlit.app/`
>
> *Acceso directo sin instalación local para probar la tasación de vehículos, el auto-rellenado por texto y el detector de oportunidades.*

## 🎯 Impacto y Resultados Clave

El modelo definitivo (`CatBoostRegressor` entrenado sobre transformación logarítmica `np.log1p(price)` y optimización `MAE`) alcanza un **R² del 95,37%** y un error absoluto medio de **1.526,59 €** en el conjunto de validación, reduciendo drásticamente el error frente a un *baseline* por mediana del mercado.

| Modelo / Referencia | MAE (Error Medio) | RMSE | R² | Notas |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (Mediana del mercado)** | 9.128,63 € | — | — | Referencia mínima sin variables predictoras |
| **CatBoost Final (`modelo_tasacion_coches.cbm`)** | **1.526,59 €** | **2.991,70 €** | **95,37%** | Entrenamiento sobre `log1p(price)` + *feature engineering* |

> **Enfoque de producción (2020–2021 → 2026):** El modelo aprende la estructura de valoración y depreciación sobre el dataset histórico (2020–2021) usando antigüedad relativa, y aplica en inferencia una capa de calibración de mercado hacia **2026** para tasar vehículos listados actualmente.

---

## 🖥️ Funcionalidades de la Aplicación Web (`app.py`)

- **⚡ Auto-rellenado desde anuncios reales:** Permite copiar y pegar el texto de un anuncio de **Coches.net** o **Wallapop** para extraer automáticamente mediante expresiones regulares (`re`) campos clave (marca, modelo, versión, año, kilómetros, potencia en CV, combustible, caja de cambios, puertas, color, provincia, tipo de vendedor y precio del anuncio), manteniendo también la edición manual completa.
- **🎛️ Calibración de mercado (2020–2021 → 2026):**
  - *Modo Automático Inteligente:* Ajusta la estimación base según tramo de precio, combustible/etiqueta ambiental (bonus ECO/CERO y penalización a diésel antiguos) y un control de ajuste fino global en la barra lateral.
  - *Modo Manual Fijo:* Permite fijar manualmente un multiplicador de mercado.
- **🏷️ Detector de oportunidades frente al precio publicado:** Compara el precio del anuncio frente a la tasación estimada en 2026 y clasifica la oferta como **Posible Chollo**, **Precio Justo** o **Precio Elevado**.

---

## 🖼️ Vista de la Interfaz y Simulaciones de Uso

### Interfaz principal de la aplicación
![Interfaz de Tasación de Vehículos](docs/Interfaz_tasación_vehículos.png)

### Simulación 1: Tasación añadiendo el precio del anuncio
![Simulación de Tasación con Precio](docs/Tasación_Vehículo_con_precio.gif)

### Simulación 2: Tasación sin añadir el precio del anuncio
![Simulación de Tasación sin Precio](docs/Tasación_Vehículo_sin_precio.gif)

---

## 🔄 Arquitectura y Flujo de la Aplicación
```mermaid
flowchart LR
    subgraph Entrada["1. Captura en Streamlit"]
        A["🌐 Anuncio Real 2026<br>Coches.net / Wallapop"] --> B{"📥 Entrada de Datos"}
        B -->|Pegar texto| C["⚡ Auto-rellenado Regex<br>Marca, modelo, año, km, CV, precio"]
        B -->|Formulario| D["✍️ Introducción Manual<br>Características del vehículo"]
    end

    subgraph Tasacion["2. Procesamiento y Predicción"]
        C --> E["⚙️ Feature Engineering<br>Antigüedad 2026, kms/año, ratio CV, flags"]
        D --> E
        E --> F["🧠 Modelo CatBoost<br>Predicción base log1p → €"]
        F --> G["🎛️ Calibración 2020–2021 → 2026<br>Modo Automático o Manual"]
    end

    subgraph Resultado["3. Salida y Análisis"]
        G --> H["💶 Tasación Estimada 2026<br>+ Horquilla de Referencia"]
        H --> I{"🏷️ ¿Hay precio<br>de anuncio?"}
        I -->|Sí| J["📊 Comparativa vs. Anuncio<br>Chollo / Justo / Elevado"]
        I -->|No| K["✅ Solo valoración estimada"]
    end
```
---

## 🛠️ Arquitectura y Decisiones de Ingeniería

### 1. Limpieza, Auditoría y Prevención de *Data Leakage*
- **Origen de datos:** Dataset público de 50.000 anuncios del mercado español ([Data-Market / vehiculos-de-segunda-mano](https://github.com/Data-Market/vehiculos-de-segunda-mano)).
- **Eliminación de variables con fuga o ruido:** Se descartaron campos como `price_financed` (por su alta proporción de nulos —52,87%— y dependencia directa del precio al contado) e identificadores o campos sin varianza (`url`, `company`, `dealer`, `country`, `insert_date`).
- **Deduplicación de vehículos:** Se eliminaron 280 republicaciones del mismo vehículo conservando la publicación más reciente según `publish_date`.
- **Extracción mediante *Regex*, normalización e imputación controlada:** Se rescataron potencia (`CV` / conversión desde `kW`), combustible y cambio desde descripciones textuales, imputando valores faltantes únicamente a partir de grupos homogéneos exactos (`make`, `model`, `fuel`, `year`, `shift`), agrupando más de 3.500 variantes de color en 10 categorías limpias y filtrando 562 registros atípicos mediante reglas de negocio.

### 2. Ingeniería de Características (*Feature Engineering*)
Se construyeron variables replicadas de forma idéntica en entrenamiento e inferencia:
- `antiguedad` y `kms_por_anyo`: Capturan la depreciación por edad y el ritmo de uso anual con independencia del año calendario.
- `ratio_potencia_antiguedad`: Relación `power / (antiguedad + 1)` para distinguir vehículos modernos o prestacionales frente a unidades veteranas (correlación de `0,77` con el precio).
- `es_acabado_deportivo`, `es_marca_premium` y `es_eco_cero`: Indicadores binarios de segmento, acabado deportivo (`AMG`, `M-Sport`, `S-Line`, `GTI`, `Cupra`, etc.) y etiqueta ambiental.
- `rango_fotos` y `tiene_fotos`: Agrupación en tramos del nivel de detalle visual del anuncio.

### 3. Puente Temporal entre Datos Históricos (2020–2021) y Anuncios Actuales (2026)
Los datos de entrenamiento corresponden al periodo **2020–2021**, mientras que los anuncios consultados en plataformas como **Coches.net** o **Wallapop** corresponden a **2026**. Para evitar contaminar el entrenamiento con supuestos macroeconómicos futuros:
1. El modelo se entrena sobre el dataset histórico (2020–2021) con variables de antigüedad relativa (`antiguedad = 2021 - year`).
2. En la aplicación, al tasar un coche de 2026, se calcula su antigüedad respecto a 2026 y se aplica la calibración de mercado (`2020–2021 → 2026`) antes de mostrar la valoración final y la horquilla recomendada.

---

## 📊 Análisis Exploratorio y Evaluación del Modelo

### Análisis del Mercado Español (EDA)
![Análisis Exploratorio del Mercado](images/eda_mercado_coches_espana.png)

### Evaluación del Modelo CatBoost
![Evaluación del Modelo CatBoost](images/evaluacion_modelo_catboost.png)

---

## 📁 Estructura del Repositorio

```text
├── data/
│   ├── coches-de-segunda-mano-sample.csv   # Dataset original de partida (50.000 registros)
│   └── dataset_coches_ml_final.csv         # Dataset limpio para entrenamiento (47.345 registros)
├── notebooks/
│   └── 01_eda_limpieza_y_modelado.ipynb    # EDA, limpieza, feature engineering y entrenamiento
├── models/
│   └── modelo_tasacion_coches.cbm          # Modelo CatBoost final serializado
├── images/
│   ├── eda_mercado_coches_espana.png       # Gráficos exploratorios
│   └── evaluacion_modelo_catboost.png      # Importancia de variables, predicción y residuos
├── app.py                                  # Aplicación interactiva en Streamlit
├── requirements.txt                        # Dependencias del entorno
└── README.md
``` 

## 🚀 Cómo probar la aplicación en local

1. **Clona el repositorio y accede a la carpeta del proyecto:**
   ```bash
   git clone https://github.com/francisco-g-s/tasacion-coches-ml.git
   cd tasacion-coches-ml
   ```

2. **(Opcional) Crea y activa un entorno virtual:**
   ```bash
   python -m venv venv

   # En Windows:
   venv\Scripts\activate

   # En macOS / Linux:
   source venv/bin/activate
   ```

3. **Instala las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecuta la aplicación web con Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Se abrirá automáticamente en tu navegador en `http://localhost:8501`.

5. **Realiza una tasación con anuncios de 2026:**
   - Entra en **Coches.net** o **Wallapop**, selecciona y copia el texto de un anuncio actual y pégalo en el cuadro de **Auto-rellenado** (o introduce los datos manualmente en el formulario).
   - Ajusta si lo deseas la calibración de mercado (`2020–2021 → 2026`) en la barra lateral y pulsa **Calcular Tasación Estimada** para obtener el valor estimado, la horquilla de referencia y el análisis de oportunidad frente al precio publicado.


## ⚠️ Observaciones y Avisos

- **Plan gratuito y arranque en frío:** La aplicación está desplegada en el plan gratuito de Streamlit Community Cloud. Si lleva un tiempo inactiva, el primer acceso puede tardar unos segundos en despertar (normalmente de 10 a 20 segundos).
