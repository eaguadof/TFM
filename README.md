# ¿Qué determina el precio del carburante y cuánto costará mañana?

**Modelización y predicción del precio por gasolinera en España**
Trabajo Fin de Máster · Máster en Big Data, Data Science e Inteligencia Artificial (2026-2027) · Elvira Aguado Fernández

Este repositorio contiene el código del TFM: la obtención y limpieza de 135,8 millones de precios de 13.167
gasolineras (69,2 millones de registros diarios, 2007-2026), un modelo explicativo de las diferencias de precio entre gasolineras, el análisis
"cohete y pluma" del traslado del Brent al surtidor, un modelo predictivo del precio a 7 días y una aplicación en
Streamlit que lo pone todo al servicio del conductor.

## Qué hace la aplicación

| Página | Qué muestra |
|---|---|
| **Inicio** | Mapa de gasolineras con su precio actual y si están **caras "para lo que son"**: su precio frente al que les correspondería por su marca, ubicación y competencia, según un modelo que no las ha visto |
| **Previsión** | Precio previsto **dentro de 7 días** en cada gasolinera y el consejo **"reposta hoy" / "espera"** (o "sin consejo claro") |
| **Calidad y modelos** | Hasta qué día llega cada fuente de datos, calendario fiscal vigente, modelos en uso y **monitorización**: error real de las previsiones ya hechas frente a "igual que hoy" |

Para abrirla en local, desde la carpeta del proyecto:

```
pip install -r requirements.txt
streamlit run app/Inicio.py
```

## Resultados principales

- **Fragmentación del mercado:** la diferencia entre una gasolinera cara (percentil 90) y una barata (percentil 10) pasó
  de 3,9 céntimos/l en 2007 a 23,2 en 2025.
- **Qué se asocia a las diferencias:** sobre todo la marca (61 % del peso en el modelo), por delante de la ubicación (13 %) y la
  competencia (12 %). Error de 2,97 céntimos/l y R² de 0,63 en gasolineras que el modelo no había visto.
- **Cohete y pluma:** en el gasóleo, las subidas del Brent llegan antes que las bajadas (a dos semanas, 1,34 frente a
  0,72), pero la asimetría se concentra en las crisis y desaparece frente al gasóleo refinado: se asocia, sobre todo, al
  margen de refino.
- **Predicción a 7 días (sin impuestos, 2022-2026):** 14,9 % menos de error que decir "igual que hoy" en el gasóleo y 13,6 % en la
  gasolina, con pruebas hechas siempre sobre meses que el modelo no había visto.

Todos los resultados son **asociaciones, no causas**.

## Estructura del repositorio

| Fichero | Qué hace |
|---|---|
| `01_obtencion_datos.ipynb` | Descarga los precios del Ministerio, el Brent y el refinado (EIA) y el tipo de cambio (BCE) |
| `02_limpieza_y_tablas.ipynb` | Clasifica las gasolineras, limpia los precios, calcula la competencia y prepara las tablas |
| `03_analisis_exploratorio.ipynb` | Análisis exploratorio (figuras 01 a 11) |
| `04_modelo_explicativo_gasoleo.ipynb` y `_gasolina.ipynb` | Regresión lineal, Random Forest y LightGBM, validación por gasolinera y SHAP (figuras 13 a 19) |
| `05_cohete_y_pluma.ipynb` | Traslado de las subidas y bajadas del Brent al precio (figura 20) |
| `06_modelo_predictivo_gasoleo.ipynb` y `_gasolina.ipynb` | Previsión a 7 días en dos pasos: el mercado y cada gasolinera (figuras 21 a 24) |
| `actualizar.py` | Pone la app al día con un solo comando |
| `src/comun.py` | Carpetas, impuestos, colores y figuras: lo que comparten todos |
| `src/descargas.py` | Descarga de todas las fuentes |
| `src/marcas.py` | Tabla que convierte el rótulo en marca, grupo y tipo de marca |
| `src/variables_modelo.py` | Variables y previsión del modelo del notebook 06 |
| `src/preparar_app.py` | Genera los ficheros que lee la app |
| `src/calidad.py` | Control de actualización, registro de modelos y monitorización |
| `app/` | Aplicación de Streamlit: tres páginas, `formato.py` y los datos que lee |
| `herramientas/seguir_gasolinera.py` | Enseña paso a paso cómo se calcula la previsión de una gasolinera |
| `herramientas/prueba_fuga.py` | Comprueba que las variables no usan datos del futuro |
| `herramientas/comprobaciones.py` | Repite las comprobaciones adicionales que cita la memoria |
| `datos/referencia/calendario_fiscal.csv` | Calendario de impuestos, mantenido a mano |
| `figuras/` | Figuras de la memoria |
| `registros/actualizaciones.csv` | Resultado de cada actualización |

El resto de los datos y los modelos no están en el repositorio: se regeneran con los notebooks.

## Cómo reproducirlo

1. Instalar Python (por ejemplo, con Anaconda) y las librerías: `pip install -r requirements-fijado.txt` (versiones exactas) o `requirements-analisis.txt` (mínimas).
2. Ejecutar los notebooks en orden, del 01 al 06. El 01 descarga todo el histórico la primera vez y tarda varias horas; cada
   04, unos 20 minutos, y cada 06, algo más de media hora.
3. Preparar la app con `python src/preparar_app.py`. Para actualizarla más adelante, `python actualizar.py`, que exige haber guardado antes la copia de los datos (`--hacer-copia`).

Los notebooks 03 a 06 leen una copia de los datos congelada el 21-11-2026 (`datos_memoria_hasta_2026-11-21/`), para que las cifras
de la memoria no cambien al actualizar. Si falta la copia, esos notebooks se paran con un error.
Se crea una vez, después del notebook 02, con `python actualizar.py --hacer-copia`.

## Datos y gobierno del dato

| Fuente | Contenido | Condiciones |
|---|---|---|
| Ministerio para la Transición Ecológica (API REST) | Precio diario de gasóleo A y gasolina 95 E5 de cada gasolinera | Información pública reutilizable (Ley 37/2007) |
| U.S. Energy Information Administration (EIA) | Brent, y gasóleo y gasolina refinados en el golfo de EE. UU. | Se cita la fuente. Los precios proceden de LSEG (Refinitiv): no se redistribuyen aquí |
| Banco Central Europeo | Dólares por euro | Reutilización libre citando la fuente |
| BOE | Calendario de IVA e Impuesto sobre Hidrocarburos, **mantenido a mano** | Textos legales |

- **Sin datos personales:** solo precios y características de gasolineras.
- **Control de actualización:** se comprueba hasta qué día llega cada fuente. Si una se retrasa aparece como "REVISAR", y la app
  sigue con los últimos datos disponibles.
- **Calendario fiscal:** cuando el Gobierno cambia un impuesto hay que añadir una fila a `datos/referencia/calendario_fiscal.csv`.
- **Monitorización:** cada previsión se guarda y se compara con el precio real 7 días después.

## Limitaciones

- La marca de cada gasolinera es la última conocida.
- El modelo predictivo no conoce noticias ni decisiones políticas: si los impuestos cambian sin aviso, la previsión en el
  surtidor falla en esa cantidad.
- El refinado es el del golfo de EE. UU., no el europeo.
