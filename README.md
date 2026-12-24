# ¿Qué determina el precio del carburante y cuánto costará mañana?

**Modelización y predicción del precio por gasolinera en España**
Trabajo Fin de Máster · Máster en Big Data, Data Science e Inteligencia Artificial (2026-2027) · Elvira Aguado Fernández

Este repositorio contiene el código del TFM: la obtención y limpieza de 69 millones de precios diarios de 13.485
gasolineras (2007-2026), un modelo explicativo de las diferencias de precio entre gasolineras, el análisis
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
  de 4,5 céntimos/l en 2007 a 23,7 en 2025.
- **Qué explica las diferencias:** la marca (61 % del impacto del modelo), muy por delante de la ubicación (13 %) y la
  competencia (12 %). Error de 2,97 céntimos/l y R² de 0,63 en gasolineras que el modelo no había visto.
- **Cohete y pluma:** en el gasóleo, las subidas del Brent llegan antes que las bajadas (a dos semanas, 1,34 frente a
  0,72), pero la asimetría se concentra en las crisis y desaparece frente al gasóleo refinado: está, sobre todo, en
  el margen de refino.
- **Predicción a 7 días (2026, precio sin impuestos):** 6,6 % menos de error que "igual que hoy" en el gasóleo y
  10,2 % en la gasolina; el consejo "reposta hoy" acierta 2 de cada 3 veces en el gasóleo y 3 de cada 4 en la gasolina.

Todos los resultados son de **asociación, no de causa**.

## Estructura del repositorio

```
01_obtencion_datos.ipynb        Descarga (curl) de precios del Ministerio, Brent (EIA), tipo de cambio (BCE) y refinados (FRED)
02_limpieza_y_tablas.ipynb      Limpieza, marcas, competencia y tablas para los modelos; control de actualización
03_analisis_exploratorio.ipynb  Análisis exploratorio (figuras 01-12)
04_modelo_explicativo.ipynb     Regresión lineal, Random Forest y LightGBM con validación por gasolinera; SHAP
05_cohete_y_pluma_sencillo.ipynb  Traslado asimétrico del Brent al precio sin impuestos (Newey-West)
06_modelo_predictivo_v6_gasoleo.ipynb   Cambio del precio a 7 días sin impuestos (gasóleo); reentrenamiento mensual; modelo prudente
06_modelo_predictivo_v6_gasolina.ipynb  Lo mismo para la gasolina 95
actualizar.py                   Pone la app al día con un solo comando (01 → 02 → preparar_app)
src/
  preparar_app.py               Genera los ficheros pequeños que lee la app (app/datos/)
  prediccion.py                 Previsión a 7 días para el último día con datos (modelo del notebook 06)
  calidad.py                    Control de actualización, registro de modelos y monitorización
app/
  Inicio.py                     Página principal (mapa)
  pages/                        Previsión · Calidad y modelos
  datos/                        Ficheros que lee la app (se regeneran con actualizar.py)
figuras/                        Figuras de la memoria
registros/actualizaciones.csv   Registro de cada actualización (fecha, días de datos, estado)
requirements.txt                Librerías de la app
requirements-analisis.txt       Librerías para reproducir el análisis completo
```

Los datos (unos 3 GB) y los modelos no están en el repositorio: se regeneran ejecutando los notebooks en orden.

## Cómo reproducirlo

1. Instalar Python (por ejemplo, con Anaconda) y las librerías: `pip install -r requirements-analisis.txt`.
2. Ejecutar los notebooks en orden, del 01 al 06. El 01 descarga todo el histórico (varias horas la primera vez); el
   06 tarda en torno a 1-2 horas por carburante.
3. Preparar los datos de la app: `python src/preparar_app.py`.
4. Para actualizar más adelante: `python actualizar.py` (o `--sin-descarga`, o `--solo-app`).

## Datos y gobierno del dato

| Fuente | Contenido | Licencia / condiciones |
|---|---|---|
| Ministerio para la Transición Ecológica (servicio REST) | Precio diario de gasóleo A y gasolina 95 E5 de cada gasolinera | Datos abiertos (Ley 37/2007) |
| EIA (serie RBRTE) | Brent diario (si la web de la EIA no permite la descarga, se usa la misma serie en FRED, DCOILBRENTEU) | Dominio público |
| Banco Central Europeo | Tipo de cambio dólar/euro | Reutilización libre citando la fuente |
| FRED (DDFUELUSGULF, DGASUSGULF) | Gasóleo y gasolina refinados, golfo de EE. UU. (fuente original: EIA) | Según FRED |
| BOE | Calendario de IVA e Impuesto sobre Hidrocarburos (`datos/referencia/calendario_fiscal.csv`, **mantenido a mano**) | Dominio público |

- **Sin datos personales:** solo precios y características de gasolineras.
- **Control de actualización:** cada actualización comprueba hasta qué día llega cada fuente y marca "REVISAR" si se
  retrasa; si una fuente secundaria no responde, la actualización continúa con los últimos datos disponibles.
- **Calendario fiscal:** cuando el Gobierno cambia un impuesto, hay que añadir una fila al fichero.
- **Monitorización:** cada previsión se guarda y se compara con el precio real 7 días después.

## Limitaciones

- La marca de cada gasolinera es la última conocida.
- El modelo predictivo no conoce noticias ni decisiones políticas: si los impuestos cambian sin aviso, la previsión en
  el surtidor falla en esa cantidad. En semanas tranquilas, lo mejor que puede hacer es decir "sin cambio".
- El refinado es el del golfo de EE. UU., no la referencia europea.
