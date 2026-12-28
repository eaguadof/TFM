"""
actualizar.py · Pone la app al día con un solo comando, desde la carpeta del proyecto.

    python actualizar.py                 descarga los días nuevos, rehace las tablas y prepara la app
    python actualizar.py --sin-descarga  solo rehace las tablas (notebook 02) y prepara la app
    python actualizar.py --solo-app      solo prepara la app, por ejemplo después de cambiar un modelo
    python actualizar.py --hacer-copia   guarda una copia de los datos de la memoria (se hace una vez)

Los notebooks se ejecutan sin abrir Jupyter. La copia ejecutada queda en registros/ejecuciones/ y los originales no se tocan.
Cada ejecución se apunta en registros/actualizaciones.csv, haya ido bien o mal.
"""
import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.append(str(RAIZ / "src"))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

from comun import DATOS, FIN_MEMORIA, MEMORIA, ruta  # noqa: E402

EJECUCIONES = RAIZ / "registros" / "ejecuciones"
REGISTRO = RAIZ / "registros" / "actualizaciones.csv"


def ultimo_dia():
    """Último día con precios limpios (o None si aún no hay)."""
    ficheros = sorted((DATOS / "limpios" / "precios_diarios").glob("precios_*.parquet"))
    if not ficheros:
        return None
    return pd.Timestamp(duckdb.sql(f"SELECT MAX(fecha) AS f FROM '{ruta(ficheros[-1])}'").df().iloc[0, 0]).date()


def hacer_copia():
    """Copia los datos con los que se hizo la memoria. Los datos en bruto no se copian porque nunca cambian."""
    destino = DATOS.parent / f"datos_memoria_hasta_{FIN_MEMORIA:%Y-%m-%d}"
    if destino.exists():
        sys.exit(f"La copia ya existe: {destino.name}. No se toca.")
    for carpeta in ("limpios", "modelado", "referencia", "externos"):
        shutil.copytree(DATOS / carpeta, destino / "datos" / carpeta)
    print(f"Copia guardada en {destino}")


def ejecutar(orden):
    """Ejecuta un programa y se para si falla."""
    r = subprocess.run([sys.executable, *orden], cwd=RAIZ, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stderr[-3000:])                            # el final del mensaje dice qué ha fallado
        raise RuntimeError("ha fallado")


def ejecutar_notebook(nombre):
    ejecutar(["-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1",
              f"--output-dir={EJECUCIONES}", f"--output={nombre}_{datetime.now():%Y%m%d_%H%M}", f"{nombre}.ipynb"])


PASOS = {"Descarga": lambda: ejecutar_notebook("01_obtencion_datos"),
         "Limpieza y tablas": lambda: ejecutar_notebook("02_limpieza_y_tablas"),
         "Datos de la app": lambda: ejecutar(["src/preparar_app.py"])}


def main():
    p = argparse.ArgumentParser(description="Pone la app al día")
    p.add_argument("--sin-descarga", action="store_true")
    p.add_argument("--solo-app", action="store_true")
    p.add_argument("--hacer-copia", action="store_true")
    opciones = p.parse_args()
    if opciones.hacer_copia:
        return hacer_copia()
    if MEMORIA == DATOS and not opciones.solo_app:
        sys.exit("ALTO: falta la copia de los datos de la memoria. Sin ella no se podrían reproducir sus cifras.\n"
                 "Créala primero con:  python actualizar.py --hacer-copia")

    modo, omitir = ("solo app", 2) if opciones.solo_app else ("sin descarga", 1) if opciones.sin_descarga else ("completo", 0)
    EJECUCIONES.mkdir(parents=True, exist_ok=True)
    inicio, antes, estado, detalle = time.time(), ultimo_dia(), "OK", ""
    for nombre in list(PASOS)[omitir:]:
        print(f"\n--- {nombre} ---")
        try:
            PASOS[nombre]()
        except RuntimeError as e:
            estado, detalle = "ERROR", f"{nombre} {e}"
            break

    fila = {"ejecutado": f"{datetime.now():%Y-%m-%d %H:%M}", "modo": modo, "ultimo_dia_antes": antes, "ultimo_dia_despues": ultimo_dia(),
            "minutos": round((time.time() - inicio) / 60, 1), "estado": estado, "detalle": detalle}
    pd.DataFrame([fila]).to_csv(REGISTRO, mode="a", header=not REGISTRO.exists(), index=False, encoding="utf-8")
    print(f"\n{estado} en {fila['minutos']} min · precios hasta el {fila['ultimo_dia_despues']} (antes, hasta el {antes}) {detalle}")
    if estado != "OK":
        sys.exit(1)
    print("Abre la app con:  streamlit run app/Inicio.py")


if __name__ == "__main__":
    main()
