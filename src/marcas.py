"""
marcas.py · Clasificación de las gasolineras por su rótulo: marca, grupo y tipo de marca.

El rótulo es texto libre ("E.S. CEPSA Nº 3", "BonÀrea"...). Se recorre la tabla REGLAS de arriba abajo y se aplica la
primera que coincide. Si no coincide ninguna, la gasolinera es independiente y conserva su nombre como marca.
Para cambiar la clasificación solo hay que editar la tabla.
"""
import re
import unicodedata

import pandas as pd

# (palabras que se buscan en el rótulo, marca, grupo, tipo de marca)
REGLAS = [
    (["REPSOL"], "REPSOL", "REPSOL", "Gran operador"),
    (["CAMPSA"], "CAMPSA", "REPSOL", "Gran operador"),
    (["PETRONOR"], "PETRONOR", "REPSOL", "Gran operador"),
    (["CEPSA", "MOEVE"], "MOEVE", "MOEVE", "Gran operador"),           # Cepsa cambió de nombre a Moeve
    (["BP"], "BP", "BP", "Gran operador"),
    (["SHELL"], "SHELL", "SHELL", "Gran operador"),
    (["GALP"], "GALP", "GALP", "Gran operador"),

    (["BALLENOIL"], "BALLENOIL", "BALLENOIL", "Low cost"),
    (["PLENERGY"], "PLENERGY", "PLENERGY", "Low cost"),
    (["PLENOIL"], "PLENOIL", "PLENOIL", "Low cost"),
    (["PETROPRIX"], "PETROPRIX", "PETROPRIX", "Low cost"),
    (["GAS EXPRESS", "GASEXPRESS"], "GASEXPRESS", "GASEXPRESS", "Low cost"),
    (["EASY GAS", "EASYGAS"], "EASYGAS", "EASYGAS", "Low cost"),
    (["AUTONET", "AUTONETOIL", "AUTONET OIL"], "AUTONETOIL", "AUTONETOIL", "Low cost"),
    (["LOW COST", "LOWCOST"], "LOW COST", "OTROS", "Low cost"),

    (["CARREFOUR"], "CARREFOUR", "CARREFOUR", "Supermercado"),
    (["SUPECO"], "SUPECO", "CARREFOUR", "Supermercado"),
    (["ALCAMPO"], "ALCAMPO", "ALCAMPO", "Supermercado"),
    (["EROSKI"], "EROSKI", "EROSKI", "Supermercado"),
    (["BONAREA", "BON AREA"], "BONAREA", "BONAREA", "Supermercado"),
    (["LECLERC"], "E.LECLERC", "E.LECLERC", "Supermercado"),
    (["COSTCO"], "COSTCO", "COSTCO", "Supermercado"),

    (["AVIA"], "AVIA", "AVIA", "Otras redes"),
    (["Q8", "Q8EASY", "KUWAIT"], "Q8", "Q8", "Otras redes"),
    (["DISA"], "DISA", "DISA", "Otras redes"),
    (["MEROIL"], "MEROIL", "MEROIL", "Otras redes"),
    (["PETROCAT"], "PETROCAT", "PETROCAT", "Otras redes"),
    (["TAMOIL"], "TAMOIL", "TAMOIL", "Otras redes"),
    (["ESCLATOIL"], "ESCLATOIL", "ESCLATOIL", "Otras redes"),
    (["ENI", "AGIP"], "ENI", "ENI", "Otras redes"),
    (["VALCARCE"], "VALCARCE", "VALCARCE", "Otras redes"),
    (["AGLA"], "AGLA", "AGLA", "Otras redes"),
    (["BEROIL"], "BEROIL", "BEROIL", "Otras redes"),
    (["PETROMIRALLES"], "PETROMIRALLES", "PETROMIRALLES", "Otras redes"),
    (["IBERDOEX"], "IBERDOEX", "IBERDOEX", "Otras redes"),

    (["HAM", "MOLGAS", "NATURGY"], "GAS NATURAL", "GAS NATURAL", "Gas natural"),
]
SIN_ROTULO = ("SIN ROTULO", "INDEPENDIENTE", "Independiente")

# Las palabras se buscan enteras: "BP" no puede coincidir con un trozo de otra palabra
_PATRONES = [(re.compile(r"\b(?:" + "|".join(palabras) + r")\b"), (marca, grupo, tipo))
             for palabras, marca, grupo, tipo in REGLAS]


def normalizar(rotulo):
    """Mayúsculas, sin tildes ni signos: 'E.S. Bonàrea' -> 'E S BONAREA'."""
    texto = unicodedata.normalize("NFKD", str(rotulo)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", texto)).strip()


def clasificar(rotulo):
    """Rótulo -> (marca, grupo, tipo de marca)."""
    if pd.isna(rotulo) or not str(rotulo).strip():
        return SIN_ROTULO
    r = normalizar(rotulo)
    for patron, resultado in _PATRONES:
        if patron.search(r):
            return resultado
    return r, "INDEPENDIENTE", "Independiente"
