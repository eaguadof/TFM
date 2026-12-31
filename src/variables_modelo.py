"""
variables_modelo.py · Variables del modelo predictivo a 7 días (notebook 06 y app).

Hay una sola versión de este código para que la app calcule EXACTAMENTE las mismas variables que el notebook.
Regla de oro: para predecir desde el día t solo se miran datos de t o anteriores.

    d = Datos("gasoleo")                                carga precios, impuestos y refinado
    i, t = d.muestra("2008-01-01", 500)                 500 gasolineras al azar cada día
    x = d.variables(i, t)                               una fila por gasolinera y día
    y = d.objetivo(i, t)                                cambio real del precio sin impuestos en 7 días

Unidades: céntimos por litro. i = fila de la gasolinera. t = número de día desde el inicio de los datos.
"""
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from comun import DATOS, PENINSULA, impuestos, leer_calendario, ruta

HORIZONTE = 7
LITROS_POR_GALON = 3.78541
# Redes que se siguen por su nombre; el resto se agrupa por tipo de marca
REDES = ["REPSOL", "MOEVE", "BP", "SHELL", "GALP", "CARREFOUR", "ALCAMPO", "EROSKI", "BONAREA", "BALLENOIL",
         "PLENOIL", "PETROPRIX", "PLENERGY", "AVIA", "DISA", "Q8"]

# Paso 1: 9 variables de los precios de las gasolineras y 7 del refinado
VARS_MERCADO = ["m1", "m2", "m3", "m7", "m14", "m28", "net1", "net3", "net7",
                "r3", "r7", "r14", "r28", "gap_r56", "gap_r180", "gap_r365"]


def refinado_conocido(base, carburante, dias, retraso_extra=0):
    """Precio mayorista del refinado (céntimos de euro/l) tal como se conocía cada día.
    Cada precio se coloca en el día en que se publica (el siguiente con dato), no en el día al que se refiere."""
    externos = Path(base) / "externos"
    ref = pd.read_parquet(externos / "refinados.parquet")
    ref = ref.set_index(pd.to_datetime(ref["fecha"]))[f"refinado_{carburante}_usd_galon"].dropna().sort_index()
    publicado = ref.index.to_series().shift(-1)
    publicado.iloc[-1] = ref.index[-1] + pd.offsets.BDay(1)
    s = pd.Series(ref.to_numpy(), index=pd.DatetimeIndex(publicado) + pd.Timedelta(days=retraso_extra))
    s = s.reindex(pd.date_range(s.index.min(), dias[-1])).ffill().reindex(dias)     # fines de semana: último dato

    cambio = pd.read_parquet(externos / "brent_eurusd.parquet")                     # dólares por euro (BCE)
    cambio = cambio.set_index(pd.to_datetime(cambio["fecha"]))["usd_por_eur"]
    cambio = cambio.reindex(pd.date_range(cambio.index.min(), dias[-1])).ffill().shift(1).reindex(dias)
    return (100 * s / LITROS_POR_GALON / cambio).to_numpy()


def variables_refinado(refinado, mercado):
    """Las 7 variables del refinado: cuánto ha cambiado y si el margen (mercado menos refinado) es alto o bajo."""
    ref, margen = pd.Series(refinado), pd.Series(mercado) - pd.Series(refinado)
    v = {f"r{k}": ref - ref.shift(k) for k in (3, 7, 14, 28)}
    v.update({f"gap_r{k}": margen - margen.rolling(k, min_periods=k // 2).mean() for k in (56, 180, 365)})
    return pd.DataFrame(v)


class Datos:
    """Precios de todas las gasolineras en una matriz (filas = gasolineras, columnas = días)."""

    def __init__(self, carburante, base=DATOS, desde="2007-01-01"):
        base = Path(base)
        ficheros = {int(f.stem[-4:]): f for f in (base / "limpios" / "precios_diarios").glob("precios_*.parquet")}
        ultimo = ruta(ficheros[max(ficheros)])
        hasta = duckdb.sql(f"SELECT MAX(fecha) AS f FROM '{ultimo}' WHERE {carburante} > 0").df().iloc[0, 0]
        self.dias = pd.date_range(desde, pd.Timestamp(hasta).normalize())
        self.est = pd.read_parquet(base / "limpios" / "estaciones.parquet").sort_values("ideess").reset_index(drop=True)
        self.pen = (self.est["territorio"] == PENINSULA).to_numpy()      # aquí se aplican IVA e impuesto

        # --- 1. Precios en surtidor y sin impuestos ---
        ids, n_est, n_dias = self.est["ideess"].to_numpy(), len(self.est), len(self.dias)
        surtidor = np.full((n_est, n_dias), np.nan, "float32")
        for anio in range(self.dias[0].year, self.dias[-1].year + 1):
            p = duckdb.sql(f"""SELECT ideess, date_diff('day', DATE '{self.dias[0]:%Y-%m-%d}', fecha::DATE) AS t,
                                      {carburante} AS precio
                               FROM '{ruta(ficheros[anio])}' WHERE {carburante} > 0""").df()
            fila = np.minimum(np.searchsorted(ids, p["ideess"]), n_est - 1)
            ok = (ids[fila] == p["ideess"].to_numpy()) & p["t"].between(0, n_dias - 1).to_numpy()
            surtidor[fila[ok], p["t"].to_numpy()[ok]] = p["precio"].to_numpy()[ok]
        self.iva, ieh_euros = impuestos(self.dias, carburante, base)
        self.ieh = 100 * ieh_euros                                       # céntimos/l
        self.cambios_fiscales = [f for f in leer_calendario(base)["desde"] if self.dias[0] < f <= self.dias[-1]]
        iva, ieh = self.iva.astype("float32"), self.ieh.astype("float32")
        self.neto = np.where(self.pen[:, None], surtidor / (1 + iva) - ieh / 100, surtidor).astype("float32") * 100
        surtidor *= 100
        self.surtidor = surtidor
        self.t_fiscal = [self.t(f) for f in self.cambios_fiscales]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # días sin ningún precio en la fuente
            self._rellenar(surtidor, iva, ieh)
            self._quitar_salto_fiscal()
            self._indices()
        self._vecinas()
        self._tabla_mercado(refinado_conocido(base, carburante, self.dias))

    def t(self, fecha):
        """Fecha -> número de día."""
        return (pd.Timestamp(fecha) - self.dias[0]).days

    # ------------------------------------------------------------------------------------------ preparación
    def _rellenar(self, surtidor, iva, ieh):
        """F: precio sin impuestos con huecos rellenos (máximo 7 días). C: subió (+1), bajó (-1) o igual (0).
        DSC: días desde su último cambio de precio (máximo 90)."""
        n_est, n_dias = surtidor.shape
        self.F = np.full((n_est, n_dias), np.nan, "float32")
        self.C = np.zeros((n_est, n_dias), "int8")
        self.DSC = np.zeros((n_est, n_dias), "int16")
        ultimo, edad, sin_cambio = surtidor[:, 0].copy(), np.zeros(n_est), np.full(n_est, 90)
        fiscales = set(self.t_fiscal)
        for t in range(n_dias):
            hoy = surtidor[:, t]
            hay = np.isfinite(hoy)
            if t:
                cambia = hay & np.isfinite(ultimo) & (np.abs(hoy - ultimo) > 0.05)
                if t in fiscales:                        # ese movimiento no lo decide la gasolinera
                    cambia[:] = False
                self.C[:, t] = np.where(cambia, np.sign(hoy - ultimo), 0)
                sin_cambio = np.where(cambia, 0, np.minimum(sin_cambio + 1, 90))
            ultimo = np.where(hay, hoy, ultimo)
            edad = np.where(hay, 0, edad + 1)
            ultimo = np.where(edad > 7, np.nan, ultimo)
            self.DSC[:, t] = sin_cambio
            self.F[:, t] = np.where(self.pen, ultimo / (1 + iva[t]) - ieh[t], ultimo)

    def _quitar_salto_fiscal(self):
        """El día que cambian los impuestos, las gasolineras no lo trasladan todo y aparece un salto falso en el
        precio sin impuestos. Se resta el salto medio de ese día, solo en las variables (nunca en el objetivo)."""
        self.saltos = {}
        for t in self.t_fiscal:
            salto = float(np.nanmean(self.F[self.pen, t] - self.F[self.pen, t - 1]))
            self.saltos[self.dias[t]] = salto
            desde_t = self.F[:, t:]
            desde_t[self.pen] -= salto

    def _indices(self):
        """Índices: suma de los cambios medios diarios del mercado, de cada red, de cada red en cada provincia y de
        cada provincia. No les afecta que abra o cierre una gasolinera."""
        D = np.diff(self.F, axis=1, prepend=np.nan)
        self.mkt_d = np.nan_to_num(np.nanmean(D[self.pen], axis=0))
        self.mkt = np.cumsum(self.mkt_d)
        con_precio = np.maximum(np.isfinite(self.F[self.pen]).sum(axis=0), 1)
        self.sube = (self.C[self.pen] > 0).sum(axis=0) / con_precio
        self.baja = (self.C[self.pen] < 0).sum(axis=0) / con_precio

        nombre_red = np.where(self.est["grupo"].isin(REDES), self.est["grupo"], self.est["tipo_marca"].astype(str))
        self.red, self.nombres_red = pd.factorize(nombre_red, sort=True)
        self.red_prov = pd.factorize(pd.Series(nombre_red) + "_" + self.est["idprovincia"].astype(str))[0]
        self.prov = pd.factorize(self.est["idprovincia"])[0]

        def cambio_medio(grupo):
            """Cambio medio diario de cada grupo y número de gasolineras con dato."""
            orden = np.argsort(grupo, kind="stable")
            inicio = np.searchsorted(grupo[orden], np.arange(grupo.max() + 1))
            suma = np.add.reduceat(np.nan_to_num(D)[orden], inicio, axis=0)
            n = np.add.reduceat(np.isfinite(D)[orden].astype("float32"), inicio, axis=0)
            return np.where(n > 0, suma / np.maximum(n, 1), 0), n

        d_red, _ = cambio_medio(self.red)
        d_rp, n = cambio_medio(self.red_prov)
        red_de = np.zeros(self.red_prov.max() + 1, int)
        red_de[self.red_prov] = self.red
        peso = n / (n + 3)                               # con pocas gasolineras, se acerca a la media de la red
        self.I_red = np.cumsum(d_red, axis=1)
        self.I_red_prov = np.cumsum(peso * d_rp + (1 - peso) * d_red[red_de], axis=1)
        self.I_prov = np.cumsum(cambio_medio(self.prov)[0], axis=1)
        self.nivel_prov = np.array([np.nanmean(self.F[self.prov == k], axis=0) for k in range(self.prov.max() + 1)],
                                   "float32")

    def _vecinas(self):
        """Hasta 15 gasolineras a 5 km o menos."""
        e, n_est = self.est, len(self.est)
        ok = e["coord_valida"].fillna(False).to_numpy().astype(bool) & e["latitud"].notna().to_numpy()
        coord = np.radians(np.c_[e["latitud"], e["longitud_wgs84"]].astype(float)[ok])
        dist, idx = BallTree(coord, metric="haversine").query(coord, 16)
        dist *= 6371                                     # radianes -> km
        pos = np.where(ok)[0]
        self.vecinas = np.full((n_est, 15), -1)
        self.vecinas[pos] = np.where(dist[:, 1:] <= 5, pos[idx[:, 1:]], -1)
        self.dist1 = np.full(n_est, np.nan)
        self.dist1[pos] = dist[:, 1]
        self.n5 = (self.vecinas >= 0).sum(axis=1)

    def _tabla_mercado(self, refinado):
        """Una fila por día: tendencia del mercado, amplitud, volatilidad, refinado y margen."""
        m, dif = pd.Series(self.mkt), pd.Series(self.sube - self.baja)
        self.refinado = refinado
        M = {f"m{k}": m - m.shift(k) for k in (1, 2, 3, 7, 14, 28)}
        M.update({"net1": dif, "net3": dif.rolling(3).mean(), "net7": dif.rolling(7).mean()})
        M.update(variables_refinado(refinado, self.mkt))
        M["vol56"] = pd.Series(self.mkt_d).rolling(56, min_periods=20).std()
        self.M = pd.DataFrame(M).astype("float32")

    # ------------------------------------------------------------------------------------------ uso
    def objetivo(self, i, t):
        """Lo que se predice: precio sin impuestos dentro de 7 días menos el de hoy (sin rellenar huecos)."""
        h, y = HORIZONTE, np.full(len(i), np.nan, "float32")
        ok = t + h < self.neto.shape[1]
        y[ok] = self.neto[i[ok], t[ok] + h] - self.neto[i[ok], t[ok]]
        return y

    def cruza_fiscal(self, t):
        """True si entre hoy y dentro de 7 días cambia algún impuesto."""
        return np.searchsorted(self.t_fiscal, t + HORIZONTE, side="right") > np.searchsorted(self.t_fiscal, t, side="right")

    def muestra(self, desde, por_dia):
        """Cada día desde 'desde', 'por_dia' gasolineras con precio elegidas al azar (todas si hay menos)."""
        azar, I, T = np.random.default_rng(1), [], []
        for t in range(self.t(desde), len(self.dias)):
            q = np.where(np.isfinite(self.neto[:, t]))[0]
            if por_dia < len(q):
                q = np.sort(azar.choice(q, por_dia, replace=False))
            I.append(q)
            T.append(np.full(len(q), t))
        return np.concatenate(I), np.concatenate(T)

    def variables(self, i, t, bloque=400_000):
        """Variables de cada gasolinera i en el día t, calculadas por bloques para no agotar la memoria."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # medias de grupos sin ningún dato
            return pd.concat([self._variables(i[a:a + bloque], t[a:a + bloque]) for a in range(0, len(i), bloque)],
                             ignore_index=True)

    def _variables(self, i, t):
        F, n, h = self.F, len(i), HORIZONTE
        hace = lambda k: F[i, t - k]                     # precio de hace k días
        hoy, x = hace(0), {}

        # 1. Cambios propios
        for k in (1, 2, 3, 7, 14, 28):
            x[f"d{k}"] = hoy - hace(k)

        # 2. Huecos: ¿está más cara o más barata de lo habitual en ella frente a su grupo?
        for nombre, indice, g in (("mkt", self.mkt[None, :], np.zeros(n, int)), ("red", self.I_red, self.red[i]),
                                  ("rp", self.I_red_prov, self.red_prov[i]), ("prov", self.I_prov, self.prov[i])):
            distancia_hoy = hoy - indice[g, t]
            for ventana, paso in ((28, 2), (90, 6)):
                suma, cuenta = np.zeros(n), np.zeros(n)
                for k in range(1, ventana + 1, paso):
                    v = hace(k) - indice[g, t - k]
                    ok = np.isfinite(v)
                    suma[ok] += v[ok]
                    cuenta += ok
                x[f"hueco_{nombre}{ventana}"] = distancia_hoy - suma / np.where(cuenta > 3, cuenta, np.nan)
            x[f"rez_{nombre}7"] = (indice[g, t] - indice[g, t - 7]) - (hoy - hace(7))    # lo que le falta por seguir
            if nombre != "mkt":
                for k in (1, 3, 7):
                    x[f"{nombre}_v{k}"] = indice[g, t] - indice[g, t - k]

        # 3. Ritmo semanal: qué hizo en los mismos días de las 8 semanas anteriores
        W, Q, U = [], [], []
        for w in range(1, 9):
            fin = hace(7 * w - h) if 7 * w - h > 0 else hoy
            W.append((fin - hace(7 * w)) - (self.mkt[t - 7 * w + h] - self.mkt[t - 7 * w]))
            cambios = [self.C[i, t - 7 * w + j] for j in range(1, h + 1)]
            Q.append(sum((c != 0).astype(float) for c in cambios))
            U.append(sum(c.astype(float) for c in cambios))
        W, Q, U = np.array(W), np.array(Q), np.array(U)
        x["sem_v1"], x["sem_v4"], x["sem_v8"] = W[0], np.nanmean(W[:4], axis=0), np.nanmean(W, axis=0)
        x["sem_cons"] = np.nanmean(np.sign(np.where(np.abs(W) < 0.05, 0, W)), axis=0)
        x["sem_q4"], x["sem_q8"] = Q[:4].mean(axis=0), Q.mean(axis=0)
        x["sem_p8"], x["sem_u8"] = (Q > 0).mean(axis=0), U.mean(axis=0)
        x["man_p8"] = sum((self.C[i, t + 1 - 7 * w] != 0).astype("float32") for w in range(1, 9)) / 8
        x["hoy_p8"] = sum((self.C[i, t - 7 * w] != 0).astype("float32") for w in range(1, 9)) / 8

        # 4. Frecuencia, tamaño y último cambio
        frec, tam, n28, n56 = np.zeros(n), np.zeros(n), None, None
        for k in range(90):
            cambia = self.C[i, t - k] != 0
            frec += cambia
            if k < 56:
                v = np.abs(hace(k) - hace(k + 1))
                tam += np.where(cambia & np.isfinite(v), v, 0)
            if k == 27:
                n28 = frec.copy()
            if k == 55:
                n56 = frec.copy()
        x["frec28"], x["frec90"], x["tam56"] = n28 / 28, frec / 90, tam / np.maximum(n56, 1)
        x["dsc"], x["hoy_c"] = self.DSC[i, t], self.C[i, t]
        j = np.maximum(t - self.DSC[i, t], 1)            # día de su último cambio
        x["ult_c"], x["mkt_desde"] = F[i, j] - F[i, j - 1], self.mkt[t] - self.mkt[j]

        # 5. Vecinas a 5 km o menos
        nb = self.vecinas[i]
        no = nb < 0
        precio_vec = lambda k: np.where(no, np.nan, F[nb, t[:, None] - k])
        pv = precio_vec(0)
        x["vec_gap"], x["vec_min"] = hoy - np.nanmean(pv, axis=1), hoy - np.nanmin(pv, axis=1)
        for k in (1, 3, 7):
            x[f"vec_v{k}"] = np.nanmean(pv - precio_vec(k), axis=1)
        habitual = np.nanmean([hace(k) - np.nanmean(precio_vec(k), axis=1) for k in (7, 14, 21, 28, 42, 56)], axis=0)
        x["vec_hueco"] = x["vec_gap"] - habitual

        # 6. Fijas
        x["n5"], x["dist1"], x["red"], x["pen"] = self.n5[i], self.dist1[i], self.red[i], self.pen[i]
        x["dif_prov"] = hoy - self.nivel_prov[self.prov[i], t]

        # 7. Del mercado, el paso 2 solo ve la volatilidad y el día de la semana (y la previsión del paso 1)
        x["vol56"], x["dow"] = self.M["vol56"].to_numpy()[t], self.dias.dayofweek.to_numpy()[t]
        return pd.DataFrame(x).astype("float32")


def escala(vol56):
    """Tamaño normal de los movimientos en ese momento: grande en las crisis, pequeño en calma."""
    return np.sqrt(np.maximum(vol56, 0.05)).clip(0.25, 1.6)


def prever(d, guardado):
    """Previsión a 7 días de todas las gasolineras con precio el último día con datos.
    'guardado' es el fichero modelo_B_<carburante>.joblib que crea el notebook 06. Lo usa la app."""
    t0 = len(d.dias) - 1
    if list(d.nombres_red) != guardado["redes"]:
        raise ValueError("Las redes han cambiado desde que se entrenó el modelo: hay que reentrenarlo")
    i = np.where(np.isfinite(d.neto[:, t0]))[0]
    x = d.variables(i, np.full(len(i), t0))

    # Paso 1: cambio previsto del precio medio
    hoy = d.M.iloc[[t0]]
    vol = np.maximum(hoy["vol56"].to_numpy(), 0.1)
    lineal = guardado["paso1_lineal"].predict(hoy[VARS_MERCADO])[0]
    arboles = np.mean([m.predict(hoy[VARS_MERCADO].div(vol, axis=0))[0] for m in guardado["paso1_arboles"]]) * vol[0]
    mercado = (lineal + arboles) / 2

    # Paso 2: cambio previsto de cada gasolinera
    s = escala(x["vol56"].to_numpy())
    x["mn"] = (mercado / s).astype("float32")
    p = np.mean([m.predict(x[guardado["variables"]]) for m in guardado["paso2"]], axis=0) * s
    p = p + guardado["peso_mercado"] * (mercado - p.mean())
    return pd.DataFrame({"fecha": d.dias[t0], "ideess": d.est["ideess"].to_numpy()[i], "neto_hoy_cent": d.neto[i, t0],
                         "surtidor_hoy_cent": d.surtidor[i, t0], "cambio_previsto_cent": p}), mercado
