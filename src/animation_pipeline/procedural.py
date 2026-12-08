"""Algoritmos procedurales (sin IA) que comparten varias etapas.

Todo es NumPy puro: corre en cualquier máquina, en milisegundos o pocos
segundos, y da siempre el mismo resultado para la misma entrada.

* :func:`distancia_al_borde` y :func:`inflar`: convierten una silueta en un
  relieve redondeado (lo que en 3D se conoce como "inflado" de la silueta).
* :func:`partes_por_proporciones`: divide una silueta humanoide en cabeza,
  torso, brazos, piernas y pies, y devuelve los puntos de giro (cuello,
  hombros, cadera) que usa la animación procedural.
* :func:`mapa_de_normales`: mapa de normales a partir de un relieve.
* :func:`rellenar_bordes`: extiende el color de los recortes hacia el fondo
  transparente para que el atlas no muestre costuras al filtrar la textura.
* :func:`igualar_color`: acerca la media y el contraste de color de una vista
  a los de otra.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- utilidades

def _desplazar(x: np.ndarray, dy: int, dx: int, relleno=0) -> np.ndarray:
    """Desplaza ``x`` (dy, dx) píxeles rellenando con ``relleno`` lo que entra."""
    resultado = np.full_like(x, relleno)
    alto, ancho = x.shape[:2]
    ys_d = slice(max(dy, 0), alto + min(dy, 0))
    xs_d = slice(max(dx, 0), ancho + min(dx, 0))
    ys_o = slice(max(-dy, 0), alto + min(-dy, 0))
    xs_o = slice(max(-dx, 0), ancho + min(-dx, 0))
    resultado[ys_d, xs_d] = x[ys_o, xs_o]
    return resultado


def desenfoque_caja(x: np.ndarray, radio: int) -> np.ndarray:
    """Media en una ventana cuadrada de lado ``2 * radio + 1`` (sumas acumuladas)."""
    if radio <= 0:
        return x.astype(np.float32)
    pad = [(radio + 1, radio), (radio + 1, radio)] + [(0, 0)] * (x.ndim - 2)
    c = np.pad(x.astype(np.float64), pad, mode="edge").cumsum(0).cumsum(1)
    n = 2 * radio + 1
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return (s / (n * n)).astype(np.float32)


def suave(x: np.ndarray, radio: int) -> np.ndarray:
    """Tres pasadas de caja: aproxima un desenfoque gaussiano a cualquier radio."""
    for _ in range(3):
        x = desenfoque_caja(x, radio)
    return x


# ---------------------------------------------------------------- inflado

def distancia_al_borde(mascara: np.ndarray, maximo: int | None = None) -> np.ndarray:
    """Distancia (en píxeles) de cada píxel del sujeto al fondo más cercano.

    Se calcula erosionando la silueta paso a paso, alternando vecindario en cruz
    y en cuadrado, lo que da una distancia octogonal muy cercana a la euclídea.
    El coste es proporcional al grosor del sujeto, no al tamaño de la imagen.
    """
    dentro = np.asarray(mascara) > 0.5
    distancia = np.zeros(dentro.shape, dtype=np.float32)
    actual = dentro.copy()
    paso = 0
    limite = maximo or max(dentro.shape)
    while actual.any() and paso < limite:
        distancia += actual
        vecinos = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if paso % 2:
            vecinos += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        previo = actual.copy()
        for dy, dx in vecinos:
            actual &= _desplazar(previo, dy, dx, False)
        paso += 1
    return distancia


def inflar(mascara: np.ndarray, redondez: float = 1.0, suavizado: int = 2) -> np.ndarray:
    """Relieve en [0, 1] de una silueta: 0 en el borde y 1 en la parte más gruesa.

    Cada píxel sube como la sección de un cilindro cuyo radio es la distancia
    máxima al borde (perfil circular). Así los brazos quedan redondos y el
    torso abombado, sin que lo fino se aplaste. ``redondez`` < 1 achata el
    perfil y > 1 lo hace más puntiagudo.
    """
    d = distancia_al_borde(mascara)
    radio = float(d.max())
    if radio <= 0:
        return np.zeros(d.shape, dtype=np.float32)
    # Radio local: el grosor de la zona (brazo, torso), estimado con un máximo suavizado.
    grosor = np.maximum(suave(d, max(1, int(radio / 2))) * 2.0, d)
    t = np.clip(d / np.maximum(grosor, 1e-6), 0, 1)
    perfil = np.sqrt(1 - (1 - t) ** 2) ** redondez           # cuarto de círculo
    relieve = perfil * np.sqrt(grosor / radio)                 # lo grueso sobresale más
    relieve *= np.asarray(mascara) > 0.5
    if suavizado > 0:
        relieve = suave(relieve, suavizado) * (np.asarray(mascara) > 0.5)
    maximo = float(relieve.max())
    return (relieve / maximo).astype(np.float32) if maximo > 0 else relieve.astype(np.float32)


# ---------------------------------------------------------------- partes

@dataclass
class Esqueleto:
    """Puntos de giro (x, y) de una figura humanoide, en píxeles de la imagen."""

    cuello: tuple[float, float]
    hombro_izq: tuple[float, float]
    hombro_der: tuple[float, float]
    cadera: tuple[float, float]
    pies: float                     # fila del suelo
    alto: float                     # alto de la figura
    partes: dict[str, np.ndarray] = field(default_factory=dict, repr=False)


def partes_por_proporciones(mascara: np.ndarray, imagen: np.ndarray | None = None) -> Esqueleto | None:
    """Divide una silueta humanoide (de frente, de espalda o de lado) en partes.

    Pasos, todos sobre el perfil de anchos de la silueta:

    1. **Cuello**: entre el 8 % y el 35 % de la altura, la fila más estrecha
       comparada con lo más ancho que tiene encima (así una punta de sombrero
       o una antena no cuentan). Lo que queda encima es la cabeza.
    2. **Entrepierna**: la primera fila, por debajo del 40 %, en la que la
       columna central queda vacía (hueco entre las piernas). Si no la hay
       (falda, vista lateral) se usa la proporción típica del 52 %.
    3. **Tronco**: entre cuello y entrepierna, el tramo continuo que contiene
       el centro y cuyo ancho no supera al de la cadera (ni el 30 % de la
       altura, por si hay capa o falda). Lo que sobresale son los brazos.
    4. **Piernas** bajo la entrepierna, con el último 6 % como pies.

    Si se pasa ``imagen`` y los brazos están pegados al cuerpo (la silueta no
    los separa), busca en cada fila del tronco la primera línea vertical de
    contraste a cada lado del centro, que suele ser el contorno entre brazo y
    tronco. Solo se usa si la mayoría de las filas coinciden.

    Devuelve ``None`` si la máscara está vacía.
    """
    dentro = np.asarray(mascara) > 0.5
    ys, xs = np.nonzero(dentro)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    alto_fig = y1 - y0
    filas = np.arange(dentro.shape[0])
    anchos = dentro.sum(axis=1).astype(np.float32)
    cx = float(np.median(xs))

    def fila(fraccion: float) -> int:
        return int(round(y0 + fraccion * alto_fig))

    # 1. Cuello: entre el 8 % y el 35 % de la altura, la fila más estrecha en
    #    proporción a lo más ancho que tiene encima (la cabeza). Así no se
    #    confunde con la punta de un sombrero, una antena o un penacho, que
    #    son estrechos pero no tienen nada más ancho encima.
    anchos_s = np.convolve(anchos, np.ones(3) / 3, mode="same")
    a, b = fila(0.08), max(fila(0.35), fila(0.08) + 1)
    maximo_encima = np.maximum.accumulate(anchos_s[y0:b])[a - y0:]
    y_cuello = a + int(np.argmin(anchos_s[a:b] / np.maximum(maximo_encima, 1)))

    # 2. Entrepierna: la columna central se vacía.
    banda = max(1, int(round(dentro.shape[1] * 0.01)))
    centro = dentro[:, max(0, int(cx) - banda):int(cx) + banda + 1].mean(axis=1) > 0.5
    candidatas = [y for y in range(fila(0.40), y1) if not centro[y]]
    y_entre = candidatas[0] if candidatas else fila(0.52)

    # 3. Ancho del tronco: el de la cadera (justo encima de la entrepierna).
    def tramo_central(y: int) -> tuple[int, int]:
        fila_y = dentro[y]
        c = int(cx)
        if not fila_y[c]:
            return c, c
        izq = c - int(np.argmin(fila_y[c::-1])) if not fila_y[:c + 1].all() else 0
        der = c + int(np.argmin(fila_y[c:])) if not fila_y[c:].all() else dentro.shape[1]
        return izq, der

    muestras = [tramo_central(y) for y in range(max(y_cuello + 1, y_entre - max(2, alto_fig // 20)), y_entre)]
    muestras = [(i, d) for i, d in muestras if d > i]
    if muestras:
        izq = float(np.median([m[0] for m in muestras]))
        der = float(np.median([m[1] for m in muestras]))
    else:
        mitad = 0.18 * alto_fig
        izq, der = cx - mitad, cx + mitad
    # Una capa, una falda o un vestido ensanchan la cadera y se comerían los
    # brazos: el tronco no pasa del 30 % de la altura de la figura.
    mitad_max = 0.15 * alto_fig
    izq, der = max(izq, cx - mitad_max), min(der, cx + mitad_max)
    margen = 0.015 * alto_fig
    if imagen is not None:
        y_a = int(y_cuello + 0.25 * (y_entre - y_cuello))
        izq, der = _bordes_del_tronco(imagen, dentro, cx, y_a, y_entre, alto_fig, izq, der)
    tronco_x = (izq - margen, der + margen)

    columnas = np.arange(dentro.shape[1])[None, :]
    en_tronco = (columnas >= tronco_x[0]) & (columnas < tronco_x[1])
    fila_col = filas[:, None]
    cabeza = dentro & (fila_col < y_cuello)
    entre = (fila_col >= y_cuello) & (fila_col < y_entre)
    torso = dentro & entre & en_tronco
    brazos = dentro & (fila_col >= y_cuello) & ~en_tronco
    y_pies = fila(0.94)
    piernas = dentro & (fila_col >= y_entre) & en_tronco & (fila_col < y_pies)
    pies = dentro & (fila_col >= y_pies) & en_tronco
    # Brazos que cuelgan por debajo de la entrepierna fuera del ancho de las piernas.
    brazos &= ~pies

    # Hombros: el borde del tronco a la altura del 20 % del tramo cuello-entrepierna.
    y_hombro = y_cuello + 0.2 * (y_entre - y_cuello)
    i_h, d_h = tramo_central(int(y_hombro))
    if d_h > i_h:
        izq, der = max(izq, float(i_h)), min(der, float(d_h))
    return Esqueleto(
        cuello=(cx, float(y_cuello)),
        hombro_izq=(float(izq), y_hombro),
        hombro_der=(float(der), y_hombro),
        cadera=(cx, float(y_entre)),
        pies=float(y1),
        alto=float(alto_fig),
        partes={"cabeza": cabeza, "torso": torso, "brazos": brazos,
                "piernas": piernas, "pies": pies},
    )


def _bordes_del_tronco(imagen: np.ndarray, dentro: np.ndarray, cx: float, y_a: int, y_b: int,
                       alto_fig: float, izq: float, der: float,
                       umbral: float = 24.0, acuerdo: float = 0.6) -> tuple[float, float]:
    """Estrecha el tronco hasta el contorno interior entre brazo y cuerpo, si lo hay."""
    if y_b - y_a < 4:
        return izq, der
    luz = imagen[y_a:y_b, :, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    borde = np.abs(np.diff(luz, axis=1))                   # contraste horizontal
    borde *= dentro[y_a:y_b, 1:] & dentro[y_a:y_b, :-1]    # solo dentro de la silueta
    minimo = int(cx + 0.06 * alto_fig)
    tol = 0.02 * alto_fig
    resultado = [izq, der]
    for lado, limite in ((-1, izq), (1, der)):
        if lado < 0:
            cols = np.arange(int(cx - 0.06 * alto_fig), int(limite), -1)
        else:
            cols = np.arange(minimo, int(limite))
        cols = cols[(cols >= 0) & (cols < borde.shape[1])]
        if len(cols) == 0:
            continue
        fuertes = borde[:, cols] > umbral
        tiene = fuertes.any(axis=1)
        if tiene.mean() < acuerdo:
            continue
        primeras = cols[np.argmax(fuertes[tiene], axis=1)].astype(np.float32)
        mediana = float(np.median(primeras))
        if np.mean(np.abs(primeras - mediana) <= tol) * tiene.mean() >= acuerdo:
            resultado[0 if lado < 0 else 1] = mediana + (1 if lado < 0 else 0)
    return resultado[0], resultado[1]


# ---------------------------------------------------------------- texturas

def mapa_de_normales(relieve: np.ndarray, fuerza: float = 4.0) -> np.ndarray:
    """Mapa de normales RGB (convención OpenGL, verde hacia arriba) de un relieve.

    ``fuerza`` es la altura, en píxeles, que corresponde a un relieve de 1.
    """
    h = relieve.astype(np.float32) * fuerza
    gy, gx = np.gradient(h)
    nx, ny, nz = -gx, gy, np.ones_like(h)
    norma = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    n = np.stack([nx, ny, nz], axis=-1) / norma[..., None]
    return np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)


def rellenar_bordes(rgba: np.ndarray, pasos: int = 8) -> np.ndarray:
    """Extiende el color de los píxeles opacos ``pasos`` píxeles hacia el fondo.

    El canal alfa no cambia; solo el RGB de los píxeles transparentes, para que
    el filtrado y los mipmaps no mezclen el borde con negro ("edge padding").
    """
    rgb = rgba[..., :3].astype(np.float32)
    lleno = rgba[..., 3] > 0
    resultado = rgb.copy()
    for _ in range(pasos):
        if lleno.all():
            break
        suma = np.zeros_like(rgb)
        cuenta = np.zeros(lleno.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            vecino = _desplazar(lleno, dy, dx, False)
            suma += _desplazar(resultado, dy, dx, 0) * vecino[..., None]
            cuenta += vecino
        nuevos = ~lleno & (cuenta > 0)
        resultado[nuevos] = suma[nuevos] / cuenta[nuevos][:, None]
        lleno = lleno | nuevos
    salida = rgba.copy()
    salida[..., :3] = np.clip(resultado + 0.5, 0, 255).astype(np.uint8)
    return salida


def igualar_color(imagen: np.ndarray, referencia: np.ndarray, fuerza: float = 1.0,
                  mascara: np.ndarray | None = None,
                  mascara_ref: np.ndarray | None = None) -> np.ndarray:
    """Acerca media y desviación de cada canal de ``imagen`` a las de ``referencia``.

    Solo cuenta los píxeles de las máscaras (el sujeto). ``fuerza`` en [0, 1].
    """
    if fuerza <= 0:
        return imagen
    img = imagen[..., :3].astype(np.float32)
    ref = referencia[..., :3].astype(np.float32)
    sel = (mascara > 0.5) if mascara is not None else np.ones(img.shape[:2], bool)
    sel_ref = (mascara_ref > 0.5) if mascara_ref is not None else np.ones(ref.shape[:2], bool)
    if sel.sum() < 10 or sel_ref.sum() < 10:
        return imagen
    m, s = img[sel].mean(0), img[sel].std(0) + 1e-3
    mr, sr = ref[sel_ref].mean(0), ref[sel_ref].std(0) + 1e-3
    corregida = (img - m) * (sr / s) + mr
    mezcla = img + fuerza * (corregida - img)
    salida = imagen.copy()
    salida[..., :3] = np.clip(mezcla + 0.5, 0, 255).astype(np.uint8)
    return salida
