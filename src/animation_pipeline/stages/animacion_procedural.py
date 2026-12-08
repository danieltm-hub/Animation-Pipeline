"""Animación procedural del personaje (sin IA).

Combina dos cosas, ambas en NumPy y en bucle perfecto:

* **Movimiento del personaje**: deforma la capa del sujeto con funciones
  periódicas. Respira (se estira y ensancha el tronco con los pies fijos), se
  balancea desde los tobillos, rebota, mueve la cabeza alrededor del cuello y
  balancea los brazos alrededor de los hombros. Los puntos de giro salen de
  :func:`~animation_pipeline.procedural.partes_por_proporciones`.
* **Movimiento de cámara**: el mismo parallax 2.5D del backend ``parallax``,
  con el fondo rellenado detrás del sujeto.

Con todas las amplitudes del personaje a 0 el resultado es igual al parallax.
"""

from __future__ import annotations

import math

import numpy as np

from ..procedural import Esqueleto, partes_por_proporciones, suave
from .animacion import (_a_uint8, _coordenadas, _desenfoque_caja, _muestrear_bilineal, _trayectoria,
                        profundidad_extendida, rellenar)
from .base import Contexto

PERSONAJE_POR_DEFECTO = {
    "respirar": 0.012,   # estiramiento vertical máximo (fracción de la altura)
    "balanceo": 0.015,   # desplazamiento lateral de la cabeza (fracción de la altura)
    "rebote": 0.0,       # salto vertical (fracción de la altura)
    "cabeza": 3.0,       # giro de la cabeza (grados)
    "brazos": 4.0,       # balanceo de los brazos (grados)
}


def _peso_suave(zona: np.ndarray, radio: int) -> np.ndarray:
    """Máscara de influencia con bordes suaves, algo más ancha que la zona."""
    if not zona.any():
        return np.zeros(zona.shape, dtype=np.float32)
    ancha = _desenfoque_caja(zona.astype(np.float32), radio) > 0.01
    return np.clip(suave(ancha.astype(np.float32), max(1, radio // 2)), 0, 1)


def _giro(xs: np.ndarray, ys: np.ndarray, pivote: tuple[float, float],
          grados: float) -> tuple[np.ndarray, np.ndarray]:
    """Desplazamiento (origen - destino) de girar ``grados`` alrededor de ``pivote``."""
    a = -math.radians(grados)          # mapeo inverso: del fotograma a la imagen original
    px, py = pivote
    rx, ry = xs - px, ys - py
    return (px + rx * math.cos(a) - ry * math.sin(a) - xs,
            py + rx * math.sin(a) + ry * math.cos(a) - ys)


class Deformador:
    """Precalcula las zonas de influencia y da el campo de deformación de cada fotograma."""

    def __init__(self, esqueleto: Esqueleto, forma: tuple[int, int], personaje: dict):
        self.e = esqueleto
        self.p = {**PERSONAJE_POR_DEFECTO, **(personaje or {})}
        alto, ancho = forma
        self.ys, self.xs = np.mgrid[0:alto, 0:ancho].astype(np.float32)
        radio = max(2, int(esqueleto.alto * 0.03))
        partes = esqueleto.partes
        self.w_cabeza = _peso_suave(partes["cabeza"], radio)
        self.w_tronco = _peso_suave(partes["torso"] | partes["cabeza"], radio)
        cx = esqueleto.cuello[0]
        brazos = partes["brazos"]
        self.w_brazo_izq = _peso_suave(brazos & (self.xs < cx), radio)
        self.w_brazo_der = _peso_suave(brazos & (self.xs >= cx), radio)
        # 0 en los pies y 1 en lo más alto de la figura.
        self.altura = np.clip((esqueleto.pies - self.ys) / max(esqueleto.alto, 1.0), 0, 1)

    def campo(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Desplazamientos (dx, dy) para t en [0, 1): el fotograma toma el píxel (x+dx, y+dy)."""
        e, p = self.e, self.p
        fase = 2 * math.pi * t
        dx = np.zeros_like(self.xs)
        dy = np.zeros_like(self.ys)

        if p["respirar"]:
            s = p["respirar"] * math.sin(fase)
            dy += (self.ys - e.pies) * (1 / (1 + s) - 1)                 # se estira desde los pies
            ancho = 1 + 0.6 * s * self.w_tronco                           # y el tronco se ensancha
            dx += (self.xs - e.cuello[0]) * (1 / ancho - 1)
        if p["balanceo"]:
            dx -= p["balanceo"] * e.alto * math.sin(fase) * self.altura ** 1.5
        if p["rebote"]:
            dy += p["rebote"] * e.alto * (0.5 - 0.5 * math.cos(2 * fase))
        if p["cabeza"]:
            gx, gy = _giro(self.xs, self.ys, e.cuello, p["cabeza"] * math.sin(fase + 0.8))
            dx += gx * self.w_cabeza
            dy += gy * self.w_cabeza
        if p["brazos"]:
            angulo = p["brazos"] * math.sin(fase)
            for peso, hombro, signo in ((self.w_brazo_izq, e.hombro_izq, 1),
                                        (self.w_brazo_der, e.hombro_der, -1)):
                gx, gy = _giro(self.xs, self.ys, hombro, signo * angulo)
                dx += gx * peso
                dy += gy * peso
        return dx, dy


def animar_procedural(ctx: Contexto, opciones: dict) -> tuple[list[np.ndarray], int]:
    from .vistas import mascara_por_color_de_fondo

    fps = int(opciones.get("fps", 24))
    duracion = float(opciones.get("duracion_s", 4.0))
    intensidad = float(opciones.get("intensidad", 0.04))
    movimiento = opciones.get("movimiento", "circulo")
    ciclos = max(1, int(opciones.get("ciclos", 1)))
    n = max(1, round(fps * duracion))

    imagen = ctx.imagen
    alto, ancho = imagen.shape[:2]
    prof = ctx.profundidad if ctx.profundidad is not None else np.zeros((alto, ancho), np.float32)
    mascara = ctx.mascara
    if mascara is None:
        mascara = mascara_por_color_de_fondo(imagen, float(opciones.get("tolerancia", 30))).astype(np.float32)

    esqueleto = partes_por_proporciones(mascara, imagen)
    deformador = Deformador(esqueleto, (alto, ancho), opciones.get("personaje")) if esqueleto else None
    ctx.extra["esqueleto"] = esqueleto

    hueco = _desenfoque_caja((mascara > 0.5).astype(np.float32), 3) > 0.01
    fondo = rellenar(imagen, hueco)
    prof_fondo = rellenar(prof, hueco)
    sujeto = np.concatenate([imagen.astype(np.float32), profundidad_extendida(prof, mascara)[..., None],
                             mascara.astype(np.float32)[..., None]], axis=-1)

    fotogramas = []
    for i in range(n):
        t = i / n
        if deformador is not None:
            ddx, ddy = deformador.campo((t * ciclos) % 1.0)
            capa = _muestrear_bilineal(sujeto, deformador.xs + ddx, deformador.ys + ddy)
        else:
            capa = sujeto
        img_s, prof_s, alfa_s = capa[..., :3], capa[..., 3], capa[..., 4]

        cdx, cdy, zoom = _trayectoria(movimiento, t)
        xf, yf = _coordenadas(prof_fondo, cdx, cdy, zoom, intensidad)
        xs, ys = _coordenadas(prof_s, cdx, cdy, zoom, intensidad)
        capa_fondo = _muestrear_bilineal(fondo, xf, yf)
        capa_sujeto = _muestrear_bilineal(img_s, xs, ys)
        alfa = np.clip(_muestrear_bilineal(alfa_s, xs, ys), 0, 1)[..., None]
        fotogramas.append(_a_uint8(capa_sujeto * alfa + capa_fondo * (1 - alfa)))
    return fotogramas, fps
