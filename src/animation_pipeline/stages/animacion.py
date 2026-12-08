"""Etapa 3: animación 2.5D (parallax) a partir de imagen + profundidad.

Para cada fotograma se mueve una cámara virtual y cada píxel se desplaza en
proporción a su cercanía: lo cercano se mueve más que el fondo, lo que da la
sensación de volumen. Todo se hace con NumPy, sin GPU.
"""

from __future__ import annotations

import math

import numpy as np

from .base import Contexto, Etapa


def _trayectoria(movimiento: str, t: float) -> tuple[float, float, float]:
    """Devuelve (dx, dy, zoom) para t en [0, 1). dx y dy van de -1 a 1."""
    angulo = 2 * math.pi * t
    if movimiento == "circulo":
        return math.cos(angulo), math.sin(angulo) * 0.5, 0.0
    if movimiento == "horizontal":
        return math.sin(angulo), 0.0, 0.0
    if movimiento == "zoom":
        return 0.0, 0.0, (1 - math.cos(angulo)) / 2
    raise ValueError(f"Movimiento desconocido: {movimiento!r} (circulo | horizontal | zoom)")


def _muestrear_bilineal(imagen: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    alto, ancho = imagen.shape[:2]
    x = np.clip(x, 0, ancho - 1)
    y = np.clip(y, 0, alto - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, ancho - 1)
    y1 = np.minimum(y0 + 1, alto - 1)
    wx = (x - x0)[..., None]
    wy = (y - y0)[..., None]
    img = imagen.astype(np.float32)
    arriba = img[y0, x0] * (1 - wx) + img[y0, x1] * wx
    abajo = img[y1, x0] * (1 - wx) + img[y1, x1] * wx
    return np.clip(arriba * (1 - wy) + abajo * wy + 0.5, 0, 255).astype(np.uint8)


def renderizar_fotograma(imagen: np.ndarray, profundidad: np.ndarray,
                         dx: float, dy: float, zoom: float, intensidad: float) -> np.ndarray:
    alto, ancho = profundidad.shape
    ys, xs = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    desplazamiento = intensidad * ancho * profundidad
    cx, cy = ancho / 2, alto / 2
    # El zoom acerca más los objetos cercanos (efecto "dolly").
    escala = 1.0 + zoom * intensidad * 2 * profundidad
    src_x = cx + (xs - cx) / escala - dx * desplazamiento
    src_y = cy + (ys - cy) / escala - dy * desplazamiento
    return _muestrear_bilineal(imagen, src_x, src_y)


class AnimacionParallax(Etapa):
    nombre = "animacion"

    def ejecutar(self, ctx: Contexto) -> None:
        if ctx.imagen is None or ctx.profundidad is None:
            raise RuntimeError("La animación necesita imagen y mapa de profundidad")
        fps = int(self.opciones.get("fps", 24))
        duracion = float(self.opciones.get("duracion_s", 4.0))
        intensidad = float(self.opciones.get("intensidad", 0.04))
        movimiento = self.opciones.get("movimiento", "circulo")

        n = max(1, round(fps * duracion))
        ctx.fotogramas = [
            renderizar_fotograma(ctx.imagen, ctx.profundidad,
                                 *_trayectoria(movimiento, i / n), intensidad)
            for i in range(n)
        ]
        ctx.extra["fps"] = fps
