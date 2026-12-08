"""Etapa 6: animación.

Backends:

* ``parallax`` (nivel ligero): mueve una cámara virtual y desplaza cada píxel
  según su cercanía, así lo cercano se mueve más que el fondo. Si hay máscara
  del sujeto, el sujeto se mueve como una capa aparte sobre un fondo con el
  hueco rellenado. Solo NumPy, sin GPU, tarda segundos.
* ``procedural`` (nivel ligero): el parallax anterior más movimiento del
  propio personaje (respirar, balancearse, cabeza y brazos), sin IA. Ver
  :mod:`animacion_procedural`.
* ``wan2.2`` (niveles medio y alto): genera vídeo nuevo con Wan 2.2. Ver
  :mod:`animacion_wan`.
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


def _muestrear_bilineal(datos: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Muestrea ``datos`` (alto, ancho[, canales]) en coordenadas no enteras."""
    alto, ancho = datos.shape[:2]
    x = np.clip(x, 0, ancho - 1)
    y = np.clip(y, 0, alto - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, ancho - 1)
    y1 = np.minimum(y0 + 1, alto - 1)
    wx, wy = x - x0, y - y0
    if datos.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]
    d = datos.astype(np.float32)
    arriba = d[y0, x0] * (1 - wx) + d[y0, x1] * wx
    abajo = d[y1, x0] * (1 - wx) + d[y1, x1] * wx
    return arriba * (1 - wy) + abajo * wy


def _coordenadas(profundidad: np.ndarray, dx: float, dy: float, zoom: float,
                 intensidad: float) -> tuple[np.ndarray, np.ndarray]:
    alto, ancho = profundidad.shape
    ys, xs = np.mgrid[0:alto, 0:ancho].astype(np.float32)
    desplazamiento = intensidad * ancho * profundidad
    cx, cy = ancho / 2, alto / 2
    # El zoom acerca más los objetos cercanos (efecto "dolly").
    escala = 1.0 + zoom * intensidad * 2 * profundidad
    return (cx + (xs - cx) / escala - dx * desplazamiento,
            cy + (ys - cy) / escala - dy * desplazamiento)


def _a_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def renderizar_fotograma(imagen: np.ndarray, profundidad: np.ndarray,
                         dx: float, dy: float, zoom: float, intensidad: float) -> np.ndarray:
    xs, ys = _coordenadas(profundidad, dx, dy, zoom, intensidad)
    return _a_uint8(_muestrear_bilineal(imagen, xs, ys))


def _desenfoque_caja(x: np.ndarray, radio: int) -> np.ndarray:
    """Media en una ventana cuadrada, con sumas acumuladas (rápido a cualquier radio)."""
    pad = [(radio + 1, radio), (radio + 1, radio)] + [(0, 0)] * (x.ndim - 2)
    c = np.pad(x, pad, mode="edge").cumsum(0).cumsum(1)
    n = 2 * radio + 1
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return s / (n * n)


def rellenar(datos: np.ndarray, hueco: np.ndarray) -> np.ndarray:
    """Rellena ``hueco`` (bool) promediando lo que lo rodea a escalas crecientes.

    Es un relleno sencillo, sin IA: deja una mancha difuminada donde estaba el
    sujeto. Un modelo de inpainting (p. ej. LaMa) daría mejor resultado.
    """
    d = datos.astype(np.float32)
    peso = (~hueco).astype(np.float32)
    if d.ndim == 3:
        peso = peso[..., None]
    resultado = d.copy()
    pendiente = hueco.copy()
    radio = 2
    while pendiente.any() and radio < max(hueco.shape):
        num = _desenfoque_caja(d * peso, radio)
        den = _desenfoque_caja(peso, radio)
        den2 = den[..., 0] if den.ndim == 3 else den
        listo = pendiente & (den2 > 1e-3)
        resultado[listo] = (num / np.maximum(den, 1e-6))[listo]
        pendiente &= ~listo
        radio *= 2
    if pendiente.any():
        resultado[pendiente] = d[~hueco].mean(axis=0) if (~hueco).any() else 0
    return resultado


def profundidad_extendida(profundidad: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Profundidad del sujeto prolongada hacia fuera de su silueta.

    El parallax lee la profundidad en el píxel de destino. Si fuera del sujeto
    se leyera la del fondo, las partes finas (bastones, antenas, piernas) se
    adelgazarían o desaparecerían al moverse; con la del sujeto se mueven
    enteras.
    """
    dentro = mascara > 0.5
    if not dentro.any() or dentro.all():
        return profundidad
    return rellenar(profundidad, ~dentro)


def animar_parallax(ctx: Contexto, opciones: dict) -> tuple[list[np.ndarray], int]:
    fps = int(opciones.get("fps", 24))
    duracion = float(opciones.get("duracion_s", 4.0))
    intensidad = float(opciones.get("intensidad", 0.04))
    movimiento = opciones.get("movimiento", "circulo")
    n = max(1, round(fps * duracion))
    imagen, prof, mascara = ctx.imagen, ctx.profundidad, ctx.mascara

    if mascara is None:
        return [renderizar_fotograma(imagen, prof, *_trayectoria(movimiento, i / n), intensidad)
                for i in range(n)], fps

    # Con máscara: fondo sin el sujeto (rellenado) + sujeto como capa encima.
    hueco = mascara > 0.5
    hueco = _desenfoque_caja(hueco.astype(np.float32), 3) > 0.01  # margen para el halo
    fondo = rellenar(imagen, hueco)
    prof_fondo = rellenar(prof, hueco)
    prof_sujeto = profundidad_extendida(prof, mascara)
    fotogramas = []
    for i in range(n):
        dx, dy, zoom = _trayectoria(movimiento, i / n)
        xf, yf = _coordenadas(prof_fondo, dx, dy, zoom, intensidad)
        xs, ys = _coordenadas(prof_sujeto, dx, dy, zoom, intensidad)
        capa_fondo = _muestrear_bilineal(fondo, xf, yf)
        capa_sujeto = _muestrear_bilineal(imagen, xs, ys)
        alfa = _muestrear_bilineal(mascara, xs, ys)[..., None]
        fotogramas.append(_a_uint8(capa_sujeto * alfa + capa_fondo * (1 - alfa)))
    return fotogramas, fps


class Animacion(Etapa):
    nombre = "animacion"

    def ejecutar(self, ctx: Contexto) -> None:
        if ctx.imagen is None:
            raise RuntimeError("La animación necesita una imagen cargada")
        backend = self.opciones.get("backend", "parallax")
        if backend == "parallax":
            if ctx.profundidad is None:
                raise RuntimeError("El parallax necesita el mapa de profundidad")
            ctx.fotogramas, fps = animar_parallax(ctx, self.opciones)
        elif backend == "procedural":
            from .animacion_procedural import animar_procedural

            ctx.fotogramas, fps = animar_procedural(ctx, self.opciones)
        elif backend == "wan2.2":
            from .animacion_wan import animar_wan

            ctx.fotogramas, fps = animar_wan(ctx, self.opciones)
        else:
            raise ValueError(f"Backend de animación desconocido: {backend!r} (parallax | procedural | wan2.2)")
        ctx.extra["fps"] = fps


# Nombre anterior, por compatibilidad.
AnimacionParallax = Animacion
