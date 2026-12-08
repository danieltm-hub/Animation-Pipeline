"""Etapa 4: estimación del mapa de profundidad.

Backends disponibles:

* ``depth-anything-3``: Depth Anything 3 (paquete ``depth_anything_3``, extra
  ``da3``). Recomendado. Small, Base, Mono-Large y Metric-Large son Apache 2.0.
* ``depth-anything-v2``: Depth Anything V2 mediante ``transformers`` (extra
  ``ia``). Alternativa ligera de instalar; usa solo Small, que es Apache 2.0
  (Base y Large son no comerciales).
* ``inflado``: procedural, sin IA. Separa el sujeto por el color del fondo y
  convierte su silueta en un relieve redondeado; el fondo queda como un
  plano inclinado (arriba lejos). Pensado para imágenes generadas con fondo
  liso, como las del paso texto -> imagen.
* ``gradiente``: profundidad sintética (arriba lejos, abajo cerca). No usa IA;
  sirve para probar el pipeline en cualquier máquina.

Para añadir otro modelo, crea una función ``backend(imagen, opciones, dispositivo)``
que devuelva un array float y regístrala en ``BACKENDS``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image

from .base import Contexto, Etapa

_cache_modelos: dict[tuple[str, str], object] = {}


def _backend_gradiente(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    alto, ancho = imagen.shape[:2]
    return np.tile(np.linspace(0.0, 1.0, alto, dtype=np.float32)[:, None], (1, ancho))


def _backend_inflado(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    from ..procedural import inflar
    from .vistas import mascara_por_color_de_fondo

    mascara = mascara_por_color_de_fondo(imagen, float(opciones.get("tolerancia", 30)))
    fondo = _backend_gradiente(imagen, opciones, dispositivo) * 0.5
    if not 0.005 < mascara.mean() < 0.95:
        return fondo                    # sin sujeto claro: solo el plano del fondo
    relieve = inflar(mascara, float(opciones.get("redondez", 1.0)))
    return np.where(mascara, 0.6 + 0.4 * relieve, fondo).astype(np.float32)


def _backend_depth_anything_3(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    try:
        import torch
        from depth_anything_3.api import DepthAnything3
    except ImportError as e:
        raise RuntimeError(
            "El backend 'depth-anything-3' necesita el paquete depth_anything_3. "
            "Instala con: pip install -e '.[ia,da3]'  (o usa el perfil 'sin_ia')."
        ) from e

    modelo = opciones.get("modelo") or "depth-anything/DA3-BASE"
    clave = (modelo, dispositivo)
    if clave not in _cache_modelos:
        _cache_modelos[clave] = DepthAnything3.from_pretrained(modelo).to(device=torch.device(dispositivo))
    red = _cache_modelos[clave]

    pred = red.inference([imagen], process_res=int(opciones.get("resolucion_proceso", 504)))
    distancia = np.asarray(pred.depth[0], dtype=np.float32)
    # DA3 devuelve distancia (más grande = más lejos). La pasamos a cercanía.
    cercania = 1.0 / np.maximum(distancia, 1e-6)
    alto, ancho = imagen.shape[:2]
    if cercania.shape != (alto, ancho):
        cercania = np.asarray(
            Image.fromarray(cercania).resize((ancho, alto), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
    return cercania


def _backend_depth_anything_v2(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError as e:
        raise RuntimeError(
            "El backend 'depth-anything-v2' necesita PyTorch y transformers. "
            "Instala con: pip install -e '.[ia]'  (o usa el perfil 'sin_ia')."
        ) from e

    modelo = opciones.get("modelo") or "depth-anything/Depth-Anything-V2-Small-hf"
    clave = (modelo, dispositivo)
    if clave not in _cache_modelos:
        _cache_modelos[clave] = hf_pipeline("depth-estimation", model=modelo, device=dispositivo)
    estimador = _cache_modelos[clave]

    with torch.inference_mode():
        salida = estimador(Image.fromarray(imagen))
    pred = salida["predicted_depth"]
    if pred.dim() == 2:
        pred = pred[None]
    pred = torch.nn.functional.interpolate(
        pred[None].float(), size=imagen.shape[:2], mode="bicubic", align_corners=False
    )[0, 0]
    # Depth Anything devuelve profundidad inversa relativa: valores altos = cerca.
    return pred.cpu().numpy().astype(np.float32)


BACKENDS: dict[str, Callable[[np.ndarray, dict, str], np.ndarray]] = {
    "gradiente": _backend_gradiente,
    "inflado": _backend_inflado,
    "depth-anything-3": _backend_depth_anything_3,
    "depth-anything-v2": _backend_depth_anything_v2,
}


def normalizar(mapa: np.ndarray) -> np.ndarray:
    mapa = mapa.astype(np.float32)
    minimo, maximo = float(mapa.min()), float(mapa.max())
    if maximo - minimo < 1e-6:
        return np.zeros_like(mapa)
    return (mapa - minimo) / (maximo - minimo)


def suavizar(mapa: np.ndarray, sigma: float) -> np.ndarray:
    """Desenfoque gaussiano separable; reduce bordes duros que causan artefactos."""
    radio = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radio, radio + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    pad = np.pad(mapa, radio, mode="edge")
    filas = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, pad)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, filas)


class EstimacionProfundidad(Etapa):
    nombre = "profundidad"

    def ejecutar(self, ctx: Contexto) -> None:
        if ctx.imagen is None:
            raise RuntimeError("La etapa de profundidad necesita una imagen cargada")
        backend = self.opciones.get("backend", "depth-anything-3")
        if backend not in BACKENDS:
            raise ValueError(f"Backend de profundidad desconocido: {backend!r}. "
                             f"Disponibles: {', '.join(BACKENDS)}")

        mapa = normalizar(BACKENDS[backend](ctx.imagen, self.opciones, ctx.dispositivo))

        radio = float(self.opciones.get("suavizado", 0))
        if radio > 0:
            mapa = normalizar(suavizar(mapa, radio))

        ctx.profundidad = mapa
