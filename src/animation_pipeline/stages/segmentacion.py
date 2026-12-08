"""Etapa 5: separación del sujeto principal y el fondo.

Produce ``ctx.mascara`` (float en [0, 1], 1 = sujeto). El nivel ligero la usa
para mover el sujeto como una capa aparte y rellenar el fondo que queda detrás.

Backends:

* ``birefnet``: BiRefNet (MIT) vía ``transformers``; recorte fino del sujeto.
* ``umbral``: corta el propio mapa de profundidad (lo más cercano es el
  sujeto). No usa modelo extra; los bordes son más toscos.
* ``color``: procedural, sin IA. Todo lo que se aleja del color de las
  esquinas es sujeto. Bordes limpios con fondo liso (imágenes generadas).
* ``ninguno``: no genera máscara.

Opción ``inflado`` (0 a 1, procedural): con la máscara ya calculada, suma a la
profundidad un relieve redondeado de la silueta. Corrige el aspecto de
"recorte de cartón" que dejan los modelos de profundidad en personajes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image

from .base import Contexto, Etapa
from .profundidad import suavizar

_cache_modelos: dict[tuple[str, str], object] = {}
_MEDIA_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DESV_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _backend_umbral(ctx: Contexto, opciones: dict) -> np.ndarray:
    if ctx.profundidad is None:
        raise RuntimeError("El backend 'umbral' necesita el mapa de profundidad")
    corte = float(np.quantile(ctx.profundidad, float(opciones.get("percentil", 0.7))))
    mascara = (ctx.profundidad >= corte).astype(np.float32)
    return np.clip(suavizar(mascara, 1.5), 0.0, 1.0)


def mascara_birefnet(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    """Máscara del sujeto principal de ``imagen`` con BiRefNet (float en [0, 1])."""
    try:
        import torch
        from transformers import AutoModelForImageSegmentation
    except ImportError as e:
        raise RuntimeError(
            "El backend 'birefnet' necesita PyTorch, transformers, timm y kornia. "
            "Instala con: pip install -e '.[ia]'  (o usa segmentacion.backend: umbral)."
        ) from e

    modelo = opciones.get("modelo") or "ZhengPeng7/BiRefNet"
    clave = (modelo, dispositivo)
    if clave not in _cache_modelos:
        # BiRefNet publica su arquitectura como código en Hugging Face.
        red = AutoModelForImageSegmentation.from_pretrained(modelo, trust_remote_code=True)
        _cache_modelos[clave] = red.to(dispositivo).eval()
    red = _cache_modelos[clave]

    lado = int(opciones.get("resolucion", 1024))
    img = Image.fromarray(imagen).resize((lado, lado), Image.Resampling.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - _MEDIA_IMAGENET) / _DESV_IMAGENET
    tensor = torch.from_numpy(x.transpose(2, 0, 1))[None].to(dispositivo)
    with torch.inference_mode():
        pred = red(tensor)[-1].sigmoid()[0, 0].float().cpu().numpy()

    alto, ancho = imagen.shape[:2]
    return np.asarray(Image.fromarray(pred).resize((ancho, alto), Image.Resampling.BILINEAR),
                      dtype=np.float32).clip(0.0, 1.0)


def _backend_color(ctx: Contexto, opciones: dict) -> np.ndarray:
    from .vistas import mascara_por_color_de_fondo

    mascara = mascara_por_color_de_fondo(ctx.imagen, float(opciones.get("tolerancia", 30)))
    return np.clip(suavizar(mascara.astype(np.float32), 0.7), 0.0, 1.0)


def _backend_birefnet(ctx: Contexto, opciones: dict) -> np.ndarray:
    return mascara_birefnet(ctx.imagen, opciones, ctx.dispositivo)


BACKENDS: dict[str, Callable[[Contexto, dict], np.ndarray]] = {
    "birefnet": _backend_birefnet,
    "umbral": _backend_umbral,
    "color": _backend_color,
}


class Segmentacion(Etapa):
    nombre = "segmentacion"

    def ejecutar(self, ctx: Contexto) -> None:
        backend = self.opciones.get("backend", "ninguno")
        if backend in (None, "ninguno"):
            ctx.mascara = None
            return
        if ctx.imagen is None:
            raise RuntimeError("La segmentación necesita una imagen cargada")
        if backend not in BACKENDS:
            raise ValueError(f"Backend de segmentación desconocido: {backend!r}. "
                             f"Disponibles: ninguno, {', '.join(BACKENDS)}")
        ctx.mascara = BACKENDS[backend](ctx, self.opciones)

        peso = float(self.opciones.get("inflado", 0.0))
        if peso > 0 and ctx.profundidad is not None:
            ctx.profundidad = inflar_profundidad(ctx.profundidad, ctx.mascara, peso)


def inflar_profundidad(profundidad: np.ndarray, mascara: np.ndarray, peso: float) -> np.ndarray:
    """Abomba el sujeto en el mapa de profundidad según el relieve de su silueta."""
    from ..procedural import inflar
    from .profundidad import normalizar

    relieve = inflar(mascara)
    sujeto = mascara > 0.5
    if not sujeto.any():
        return profundidad
    # El relieve ocupa como mucho un tercio del rango de profundidad del sujeto al fondo.
    rango = max(float(profundidad[sujeto].mean() - profundidad[~sujeto].mean()), 0.1) if (~sujeto).any() else 0.3
    return normalizar(profundidad + peso * rango * relieve)
