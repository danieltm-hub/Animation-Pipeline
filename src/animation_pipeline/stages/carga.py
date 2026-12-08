"""Etapa 1: carga y normalización de la imagen de entrada."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .base import Contexto, Etapa


def ajustar_tamano(imagen: np.ndarray, lado_max: int) -> np.ndarray:
    """Reduce la imagen si su lado mayor pasa de ``lado_max`` y deja dimensiones pares."""
    img = Image.fromarray(imagen)
    if max(img.size) > lado_max:
        img.thumbnail((lado_max, lado_max), Image.Resampling.LANCZOS)
    # Dimensiones pares: muchos códecs de vídeo las exigen.
    ancho, alto = img.size
    img = img.crop((0, 0, ancho - ancho % 2, alto - alto % 2))
    return np.asarray(img, dtype=np.uint8)


class CargaImagen(Etapa):
    """Carga la imagen de entrada. Si la etapa de generación ya creó una, no la toca."""

    nombre = "carga"

    def ejecutar(self, ctx: Contexto) -> None:
        if ctx.imagen is not None:
            return
        if ctx.ruta_imagen is None:
            raise ValueError("Hace falta una imagen de entrada o un texto (--texto) para generarla")
        if not ctx.ruta_imagen.exists():
            raise FileNotFoundError(f"No existe la imagen: {ctx.ruta_imagen}")
        img = ImageOps.exif_transpose(Image.open(ctx.ruta_imagen)).convert("RGB")
        # Una hoja con n vistas en fila se reduce n veces menos, para que cada
        # vista conserve la resolución de trabajo al cortarla.
        lado = int(self.opciones.get("resolucion_max", 768)) * max(1, int(self.opciones.get("vistas_en_hoja", 1)))
        ctx.imagen = ajustar_tamano(np.asarray(img, dtype=np.uint8), lado)
