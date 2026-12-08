"""Etapa 1: carga y normalización de la imagen de entrada."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .base import Contexto, Etapa


class CargaImagen(Etapa):
    nombre = "carga"

    def ejecutar(self, ctx: Contexto) -> None:
        if not ctx.ruta_imagen.exists():
            raise FileNotFoundError(f"No existe la imagen: {ctx.ruta_imagen}")
        img = Image.open(ctx.ruta_imagen)
        img = ImageOps.exif_transpose(img).convert("RGB")

        lado_max = int(self.opciones.get("resolucion_max", 768))
        if max(img.size) > lado_max:
            img.thumbnail((lado_max, lado_max), Image.Resampling.LANCZOS)

        # Dimensiones pares: muchos códecs de vídeo las exigen.
        ancho, alto = img.size
        img = img.crop((0, 0, ancho - ancho % 2, alto - alto % 2))
        ctx.imagen = np.asarray(img, dtype=np.uint8)
