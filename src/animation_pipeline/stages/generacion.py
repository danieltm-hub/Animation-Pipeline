"""Etapa 0: generación de la imagen a partir de un texto (opcional).

Solo se ejecuta si se pasa un texto (``--texto``). Usa Z-Image Turbo
(Alibaba Tongyi, Apache 2.0, 6 B parámetros, 8 pasos).

Modos (``generacion.modo``):

* ``hoja``: pide en una sola imagen una hoja de personaje con varias vistas en
  fila (frente, lado, espalda...). La etapa de vistas la corta después.
* ``frente``: pide solo la vista frontal; la etapa de vistas genera el resto
  con Qwen-Image-Edit.

En los dos casos se piden fondo liso y luz plana, para que las vistas se puedan
recortar y usar como texturas.
"""

from __future__ import annotations

import numpy as np

from ._difusores import cargar_pipeline, generador
from .base import Contexto, Etapa

NOMBRES_VISTA_EN = {
    "frente": "front view", "derecha": "right side view", "espalda": "back view",
    "izquierda": "left side view", "tres_cuartos": "three-quarter view",
}

ESTILO_TEXTURA = ("full body, centered, standing in a neutral A-pose, plain flat white background, "
                  "even flat lighting, no shadows, no text, high detail")


def construir_prompt(texto: str, modo: str, vistas: list[str]) -> str:
    if modo == "hoja":
        lista = ", ".join(NOMBRES_VISTA_EN.get(v, v) for v in vistas)
        return (f"character turnaround reference sheet of {texto}. "
                f"{len(vistas)} views side by side in one row from left to right: {lista}. "
                f"Same character, same scale, evenly spaced, not overlapping. {ESTILO_TEXTURA}")
    return f"{texto}, front view. {ESTILO_TEXTURA}"


class GeneracionImagen(Etapa):
    nombre = "generacion"

    def ejecutar(self, ctx: Contexto) -> None:
        if not ctx.texto:
            return
        op = self.opciones
        modo = op.get("modo", "hoja")
        vistas = list(op.get("vistas", ["frente", "derecha", "espalda", "izquierda"]))
        pipe = cargar_pipeline(
            "ZImagePipeline", op.get("modelo") or "Tongyi-MAI/Z-Image-Turbo", ctx.dispositivo,
            clase_transformer="ZImageTransformer2DModel", gguf=op.get("gguf"),
            descarga_cpu=op.get("descarga_cpu", "modelo"),
        )
        if modo == "hoja":
            alto = int(op.get("alto", 768))
            ancho = int(op.get("ancho_por_vista", 512)) * len(vistas)
        else:
            alto, ancho = int(op.get("alto", 1024)), int(op.get("ancho", 1024))
        # Las dimensiones deben ser múltiplos de 16.
        alto, ancho = alto // 16 * 16, ancho // 16 * 16

        prompt = construir_prompt(ctx.texto, modo, vistas)
        ctx.extra["prompt_generacion"] = prompt
        imagen = pipe(
            prompt=prompt, height=alto, width=ancho,
            num_inference_steps=int(op.get("pasos", 9)),
            guidance_scale=float(op.get("guia", 0.0)),
            generator=generador(op.get("semilla")),
        ).images[0]
        ctx.imagen = np.asarray(imagen.convert("RGB"), dtype=np.uint8)
        ctx.extra["modo_generacion"] = modo
        ctx.extra["vistas_pedidas"] = vistas
