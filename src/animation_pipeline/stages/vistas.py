"""Etapa 2: vistas del sujeto (frente, lados, espalda).

Backends (``vistas.backend``):

* ``hoja``: corta una hoja de personaje (varias vistas en fila) en imágenes
  separadas. Sin modelo extra; la consistencia entre vistas depende de la
  generación. Con una imagen de entrada propia solo corta si
  ``entrada_es_hoja: true``; si no, la usa entera como vista frontal.
* ``qwen-edit``: parte de la vista frontal y genera cada ángulo con
  Qwen-Image-Edit-2511 (Apache 2.0) y el LoRA "Multiple Angles" (Apache 2.0).
  Más consistente, pero es un modelo de 20 B: necesita GGUF Q4 o más VRAM.
* ``ninguno``: solo la imagen de entrada como vista ``frente``.

Al final, ``ctx.imagen`` pasa a ser la vista frontal, que es la que se anima.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ._difusores import cargar_pipeline, generador
from .base import Contexto, Etapa
from .carga import ajustar_tamano

ANGULOS_QWEN = {
    "frente": "front view", "derecha": "right side view", "espalda": "back view",
    "izquierda": "left side view", "tres_cuartos": "front-right quarter view",
}


def mascara_por_color_de_fondo(imagen: np.ndarray, tolerancia: float = 30.0) -> np.ndarray:
    """Primer plano = píxeles que se alejan del color de las esquinas."""
    alto, ancho = imagen.shape[:2]
    m = max(2, min(alto, ancho) // 50)
    esquinas = np.concatenate([imagen[:m, :m].reshape(-1, 3), imagen[:m, -m:].reshape(-1, 3),
                               imagen[-m:, :m].reshape(-1, 3), imagen[-m:, -m:].reshape(-1, 3)])
    fondo = np.median(esquinas, axis=0)
    distancia = np.linalg.norm(imagen.astype(np.float32) - fondo, axis=-1)
    return distancia > tolerancia


def cortar_hoja(imagen: np.ndarray, n: int, tolerancia: float = 30.0) -> list[np.ndarray]:
    """Divide una hoja con ``n`` vistas en fila buscando las columnas de fondo entre ellas.

    Si no encuentra ``n`` bloques separados, corta en ``n`` columnas iguales.
    """
    alto, ancho = imagen.shape[:2]
    if n <= 1:
        return [imagen]
    ocupado = mascara_por_color_de_fondo(imagen, tolerancia).mean(axis=0) > 0.01
    bloques, inicio = [], None
    for x, o in enumerate(list(ocupado) + [False]):
        if o and inicio is None:
            inicio = x
        elif not o and inicio is not None:
            bloques.append((inicio, x))
            inicio = None
    # Une bloques muy pequeños (ruido) y quedarse con los n más anchos.
    bloques = [b for b in bloques if b[1] - b[0] > ancho * 0.02]
    if len(bloques) >= n:
        bloques = sorted(sorted(bloques, key=lambda b: b[1] - b[0], reverse=True)[:n])
        # Corta por el punto medio del hueco entre bloques vecinos.
        cortes = [0] + [(bloques[i][1] + bloques[i + 1][0]) // 2 for i in range(n - 1)] + [ancho]
    else:
        cortes = [round(i * ancho / n) for i in range(n + 1)]
    return [imagen[:, cortes[i]:cortes[i + 1]].copy() for i in range(n)]


def _vistas_qwen(ctx: Contexto, opciones: dict, nombres: list[str]) -> dict[str, np.ndarray]:
    pipe = cargar_pipeline(
        "QwenImageEditPlusPipeline", opciones.get("modelo") or "Qwen/Qwen-Image-Edit-2511",
        ctx.dispositivo, clase_transformer="QwenImageTransformer2DModel",
        gguf=opciones.get("gguf"), descarga_cpu=opciones.get("descarga_cpu", "modelo"),
        lora=opciones.get("lora", "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"),
        lora_escala=float(opciones.get("lora_escala", 0.9)),
    )
    frente = Image.fromarray(ctx.imagen)
    vistas = {"frente": ctx.imagen}
    for nombre in nombres:
        if nombre == "frente":
            continue
        angulo = ANGULOS_QWEN.get(nombre, nombre)
        prompt = f"<sks> {angulo} eye-level shot medium shot"
        salida = pipe(
            image=[frente], prompt=prompt, negative_prompt=" ",
            true_cfg_scale=float(opciones.get("guia", 4.0)),
            num_inference_steps=int(opciones.get("pasos", 40)),
            generator=generador(opciones.get("semilla")),
        ).images[0]
        vistas[nombre] = np.asarray(salida.convert("RGB"), dtype=np.uint8)
    return vistas


class Vistas(Etapa):
    nombre = "vistas"

    def _es_hoja(self, ctx: Contexto) -> bool:
        """La imagen es una hoja si se generó en modo hoja o si se indica en la configuración."""
        if ctx.extra.get("modo_generacion") is not None:
            return ctx.extra["modo_generacion"] == "hoja"
        return bool(self.opciones.get("entrada_es_hoja", False))

    def ejecutar(self, ctx: Contexto) -> None:
        if ctx.imagen is None:
            raise RuntimeError("La etapa de vistas necesita una imagen")
        backend = self.opciones.get("backend", "ninguno")
        nombres = list(ctx.extra.get("vistas_pedidas") or
                       self.opciones.get("vistas", ["frente", "derecha", "espalda", "izquierda"]))

        if backend == "ninguno":
            ctx.vistas = {"frente": ctx.imagen}
        elif backend == "hoja" and not self._es_hoja(ctx):
            # Una foto normal no es una hoja de vistas: se usa entera como frente.
            ctx.vistas = {"frente": ctx.imagen}
        elif backend == "hoja":
            trozos = cortar_hoja(ctx.imagen, len(nombres), float(self.opciones.get("tolerancia", 30)))
            ctx.vistas = dict(zip(nombres, trozos))
            ctx.extra["hoja"] = ctx.imagen
        elif backend == "qwen-edit":
            ctx.vistas = _vistas_qwen(ctx, self.opciones, nombres)
        else:
            raise ValueError(f"Backend de vistas desconocido: {backend!r} (hoja | qwen-edit | ninguno)")

        frente = ctx.vistas.get("frente", next(iter(ctx.vistas.values())))
        ctx.imagen = ajustar_tamano(frente, int(self.opciones.get("resolucion_max", 768)))
