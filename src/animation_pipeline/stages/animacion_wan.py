"""Backend de animación con Wan 2.2 (Alibaba, Apache 2.0) vía ``diffusers``.

* Nivel medio: ``Wan-AI/Wan2.2-TI2V-5B-Diffusers`` (5 B parámetros).
* Nivel alto: ``Wan-AI/Wan2.2-I2V-A14B-Diffusers`` (14 B, dos expertos). Para
  que quepa en 12-16 GB de VRAM se pueden indicar archivos GGUF cuantizados
  (Q4/Q5) de los dos expertos en ``gguf_transformer`` y ``gguf_transformer_2``.

Necesita el extra ``difusion`` y una GPU NVIDIA. En CPU funciona, pero tarda horas.
"""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from .base import Contexto

log = logging.getLogger(__name__)
_cache: dict[tuple, object] = {}

NEGATIVO_POR_DEFECTO = (
    "blurry, low quality, distorted, deformed, static, watermark, text, "
    "extra limbs, flickering, jpeg artifacts"
)


def _cargar(opciones: dict, dispositivo: str):
    try:
        import torch
        from diffusers import (AutoencoderKLWan, GGUFQuantizationConfig,
                               WanImageToVideoPipeline, WanTransformer3DModel)
    except ImportError as e:
        raise RuntimeError(
            "El backend 'wan2.2' necesita diffusers, accelerate y gguf. "
            "Instala con: pip install -e '.[ia,difusion,video]'."
        ) from e

    modelo = opciones.get("modelo") or "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    gguf_1 = opciones.get("gguf_transformer")
    gguf_2 = opciones.get("gguf_transformer_2")
    descarga = opciones.get("descarga_cpu", "modelo")
    clave = (modelo, gguf_1, gguf_2, descarga, dispositivo)
    if clave in _cache:
        return _cache[clave]

    dtype = torch.bfloat16 if dispositivo != "cpu" else torch.float32
    componentes = {
        # La VAE de Wan se recomienda en float32.
        "vae": AutoencoderKLWan.from_pretrained(modelo, subfolder="vae", torch_dtype=torch.float32),
    }
    for nombre, ruta in (("transformer", gguf_1), ("transformer_2", gguf_2)):
        if ruta:
            componentes[nombre] = WanTransformer3DModel.from_single_file(
                ruta,
                quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                config=modelo, subfolder=nombre, torch_dtype=dtype,
            )
    pipe = WanImageToVideoPipeline.from_pretrained(modelo, torch_dtype=dtype, **componentes)

    if dispositivo == "cuda" and descarga == "secuencial":
        pipe.enable_sequential_cpu_offload()   # mínima VRAM, mucho más lento
    elif dispositivo == "cuda" and descarga == "modelo":
        pipe.enable_model_cpu_offload()        # mueve cada parte a la GPU solo cuando se usa
    else:
        pipe.to(dispositivo)
    _cache[clave] = pipe
    return pipe


def _tamano(pipe, alto: int, ancho: int, area_max: int) -> tuple[int, int]:
    """Ajusta al área máxima conservando la proporción, en múltiplos válidos."""
    paso = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    proporcion = alto / ancho
    h = max(paso, round(np.sqrt(area_max * proporcion)) // paso * paso)
    w = max(paso, round(np.sqrt(area_max / proporcion)) // paso * paso)
    return int(h), int(w)


def _a_uint8(fotograma) -> np.ndarray:
    f = np.asarray(fotograma)
    if f.dtype != np.uint8:
        f = np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8)
    return f


def animar_wan(ctx: Contexto, opciones: dict) -> tuple[list[np.ndarray], int]:
    import torch

    if ctx.dispositivo == "cpu":
        log.warning("Wan 2.2 en CPU puede tardar horas; se recomienda una GPU NVIDIA.")
    pipe = _cargar(opciones, ctx.dispositivo)

    fps = int(opciones.get("fps", 16))
    # Wan exige 4k + 1 fotogramas.
    n = max(5, round(fps * float(opciones.get("duracion_s", 5.0))))
    n = (n - 1) // 4 * 4 + 1

    alto, ancho = _tamano(pipe, *ctx.imagen.shape[:2], int(opciones.get("area_max", 480 * 832)))
    imagen = Image.fromarray(ctx.imagen).resize((ancho, alto), Image.Resampling.LANCZOS)

    semilla = opciones.get("semilla")
    generador = None
    if semilla is not None:
        generador = torch.Generator(device="cpu").manual_seed(int(semilla))

    salida = pipe(
        image=imagen,
        prompt=opciones.get("prompt") or "",
        negative_prompt=opciones.get("prompt_negativo") or NEGATIVO_POR_DEFECTO,
        height=alto,
        width=ancho,
        num_frames=n,
        guidance_scale=float(opciones.get("guia", 5.0)),
        num_inference_steps=int(opciones.get("pasos", 40)),
        generator=generador,
    )
    return [_a_uint8(f) for f in salida.frames[0]], fps
