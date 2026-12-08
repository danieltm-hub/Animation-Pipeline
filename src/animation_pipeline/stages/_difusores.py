"""Carga común de pipelines de ``diffusers`` con descarga a CPU y GGUF opcional."""

from __future__ import annotations

_cache: dict[tuple, object] = {}


def cargar_pipeline(clase_pipeline: str, modelo: str, dispositivo: str, *,
                    clase_transformer: str | None = None, gguf: str | None = None,
                    descarga_cpu: str = "modelo", lora: str | None = None,
                    lora_escala: float = 1.0, extra: str = "difusion"):
    """Carga (y guarda en caché) un pipeline de diffusers.

    * ``gguf``: ruta o URL a un archivo GGUF cuantizado del transformer.
    * ``descarga_cpu``: ``modelo`` (cada parte va a la GPU solo cuando se usa),
      ``secuencial`` (mínima VRAM, más lento) o ``ninguna``.
    * ``lora``: repositorio o ruta de un LoRA que se fusiona al cargar.
    """
    clave = (clase_pipeline, modelo, dispositivo, gguf, descarga_cpu, lora, lora_escala)
    if clave in _cache:
        return _cache[clave]
    try:
        import diffusers
        import torch
    except ImportError as e:
        raise RuntimeError(
            f"Esta etapa necesita diffusers y accelerate. Instala con: pip install -e '.[ia,{extra}]'."
        ) from e

    dtype = torch.bfloat16 if dispositivo != "cpu" else torch.float32
    componentes = {}
    if gguf:
        clase_t = getattr(diffusers, clase_transformer)
        componentes["transformer"] = clase_t.from_single_file(
            gguf,
            quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=dtype),
            config=modelo, subfolder="transformer", torch_dtype=dtype,
        )
    pipe = getattr(diffusers, clase_pipeline).from_pretrained(modelo, torch_dtype=dtype, **componentes)
    if lora:
        pipe.load_lora_weights(lora)
        pipe.fuse_lora(lora_scale=lora_escala)

    if dispositivo == "cuda" and descarga_cpu == "secuencial":
        pipe.enable_sequential_cpu_offload()
    elif dispositivo == "cuda" and descarga_cpu == "modelo":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(dispositivo)
    _cache[clave] = pipe
    return pipe


def generador(semilla):
    if semilla is None:
        return None
    import torch

    return torch.Generator(device="cpu").manual_seed(int(semilla))
