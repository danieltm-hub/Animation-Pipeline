"""Estado de la interfaz y conversión de resultados a algo que se pueda mostrar.

Nada de este módulo importa Gradio: así se puede probar sin navegador.
"""

from __future__ import annotations

import logging
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from ..config import PipelineConfig, cargar_config
from ..sesion import DESACTUALIZADO, ERROR, HECHO, MANUAL, PENDIENTE, Sesion

ICONOS = {PENDIENTE: "○", HECHO: "✓", DESACTUALIZADO: "↻", MANUAL: "✎", ERROR: "✗"}
MAX_LINEAS_REGISTRO = 400


@dataclass
class EstadoGUI:
    """Todo lo que la interfaz guarda por pestaña del navegador."""

    sesion: Sesion
    ruta_yaml: str | None = None
    registro: list[str] = field(default_factory=list)

    @classmethod
    def nuevo(cls, perfil: str | None = None, ruta_yaml: str | None = None) -> "EstadoGUI":
        return cls(Sesion(cargar_config(perfil, ruta_yaml)), ruta_yaml)

    @property
    def config(self) -> PipelineConfig:
        return self.sesion.config

    def anotar(self, texto: str) -> None:
        self.registro.extend(texto.rstrip().splitlines())
        del self.registro[:-MAX_LINEAS_REGISTRO]

    @contextmanager
    def capturar_registro(self) -> Iterator[None]:
        """Copia en el registro de la interfaz los mensajes del pipeline."""
        manejador = _ManejadorLista(self)
        logger = logging.getLogger("animation_pipeline")
        nivel = logger.level
        logger.addHandler(manejador)
        logger.setLevel(logging.INFO)
        try:
            yield
        finally:
            logger.removeHandler(manejador)
            logger.setLevel(nivel)


class _ManejadorLista(logging.Handler):
    def __init__(self, estado: EstadoGUI):
        super().__init__(logging.INFO)
        self.estado = estado
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.estado.anotar(self.format(record))


# ---------------------------------------------------------------- resúmenes

def tabla_estados(sesion: Sesion) -> list[list[str]]:
    filas = []
    for d in sesion.etapas:
        estado = sesion.estado(d.nombre)
        res = sesion.resultados.get(d.nombre)
        if res and res.opciones is not None:
            estado += f" · {res.duracion:.1f} s"
        filas.append([f"{ICONOS[sesion.estado(d.nombre)]} {d.titulo}", estado])
    return filas


def resumen_entrada(sesion: Sesion) -> str:
    if sesion.texto:
        return f"**Entrada:** texto «{sesion.texto}»"
    if sesion.ruta_imagen:
        return f"**Entrada:** imagen `{sesion.ruta_imagen.name}`"
    return "**Entrada:** ninguna todavía"


def resumen_opciones(opciones: dict[str, Any], max_claves: int = 6) -> str:
    """Las opciones principales de una etapa en una línea."""
    prioritarias = ("backend", "partes_backend", "modelo", "recorte", "modo", "movimiento", "formato")
    claves = [k for k in prioritarias if k in opciones]
    claves += [k for k in opciones if k not in claves and not isinstance(opciones[k], (dict, list))]
    partes = [f"`{k}`: {opciones[k]}" for k in claves[:max_claves]]
    return " · ".join(partes) or "sin opciones"


# ---------------------------------------------------------------- campos -> vista

def a_imagen(mapa: np.ndarray | None) -> np.ndarray | None:
    """Mapa en [0, 1] (profundidad, máscara) a imagen en gris de 8 bits."""
    if mapa is None:
        return None
    return (np.clip(mapa, 0, 1) * 255).astype(np.uint8)


def galeria_vistas(vistas: dict[str, np.ndarray]) -> list[tuple[np.ndarray, str]]:
    return [(v, nombre) for nombre, v in (vistas or {}).items()]


def galeria_texturas(texturas: dict[str, Path]) -> list[tuple[str, str]]:
    """Atlas primero, después cada vista y cada parte."""
    elementos = []
    for nombre, ruta in sorted((texturas or {}).items(), key=lambda kv: (kv[0] != "atlas", kv[0])):
        ruta = Path(ruta)
        if ruta.suffix.lower() == ".png" and ruta.exists():
            elementos.append((str(ruta), nombre))
    return elementos


_cache_gif: dict[tuple, str] = {}


def vista_previa_gif(fotogramas: list[np.ndarray], fps: int = 24) -> str | None:
    """Guarda los fotogramas en un GIF temporal (una vez por animación)."""
    if not fotogramas:
        return None
    clave = (id(fotogramas[0]), id(fotogramas[-1]), len(fotogramas), fps)
    if clave not in _cache_gif or not Path(_cache_gif[clave]).exists():
        ruta = Path(tempfile.mkdtemp(prefix="animacion_")) / "vista_previa.gif"
        imagenes = [Image.fromarray(f) for f in fotogramas]
        imagenes[0].save(ruta, save_all=True, append_images=imagenes[1:],
                         duration=round(1000 / max(1, fps)), loop=0)
        _cache_gif.clear()
        _cache_gif[clave] = str(ruta)
    return _cache_gif[clave]


def archivo_salida(ruta: Path | None) -> str | None:
    return str(ruta) if ruta and Path(ruta).exists() else None
