"""Etapas modulares del pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .animacion import Animacion, AnimacionParallax
from .base import Contexto, Etapa
from .carga import CargaImagen
from .exportacion import Exportacion
from .generacion import GeneracionImagen
from .profundidad import BACKENDS, EstimacionProfundidad
from .segmentacion import Segmentacion
from .texturas import Texturas
from .vistas import Vistas

if TYPE_CHECKING:
    from ..config import PipelineConfig


def _vistas_en_hoja(config: "PipelineConfig") -> int:
    """Número de vistas si la imagen de entrada es una hoja de personaje; si no, 1."""
    v = config.vistas
    if v.get("backend") == "hoja" and v.get("entrada_es_hoja"):
        return len(v.get("vistas") or config.generacion.get("vistas") or [1, 2, 3, 4])
    return 1


def etapas_por_defecto(config: "PipelineConfig", animar: bool = True) -> list[Etapa]:
    """Orden: generación -> carga -> vistas -> texturas -> profundidad ->
    segmentación -> animación -> exportación."""
    carpeta = config.exportacion.get("carpeta", "salidas")
    etapas: list[Etapa] = [
        GeneracionImagen(config.generacion),
        CargaImagen({**config.carga, "vistas_en_hoja": _vistas_en_hoja(config)}),
        Vistas({"resolucion_max": config.carga.get("resolucion_max", 768), **config.vistas}),
        Texturas({"carpeta": carpeta, **config.texturas}),
    ]
    if animar:
        etapas += [
            EstimacionProfundidad(config.profundidad),
            Segmentacion(config.segmentacion),
            Animacion(config.animacion),
            Exportacion(config.exportacion),
        ]
    return etapas


__all__ = [
    "Animacion", "AnimacionParallax", "BACKENDS", "CargaImagen", "Contexto", "Etapa",
    "EstimacionProfundidad", "Exportacion", "GeneracionImagen", "Segmentacion", "Texturas",
    "Vistas", "etapas_por_defecto",
]
