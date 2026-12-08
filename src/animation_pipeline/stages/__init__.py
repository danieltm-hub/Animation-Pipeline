"""Etapas modulares del pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .animacion import Animacion, AnimacionParallax
from .base import Contexto, Etapa
from .carga import CargaImagen
from .exportacion import Exportacion
from .profundidad import BACKENDS, EstimacionProfundidad
from .segmentacion import Segmentacion

if TYPE_CHECKING:
    from ..config import PipelineConfig


def etapas_por_defecto(config: "PipelineConfig") -> list[Etapa]:
    return [
        CargaImagen(config.carga),
        EstimacionProfundidad(config.profundidad),
        Segmentacion(config.segmentacion),
        Animacion(config.animacion),
        Exportacion(config.exportacion),
    ]


__all__ = [
    "Animacion", "AnimacionParallax", "BACKENDS", "CargaImagen", "Contexto", "Etapa",
    "EstimacionProfundidad", "Exportacion", "Segmentacion", "etapas_por_defecto",
]
