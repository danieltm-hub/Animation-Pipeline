"""Etapas modulares del pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .animacion import AnimacionParallax
from .base import Contexto, Etapa
from .carga import CargaImagen
from .exportacion import Exportacion
from .profundidad import BACKENDS, EstimacionProfundidad

if TYPE_CHECKING:
    from ..config import PipelineConfig


def etapas_por_defecto(config: "PipelineConfig") -> list[Etapa]:
    return [
        CargaImagen(config.carga),
        EstimacionProfundidad(config.profundidad),
        AnimacionParallax(config.animacion),
        Exportacion(config.exportacion),
    ]


__all__ = [
    "AnimacionParallax", "BACKENDS", "CargaImagen", "Contexto", "Etapa",
    "EstimacionProfundidad", "Exportacion", "etapas_por_defecto",
]
