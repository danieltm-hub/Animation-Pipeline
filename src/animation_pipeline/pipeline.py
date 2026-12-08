"""Orquestador: ejecuta las etapas en orden sobre un contexto compartido."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .config import PipelineConfig
from .dispositivo import resolver_dispositivo
from .stages import Contexto, Etapa, etapas_por_defecto

log = logging.getLogger(__name__)


class Pipeline:
    """Ejecuta una lista de etapas, de la generación de la imagen a la exportación.

    Las etapas son intercambiables: se puede pasar una lista propia para
    añadir, quitar o sustituir pasos sin tocar el resto.
    """

    def __init__(self, config: PipelineConfig, etapas: list[Etapa] | None = None,
                 animar: bool = True):
        self.config = config
        self.etapas = etapas if etapas is not None else etapas_por_defecto(config, animar)

    def ejecutar(self, ruta_imagen: str | Path | None = None, ruta_salida: str | Path | None = None,
                 texto: str | None = None) -> Contexto:
        """Ejecuta el pipeline desde una imagen, o desde un ``texto`` que la genera."""
        if ruta_imagen is None and not texto:
            raise ValueError("Indica una imagen de entrada o un texto para generarla")
        ctx = Contexto(
            ruta_imagen=Path(ruta_imagen) if ruta_imagen else None,
            texto=texto,
            ruta_salida=Path(ruta_salida) if ruta_salida else None,
            dispositivo=resolver_dispositivo(self.config.dispositivo),
        )
        log.info("Perfil %r en %s", self.config.perfil, ctx.dispositivo)
        for etapa in self.etapas:
            inicio = time.perf_counter()
            etapa.ejecutar(ctx)
            ctx.tiempos[etapa.nombre] = time.perf_counter() - inicio
            log.info("  %-12s %.2f s", etapa.nombre, ctx.tiempos[etapa.nombre])
        return ctx
