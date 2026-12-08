"""Tipos compartidos por todas las etapas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Contexto:
    """Datos que viajan de una etapa a la siguiente."""

    ruta_imagen: Path | None = None
    texto: str | None = None                  # descripción para generar la imagen
    ruta_salida: Path | None = None
    dispositivo: str = "cpu"
    imagen: np.ndarray | None = None          # RGB uint8, forma (alto, ancho, 3)
    profundidad: np.ndarray | None = None     # float32 en [0, 1]; 1 = más cerca
    mascara: np.ndarray | None = None         # float32 en [0, 1]; 1 = sujeto
    vistas: dict[str, np.ndarray] = field(default_factory=dict)   # "frente", "espalda"...
    texturas: dict[str, Path] = field(default_factory=dict)       # archivos de texturas guardados
    fotogramas: list[np.ndarray] = field(default_factory=list)
    tiempos: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


    @property
    def nombre_base(self) -> str:
        """Nombre para los archivos de salida."""
        if self.ruta_imagen is not None:
            return self.ruta_imagen.stem
        if self.texto:
            limpio = "".join(c if c.isalnum() else "_" for c in self.texto.lower())
            return "_".join(p for p in limpio.split("_") if p)[:40] or "generada"
        return "salida"


class Etapa(ABC):
    """Una etapa lee y escribe campos del :class:`Contexto`."""

    nombre: str = "etapa"

    def __init__(self, opciones: dict[str, Any] | None = None):
        self.opciones = opciones or {}

    @abstractmethod
    def ejecutar(self, ctx: Contexto) -> None: ...
