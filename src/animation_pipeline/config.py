"""Carga de la configuración y selección de perfiles según la profundidad."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RUTA_CONFIG_POR_DEFECTO = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def _fusionar(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Fusiona diccionarios de forma recursiva; ``extra`` tiene prioridad."""
    resultado = copy.deepcopy(base)
    for clave, valor in (extra or {}).items():
        if isinstance(valor, dict) and isinstance(resultado.get(clave), dict):
            resultado[clave] = _fusionar(resultado[clave], valor)
        else:
            resultado[clave] = copy.deepcopy(valor)
    return resultado


@dataclass
class PipelineConfig:
    """Configuración ya resuelta para un perfil concreto."""

    perfil: str
    dispositivo: str = "auto"
    generacion: dict[str, Any] = field(default_factory=dict)
    carga: dict[str, Any] = field(default_factory=dict)
    vistas: dict[str, Any] = field(default_factory=dict)
    texturas: dict[str, Any] = field(default_factory=dict)
    profundidad: dict[str, Any] = field(default_factory=dict)
    segmentacion: dict[str, Any] = field(default_factory=dict)
    animacion: dict[str, Any] = field(default_factory=dict)
    exportacion: dict[str, Any] = field(default_factory=dict)

    def con_cambios(self, cambios: dict[str, Any]) -> "PipelineConfig":
        """Devuelve una copia con cambios puntuales, p. ej. desde la línea de comandos."""
        datos = _fusionar(self.__dict__, cambios)
        return PipelineConfig(**datos)


def perfiles_disponibles(ruta: str | Path | None = None) -> list[str]:
    datos = _leer_yaml(ruta)
    return list(datos.get("perfiles", {}))


def cargar_config(perfil: str | None = None, ruta: str | Path | None = None) -> PipelineConfig:
    """Lee el YAML y combina la sección ``comun`` con el perfil elegido."""
    datos = _leer_yaml(ruta)
    perfiles = datos.get("perfiles", {})
    nombre = perfil or datos.get("perfil_por_defecto")
    if nombre not in perfiles:
        disponibles = ", ".join(perfiles) or "(ninguno)"
        raise ValueError(f"Perfil desconocido: {nombre!r}. Disponibles: {disponibles}")

    resuelto = _fusionar(datos.get("comun", {}), perfiles[nombre])
    return PipelineConfig(
        perfil=nombre,
        dispositivo=resuelto.get("dispositivo", "auto"),
        generacion=resuelto.get("generacion", {}),
        carga=resuelto.get("carga", {}),
        vistas=resuelto.get("vistas", {}),
        texturas=resuelto.get("texturas", {}),
        profundidad=resuelto.get("profundidad", {}),
        segmentacion=resuelto.get("segmentacion", {}),
        animacion=resuelto.get("animacion", {}),
        exportacion=resuelto.get("exportacion", {}),
    )


def _leer_yaml(ruta: str | Path | None) -> dict[str, Any]:
    ruta = Path(ruta) if ruta else RUTA_CONFIG_POR_DEFECTO
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
