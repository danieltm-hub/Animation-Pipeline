"""Describe las opciones de configuración para construir formularios.

La ayuda y las opciones válidas de cada clave salen de los comentarios del
propio YAML (``backend: hoja   # hoja | qwen-edit | ninguno``), así que una
opción nueva documentada en ``config/default.yaml`` aparece en la interfaz sin
tocar este código.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import RUTA_CONFIG_POR_DEFECTO

Ruta = tuple[str, ...]

_LINEA = re.compile(r"^(?P<sangria>\s*)(?P<clave>[\w\-]+):(?P<valor>[^#]*)(#\s*(?P<comentario>.*))?$")


@dataclass(frozen=True)
class Campo:
    """Una opción final (no un diccionario) de una sección."""

    ruta: Ruta                      # ("animacion", "personaje", "respirar")
    valor: Any
    ayuda: str = ""
    opciones: tuple[str, ...] = ()  # valores válidos conocidos, si los hay

    @property
    def etiqueta(self) -> str:
        return " › ".join(self.ruta[1:] if len(self.ruta) > 1 else self.ruta)


def _opciones_de(comentario: str) -> tuple[str, ...]:
    """``"cámara: circulo | horizontal | zoom"`` -> ``("circulo", "horizontal", "zoom")``."""
    if "|" not in comentario:
        return ()
    opciones = []
    for trozo in comentario.split("|"):
        trozo = re.sub(r"\(.*?\)", "", trozo).split(":")[-1].strip()
        if trozo:
            opciones.append(trozo.split()[0].strip("\"'"))
    return tuple(opciones)


@lru_cache(maxsize=8)
def _comentarios(ruta_yaml: str) -> dict[Ruta, str]:
    """Comentario en línea de cada clave, indexado por su ruta dentro de la sección.

    Las claves de ``comun`` y de cada perfil se unifican: ``comun.animacion.fps``
    y ``perfiles.medio.animacion.fps`` dan ambas ``("animacion", "fps")``.
    """
    resultado: dict[Ruta, str] = {}
    pila: list[tuple[int, str]] = []
    for linea in Path(ruta_yaml).read_text(encoding="utf-8").splitlines():
        m = _LINEA.match(linea)
        if not m:
            continue
        nivel = len(m["sangria"])
        while pila and pila[-1][0] >= nivel:
            pila.pop()
        pila.append((nivel, m["clave"]))
        claves = [c for _, c in pila]
        if claves[0] == "perfiles":
            claves = claves[2:]          # quita "perfiles" y el nombre del perfil
        elif claves[0] == "comun":
            claves = claves[1:]
        else:
            continue
        if m["comentario"] and claves:
            resultado.setdefault(tuple(claves), m["comentario"].strip())
    return resultado


def campos_de(seccion: str | None, valores: dict[str, Any], ruta_yaml: str | Path | None = None) -> list[Campo]:
    """Aplana una sección de la configuración en campos con ayuda y opciones.

    Con ``seccion=None`` las claves de ``valores`` son de primer nivel
    (p. ej. ``dispositivo``).
    """
    # Los comentarios del YAML por defecto sirven de base: un YAML guardado desde
    # la interfaz no los conserva.
    comentarios = dict(_comentarios(str(RUTA_CONFIG_POR_DEFECTO.resolve())))
    if ruta_yaml and Path(ruta_yaml).exists():
        comentarios.update(_comentarios(str(Path(ruta_yaml).resolve())))
    campos: list[Campo] = []

    def recorrer(prefijo: Ruta, datos: dict[str, Any]) -> None:
        for clave, valor in datos.items():
            ruta = (*prefijo, clave)
            # Diccionarios de números o textos (personaje, partes) se abren en campos.
            if isinstance(valor, dict) and valor and all(
                    not isinstance(v, (dict, list)) for v in valor.values()):
                recorrer(ruta, valor)
                continue
            ayuda = comentarios.get(ruta, "")
            campos.append(Campo(ruta, valor, ayuda, _opciones_de(ayuda)))

    recorrer((seccion,) if seccion else (), valores)
    return campos


def anidar(ruta: Ruta, valor: Any) -> dict[str, Any]:
    """``("animacion", "personaje", "cabeza"), 2`` -> ``{"animacion": {"personaje": {"cabeza": 2}}}``."""
    resultado: Any = valor
    for clave in reversed(ruta):
        resultado = {clave: resultado}
    return resultado
