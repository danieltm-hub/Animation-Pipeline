"""Etapas modulares del pipeline.

``ETAPAS`` es el registro único de etapas: su orden, su nombre visible y de qué
sección de la configuración leen sus opciones. La línea de comandos, la
:class:`~animation_pipeline.sesion.Sesion` y la interfaz visual se construyen a
partir de él, así que para añadir una etapa basta con registrarla aquí.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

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


@dataclass(frozen=True)
class DefinicionEtapa:
    """Cómo se crea una etapa y cómo se presenta."""

    nombre: str                     # igual a ``Etapa.nombre``
    titulo: str                     # nombre visible
    clase: type[Etapa]
    seccion: str                    # sección de la configuración que usa
    produce: tuple[str, ...] = ()   # campos del Contexto que escribe (para mostrarlos)
    descripcion: str = ""
    de_animacion: bool = False      # se omite con ``animar=False``
    # Opciones extra que la etapa toma de otras secciones.
    opciones_extra: Callable[["PipelineConfig"], dict[str, Any]] | None = None

    def opciones(self, config: "PipelineConfig") -> dict[str, Any]:
        extra = self.opciones_extra(config) if self.opciones_extra else {}
        return {**extra, **getattr(config, self.seccion)}

    def crear(self, config: "PipelineConfig") -> Etapa:
        return self.clase(self.opciones(config))


def _vistas_en_hoja(c: "PipelineConfig") -> dict[str, Any]:
    """Número de vistas si la imagen de entrada es una hoja de personaje; si no, 1."""
    v = c.vistas
    n = 1
    if v.get("backend") == "hoja" and v.get("entrada_es_hoja"):
        n = len(v.get("vistas") or c.generacion.get("vistas") or [1, 2, 3, 4])
    return {"vistas_en_hoja": n}


def _resolucion_de_carga(c: "PipelineConfig") -> dict[str, Any]:
    return {"resolucion_max": c.carga.get("resolucion_max", 768)}


def _carpeta_de_exportacion(c: "PipelineConfig") -> dict[str, Any]:
    return {"carpeta": c.exportacion.get("carpeta", "salidas")}


ETAPAS: tuple[DefinicionEtapa, ...] = (
    DefinicionEtapa(
        "generacion", "Generación", GeneracionImagen, "generacion", produce=("imagen",),
        descripcion="Texto → imagen con Z-Image Turbo. Solo se ejecuta si la entrada es un texto."),
    DefinicionEtapa(
        "carga", "Carga", CargaImagen, "carga", produce=("imagen",),
        opciones_extra=_vistas_en_hoja,
        descripcion="Lee la imagen de entrada y la redimensiona. Si la generación ya creó "
                    "una imagen, no hace nada."),
    DefinicionEtapa(
        "vistas", "Vistas", Vistas, "vistas", produce=("vistas",),
        opciones_extra=_resolucion_de_carga,
        descripcion="Frente, derecha, espalda e izquierda: corte de la hoja o Qwen-Image-Edit."),
    DefinicionEtapa(
        "texturas", "Texturas", Texturas, "texturas", produce=("texturas",),
        opciones_extra=_carpeta_de_exportacion,
        descripcion="Recorte de cada vista, partes, normales y atlas de texturas."),
    DefinicionEtapa(
        "profundidad", "Profundidad", EstimacionProfundidad, "profundidad",
        produce=("profundidad",), de_animacion=True,
        descripcion="Mapa de profundidad: Depth Anything 3 / V2, inflado o gradiente."),
    DefinicionEtapa(
        "segmentacion", "Segmentación", Segmentacion, "segmentacion",
        produce=("mascara", "profundidad"), de_animacion=True,
        descripcion="Máscara del sujeto (BiRefNet, umbral o color). Con «inflado» también "
                    "abomba la profundidad."),
    DefinicionEtapa(
        "animacion", "Animación", Animacion, "animacion", produce=("fotogramas",), de_animacion=True,
        descripcion="Parallax 2.5D, animación procedural del personaje o Wan 2.2."),
    DefinicionEtapa(
        "exportacion", "Exportación", Exportacion, "exportacion", produce=("ruta_salida",),
        de_animacion=True, descripcion="Guarda la animación como GIF o MP4."),
)


def definicion(nombre: str) -> DefinicionEtapa:
    for d in ETAPAS:
        if d.nombre == nombre:
            return d
    raise KeyError(f"Etapa desconocida: {nombre!r}. Disponibles: {', '.join(d.nombre for d in ETAPAS)}")


def etapas_por_defecto(config: "PipelineConfig", animar: bool = True) -> list[Etapa]:
    """Orden: generación -> carga -> vistas -> texturas -> profundidad ->
    segmentación -> animación -> exportación."""
    return [d.crear(config) for d in ETAPAS if animar or not d.de_animacion]


__all__ = [
    "Animacion", "AnimacionParallax", "BACKENDS", "CargaImagen", "Contexto", "DefinicionEtapa",
    "ETAPAS", "Etapa", "EstimacionProfundidad", "Exportacion", "GeneracionImagen", "Segmentacion",
    "Texturas", "Vistas", "definicion", "etapas_por_defecto",
]
