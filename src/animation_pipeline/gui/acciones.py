"""Acciones de la interfaz, sin dependencia de Gradio.

Cada función recibe el :class:`EstadoGUI`, lo modifica y devuelve un mensaje
corto para el usuario. Los errores de las etapas no se propagan: se anotan en
el registro y se devuelven como mensaje, para que la interfaz siga viva.
"""

from __future__ import annotations

import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from PIL import Image

from ..config import RUTA_CONFIG_POR_DEFECTO, PipelineConfig, cargar_config
from ..stages.carga import ajustar_tamano
from .esquema import Ruta, anidar
from .estado import EstadoGUI

def _rgb(img: Image.Image, estado: EstadoGUI) -> np.ndarray:
    lado = int(estado.config.carga.get("resolucion_max", 768))
    return ajustar_tamano(np.asarray(img.convert("RGB"), dtype=np.uint8), lado)


def _gris(img: Image.Image, estado: EstadoGUI) -> np.ndarray:
    """Imagen en gris a float32 en [0, 1], al tamaño de la imagen de trabajo."""
    ctx = estado.sesion.contexto()
    if ctx.imagen is not None:
        alto, ancho = ctx.imagen.shape[:2]
        img = img.resize((ancho, alto), Image.Resampling.BILINEAR)
    return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


# Etapas cuyo resultado se puede sustituir por una imagen propia:
# nombre de la etapa -> (campo del Contexto, etiqueta, conversión de la imagen subida).
ENTRADAS_MANUALES: dict[str, tuple[str, str, Callable[[Image.Image, EstadoGUI], np.ndarray]]] = {
    "carga": ("imagen", "Imagen de trabajo", _rgb),
    "profundidad": ("profundidad", "Mapa de profundidad (claro = cerca)", _gris),
    "segmentacion": ("mascara", "Máscara del sujeto (blanco = sujeto)", _gris),
}


def _ejecutar(estado: EstadoGUI, descripcion: str, accion: Callable[[], Any]) -> str:
    estado.anotar(f"── {descripcion}")
    try:
        with estado.capturar_registro():
            accion()
    except Exception as e:  # noqa: BLE001 - se muestra al usuario
        estado.anotar(traceback.format_exc(limit=3))
        return f"Error en «{descripcion}»: {type(e).__name__}: {e}"
    return f"Listo: {descripcion}"


# ---------------------------------------------------------------- entrada

def fijar_entrada(estado: EstadoGUI, ruta_imagen: str | None, texto: str | None) -> str:
    texto = (texto or "").strip() or None
    if not ruta_imagen and not texto:
        return "Sube una imagen o escribe un texto"
    estado.sesion.nueva_entrada(ruta_imagen if not texto else None, texto)
    estado.anotar(f"── Nueva entrada: {texto or Path(ruta_imagen).name}")
    return "Entrada lista. Los resultados anteriores se han borrado."


# ---------------------------------------------------------------- ejecución

def ejecutar_etapa(estado: EstadoGUI, nombre: str) -> str:
    return _ejecutar(estado, f"etapa {nombre}", lambda: estado.sesion.ejecutar_etapa(nombre))


def ejecutar_hasta(estado: EstadoGUI, nombre: str) -> str:
    return _ejecutar(estado, f"hasta {nombre}", lambda: estado.sesion.ejecutar_hasta(nombre))


def ejecutar_todo(estado: EstadoGUI, animar: bool = True) -> str:
    texto = "pipeline completo" if animar else "pipeline sin animación"
    return _ejecutar(estado, texto, lambda: estado.sesion.ejecutar_todo(animar))


def usar_resultado_propio(estado: EstadoGUI, nombre: str, ruta: str | None) -> str:
    if not ruta:
        return "Sube primero una imagen"
    campo, _, convertir = ENTRADAS_MANUALES[nombre]
    with Image.open(ruta) as img:
        estado.sesion.fijar_resultado(nombre, **{campo: convertir(img, estado)})
    estado.anotar(f"── Resultado propio para {nombre}: {Path(ruta).name}")
    return f"Se usará tu imagen como resultado de «{nombre}»"


def borrar_resultado(estado: EstadoGUI, nombre: str) -> str:
    estado.sesion.borrar_resultado(nombre)
    return f"Resultado de «{nombre}» borrado"


# ---------------------------------------------------------------- configuración

def secciones(config: PipelineConfig) -> dict[str, Any]:
    """La configuración como diccionario, sin el nombre del perfil."""
    datos = asdict(config)
    datos.pop("perfil")
    return datos


def cambiar_perfil(estado: EstadoGUI, perfil: str, ruta_yaml: str | None = None) -> str:
    ruta_yaml = (ruta_yaml or "").strip() or None
    try:
        config = cargar_config(perfil, ruta_yaml)
    except (OSError, ValueError, yaml.YAMLError) as e:
        return f"No se pudo cargar la configuración: {e}"
    estado.ruta_yaml = ruta_yaml
    estado.sesion.cambiar_config(config)
    return f"Perfil «{config.perfil}» cargado"


def cambiar_opcion(estado: EstadoGUI, ruta: Ruta, valor: Any) -> None:
    """Cambia una sola opción. ``ruta[0]`` es la sección (o ``dispositivo``)."""
    if len(ruta) == 1:
        cambios = {ruta[0]: valor}
    else:
        cambios = anidar(ruta, valor)
    estado.sesion.cambiar_config(estado.config.con_cambios(cambios))


def guardar_perfil(estado: EstadoGUI, nombre: str, ruta_destino: str) -> str:
    """Guarda la configuración actual como un perfil nuevo en un YAML.

    Si el destino ya existe se le añade (o sustituye) el perfil; si no, se
    copia el YAML de origen y se añade el perfil. El archivo sirve también
    para la línea de comandos: ``--config destino --perfil nombre``.
    """
    nombre = (nombre or "").strip()
    ruta_destino = (ruta_destino or "").strip()
    if not nombre or not ruta_destino:
        return "Indica el nombre del perfil y el archivo"
    destino = Path(ruta_destino)
    origen = destino if destino.exists() else Path(estado.ruta_yaml or RUTA_CONFIG_POR_DEFECTO)
    datos = yaml.safe_load(origen.read_text(encoding="utf-8")) or {}
    datos.setdefault("perfiles", {})[nombre] = secciones(estado.config)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(yaml.safe_dump(datos, allow_unicode=True, sort_keys=False), encoding="utf-8")
    estado.ruta_yaml = str(destino)
    estado.sesion.cambiar_config(cargar_config(nombre, destino))
    return f"Perfil «{nombre}» guardado en {destino}"

