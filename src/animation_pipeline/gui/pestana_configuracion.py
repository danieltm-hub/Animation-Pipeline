"""Pestaña de configuración: perfil, modelos y opciones de cada etapa.

El formulario se genera a partir de la configuración cargada: cada opción del
YAML se convierte en un campo según su tipo, con la ayuda y los valores
válidos sacados de los comentarios del YAML (ver :mod:`esquema`). Una opción
nueva en ``config/default.yaml`` aparece aquí sin tocar este archivo.
"""

from __future__ import annotations

import importlib.util
from typing import Any, Callable

import gradio as gr
import yaml

from ..config import perfiles_disponibles
from ..dispositivo import resolver_dispositivo
from ..stages import DefinicionEtapa
from . import acciones
from .componentes import Refresco, accion
from .esquema import Campo, campos_de
from .estado import EstadoGUI

# Paquetes opcionales que necesita cada familia de modelos (ver pyproject.toml).
PAQUETES = {
    "torch": "PyTorch (todos los modelos)",
    "transformers": "BiRefNet, Depth Anything V2, Grounding DINO, SAM 2.1 / SAM 3",
    "depth_anything_3": "Depth Anything 3",
    "diffusers": "Z-Image Turbo, Qwen-Image-Edit, Wan 2.2",
    "gguf": "Archivos GGUF cuantizados",
    "imageio_ffmpeg": "Exportar a MP4",
}


def info_sistema(estado: EstadoGUI) -> str:
    filas = ["| Paquete | Para qué | |", "|---|---|---|"]
    for paquete, uso in PAQUETES.items():
        instalado = importlib.util.find_spec(paquete) is not None
        filas.append(f"| `{paquete}` | {uso} | {'✓' if instalado else '✗ no instalado'} |")
    dispositivo = resolver_dispositivo(estado.config.dispositivo)
    return (f"**Dispositivo:** `{estado.config.dispositivo}` → se usará `{dispositivo}`\n\n"
            + "\n".join(filas))


# ---------------------------------------------------------------- campo -> widget

def _widget(campo: Campo) -> tuple[gr.Component, Callable[[Any], Any]]:
    """Crea el componente de un campo y la función que convierte su valor al tipo del YAML."""
    v = campo.valor
    kw: dict[str, Any] = {"label": campo.etiqueta, "info": campo.ayuda or None, "interactive": True}
    if isinstance(v, bool):
        return gr.Checkbox(value=v, **kw), bool
    if isinstance(v, int):
        return gr.Number(value=v, precision=0, **kw), lambda x: int(x or 0)
    if isinstance(v, float):
        return gr.Number(value=v, **kw), lambda x: float(x or 0)
    if isinstance(v, (list, dict)):
        texto = yaml.safe_dump(v, allow_unicode=True, default_flow_style=isinstance(v, list)).strip()
        return gr.Code(value=texto, language="yaml", label=kw["label"], interactive=True), yaml.safe_load
    if campo.opciones:
        opciones = list(campo.opciones) + ([v] if v not in campo.opciones and v is not None else [])
        return gr.Dropdown(choices=opciones, value=v, allow_custom_value=True, **kw), lambda x: x
    # Texto libre. Vacío equivale a null (p. ej. una ruta GGUF sin indicar).
    return gr.Textbox(value="" if v is None else str(v), **kw), lambda x: (x or None) if v is None else x


def _al_cambiar(campo: Campo, convertir: Callable[[Any], Any]) -> Callable[..., str]:
    def cambiar(estado: EstadoGUI, valor: Any) -> str:
        try:
            acciones.cambiar_opcion(estado, campo.ruta, convertir(valor))
        except (ValueError, TypeError, yaml.YAMLError) as e:
            return f"No se pudo cambiar {campo.etiqueta}: {e}"
        return ""
    return cambiar


def _formulario(seccion: str | None, valores: dict[str, Any], estado: gr.State,
                refresco: Refresco, ruta_yaml: str | None) -> None:
    """Un campo por opción de ``valores``. ``seccion=None`` para claves de primer nivel."""
    for campo in campos_de(seccion, valores, ruta_yaml):
        componente, convertir = _widget(campo)
        # Textos: se aplican al salir del campo, no con cada tecla.
        disparador = componente.blur if isinstance(componente, (gr.Textbox, gr.Code)) else componente.input
        refresco.tras(disparador(accion(_al_cambiar(campo, convertir)), [estado, componente], estado,
                                 show_progress="hidden"))


# ---------------------------------------------------------------- pestaña

def _perfiles(e: EstadoGUI) -> list[str]:
    try:
        return perfiles_disponibles(e.ruta_yaml)
    except OSError:
        return [e.config.perfil]


def construir(demo: gr.Blocks, etapas: tuple[DefinicionEtapa, ...], estado: gr.State,
              refresco: Refresco, estado_inicial: EstadoGUI) -> None:
    with gr.Tab("Configuración", id="configuracion"):
        version = gr.State(0)   # cambia al cargar un perfil: vuelve a generar el formulario

        with gr.Row():
            perfil = gr.Dropdown(_perfiles(estado_inicial),
                                 value=estado_inicial.config.perfil, label="Perfil",
                                 info="Nivel según el hardware: ligero, medio, alto o sin_ia")
            ruta_yaml = gr.Textbox(value=estado_inicial.ruta_yaml or "", label="Archivo YAML",
                                   placeholder="config/default.yaml", info="Vacío = el de por defecto")
            cargar = gr.Button("Cargar perfil", variant="primary", scale=0)

        with gr.Accordion("Sistema y paquetes instalados", open=False):
            refresco.registrar(gr.Markdown(), info_sistema)

        gr.Markdown("Los cambios se aplican al momento a esta sesión. Las etapas ya ejecutadas "
                    "con otras opciones se marcan como desactualizadas (↻).")

        @gr.render(inputs=[estado, version], triggers=[demo.load, version.change])
        def formulario(e: EstadoGUI, _version: int) -> None:
            datos = acciones.secciones(e.config)
            with gr.Accordion("General", open=True):
                _formulario(None, {"dispositivo": datos["dispositivo"]}, estado, refresco, e.ruta_yaml)
            secciones_vistas: list[str] = []
            for d in etapas:
                if d.seccion in secciones_vistas:
                    continue
                secciones_vistas.append(d.seccion)
                titulos = ", ".join(x.titulo for x in etapas if x.seccion == d.seccion)
                with gr.Accordion(f"{titulos}  ·  {d.seccion}", open=False):
                    _formulario(d.seccion, datos[d.seccion], estado, refresco, e.ruta_yaml)

        with gr.Accordion("Guardar como perfil", open=False):
            with gr.Row():
                nombre = gr.Textbox(label="Nombre del perfil", placeholder="mi_perfil")
                destino = gr.Textbox(label="Archivo", value="config/mis_perfiles.yaml")
                guardar = gr.Button("Guardar", scale=0)
            gr.Markdown("Sirve también para la línea de comandos: "
                        "`animation-pipeline foto.jpg --config config/mis_perfiles.yaml --perfil mi_perfil`")

        def cargar_perfil(e: EstadoGUI, nombre_perfil: str, ruta: str, v: int):
            accion(acciones.cambiar_perfil)(e, nombre_perfil, ruta)
            return e, v + 1, gr.update(choices=_perfiles(e), value=e.config.perfil)

        def guardar_perfil(e: EstadoGUI, nombre_perfil: str, ruta: str, v: int):
            accion(acciones.guardar_perfil)(e, nombre_perfil, ruta)
            return (e, v + 1, gr.update(choices=_perfiles(e), value=e.config.perfil),
                    e.ruta_yaml or "")

        refresco.tras(cargar.click(cargar_perfil, [estado, perfil, ruta_yaml, version],
                                   [estado, version, perfil]))
        refresco.tras(perfil.input(cargar_perfil, [estado, perfil, ruta_yaml, version],
                                   [estado, version, perfil]))
        refresco.tras(guardar.click(guardar_perfil, [estado, nombre, destino, version],
                                    [estado, version, perfil, ruta_yaml]))
