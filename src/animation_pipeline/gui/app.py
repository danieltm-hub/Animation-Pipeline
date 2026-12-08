"""Construye la interfaz visual y la lanza.

La interfaz se compone de piezas independientes:

- :mod:`panel_lateral`: entrada, estado de las etapas y ejecución completa;
  visible desde cualquier pestaña.
- :mod:`temas`: selector de tema y modo claro u oscuro, también en el panel.
- :mod:`pestana_resumen`: todos los resultados actuales.
- :mod:`pestana_etapas`: una pestaña por etapa, generada desde ``ETAPAS``.
- :mod:`pestana_configuracion`: perfil, modelos y opciones.

Todas comparten un :class:`EstadoGUI` (la :class:`~animation_pipeline.sesion.Sesion`
y el registro) y un :class:`Refresco`, que actualiza todas las vistas después
de cada acción. La lógica vive en :mod:`acciones` y en la sesión, sin Gradio.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import gradio as gr

from ..stages import ETAPAS
from . import panel_lateral, pestana_configuracion, pestana_etapas, pestana_resumen, temas
from .componentes import Refresco
from .estado import EstadoGUI

CSS = """
.nota { opacity: 0.75; font-size: 0.9em; }
"""


def crear_app(perfil: str | None = None, ruta_yaml: str | None = None,
              tema: str = temas.POR_DEFECTO) -> gr.Blocks:
    inicial = EstadoGUI.nuevo(perfil, ruta_yaml)
    refresco = Refresco()
    with gr.Blocks(title="Animation Pipeline") as demo:
        estado = gr.State(inicial)
        with gr.Sidebar(open=True, width=360):
            panel_lateral.construir(estado, refresco)
            apariencia = temas.construir(tema)
        gr.Markdown("# Animation Pipeline\nTexto o imagen → vistas → texturas → "
                    "profundidad → animación. Cada etapa se puede ejecutar por separado.")
        with gr.Tabs():
            pestana_resumen.construir(refresco)
            pestana_configuracion.construir(demo, ETAPAS, estado, refresco, inicial)
            pestana_etapas.construir(ETAPAS, estado, refresco)
        refresco.conectar(estado, demo)
        temas.conectar(demo, *apariencia)
    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="animation-pipeline-gui",
                                     description="Interfaz visual del pipeline (se abre en el navegador).")
    parser.add_argument("-p", "--perfil", help="Perfil inicial (ligero, medio, alto, sin_ia...)")
    parser.add_argument("-c", "--config", help="Archivo YAML de configuración alternativo")
    parser.add_argument("--tema", default=temas.POR_DEFECTO, choices=list(temas.TEMAS),
                        help="Tema inicial; en el navegador se puede cambiar en «Apariencia»")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = solo este equipo")
    parser.add_argument("--puerto", type=int, default=7860)
    parser.add_argument("--abrir", action="store_true", help="Abre el navegador al arrancar")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("animation_pipeline").setLevel(logging.INFO)
    demo = crear_app(args.perfil, args.config, args.tema)
    demo.queue().launch(server_name=args.host, server_port=args.puerto, inbrowser=args.abrir,
                        allowed_paths=[str(Path.cwd())], css=CSS)
    return 0
