"""Panel lateral, visible desde cualquier pestaña: entrada, estado de cada
etapa, ejecución completa y registro de mensajes."""

from __future__ import annotations

import gradio as gr

from . import acciones
from .componentes import COLA_GPU, Refresco, accion
from .estado import resumen_entrada, tabla_estados


def construir(estado: gr.State, refresco: Refresco) -> None:
    with gr.Sidebar(open=True, width=360):
        gr.Markdown("## Entrada")
        with gr.Tab("Imagen"):
            imagen = gr.Image(type="filepath", label="Imagen o hoja de personaje",
                              sources=["upload", "clipboard"], height=200)
        with gr.Tab("Texto"):
            texto = gr.Textbox(label="Descripción (mejor en inglés)", lines=3,
                               placeholder="a knight in silver armor with a red cape")
        usar = gr.Button("Usar como entrada", variant="primary")
        gr.Markdown("Si hay texto, se usa el texto y la imagen se ignora.", elem_classes="nota")
        refresco.tras(usar.click(accion(acciones.fijar_entrada), [estado, imagen, texto], estado))

        refresco.registrar(gr.Markdown(), lambda e: resumen_entrada(e.sesion)
                           + f"  \n**Perfil:** `{e.config.perfil}`")

        gr.Markdown("## Etapas")
        refresco.registrar(
            gr.Dataframe(headers=["Etapa", "Estado"], interactive=False,
                         wrap=True, show_label=False),
            lambda e: tabla_estados(e.sesion))
        with gr.Row():
            todo = gr.Button("Ejecutar todo", variant="primary")
            sin_animar = gr.Button("Sin animación")
        refresco.tras(todo.click(accion(acciones.ejecutar_todo, True), estado, estado, **COLA_GPU))
        refresco.tras(sin_animar.click(accion(acciones.ejecutar_todo, False), estado, estado,
                                       **COLA_GPU))

        with gr.Accordion("Registro", open=False):
            refresco.registrar(
                gr.Textbox(lines=12, max_lines=12, show_label=False, autoscroll=True,
                           interactive=False),
                lambda e: "\n".join(e.registro))
