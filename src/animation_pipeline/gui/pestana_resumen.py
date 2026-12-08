"""Pestaña de resumen: todos los resultados actuales de la sesión juntos."""

from __future__ import annotations

import gradio as gr

from .componentes import Refresco, componente_campo, valor_campo


def construir(refresco: Refresco) -> None:
    with gr.Tab("Resumen", id="resumen"):
        gr.Markdown("Lo último que ha producido cada etapa. Cada pestaña permite repetir "
                    "una etapa sin repetir las demás.")
        filas = (("imagen", "profundidad", "mascara"), ("vistas",), ("texturas",),
                 ("fotogramas", "ruta_salida"))
        for fila in filas:
            with gr.Row():
                for campo in fila:
                    refresco.registrar(componente_campo(campo),
                                       lambda e, campo=campo: valor_campo(campo, e.sesion.contexto()))
