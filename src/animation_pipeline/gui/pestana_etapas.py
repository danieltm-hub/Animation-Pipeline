"""Una pestaña por etapa, generada a partir del registro ``ETAPAS``.

Cada pestaña permite ejecutar solo esa etapa (con lo que dejaron las
anteriores), ejecutar todo lo pendiente hasta ella, o sustituir su resultado
por una imagen propia. Una etapa nueva en el registro aparece aquí sin
cambios en este archivo.
"""

from __future__ import annotations

import gradio as gr

from ..stages import DefinicionEtapa
from . import acciones
from .componentes import COLA_GPU, Refresco, accion, componente_campo, valor_campo
from .estado import ICONOS, EstadoGUI, resumen_opciones


def _cabecera(d: DefinicionEtapa, estado: EstadoGUI) -> str:
    s = estado.sesion
    e = s.estado(d.nombre)
    lineas = [f"**Estado:** {ICONOS[e]} {e}",
              f"**Opciones** (sección `{d.seccion}`, se cambian en *Configuración*): "
              f"{resumen_opciones(d.opciones(estado.config))}"]
    res = s.resultados.get(d.nombre)
    if res and res.error:
        lineas.append(f"**Último error:** `{res.error}`")
    return "\n\n".join(lineas)


def construir_pestana(d: DefinicionEtapa, estado: gr.State, refresco: Refresco) -> None:
    with gr.Tab(d.titulo, id=f"etapa_{d.nombre}"):
        gr.Markdown(f"### {d.titulo}\n{d.descripcion}")
        refresco.registrar(gr.Markdown(), lambda e, d=d: _cabecera(d, e))

        with gr.Row():
            solo = gr.Button("Ejecutar solo esta etapa", variant="primary")
            hasta = gr.Button("Ejecutar hasta aquí")
            borrar = gr.Button("Borrar resultado", variant="secondary", size="sm")
        gr.Markdown("*Solo esta etapa* usa los resultados que ya existen de las anteriores. "
                    "*Hasta aquí* ejecuta antes las anteriores que estén pendientes o desactualizadas.",
                    elem_classes="nota")

        refresco.tras(solo.click(accion(acciones.ejecutar_etapa, d.nombre), estado, estado,
                                 **COLA_GPU))
        refresco.tras(hasta.click(accion(acciones.ejecutar_hasta, d.nombre), estado, estado,
                                  **COLA_GPU))
        refresco.tras(borrar.click(accion(acciones.borrar_resultado, d.nombre), estado, estado))

        if d.nombre in acciones.ENTRADAS_MANUALES:
            _, etiqueta, _ = acciones.ENTRADAS_MANUALES[d.nombre]
            with gr.Accordion("Usar un resultado propio", open=False):
                subida = gr.Image(type="filepath", label=etiqueta, sources=["upload", "clipboard"])
                usar = gr.Button("Usar esta imagen como resultado de la etapa")
                refresco.tras(usar.click(accion(acciones.usar_resultado_propio, d.nombre),
                                         [estado, subida], estado))

        with gr.Row():
            for campo in d.produce:
                refresco.registrar(
                    componente_campo(campo),
                    lambda e, campo=campo, d=d: valor_campo(
                        campo, e.sesion.contexto(hasta=d.nombre, incluida=True)))


def construir(etapas: tuple[DefinicionEtapa, ...], estado: gr.State, refresco: Refresco) -> None:
    for d in etapas:
        construir_pestana(d, estado, refresco)
