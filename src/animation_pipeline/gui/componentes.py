"""Piezas de Gradio reutilizables: cómo se muestra cada campo del Contexto
y cómo se refrescan todas las vistas después de cada acción."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr

from ..stages import Contexto
from . import estado as est
from .estado import EstadoGUI

# ---------------------------------------------------------------- campos del Contexto

# campo -> (etiqueta, crear componente, valor a mostrar desde el contexto)
_VISTAS_CAMPO: dict[str, tuple[str, Callable[..., gr.Component], Callable[[Contexto], Any]]] = {
    "imagen": ("Imagen de trabajo",
               lambda **kw: gr.Image(type="numpy", interactive=False, **kw),
               lambda ctx: ctx.imagen),
    "vistas": ("Vistas",
               lambda **kw: gr.Gallery(columns=4, height=320, fit_columns=False, object_fit="contain",
                                       interactive=False, **kw),
               lambda ctx: est.galeria_vistas(ctx.vistas)),
    "texturas": ("Texturas (atlas, vistas y partes)",
                 lambda **kw: gr.Gallery(columns=6, height=360, fit_columns=False, object_fit="contain",
                                         interactive=False, **kw),
                 lambda ctx: est.galeria_texturas(ctx.texturas)),
    "profundidad": ("Profundidad (claro = cerca)",
                    lambda **kw: gr.Image(type="numpy", image_mode="L", interactive=False, **kw),
                    lambda ctx: est.a_imagen(ctx.profundidad)),
    "mascara": ("Máscara del sujeto",
                lambda **kw: gr.Image(type="numpy", image_mode="L", interactive=False, **kw),
                lambda ctx: est.a_imagen(ctx.mascara)),
    "fotogramas": ("Animación (vista previa)",
                   lambda **kw: gr.Image(type="filepath", interactive=False, **kw),
                   lambda ctx: est.vista_previa_gif(ctx.fotogramas, int(ctx.extra.get("fps", 24)))),
    "ruta_salida": ("Archivo exportado",
                    lambda **kw: gr.File(interactive=False, **kw),
                    lambda ctx: est.archivo_salida(ctx.ruta_salida)),
}

CAMPOS_MOSTRABLES = tuple(_VISTAS_CAMPO)


def componente_campo(campo: str, **kw: Any) -> gr.Component:
    etiqueta, crear, _ = _VISTAS_CAMPO[campo]
    return crear(label=etiqueta, **kw)


def valor_campo(campo: str, ctx: Contexto) -> Any:
    return _VISTAS_CAMPO[campo][2](ctx)


# Las acciones que cargan modelos comparten una sola cola: nunca hay dos
# modelos ocupando la GPU a la vez, aunque se pulse en varias pestañas.
COLA_GPU = {"concurrency_id": "gpu", "concurrency_limit": 1}


# ---------------------------------------------------------------- refresco

class Refresco:
    """Lista de componentes que muestran el estado de la sesión.

    Cada pestaña registra aquí sus vistas con la función que calcula su valor.
    Después de cualquier acción, :meth:`encadenar` actualiza todas a la vez, de
    modo que lo que se ve en una pestaña nunca queda desfasado respecto a otra.
    """

    def __init__(self) -> None:
        self._vistas: list[tuple[gr.Component, Callable[[EstadoGUI], Any]]] = []
        self._eventos: list[Any] = []
        self._estado: gr.State | None = None

    def registrar(self, componente: gr.Component, valor: Callable[[EstadoGUI], Any]) -> gr.Component:
        self._vistas.append((componente, valor))
        return componente

    def tras(self, evento: Any) -> Any:
        """Refresca todas las vistas cuando termine ``evento``.

        Antes de :meth:`conectar` el evento se guarda; después (eventos creados
        dentro de ``gr.render``) se encadena en el momento.
        """
        if self._estado is None:
            self._eventos.append(evento)
        else:
            self._encadenar(evento)
        return evento

    def valores(self, estado: EstadoGUI) -> list[Any]:
        return [valor(estado) for _, valor in self._vistas]

    def _encadenar(self, evento: Any) -> None:
        evento.then(self.valores, inputs=self._estado, outputs=[c for c, _ in self._vistas],
                    show_progress="hidden")

    def conectar(self, estado: gr.State, demo: gr.Blocks) -> None:
        """Se llama una vez, cuando todas las pestañas están construidas."""
        self._estado = estado
        for evento in self._eventos:
            self._encadenar(evento)
        self._eventos.clear()
        demo.load(self.valores, inputs=estado, outputs=[c for c, _ in self._vistas])


def avisar(mensaje: str) -> None:
    """Muestra el mensaje de una acción como aviso emergente."""
    if mensaje.startswith("Error") or mensaje.startswith("No se pudo"):
        gr.Warning(mensaje, duration=10)
    else:
        gr.Info(mensaje)


def accion(funcion: Callable[..., str], *args: Any) -> Callable[..., EstadoGUI]:
    """Adapta una función de :mod:`acciones` a un manejador de Gradio.

    El manejador recibe el estado y las entradas del evento, ejecuta
    ``funcion(estado, *args, *entradas)``, muestra su mensaje y devuelve el
    estado, que es la única salida: las vistas se actualizan con el refresco.
    """
    def manejador(estado: EstadoGUI, *entradas: Any) -> EstadoGUI:
        mensaje = funcion(estado, *args, *entradas)
        if mensaje:
            avisar(mensaje)
        return estado
    return manejador
