"""Selector de temas: colores de la interfaz y modo claro u oscuro.

Gradio fija el tema al arrancar. Para cambiarlo sin reiniciar, se inserta en
la página una hoja de estilos con las variables CSS del tema elegido, que
sustituyen a las del tema de partida. El modo oscuro es la clase ``dark`` del
documento. La elección se guarda en el navegador (``localStorage``), así que
se mantiene entre visitas.

Para añadir un tema, añádelo a ``TEMAS``: cualquier ``gr.themes.*`` o uno
propio creado con ``gr.themes.Base(...).set(...)``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Callable

import gradio as gr

POR_DEFECTO = "Gradio"

TEMAS: dict[str, Callable[[], gr.themes.ThemeClass]] = {
    POR_DEFECTO: gr.themes.Default,
    "Suave": gr.themes.Soft,
    "Océano": gr.themes.Ocean,
    "Cítrico": gr.themes.Citrus,
    "Brasa": gr.themes.Ember,
    "Cristal": gr.themes.Glass,
    "Neón": gr.themes.Neon,
    "Origen": gr.themes.Origin,
    "Base": gr.themes.Base,
    "Monocromo": gr.themes.Monochrome,
}

MODOS = ["Sistema", "Claro", "Oscuro"]

_CLAVE = "animation-pipeline-apariencia"


@lru_cache(maxsize=None)
def estilo(nombre: str) -> str:
    """HTML con la hoja de estilos del tema (vacío para el de partida)."""
    if nombre not in TEMAS or nombre == POR_DEFECTO:
        return ""
    tema = TEMAS[nombre]()
    enlaces = "".join(f'<link rel="stylesheet" href="{url}">'
                      for url in getattr(tema, "_stylesheets", []) or [])
    return f'{enlaces}<style id="tema-elegido">{tema._get_theme_css()}</style>'


def aplicar(nombre: str, modo: str) -> tuple[str, str, str]:
    """Normaliza la elección y devuelve (tema, modo, estilo)."""
    nombre = nombre if nombre in TEMAS else POR_DEFECTO
    modo = modo if modo in MODOS else MODOS[0]
    return nombre, modo, estilo(nombre)


# Pone o quita la clase "dark" y guarda la elección en el navegador. Devuelve
# las entradas para que la función de Python reciba los mismos valores.
_JS_APLICAR = f"""
  const oscuro = modo === "Oscuro" ||
    (modo === "Sistema" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.body.classList.toggle("dark", oscuro);
  document.documentElement.classList.toggle("dark", oscuro);
  localStorage.setItem({json.dumps(_CLAVE)}, JSON.stringify({{tema, modo}}));
  return [tema, modo];
"""

JS_CAMBIAR = f"(tema, modo) => {{{_JS_APLICAR}}}"

# Al abrir la página: recupera la elección guardada, si la hay, y la aplica.
JS_CARGAR = f"""(tema, modo) => {{
  try {{
    const guardado = JSON.parse(localStorage.getItem({json.dumps(_CLAVE)}) || "{{}}");
    tema = guardado.tema || tema;
    modo = guardado.modo || modo;
  }} catch (e) {{}}
{_JS_APLICAR}}}"""


def construir(tema_inicial: str = POR_DEFECTO) -> tuple[gr.Dropdown, gr.Radio, gr.HTML]:
    """Crea los controles. Se conectan con :func:`conectar` una vez creado ``demo``."""
    with gr.Accordion("Apariencia", open=False):
        tema = gr.Dropdown(list(TEMAS), value=aplicar(tema_inicial, "")[0], label="Tema",
                           interactive=True)
        modo = gr.Radio(MODOS, value=MODOS[0], label="Modo", interactive=True)
    hoja = gr.HTML(estilo(tema_inicial), container=False, padding=False)
    return tema, modo, hoja


def conectar(demo: gr.Blocks, tema: gr.Dropdown, modo: gr.Radio, hoja: gr.HTML) -> None:
    for control in (tema, modo):
        control.input(aplicar, [tema, modo], [tema, modo, hoja], js=JS_CAMBIAR,
                      show_progress="hidden", queue=False)
    demo.load(aplicar, [tema, modo], [tema, modo, hoja], js=JS_CARGAR, show_progress="hidden",
              queue=False)
