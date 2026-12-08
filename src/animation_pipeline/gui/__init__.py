"""Interfaz visual del pipeline (Gradio). Requiere el extra ``gui``:
``pip install -e ".[gui]"``. Se lanza con ``animation-pipeline-gui``."""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    from .app import main as _main

    return _main(argv)


__all__ = ["main"]
