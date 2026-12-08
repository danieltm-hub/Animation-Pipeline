"""Detección del dispositivo de cómputo disponible en la laptop."""

from __future__ import annotations


def resolver_dispositivo(preferido: str = "auto") -> str:
    """Devuelve ``cuda``, ``mps`` o ``cpu``.

    Con ``auto`` usa la GPU si PyTorch la detecta. Si PyTorch no está
    instalado, siempre devuelve ``cpu``.
    """
    if preferido != "auto":
        return preferido
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
