"""Sesión de trabajo: ejecuta cualquier etapa por separado y guarda lo que produce.

:class:`Pipeline` ejecuta todas las etapas seguidas sobre un único contexto.
:class:`Sesion` guarda en cambio el resultado de cada etapa por separado, de
modo que se puede:

- ejecutar una sola etapa con lo que dejaron las anteriores,
- repetirla con otra configuración sin repetir las demás,
- sustituir a mano el resultado de una etapa (p. ej. subir un mapa de
  profundidad propio) y seguir desde ahí.

Antes de ejecutar la etapa *n*, el contexto se reconstruye aplicando, en orden,
los resultados de las etapas 0..n-1. Así, repetir una etapa nunca acumula sus
propios cambios (la segmentación con ``inflado`` no abomba dos veces la
profundidad).

No depende de ninguna interfaz: la usan la interfaz visual y las pruebas.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import PipelineConfig
from .dispositivo import resolver_dispositivo
from .stages import ETAPAS, Contexto, DefinicionEtapa

# Campos del Contexto que las etapas producen. ``extra`` se trata aparte.
CAMPOS = ("imagen", "profundidad", "mascara", "vistas", "texturas", "fotogramas", "ruta_salida")

PENDIENTE, HECHO, DESACTUALIZADO, MANUAL, ERROR = (
    "pendiente", "hecho", "desactualizado", "manual", "error")


@dataclass
class Resultado:
    """Lo que escribió una etapa la última vez que se ejecutó."""

    campos: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    orden: int = 0                    # contador global: qué se ejecutó después de qué
    opciones: dict[str, Any] | None = None   # None si el resultado se puso a mano
    duracion: float = 0.0
    error: str | None = None

    @property
    def manual(self) -> bool:
        return self.opciones is None and self.error is None


def _cambio(antes: Any, despues: Any) -> bool:
    if isinstance(antes, dict) and isinstance(despues, dict):
        return antes.keys() != despues.keys() or any(antes[k] is not despues[k] for k in antes)
    if isinstance(antes, list) and isinstance(despues, list):
        return len(antes) != len(despues) or any(a is not b for a, b in zip(antes, despues))
    return antes is not despues


def _copia_superficial(valor: Any) -> Any:
    """Copia los contenedores, no los arrays: una etapa no altera el resultado de otra."""
    if isinstance(valor, dict):
        return dict(valor)
    if isinstance(valor, list):
        return list(valor)
    return valor


class Sesion:
    """Estado de trabajo con resultados por etapa."""

    def __init__(self, config: PipelineConfig, etapas: Iterable[DefinicionEtapa] = ETAPAS):
        self.config = config
        self.etapas: tuple[DefinicionEtapa, ...] = tuple(etapas)
        self.ruta_imagen: Path | None = None
        self.texto: str | None = None
        self.resultados: dict[str, Resultado] = {}
        self._contador = 0

    # ------------------------------------------------------------ entrada

    def nueva_entrada(self, ruta_imagen: str | Path | None = None, texto: str | None = None) -> None:
        """Empieza de cero con otra imagen o texto."""
        self.ruta_imagen = Path(ruta_imagen) if ruta_imagen else None
        self.texto = texto or None
        self.resultados.clear()

    def cambiar_config(self, config: PipelineConfig) -> None:
        """Las etapas ya ejecutadas con otras opciones pasan a ``desactualizado``."""
        self.config = config

    # ------------------------------------------------------------ contexto

    def _indice(self, nombre: str) -> int:
        for i, d in enumerate(self.etapas):
            if d.nombre == nombre:
                return i
        raise KeyError(f"Etapa desconocida: {nombre!r}")

    def contexto(self, hasta: str | None = None, incluida: bool = False) -> Contexto:
        """Contexto con los resultados de las etapas anteriores a ``hasta``
        (también la propia con ``incluida``), o de todas si no se indica."""
        ctx = Contexto(ruta_imagen=self.ruta_imagen, texto=self.texto,
                       dispositivo=resolver_dispositivo(self.config.dispositivo))
        fin = self._indice(hasta) + int(incluida) if hasta else len(self.etapas)
        for d in self.etapas[:fin]:
            res = self.resultados.get(d.nombre)
            if res is None or res.error:
                continue
            for campo, valor in res.campos.items():
                setattr(ctx, campo, _copia_superficial(valor))
            ctx.extra.update(res.extra)
            ctx.tiempos[d.nombre] = res.duracion
        return ctx

    # ------------------------------------------------------------ ejecución

    def ejecutar_etapa(self, nombre: str) -> Resultado:
        """Ejecuta solo esta etapa con los resultados actuales de las anteriores."""
        d = self.etapas[self._indice(nombre)]
        ctx = self.contexto(hasta=nombre)
        antes = {c: _copia_superficial(getattr(ctx, c)) for c in CAMPOS}
        extra_antes = dict(ctx.extra)
        opciones = copy.deepcopy(d.opciones(self.config))

        self._contador += 1
        inicio = time.perf_counter()
        try:
            d.clase(opciones).ejecutar(ctx)
        except Exception as e:
            self.resultados[nombre] = Resultado(orden=self._contador, opciones=opciones,
                                                duracion=time.perf_counter() - inicio,
                                                error=f"{type(e).__name__}: {e}")
            raise
        res = Resultado(
            campos={c: getattr(ctx, c) for c in CAMPOS if _cambio(antes[c], getattr(ctx, c))},
            extra={k: v for k, v in ctx.extra.items()
                   if k not in extra_antes or extra_antes[k] is not v},
            orden=self._contador, opciones=opciones, duracion=time.perf_counter() - inicio,
        )
        self.resultados[nombre] = res
        return res

    def ejecutar_hasta(self, nombre: str, incluida: bool = True) -> list[str]:
        """Ejecuta las etapas anteriores que estén pendientes o desactualizadas,
        y después ``nombre``. Devuelve las etapas ejecutadas."""
        fin = self._indice(nombre) + (1 if incluida else 0)
        ejecutadas = []
        for d in self.etapas[:fin]:
            if d.nombre == nombre or self.estado(d.nombre) in (PENDIENTE, DESACTUALIZADO, ERROR):
                self.ejecutar_etapa(d.nombre)
                ejecutadas.append(d.nombre)
        return ejecutadas

    def ejecutar_todo(self, animar: bool = True) -> list[str]:
        etapas = [d for d in self.etapas if animar or not d.de_animacion]
        for d in etapas:
            self.ejecutar_etapa(d.nombre)
        return [d.nombre for d in etapas]

    # ------------------------------------------------------------ edición manual

    def fijar_resultado(self, nombre: str, **campos: Any) -> None:
        """Sustituye el resultado de una etapa por datos propios
        (p. ej. ``fijar_resultado("profundidad", profundidad=mapa)``)."""
        desconocidos = set(campos) - set(CAMPOS)
        if desconocidos:
            raise ValueError(f"Campos desconocidos: {', '.join(sorted(desconocidos))}")
        self._indice(nombre)
        self._contador += 1
        self.resultados[nombre] = Resultado(campos=dict(campos), orden=self._contador)

    def borrar_resultado(self, nombre: str) -> None:
        self.resultados.pop(nombre, None)

    # ------------------------------------------------------------ estado

    def estado(self, nombre: str) -> str:
        res = self.resultados.get(nombre)
        if res is None:
            return PENDIENTE
        if res.error:
            return ERROR
        i = self._indice(nombre)
        anteriores = (self.resultados.get(d.nombre) for d in self.etapas[:i])
        if any(r is not None and r.orden > res.orden for r in anteriores):
            return DESACTUALIZADO
        if res.manual:
            return MANUAL
        if res.opciones != self.etapas[i].opciones(self.config):
            return DESACTUALIZADO
        return HECHO
