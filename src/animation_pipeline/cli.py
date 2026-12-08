"""Interfaz de línea de comandos."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import cargar_config, perfiles_disponibles
from .pipeline import Pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="animation-pipeline",
        description="Genera o carga una imagen, la separa en vistas y texturas, y la anima.",
    )
    parser.add_argument("imagen", nargs="?", help="Ruta de la imagen de entrada (opcional con --texto)")
    parser.add_argument("-t", "--texto", help="Descripción para generar la imagen (en inglés da mejores resultados)")
    parser.add_argument("--sin-animacion", action="store_true",
                        help="Solo genera la imagen, las vistas y las texturas")
    parser.add_argument("-p", "--perfil", help="Perfil de profundidad (ver --listar-perfiles)")
    parser.add_argument("-o", "--salida", help="Ruta del archivo de salida (.gif o .mp4)")
    parser.add_argument("-c", "--config", help="Archivo YAML de configuración alternativo")
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--movimiento", choices=["circulo", "horizontal", "zoom"],
                        help="Movimiento de cámara (solo nivel ligero / parallax)")
    parser.add_argument("--prompt", help="Descripción del movimiento deseado (niveles medio y alto, Wan 2.2)")
    parser.add_argument("--semilla", type=int, help="Semilla para resultados repetibles (generación, vistas y Wan 2.2)")
    parser.add_argument("--guardar-profundidad", action="store_true",
                        help="Guarda también el mapa de profundidad como PNG")
    parser.add_argument("--listar-perfiles", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")

    if args.listar_perfiles:
        print("\n".join(perfiles_disponibles(args.config)))
        return 0
    if not args.imagen and not args.texto:
        parser.error("indica una imagen o un texto (--texto)")

    config = cargar_config(args.perfil, args.config)
    cambios: dict = {}
    if args.dispositivo:
        cambios["dispositivo"] = args.dispositivo
    animacion = {k: v for k, v in (("movimiento", args.movimiento), ("prompt", args.prompt),
                                   ("semilla", args.semilla)) if v is not None}
    if animacion:
        cambios["animacion"] = animacion
    if args.semilla is not None:
        cambios["generacion"] = {"semilla": args.semilla}
        cambios["vistas"] = {"semilla": args.semilla}
    if args.guardar_profundidad:
        cambios["exportacion"] = {"guardar_profundidad": True}
    if cambios:
        config = config.con_cambios(cambios)

    ctx = Pipeline(config, animar=not args.sin_animacion).ejecutar(args.imagen, args.salida, args.texto)
    if "atlas" in ctx.texturas:
        print(ctx.texturas["atlas"])
    if ctx.ruta_salida:
        print(ctx.ruta_salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
