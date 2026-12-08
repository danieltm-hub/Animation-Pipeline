"""Etapa 5: guardado de la animación (GIF o MP4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .base import Contexto, Etapa


class Exportacion(Etapa):
    nombre = "exportacion"

    def ejecutar(self, ctx: Contexto) -> None:
        if not ctx.fotogramas:
            raise RuntimeError("No hay fotogramas que exportar")
        fps = int(ctx.extra.get("fps", 24))

        salida = ctx.ruta_salida
        if salida is None:
            formato = self.opciones.get("formato", "gif")
            carpeta = Path(self.opciones.get("carpeta", "salidas"))
            salida = carpeta / f"{ctx.ruta_imagen.stem}.{formato}"
        salida.parent.mkdir(parents=True, exist_ok=True)

        if salida.suffix.lower() == ".mp4":
            self._guardar_mp4(ctx.fotogramas, salida, fps)
        else:
            self._guardar_gif(ctx.fotogramas, salida, fps)

        if self.opciones.get("guardar_profundidad") and ctx.profundidad is not None:
            mapa = (ctx.profundidad * 255).astype(np.uint8)
            Image.fromarray(mapa).save(salida.with_name(f"{salida.stem}_profundidad.png"))

        ctx.ruta_salida = salida

    @staticmethod
    def _guardar_gif(fotogramas: list[np.ndarray], ruta: Path, fps: int) -> None:
        imagenes = [Image.fromarray(f) for f in fotogramas]
        imagenes[0].save(ruta, save_all=True, append_images=imagenes[1:],
                         duration=round(1000 / fps), loop=0, optimize=False)

    @staticmethod
    def _guardar_mp4(fotogramas: list[np.ndarray], ruta: Path, fps: int) -> None:
        try:
            import imageio.v2 as imageio
        except ImportError as e:
            raise RuntimeError(
                "Exportar MP4 necesita imageio e imageio-ffmpeg. "
                "Instala con: pip install -e '.[video]'  o usa una salida .gif."
            ) from e
        with imageio.get_writer(ruta, fps=fps, codec="libx264", quality=8,
                                macro_block_size=2) as writer:
            for f in fotogramas:
                writer.append_data(f)
