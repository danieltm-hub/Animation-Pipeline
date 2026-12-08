"""Etapa 3: seccionado de las vistas para texturas.

Para cada vista:

1. Recorta el sujeto con fondo transparente (BiRefNet o color de fondo).
2. Si se pide, lo divide en partes (cabeza, torso, brazos...) buscándolas por
   texto con Grounding DINO + SAM 2.1 (ambos Apache 2.0) o con SAM 3, o de
   forma procedural por las proporciones de la silueta (``proporciones``).
3. Empaqueta todos los recortes en un atlas de texturas (``atlas.png``) y
   guarda sus coordenadas en ``atlas.json``.

Pasos procedurales opcionales (sin IA):

* ``igualar_color`` (0 a 1): acerca el color de cada vista al de la frontal,
  para que las vistas generadas por separado no cambien de tono.
* ``normales``: mapa de normales de cada recorte a partir del relieve de su
  silueta, con su propio atlas (``atlas_normales.png``).
* ``relleno_bordes``: extiende el color de los recortes hacia el fondo
  transparente del atlas (edge padding), para que no aparezcan costuras.
* ``esqueleto.json``: cuello, hombros y cadera de cada vista, calculados por
  proporciones. Sirven de puntos de giro para animar por recortes.

Archivos generados en ``<carpeta>/<nombre>/texturas/``::

    vistas/frente.png ...           vista completa recortada (RGBA)
    partes/frente_cabeza.png ...    cada parte (RGBA)
    normales/frente.png ...         mapa de normales de cada vista
    atlas.png, atlas_normales.png, atlas.json, esqueleto.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..procedural import (distancia_al_borde, igualar_color, inflar, mapa_de_normales, partes_por_proporciones,
                          rellenar_bordes)
from .base import Contexto, Etapa
from .segmentacion import mascara_birefnet
from .vistas import mascara_por_color_de_fondo

_cache: dict[tuple, object] = {}

PARTES_POR_DEFECTO = {
    "cabeza": "head", "pelo": "hair", "torso": "torso", "brazos": "arm",
    "manos": "hand", "piernas": "leg", "pies": "shoe",
}


# ---------------------------------------------------------------- recorte

def mascara_sujeto(imagen: np.ndarray, opciones: dict, dispositivo: str) -> np.ndarray:
    metodo = opciones.get("recorte", "birefnet")
    if metodo == "birefnet":
        return mascara_birefnet(imagen, opciones.get("birefnet", {}), dispositivo)
    if metodo == "color":
        return mascara_por_color_de_fondo(imagen, float(opciones.get("tolerancia", 30))).astype(np.float32)
    raise ValueError(f"Método de recorte desconocido: {metodo!r} (birefnet | color)")


def recortar_rgba(imagen: np.ndarray, alfa: np.ndarray, margen: int = 4) -> np.ndarray | None:
    """Devuelve el recorte RGBA ajustado al sujeto, o None si la máscara está vacía."""
    ys, xs = np.nonzero(alfa > 0.5)
    if len(xs) == 0:
        return None
    alto, ancho = alfa.shape
    y0, y1 = max(0, ys.min() - margen), min(alto, ys.max() + 1 + margen)
    x0, x1 = max(0, xs.min() - margen), min(ancho, xs.max() + 1 + margen)
    a = (np.clip(alfa, 0, 1) * 255).astype(np.uint8)[..., None]
    return np.concatenate([imagen, a], axis=-1)[y0:y1, x0:x1]


# ---------------------------------------------------------------- partes

def _partes_grounded_sam2(imagen: np.ndarray, partes: dict[str, str], opciones: dict,
                          dispositivo: str) -> dict[str, np.ndarray]:
    try:
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  Sam2Model, Sam2Processor)
    except ImportError as e:
        raise RuntimeError("Las partes con 'grounded-sam2' necesitan el extra 'ia'.") from e

    id_det = opciones.get("detector", "IDEA-Research/grounding-dino-tiny")
    id_sam = opciones.get("sam", "facebook/sam2.1-hiera-tiny")
    clave = ("gsam2", id_det, id_sam, dispositivo)
    if clave not in _cache:
        _cache[clave] = (AutoProcessor.from_pretrained(id_det),
                         AutoModelForZeroShotObjectDetection.from_pretrained(id_det).to(dispositivo).eval(),
                         Sam2Processor.from_pretrained(id_sam),
                         Sam2Model.from_pretrained(id_sam).to(dispositivo).eval())
    proc_det, det, proc_sam, sam = _cache[clave]

    img = Image.fromarray(imagen)
    alto, ancho = imagen.shape[:2]
    nombres = list(partes)
    textos = [partes[n] for n in nombres]
    entradas = proc_det(images=img, text=[textos], return_tensors="pt").to(dispositivo)
    with torch.inference_mode():
        salida = det(**entradas)
    res = proc_det.post_process_grounded_object_detection(
        salida, entradas.input_ids, threshold=float(opciones.get("umbral_deteccion", 0.3)),
        text_threshold=float(opciones.get("umbral_texto", 0.25)), target_sizes=[(alto, ancho)],
    )[0]
    etiquetas = res.get("text_labels", res.get("labels"))

    # Agrupa las cajas por parte (puede haber dos brazos, dos piernas...).
    cajas: dict[str, list[list[float]]] = {}
    for caja, etiqueta in zip(res["boxes"].tolist(), etiquetas):
        for nombre, texto in partes.items():
            if texto in str(etiqueta):
                cajas.setdefault(nombre, []).append(caja)
                break
    resultado = {}
    for nombre, lista in cajas.items():
        entradas = proc_sam(images=img, input_boxes=[lista], return_tensors="pt").to(dispositivo)
        with torch.inference_mode():
            out = sam(**entradas, multimask_output=False)
        mascaras = proc_sam.post_process_masks(out.pred_masks.cpu(), entradas["original_sizes"])[0]
        resultado[nombre] = mascaras.reshape(-1, alto, ancho).any(0).numpy().astype(np.float32)
    return resultado


def _partes_sam3(imagen: np.ndarray, partes: dict[str, str], opciones: dict,
                 dispositivo: str) -> dict[str, np.ndarray]:
    try:
        import torch
        from transformers import Sam3Model, Sam3Processor
    except ImportError as e:
        raise RuntimeError("Las partes con 'sam3' necesitan el extra 'ia' ") from e

    modelo = opciones.get("sam", "facebook/sam3")
    clave = ("sam3", modelo, dispositivo)
    if clave not in _cache:
        _cache[clave] = (Sam3Processor.from_pretrained(modelo),
                         Sam3Model.from_pretrained(modelo).to(dispositivo).eval())
    proc, red = _cache[clave]
    img = Image.fromarray(imagen)
    resultado = {}
    for nombre, texto in partes.items():
        entradas = proc(images=img, text=texto, return_tensors="pt").to(dispositivo)
        with torch.inference_mode():
            salida = red(**entradas)
        res = proc.post_process_instance_segmentation(
            salida, threshold=float(opciones.get("umbral_deteccion", 0.5)), mask_threshold=0.5,
            target_sizes=entradas.get("original_sizes").tolist(),
        )[0]
        if len(res["masks"]):
            resultado[nombre] = res["masks"].cpu().numpy().any(0).astype(np.float32)
    return resultado


PARTES_PROPORCIONES = ("cabeza", "torso", "brazos", "piernas", "pies")


def _partes_proporciones(imagen: np.ndarray, partes: dict[str, str], opciones: dict,
                         dispositivo: str, alfa: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Partes de una figura humanoide por las proporciones de su silueta (sin IA).

    Solo reconoce cabeza, torso, brazos, piernas y pies; el resto de nombres
    pedidos (pelo, manos...) se ignoran.
    """
    if alfa is None:
        alfa = mascara_por_color_de_fondo(imagen, float(opciones.get("tolerancia", 30)))
    esqueleto = partes_por_proporciones(alfa, imagen)
    if esqueleto is None:
        return {}
    return {n: m.astype(np.float32) for n, m in esqueleto.partes.items() if n in partes and m.any()}


BACKENDS_PARTES = {"grounded-sam2": _partes_grounded_sam2, "sam3": _partes_sam3,
                   "proporciones": _partes_proporciones}


# ---------------------------------------------------------------- atlas

def empaquetar_atlas(recortes: dict[str, np.ndarray], ancho_max: int = 2048,
                     separacion: int = 4) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """Coloca los recortes en filas (de más alto a más bajo) dentro de un atlas RGBA."""
    orden = sorted(recortes, key=lambda k: recortes[k].shape[0], reverse=True)
    ancho_max = max([ancho_max] + [recortes[k].shape[1] + 2 * separacion for k in orden])
    posiciones: dict[str, dict[str, int]] = {}
    x = y = alto_fila = 0
    for k in orden:
        h, w = recortes[k].shape[:2]
        if x + w + separacion > ancho_max:
            x, y, alto_fila = 0, y + alto_fila + separacion, 0
        posiciones[k] = {"x": x + separacion, "y": y + separacion, "ancho": w, "alto": h}
        x += w + separacion
        alto_fila = max(alto_fila, h)
    alto_total = y + alto_fila + 2 * separacion
    return componer_atlas(recortes, posiciones, (alto_total, ancho_max)), posiciones


def componer_atlas(recortes: dict[str, np.ndarray], posiciones: dict[str, dict[str, int]],
                   forma: tuple[int, int]) -> np.ndarray:
    """Pega cada recorte en su posición; sirve para atlas paralelos (p. ej. normales)."""
    atlas = np.zeros((*forma, 4), dtype=np.uint8)
    for k, p in posiciones.items():
        if k in recortes:
            atlas[p["y"]:p["y"] + p["alto"], p["x"]:p["x"] + p["ancho"]] = recortes[k]
    return atlas


def normales_rgba(recorte: np.ndarray, fuerza: float = 1.0) -> np.ndarray:
    """Mapa de normales (RGBA) del relieve inflado de un recorte RGBA.

    Con ``fuerza`` 1 el relieve es tan alto como ancha es la zona más gruesa
    (sección circular); valores menores lo aplanan.
    """
    alfa = recorte[..., 3]
    dentro = alfa > 127
    radio = float(distancia_al_borde(dentro).max())
    normales = mapa_de_normales(inflar(dentro), fuerza * radio)
    return np.concatenate([normales, alfa[..., None]], axis=-1)


# ---------------------------------------------------------------- etapa

class Texturas(Etapa):
    nombre = "texturas"

    def ejecutar(self, ctx: Contexto) -> None:
        op = self.opciones
        if not op.get("activo", True):
            return
        if not ctx.vistas:
            ctx.vistas = {"frente": ctx.imagen}

        carpeta = Path(op.get("carpeta", "salidas")) / ctx.nombre_base / "texturas"
        (carpeta / "vistas").mkdir(parents=True, exist_ok=True)
        backend_partes = op.get("partes_backend", "ninguno")
        partes = dict(op.get("partes") or PARTES_POR_DEFECTO)
        if backend_partes != "ninguno":
            (carpeta / "partes").mkdir(exist_ok=True)

        recortes: dict[str, np.ndarray] = {}
        esqueletos: dict[str, dict] = {}
        fuerza_color = float(op.get("igualar_color", 0.0))
        referencia = None
        for nombre, vista in ctx.vistas.items():
            alfa = mascara_sujeto(vista, op, ctx.dispositivo)
            if referencia is None:
                referencia = (vista, alfa)
            elif fuerza_color > 0:
                vista = igualar_color(vista, referencia[0], fuerza_color, alfa, referencia[1])
                ctx.vistas[nombre] = vista
            recorte = recortar_rgba(vista, alfa)
            if recorte is None:
                continue
            recortes[f"vista_{nombre}"] = recorte
            ruta = carpeta / "vistas" / f"{nombre}.png"
            Image.fromarray(recorte).save(ruta)
            ctx.texturas[f"vista_{nombre}"] = ruta

            esqueleto = partes_por_proporciones(alfa, vista)
            if esqueleto is not None:
                esqueletos[nombre] = {
                    "cuello": esqueleto.cuello, "hombro_izq": esqueleto.hombro_izq,
                    "hombro_der": esqueleto.hombro_der, "cadera": esqueleto.cadera,
                    "pies": esqueleto.pies, "alto": esqueleto.alto,
                }

            if backend_partes == "ninguno":
                continue
            if backend_partes not in BACKENDS_PARTES:
                raise ValueError(f"Backend de partes desconocido: {backend_partes!r} "
                                 f"(grounded-sam2 | sam3 | proporciones | ninguno)")
            if backend_partes == "proporciones":
                mascaras = _partes_proporciones(vista, partes, op, ctx.dispositivo, alfa)
            else:
                mascaras = BACKENDS_PARTES[backend_partes](vista, partes, op, ctx.dispositivo)
            for parte, m in mascaras.items():
                recorte_parte = recortar_rgba(vista, m * (alfa > 0.5))
                if recorte_parte is None:
                    continue
                clave = f"{nombre}_{parte}"
                recortes[clave] = recorte_parte
                ruta = carpeta / "partes" / f"{clave}.png"
                Image.fromarray(recorte_parte).save(ruta)
                ctx.texturas[clave] = ruta

        if ctx.extra.get("hoja") is not None:
            Image.fromarray(ctx.extra["hoja"]).save(carpeta / "hoja.png")
        if esqueletos:
            (carpeta / "esqueleto.json").write_text(
                json.dumps(esqueletos, ensure_ascii=False, indent=2), encoding="utf-8")

        if not recortes:
            return
        relleno = int(op.get("relleno_bordes", 0))
        atlas, posiciones = empaquetar_atlas(recortes, int(op.get("ancho_atlas", 2048)),
                                             separacion=max(4, relleno))
        if relleno > 0:
            atlas = rellenar_bordes(atlas, relleno)
        Image.fromarray(atlas).save(carpeta / "atlas.png")
        (carpeta / "atlas.json").write_text(json.dumps(
            {"ancho": atlas.shape[1], "alto": atlas.shape[0], "regiones": posiciones},
            ensure_ascii=False, indent=2), encoding="utf-8")
        ctx.texturas["atlas"] = carpeta / "atlas.png"

        if op.get("normales", False):
            (carpeta / "normales").mkdir(exist_ok=True)
            fuerza = float(op.get("fuerza_normales", 1.0))
            normales = {k: normales_rgba(r, fuerza) for k, r in recortes.items()}
            for k, n in normales.items():
                if k.startswith("vista_"):
                    Image.fromarray(n).save(carpeta / "normales" / f"{k[len('vista_'):]}.png")
            atlas_n = componer_atlas(normales, posiciones, atlas.shape[:2])
            if relleno > 0:
                atlas_n = rellenar_bordes(atlas_n, relleno)
            Image.fromarray(atlas_n).save(carpeta / "atlas_normales.png")
            ctx.texturas["atlas_normales"] = carpeta / "atlas_normales.png"
