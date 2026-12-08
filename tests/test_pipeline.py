import numpy as np
import pytest
from PIL import Image

from animation_pipeline import Pipeline, cargar_config
from animation_pipeline.config import perfiles_disponibles
from animation_pipeline.stages.animacion import rellenar, renderizar_fotograma
from animation_pipeline.stages.animacion_wan import _tamano
from animation_pipeline.stages.profundidad import suavizar


@pytest.fixture
def imagen(tmp_path):
    rng = np.random.default_rng(0)
    datos = rng.integers(0, 255, (101, 151, 3), dtype=np.uint8)
    ruta = tmp_path / "entrada.png"
    Image.fromarray(datos).save(ruta)
    return ruta


def test_perfiles_heredan_valores_comunes():
    assert {"ligero", "medio", "alto", "sin_ia"} <= set(perfiles_disponibles())
    ligero = cargar_config("ligero")
    assert ligero.carga["resolucion_max"] == 768          # viene de "comun"
    assert ligero.profundidad["backend"] == "depth-anything-3"
    assert ligero.segmentacion["backend"] == "birefnet"
    assert ligero.animacion["backend"] == "procedural"
    assert ligero.animacion["personaje"]["respirar"] > 0     # viene de "comun"
    assert "TI2V-5B" in cargar_config("medio").animacion["modelo"]
    assert "A14B" in cargar_config("alto").animacion["modelo"]


def test_modelos_por_defecto_con_licencia_abierta():
    # Las variantes DA3 Large/Giant y DA V2 Base/Large son no comerciales.
    for perfil in ("ligero", "medio", "alto"):
        modelo = cargar_config(perfil).profundidad["modelo"]
        assert modelo in {"depth-anything/DA3-SMALL", "depth-anything/DA3-BASE",
                          "depth-anything/DA3MONO-LARGE", "depth-anything/DA3METRIC-LARGE"}


def test_perfil_desconocido():
    with pytest.raises(ValueError, match="Perfil desconocido"):
        cargar_config("no-existe")


def test_pipeline_sin_ia_genera_gif(imagen, tmp_path):
    config = cargar_config("sin_ia").con_cambios({"exportacion": {"guardar_profundidad": True}})
    salida = tmp_path / "anim.gif"
    ctx = Pipeline(config).ejecutar(imagen, salida)

    assert ctx.imagen.shape == (100, 150, 3)  # dimensiones pares
    assert ctx.profundidad.min() == 0.0 and ctx.profundidad.max() == 1.0
    assert ctx.mascara is not None and ctx.mascara.shape == (100, 150)
    assert len(ctx.fotogramas) == 24  # 12 fps * 2 s
    assert salida.exists()
    assert (tmp_path / "anim_profundidad.png").exists()
    with Image.open(salida) as gif:
        assert gif.n_frames > 1


def test_sin_movimiento_la_imagen_no_cambia():
    img = np.random.default_rng(1).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    prof = np.random.default_rng(2).random((40, 60), dtype=np.float32)
    out = renderizar_fotograma(img, prof, 0.0, 0.0, 0.0, 0.05)
    assert np.array_equal(out, img)


def test_lo_cercano_se_mueve_mas_que_el_fondo():
    img = np.zeros((20, 100, 3), dtype=np.uint8)
    img[:, 50] = 255
    prof = np.zeros((20, 100), dtype=np.float32)
    prof[10:] = 1.0  # mitad inferior cerca
    out = renderizar_fotograma(img, prof, 1.0, 0.0, 0.0, 0.05)
    assert out[5, 50].max() == 255           # el fondo no se mueve
    assert out[15, 50].max() < 255           # lo cercano se desplaza


def test_suavizado_conserva_forma():
    mapa = np.random.default_rng(3).random((30, 40), dtype=np.float32)
    assert suavizar(mapa, 2).shape == mapa.shape


def test_rellenar_tapa_el_hueco_con_el_entorno():
    img = np.full((40, 40, 3), 100, dtype=np.uint8)
    img[15:25, 15:25] = 255                 # "sujeto"
    hueco = np.zeros((40, 40), dtype=bool)
    hueco[15:25, 15:25] = True
    fondo = rellenar(img, hueco)
    assert np.allclose(fondo[20, 20], 100, atol=1)
    assert np.array_equal(fondo[~hueco], img[~hueco].astype(np.float32))


def test_tamano_wan_respeta_area_y_multiplos():
    class Pipe:
        vae_scale_factor_spatial = 16
        class transformer:
            class config:
                patch_size = (1, 2, 2)
    alto, ancho = _tamano(Pipe, 768, 1024, 480 * 832)
    assert alto % 32 == 0 and ancho % 32 == 0
    assert alto * ancho <= 480 * 832
    assert abs(ancho / alto - 1024 / 768) < 0.1


# ---------------------------------------------------------------- vistas y texturas

from animation_pipeline.stages import generacion as gen_mod  # noqa: E402
from animation_pipeline.stages.texturas import empaquetar_atlas  # noqa: E402
from animation_pipeline.stages.vistas import cortar_hoja  # noqa: E402


def _hoja_sintetica(n=4, ancho_vista=120, alto=160):
    """Hoja blanca con n figuras de colores distintos separadas por fondo."""
    hoja = np.full((alto, ancho_vista * n, 3), 255, dtype=np.uint8)
    for i in range(n):
        x0 = i * ancho_vista + 30 + i * 3
        hoja[20:140, x0:x0 + 50] = (40 * i + 20, 100, 200 - 40 * i)   # cuerpo
        hoja[5:20, x0 + 15:x0 + 35] = (200, 150, 120)                  # cabeza
    return hoja


def test_cortar_hoja_encuentra_cada_vista():
    trozos = cortar_hoja(_hoja_sintetica(), 4)
    assert len(trozos) == 4
    cuerpos = [(40 * i + 20, 100, 200 - 40 * i) for i in range(4)]
    for i, t in enumerate(trozos):
        colores = {tuple(int(v) for v in c) for c in t.reshape(-1, 3)}
        assert [c in colores for c in cuerpos] == [j == i for j in range(4)]


def test_cortar_hoja_sin_separacion_usa_columnas_iguales():
    lisa = np.zeros((50, 200, 3), dtype=np.uint8)
    lisa[:, :] = (10, 200, 10)
    lisa[0, 0] = (0, 0, 0)
    trozos = cortar_hoja(lisa, 4, tolerancia=1000)
    assert [t.shape[1] for t in trozos] == [50, 50, 50, 50]


def test_atlas_no_solapa_recortes():
    rng = np.random.default_rng(0)
    recortes = {f"r{i}": np.full((rng.integers(10, 60), rng.integers(10, 80), 4), i + 1, np.uint8)
                for i in range(12)}
    atlas, pos = empaquetar_atlas(recortes, ancho_max=200)
    for k, p in pos.items():
        zona = atlas[p["y"]:p["y"] + p["alto"], p["x"]:p["x"] + p["ancho"]]
        assert np.array_equal(zona, recortes[k])   # nadie pisó este recorte
        assert p["x"] + p["ancho"] <= atlas.shape[1]


def test_texto_a_vistas_y_texturas_sin_descargar_modelos(tmp_path, monkeypatch):
    hoja = _hoja_sintetica()

    class PipeFalso:
        def __call__(self, prompt, height, width, **kw):
            assert "turnaround" in prompt and "knight" in prompt
            return type("R", (), {"images": [Image.fromarray(hoja)]})()

    monkeypatch.setattr(gen_mod, "cargar_pipeline", lambda *a, **k: PipeFalso())
    config = cargar_config("sin_ia").con_cambios({
        "vistas": {"backend": "hoja"},
        "texturas": {"recorte": "color"},
        "exportacion": {"carpeta": str(tmp_path)},
    })
    ctx = Pipeline(config).ejecutar(texto="a knight", ruta_salida=tmp_path / "anim.gif")

    assert list(ctx.vistas) == ["frente", "derecha", "espalda", "izquierda"]
    carpeta = tmp_path / "a_knight" / "texturas"
    for v in ctx.vistas:
        with Image.open(carpeta / "vistas" / f"{v}.png") as img:
            assert img.mode == "RGBA"
            assert np.asarray(img)[..., 3].min() == 0      # el fondo es transparente
    import json
    datos = json.loads((carpeta / "atlas.json").read_text(encoding="utf-8"))
    assert {k for k in datos["regiones"] if k.startswith("vista_")} == {f"vista_{v}" for v in ctx.vistas}
    assert "frente_cabeza" in datos["regiones"]               # partes por proporciones
    assert (carpeta / "atlas_normales.png").exists()
    assert set(json.loads((carpeta / "esqueleto.json").read_text(encoding="utf-8"))) == set(ctx.vistas)
    assert (carpeta / "hoja.png").exists()
    assert (tmp_path / "anim.gif").exists()                  # y se animó la vista frontal


def test_foto_normal_no_se_corta_como_hoja(imagen, tmp_path):
    config = cargar_config("sin_ia").con_cambios({
        "vistas": {"backend": "hoja"}, "exportacion": {"carpeta": str(tmp_path)}})
    ctx = Pipeline(config, animar=False).ejecutar(imagen)
    assert list(ctx.vistas) == ["frente"]


# ---------------------------------------------------------------- procedural

from animation_pipeline.procedural import (  # noqa: E402
    distancia_al_borde, igualar_color, inflar, mapa_de_normales, partes_por_proporciones,
    rellenar_bordes)
from animation_pipeline.stages.animacion_procedural import Deformador  # noqa: E402


def _silueta_humanoide(alto=200, ancho=150):
    """Silueta de frente: cabeza, cuello, tronco, brazos separados y dos piernas."""
    m = np.zeros((alto, ancho), dtype=bool)
    yy, xx = np.mgrid[0:alto, 0:ancho]
    m |= (xx - 75) ** 2 + (yy - 22) ** 2 < 14 ** 2      # cabeza
    m[34:42, 70:80] = True                                # cuello
    m[42:110, 50:100] = True                              # tronco
    m[45:115, 36:46] = True                               # brazo izq.
    m[45:115, 104:114] = True                             # brazo der.
    m[45:52, 46:50] = m[45:52, 100:104] = True            # hombros
    m[110:190, 52:73] = m[110:190, 77:98] = True          # piernas
    return m


def test_distancia_al_borde_aproxima_euclidea():
    m = np.zeros((41, 41), dtype=bool)
    m[5:36, 5:36] = True
    d = distancia_al_borde(m)
    assert d[20, 20] == pytest.approx(16, abs=1)          # centro de un cuadrado de 31
    assert d[5, 20] == 1 and d[0, 0] == 0


def test_inflar_es_maximo_en_lo_grueso_y_cero_fuera():
    m = _silueta_humanoide()
    r = inflar(m)
    assert r.max() == pytest.approx(1.0) and r[~m].max() == 0
    assert r[75, 75] > r[80, 41]                          # el tronco sobresale más que el brazo
    assert r[80, 41] > 0


def test_partes_por_proporciones_encuentra_cuello_y_entrepierna():
    m = _silueta_humanoide()
    e = partes_por_proporciones(m)
    assert 32 <= e.cuello[1] <= 44
    assert 108 <= e.cadera[1] <= 112
    p = e.partes
    assert p["cabeza"][22, 75] and p["torso"][75, 75]
    assert p["brazos"][80, 41] and p["brazos"][80, 108]
    assert p["piernas"][150, 60] and p["pies"][188, 60]
    cubierto = np.any(np.stack(list(p.values())), axis=0)
    assert (m & ~cubierto).sum() == 0                     # todo el sujeto queda asignado
    assert partes_por_proporciones(np.zeros((10, 10))) is None


def test_mapa_de_normales_plano_apunta_a_la_camara():
    n = mapa_de_normales(np.zeros((8, 8), np.float32))
    assert np.all(n == [128, 128, 255])


def test_rellenar_bordes_no_toca_lo_opaco():
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[5:15, 5:15] = (200, 50, 10, 255)
    out = rellenar_bordes(rgba, 3)
    assert np.array_equal(out[..., 3], rgba[..., 3])
    assert tuple(out[3, 10, :3]) == (200, 50, 10)         # 2 px fuera: color extendido
    assert tuple(out[0, 0, :3]) == (0, 0, 0)              # lejos: sin tocar


def test_igualar_color_acerca_la_media():
    ref = np.full((10, 10, 3), 100, np.uint8)
    img = np.full((10, 10, 3), 160, np.uint8)
    assert igualar_color(img, ref, 1.0)[0, 0, 0] == 100
    assert igualar_color(img, ref, 0.5)[0, 0, 0] == 130


def test_deformador_fija_los_pies_y_vuelve_al_inicio():
    m = _silueta_humanoide()
    deformador = Deformador(partes_por_proporciones(m), m.shape, {"rebote": 0.0})
    dx, dy = deformador.campo(0.25)
    assert np.abs(dx[:30]).max() > 1                      # la cabeza se mueve
    assert np.abs(dx[188, 52:98]).max() < 0.5             # los pies no
    dx0, dy0 = deformador.campo(0.0)
    dx1, dy1 = deformador.campo(1.0)
    assert np.allclose(dx0, dx1, atol=1e-3) and np.allclose(dy0, dy1, atol=1e-3)


def test_animacion_procedural_sin_personaje_es_el_parallax(tmp_path):
    img = np.full((80, 60, 3), 240, np.uint8)
    img[20:70, 20:40] = (30, 60, 200)
    ruta = tmp_path / "f.png"
    Image.fromarray(img).save(ruta)
    quieto = {k: 0.0 for k in ("respirar", "balanceo", "rebote", "cabeza", "brazos")}
    base = cargar_config("sin_ia").con_cambios({"texturas": {"activo": False},
                                                "animacion": {"personaje": quieto}})
    proc = Pipeline(base).ejecutar(ruta, tmp_path / "a.gif")
    par = Pipeline(base.con_cambios({"animacion": {"backend": "parallax"}})).ejecutar(ruta, tmp_path / "b.gif")
    for a, b in zip(proc.fotogramas, par.fotogramas):
        assert np.abs(a.astype(int) - b).max() <= 1


def test_profundidad_inflada_pone_el_sujeto_delante(tmp_path):
    img = np.full((80, 60, 3), 240, np.uint8)
    img[20:70, 20:40] = (30, 60, 200)
    ruta = tmp_path / "f.png"
    Image.fromarray(img).save(ruta)
    ctx = Pipeline(cargar_config("sin_ia"), animar=True).ejecutar(ruta, tmp_path / "a.gif")
    assert ctx.profundidad[45, 30] > ctx.profundidad[45, 5] + 0.3
    assert ctx.mascara[45, 30] > 0.9 and ctx.mascara[45, 5] < 0.1


def test_hoja_de_entrada_conserva_resolucion_por_vista(tmp_path):
    hoja = np.kron(_hoja_sintetica(), np.ones((4, 4, 1), dtype=np.uint8))   # 1920 x 640
    ruta = tmp_path / "hoja.png"
    Image.fromarray(hoja).save(ruta)
    config = cargar_config("sin_ia").con_cambios({
        "vistas": {"backend": "hoja", "entrada_es_hoja": True},
        "exportacion": {"carpeta": str(tmp_path)}})
    ctx = Pipeline(config, animar=False).ejecutar(ruta)
    assert max(ctx.vistas["derecha"].shape[:2]) >= 500       # no 512 / 4
