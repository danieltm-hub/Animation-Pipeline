import numpy as np
import pytest
from PIL import Image

from animation_pipeline import Pipeline, cargar_config
from animation_pipeline.config import perfiles_disponibles
from animation_pipeline.stages.animacion import renderizar_fotograma
from animation_pipeline.stages.profundidad import suavizar


@pytest.fixture
def imagen(tmp_path):
    rng = np.random.default_rng(0)
    datos = rng.integers(0, 255, (101, 151, 3), dtype=np.uint8)
    ruta = tmp_path / "entrada.png"
    Image.fromarray(datos).save(ruta)
    return ruta


def test_perfiles_heredan_valores_comunes():
    assert {"rapido", "equilibrado", "calidad", "sin_ia"} <= set(perfiles_disponibles())
    rapido = cargar_config("rapido")
    assert rapido.carga["resolucion_max"] == 512
    assert rapido.animacion["movimiento"] == "circulo"  # viene de "comun"
    assert "Small" in rapido.profundidad["modelo"]
    assert "Large" in cargar_config("calidad").profundidad["modelo"]


def test_perfil_desconocido():
    with pytest.raises(ValueError, match="Perfil desconocido"):
        cargar_config("no-existe")


def test_pipeline_sin_ia_genera_gif(imagen, tmp_path):
    config = cargar_config("sin_ia").con_cambios({"exportacion": {"guardar_profundidad": True}})
    salida = tmp_path / "anim.gif"
    ctx = Pipeline(config).ejecutar(imagen, salida)

    assert ctx.imagen.shape == (100, 150, 3)  # dimensiones pares
    assert ctx.profundidad.min() == 0.0 and ctx.profundidad.max() == 1.0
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
