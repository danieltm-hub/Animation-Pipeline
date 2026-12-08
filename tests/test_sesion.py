"""Sesión por etapas e interfaz visual (lógica sin navegador)."""

import numpy as np
import pytest
from PIL import Image

from animation_pipeline import cargar_config
from animation_pipeline.sesion import DESACTUALIZADO, ERROR, HECHO, MANUAL, PENDIENTE, Sesion
from animation_pipeline.stages import ETAPAS, Etapa, etapas_por_defecto


@pytest.fixture
def figura(tmp_path):
    """Silueta sobre fondo blanco: sirve para el perfil sin_ia."""
    datos = np.full((160, 120, 3), 255, np.uint8)
    datos[20:40, 50:70] = (230, 180, 150)     # cabeza
    datos[40:100, 40:80] = (40, 80, 200)      # torso
    datos[100:150, 45:58] = datos[100:150, 62:75] = (60, 60, 60)
    ruta = tmp_path / "figura.png"
    Image.fromarray(datos).save(ruta)
    return ruta


@pytest.fixture
def sesion(figura, tmp_path):
    config = cargar_config("sin_ia").con_cambios({"exportacion": {"carpeta": str(tmp_path / "salidas")}})
    s = Sesion(config)
    s.nueva_entrada(figura)
    return s


def test_registro_coincide_con_etapas_por_defecto():
    config = cargar_config("sin_ia")
    assert [e.nombre for e in etapas_por_defecto(config)] == [d.nombre for d in ETAPAS]
    assert [e.nombre for e in etapas_por_defecto(config, animar=False)] == [
        d.nombre for d in ETAPAS if not d.de_animacion]
    vistas = next(d for d in ETAPAS if d.nombre == "vistas")
    assert vistas.opciones(config)["resolucion_max"] == config.carga["resolucion_max"]


def test_ejecutar_una_etapa_usa_las_anteriores(sesion):
    sesion.ejecutar_hasta("carga")
    sesion.ejecutar_etapa("profundidad")      # sin vistas ni texturas
    assert sesion.estado("profundidad") == HECHO
    assert sesion.estado("vistas") == PENDIENTE
    ctx = sesion.contexto()
    assert ctx.profundidad.shape == ctx.imagen.shape[:2]


def test_repetir_una_etapa_no_acumula_sus_cambios(sesion):
    sesion.config = sesion.config.con_cambios({"segmentacion": {"inflado": 0.5}})
    sesion.ejecutar_hasta("profundidad")
    original = sesion.contexto(hasta="segmentacion").profundidad
    sesion.ejecutar_etapa("segmentacion")
    primera = sesion.contexto().profundidad
    sesion.ejecutar_etapa("segmentacion")
    assert np.array_equal(sesion.contexto().profundidad, primera)
    assert not np.array_equal(primera, original)
    # El resultado de la etapa de profundidad no se ha tocado.
    assert sesion.resultados["profundidad"].campos["profundidad"] is original


def test_estados_desactualizados(sesion):
    sesion.ejecutar_todo()
    assert all(sesion.estado(d.nombre) == HECHO for d in ETAPAS)
    sesion.ejecutar_etapa("profundidad")
    assert sesion.estado("carga") == HECHO
    assert sesion.estado("segmentacion") == DESACTUALIZADO
    assert sesion.estado("exportacion") == DESACTUALIZADO
    sesion.ejecutar_hasta("exportacion")
    assert sesion.estado("exportacion") == HECHO

    sesion.cambiar_config(sesion.config.con_cambios({"animacion": {"movimiento": "zoom"}}))
    assert sesion.estado("animacion") == DESACTUALIZADO
    assert sesion.estado("segmentacion") == HECHO


def test_resultado_propio_sustituye_a_la_etapa(sesion):
    sesion.ejecutar_hasta("carga")
    alto, ancho = sesion.contexto().imagen.shape[:2]
    mapa = np.linspace(0, 1, alto * ancho, dtype=np.float32).reshape(alto, ancho)
    sesion.fijar_resultado("profundidad", profundidad=mapa)
    assert sesion.estado("profundidad") == MANUAL
    sesion.ejecutar_etapa("animacion")
    assert sesion.contexto(hasta="animacion").profundidad is mapa
    assert sesion.contexto().fotogramas


def test_error_queda_registrado(sesion):
    with pytest.raises(RuntimeError):
        sesion.ejecutar_etapa("exportacion")    # no hay fotogramas
    assert sesion.estado("exportacion") == ERROR
    assert "fotogramas" in sesion.resultados["exportacion"].error


def test_nueva_entrada_borra_resultados(sesion, figura):
    sesion.ejecutar_hasta("carga")
    sesion.nueva_entrada(texto="a robot")
    assert sesion.resultados == {} and sesion.ruta_imagen is None


class _Marca(Etapa):
    nombre = "marca"

    def ejecutar(self, ctx):
        ctx.extra["marca"] = self.opciones.get("valor")


def test_sesion_acepta_etapas_propias(figura):
    from animation_pipeline.stages import DefinicionEtapa, definicion

    etapas = (definicion("carga"), DefinicionEtapa("marca", "Marca", _Marca, "carga"))
    s = Sesion(cargar_config("sin_ia"), etapas)
    s.nueva_entrada(figura)
    s.ejecutar_hasta("marca")
    assert "marca" in s.resultados["marca"].extra


# ---------------------------------------------------------------- interfaz (sin Gradio)

def test_esquema_lee_ayuda_y_opciones_del_yaml():
    from animation_pipeline.gui.esquema import anidar, campos_de

    config = cargar_config("ligero")
    campos = {c.ruta: c for c in campos_de("animacion", config.animacion)}
    assert campos[("animacion", "backend")].opciones == ("parallax", "procedural", "wan2.2")
    assert campos[("animacion", "movimiento")].opciones == ("circulo", "horizontal", "zoom")
    assert ("animacion", "personaje", "cabeza") in campos          # el diccionario se abre
    assert "grados" in campos[("animacion", "personaje", "cabeza")].ayuda
    general = campos_de(None, {"dispositivo": "auto"})
    assert general[0].opciones == ("auto", "cpu", "cuda", "mps")
    assert anidar(("a", "b"), 1) == {"a": {"b": 1}}


def test_acciones_de_la_interfaz(figura, tmp_path):
    from animation_pipeline.gui import acciones
    from animation_pipeline.gui.estado import EstadoGUI, tabla_estados

    e = EstadoGUI.nuevo("sin_ia")
    acciones.cambiar_opcion(e, ("exportacion", "carpeta"), str(tmp_path / "salidas"))
    assert acciones.fijar_entrada(e, str(figura), "").startswith("Entrada lista")
    assert acciones.ejecutar_hasta(e, "animacion").startswith("Listo")
    assert acciones.ejecutar_etapa(e, "generacion").startswith("Listo")   # sin texto: no hace nada

    acciones.cambiar_opcion(e, ("animacion", "personaje", "cabeza"), 10.0)
    assert e.config.animacion["personaje"]["cabeza"] == 10.0
    assert e.config.animacion["personaje"]["brazos"] > 0     # el resto se conserva
    assert e.sesion.estado("animacion") == DESACTUALIZADO

    acciones.cambiar_opcion(e, ("dispositivo",), "cpu")
    assert e.config.dispositivo == "cpu"

    mensaje = acciones.ejecutar_etapa(e, "vistas")
    assert mensaje.startswith("Listo")
    assert len(tabla_estados(e.sesion)) == len(ETAPAS)

    destino = tmp_path / "perfiles.yaml"
    assert "guardado" in acciones.guardar_perfil(e, "mio", str(destino))
    copia = cargar_config("mio", destino)
    assert copia.animacion["personaje"]["cabeza"] == 10.0 and copia.dispositivo == "cpu"


def test_error_de_etapa_no_rompe_la_interfaz(figura):
    from animation_pipeline.gui import acciones
    from animation_pipeline.gui.estado import EstadoGUI

    e = EstadoGUI.nuevo("sin_ia")
    acciones.fijar_entrada(e, str(figura), "")
    mensaje = acciones.ejecutar_etapa(e, "exportacion")
    assert mensaje.startswith("Error") and "fotogramas" in mensaje
    assert any("RuntimeError" in linea for linea in e.registro)


def test_resultado_propio_desde_imagen(figura, tmp_path):
    from animation_pipeline.gui import acciones
    from animation_pipeline.gui.estado import EstadoGUI

    e = EstadoGUI.nuevo("sin_ia")
    acciones.fijar_entrada(e, str(figura), "")
    acciones.ejecutar_hasta(e, "carga")
    ruta = tmp_path / "mascara.png"
    Image.fromarray(np.full((50, 40), 255, np.uint8)).save(ruta)
    acciones.usar_resultado_propio(e, "segmentacion", str(ruta))
    ctx = e.sesion.contexto()
    assert ctx.mascara.shape == ctx.imagen.shape[:2] and ctx.mascara.max() == 1.0


def test_app_se_construye():
    pytest.importorskip("gradio")
    from animation_pipeline.gui.app import crear_app

    assert crear_app("sin_ia") is not None


def test_temas():
    pytest.importorskip("gradio")
    from animation_pipeline.gui import temas

    assert temas.aplicar("no-existe", "raro") == (temas.POR_DEFECTO, "Sistema", "")
    nombre, modo, hoja = temas.aplicar("Océano", "Oscuro")
    assert (nombre, modo) == ("Océano", "Oscuro")
    assert "<style" in hoja and ":root" in hoja and ".dark" in hoja
    assert "localStorage" in temas.JS_CARGAR and "dark" in temas.JS_CAMBIAR
