# Animation-Pipeline

Pipeline en Python que convierte una imagen fija en una animación, con modelos
de IA que corren en local, en la propia laptop. Tiene tres niveles según el
hardware: el **ligero** da a la imagen un efecto 3D (parallax) en segundos; el
**medio** y el **alto** generan vídeo nuevo con un modelo de vídeo.

```
imagen ──► carga ──► profundidad ──► segmentación ──► animación ──► exportación
                     Depth Anything 3   BiRefNet        parallax 2.5D    .gif / .mp4
                                                        o Wan 2.2
```

Todos los modelos que usan los perfiles por defecto tienen licencia **Apache 2.0
o MIT**, que permite uso comercial.

## Modelos y por qué se eligieron

### Depth Anything 3: profundidad

**Qué hace.** Mira la imagen y estima a qué distancia está cada píxel. El
resultado es un mapa de profundidad: una imagen en escala de grises donde lo
claro está cerca y lo oscuro lejos. Es la base de todo el pipeline: en el nivel
ligero decide cuánto se mueve cada píxel, y en los demás se guarda para guiar o
revisar el vídeo.

**Por qué este.** Es el modelo abierto de profundidad monocular más reciente
(ByteDance, noviembre de 2025) y mejora a Depth Anything V2. Sus variantes
pequeñas caben en cualquier laptop. Además, a diferencia de V2, tiene una
variante grande con licencia libre: en V2, Base y Large son no comerciales.

| Variante              | Parámetros | VRAM aprox. | Licencia   | Dónde se usa                           |
|-----------------------|-----------:|------------:|------------|----------------------------------------|
| `DA3-SMALL`           |     0,08 B |     < 1 GB  | Apache 2.0 | Opción si el nivel ligero va justo de memoria |
| `DA3-BASE`            |     0,12 B |      ~1 GB  | Apache 2.0 | Nivel ligero                           |
| `DA3MONO-LARGE`       |     0,35 B |   ~2–3 GB   | Apache 2.0 | Niveles medio y alto: la mejor calidad con licencia libre |
| `DA3METRIC-LARGE`     |     0,35 B |   ~2–3 GB   | Apache 2.0 | Opcional, si se necesita la distancia en metros |

Las variantes `DA3-LARGE` y `DA3-GIANT` son CC BY-NC 4.0 (no comerciales) y no
se usan.

Alternativa incluida: `depth-anything-v2` con el modelo Small (Apache 2.0). Se
instala solo con `transformers`, sin el repositorio de DA3.

### BiRefNet: separar el sujeto del fondo

**Qué hace.** Recorta el sujeto principal de la imagen (una persona, un
animal, un objeto) con bordes finos y devuelve una máscara. En el nivel ligero
el sujeto se mueve como una capa aparte sobre el fondo, y el hueco que deja se
rellena, lo que evita que el sujeto se "estire" o se deforme al mover la
cámara.

**Por qué este.** Licencia MIT, es ligero (~0,2 B parámetros, 2–4 GB de VRAM) y
funciona sin indicarle nada: no hace falta hacer clic ni escribir qué
recortar. Se descartaron RMBG-2.0, que recorta algo mejor pero es no comercial,
y SAM 3, que permite elegir objetos por texto pero pide 10–12 GB de VRAM.

Alternativa sin modelo: `segmentacion.backend: umbral` corta el propio mapa de
profundidad (lo más cercano es el sujeto). Cuesta cero memoria extra, pero los
bordes son más toscos.

### Parallax 2.5D: animación del nivel ligero

**Qué hace.** No es un modelo de IA, es código propio con NumPy. Mueve una
cámara virtual (en círculo, de lado a lado o con zoom) y desplaza cada píxel
según su cercanía: lo cercano se mueve más que el fondo, y eso da sensación de
volumen.

**Por qué.** Tarda segundos, funciona en cualquier laptop (incluso sin GPU) y
conserva la imagen original sin inventar nada. Sirve para validar la etapa de
profundidad antes de pasar a los modelos de vídeo.

### Wan 2.2: animación de los niveles medio y alto

**Qué hace.** Genera un vídeo nuevo de unos 5 segundos a partir de la imagen,
con movimiento propio del sujeto (gestos, pelo, agua, ropa) y no solo de la
cámara. Se le puede describir el movimiento con `--prompt`.

**Por qué este.** Es el mejor modelo de vídeo con pesos abiertos que cabe en
una laptop (Alibaba, Apache 2.0). Los modelos más nuevos de 2026 (LTX-2.5,
Wan 3.0, MiniMax H3) no tienen pesos abiertos o necesitan 32 GB de VRAM.
HunyuanVideo 1.5 es rápido pero su licencia excluye la UE, Reino Unido y Corea
del Sur.

| Variante                    | Parámetros       | VRAM          | Nivel  |
|-----------------------------|------------------|---------------|--------|
| `Wan2.2-TI2V-5B`            | 5 B              | 8–12 GB con descarga a CPU | Medio |
| `Wan2.2-I2V-A14B` (GGUF Q4/Q5) | 14 B, dos expertos | 12–16 GB a 480p | Alto |

El 14B tiene dos "expertos": uno da la forma general del vídeo y otro los
detalles. Sin cuantizar no cabe en una laptop; con archivos GGUF Q4 o Q5 sí.

## Niveles de configuración

| Nivel    | Resultado                                     | Profundidad     | Segmentación | Animación             | VRAM / RAM          | Tiempo por clip |
|----------|-----------------------------------------------|-----------------|--------------|-----------------------|---------------------|-----------------|
| `ligero` | Efecto 3D con la imagen original              | DA3-BASE        | BiRefNet     | Parallax 2.5D         | 4 GB / 16 GB        | segundos        |
| `medio`  | Vídeo nuevo con movimiento del sujeto         | DA3MONO-LARGE   | —            | Wan 2.2 TI2V-5B       | 8–12 GB / 32 GB     | ~5–10 min       |
| `alto`   | Vídeo nuevo, modelo más grande                | DA3MONO-LARGE   | —            | Wan 2.2 I2V-A14B GGUF | 12–16 GB / 32–64 GB | ~10–20 min      |
| `sin_ia` | Prueba del pipeline sin descargar modelos     | gradiente       | umbral       | Parallax 2.5D         | —                   | segundos        |

GPU de laptop de referencia: RTX 4060/5060 (8 GB) para el ligero, RTX 4080/5070 Ti
(12 GB) para el medio y RTX 4090/5080 (16 GB) para el alto. Los niveles medio y
alto necesitan GPU NVIDIA; en Mac o en CPU solo es práctico el ligero.

Los tiempos son estimaciones de pruebas publicadas en GPU de escritorio; en una
laptop serán algo mayores.

## Instalación

Requiere Python 3.10 a 3.13.

```bash
git clone https://github.com/danieltm-hub/Animation-Pipeline.git
cd Animation-Pipeline
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

pip install -e ".[ia,da3,video]"        # Nivel ligero
pip install -e ".[ia,da3,wan,video]"    # Todos los niveles
# pip install -e .                      # Mínimo: solo el perfil sin_ia y salida GIF
```

Si tienes GPU NVIDIA, instala antes la versión de PyTorch para tu CUDA siguiendo
<https://pytorch.org/get-started/locally/>.

La primera ejecución descarga los modelos desde Hugging Face. Después se usa la
copia en caché. BiRefNet se carga con `trust_remote_code=True`, porque publica
su arquitectura como código en su repositorio de Hugging Face.

### Nivel alto: archivos GGUF

Descarga los dos archivos GGUF (experto de alto ruido y de bajo ruido) de Wan
2.2 I2V A14B en Q4 o Q5, por ejemplo desde
[bullerwins/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF),
y pon sus rutas en `config/default.yaml`:

```yaml
alto:
  animacion:
    gguf_transformer: /ruta/experto_alto_ruido_Q4_K_M.gguf   # nombres de ejemplo
    gguf_transformer_2: /ruta/experto_bajo_ruido_Q4_K_M.gguf
```

## Uso

```bash
# Nivel ligero (por defecto)
animation-pipeline foto.jpg

# Elegir movimiento de cámara y guardar el mapa de profundidad
animation-pipeline foto.jpg --movimiento zoom --guardar-profundidad -v

# Nivel medio, describiendo el movimiento
animation-pipeline foto.jpg --perfil medio --prompt "el pelo se mueve con el viento" --semilla 42

# Probar sin modelos de IA
animation-pipeline foto.jpg --perfil sin_ia

animation-pipeline --listar-perfiles
```

Desde Python:

```python
from animation_pipeline import Pipeline, cargar_config

config = cargar_config("ligero")
ctx = Pipeline(config).ejecutar("foto.jpg", "salidas/foto.gif")
print(ctx.ruta_salida, ctx.tiempos)
```

## Configuración

Todo se define en [`config/default.yaml`](config/default.yaml). La sección
`comun` tiene los valores por defecto y cada perfil sobrescribe solo lo que
cambia. Puedes usar tu propio archivo con `--config mi_config.yaml`.

| Clave                          | Qué controla                                                     |
|--------------------------------|------------------------------------------------------------------|
| `dispositivo`                  | `auto`, `cpu`, `cuda` o `mps`                                    |
| `carga.resolucion_max`         | Lado mayor de la imagen de trabajo, en píxeles                   |
| `profundidad.backend`          | `depth-anything-3`, `depth-anything-v2` o `gradiente`            |
| `profundidad.modelo`           | Modelo de Hugging Face o carpeta local                           |
| `profundidad.suavizado`        | Desenfoque del mapa; reduce artefactos en los bordes             |
| `segmentacion.backend`         | `birefnet`, `umbral` o `ninguno`                                 |
| `animacion.backend`            | `parallax` o `wan2.2`                                            |
| `animacion.movimiento`         | Parallax: `circulo`, `horizontal` o `zoom`                       |
| `animacion.intensidad`         | Parallax: desplazamiento máximo, como fracción del ancho         |
| `animacion.prompt`             | Wan 2.2: descripción del movimiento                              |
| `animacion.area_max`           | Wan 2.2: píxeles por fotograma (399360 = 480p, 901120 = 720p)    |
| `animacion.pasos`, `guia`      | Wan 2.2: pasos de difusión y fuerza del prompt                   |
| `animacion.descarga_cpu`       | Wan 2.2: `modelo`, `secuencial` (menos VRAM) o `ninguna`         |
| `animacion.fps`, `duracion_s`  | Fotogramas por segundo y duración                                |
| `exportacion.formato`          | `gif` o `mp4` (cuando no se indica `--salida`)                   |

## Estructura del proyecto

```
config/default.yaml               Niveles ligero, medio, alto y sin_ia
src/animation_pipeline/
├── cli.py                        Línea de comandos
├── config.py                     Lectura del YAML y fusión de perfiles
├── dispositivo.py                Detección de CPU / CUDA / MPS
├── pipeline.py                   Orquestador de etapas
└── stages/
    ├── base.py                   Contexto compartido y clase Etapa
    ├── carga.py                  1. Carga y redimensiona la imagen
    ├── profundidad.py            2. Depth Anything 3 / V2 / gradiente
    ├── segmentacion.py           3. BiRefNet / umbral
    ├── animacion.py              4. Parallax 2.5D y selección de backend
    ├── animacion_wan.py             Backend Wan 2.2 (diffusers)
    └── exportacion.py            5. Guarda GIF o MP4
tests/                            Pruebas con pytest (no necesitan IA)
```

### Añadir un modelo

Cada etapa tiene un diccionario `BACKENDS`. Para añadir un modelo de
profundidad, escribe una función que devuelva un array (valores altos = cerca)
y regístrala:

```python
from animation_pipeline.stages.profundidad import BACKENDS

def mi_backend(imagen, opciones, dispositivo):
    ...
    return mapa

BACKENDS["mi-modelo"] = mi_backend
```

Luego usa `backend: mi-modelo` en un perfil. La segmentación funciona igual.

### Añadir o cambiar etapas

`Pipeline` acepta una lista de etapas propia. Cada etapa hereda de `Etapa` y
lee o escribe campos del `Contexto`:

```python
from animation_pipeline import Pipeline, cargar_config
from animation_pipeline.stages import etapas_por_defecto

config = cargar_config()
etapas = etapas_por_defecto(config)
etapas.insert(3, MiEtapaDeInpainting())
Pipeline(config, etapas).ejecutar("foto.jpg")
```

## Pruebas

```bash
pip install -e ".[dev]"
pytest
```

## Próximos pasos

- Guiar Wan 2.2 con el mapa de profundidad (Wan 2.2 Fun Control 14B), para que
  el vídeo del nivel alto respete la geometría de la imagen.
- Rellenar el fondo detrás del sujeto con un modelo de inpainting (LaMa). Hoy
  se usa un relleno simple que deja una mancha difuminada.
- LoRA de 4 pasos (lightx2v) para Wan 2.2: reduce el tiempo de 3 a 6 veces.
- Video Depth Anything para obtener profundidad estable sobre el vídeo generado.

## Licencia

El código es MIT. Ver [LICENSE](LICENSE). Cada modelo tiene su propia licencia,
indicada arriba.
