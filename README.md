# Animation-Pipeline

Pipeline en Python que parte de un texto o de una imagen y produce:

1. La imagen del personaje u objeto, generada a partir del texto.
2. Sus **vistas** (frente, derecha, espalda, izquierda).
3. Las vistas **seccionadas para texturas**: cada vista y cada parte
   (cabeza, torso, brazos...) recortada con fondo transparente, más un atlas
   de texturas con sus coordenadas.
4. Una **animación** de la vista frontal.

Todo corre en local, en la propia laptop. Tiene tres niveles según el
hardware: **ligero**, **medio** y **alto**.

```
texto ──► generación ──► vistas ──► texturas ──► profundidad ──► segmentación ──► animación ──► exportación
          Z-Image Turbo  hoja o     BiRefNet +    Depth           BiRefNet         procedural      .gif / .mp4
                         Qwen-Image Grounding     Anything 3      + inflado        (personaje +
                         -Edit      DINO + SAM 2.1                                 cámara) o Wan 2.2
                         -Edit      DINO + SAM 2.1
imagen ──────────────────┘ (si ya tienes la imagen, se salta la generación)
```

Las partes que no necesitan IA se resuelven de forma **procedural** (ver
[Partes procedurales](#partes-procedurales-sin-ia)): corte de la hoja,
relieve y normales, partes del cuerpo por proporciones, atlas y la animación
del nivel ligero.

Todos los modelos que usan los perfiles por defecto tienen licencia **Apache 2.0
o MIT**, que permite uso comercial.

Este README describe el código, pero ninguno de los modelos se ha ejecutado
todavía con sus pesos reales: las pruebas automáticas usan sustitutos sin IA.

## Modelos y por qué se eligieron

### Z-Image Turbo: generar la imagen desde el texto

**Qué hace.** Convierte la descripción (`--texto`) en una imagen. El pipeline
le añade instrucciones para que sirva de base para texturas: cuerpo entero,
pose neutra (A-pose), fondo blanco liso y luz plana sin sombras. En el nivel
ligero pide directamente una **hoja de personaje** con las cuatro vistas en
fila; en los niveles medio y alto pide solo la vista frontal.

**Por qué este.** Es el modelo abierto de imagen con mejor relación calidad y
tamaño para una laptop (Alibaba Tongyi, Apache 2.0, 6 B parámetros). Genera en
8 pasos, así que tarda segundos. Cabe en 16 GB de VRAM sin trucos, y en 8 GB con
descarga a CPU o con un archivo GGUF cuantizado. Se descartaron FLUX.1 dev y
FLUX.2 klein 9B (licencia no comercial), Qwen-Image (20 B, demasiado grande
para generar la imagen base) y SDXL (calidad menor y licencia OpenRAIL con
restricciones de uso). FLUX.2 klein 4B (Apache 2.0) es una alternativa válida.

### Qwen-Image-Edit-2511 + LoRA "Multiple Angles": vistas consistentes

**Qué hace.** Recibe la vista frontal y la redibuja desde otro ángulo (lado
derecho, espalda, lado izquierdo) manteniendo el mismo personaje, ropa y
colores. El LoRA de [fal](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA)
le enseña a girar la cámara con instrucciones como
`<sks> back view eye-level shot medium shot`.

**Por qué este.** Es el modelo abierto (Apache 2.0, el LoRA también) que mejor
mantiene la identidad del personaje entre vistas, que es lo que importa para
que las texturas encajen. Es grande (20 B), así que solo se usa en los niveles
medio y alto, con GGUF y descarga a CPU. Se descartaron MV-Adapter (Apache 2.0,
pero se basa en SDXL con menor calidad y no se instala como paquete) y los
generadores multivista de Hunyuan3D (licencia que excluye la UE, Reino Unido y
Corea del Sur).

En el nivel ligero no se usa: las vistas salen de la hoja de personaje que
genera Z-Image Turbo, que el pipeline corta por los espacios de fondo entre
figuras. Es mucho más rápido, pero las vistas pueden variar algo entre sí.

### Grounding DINO + SAM 2.1: seccionar en partes para texturas

**Qué hace.** Grounding DINO busca cada parte por su nombre (`head`, `torso`,
`arm`...) y devuelve un rectángulo; SAM 2.1 convierte cada rectángulo en un
recorte preciso con la forma exacta de la parte. Cada parte se guarda como PNG
con fondo transparente y se coloca en el atlas de texturas. La lista de partes
se edita en `texturas.partes`.

**Por qué estos.** Los dos son Apache 2.0, están integrados en `transformers` y
sus versiones pequeñas (tiny) ocupan menos de 2 GB de VRAM juntas, así que
caben en el nivel ligero. En el nivel alto se usan las versiones grandes
(Grounding DINO base y SAM 2.1 large). Alternativa incluida: SAM 3 (`partes_backend:
sam3`), que busca las partes por texto él solo y suele dar mejores bordes, pero
pide más VRAM y su licencia (SAM License) permite uso comercial con
restricciones.

Para el recorte de cada vista completa se reutiliza **BiRefNet** (ver abajo).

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
animal, un objeto) con bordes finos y devuelve una máscara. Se usa dos veces:
para recortar cada vista con fondo transparente en la etapa de texturas, y en
la animación del nivel ligero, donde el sujeto se mueve como una capa aparte
sobre el fondo y el hueco que deja se rellena.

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

### Animación procedural: personaje y cámara del nivel ligero

**Qué hace.** Añade al parallax movimiento del propio personaje, sin IA:
respira (se estira desde los pies y ensancha el tronco), se balancea desde los
tobillos, gira un poco la cabeza alrededor del cuello y balancea los brazos
alrededor de los hombros. Los puntos de giro salen de las partes por
proporciones (ver abajo). Todo son funciones periódicas, así que el vídeo
hace un bucle perfecto. Se ajusta en `animacion.personaje`; con todo a 0 es
el parallax de siempre.

**Por qué.** Da vida al personaje en segundos y en cualquier laptop, sin
inventar píxeles nuevos. Funciona mejor con personajes de pie y de frente; en
poses raras el esqueleto por proporciones puede equivocarse.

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

## Partes procedurales (sin IA)

Todo esto es NumPy puro (`src/animation_pipeline/procedural.py`), da siempre
el mismo resultado y tarda milisegundos o pocos segundos.

| Paso                       | Dónde                                   | Qué hace |
|----------------------------|-----------------------------------------|----------|
| Corte de la hoja de vistas | `vistas.backend: hoja`                  | Separa las vistas buscando columnas de fondo entre ellas |
| Recorte por color          | `texturas.recorte: color`, `segmentacion.backend: color` | Sujeto = lo que se aleja del color de las esquinas (fondo liso) |
| Inflado de la silueta      | `profundidad.backend: inflado`, `segmentacion.inflado` | Convierte la silueta en un relieve redondeado: sirve como profundidad sin IA, o abomba al personaje en la profundidad de Depth Anything, que suele dejarlo plano |
| Partes por proporciones    | `texturas.partes_backend: proporciones` | Cabeza, torso, brazos, piernas y pies a partir del perfil de anchos de la silueta (cuello = fila más estrecha arriba; entrepierna = donde se vacía la columna central) |
| Esqueleto                  | `texturas/esqueleto.json`               | Cuello, hombros y cadera de cada vista, para animar por recortes |
| Mapas de normales          | `texturas.normales`                     | Normales de cada recorte calculadas desde su relieve, con su propio atlas |
| Relleno de bordes          | `texturas.relleno_bordes`               | Extiende el color de cada recorte al fondo transparente (edge padding) para evitar costuras |
| Igualar color              | `texturas.igualar_color`                | Acerca el color de cada vista al de la frontal; útil con Qwen-Image-Edit, que puede variar el tono |
| Atlas                      | `texturas.ancho_atlas`                  | Empaqueta todos los recortes en filas |
| Animación procedural       | `animacion.backend: procedural`         | Personaje (respirar, balanceo, cabeza, brazos, rebote) + cámara parallax, en bucle |

Limitaciones: las partes por proporciones y el esqueleto suponen una figura
humanoide de pie, de frente o de espalda; con animales u objetos usa
`grounded-sam2`. En las vistas laterales no hay hueco entre las piernas ni
entre brazo y tronco, así que la división es aproximada (una capa puede salir
como brazo). Si los brazos están pegados al cuerpo, se separan por la línea de
contorno entre brazo y tronco cuando la imagen la tiene. El recorte por
color necesita fondo liso. El relieve es una aproximación: no sabe que una
nariz sobresale, solo que el centro de cada zona es más grueso que el borde.

## Niveles de configuración

| Etapa              | `ligero`                         | `medio`                                 | `alto`                                     | `sin_ia`        |
|--------------------|----------------------------------|-----------------------------------------|--------------------------------------------|-----------------|
| Texto → imagen     | Z-Image Turbo, hoja con 4 vistas | Z-Image Turbo, vista frontal            | Z-Image Turbo, vista frontal               | —               |
| Vistas             | Corte de la hoja                 | Qwen-Image-Edit-2511 + LoRA de ángulos  | Qwen-Image-Edit-2511 + LoRA de ángulos     | —               |
| Partes (texturas)  | Grounding DINO tiny + SAM 2.1 tiny | Grounding DINO tiny + SAM 2.1 tiny    | Grounding DINO base + SAM 2.1 large        | proporciones    |
| Normales, bordes   | procedural                       | procedural + color igualado             | procedural + color igualado                | procedural      |
| Profundidad        | DA3-BASE + inflado 0.3           | DA3MONO-LARGE                           | DA3MONO-LARGE                              | inflado         |
| Segmentación       | BiRefNet                         | —                                       | —                                          | color           |
| Animación          | Procedural (personaje + cámara)  | Wan 2.2 TI2V-5B                         | Wan 2.2 I2V-A14B GGUF                      | Procedural      |
| VRAM / RAM         | 8 GB / 16–32 GB                  | 8–12 GB / 32 GB                         | 12–16 GB / 32–64 GB                        | —               |
| Tiempo aproximado  | 1–3 min                          | 15–30 min                               | 20–40 min                                  | segundos        |

Cada modelo se carga, se usa y se libera por etapas, así que la VRAM necesaria
es la del modelo más grande del nivel, no la suma.

GPU de laptop de referencia: RTX 4060/5060 (8 GB) para el ligero, RTX 4080/5070 Ti
(12 GB) para el medio y RTX 4090/5080 (16 GB) para el alto. Los niveles medio y
alto necesitan GPU NVIDIA; en Mac o en CPU solo es práctico el ligero.

Los tiempos son estimaciones a partir de pruebas publicadas en GPU de
escritorio, no medidas en este proyecto; en una laptop serán algo mayores. La
descarga secuencial a CPU (`descarga_cpu: secuencial`) permite usar modelos
que no caben en la VRAM a cambio de tardar bastante más.

## Instalación

Requiere Python 3.10 a 3.13.

```bash
git clone https://github.com/danieltm-hub/Animation-Pipeline.git
cd Animation-Pipeline
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

pip install -e ".[ia,da3,difusion,video,gui]"    # Todos los niveles e interfaz (recomendado)
# pip install -e .                      # Mínimo: solo el perfil sin_ia y salida GIF
```

Si tienes GPU NVIDIA, instala antes la versión de PyTorch para tu CUDA siguiendo
<https://pytorch.org/get-started/locally/>.

La primera ejecución descarga los modelos desde Hugging Face. Después se usa la
copia en caché. BiRefNet se carga con `trust_remote_code=True`, porque publica
su arquitectura como código en su repositorio de Hugging Face.

### Archivos GGUF (menos VRAM)

Z-Image Turbo, Qwen-Image-Edit y Wan 2.2 aceptan un archivo GGUF cuantizado
(Q4, Q5...) del transformer en la opción `gguf` de su etapa. En 8–12 GB de
VRAM es muy recomendable para Qwen-Image-Edit (Q4 ≈ 12 GB). Busca en Hugging
Face "Qwen-Image-Edit-2511 GGUF" o "Z-Image-Turbo GGUF" y pon la ruta local:

```yaml
medio:
  vistas:
    gguf: /ruta/qwen-image-edit-2511-Q4_K_M.gguf   # nombre de ejemplo
```

### Nivel alto: archivos GGUF de Wan 2.2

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
# Desde un texto: imagen, vistas, texturas y animación (nivel ligero)
animation-pipeline --texto "a knight in silver armor with a red cape"

# Solo la imagen, las vistas y las texturas, sin animar
animation-pipeline --texto "a cartoon fox explorer" --perfil medio --sin-animacion --semilla 7

# Desde una imagen propia (nivel ligero, por defecto)
animation-pipeline foto.jpg

# Elegir movimiento de cámara y guardar el mapa de profundidad
animation-pipeline foto.jpg --movimiento zoom --guardar-profundidad -v

# Nivel medio, describiendo el movimiento
animation-pipeline foto.jpg --perfil medio --prompt "el pelo se mueve con el viento" --semilla 42

# Probar sin modelos de IA
animation-pipeline foto.jpg --perfil sin_ia

animation-pipeline --listar-perfiles
```

Los textos funcionan mejor en inglés. Los resultados se guardan en
`salidas/<nombre>/texturas/`:

```
salidas/a_knight_in_silver_armor_with_a_red_cape/texturas/
├── hoja.png                 Hoja de personaje original (nivel ligero)
├── vistas/frente.png ...    Cada vista recortada, fondo transparente
├── partes/frente_cabeza.png ...   Cada parte de cada vista
├── normales/frente.png ...  Mapa de normales de cada vista
├── atlas.png                Todas las piezas en una sola textura
├── atlas_normales.png       Normales con la misma distribución que atlas.png
├── atlas.json               Posición y tamaño de cada pieza en el atlas
└── esqueleto.json           Cuello, hombros y cadera de cada vista
```

Si ya tienes una hoja con varias vistas en fila, pásala como imagen con
`vistas.entrada_es_hoja: true` en la configuración.

Desde Python:

```python
from animation_pipeline import Pipeline, cargar_config

config = cargar_config("ligero")
ctx = Pipeline(config).ejecutar("foto.jpg", "salidas/foto.gif")
print(ctx.ruta_salida, ctx.tiempos)

# Desde texto, sin animar
ctx = Pipeline(config, animar=False).ejecutar(texto="a robot gardener")
print(ctx.texturas["atlas"])
```

## Interfaz visual

```bash
pip install -e ".[gui]"            # Gradio
animation-pipeline-gui             # abre http://127.0.0.1:7860 en el navegador
animation-pipeline-gui --perfil sin_ia --abrir
```

Todo corre en local; por defecto solo se puede abrir desde el propio equipo.

- **Panel lateral** (siempre visible): la entrada (imagen o texto), el estado
  de cada etapa y los botones *Ejecutar todo* y *Sin animación*. Debajo, el
  registro de mensajes del pipeline.
- **Resumen**: todos los resultados actuales juntos: imagen, profundidad,
  máscara, vistas, texturas, animación y archivo exportado.
- **Configuración**: perfil (ligero, medio, alto, sin_ia), modelos y todas las
  opciones de cada etapa, con la ayuda y los valores válidos que se indican en
  `config/default.yaml`. Los cambios se aplican al momento. *Guardar como
  perfil* escribe un YAML que también sirve para la línea de comandos.
- **Una pestaña por etapa**:
  - *Ejecutar solo esta etapa* usa lo que ya produjeron las anteriores; no
    repite nada más. Sirve, por ejemplo, para probar varios movimientos de
    animación sin volver a calcular la profundidad.
  - *Ejecutar hasta aquí* ejecuta antes las etapas anteriores que estén
    pendientes o desactualizadas.
  - En Carga, Profundidad y Segmentación, *Usar un resultado propio* sustituye
    el resultado por una imagen tuya (p. ej. un mapa de profundidad hecho a
    mano) y el resto del pipeline sigue desde ahí.

- **Apariencia** (al final del panel lateral): tema de colores (Gradio, Suave,
  Océano, Cítrico, Brasa, Cristal, Neón, Origen, Base, Monocromo) y modo
  claro, oscuro o el del sistema. Se cambia al momento y el navegador lo
  recuerda. `--tema Océano` fija el tema inicial. Para añadir un tema propio,
  añádelo a `TEMAS` en `gui/temas.py`.

Estados de las etapas: ○ pendiente, ✓ hecho, ↻ desactualizado (cambió una
etapa anterior o sus opciones), ✎ resultado propio, ✗ error.

Las etapas que cargan modelos se ejecutan de una en una, aunque se pulse en
varias pestañas, para no llenar la VRAM.

Desde Python, la misma ejecución por etapas está en `Sesion`:

```python
from animation_pipeline import Sesion, cargar_config

s = Sesion(cargar_config("ligero"))
s.nueva_entrada("foto.jpg")
s.ejecutar_hasta("profundidad")
s.ejecutar_etapa("animacion")          # sin segmentación
s.cambiar_config(s.config.con_cambios({"animacion": {"movimiento": "zoom"}}))
s.ejecutar_etapa("animacion")          # solo repite la animación
print(s.estado("exportacion"))         # "pendiente"
```

## Configuración

Todo se define en [`config/default.yaml`](config/default.yaml). La sección
`comun` tiene los valores por defecto y cada perfil sobrescribe solo lo que
cambia. Puedes usar tu propio archivo con `--config mi_config.yaml`.

| Clave                          | Qué controla                                                     |
|--------------------------------|------------------------------------------------------------------|
| `dispositivo`                  | `auto`, `cpu`, `cuda` o `mps`                                    |
| `generacion.modo`              | `hoja` (todas las vistas en una imagen) o `frente`               |
| `generacion.vistas`            | Vistas que se piden: `frente`, `derecha`, `espalda`, `izquierda`, `tres_cuartos` |
| `generacion.gguf`, `descarga_cpu` | Reducir VRAM de Z-Image Turbo                                 |
| `vistas.backend`               | `hoja`, `qwen-edit` o `ninguno`                                  |
| `texturas.recorte`             | `birefnet` o `color` (fondo liso, sin modelo)                    |
| `texturas.partes_backend`      | `grounded-sam2`, `sam3`, `proporciones` (sin IA) o `ninguno`     |
| `texturas.normales`, `fuerza_normales` | Mapas de normales procedurales y su relieve (1 = sección redonda) |
| `texturas.relleno_bordes`      | Píxeles de color extendido alrededor de cada recorte en el atlas |
| `texturas.igualar_color`       | 0 a 1: acerca el color de cada vista al de la frontal            |
| `texturas.partes`              | Nombre del archivo y texto que se busca para cada parte          |
| `carga.resolucion_max`         | Lado mayor de la imagen de trabajo, en píxeles                   |
| `profundidad.backend`          | `depth-anything-3`, `depth-anything-v2`, `inflado` o `gradiente` |
| `profundidad.modelo`           | Modelo de Hugging Face o carpeta local                           |
| `profundidad.suavizado`        | Desenfoque del mapa; reduce artefactos en los bordes             |
| `segmentacion.backend`         | `birefnet`, `umbral`, `color` (sin IA) o `ninguno`               |
| `segmentacion.inflado`         | 0 a 1: abomba al sujeto en la profundidad según su silueta       |
| `animacion.backend`            | `parallax`, `procedural` o `wan2.2`                              |
| `animacion.movimiento`         | Parallax y procedural: cámara en `circulo`, `horizontal` o `zoom` |
| `animacion.intensidad`         | Parallax y procedural: desplazamiento máximo de la cámara (0 = fija) |
| `animacion.personaje`          | Procedural: amplitud de `respirar`, `balanceo`, `rebote`, `cabeza` y `brazos` |
| `animacion.ciclos`             | Procedural: repeticiones del ciclo dentro de la duración         |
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
├── sesion.py                     Ejecución por etapas con resultados guardados
├── procedural.py                 Algoritmos sin IA: inflado, partes, normales, bordes, color
├── gui/                          Interfaz visual (Gradio)
│   ├── app.py                    Monta las piezas y lanza el servidor
│   ├── acciones.py               Lo que hace cada botón (sin Gradio, se prueba con pytest)
│   ├── estado.py                 Estado por pestaña del navegador y conversión de resultados
│   ├── esquema.py                Ayuda y opciones de cada clave, leídas de los comentarios del YAML
│   ├── componentes.py            Cómo se muestra cada campo y refresco de todas las vistas
│   ├── panel_lateral.py          Entrada, estados y ejecución completa
│   ├── temas.py                  Selector de tema y modo claro/oscuro
│   ├── pestana_resumen.py        Todos los resultados
│   ├── pestana_etapas.py         Una pestaña por etapa, generada desde ETAPAS
│   └── pestana_configuracion.py  Formulario generado desde la configuración
└── stages/
    ├── __init__.py               Registro ETAPAS: orden, nombre y sección de cada etapa
    ├── base.py                   Contexto compartido y clase Etapa
    ├── _difusores.py                Carga común de modelos de diffusers (GGUF, descarga a CPU)
    ├── generacion.py             0. Texto → imagen con Z-Image Turbo
    ├── carga.py                  1. Carga y redimensiona la imagen
    ├── vistas.py                 2. Corte de hoja / Qwen-Image-Edit
    ├── texturas.py               3. Recortes, partes, normales y atlas
    ├── profundidad.py            4. Depth Anything 3 / V2 / inflado / gradiente
    ├── segmentacion.py           5. BiRefNet / umbral / color (+ inflado)
    ├── animacion.py              6. Parallax 2.5D y selección de backend
    ├── animacion_procedural.py      Backend procedural: personaje + cámara
    ├── animacion_wan.py             Backend Wan 2.2 (diffusers)
    └── exportacion.py            7. Guarda GIF o MP4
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

Las etapas están registradas en `ETAPAS` (`stages/__init__.py`). La línea de
comandos, la `Sesion` y la interfaz se construyen desde ese registro: una
etapa añadida ahí tiene su pestaña y su sección en *Configuración* sin tocar
la interfaz.

```python
DefinicionEtapa(
    "inpainting", "Relleno de fondo", MiEtapaDeInpainting, "inpainting",
    produce=("imagen",), descripcion="Rellena el fondo con LaMa."),
```

Si la etapa usa una sección nueva del YAML (aquí `inpainting`), añade también
ese campo a `PipelineConfig` en `config.py` y a `cargar_config`.

Una opción nueva en `config/default.yaml` aparece sola en *Configuración*. Si
su comentario lista valores separados por `|` (`# lama | simple`), se muestra
como un desplegable.

`Pipeline` también acepta una lista de etapas propia. Cada etapa hereda de `Etapa` y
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

- Animación por recortes con el `esqueleto.json` (cada parte del atlas como
  hueso), exportable a Spine o a un motor de juego.
- Proyectar las vistas sobre un modelo 3D (UV) para obtener texturas listas
  para un motor de juego; hoy el atlas es 2D, con cada pieza recortada.
- Guiar Wan 2.2 con el mapa de profundidad (Wan 2.2 Fun Control 14B), para que
  el vídeo del nivel alto respete la geometría de la imagen.
- Rellenar el fondo detrás del sujeto con un modelo de inpainting (LaMa). Hoy
  se usa un relleno simple que deja una mancha difuminada.
- LoRA de 4 pasos (lightx2v) para Wan 2.2: reduce el tiempo de 3 a 6 veces.
- Video Depth Anything para obtener profundidad estable sobre el vídeo generado.

## Licencia

El código es MIT. Ver [LICENSE](LICENSE). Cada modelo tiene su propia licencia,
indicada arriba.
