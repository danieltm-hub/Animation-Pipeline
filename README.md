# Animation-Pipeline

Pipeline en Python que convierte una imagen fija en una animación con efecto 3D
(parallax). Estima la profundidad de la imagen con un modelo de IA que corre en
local, en la propia laptop, y mueve una cámara virtual para que lo cercano se
desplace más que el fondo.

```
imagen.jpg ──► carga ──► profundidad (IA) ──► animación (parallax) ──► exportación (.gif / .mp4)
```

## Requisitos de hardware

El perfil decide cuánto trabajo hace el pipeline. Elige el que encaje con tu
laptop. Los tiempos y la memoria son aproximados.

| Perfil        | Modelo de profundidad         | Parámetros | Resolución máx. | Hardware recomendado                              |
|---------------|-------------------------------|-----------:|----------------:|---------------------------------------------------|
| `sin_ia`      | Ninguno (gradiente sintético) |          — |          512 px | Cualquier laptop. Solo para probar el pipeline.   |
| `rapido`      | Depth Anything V2 Small       |      ~25 M |          512 px | CPU de 4 núcleos y 8 GB de RAM. Sin GPU.          |
| `equilibrado` | Depth Anything V2 Base        |      ~98 M |          768 px | GPU NVIDIA con 4 GB de VRAM, o Apple Silicon (M1+) con 16 GB. |
| `calidad`     | Depth Anything V2 Large       |     ~335 M |         1024 px | GPU NVIDIA con 8 GB de VRAM o más, 16 GB de RAM.  |

Notas:

- Todos los perfiles funcionan en CPU; solo tardan más. `dispositivo: auto` usa
  CUDA (NVIDIA) o MPS (Apple Silicon) si PyTorch los detecta.
- La primera ejecución descarga el modelo desde Hugging Face (de ~100 MB a
  ~1.3 GB según el perfil). Después se usa la copia en caché sin conexión.
- Espacio en disco: unos 3 GB para PyTorch y los modelos.
- La licencia de Depth Anything V2 Small es Apache-2.0; la de Base y Large es
  CC-BY-NC-4.0 (uso no comercial).

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/danieltm-hub/Animation-Pipeline.git
cd Animation-Pipeline
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

pip install -e ".[ia,video]"       # Todo: modelos de IA y exportación a MP4
# pip install -e .                 # Mínimo: solo el perfil sin_ia y salida GIF
```

Si tienes GPU NVIDIA, instala antes la versión de PyTorch para tu CUDA siguiendo
<https://pytorch.org/get-started/locally/>.

## Uso

```bash
# Perfil por defecto (equilibrado)
animation-pipeline foto.jpg

# Elegir perfil, salida y movimiento de cámara
animation-pipeline foto.jpg --perfil rapido --salida salidas/foto.mp4 --movimiento zoom

# Guardar también el mapa de profundidad y ver los tiempos de cada etapa
animation-pipeline foto.jpg --guardar-profundidad -v

# Probar sin modelos de IA
animation-pipeline foto.jpg --perfil sin_ia

animation-pipeline --listar-perfiles
```

Desde Python:

```python
from animation_pipeline import Pipeline, cargar_config

config = cargar_config("rapido")
ctx = Pipeline(config).ejecutar("foto.jpg", "salidas/foto.gif")
print(ctx.ruta_salida, ctx.tiempos)
```

## Configuración

Todo se define en [`config/default.yaml`](config/default.yaml). La sección
`comun` tiene los valores por defecto y cada perfil sobrescribe solo lo que
cambia. Puedes usar tu propio archivo con `--config mi_config.yaml`.

| Clave                       | Qué controla                                              |
|-----------------------------|-----------------------------------------------------------|
| `dispositivo`               | `auto`, `cpu`, `cuda` o `mps`                             |
| `carga.resolucion_max`      | Lado mayor de la imagen de trabajo, en píxeles            |
| `profundidad.backend`       | `depth-anything` o `gradiente`                            |
| `profundidad.modelo`        | Modelo de Hugging Face o carpeta local                    |
| `profundidad.suavizado`     | Desenfoque del mapa; reduce artefactos en los bordes      |
| `animacion.movimiento`      | `circulo`, `horizontal` o `zoom`                          |
| `animacion.intensidad`      | Desplazamiento máximo, como fracción del ancho            |
| `animacion.fps`, `duracion_s` | Fotogramas por segundo y duración del bucle             |
| `exportacion.formato`       | `gif` o `mp4` (cuando no se indica `--salida`)            |

## Estructura del proyecto

```
config/default.yaml               Perfiles según la profundidad
src/animation_pipeline/
├── cli.py                        Línea de comandos
├── config.py                     Lectura del YAML y fusión de perfiles
├── dispositivo.py                Detección de CPU / CUDA / MPS
├── pipeline.py                   Orquestador de etapas
└── stages/
    ├── base.py                   Contexto compartido y clase Etapa
    ├── carga.py                  1. Carga y redimensiona la imagen
    ├── profundidad.py            2. Estima la profundidad (backends intercambiables)
    ├── animacion.py              3. Genera los fotogramas con parallax
    └── exportacion.py            4. Guarda GIF o MP4
tests/                            Pruebas con pytest (no necesitan IA)
```

### Añadir un modelo de profundidad

Escribe una función que reciba la imagen RGB y devuelva un array con la
profundidad (valores altos = cerca) y regístrala:

```python
from animation_pipeline.stages.profundidad import BACKENDS

def mi_backend(imagen, opciones, dispositivo):
    ...
    return mapa

BACKENDS["mi-modelo"] = mi_backend
```

Luego usa `backend: mi-modelo` en un perfil.

### Añadir o cambiar etapas

`Pipeline` acepta una lista de etapas propia. Cada etapa hereda de `Etapa` y
lee o escribe campos del `Contexto`:

```python
from animation_pipeline import Pipeline, cargar_config
from animation_pipeline.stages import etapas_por_defecto

config = cargar_config()
etapas = etapas_por_defecto(config)
etapas.insert(3, MiEtapaDeRelleno())   # p. ej. rellenar huecos antes de exportar
Pipeline(config, etapas).ejecutar("foto.jpg")
```

## Pruebas

```bash
pip install -e ".[dev]"
pytest
```

## Próximos pasos posibles

- Rellenar (inpainting) las zonas que quedan al descubierto al mover la cámara.
- Separar la imagen en capas por profundidad para un parallax más limpio.
- Etapa opcional de animación con modelos de vídeo (imagen a vídeo) para
  laptops con GPU potente.

## Licencia

MIT. Ver [LICENSE](LICENSE).
