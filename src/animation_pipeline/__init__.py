"""Pipeline local de imagen a animación basado en estimación de profundidad."""

from .config import PipelineConfig, cargar_config
from .pipeline import Pipeline
from .sesion import Sesion

__all__ = ["Pipeline", "PipelineConfig", "Sesion", "cargar_config"]
__version__ = "0.1.0"
