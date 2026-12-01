"""Публичные объекты автономного модуля машинного обучения."""

from .corpus import document_statistics
from .engine import Engine
from .options import DOMAIN_DETAILS, DOMAINS, GenerationOptions, ModelError


__all__ = [
    "DOMAIN_DETAILS",
    "DOMAINS",
    "Engine",
    "GenerationOptions",
    "ModelError",
    "document_statistics",
]
