"""Compatibilidade: o extrator AuraFace agora vive em ``src.embedders.auraface``.

Mantém imports antigos (``from src.models_auraface import AuraFaceExtractor``),
usados pelos scripts de ``tests/fairness_audit`` e por testes. Não há cópia
de código aqui: tudo é reexportado do módulo único.
"""

from __future__ import annotations

from src.embedders.auraface import (
    ARCFACE_DST,
    DEFAULT_AURAFACE_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_YUNET_PATH,
    EMBEDDING_SIZE,
    INPUT_SIZE,
    AuraFaceExtractor,
)
from src.models import FaceDetection, l2_normalize

__all__ = [
    "ARCFACE_DST",
    "AuraFaceExtractor",
    "DEFAULT_AURAFACE_PATH",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_YUNET_PATH",
    "EMBEDDING_SIZE",
    "FaceDetection",
    "INPUT_SIZE",
    "l2_normalize",
]
