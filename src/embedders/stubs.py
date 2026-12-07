"""Placeholders para outros métodos do TCC (não implementados nesta etapa)."""

from __future__ import annotations

import numpy as np

from src.models import FaceDetection


class CosFaceExtractor:
    """Stub: CosFace fica para etapa futura do grupo."""

    name = "cosface"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "CosFace ainda não está implementado. Use --model arcface."
        )

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        raise NotImplementedError(
            "CosFace ainda não está implementado. Use --model arcface."
        )

    def embed_aligned(
        self,
        images: np.ndarray,
        *,
        flip: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        del images, flip, batch_size
        raise NotImplementedError(
            "CosFace ainda não implementa embed_aligned (faces já alinhadas, "
            "sem detector). Use --model arcface."
        )


class AuraFaceExtractor:
    """Stub: AuraFace / uso comercial fica fora do escopo desta entrega."""

    name = "auraface"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "AuraFace ainda não está implementado. Use --model arcface."
        )

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        raise NotImplementedError(
            "AuraFace ainda não está implementado. Use --model arcface."
        )

    def embed_aligned(
        self,
        images: np.ndarray,
        *,
        flip: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        del images, flip, batch_size
        raise NotImplementedError(
            "AuraFace ainda não implementa embed_aligned (faces já alinhadas, "
            "BGR uint8, retorno L2, flip = soma + L2). Use --model arcface."
        )
