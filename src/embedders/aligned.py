"""Utilidades para faces já alinhadas (benchmarks ``.bin`` e afins)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normaliza cada linha de uma matriz ``(N, D)`` em L2."""
    embeddings = np.asarray(matrix, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("O lote de embeddings está vazio ou tem shape inválido.")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Não é possível normalizar um embedding nulo.")
    return embeddings / norms


def coerce_bgr_images(images: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    """Normaliza a entrada de ``embed_aligned`` para uma lista BGR uint8 HWC."""
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            batch: list[np.ndarray] = [images]
        elif images.ndim == 4:
            batch = [images[index] for index in range(images.shape[0])]
        else:
            raise ValueError(
                "images deve ser HWC ou NHWC uint8 BGR, "
                f"recebido shape {images.shape}."
            )
    else:
        batch = list(images)

    if not batch:
        raise ValueError("Nenhuma imagem alinhada para embutir.")

    prepared: list[np.ndarray] = []
    for image in batch:
        array = np.asarray(image)
        if array.size == 0:
            raise ValueError("Imagem alinhada vazia.")
        if array.ndim == 2:
            array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError(f"Imagem alinhada inválida, shape {array.shape}.")
        if array.shape[2] == 4:
            array = array[:, :, :3]
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        prepared.append(np.ascontiguousarray(array))
    return prepared
