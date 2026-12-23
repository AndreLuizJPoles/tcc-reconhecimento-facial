"""ArcFace + projeção linear treinável (backbone ONNX congelado)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.embedders.arcface import ArcFaceExtractor
from src.finetuning import LinearAdapter, apply_adapter
from src.models import FaceDetection


class AdaptedArcFaceExtractor:
    """Mesma detecção/alinhamento InsightFace; embedding passa pelo LinearAdapter.

    O buffalo_l permanece congelado (ONNX). Só a projeção linear é treinável
    e especializa o espaço ao subconjunto LFW usado no treino do adaptador.
    """

    name = "arcface-adapted"

    def __init__(
        self,
        base: ArcFaceExtractor | None = None,
        adapter: LinearAdapter | None = None,
        device: str | None = None,
        **base_kwargs: Any,
    ) -> None:
        if adapter is None:
            raise ValueError("AdaptedArcFaceExtractor exige um LinearAdapter carregado.")
        self._base = base if base is not None else ArcFaceExtractor(**base_kwargs)
        self._adapter = adapter
        self._device = self._resolve_device(device)
        if hasattr(self._adapter, "to"):
            self._adapter.to(self._device)

    @staticmethod
    def _resolve_device(device: str | None) -> str:
        """Dispositivo torch efetivo, com fallback para CPU sem CUDA no torch."""
        raw = (device or "").strip().lower()
        if raw == "cpu":
            return "cpu"
        try:
            import torch
        except ImportError:
            return "cpu"
        if raw in ("", "auto"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        if raw.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return raw

    @property
    def adapter(self) -> LinearAdapter:
        return self._adapter

    @property
    def device(self) -> str:
        """Dispositivo torch efetivo do adaptador (cpu ou cuda[:n])."""
        return self._device

    @property
    def device_info(self) -> str:
        """Backbone ONNX + dispositivo efetivo do adaptador torch."""
        backbone = getattr(self._base, "device_info", None) or "cpu"
        return f"{backbone} + adapter {self._device}"

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        detections = self._base.extract(image)
        adapted: list[FaceDetection] = []
        for detection in detections:
            embedding = apply_adapter(
                self._adapter,
                detection.embedding,
                device=self._device,
            )
            adapted.append(
                FaceDetection(
                    embedding=embedding,
                    bbox=detection.bbox,
                    det_score=detection.det_score,
                )
            )
        return adapted

    def embed_aligned(
        self,
        images: np.ndarray | Sequence[np.ndarray],
        *,
        flip: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Mesmo contrato de ``embed_aligned``: flip no backbone, depois o adaptador.

        O espelhamento soma features cruas do buffalo_l. A projeção linear
        entra só no vetor já normalizado, e devolve L2 de novo.
        """
        embeddings = self._base.embed_aligned(images, flip=flip, batch_size=batch_size)
        if embeddings.shape[1] != self._adapter.dim:
            raise ValueError(
                f"Dimensão do embedding {embeddings.shape[1]} difere do adaptador "
                f"{self._adapter.dim}."
            )

        import torch

        resolved = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._adapter.eval()
        tensor = torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).to(resolved)
        with torch.no_grad():
            projected = self._adapter(tensor).detach().cpu().numpy()
        return np.asarray(projected, dtype=np.float32)
