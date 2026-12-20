"""ArcFace via InsightFace buffalo_l (detecção + alinhamento + embedding)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from src.embedders.aligned import coerce_bgr_images, l2_normalize_rows
from src.models import FaceDetection, l2_normalize
from src.preprocessing import validate_image_array

logger = logging.getLogger(__name__)


def _recognition_from_app(app: object | None) -> Any | None:
    """Pega o reconhecimento do FaceAnalysis sem tratar MagicMock como modelo."""
    if app is None:
        return None
    models = getattr(app, "models", None)
    if isinstance(models, dict):
        return models.get("recognition")
    return None


class ArcFaceExtractor:
    """Carrega buffalo_l uma vez e extrai embeddings ArcFace alinhados.

    ROI: o detector do InsightFace devolve a bbox da face. O alinhamento
    pelos landmarks ocorre antes do reconhecimento. A avaliação 1:N e o
    cadastro usam sempre essa face alinhada, nunca a imagem crua inteira.

    Benchmarks ``.bin`` já chegam alinhados (112x112). ``embed_aligned``
    chama só o modelo de reconhecimento do buffalo_l (``get_feat``), sem
    SCRFD. O ONNX espera BGR: ``get_feat`` faz ``swapRB`` e
    ``(pixel - 127.5) / 127.5``. Não converta para RGB antes desta chamada.
    """

    name = "arcface"

    def __init__(
        self,
        model_name: str = "buffalo_l",
        ctx_id: int = -1,
        det_size: tuple[int, int] = (640, 640),
        app: Any | None = None,
        recognition: Any | None = None,
    ) -> None:
        self.device_info = (
            "cuda (ctx_id=0)" if ctx_id >= 0 else "cpu (ctx_id=-1)"
        )
        self._recognition = (
            recognition if recognition is not None else _recognition_from_app(app)
        )
        if app is not None or recognition is not None:
            self._app = app
            return

        if ctx_id >= 0:
            try:
                import onnxruntime as ort

                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            except Exception as exc:  # pragma: no cover - depende do ambiente CUDA
                logger.warning("Falha ao preload_dlls: %s", exc)

        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(name=model_name)
        self._app.prepare(ctx_id=ctx_id, det_size=det_size)
        self._recognition = _recognition_from_app(self._app)
        if self._recognition is None:
            raise RuntimeError(
                "O pacote buffalo_l não trouxe o modelo de reconhecimento."
            )
        session = getattr(self._recognition, "session", None)
        if session is not None and hasattr(session, "get_providers"):
            providers = tuple(session.get_providers())
            primary = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
            self.device_info = f"{primary} ({', '.join(providers)})"

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        validated = validate_image_array(image)
        faces = self._app.get(validated)
        detections: list[FaceDetection] = []

        for face in faces or []:
            detections.append(
                FaceDetection(
                    embedding=self._normalized_embedding(face),
                    bbox=np.asarray(face.bbox, dtype=np.float32),
                    det_score=float(getattr(face, "det_score", 0.0)),
                )
            )

        return detections

    def embed_aligned(
        self,
        images: np.ndarray | Sequence[np.ndarray],
        *,
        flip: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embeddings L2 do reconhecimento buffalo_l, sem detector.

        ``flip=True`` soma a feature crua da imagem com a do espelho
        horizontal e normaliza depois, como o teste oficial do InsightFace.
        """
        prepared = coerce_bgr_images(images)
        if batch_size < 1:
            raise ValueError("batch_size deve ser >= 1.")
        recognition = self._require_recognition()
        parts: list[np.ndarray] = []
        for start in range(0, len(prepared), batch_size):
            parts.append(
                self._embed_prepared(
                    recognition,
                    prepared[start : start + batch_size],
                    flip=flip,
                )
            )
        return np.concatenate(parts, axis=0)

    def _require_recognition(self) -> Any:
        model = getattr(self, "_recognition", None)
        if model is None or not hasattr(model, "get_feat"):
            raise RuntimeError(
                "embed_aligned precisa do modelo de reconhecimento do buffalo_l "
                "(InsightFace models['recognition']). O detector SCRFD não é "
                "usado: as imagens já devem estar alinhadas em 112x112 BGR."
            )
        return model

    def _embed_prepared(
        self,
        recognition: Any,
        batch: list[np.ndarray],
        *,
        flip: bool,
    ) -> np.ndarray:
        # get_feat espera uma lista HWC BGR. Um ndarray NHWC seria embrulhado
        # como se fosse uma única imagem.
        features = np.asarray(recognition.get_feat(batch), dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.shape[0] != len(batch):
            raise ValueError(
                "O modelo de reconhecimento devolveu "
                f"{features.shape[0]} embeddings para {len(batch)} imagens."
            )
        if flip:
            flipped = [cv2.flip(image, 1) for image in batch]
            features = features + np.asarray(recognition.get_feat(flipped), dtype=np.float32)
        return l2_normalize_rows(features)

    def _normalized_embedding(self, face: object) -> np.ndarray:
        normed = getattr(face, "normed_embedding", None)
        if normed is not None:
            return l2_normalize(normed)

        embedding = getattr(face, "embedding", None)
        if embedding is None:
            raise ValueError("A detecção não contém embedding facial.")
        return l2_normalize(embedding)
