"""AuraFace-v1 (glintr100) com detector YuNet (OpenCV).

Detector: YuNet (OpenCV Zoo, MIT). Embedder: AuraFace-v1 (fal.ai, Apache-2.0).

Dois caminhos, como o resto do projeto:

- ``extract``: YuNet em múltiplas escalas acha a face, alinha pelos 5 pontos
  na imagem original e roda o ONNX. As detecções saem da maior para a menor
  área da bbox.
- ``embed_aligned``: faces já alinhadas em 112x112 (benchmarks ``.bin``),
  sem detector, com ``flip`` = soma da saída crua + L2.

O YuNet é carregado só no primeiro ``extract`` (lazy). ``embed_aligned`` e o
``verify`` 1:1 não exigem o arquivo do detector.

O ``onnxruntime`` é thread-safe; só o ``cv2.FaceDetectorYN`` guarda estado
(``setInputSize``), e é ele que fica sob o lock. ``providers`` expõe os
execution providers realmente carregados pela sessão (o pedido pode cair para
CPU se o provider não existir).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.embedders.aligned import coerce_bgr_images, l2_normalize_rows
from src.face_detection import (
    DEFAULT_MAX_SIDE,
    DEFAULT_NMS_IOU,
    DEFAULT_SCORE_THRESHOLD,
    detect_yunet_multiscale,
)
from src.models import FaceDetection, l2_normalize
from src.preprocessing import validate_image_array

logger = logging.getLogger(__name__)

INPUT_SIZE = 112
EMBEDDING_SIZE = 512

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "Models"
DEFAULT_AURAFACE_PATH = DEFAULT_MODELS_DIR / "glintr100.onnx"
DEFAULT_YUNET_PATH = DEFAULT_MODELS_DIR / "face_detection_yunet_2023mar.onnx"

CUDA_PROVIDER = "CUDAExecutionProvider"
DML_PROVIDER = "DmlExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"

# Template ArcFace de 5 pontos (olho E, olho D, nariz, boca E, boca D).
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _order_landmarks(kps: np.ndarray) -> np.ndarray:
    """Garante olhos e cantos da boca em ordem "esquerda da imagem primeiro".

    O YuNet documenta ``[olho D, olho E, nariz, boca D, boca E]``, mas a
    convenção de "direita" varia entre anotações. Como o template ArcFace
    espera o ponto de menor x primeiro, basta trocar os pares quando preciso.
    """
    points = np.asarray(kps, dtype=np.float32).reshape(5, 2).copy()
    if points[0, 0] > points[1, 0]:
        points[[0, 1]] = points[[1, 0]]
    if points[3, 0] > points[4, 0]:
        points[[3, 4]] = points[[4, 3]]
    return points


def _align_face(image: np.ndarray, kps: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray:
    """Alinha a face ao template ArcFace e recorta 112x112."""
    src = _order_landmarks(kps)
    tform, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST.copy(), method=cv2.LMEDS)

    if tform is None:
        x1, y1, x2, y2 = bbox_xyxy.astype(int)
        height, width = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box inválido para alinhamento.")
        crop = image[y1:y2, x1:x2]
        return cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)

    return cv2.warpAffine(
        image,
        tform,
        (INPUT_SIZE, INPUT_SIZE),
        borderValue=0.0,
        flags=cv2.INTER_LINEAR,
    )


def _preprocess(aligned_bgr: np.ndarray) -> np.ndarray:
    """RGB, (pixel - 127.5) / 127.5, NCHW float32."""
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - 127.5) / 127.5
    return np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


class AuraFaceExtractor:
    """Detecção (YuNet) + alinhamento + embedding (AuraFace ONNX)."""

    name = "auraface"

    def __init__(
        self,
        auraface_model_path: str | Path | None = None,
        yunet_model_path: str | Path | None = None,
        det_size: tuple[int, int] = (640, 640),
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        max_side: int = DEFAULT_MAX_SIDE,
        nms_iou: float = DEFAULT_NMS_IOU,
        providers: Sequence[str] | None = None,
        ctx_id: int = -1,
        intra_op_threads: int | None = None,
    ) -> None:
        self._auraface_path = Path(auraface_model_path or DEFAULT_AURAFACE_PATH)
        if not self._auraface_path.is_file():
            raise FileNotFoundError(
                f"Modelo AuraFace não encontrado em '{self._auraface_path}'. "
                "Rode download_auraFace_weights.bat/.sh ou passe auraface_model_path."
            )
        # O YuNet é carregado só em extract(); verify/embed_aligned não precisa dele.
        self._yunet_path = Path(yunet_model_path or DEFAULT_YUNET_PATH)
        self._det_size = tuple(det_size)
        self._score_threshold = float(score_threshold)
        self._max_side = int(max_side)
        self._nms_iou = float(nms_iou)
        self._detector: object | None = None
        self._lock = threading.Lock()

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.inter_op_num_threads = 1
        if intra_op_threads is not None:
            session_options.intra_op_num_threads = intra_op_threads

        requested = self.resolve_providers(ctx_id=ctx_id, providers=providers)
        if CUDA_PROVIDER in requested and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as exc:  # pragma: no cover - depende do ambiente CUDA
                logger.warning("Falha ao preload_dlls: %s", exc)
        self._session = ort.InferenceSession(
            str(self._auraface_path),
            sess_options=session_options,
            providers=list(requested),
        )
        # O que a sessão realmente carregou pode diferir do pedido.
        self.providers = tuple(self._session.get_providers())
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        logger.info("AuraFace pronto (%s)", ", ".join(self.providers))

    @classmethod
    def resolve_providers(
        cls,
        *,
        ctx_id: int = -1,
        providers: Sequence[str] | None = None,
    ) -> list[str]:
        """Providers ONNX Runtime a pedir.

        - ``providers`` explícito vence (e precisa existir no runtime).
        - ``ctx_id >= 0`` pede GPU CUDA (``--device cuda``/``--ctx-id 0``).
        - ``ctx_id == -1`` é automático: CUDA, senão DirectML, senão CPU.
        """
        if providers:
            requested = [str(provider) for provider in providers]
        elif ctx_id >= 0:
            requested = [CUDA_PROVIDER, CPU_PROVIDER]
        else:
            return cls._available_providers()

        available = set(ort.get_available_providers())
        missing = [provider for provider in requested if provider not in available]
        if missing:
            raise ValueError(
                "Provider(s) ONNX Runtime indisponível(is): "
                + ", ".join(missing)
                + ". Disponíveis: "
                + ", ".join(sorted(available))
                + ". Para GPU, instale onnxruntime-gpu; para CPU, use "
                "--device cpu/providers=['CPUExecutionProvider']."
            )
        return requested

    @staticmethod
    def _available_providers() -> list[str]:
        available = set(ort.get_available_providers())
        for provider in (CUDA_PROVIDER, DML_PROVIDER):
            if provider in available:
                return [provider, CPU_PROVIDER]
        return [CPU_PROVIDER]

    @property
    def device_info(self) -> str:
        """Dispositivo efetivo e providers carregados, para o relatório/verify."""
        effective = list(getattr(self, "providers", ()))
        if CUDA_PROVIDER in effective:
            primary = "cuda"
        elif DML_PROVIDER in effective:
            primary = "dml"
        else:
            primary = "cpu"
        if not effective:
            return primary
        return f"{primary} ({', '.join(effective)})"

    def _ensure_detector(self) -> cv2.FaceDetectorYN:
        """Cria o YuNet no primeiro extract (quem chama já segura o lock)."""
        if self._detector is None:
            if not self._yunet_path.is_file():
                raise FileNotFoundError(
                    f"Modelo YuNet não encontrado em '{self._yunet_path}'. "
                    "Rode download_auraFace_weights.bat/.sh ou passe yunet_model_path. "
                    "embed_aligned/verify não usa o detector."
                )
            self._detector = cv2.FaceDetectorYN.create(
                str(self._yunet_path),
                "",
                self._det_size,
                score_threshold=self._score_threshold,
            )
        return self._detector

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        validated = validate_image_array(image)
        if validated.ndim == 2:
            validated = cv2.cvtColor(validated, cv2.COLOR_GRAY2BGR)

        small_side = max(int(self._det_size[0]), int(self._det_size[1]))
        with self._lock:
            detector = self._ensure_detector()
            faces = detect_yunet_multiscale(
                detector,
                validated,
                small_side=small_side,
                max_side=self._max_side,
                score_threshold=self._score_threshold,
                nms_iou=self._nms_iou,
            )

        detections: list[FaceDetection] = []
        for face in faces:
            try:
                aligned = _align_face(validated, face.kps, face.bbox_xyxy)
            except ValueError as exc:
                logger.warning(
                    "Alinhamento falhou (bbox=%s): %s",
                    face.bbox_xyxy.tolist(),
                    exc,
                )
                continue

            detections.append(
                FaceDetection(
                    embedding=self._embed_one(aligned),
                    bbox=face.bbox_xyxy,
                    det_score=face.score,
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
        """Embeddings L2 de faces já alinhadas (112x112, BGR uint8)."""
        prepared = coerce_bgr_images(images)
        if batch_size < 1:
            raise ValueError("batch_size deve ser >= 1.")

        parts: list[np.ndarray] = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            tensor = np.concatenate([_preprocess(image) for image in batch], axis=0)
            raw = self._run(tensor)
            if flip:
                mirrored = np.concatenate(
                    [_preprocess(cv2.flip(image, 1)) for image in batch], axis=0
                )
                raw = raw + self._run(mirrored)
            parts.append(l2_normalize_rows(raw))
        return np.concatenate(parts, axis=0)

    def _embed_one(self, aligned_bgr: np.ndarray) -> np.ndarray:
        embedding = self._run(_preprocess(aligned_bgr)).reshape(-1)
        if embedding.size != EMBEDDING_SIZE:
            raise ValueError(
                f"Saída do modelo tem {embedding.size} dimensões, esperado {EMBEDDING_SIZE}."
            )
        return l2_normalize(embedding)

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        outputs = self._session.run([self._output_name], {self._input_name: tensor})
        features = np.asarray(outputs[0], dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.shape[1] != EMBEDDING_SIZE:
            raise ValueError(
                f"Saída do modelo tem {features.shape[1]} dimensões, "
                f"esperado {EMBEDDING_SIZE}."
            )
        return features
