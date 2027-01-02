"""Detecção YuNet em múltiplas escalas, com NMS e coordenadas da imagem original.

O YuNet falha em rostos grandes quando a foto de celular entra na resolução
cheia, e perde rostos minúsculos se a imagem for reduzida demais. Este helper
roda o detector em pelo menos duas escalas (lado maior limitado a 640 e lado
maior limitado a ``max_side``), mapeia bbox e landmarks de volta para a
imagem original e funde duplicatas com NMS.

Escalas que ampliariam a imagem são puladas. ``setInputSize`` é chamado em
cada escala. A ordem de saída é determinística: maior área da bbox primeiro.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_SMALL_SIDE = 640
DEFAULT_MAX_SIDE = 1280
DEFAULT_NMS_IOU = 0.4
DEFAULT_SCORE_THRESHOLD = 0.8
YUNET_ROW_SIZE = 15


@dataclass(frozen=True)
class YuNetFace:
    """Uma face YuNet já mapeada para coordenadas da imagem original."""

    bbox_xyxy: np.ndarray
    kps: np.ndarray
    score: float
    scale: float


def bbox_area(bbox_xyxy: np.ndarray) -> float:
    """Área da bbox XYXY; zero se a caixa for degenerada."""
    x1, y1, x2, y2 = (float(value) for value in np.asarray(bbox_xyxy).reshape(-1)[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU entre duas bboxes XYXY."""
    ax1, ay1, ax2, ay2 = (float(value) for value in np.asarray(box_a).reshape(-1)[:4])
    bx1, by1, bx2, by2 = (float(value) for value in np.asarray(box_b).reshape(-1)[:4])
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = bbox_area(box_a) + bbox_area(box_b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def nms_yunet_faces(
    faces: list[YuNetFace],
    iou_threshold: float = DEFAULT_NMS_IOU,
) -> list[YuNetFace]:
    """NMS guloso: mantém o maior score e descarta IoU >= limiar."""
    ordered = sorted(
        faces,
        key=lambda face: (float(face.score), bbox_area(face.bbox_xyxy)),
        reverse=True,
    )
    kept: list[YuNetFace] = []
    for face in ordered:
        if all(iou_xyxy(face.bbox_xyxy, other.bbox_xyxy) < iou_threshold for other in kept):
            kept.append(face)
    return kept


def sort_faces_by_area(faces: list[YuNetFace]) -> list[YuNetFace]:
    """Ordena da maior para a menor área; empate pelo score, depois pela bbox."""
    return sorted(
        faces,
        key=lambda face: (
            bbox_area(face.bbox_xyxy),
            float(face.score),
            float(face.bbox_xyxy[0]),
            float(face.bbox_xyxy[1]),
        ),
        reverse=True,
    )


def detection_target_sides(
    height: int,
    width: int,
    *,
    small_side: int = DEFAULT_SMALL_SIDE,
    max_side: int = DEFAULT_MAX_SIDE,
) -> list[int]:
    """Lados-alvo (maior lado da imagem) sem ampliar, únicos e crescentes.

    Sempre inclui o lado maior limitado a 640 (se isso não ampliar) e o
    original limitado a ``max_side``. ``max_side <= 0`` usa o original.
    """
    longer = max(int(height), int(width))
    if longer < 1:
        return []

    sides: list[int] = []
    small = int(small_side)
    if small > 0 and longer > small:
        sides.append(small)

    cap = int(max_side)
    large = longer if cap <= 0 else min(longer, cap)
    if large >= 1 and large not in sides:
        sides.append(large)
    return sides


def resize_to_longer_side(
    image: np.ndarray,
    target_side: int,
) -> tuple[np.ndarray, float, float]:
    """Reduz a imagem para ``target_side`` no maior lado.

    Devolve ``(imagem, escala_x, escala_y)`` com escala = tamanho_novo / original.
    Não amplia: se o maior lado já cabe, devolve a imagem original.
    """
    height, width = image.shape[:2]
    longer = max(height, width)
    target = int(target_side)
    if target <= 0 or longer <= target:
        return image, 1.0, 1.0

    scale = target / float(longer)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(width), new_h / float(height)


def _parse_yunet_row(
    face: np.ndarray,
    scale_x: float,
    scale_y: float,
    score_threshold: float,
) -> YuNetFace | None:
    """Converte uma linha YuNet da escala atual para coordenadas originais."""
    row = np.asarray(face, dtype=np.float32).ravel()
    if row.size < YUNET_ROW_SIZE:
        return None
    score = float(row[-1])
    if score < float(score_threshold):
        return None
    if scale_x <= 0.0 or scale_y <= 0.0:
        return None

    x, y, w, h = (float(value) for value in row[:4])
    bbox = np.array(
        [x / scale_x, y / scale_y, (x + w) / scale_x, (y + h) / scale_y],
        dtype=np.float32,
    )
    kps = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2).copy()
    kps[:, 0] /= scale_x
    kps[:, 1] /= scale_y
    scale = float((scale_x + scale_y) / 2.0)
    return YuNetFace(bbox_xyxy=bbox, kps=kps, score=score, scale=scale)


def detect_yunet_multiscale(
    detector: object,
    image: np.ndarray,
    *,
    small_side: int = DEFAULT_SMALL_SIDE,
    max_side: int = DEFAULT_MAX_SIDE,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
) -> list[YuNetFace]:
    """Roda o YuNet em várias escalas e devolve faces na imagem original.

    ``detector`` precisa expor ``setInputSize((width, height))`` e
    ``detect(image)``. Quem chama segura o lock do detector.
    """
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    height, width = bgr.shape[:2]
    collected: list[YuNetFace] = []
    for target_side in detection_target_sides(
        height,
        width,
        small_side=small_side,
        max_side=max_side,
    ):
        scaled, scale_x, scale_y = resize_to_longer_side(bgr, target_side)
        det_h, det_w = scaled.shape[:2]
        detector.setInputSize((det_w, det_h))
        _, faces = detector.detect(scaled)
        if faces is None:
            continue
        for face in faces:
            parsed = _parse_yunet_row(face, scale_x, scale_y, score_threshold)
            if parsed is not None:
                collected.append(parsed)

    merged = nms_yunet_faces(collected, iou_threshold=float(nms_iou))
    return sort_faces_by_area(merged)
