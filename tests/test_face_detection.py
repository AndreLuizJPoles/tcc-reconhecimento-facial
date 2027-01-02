"""Testes da detecção YuNet em múltiplas escalas (detector mockado)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.face_detection import (
    YuNetFace,
    detect_yunet_multiscale,
    detection_target_sides,
    iou_xyxy,
    nms_yunet_faces,
)
from src.gallery_builder import GalleryJob


def _yunet_row(
    x: float,
    y: float,
    w: float,
    h: float,
    score: float = 0.95,
) -> np.ndarray:
    kps = [x + 0.2 * w, y + 0.3 * h, x + 0.7 * w, y + 0.3 * h, x + 0.5 * w, y + 0.5 * h,
           x + 0.3 * w, y + 0.75 * h, x + 0.7 * w, y + 0.75 * h]
    return np.array([x, y, w, h, *kps, score], dtype=np.float32)


class ScaleAwareDetector:
    """Devolve faces em coordenadas da imagem atual, a partir da original."""

    def __init__(
        self,
        original_size: tuple[int, int],
        faces_by_longer_side: dict[int, list[np.ndarray]] | None = None,
        default_faces: list[np.ndarray] | None = None,
    ) -> None:
        self.original_size = original_size
        self.faces_by_longer_side = faces_by_longer_side or {}
        self.default_faces = default_faces
        self.sizes: list[tuple[int, int]] = []

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 - API OpenCV
        self.sizes.append((int(size[0]), int(size[1])))

    def detect(self, image: np.ndarray) -> tuple[float, np.ndarray | None]:
        height, width = image.shape[:2]
        longer = max(height, width)
        orig_w, orig_h = self.original_size
        rows = self.faces_by_longer_side.get(longer, self.default_faces)
        if not rows:
            return 0.0, None
        scale_x = width / float(orig_w)
        scale_y = height / float(orig_h)
        scaled = []
        for row in rows:
            item = np.asarray(row, dtype=np.float32).copy()
            item[0] *= scale_x
            item[2] *= scale_x
            item[1] *= scale_y
            item[3] *= scale_y
            item[4:14:2] *= scale_x
            item[5:14:2] *= scale_y
            scaled.append(item)
        return 1.0, np.stack(scaled)


def test_detection_target_sides_skips_upscale_and_keeps_max_side() -> None:
    assert detection_target_sides(112, 112) == [112]
    assert detection_target_sides(600, 800) == [640, 800]
    assert detection_target_sides(1000, 2000, max_side=1280) == [640, 1280]
    assert detection_target_sides(1000, 2000, max_side=0) == [640, 2000]
    assert detection_target_sides(1000, 2000, max_side=640) == [640]


def test_multiscale_maps_coordinates_back_to_original() -> None:
    original = (2000, 1000)
    face = _yunet_row(100.0, 50.0, 400.0, 500.0, score=0.97)
    detector = ScaleAwareDetector(original, default_faces=[face])
    image = np.zeros((1000, 2000, 3), dtype=np.uint8)

    found = detect_yunet_multiscale(detector, image, max_side=1280)

    assert detector.sizes == [(640, 320), (1280, 640)]
    assert len(found) == 1
    assert found[0].bbox_xyxy.tolist() == pytest.approx([100.0, 50.0, 500.0, 550.0])
    assert found[0].kps[0].tolist() == pytest.approx([180.0, 200.0])
    assert found[0].score == pytest.approx(0.97)


def test_nms_merges_duplicate_detections_across_scales() -> None:
    high = YuNetFace(
        bbox_xyxy=np.array([10.0, 10.0, 110.0, 110.0], dtype=np.float32),
        kps=np.zeros((5, 2), dtype=np.float32),
        score=0.96,
        scale=0.5,
    )
    low = YuNetFace(
        bbox_xyxy=np.array([12.0, 11.0, 108.0, 109.0], dtype=np.float32),
        kps=np.zeros((5, 2), dtype=np.float32),
        score=0.91,
        scale=1.0,
    )
    other = YuNetFace(
        bbox_xyxy=np.array([200.0, 200.0, 240.0, 250.0], dtype=np.float32),
        kps=np.zeros((5, 2), dtype=np.float32),
        score=0.88,
        scale=1.0,
    )
    assert iou_xyxy(high.bbox_xyxy, low.bbox_xyxy) > 0.4
    merged = nms_yunet_faces([low, other, high], iou_threshold=0.4)
    assert len(merged) == 2
    assert merged[0].score == pytest.approx(0.96)
    assert merged[1].score == pytest.approx(0.88)

    original = (2000, 1000)
    face = _yunet_row(100.0, 50.0, 400.0, 500.0, score=0.93)
    detector = ScaleAwareDetector(original, default_faces=[face])
    found = detect_yunet_multiscale(
        detector,
        np.zeros((1000, 2000, 3), dtype=np.uint8),
    )
    assert len(found) == 1
    assert found[0].bbox_xyxy.tolist() == pytest.approx([100.0, 50.0, 500.0, 550.0])


def test_face_found_only_at_640_is_returned() -> None:
    original = (2000, 1000)
    big = _yunet_row(200.0, 80.0, 900.0, 800.0, score=0.94)
    detector = ScaleAwareDetector(
        original,
        faces_by_longer_side={640: [big], 1280: []},
    )
    found = detect_yunet_multiscale(
        detector,
        np.zeros((1000, 2000, 3), dtype=np.uint8),
    )
    assert len(found) == 1
    assert found[0].bbox_xyxy.tolist() == pytest.approx([200.0, 80.0, 1100.0, 880.0])


def test_small_face_found_only_at_larger_scale_is_returned() -> None:
    original = (2000, 1000)
    small = _yunet_row(1800.0, 40.0, 30.0, 38.0, score=0.92)
    detector = ScaleAwareDetector(
        original,
        faces_by_longer_side={640: [], 1280: [small]},
    )
    found = detect_yunet_multiscale(
        detector,
        np.zeros((1000, 2000, 3), dtype=np.uint8),
    )
    assert len(found) == 1
    assert found[0].bbox_xyxy.tolist() == pytest.approx([1800.0, 40.0, 1830.0, 78.0])


def test_detections_are_sorted_by_bbox_area_descending() -> None:
    original = (800, 600)
    small = _yunet_row(10.0, 10.0, 40.0, 40.0, score=0.99)
    large = _yunet_row(100.0, 80.0, 300.0, 320.0, score=0.90)
    detector = ScaleAwareDetector(original, default_faces=[small, large])
    found = detect_yunet_multiscale(
        detector,
        np.zeros((600, 800, 3), dtype=np.uint8),
    )
    assert len(found) == 2
    areas = [
        float((face.bbox_xyxy[2] - face.bbox_xyxy[0]) * (face.bbox_xyxy[3] - face.bbox_xyxy[1]))
        for face in found
    ]
    assert areas[0] > areas[1]
    assert found[0].bbox_xyxy.tolist() == pytest.approx([100.0, 80.0, 400.0, 400.0])


def test_score_threshold_is_respected() -> None:
    original = (640, 480)
    keep = _yunet_row(20.0, 20.0, 80.0, 90.0, score=0.85)
    drop = _yunet_row(200.0, 40.0, 70.0, 80.0, score=0.75)
    detector = ScaleAwareDetector(original, default_faces=[keep, drop])
    found = detect_yunet_multiscale(
        detector,
        np.zeros((480, 640, 3), dtype=np.uint8),
        score_threshold=0.8,
    )
    assert len(found) == 1
    assert found[0].score == pytest.approx(0.85)


def test_gallery_builder_uses_shared_multiscale_helper(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    source = root / "foto.jpg"
    root.mkdir()
    image = np.full((1000, 2000, 3), 90, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    source.write_bytes(encoded.tobytes())

    called: dict[str, object] = {}
    real = detect_yunet_multiscale

    def _wrapper(detector, frame, **kwargs):
        called["kwargs"] = kwargs
        called["shape"] = frame.shape
        return real(detector, frame, **kwargs)

    monkeypatch.setattr("src.gallery_builder.detect_yunet_multiscale", _wrapper)

    original = (2000, 1000)
    face = _yunet_row(100.0, 50.0, 400.0, 500.0, score=0.97)
    fake = ScaleAwareDetector(original, default_faces=[face])
    monkeypatch.setattr(
        "src.gallery_builder.cv2.FaceDetectorYN.create",
        lambda *args, **kwargs: fake,
    )
    monkeypatch.setattr(
        "src.gallery_builder._align_face",
        lambda image, kps, bbox: np.full((112, 112, 3), 180, dtype=np.uint8),
    )

    weights = tmp_path / "yunet.onnx"
    weights.write_bytes(b"fake")
    job = GalleryJob(
        root,
        tmp_path / "out",
        detector_path=weights,
        max_side=1280,
        score_threshold=0.8,
    )
    faces = job.detect_image(source)

    assert called["shape"][:2] == (1000, 2000)
    assert called["kwargs"]["small_side"] == 640
    assert called["kwargs"]["max_side"] == 1280
    assert called["kwargs"]["score_threshold"] == 0.8
    assert fake.sizes == [(640, 320), (1280, 640)]
    assert len(faces) == 1
    assert faces[0].bbox == pytest.approx((100.0, 50.0, 500.0, 550.0))
    assert faces[0].face_index == 0
    assert faces[0].aligned.shape == (112, 112, 3)
