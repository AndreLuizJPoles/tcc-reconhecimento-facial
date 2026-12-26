"""Testes permanentes dos utilitários de fairness (RC5/RC8/RC10)."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.models import FaceDetection
from tests.fairness_audit.common import (
    bbox_area,
    effective_device,
    extract_embeddings,
    select_detection,
)
from tests.fairness_audit.metrics import compute_eer


def _detection(values: list[float], box: list[float], score: float) -> FaceDetection:
    return FaceDetection(
        embedding=np.array(values, dtype=np.float32),
        bbox=np.array(box, dtype=np.float32),
        det_score=score,
    )


def test_bbox_area_uses_xyxy_corners() -> None:
    assert bbox_area([10, 20, 30, 50]) == pytest.approx(600.0)
    assert bbox_area([30, 20, 10, 50]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="4 coordenadas"):
        bbox_area([1, 2, 3])


def test_select_detection_largest_prefers_area_then_score() -> None:
    small_high = _detection([1, 0], [0, 0, 2, 2], 0.99)
    big_low = _detection([0, 1], [0, 0, 10, 10], 0.60)
    assert select_detection([small_high, big_low], "largest") is big_low
    tie_a = _detection([1, 0], [0, 0, 10, 10], 0.70)
    tie_b = _detection([0, 1], [0, 0, 10, 10], 0.80)
    assert select_detection([tie_a, tie_b], "largest") is tie_b
    assert select_detection([], "largest") is None


def test_select_detection_confidence_prefers_score_then_area() -> None:
    small_high = _detection([1, 0], [0, 0, 2, 2], 0.99)
    big_low = _detection([0, 1], [0, 0, 10, 10], 0.60)
    assert select_detection([small_high, big_low], "confidence") is small_high
    tie_small = _detection([1, 0], [0, 0, 2, 2], 0.80)
    tie_big = _detection([0, 1], [0, 0, 10, 10], 0.80)
    assert select_detection([tie_small, tie_big], "confidence") is tie_big
    with pytest.raises(ValueError, match="desconhecida"):
        select_detection([small_high], "aleatoria")


def test_effective_device_prefers_effective_provider() -> None:
    extractor = SimpleNamespace(
        device_info="cuda (CUDAExecutionProvider, CPUExecutionProvider)"
    )
    args = SimpleNamespace(device="auto", ctx_id=0)
    assert effective_device(extractor, args) == (
        "cuda (CUDAExecutionProvider, CPUExecutionProvider)"
    )


def test_effective_device_falls_back_to_requested_device_or_ctx_id() -> None:
    assert effective_device(object(), SimpleNamespace(device="cpu", ctx_id=-1)) == "cpu"
    assert effective_device(object(), SimpleNamespace(device="auto", ctx_id=0)) == "ctx_id=0"
    assert effective_device(object(), SimpleNamespace()) == "auto"


def test_extract_embeddings_counts_no_face_and_respects_policy() -> None:
    detections = {
        "empty.jpg": [],
        "single.jpg": [_detection([1, 0], [0, 0, 5, 5], 0.8)],
        "multi.jpg": [
            _detection([1, 0], [0, 0, 2, 2], 0.99),
            _detection([0, 1], [0, 0, 10, 10], 0.60),
        ],
    }
    extractor = SimpleNamespace(extract=lambda img: detections[img])
    paths = list(detections)

    embeddings, stats = extract_embeddings(extractor, paths, "largest", lambda p: p)
    assert set(embeddings) == {"single.jpg", "multi.jpg"}
    assert np.allclose(embeddings["multi.jpg"], [0.0, 1.0])
    assert stats == {"no_face": 1, "multi_face": 1, "skipped_multi_face": 0, "used": 2}

    embeddings_skip, stats_skip = extract_embeddings(extractor, paths, "skip", lambda p: p)
    assert set(embeddings_skip) == {"single.jpg"}
    assert stats_skip == {"no_face": 1, "multi_face": 1, "skipped_multi_face": 1, "used": 1}

    with pytest.raises(ValueError, match="policy=error"):
        extract_embeddings(extractor, paths, "error", lambda p: p)


def test_compute_eer_returns_finite_threshold_for_constant_scores() -> None:
    eer, threshold = compute_eer(np.full(4, 0.5), np.full(4, 0.5))
    assert np.isfinite(eer)
    assert np.isfinite(threshold)
    assert 0.0 <= eer <= 1.0
