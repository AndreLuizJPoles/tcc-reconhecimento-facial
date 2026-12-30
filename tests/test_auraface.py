"""Testes do extrator AuraFace (ONNX/YuNet mockados, sem baixar pesos)."""

from __future__ import annotations

import numpy as np
import pytest

from src.embedders.auraface import (
    AuraFaceExtractor,
    _order_landmarks,
)


class _FakeSession:
    def __init__(self, output: np.ndarray, providers: list[str]) -> None:
        self._output = np.asarray(output, dtype=np.float32).reshape(1, -1)
        self._providers = providers
        self.inputs: list[np.ndarray] = []

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})(),]

    def get_outputs(self):
        return [type("Output", (), {"name": "embedding"})(),]

    def get_providers(self):
        return self._providers

    def run(self, output_names, feed):
        del output_names
        tensor = np.asarray(feed["input"])
        self.inputs.append(tensor)
        return [np.repeat(self._output, tensor.shape[0], axis=0)]


class _FakeDetector:
    def __init__(self, faces: np.ndarray | None) -> None:
        self._faces = faces
        self.sizes: list[tuple[int, int]] = []

    def setInputSize(self, size):  # noqa: N802 - API do OpenCV
        self.sizes.append(tuple(size))

    def detect(self, image):
        del image
        return 1, self._faces


def _touch_models(tmp_path):
    aura = tmp_path / "glintr100.onnx"
    yunet = tmp_path / "yunet.onnx"
    aura.write_bytes(b"")
    yunet.write_bytes(b"")
    return aura, yunet


def _build(
    monkeypatch,
    tmp_path,
    *,
    faces: np.ndarray | None = None,
    embedding: np.ndarray | None = None,
) -> tuple[AuraFaceExtractor, _FakeSession, _FakeDetector]:
    aura, yunet = _touch_models(tmp_path)
    vector = embedding if embedding is not None else np.arange(512, dtype=np.float32)
    session = _FakeSession(vector.reshape(1, -1), ["CPUExecutionProvider"])
    detector = _FakeDetector(faces)

    monkeypatch.setattr(
        "src.embedders.auraface.ort.InferenceSession",
        lambda *args, **kwargs: session,
    )
    monkeypatch.setattr(
        "src.embedders.auraface.cv2.FaceDetectorYN.create",
        lambda *args, **kwargs: detector,
    )
    extractor = AuraFaceExtractor(
        auraface_model_path=aura,
        yunet_model_path=yunet,
        det_size=(320, 240),
    )
    return extractor, session, detector


def test_order_landmarks_swaps_eye_and_mouth_pairs() -> None:
    yuNet = np.array(
        [[70.0, 51.0], [38.0, 51.0], [56.0, 72.0], [71.0, 92.0], [41.0, 92.0]],
        dtype=np.float32,
    )
    ordered = _order_landmarks(yuNet)
    assert ordered[0, 0] < ordered[1, 0]
    assert ordered[3, 0] < ordered[4, 0]
    assert ordered[0, 0] == 38.0
    assert ordered[3, 0] == 41.0


def test_extract_converts_yunet_bbox_and_normalizes(monkeypatch, tmp_path) -> None:
    kps = [38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041]
    face = np.array([10, 20, 30, 40, *kps, 0.98], dtype=np.float32)
    extractor, session, detector = _build(
        monkeypatch, tmp_path, faces=face.reshape(1, -1)
    )
    detections = extractor.extract(np.full((112, 112, 3), 128, dtype=np.uint8))

    assert detector.sizes == [(112, 112)]
    assert len(detections) == 1
    assert detections[0].bbox.tolist() == [10.0, 20.0, 40.0, 60.0]
    assert detections[0].det_score == pytest.approx(0.98)
    assert detections[0].embedding.shape == (512,)
    assert np.linalg.norm(detections[0].embedding) == pytest.approx(1.0)
    # RGB, (x - 127.5) / 127.5, NCHW; alinhamento identidade preserva o cinza
    tensor = session.inputs[-1]
    assert tensor.shape == (1, 3, 112, 112)
    assert tensor.dtype == np.float32
    expected = (128 - 127.5) / 127.5
    assert tensor.min() == pytest.approx(expected, abs=1e-5)
    assert tensor.max() == pytest.approx(expected, abs=1e-5)


def test_extract_returns_empty_without_faces(monkeypatch, tmp_path) -> None:
    extractor, _, _ = _build(monkeypatch, tmp_path, faces=None)
    assert extractor.extract(np.zeros((64, 64, 3), dtype=np.uint8)) == []


def test_extract_uses_multiscale_and_sorts_by_area(monkeypatch, tmp_path) -> None:
    small = np.array(
        [10, 10, 20, 20, 14, 16, 24, 16, 20, 22, 15, 26, 25, 26, 0.99],
        dtype=np.float32,
    )
    large = np.array(
        [40, 30, 80, 90, 56, 57, 96, 57, 80, 75, 60, 100, 100, 100, 0.91],
        dtype=np.float32,
    )

    class _ScaleAwareDetector:
        def __init__(self) -> None:
            self.sizes: list[tuple[int, int]] = []

        def setInputSize(self, size):  # noqa: N802 - API do OpenCV
            self.sizes.append(tuple(size))

        def detect(self, image):
            height, width = image.shape[:2]
            scale_x = width / 1000.0
            scale_y = height / 800.0
            rows = []
            for row in (small, large):
                item = row.copy()
                item[0] *= scale_x
                item[2] *= scale_x
                item[1] *= scale_y
                item[3] *= scale_y
                item[4:14:2] *= scale_x
                item[5:14:2] *= scale_y
                rows.append(item)
            return 1, np.stack(rows)

    aura, yunet = _touch_models(tmp_path)
    session = _FakeSession(
        np.arange(512, dtype=np.float32).reshape(1, -1), ["CPUExecutionProvider"]
    )
    detector = _ScaleAwareDetector()
    monkeypatch.setattr(
        "src.embedders.auraface.ort.InferenceSession",
        lambda *args, **kwargs: session,
    )
    monkeypatch.setattr(
        "src.embedders.auraface.cv2.FaceDetectorYN.create",
        lambda *args, **kwargs: detector,
    )
    extractor = AuraFaceExtractor(
        auraface_model_path=aura,
        yunet_model_path=yunet,
    )
    detections = extractor.extract(np.full((800, 1000, 3), 128, dtype=np.uint8))

    assert detector.sizes == [(640, 512), (1000, 800)]
    assert len(detections) == 2
    areas = [
        float((det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1]))
        for det in detections
    ]
    assert areas[0] > areas[1]
    assert detections[0].bbox.tolist() == pytest.approx([40.0, 30.0, 120.0, 120.0])


def test_extract_default_score_threshold_matches_gallery(monkeypatch, tmp_path) -> None:
    extractor, _, _ = _build(monkeypatch, tmp_path, faces=None)
    assert extractor._score_threshold == pytest.approx(0.8)
    assert extractor._max_side == 1280


def test_embed_aligned_flip_sums_raw_then_normalizes(monkeypatch, tmp_path) -> None:
    base = np.zeros((1, 512), dtype=np.float32)
    base[0, 0] = 3.0
    base[0, 1] = 4.0
    extractor, session, _ = _build(monkeypatch, tmp_path, embedding=base)
    images = np.full((2, 112, 112, 3), 128, dtype=np.uint8)

    plain = extractor.embed_aligned(images, batch_size=2)
    flipped = extractor.embed_aligned(images, flip=True, batch_size=2)

    assert plain.shape == (2, 512)
    assert np.allclose(np.linalg.norm(plain, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(flipped, axis=1), 1.0)
    # flip soma a saída crua original + espelhada; a direção não muda
    assert np.allclose(plain, flipped, atol=1e-6)
    assert len(session.inputs) == 3


def test_embed_aligned_rejects_empty_batch(monkeypatch, tmp_path) -> None:
    extractor, _, _ = _build(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="Nenhuma imagem"):
        extractor.embed_aligned(np.zeros((0, 112, 112, 3), dtype=np.uint8))


def test_missing_models_raise_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="download_auraFace_weights"):
        AuraFaceExtractor(
            auraface_model_path=tmp_path / "nao-existe.onnx",
            yunet_model_path=tmp_path / "yunet.onnx",
        )


def test_embed_aligned_does_not_require_yunet(monkeypatch, tmp_path) -> None:
    aura = tmp_path / "glintr100.onnx"
    aura.write_bytes(b"")
    session = _FakeSession(
        np.arange(512, dtype=np.float32).reshape(1, -1), ["CPUExecutionProvider"]
    )
    created: list[str] = []
    monkeypatch.setattr(
        "src.embedders.auraface.ort.InferenceSession",
        lambda *args, **kwargs: session,
    )
    monkeypatch.setattr(
        "src.embedders.auraface.cv2.FaceDetectorYN.create",
        lambda *args, **kwargs: created.append("yunet"),
    )

    extractor = AuraFaceExtractor(
        auraface_model_path=aura,
        yunet_model_path=tmp_path / "nao-existe.onnx",
    )
    output = extractor.embed_aligned(
        np.full((1, 112, 112, 3), 128, dtype=np.uint8)
    )

    assert output.shape == (1, 512)
    assert created == [], "embed_aligned/verify não deve carregar o YuNet"


def test_extract_loads_yunet_lazily_and_errors_when_missing(
    monkeypatch, tmp_path
) -> None:
    aura = tmp_path / "glintr100.onnx"
    aura.write_bytes(b"")
    session = _FakeSession(
        np.arange(512, dtype=np.float32).reshape(1, -1), ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(
        "src.embedders.auraface.ort.InferenceSession",
        lambda *args, **kwargs: session,
    )

    extractor = AuraFaceExtractor(
        auraface_model_path=aura,
        yunet_model_path=tmp_path / "nao-existe.onnx",
    )
    with pytest.raises(FileNotFoundError, match="YuNet"):
        extractor.extract(np.zeros((64, 64, 3), dtype=np.uint8))


def test_resolve_providers_cpu_never_falls_back_to_cuda(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.embedders.auraface.ort.get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    cpu = AuraFaceExtractor.resolve_providers(
        ctx_id=-1, providers=["CPUExecutionProvider"]
    )
    assert cpu == ["CPUExecutionProvider"]
    auto = AuraFaceExtractor.resolve_providers(ctx_id=-1)
    assert auto == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_resolve_providers_cuda_requires_gpu_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.embedders.auraface.ort.get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    with pytest.raises(ValueError, match="onnxruntime-gpu"):
        AuraFaceExtractor.resolve_providers(ctx_id=0)
    with pytest.raises(ValueError, match="CUDAExecutionProvider"):
        AuraFaceExtractor.resolve_providers(
            ctx_id=-1,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )


def test_resolve_providers_cuda_with_gpu_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.embedders.auraface.ort.get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert AuraFaceExtractor.resolve_providers(ctx_id=0) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_device_info_reports_effective_session_providers(
    monkeypatch, tmp_path
) -> None:
    aura = tmp_path / "glintr100.onnx"
    aura.write_bytes(b"")
    captured: dict[str, list[str]] = {}

    def session_factory(path, sess_options=None, providers=None, **kwargs):
        del path, sess_options, kwargs
        captured["providers"] = list(providers or [])
        return _FakeSession(
            np.arange(512, dtype=np.float32).reshape(1, -1),
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    monkeypatch.setattr(
        "src.embedders.auraface.ort.InferenceSession", session_factory
    )
    monkeypatch.setattr(
        "src.embedders.auraface.ort.get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    extractor = AuraFaceExtractor(
        auraface_model_path=aura,
        yunet_model_path=tmp_path / "yunet.onnx",
        ctx_id=0,
    )

    assert captured["providers"] == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert extractor.providers == (
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )
    assert extractor.device_info.startswith("cuda (CUDAExecutionProvider")
