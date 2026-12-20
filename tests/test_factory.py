"""Testes do protocolo FaceEmbedder e da factory get_embedder."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.embedders.arcface import ArcFaceExtractor
from src.embedders.base import FaceEmbedder
from src.models import get_embedder


def test_get_embedder_returns_arcface_without_adapter() -> None:
    app = MagicMock()
    app.get.return_value = []
    embedder = get_embedder(model_name="arcface", adapter="none", app=app)
    assert isinstance(embedder, ArcFaceExtractor)
    assert embedder.name == "arcface"
    assert isinstance(embedder, FaceEmbedder)
    detections = embedder.extract(np.zeros((16, 16, 3), dtype=np.uint8))
    assert detections == []


def test_get_embedder_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="desconhecido"):
        get_embedder(model_name="facenet")


def test_cosface_stub_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="CosFace"):
        get_embedder(model_name="cosface")


def test_auraface_factory_passes_paths_and_det_size(monkeypatch) -> None:
    captured = {}

    class FakeAuraFaceExtractor:
        name = "auraface"

        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "src.embedders.auraface.AuraFaceExtractor", FakeAuraFaceExtractor
    )
    embedder = get_embedder(
        model_name="auraface",
        det_size=(320, 240),
        auraface_model_path="aura.onnx",
        yunet_model_path="yunet.onnx",
    )
    assert isinstance(embedder, FakeAuraFaceExtractor)
    assert embedder.name == "auraface"
    assert captured["det_size"] == (320, 240)
    assert captured["auraface_model_path"] == "aura.onnx"
    assert captured["yunet_model_path"] == "yunet.onnx"


def test_auraface_factory_passes_ctx_id_and_providers(monkeypatch) -> None:
    captured = {}

    class FakeAuraFaceExtractor:
        name = "auraface"

        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "src.embedders.auraface.AuraFaceExtractor", FakeAuraFaceExtractor
    )
    get_embedder(
        model_name="auraface",
        ctx_id=0,
        providers=["CPUExecutionProvider"],
    )
    assert captured["ctx_id"] == 0
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_auraface_missing_models_raise_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="AuraFace"):
        get_embedder(
            model_name="auraface",
            auraface_model_path=tmp_path / "nao-existe.onnx",
            yunet_model_path=tmp_path / "yunet.onnx",
        )


def test_auraface_rejects_linear_adapter() -> None:
    with pytest.raises(ValueError, match="adaptador"):
        get_embedder(model_name="auraface", adapter="results/adapters/x.pt")
