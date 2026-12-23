"""Testes do seletor GPU/CPU compartilhado por ArcFace e AuraFace."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.embedders.arcface import ArcFaceExtractor
from src.main import build_extractor
from src.models import get_embedder, resolve_device


def test_resolve_device_cpu_never_asks_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail() -> tuple[str, ...]:
        raise AssertionError("--device cpu não deve consultar available_providers()")

    monkeypatch.setattr("src.models.available_providers", _fail)
    assert resolve_device("cpu") == (-1, ["CPUExecutionProvider"])
    assert resolve_device("cpu", ctx_id=0) == (-1, ["CPUExecutionProvider"])


def test_resolve_device_cuda_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.models.available_providers",
        lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    assert resolve_device("cuda") == (
        0,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def test_resolve_device_cuda_requires_cuda_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.models.available_providers", lambda: ("CPUExecutionProvider",))
    with pytest.raises(ValueError, match="CUDAExecutionProvider") as error:
        resolve_device("cuda")
    assert "onnxruntime-gpu" in str(error.value)


def test_resolve_device_auto_uses_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.models.available_providers",
        lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    assert resolve_device("auto") == (
        0,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def test_resolve_device_auto_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.models.available_providers", lambda: ("CPUExecutionProvider",))
    with pytest.warns(UserWarning, match="GPU/CUDA indisponível"):
        assert resolve_device("auto") == (-1, ["CPUExecutionProvider"])


def test_resolve_device_auto_never_falls_back_to_directml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.models.available_providers",
        lambda: ("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    with pytest.warns(UserWarning, match="GPU/CUDA indisponível"):
        assert resolve_device("auto") == (-1, ["CPUExecutionProvider"])


def test_resolve_device_keeps_legacy_ctx_id_when_device_omitted() -> None:
    assert resolve_device(None, ctx_id=0) == (0, None)


def test_resolve_device_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="desconhecido"):
        resolve_device("tpu")


def test_arcface_reports_effective_device() -> None:
    recognition = MagicMock()
    assert ArcFaceExtractor(recognition=recognition, ctx_id=0).device_info == "cuda (ctx_id=0)"
    assert ArcFaceExtractor(recognition=recognition, ctx_id=-1).device_info == "cpu (ctx_id=-1)"


def test_cuda_without_provider_fails_before_constructing_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.models.available_providers", lambda: ("CPUExecutionProvider",))

    def _fail_get_embedder(*args, **kwargs):
        raise AssertionError("não deve construir extrator sem CUDAExecutionProvider")

    monkeypatch.setattr("src.main.get_embedder", _fail_get_embedder)
    for model_name in ("arcface", "auraface"):
        args = SimpleNamespace(
            model=model_name,
            adapter="none",
            device="cuda",
            ctx_id=-1,
            providers=None,
        )
        with pytest.raises(ValueError, match="CUDAExecutionProvider"):
            build_extractor(args)


def test_get_embedder_requires_cuda_provider_for_both_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr("src.models.available_providers", lambda: ("CPUExecutionProvider",))
    with pytest.raises(ValueError, match="CUDAExecutionProvider"):
        get_embedder("arcface", ctx_id=0)
    aura = tmp_path / "aura.onnx"
    aura.write_bytes(b"")
    with pytest.raises(ValueError, match="CUDAExecutionProvider"):
        get_embedder(
            "auraface",
            ctx_id=0,
            auraface_model_path=aura,
            yunet_model_path=tmp_path / "yunet.onnx",
        )
