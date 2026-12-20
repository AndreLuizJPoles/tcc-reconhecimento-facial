"""Testes do seletor GPU/CPU compartilhado por ArcFace e AuraFace."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.embedders.arcface import ArcFaceExtractor
from src.models import resolve_device


def test_resolve_device_cpu_never_asks_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.models.available_providers",
        lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    assert resolve_device("cpu") == (-1, ["CPUExecutionProvider"])


def test_resolve_device_cuda_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.models.available_providers",
        lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    assert resolve_device("cuda") == (
        0,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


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
        assert resolve_device("auto") == (-1, None)


def test_resolve_device_keeps_legacy_ctx_id_when_device_omitted() -> None:
    assert resolve_device(None, ctx_id=0) == (0, None)


def test_resolve_device_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="desconhecido"):
        resolve_device("tpu")


def test_arcface_reports_effective_device() -> None:
    recognition = MagicMock()
    assert ArcFaceExtractor(recognition=recognition, ctx_id=0).device_info == "cuda (ctx_id=0)"
    assert ArcFaceExtractor(recognition=recognition, ctx_id=-1).device_info == "cpu (ctx_id=-1)"
