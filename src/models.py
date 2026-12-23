"""Tipos compartilhados e factory de extratores faciais."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from src.embedders.base import FaceEmbedder


@dataclass
class FaceDetection:
    """Uma face detectada: embedding L2, bbox (ROI) e score do detector."""

    embedding: np.ndarray
    bbox: np.ndarray
    det_score: float


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    embedding = np.asarray(vector, dtype=np.float32).reshape(-1)
    if embedding.size == 0:
        raise ValueError("O embedding está vazio.")
    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise ValueError("Não é possível normalizar um embedding nulo.")
    return embedding / norm


SUPPORTED_MODELS = ("arcface", "cosface", "auraface")
IMPLEMENTED_MODELS = ("arcface", "auraface")


def available_providers() -> tuple[str, ...]:
    """Execution providers reais do ONNX Runtime instalado (vazio se ausente)."""
    try:
        import onnxruntime as ort
    except ImportError:
        return ()
    return tuple(ort.get_available_providers())


def _cuda_providers_or_raise() -> list[str]:
    available = available_providers()
    if "CUDAExecutionProvider" not in available:
        available_text = ", ".join(available) or "nenhum"
        raise ValueError(
            "CUDAExecutionProvider indisponível no ONNX Runtime instalado "
            f"(provedores disponíveis: {available_text}). Para usar GPU instale "
            "onnxruntime-gpu (requirements-gpu.txt); para CPU use --device cpu "
            "ou --device auto."
        )
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def resolve_device(
    device: str | None = None,
    *,
    ctx_id: int = -1,
    providers: list[str] | None = None,
) -> tuple[int, list[str] | None]:
    """Traduz ``--device`` para ctx_id (ArcFace) e providers (AuraFace).

    ``auto`` usa CUDA quando o runtime a oferece e cai para CPU com aviso.
    ``cpu`` fixa CPU sem consultar providers; ``cuda`` exige CUDAExecutionProvider
    e falha com mensagem clara se o pacote GPU nao estiver instalado.
    ``--ctx-id`` segue valendo como legado quando ``--device`` nao foi pedido.
    """
    import warnings

    if device is None:
        return ctx_id, providers

    choice = str(device).strip().lower()
    if choice in ("", "auto"):
        if ctx_id != -1:
            if ctx_id >= 0:
                return ctx_id, providers or _cuda_providers_or_raise()
            return ctx_id, providers or ["CPUExecutionProvider"]
        has_cuda = "CUDAExecutionProvider" in available_providers()
        if has_cuda:
            return (0, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        warnings.warn(
            "GPU/CUDA indisponível; device=auto usando CPU. "
            "Para forçar GPU use --device cuda (exige onnxruntime-gpu).",
            stacklevel=2,
        )
        return (-1, ["CPUExecutionProvider"])
    if choice == "cpu":
        return -1, ["CPUExecutionProvider"]
    if choice == "cuda":
        return 0, _cuda_providers_or_raise()
    raise ValueError(f"device desconhecido: {device!r}. Use cpu, cuda ou auto.")


def get_embedder(
    model_name: str = "arcface",
    adapter: str | Path | None = None,
    ctx_id: int = -1,
    det_size: tuple[int, int] = (640, 640),
    app: Any | None = None,
    providers: list[str] | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> FaceEmbedder:
    """Factory de extratores.

    Modelos implementados: ``arcface`` (InsightFace buffalo_l) e ``auraface``
    (glintr100 + YuNet). ``cosface`` continua stub.

    adapter:
      - None / "none" / "" → modelo puro
      - caminho .pt → AdaptedArcFaceExtractor com LinearAdapter (só ArcFace)

    ``ctx_id``: no ArcFace é o do InsightFace (-1 CPU, 0 GPU). No AuraFace,
    ``ctx_id >= 0`` pede CUDA e ``ctx_id == -1`` escolhe CUDA/DML/CPU conforme
    o ``onnxruntime`` disponível; ``providers`` (só AuraFace) fixa a lista de
    execution providers, p.ex. ``["CPUExecutionProvider"]``. ``device`` é o
    dispositivo efetivo do adaptador torch; quando omitido/auto segue ``ctx_id``.
    """
    from src.embedders.arcface import ArcFaceExtractor

    name = (model_name or "arcface").strip().lower()
    adapter_arg = None if adapter in (None, "", "none") else Path(adapter)

    if name == "cosface":
        from src.embedders.stubs import CosFaceExtractor

        return CosFaceExtractor(ctx_id=ctx_id, det_size=det_size, **kwargs)

    if name == "auraface":
        from src.embedders.auraface import AuraFaceExtractor

        if adapter_arg is not None:
            raise ValueError(
                "O adaptador linear só existe para ArcFace. "
                "Use --model arcface --adapter ... ou --model auraface --adapter none."
            )
        requested_providers = (
            list(providers)
            if providers
            else (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if ctx_id >= 0
                else []
            )
        )
        if "CUDAExecutionProvider" in requested_providers:
            _cuda_providers_or_raise()
        return AuraFaceExtractor(
            det_size=det_size,
            ctx_id=ctx_id,
            providers=providers,
            **kwargs,
        )

    if name != "arcface":
        raise ValueError(
            f"Modelo desconhecido: {model_name!r}. "
            f"Suportados: {', '.join(SUPPORTED_MODELS)} "
            f"(implementados: {', '.join(IMPLEMENTED_MODELS)})."
        )

    if ctx_id >= 0:
        _cuda_providers_or_raise()

    buffalo_name = kwargs.pop("buffalo_name", "buffalo_l")
    base = ArcFaceExtractor(
        model_name=buffalo_name,
        ctx_id=ctx_id,
        det_size=det_size,
        app=app,
        **kwargs,
    )
    if adapter_arg is None:
        return base

    from src.embedders.adapted import AdaptedArcFaceExtractor
    from src.finetuning import load_adapter

    linear_adapter = load_adapter(adapter_arg)
    adapter_device = (device or "").strip().lower()
    if adapter_device in ("", "auto"):
        adapter_device = "cuda" if ctx_id >= 0 else "cpu"
    return AdaptedArcFaceExtractor(
        base=base,
        adapter=linear_adapter,
        device=adapter_device,
    )


def __getattr__(name: str) -> Any:
    """Lazy exports para evitar import circular com src.embedders.*."""
    if name == "ArcFaceExtractor":
        from src.embedders.arcface import ArcFaceExtractor

        return ArcFaceExtractor
    if name == "FaceEmbedder":
        from src.embedders.base import FaceEmbedder

        return FaceEmbedder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
