"""Utilitários compartilhados pelos scripts de auditoria de fairness (RC5/RC8/RC10)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models import FaceDetection


def bbox_area(bbox: Any) -> float:
    """Área real de uma bbox XYXY = (x2 - x1) * (y2 - y1)."""
    box = np.asarray(bbox, dtype=float).reshape(-1)
    if box.size < 4:
        raise ValueError(f"bbox deve ter 4 coordenadas XYXY, recebido: {bbox!r}")
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def select_detection(
    detections: list[FaceDetection],
    policy: str = "largest",
) -> FaceDetection | None:
    """Seleciona uma detecção conforme a política multi-face.

    - ``largest``: maior área da bbox (XYXY), desempate por ``det_score``.
    - ``confidence``: maior ``det_score`` (padrão do Thiago em audit_global.py:27),
      desempate por área da bbox.
    - ``skip``/``error``: tratados pelo chamador, que registra as contagens.
    """
    if not detections:
        return None
    if policy == "largest":
        return max(detections, key=lambda d: (bbox_area(d.bbox), float(d.det_score)))
    if policy == "confidence":
        return max(detections, key=lambda d: (float(d.det_score), bbox_area(d.bbox)))
    raise ValueError(f"Política multi-face desconhecida: {policy!r}")


def effective_device(extractor: Any, args: Any) -> str:
    """Provider/dispositivo efetivo do extrator, com fallback pedido pelo CLI."""
    info = getattr(extractor, "device_info", None)
    if info:
        return str(info)
    device = getattr(args, "device", None)
    ctx_id = getattr(args, "ctx_id", None)
    if ctx_id is not None and str(ctx_id) not in ("-1", "None"):
        return f"ctx_id={ctx_id}"
    return str(device or "auto")


def multi_face_parser(parser: Any, default: str = "largest") -> None:
    """Adiciona --multi-face-policy padronizado aos scripts de auditoria."""
    parser.add_argument(
        "--multi-face-policy",
        choices=["largest", "confidence", "skip", "error"],
        default=default,
        help=(
            "Política explícita para imagens com mais de uma face: "
            "largest (maior área XYXY, desempate por det_score), "
            "confidence (maior det_score, desempate por área), "
            "skip (ignora a imagem) ou error (aborta). Política e contagens são registradas."
        ),
    )


def pair_group_mask(pairs_df: Any, group: Any) -> Any:
    """Máscara de pares atribuídos a um grupo (RC9).

    Genuínos entram pelo grupo comum (group1); impostores cruzados entram nos
    dois grupos (group1 ou group2), para que cada grupo seja avaliado tanto com
    impostores intra-grupo quanto inter-grupo.
    """
    import pandas as pd

    return (pairs_df["group1"] == group) | ((pairs_df["label"] == 0) & (pairs_df["group2"] == group))


def pair_groups(pairs_df: Any) -> list[Any]:
    """Lista ordenada de grupos presentes em group1 ou group2."""
    import pandas as pd

    values = pd.concat([pairs_df["group1"], pairs_df["group2"]]).dropna().unique().tolist()
    return sorted(str(v) for v in values)


def extract_embeddings(extractor: Any, image_paths: list[Any], policy: str, load_image: Any) -> tuple[dict, dict]:
    """Extrai embeddings aplicando a política multi-face e registrando contagens.

    Retorna ``(embeddings, stats)`` com ``stats`` contendo no_face, multi_face,
    skipped_multi_face e used.
    """
    embeddings = {}
    stats = {"no_face": 0, "multi_face": 0, "skipped_multi_face": 0, "used": 0}
    for path in image_paths:
        img = load_image(path)
        dets = extractor.extract(img)
        if not dets:
            stats["no_face"] += 1
            continue
        if len(dets) > 1:
            stats["multi_face"] += 1
            if policy == "error":
                raise ValueError(f"Multi-face detectado em {path} (policy=error)")
            if policy == "skip":
                stats["skipped_multi_face"] += 1
                continue
        detection = dets[0] if len(dets) == 1 else select_detection(dets, policy)
        if detection is None:
            stats["no_face"] += 1
            continue
        embeddings[path] = detection.embedding
        stats["used"] += 1
    return embeddings, stats
