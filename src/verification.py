"""Avaliação 1:1 em benchmarks InsightFace já alinhados."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from src.data.verification import AlignedPairDataset
from src.metrics import VerificationReport, evaluate_verification, pair_cosine_scores
from src.visualization import save_roc_curve

VERIFICATION_CSV_FIELDS = [
    "benchmark",
    "model",
    "flip",
    "device",
    "n_pairs",
    "n_folds",
    "accuracy_mean",
    "accuracy_std",
    "auc",
    "eer",
    "eer_threshold",
    "tar_at_far_1e-02",
    "tar_at_far_1e-03",
    "tar_at_far_1e-04",
    "best_threshold",
    "best_threshold_mean",
    "best_threshold_std",
    "embed_seconds",
]


def _row(report: VerificationReport) -> dict[str, object]:
    tar = report.tar_at_far
    return {
        "benchmark": report.benchmark,
        "model": report.model,
        "flip": report.flip,
        "device": report.device,
        "n_pairs": report.n_pairs,
        "n_folds": report.n_folds,
        "accuracy_mean": report.accuracy_mean,
        "accuracy_std": report.accuracy_std,
        "auc": report.auc,
        "eer": report.eer,
        "eer_threshold": report.eer_threshold,
        "tar_at_far_1e-02": tar.get("1e-02", ""),
        "tar_at_far_1e-03": tar.get("1e-03", ""),
        "tar_at_far_1e-04": tar.get("1e-04", ""),
        "best_threshold": report.best_threshold,
        "best_threshold_mean": report.best_threshold_mean,
        "best_threshold_std": report.best_threshold_std,
        "embed_seconds": report.embed_seconds,
    }


def format_verification_table(reports: list[VerificationReport]) -> str:
    """Tabela texto com acurácia em porcentagem (média ± desvio)."""
    header = (
        f"{'benchmark':<12} {'acc %':>16} {'AUC':>8} {'EER':>8} "
        f"{'TAR@1e-2':>10} {'TAR@1e-3':>10} {'TAR@1e-4':>10} {'thr':>8}"
    )
    lines = [header]
    for report in reports:
        accuracy = f"{100.0 * report.accuracy_mean:.2f} ± {100.0 * report.accuracy_std:.2f}"
        lines.append(
            f"{report.benchmark:<12} {accuracy:>16} {report.auc:8.4f} {report.eer:8.4f} "
            f"{report.tar_at_far.get('1e-02', float('nan')):10.4f} "
            f"{report.tar_at_far.get('1e-03', float('nan')):10.4f} "
            f"{report.tar_at_far.get('1e-04', float('nan')):10.4f} "
            f"{report.best_threshold:8.4f}"
        )
    return "\n".join(lines)


def evaluate_aligned_benchmark(
    embedder: object,
    dataset: AlignedPairDataset,
    *,
    flip: bool = False,
    batch_size: int = 32,
    n_folds: int = 10,
    progress: bool = True,
    model: str = "",
    device: str = "",
) -> VerificationReport:
    """Embute o .bin (sem detector) e calcula o protocolo 10-fold."""
    embed_aligned = getattr(embedder, "embed_aligned", None)
    if not callable(embed_aligned):
        raise ValueError(
            f"O modelo {getattr(embedder, 'name', model) or model} não implementa "
            "embed_aligned. Os benchmarks .bin já estão alinhados e não usam o detector."
        )
    if batch_size < 1:
        raise ValueError("batch_size deve ser >= 1.")

    images = dataset.images
    n_images = int(images.shape[0])
    n_batches = int(math.ceil(n_images / batch_size))
    starts = range(0, n_images, batch_size)
    if progress:
        from tqdm import tqdm

        starts = tqdm(starts, total=n_batches, desc=f"embed {dataset.name}")

    parts: list[np.ndarray] = []
    started = time.perf_counter()
    for start in starts:
        batch = images[start : start + batch_size]
        parts.append(embed_aligned(batch, flip=flip, batch_size=batch_size))
    elapsed = time.perf_counter() - started
    embeddings = np.concatenate(parts, axis=0)
    if embeddings.shape[0] != n_images:
        raise ValueError(
            f"embed_aligned devolveu {embeddings.shape[0]} vetores para {n_images} imagens."
        )

    report = evaluate_verification(
        pair_cosine_scores(embeddings),
        dataset.issame,
        n_folds=n_folds,
    )
    report.benchmark = dataset.name
    report.model = model or str(getattr(embedder, "name", ""))
    report.flip = flip
    report.device = device
    report.batch_size = batch_size
    report.embed_seconds = float(elapsed)
    return report


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=VERIFICATION_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def save_verification_report(
    report: VerificationReport,
    output_dir: str | Path,
    *,
    save_roc: bool = False,
) -> dict[str, str]:
    """Grava JSON e CSV de um benchmark. ROC só com ``save_roc``."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    slug = report.benchmark or "benchmark"
    json_path = directory / f"{slug}.json"
    csv_path = directory / f"{slug}.csv"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )
    _write_csv(csv_path, [_row(report)])
    saved = {"json": str(json_path), "csv": str(csv_path)}
    if not save_roc:
        return saved
    if report.roc_fpr is None or report.roc_tpr is None or report.roc_thresholds is None:
        return saved

    roc_json = directory / f"{slug}_roc.json"
    roc_png = directory / f"{slug}_roc.png"
    thresholds = [
        None if not np.isfinite(value) else float(value)
        for value in report.roc_thresholds
    ]
    roc_json.write_text(
        json.dumps(
            {
                "benchmark": report.benchmark,
                "auc": report.auc,
                "fpr": report.roc_fpr.tolist(),
                "tpr": report.roc_tpr.tolist(),
                "thresholds": thresholds,
            }
        ),
        encoding="utf-8",
    )
    save_roc_curve(
        report.roc_fpr,
        report.roc_tpr,
        roc_png,
        title=f"{report.benchmark} ({report.model or 'embedder'})",
        auc=report.auc,
    )
    saved["roc_json"] = str(roc_json)
    saved["roc_png"] = str(roc_png)
    return saved


def save_verification_summary(
    reports: list[VerificationReport],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """CSV e JSON consolidados de todos os benchmarks da execução."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = _write_csv(directory / "summary.csv", [_row(report) for report in reports])
    json_path = directory / "summary.json"
    json_path.write_text(
        json.dumps([report.to_dict() for report in reports], indent=2),
        encoding="utf-8",
    )
    return csv_path, json_path
