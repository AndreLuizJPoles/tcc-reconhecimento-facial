"""Avaliação 1:1 em benchmarks InsightFace já alinhados."""

from __future__ import annotations

import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from src.data.verification import VERIFICATION_BENCHMARKS, AlignedPairDataset
from src.metrics import VerificationReport, evaluate_verification, pair_cosine_scores
from src.visualization import save_roc_curve

_MODEL_DIR_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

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
    return _row_from_payload(report.to_dict())


def _field(report: VerificationReport | dict[str, object], name: str) -> object:
    if isinstance(report, dict):
        return report[name]
    return getattr(report, name)


def format_verification_table(
    reports: list[VerificationReport] | list[dict[str, object]],
) -> str:
    """Tabela texto com acurácia em porcentagem (média ± desvio)."""
    header = (
        f"{'benchmark':<12} {'acc %':>16} {'AUC':>8} {'EER':>8} "
        f"{'TAR@1e-2':>10} {'TAR@1e-3':>10} {'TAR@1e-4':>10} {'thr':>8}"
    )
    lines = [header]
    for report in reports:
        accuracy_mean = float(_field(report, "accuracy_mean"))
        accuracy_std = float(_field(report, "accuracy_std"))
        accuracy = f"{100.0 * accuracy_mean:.2f} ± {100.0 * accuracy_std:.2f}"
        tar = _field(report, "tar_at_far") or {}
        if not isinstance(tar, dict):
            tar = {}
        lines.append(
            f"{str(_field(report, 'benchmark')):<12} {accuracy:>16} "
            f"{float(_field(report, 'auc')):8.4f} {float(_field(report, 'eer')):8.4f} "
            f"{float(tar.get('1e-02', float('nan'))):10.4f} "
            f"{float(tar.get('1e-03', float('nan'))):10.4f} "
            f"{float(tar.get('1e-04', float('nan'))):10.4f} "
            f"{float(_field(report, 'best_threshold')):8.4f}"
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


def verification_model_dirname(model: str) -> str:
    """Nome de pasta seguro. Modelos diferentes não compartilham diretório."""
    cleaned = _MODEL_DIR_UNSAFE.sub("-", model.strip()).strip(".-")
    return cleaned or "model"


def verification_results_dir(output_dir: str | Path, model: str) -> Path:
    """``results/verification/<modelo>/``. Uma nova rodada regrava os mesmos arquivos."""
    return Path(output_dir) / verification_model_dirname(model)


def _benchmark_slug(name: str) -> str:
    return name or "benchmark"


def _is_benchmark_report(path: Path) -> bool:
    if path.suffix != ".json" or path.name == "summary.json":
        return False
    return not path.name.endswith("_roc.json")


def _order_payloads(stored: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    known = [name for name in VERIFICATION_BENCHMARKS if name in stored]
    extra = sorted(name for name in stored if name not in VERIFICATION_BENCHMARKS)
    return [stored[name] for name in known + extra]


def load_saved_benchmark_payloads(directory: str | Path) -> list[dict[str, object]]:
    """Lê os JSON por base já gravados, na ordem do protocolo.

    Ignora ``summary.json`` e ``*_roc.json``. A ordem é a dos benchmarks
    conhecidos (lfw, cfp_fp, agedb_30, calfw, cplfw) e, depois, o restante
    em ordem alfabética.
    """
    folder = Path(directory)
    if not folder.is_dir():
        return []
    stored: dict[str, dict[str, object]] = {}
    for path in sorted(folder.glob("*.json")):
        if not _is_benchmark_report(path):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path.name} não é um relatório de benchmark.")
        name = _benchmark_slug(str(payload.get("benchmark") or path.stem))
        stored[name] = payload
    return _order_payloads(stored)


def _row_from_payload(payload: dict[str, object]) -> dict[str, object]:
    tar = payload.get("tar_at_far") or {}
    if not isinstance(tar, dict):
        tar = {}
    return {
        "benchmark": payload.get("benchmark", ""),
        "model": payload.get("model", ""),
        "flip": payload.get("flip", ""),
        "device": payload.get("device", ""),
        "n_pairs": payload.get("n_pairs", ""),
        "n_folds": payload.get("n_folds", ""),
        "accuracy_mean": payload.get("accuracy_mean", ""),
        "accuracy_std": payload.get("accuracy_std", ""),
        "auc": payload.get("auc", ""),
        "eer": payload.get("eer", ""),
        "eer_threshold": payload.get("eer_threshold", ""),
        "tar_at_far_1e-02": tar.get("1e-02", ""),
        "tar_at_far_1e-03": tar.get("1e-03", ""),
        "tar_at_far_1e-04": tar.get("1e-04", ""),
        "best_threshold": payload.get("best_threshold", ""),
        "best_threshold_mean": payload.get("best_threshold_mean", ""),
        "best_threshold_std": payload.get("best_threshold_std", ""),
        "embed_seconds": payload.get("embed_seconds", ""),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=VERIFICATION_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_verification_summary(
    directory: str | Path,
    payloads: list[dict[str, object]],
) -> tuple[Path, Path]:
    """Grava ``summary.csv`` e ``summary.json`` a partir dos relatórios por base."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    ordered = _order_payloads(
        {_benchmark_slug(str(payload.get("benchmark") or "")): payload for payload in payloads}
    )
    rows = [_row_from_payload(payload) for payload in ordered]
    csv_path = _write_csv(folder / "summary.csv", rows)
    json_path = folder / "summary.json"
    json_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    return csv_path, json_path


def save_verification_report(
    report: VerificationReport,
    output_dir: str | Path,
    *,
    save_roc: bool = False,
) -> dict[str, str]:
    """Grava JSON e CSV de um benchmark em ``<output_dir>/<modelo>/``.

    Uma nova rodada do mesmo modelo e da mesma base sobrescreve esses
    arquivos. ROC só com ``save_roc``.
    """
    directory = verification_results_dir(output_dir, report.model)
    directory.mkdir(parents=True, exist_ok=True)
    slug = _benchmark_slug(report.benchmark)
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
    """Remonta o resumo a partir dos JSON por base já gravados na pasta do modelo.

    A execução atual entra no resumo mesmo que o JSON dela ainda não tenha
    sido gravado. Bases de uma rodada anterior permanecem: um verify só do
    LFW não apaga CFP-FP, AgeDB-30, CALFW nem CPLFW.
    """
    if not reports:
        raise ValueError("Nenhum relatório para o resumo.")
    models = {report.model for report in reports}
    if len(models) != 1:
        raise ValueError(
            "O resumo mistura modelos diferentes: " + ", ".join(sorted(models)) + "."
        )
    directory = verification_results_dir(output_dir, reports[0].model)
    stored = {
        _benchmark_slug(str(payload.get("benchmark") or "")): payload
        for payload in load_saved_benchmark_payloads(directory)
    }
    for report in reports:
        stored[_benchmark_slug(report.benchmark)] = report.to_dict()
    return write_verification_summary(directory, list(stored.values()))
