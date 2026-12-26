"""Figuras comparativas da verificação 1:1 (NBR 6022:2018 / Facens RICT).

Lê ``results/verification/<modelo>/*.json`` e ``*_roc.json`` de cada pasta
de modelo e gera gráficos em PNG 300 DPI, sem título geral (o número e
o título da figura ficam no texto do artigo). Rótulos de subpainel
(nomes dos benchmarks) são mantidos.

Rodadas em CPU e GPU ficam separadas: por padrão a saída vai para
``results/figures/cpu/`` ou ``results/figures/gpu/`` conforme o provider
efetivo registrado nos JSON, e os resumos CSV/MD declaram o dispositivo.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.data.verification import VERIFICATION_BENCHMARKS
from src.verification import _benchmark_slug, load_saved_benchmark_payloads

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = Path("results/verification")
DEFAULT_OUTPUT_DIR = Path("results/figures")
DEFAULT_DPI = 300
ROC_FPR_MIN = 1e-4
ROC_FPR_MAX = 1.0

PREFERRED_MODEL_ORDER = ("arcface", "auraface", "adaface")

# Paleta Okabe–Ito: contraste alto e distinguível com daltonismo.
MODEL_COLORS: dict[str, str] = {
    "arcface": "#0072B2",
    "auraface": "#E69F00",
    "adaface": "#009E73",
}
FALLBACK_COLORS = (
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
    "#882255",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "arcface": "ArcFace",
    "auraface": "AuraFace",
    "adaface": "AdaFace",
}

BENCHMARK_DISPLAY_NAMES: dict[str, str] = {
    "lfw": "LFW",
    "cfp_fp": "CFP-FP",
    "agedb_30": "AgeDB-30",
    "calfw": "CALFW",
    "cplfw": "CPLFW",
}

SUMMARY_CSV_FIELDS = [
    "device",
    "model",
    "benchmark",
    "accuracy_mean",
    "accuracy_std",
    "accuracy_percent",
    "accuracy_std_percent",
    "auc",
    "eer",
    "eer_percent",
    "tar_at_far_1e-03",
    "tar_at_far_1e-04",
    "tar_at_far_1e-03_percent",
    "tar_at_far_1e-04_percent",
]

CORE_FIGURES = (
    "accuracy_by_benchmark.png",
    "roc_comparison.png",
    "tar_at_far_comparison.png",
    "eer_comparison.png",
)

EFFICIENCY_SKIP_MESSAGE = (
    "Arquivo de eficiência não informado (--efficiency-file). "
    "quality_vs_efficiency.png não será gerado: tempos de parede da "
    "verificação em CPU não são métrica oficial de eficiência."
)


@dataclass(frozen=True)
class RocCurve:
    fpr: np.ndarray
    tpr: np.ndarray
    auc: float


@dataclass(frozen=True)
class BenchmarkMetrics:
    model: str
    benchmark: str
    accuracy_mean: float
    accuracy_std: float
    auc: float
    eer: float
    tar_at_far_1e3: float
    tar_at_far_1e4: float
    roc: RocCurve | None
    device: str = ""


@dataclass(frozen=True)
class EfficiencyRecord:
    model: str
    latency_ms: float | None
    throughput: float | None
    accuracy_percent: float | None


def display_model_name(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def display_benchmark_name(benchmark: str) -> str:
    return BENCHMARK_DISPLAY_NAMES.get(benchmark, benchmark)


def normalize_device_label(label: str) -> str:
    """Normaliza o rótulo de dispositivo usado na saída (CPU/GPU)."""
    cleaned = str(label).strip().lower()
    if cleaned == "gpu" or cleaned.startswith("cuda"):
        return "GPU"
    if cleaned == "cpu" or cleaned.startswith("cpu"):
        return "CPU"
    return str(label).strip() or "CPU"


def infer_device_label(data: dict[str, dict[str, BenchmarkMetrics]]) -> str:
    """Infere CPU/GPU a partir do provider efetivo gravado nos JSON.

    Sem campo ``device`` (fixtures e rodadas antigas) assume CPU, mantendo
    compatibilidade com os testes e com os resultados já publicados.
    """
    devices = {
        record.device.strip().lower()
        for per_benchmark in data.values()
        for record in per_benchmark.values()
        if record.device
    }
    if not devices:
        return "CPU"
    if all("cuda" in device for device in devices):
        return "GPU"
    if any("cuda" in device for device in devices):
        return "MISTO"
    return "CPU"


def device_providers(data: dict[str, dict[str, BenchmarkMetrics]]) -> list[str]:
    """Providers efetivos distintos registrados nos JSON da comparação."""
    return sorted(
        {
            record.device.strip()
            for per_benchmark in data.values()
            for record in per_benchmark.values()
            if record.device
        }
    )


def model_color(model: str, index: int = 0) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def order_models(models: Iterable[str]) -> list[str]:
    unique = []
    seen: set[str] = set()
    for name in models:
        cleaned = str(name).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique.append(cleaned)
    preferred = [name for name in PREFERRED_MODEL_ORDER if name in seen]
    extra = sorted(name for name in unique if name not in PREFERRED_MODEL_ORDER)
    return preferred + extra


def order_benchmarks(benchmarks: Iterable[str]) -> list[str]:
    unique = []
    seen: set[str] = set()
    for name in benchmarks:
        cleaned = str(name).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique.append(cleaned)
    known = [name for name in VERIFICATION_BENCHMARKS if name in seen]
    extra = sorted(name for name in unique if name not in VERIFICATION_BENCHMARKS)
    return known + extra


def discover_models(results_dir: str | Path) -> list[str]:
    """Pastas de modelo com pelo menos um JSON de benchmark."""
    folder = Path(results_dir)
    if not folder.is_dir():
        return []
    found: list[str] = []
    for child in sorted(folder.iterdir()):
        if not child.is_dir():
            continue
        if _load_benchmark_payloads(child):
            found.append(child.name)
    return order_models(found)


def _as_float(value: object, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _tar_value(payload: dict[str, object], key: str, *, source: str) -> float:
    tar = payload.get("tar_at_far") or {}
    raw: object | None = None
    if isinstance(tar, dict) and key in tar:
        raw = tar[key]
    else:
        csv_key = f"tar_at_far_{key}"
        if csv_key in payload:
            raw = payload[csv_key]
    if raw is None or raw == "":
        raise ValueError(f"{source}: tar_at_far[{key}] ausente.")
    value = _as_float(raw)
    if not np.isfinite(value):
        raise ValueError(f"{source}: tar_at_far[{key}] inválido.")
    return value


def _load_benchmark_payloads(folder: Path) -> list[dict[str, object]]:
    try:
        return load_saved_benchmark_payloads(folder)
    except json.JSONDecodeError as error:
        for path in sorted(folder.glob("*.json")):
            if path.name == "summary.json" or path.name.endswith("_roc.json"):
                continue
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as inner:
                raise ValueError(f"JSON inválido em {path}: {inner}") from inner
        raise ValueError(f"JSON de benchmark inválido em {folder}: {error}") from error


def load_roc_curve(path: Path) -> RocCurve | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON inválido em {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path} não é uma curva ROC JSON.")
    fpr = np.asarray(payload.get("fpr") or [], dtype=float)
    tpr = np.asarray(payload.get("tpr") or [], dtype=float)
    if fpr.size == 0 or tpr.size == 0 or fpr.size != tpr.size:
        raise ValueError(f"ROC inválida em {path}: fpr/tpr vazios ou de tamanhos diferentes.")
    if not (np.isfinite(fpr).all() and np.isfinite(tpr).all()):
        raise ValueError(f"ROC com pontos não finitos em {path}.")
    return RocCurve(fpr=fpr, tpr=tpr, auc=_as_float(payload.get("auc")))


def load_model_metrics(
    model_dir: str | Path,
    *,
    model: str | None = None,
    benchmarks: Sequence[str] | None = None,
) -> list[BenchmarkMetrics]:
    folder = Path(model_dir)
    model_name = model or folder.name
    payloads = _load_benchmark_payloads(folder)
    wanted = set(benchmarks) if benchmarks is not None else None
    records: list[BenchmarkMetrics] = []
    for payload in payloads:
        benchmark = _benchmark_slug(str(payload.get("benchmark") or ""))
        if not benchmark:
            continue
        if wanted is not None and benchmark not in wanted:
            continue
        source = f"{folder / (benchmark + '.json')}"
        roc = load_roc_curve(folder / f"{benchmark}_roc.json")
        if roc is None:
            logger.info(
                "ROC ausente para %s/%s; o painel correspondente omite a curva.",
                model_name,
                benchmark,
            )
        accuracy_std = (
            _as_float(payload.get("accuracy_std"))
            if "accuracy_std" in payload
            else float("nan")
        )
        records.append(
            BenchmarkMetrics(
                model=str(payload.get("model") or model_name),
                benchmark=benchmark,
                accuracy_mean=_as_float(payload.get("accuracy_mean")),
                accuracy_std=accuracy_std,
                auc=_as_float(payload.get("auc")),
                eer=_as_float(payload.get("eer")),
                tar_at_far_1e3=_tar_value(payload, "1e-03", source=source),
                tar_at_far_1e4=_tar_value(payload, "1e-04", source=source),
                roc=roc,
                device=str(payload.get("device") or ""),
            )
        )
    return records


def load_comparison_data(
    results_dir: str | Path,
    *,
    models: Sequence[str] | None = None,
    benchmarks: Sequence[str] | None = None,
) -> tuple[list[str], list[str], dict[str, dict[str, BenchmarkMetrics]]]:
    folder = Path(results_dir)
    discovered = discover_models(folder)
    if models:
        requested = [str(name).strip() for name in models if str(name).strip()]
        missing = [name for name in requested if name not in discovered]
        if missing:
            raise ValueError(
                "Modelos sem resultados em "
                f"{folder}: " + ", ".join(missing) + "."
            )
        selected_models = order_models(requested)
    else:
        selected_models = discovered
    if not selected_models:
        raise ValueError(
            f"Nenhum resultado de verificação encontrado em {folder}. "
            "Rode python -m src.main verify --model <modelo> --roc."
        )

    data: dict[str, dict[str, BenchmarkMetrics]] = {}
    present_benchmarks: set[str] = set()
    for model in selected_models:
        records = load_model_metrics(
            folder / model,
            model=model,
            benchmarks=benchmarks,
        )
        data[model] = {record.benchmark: record for record in records}
        present_benchmarks.update(data[model])

    if benchmarks:
        selected_benchmarks = order_benchmarks(benchmarks)
        missing_benchmarks = [
            name for name in selected_benchmarks if name not in present_benchmarks
        ]
        if missing_benchmarks:
            raise ValueError(
                "Benchmarks sem resultados: " + ", ".join(missing_benchmarks) + "."
            )
    else:
        selected_benchmarks = order_benchmarks(present_benchmarks)

    if not selected_benchmarks:
        raise ValueError("Nenhum benchmark disponível para comparação.")
    return selected_models, selected_benchmarks, data


def _apply_article_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#d0d0d0",
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#cccccc",
            "font.family": "DejaVu Sans",
            "text.color": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
        }
    )


def _save_figure(figure: Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _focused_ylim(
    values: Sequence[float],
    *,
    floor: float | None = 0.0,
    ceiling: float | None = 100.0,
    pad_ratio: float = 0.18,
    min_span: float = 4.0,
    headroom: float = 1.6,
) -> tuple[float, float]:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        low, high = 0.0, 100.0
    else:
        low = min(finite)
        high = max(finite)
        span = high - low
        if span < min_span:
            mid = 0.5 * (low + high)
            low = mid - 0.5 * min_span
            high = mid + 0.5 * min_span
            span = min_span
        pad = max(0.6, pad_ratio * span)
        low -= pad
        high += pad + headroom
    if floor is not None:
        low = max(floor, low)
    if ceiling is not None:
        high = min(ceiling + headroom, high)
        if high <= low:
            high = low + min_span
    return low, high


def _metric_matrix(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    getter,
) -> np.ndarray:
    matrix = np.full((len(models), len(benchmarks)), np.nan, dtype=float)
    for row, model in enumerate(models):
        for col, benchmark in enumerate(benchmarks):
            record = data.get(model, {}).get(benchmark)
            if record is None:
                continue
            matrix[row, col] = float(getter(record))
    return matrix


def _grouped_bars(
    axis: Axes,
    models: Sequence[str],
    benchmarks: Sequence[str],
    values: np.ndarray,
    *,
    errors: np.ndarray | None = None,
    ylabel: str,
    value_format: str = "{:.2f}",
    ylim: tuple[float, float] | None = None,
) -> None:
    n_models = max(len(models), 1)
    width = min(0.8 / n_models, 0.36)
    x = np.arange(len(benchmarks), dtype=float)
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    for index, model in enumerate(models):
        heights = values[index]
        yerr = None if errors is None else errors[index]
        bars = axis.bar(
            x + offsets[index],
            np.nan_to_num(heights, nan=0.0),
            width=width * 0.92,
            color=model_color(model, index),
            edgecolor="#222222",
            linewidth=0.4,
            label=display_model_name(model),
            yerr=None if yerr is None else np.nan_to_num(yerr, nan=0.0),
            capsize=3,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
            zorder=3,
        )
        for bar, height, err in zip(
            bars,
            heights,
            yerr if yerr is not None else np.zeros_like(heights),
        ):
            if not np.isfinite(height):
                bar.set_height(0.0)
                bar.set_alpha(0.0)
                continue
            label_y = height + (0.0 if not np.isfinite(err) else float(err))
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y + 0.15,
                value_format.format(height),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#222222",
                zorder=4,
            )

    axis.set_xticks(x)
    axis.set_xticklabels([display_benchmark_name(name) for name in benchmarks])
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Benchmark")
    if ylim is not None:
        axis.set_ylim(*ylim)
        if ylim[0] > 0.0:
            axis.text(
                0.0,
                -0.16,
                f"Eixo cortado: origem em {ylim[0]:.1f}%",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#444444",
            )
    axis.legend(loc="best")
    axis.grid(True, axis="y")
    axis.grid(False, axis="x")


def plot_accuracy_by_benchmark(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    means = 100.0 * _metric_matrix(
        models, benchmarks, data, lambda record: record.accuracy_mean
    )
    stds = 100.0 * _metric_matrix(
        models, benchmarks, data, lambda record: record.accuracy_std
    )
    finite_stds = np.where(np.isfinite(stds), stds, 0.0)
    lows = (means - finite_stds).ravel()
    highs = (means + finite_stds).ravel()
    ylim = _focused_ylim(np.concatenate([lows, highs]), floor=0.0, ceiling=100.0)

    figure, axis = plt.subplots(figsize=(8.6, 4.8))
    _grouped_bars(
        axis,
        models,
        benchmarks,
        means,
        errors=np.where(np.isfinite(stds), stds, 0.0),
        ylabel="Acurácia (%)",
        ylim=ylim,
    )
    figure.tight_layout()
    return _save_figure(figure, Path(output_path), dpi)


def _roc_for_log(fpr: np.ndarray, tpr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recorta a ROC em FAR >= 1e-4, sem deslocar pontos de FAR=0.

    Mantém o maior TAR em cada FPR e a envoltória monotônica, para o
    gráfico em escala log não inventar um salto vertical no limite do eixo.
    """
    fpr_arr = np.asarray(fpr, dtype=float)
    tpr_arr = np.asarray(tpr, dtype=float)
    mask = (
        np.isfinite(fpr_arr)
        & np.isfinite(tpr_arr)
        & (fpr_arr >= ROC_FPR_MIN)
        & (fpr_arr <= ROC_FPR_MAX)
    )
    fpr_arr = fpr_arr[mask]
    tpr_arr = tpr_arr[mask]
    if fpr_arr.size == 0:
        return fpr_arr, tpr_arr
    order = np.argsort(fpr_arr, kind="mergesort")
    fpr_arr = fpr_arr[order]
    tpr_arr = tpr_arr[order]
    unique_fpr: list[float] = []
    unique_tpr: list[float] = []
    index = 0
    while index < fpr_arr.size:
        stop = index
        best = float(tpr_arr[index])
        while stop + 1 < fpr_arr.size and fpr_arr[stop + 1] == fpr_arr[index]:
            stop += 1
            best = max(best, float(tpr_arr[stop]))
        unique_fpr.append(float(fpr_arr[index]))
        unique_tpr.append(best)
        index = stop + 1
    envelope = np.maximum.accumulate(np.asarray(unique_tpr, dtype=float))
    return np.asarray(unique_fpr, dtype=float), envelope


def _roc_grid_shape(n_benchmarks: int) -> tuple[int, int]:
    n_panels = max(n_benchmarks, 0) + 1
    cols = 3 if n_panels >= 3 else max(n_panels, 1)
    rows = int(np.ceil(n_panels / cols))
    return rows, cols


def plot_roc_comparison(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    rows, cols = _roc_grid_shape(len(benchmarks))
    figure, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.7 * rows))
    flat_axes = list(np.atleast_1d(axes).ravel())
    legend_handles = []
    legend_labels = []

    for index, benchmark in enumerate(benchmarks):
        axis = flat_axes[index]
        for model_index, model in enumerate(models):
            record = data.get(model, {}).get(benchmark)
            if record is None or record.roc is None:
                continue
            fpr, tpr = _roc_for_log(record.roc.fpr, record.roc.tpr)
            if fpr.size == 0:
                logger.warning(
                    "ROC de %s/%s sem pontos com FAR >= 1e-4; curva omitida.",
                    model,
                    benchmark,
                )
                continue
            auc = record.roc.auc if np.isfinite(record.roc.auc) else record.auc
            (line,) = axis.plot(
                fpr,
                tpr,
                color=model_color(model, model_index),
                linewidth=1.8,
                label=f"{display_model_name(model)} (AUC global={auc:.4f})",
            )
            if not legend_handles or display_model_name(model) not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(display_model_name(model))
        axis.set_xscale("log")
        axis.set_xlim(ROC_FPR_MIN, ROC_FPR_MAX)
        axis.set_ylim(0.0, 1.02)
        axis.set_xlabel("FAR")
        axis.set_ylabel("TAR")
        axis.set_title(display_benchmark_name(benchmark), fontsize=11)
        handles, _labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(loc="lower right", fontsize=8)
        axis.grid(True, which="both")

    summary_index = len(benchmarks)
    for unused in range(summary_index + 1, len(flat_axes)):
        flat_axes[unused].axis("off")

    summary_axis = flat_axes[summary_index]
    summary_axis.axis("off")
    if legend_handles:
        summary_axis.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            frameon=True,
        )
    lines = ["AUC média (não ponderada)"]
    for model in models:
        aucs = [
            data[model][benchmark].auc
            for benchmark in benchmarks
            if benchmark in data.get(model, {})
            and np.isfinite(data[model][benchmark].auc)
        ]
        mean_auc = float(np.mean(aucs)) if aucs else float("nan")
        lines.append(f"{display_model_name(model)}: {mean_auc:.4f}")
    summary_axis.text(
        0.5,
        0.42,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=10,
        transform=summary_axis.transAxes,
        family="DejaVu Sans",
    )
    figure.tight_layout()
    return _save_figure(figure, Path(output_path), dpi)


def plot_tar_at_far_comparison(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    tar_1e3 = 100.0 * _metric_matrix(
        models, benchmarks, data, lambda record: record.tar_at_far_1e3
    )
    tar_1e4 = 100.0 * _metric_matrix(
        models, benchmarks, data, lambda record: record.tar_at_far_1e4
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), sharey=False)
    panels = (
        (axes[0], tar_1e3, "TAR@FAR=10⁻³ (%)"),
        (axes[1], tar_1e4, "TAR@FAR=10⁻⁴ (%)"),
    )
    for axis, values, ylabel in panels:
        ylim = _focused_ylim(values.ravel(), floor=0.0, ceiling=100.0, min_span=8.0)
        _grouped_bars(
            axis,
            models,
            benchmarks,
            values,
            ylabel=ylabel,
            ylim=ylim,
        )
        axis.set_title(ylabel.replace(" (%)", ""), fontsize=11)
    figure.tight_layout()
    return _save_figure(figure, Path(output_path), dpi)


def plot_eer_comparison(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    eers = 100.0 * _metric_matrix(models, benchmarks, data, lambda record: record.eer)
    ymax = float(np.nanmax(eers)) if np.isfinite(eers).any() else 10.0
    ylim = (0.0, max(1.0, ymax * 1.28 + 0.4))
    figure, axis = plt.subplots(figsize=(8.6, 4.8))
    _grouped_bars(
        axis,
        models,
        benchmarks,
        eers,
        ylabel="EER (%)",
        ylim=ylim,
    )
    figure.tight_layout()
    return _save_figure(figure, Path(output_path), dpi)


def _normalize_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _efficiency_from_mapping(row: dict[str, object]) -> EfficiencyRecord:
    normalized = {_normalize_key(str(key)): value for key, value in row.items()}
    model = str(
        row.get("model")
        or row.get("modelo")
        or normalized.get("model")
        or normalized.get("modelo")
        or ""
    ).strip()
    if not model:
        raise ValueError("Cada linha de eficiência precisa do campo model.")

    def pick(*keys: str) -> float | None:
        for key in keys:
            if key in normalized and normalized[key] not in (None, ""):
                return _as_float(normalized[key])
        return None

    latency = pick("latencyms", "latency", "meanlatencyms", "latencia", "latenciams")
    throughput = pick(
        "throughput",
        "throughputfps",
        "imagespersecond",
        "fps",
        "vazao",
        "imagensporsegundo",
    )
    accuracy = pick("accuracypercent", "accuracy", "acuracia", "qualidade")
    if latency is None and throughput is None:
        raise ValueError(
            f"Eficiência de {model} precisa de latency_ms ou throughput."
        )
    return EfficiencyRecord(
        model=model,
        latency_ms=latency,
        throughput=throughput,
        accuracy_percent=accuracy,
    )


def load_efficiency_file(path: str | Path) -> list[EfficiencyRecord]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Arquivo de eficiência não encontrado: {file_path}")
    suffix = file_path.suffix.lower()
    rows: list[dict[str, object]]
    if suffix == ".json":
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"JSON inválido em {file_path}: {error}") from error
        if isinstance(payload, dict) and "models" in payload:
            payload = payload["models"]
        if isinstance(payload, dict):
            rows = []
            for model, values in payload.items():
                if not isinstance(values, dict):
                    raise ValueError("JSON de eficiência inválido.")
                item = dict(values)
                item.setdefault("model", model)
                rows.append(item)
        elif isinstance(payload, list):
            rows = []
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError("JSON de eficiência inválido.")
                rows.append(item)
        else:
            raise ValueError("JSON de eficiência deve ser lista ou objeto.")
    elif suffix == ".csv":
        with file_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Arquivo de eficiência deve ser CSV ou JSON.")
    if not rows:
        raise ValueError("Arquivo de eficiência está vazio.")
    return [_efficiency_from_mapping(row) for row in rows]


def _mean_accuracy_percent(
    model: str,
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
) -> float:
    values = [
        100.0 * data[model][benchmark].accuracy_mean
        for benchmark in benchmarks
        if model in data and benchmark in data[model]
    ]
    if not values:
        return float("nan")
    return float(np.mean(values))


def plot_quality_vs_efficiency(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    efficiency: Sequence[EfficiencyRecord],
    output_path: str | Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> Path:
    by_model = {record.model: record for record in efficiency}
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    plotted = 0
    use_throughput = all(
        by_model[model].throughput is not None
        for model in models
        if model in by_model
    ) and any(model in by_model for model in models)

    for index, model in enumerate(models):
        record = by_model.get(model)
        if record is None:
            logger.warning("Sem eficiência para %s; ponto omitido.", model)
            continue
        quality = record.accuracy_percent
        if quality is None or not np.isfinite(quality):
            quality = _mean_accuracy_percent(model, benchmarks, data)
        x_value = record.throughput if use_throughput else record.latency_ms
        if x_value is None or not np.isfinite(x_value) or not np.isfinite(quality):
            logger.warning("Eficiência incompleta para %s; ponto omitido.", model)
            continue
        axis.scatter(
            [x_value],
            [quality],
            s=70,
            color=model_color(model, index),
            edgecolors="#222222",
            linewidths=0.5,
            label=display_model_name(model),
            zorder=3,
        )
        axis.annotate(
            display_model_name(model),
            (x_value, quality),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )
        plotted += 1

    if plotted == 0:
        plt.close(figure)
        raise ValueError(
            "Nenhum ponto de qualidade × eficiência pôde ser desenhado. "
            "Confira se --efficiency-file usa os mesmos nomes de modelo."
        )

    axis.set_xlabel(
        "Vazão (imagens/s)" if use_throughput else "Latência média (ms)"
    )
    axis.set_ylabel("Acurácia média (%)\n(média simples dos benchmarks)")
    axis.legend(loc="best")
    figure.tight_layout()
    return _save_figure(figure, Path(output_path), dpi)


def _format_pt(value: float, digits: int = 2) -> str:
    if not np.isfinite(value):
        return "—"
    text = f"{value:.{digits}f}"
    return text.replace(".", ",")


def write_comparison_summary_csv(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    device_label: str | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = normalize_device_label(device_label) if device_label else infer_device_label(data)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        for model in models:
            for benchmark in benchmarks:
                record = data.get(model, {}).get(benchmark)
                if record is None:
                    continue
                writer.writerow(
                    {
                        "device": label,
                        "model": model,
                        "benchmark": benchmark,
                        "accuracy_mean": record.accuracy_mean,
                        "accuracy_std": record.accuracy_std,
                        "accuracy_percent": 100.0 * record.accuracy_mean,
                        "accuracy_std_percent": 100.0 * record.accuracy_std,
                        "auc": record.auc,
                        "eer": record.eer,
                        "eer_percent": 100.0 * record.eer,
                        "tar_at_far_1e-03": record.tar_at_far_1e3,
                        "tar_at_far_1e-04": record.tar_at_far_1e4,
                        "tar_at_far_1e-03_percent": 100.0 * record.tar_at_far_1e3,
                        "tar_at_far_1e-04_percent": 100.0 * record.tar_at_far_1e4,
                    }
                )
    return path


def write_comparison_summary_md(
    models: Sequence[str],
    benchmarks: Sequence[str],
    data: dict[str, dict[str, BenchmarkMetrics]],
    output_path: str | Path,
    *,
    device_label: str | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = normalize_device_label(device_label) if device_label else infer_device_label(data)
    providers = device_providers(data)
    provider_line = f" ({', '.join(providers)})" if providers else ""
    lines = [
        f"**Dispositivo:** {label}{provider_line}",
        "",
        "| Modelo | Benchmark | Acurácia (%) | AUC | EER (%) | TAR@FAR 1e-3 (%) | TAR@FAR 1e-4 (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        for benchmark in benchmarks:
            record = data.get(model, {}).get(benchmark)
            if record is None:
                continue
            std_text = (
                _format_pt(100.0 * record.accuracy_std)
                if np.isfinite(record.accuracy_std)
                else "—"
            )
            accuracy = f"{_format_pt(100.0 * record.accuracy_mean)} ± {std_text}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        display_model_name(model),
                        display_benchmark_name(benchmark),
                        accuracy,
                        _format_pt(record.auc, 4),
                        _format_pt(100.0 * record.eer),
                        _format_pt(100.0 * record.tar_at_far_1e3),
                        _format_pt(100.0 * record.tar_at_far_1e4),
                    ]
                )
                + " |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_comparison_charts(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    output_dir: str | Path | None = None,
    *,
    models: Sequence[str] | None = None,
    benchmarks: Sequence[str] | None = None,
    efficiency_file: str | Path | None = None,
    dpi: int = DEFAULT_DPI,
    device_label: str | None = None,
) -> dict[str, object]:
    if dpi < 72:
        raise ValueError("dpi deve ser >= 72.")
    _apply_article_style()
    selected_models, selected_benchmarks, data = load_comparison_data(
        results_dir,
        models=models,
        benchmarks=benchmarks,
    )
    label = (
        normalize_device_label(device_label)
        if device_label
        else infer_device_label(data)
    )
    output = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR / label.lower()
    output.mkdir(parents=True, exist_ok=True)

    files = {
        "accuracy_by_benchmark": str(
            plot_accuracy_by_benchmark(
                selected_models,
                selected_benchmarks,
                data,
                output / "accuracy_by_benchmark.png",
                dpi=dpi,
            )
        ),
        "roc_comparison": str(
            plot_roc_comparison(
                selected_models,
                selected_benchmarks,
                data,
                output / "roc_comparison.png",
                dpi=dpi,
            )
        ),
        "tar_at_far_comparison": str(
            plot_tar_at_far_comparison(
                selected_models,
                selected_benchmarks,
                data,
                output / "tar_at_far_comparison.png",
                dpi=dpi,
            )
        ),
        "eer_comparison": str(
            plot_eer_comparison(
                selected_models,
                selected_benchmarks,
                data,
                output / "eer_comparison.png",
                dpi=dpi,
            )
        ),
        "comparison_summary_csv": str(
            write_comparison_summary_csv(
                selected_models,
                selected_benchmarks,
                data,
                output / "comparison_summary.csv",
                device_label=label,
            )
        ),
        "comparison_summary_md": str(
            write_comparison_summary_md(
                selected_models,
                selected_benchmarks,
                data,
                output / "comparison_summary.md",
                device_label=label,
            )
        ),
    }

    efficiency_png = output / "quality_vs_efficiency.png"
    if efficiency_file:
        efficiency = load_efficiency_file(efficiency_file)
        files["quality_vs_efficiency"] = str(
            plot_quality_vs_efficiency(
                selected_models,
                selected_benchmarks,
                data,
                efficiency,
                efficiency_png,
                dpi=dpi,
            )
        )
    else:
        logger.info(EFFICIENCY_SKIP_MESSAGE)
        print(EFFICIENCY_SKIP_MESSAGE)
        if efficiency_png.exists():
            efficiency_png.unlink()

    return {
        "models": selected_models,
        "benchmarks": selected_benchmarks,
        "device_label": label,
        "output_dir": str(output),
        "dpi": dpi,
        "files": files,
    }
