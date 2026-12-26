"""Figuras comparativas da verificação 1:1 com fixtures sintéticas."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from src.main import parse_args, run
from src.plots_comparison import (
    CORE_FIGURES,
    _roc_for_log,
    discover_models,
    generate_comparison_charts,
    infer_device_label,
    load_comparison_data,
    normalize_device_label,
    order_models,
)


BENCHMARKS = ("lfw", "cfp_fp", "agedb_30", "calfw", "cplfw")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_benchmark(
    model_dir: Path,
    *,
    model: str,
    benchmark: str,
    accuracy: float,
    std: float = 0.01,
    auc: float = 0.99,
    eer: float = 0.02,
    tar_1e3: float = 0.95,
    tar_1e4: float = 0.90,
    with_roc: bool = True,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        model_dir / f"{benchmark}.json",
        {
            "benchmark": benchmark,
            "model": model,
            "accuracy_mean": accuracy,
            "accuracy_std": std,
            "auc": auc,
            "eer": eer,
            "tar_at_far": {
                "1e-02": min(1.0, tar_1e3 + 0.02),
                "1e-03": tar_1e3,
                "1e-04": tar_1e4,
            },
        },
    )
    if not with_roc:
        return
    _write_json(
        model_dir / f"{benchmark}_roc.json",
        {
            "benchmark": benchmark,
            "auc": auc,
            "fpr": [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0],
            "tpr": [0.0, tar_1e4, tar_1e3, min(1.0, tar_1e3 + 0.02), 0.99, 1.0],
            "thresholds": [None, 0.4, 0.3, 0.2, 0.1, 0.0],
        },
    )


def _write_model(
    results_dir: Path,
    model: str,
    *,
    accuracy: float,
    with_roc: bool = True,
    benchmarks: tuple[str, ...] = BENCHMARKS,
) -> Path:
    model_dir = results_dir / model
    for offset, benchmark in enumerate(benchmarks):
        _write_benchmark(
            model_dir,
            model=model,
            benchmark=benchmark,
            accuracy=accuracy - 0.01 * offset,
            auc=0.99 - 0.01 * offset,
            eer=0.02 + 0.01 * offset,
            tar_1e3=0.96 - 0.02 * offset,
            tar_1e4=0.90 - 0.03 * offset,
            with_roc=with_roc,
        )
    return model_dir


def _assert_core_outputs(output_dir: Path) -> None:
    for name in CORE_FIGURES:
        path = output_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 0
    csv_text = (output_dir / "comparison_summary.csv").read_text(encoding="utf-8")
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "accuracy_percent" in csv_text
    assert "Acurácia (%)" in md_text
    assert "TAR@FAR 1e-3 (%)" in md_text


def test_order_models_prefers_known_then_alphabetical() -> None:
    assert order_models(["zeta", "auraface", "arcface", "beta", "adaface"]) == [
        "arcface",
        "auraface",
        "adaface",
        "beta",
        "zeta",
    ]


def test_discover_models_and_ordering(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    _write_model(results_dir, "zeta", accuracy=0.91)
    _write_model(results_dir, "auraface", accuracy=0.94)
    _write_model(results_dir, "arcface", accuracy=0.97)
    (results_dir / "notes").mkdir()
    (results_dir / "notes" / "readme.txt").write_text("ignore", encoding="utf-8")

    assert discover_models(results_dir) == ["arcface", "auraface", "zeta"]
    models, benchmarks, data = load_comparison_data(results_dir)
    assert models == ["arcface", "auraface", "zeta"]
    assert benchmarks == list(BENCHMARKS)
    assert data["arcface"]["lfw"].accuracy_mean == pytest.approx(0.97)


def test_generates_core_figures_and_summaries(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    _write_model(results_dir, "auraface", accuracy=0.95)

    payload = generate_comparison_charts(
        results_dir,
        output_dir,
        dpi=80,
    )
    assert payload["models"] == ["arcface", "auraface"]
    _assert_core_outputs(output_dir)
    assert not (output_dir / "quality_vs_efficiency.png").exists()
    csv_text = (output_dir / "comparison_summary.csv").read_text(encoding="utf-8")
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "arcface" in csv_text and "auraface" in csv_text
    assert "ArcFace" in md_text and "AuraFace" in md_text
    assert "LFW" in md_text and "CPLFW" in md_text


def test_single_model_and_missing_roc(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.97, with_roc=False)

    payload = generate_comparison_charts(results_dir, output_dir, dpi=80)
    assert payload["models"] == ["arcface"]
    _assert_core_outputs(output_dir)
    captured = capsys.readouterr()
    assert "quality_vs_efficiency.png não será gerado" in captured.out
    assert "CPU" in captured.out


def test_quality_vs_efficiency_when_file_is_provided(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    _write_model(results_dir, "auraface", accuracy=0.95)
    efficiency = tmp_path / "efficiency.csv"
    efficiency.write_text(
        "model,latency_ms,throughput\narcface,12.5,80\nauraface,9.0,110\n",
        encoding="utf-8",
    )

    payload = generate_comparison_charts(
        results_dir,
        output_dir,
        efficiency_file=efficiency,
        dpi=80,
    )
    figure = output_dir / "quality_vs_efficiency.png"
    assert figure.is_file()
    assert payload["files"]["quality_vs_efficiency"] == str(figure)


def test_quality_vs_efficiency_from_json(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    efficiency = tmp_path / "efficiency.json"
    efficiency.write_text(
        json.dumps({"arcface": {"latency_ms": 11.0, "throughput_fps": 90.0}}),
        encoding="utf-8",
    )
    generate_comparison_charts(
        results_dir,
        output_dir,
        efficiency_file=efficiency,
        dpi=80,
    )
    assert (output_dir / "quality_vs_efficiency.png").is_file()


def test_cli_plot_comparison(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    _write_model(results_dir, "auraface", accuracy=0.94)

    args = parse_args(
        [
            "plot-comparison",
            "--results-dir",
            str(results_dir),
            "--output-dir",
            str(output_dir),
            "--models",
            "auraface",
            "arcface",
            "--benchmarks",
            "lfw",
            "cplfw",
            "--dpi",
            "80",
        ]
    )
    assert args.command == "plot-comparison"
    assert args.dpi == 80

    payload = run(
        [
            "plot-comparison",
            "--results-dir",
            str(results_dir),
            "--output-dir",
            str(output_dir),
            "--models",
            "auraface",
            "arcface",
            "--benchmarks",
            "lfw",
            "cplfw",
            "--dpi",
            "80",
        ]
    )
    assert payload["models"] == ["arcface", "auraface"]
    assert payload["benchmarks"] == ["lfw", "cplfw"]
    _assert_core_outputs(output_dir)
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "CFP-FP" not in md_text
    assert "LFW" in md_text and "CPLFW" in md_text


def test_missing_results_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Nenhum resultado"):
        generate_comparison_charts(tmp_path / "missing", tmp_path / "out", dpi=80)


def test_roc_log_filter_does_not_shift_zero_fpr() -> None:
    fpr = [0.0, 0.0, 5e-5, 1e-4, 1e-3, 1.0]
    tpr = [0.0, 0.29, 0.30, 0.49, 0.70, 1.0]
    plotted_fpr, plotted_tpr = _roc_for_log(fpr, tpr)
    assert plotted_fpr.min() >= 1e-4
    assert 0.0 not in set(plotted_fpr.tolist())
    assert plotted_tpr[0] == pytest.approx(0.49)


def test_dpi_300_png_properties_and_summary_metrics(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    _write_model(results_dir, "auraface", accuracy=0.95)
    generate_comparison_charts(results_dir, output_dir, dpi=300)

    for name in CORE_FIGURES:
        image = Image.open(output_dir / name)
        dpi = image.info.get("dpi")
        assert dpi is not None
        assert dpi[0] == pytest.approx(300, abs=1)
        rgb = image.convert("RGB")
        assert rgb.getpixel((0, 0)) == (255, 255, 255)

    models, benchmarks, data = load_comparison_data(results_dir)
    with (output_dir / "comparison_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(models) * len(benchmarks)
    first = data["arcface"]["lfw"]
    csv_row = next(row for row in rows if row["model"] == "arcface" and row["benchmark"] == "lfw")
    assert float(csv_row["accuracy_mean"]) == pytest.approx(first.accuracy_mean)
    assert float(csv_row["auc"]) == pytest.approx(first.auc)
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "98,00 ± 1,00" in md_text


def test_invalid_cli_inputs_and_dpi(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)

    with pytest.raises(ValueError, match="Modelos sem resultados"):
        generate_comparison_charts(results_dir, output_dir, models=["adaface"], dpi=80)
    with pytest.raises(ValueError, match="Benchmarks sem resultados"):
        generate_comparison_charts(results_dir, output_dir, benchmarks=["ijbc"], dpi=80)
    with pytest.raises(ValueError, match="dpi deve ser >= 72"):
        generate_comparison_charts(results_dir, output_dir, dpi=60)
    with pytest.raises(ValueError, match="não encontrado"):
        generate_comparison_charts(
            results_dir,
            output_dir,
            efficiency_file=tmp_path / "missing.csv",
            dpi=80,
        )


def test_efficiency_png_removed_when_file_omitted(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)
    efficiency = tmp_path / "efficiency.csv"
    efficiency.write_text("model,latency_ms\narcface,12.5\n", encoding="utf-8")
    generate_comparison_charts(
        results_dir, output_dir, efficiency_file=efficiency, dpi=80
    )
    assert (output_dir / "quality_vs_efficiency.png").is_file()
    generate_comparison_charts(results_dir, output_dir, dpi=80)
    assert not (output_dir / "quality_vs_efficiency.png").exists()


def test_corrupt_json_and_missing_tar_raise(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    model_dir = _write_model(results_dir, "arcface", accuracy=0.98)
    (model_dir / "lfw.json").write_text("{nao-json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON inválido"):
        generate_comparison_charts(results_dir, tmp_path / "figures", dpi=80)

    results_dir = tmp_path / "verification_roc"
    model_dir = _write_model(results_dir, "arcface", accuracy=0.98)
    (model_dir / "lfw_roc.json").write_text("{nao-json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON inválido"):
        generate_comparison_charts(results_dir, tmp_path / "figures_roc", dpi=80)

    results_dir = tmp_path / "verification_tar"
    model_dir = _write_model(results_dir, "arcface", accuracy=0.98)
    payload = json.loads((model_dir / "lfw.json").read_text(encoding="utf-8"))
    payload.pop("tar_at_far")
    (model_dir / "lfw.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="tar_at_far"):
        generate_comparison_charts(results_dir, tmp_path / "figures_tar", dpi=80)


def test_missing_accuracy_std_uses_dash_in_markdown(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    model_dir = _write_model(results_dir, "arcface", accuracy=0.98, benchmarks=("lfw",))
    payload = json.loads((model_dir / "lfw.json").read_text(encoding="utf-8"))
    payload.pop("accuracy_std")
    (model_dir / "lfw.json").write_text(json.dumps(payload), encoding="utf-8")
    generate_comparison_charts(results_dir, output_dir, dpi=80)
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "± —" in md_text
    assert "± 0,00" not in md_text


def test_roc_grid_includes_sixth_benchmark(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    benchmarks = BENCHMARKS + ("extra_set",)
    _write_model(results_dir, "arcface", accuracy=0.98, benchmarks=benchmarks)
    payload = generate_comparison_charts(results_dir, output_dir, dpi=80)
    assert payload["benchmarks"][-1] == "extra_set"
    assert (output_dir / "roc_comparison.png").is_file()
    md_text = (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert "extra_set" in md_text


def test_device_label_normalization_and_inference(tmp_path: Path) -> None:
    assert normalize_device_label("cpu") == "CPU"
    assert normalize_device_label("cuda") == "GPU"
    assert normalize_device_label("GPU") == "GPU"

    results_dir = tmp_path / "verification"
    _write_model(results_dir, "arcface", accuracy=0.98)
    _, _, data = load_comparison_data(results_dir)
    assert infer_device_label(data) == "CPU"

    for path in sorted(results_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["device"] = "cuda (CUDAExecutionProvider, CPUExecutionProvider)"
        _write_json(path, payload)
    _, _, data = load_comparison_data(results_dir)
    assert infer_device_label(data) == "GPU"


def test_default_output_separates_cpu_and_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "verification"
    _write_model(results_dir, "arcface", accuracy=0.98)

    cpu_payload = generate_comparison_charts(results_dir, dpi=80)
    assert cpu_payload["device_label"] == "CPU"
    assert Path(cpu_payload["output_dir"]) == Path("results/figures/cpu")
    _assert_core_outputs(tmp_path / "results/figures/cpu")
    assert "device" in (tmp_path / "results/figures/cpu/comparison_summary.csv").read_text(
        encoding="utf-8"
    ).splitlines()[0]
    assert "**Dispositivo:** CPU" in (
        tmp_path / "results/figures/cpu/comparison_summary.md"
    ).read_text(encoding="utf-8")

    for path in sorted(results_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["device"] = "cuda (CUDAExecutionProvider, CPUExecutionProvider)"
        _write_json(path, payload)
    gpu_payload = generate_comparison_charts(results_dir, dpi=80)
    assert gpu_payload["device_label"] == "GPU"
    assert Path(gpu_payload["output_dir"]) == Path("results/figures/gpu")
    _assert_core_outputs(tmp_path / "results/figures/gpu")
    assert "**Dispositivo:** GPU" in (
        tmp_path / "results/figures/gpu/comparison_summary.md"
    ).read_text(encoding="utf-8")
    assert (tmp_path / "results/figures/gpu/comparison_summary.csv").read_text(
        encoding="utf-8"
    ).splitlines()[1].startswith("GPU,")


def test_cli_device_label(tmp_path: Path) -> None:
    results_dir = tmp_path / "verification"
    output_dir = tmp_path / "figures"
    _write_model(results_dir, "arcface", accuracy=0.98)

    args = parse_args(
        ["plot-comparison", "--results-dir", str(results_dir), "--output-dir", str(output_dir), "--device-label", "gpu"]
    )
    assert args.device_label == "gpu"
    payload = run(
        [
            "plot-comparison",
            "--results-dir",
            str(results_dir),
            "--output-dir",
            str(output_dir),
            "--device-label",
            "gpu",
            "--dpi",
            "80",
        ]
    )
    assert payload["device_label"] == "GPU"
    assert "**Dispositivo:** GPU" in (output_dir / "comparison_summary.md").read_text(encoding="utf-8")
    assert (output_dir / "comparison_summary.csv").read_text(encoding="utf-8").splitlines()[1].startswith("GPU,")
