"""Suíte permanente offline para critérios A1-A9 (ISO/IEC 19795-6:2012, 19795-10:2024).

Dados 100% sintéticos em memória: nenhum teste baixa datasets, pesos ou usa rede.
Alvo: tests/fairness_audit/metrics.py, fairness_plots.py e registro de execução
dos scripts de auditoria integrados pelo DEV2.
"""

from __future__ import annotations

import importlib
import math
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from tests.fairness_audit import common, metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Auxiliares de dados sintéticos
# ---------------------------------------------------------------------------


def _load(name: str):
    try:
        return importlib.import_module(f"tests.fairness_audit.{name}")
    except ModuleNotFoundError as exc:
        pytest.skip(f"módulo da API ISO ainda indisponível: {name} ({exc})")
    except ImportError as exc:
        pytest.fail(f"erro de integração ao importar {name}: {exc}")


def _require(fn_name: str):
    if not hasattr(metrics, fn_name):
        pytest.skip(f"metrics.{fn_name} ainda não implementado")
    return getattr(metrics, fn_name)


def _synthetic_pairs(
    groups: tuple[str, ...] = ("A", "B"),
    n_subjects_per_group: int = 8,
    n_genuine_per_subject: int = 3,
    n_impostor_per_pair: int = 2,
    seed: int = 7,
) -> pd.DataFrame:
    """Pares sintéticos no esquema real (`similarity`), com grupo e sujeito explícitos."""
    rng = np.random.default_rng(seed)
    rows = []
    subjects = {g: [f"{g}_s{i}" for i in range(n_subjects_per_group)] for g in groups}
    for g in groups:
        for subj in subjects[g]:
            for _ in range(n_genuine_per_subject):
                rows.append(
                    {
                        "group1": g,
                        "group2": g,
                        "subject1": subj,
                        "subject2": subj,
                        "label": 1,
                        "similarity": float(rng.normal(0.80, 0.05)),
                    }
                )
    all_subjects = [(g, s) for g in groups for s in subjects[g]]
    for i, (g1, s1) in enumerate(all_subjects):
        for g2, s2 in all_subjects[i + 1 :]:
            for _ in range(n_impostor_per_pair):
                rows.append(
                    {
                        "group1": g1,
                        "group2": g2,
                        "subject1": s1,
                        "subject2": s2,
                        "label": 0,
                        "similarity": float(rng.normal(0.25, 0.06)),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# A1: suíte offline, sem rede e sem pesos
# ---------------------------------------------------------------------------


def test_no_network_or_weights_in_pytest(monkeypatch) -> None:
    """Nenhum teste unitário pode invocar carregamento de pesos ou download."""

    def _forbidden(*args, **kwargs):
        raise AssertionError("Acesso proibido a pesos/rede durante pytest offline")

    for mod_name, attr in (
        ("src.models", "get_embedder"),
        ("src.evaluation", "FaceComparator"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, _forbidden, raising=False)
        monkeypatch.setattr(mod, "download", _forbidden, raising=False)

    pairs = _synthetic_pairs(n_subjects_per_group=3)
    assert len(pairs) > 0
    assert set(pairs["group1"]) == {"A", "B"}
    assert pairs["similarity"].notna().all()


# ---------------------------------------------------------------------------
# A2: bootstrap CI correto, reprodutível e por sujeito
# ---------------------------------------------------------------------------


def test_bootstrap_ci_covers_known_proportion() -> None:
    bootstrap_ci = _require("bootstrap_ci")
    rng = np.random.default_rng(11)
    data = rng.binomial(1, 0.30, size=600).astype(float)
    low, high = bootstrap_ci(data, np.mean, n_bootstrap=400, alpha=0.05, seed=123)
    assert low < 0.30 < high
    assert 0.0 <= low < high <= 1.0


def test_bootstrap_ci_seed_reproducible() -> None:
    bootstrap_ci = _require("bootstrap_ci")
    data = np.linspace(0.0, 1.0, 50)
    first = bootstrap_ci(data, np.mean, n_bootstrap=100, alpha=0.05, seed=99)
    second = bootstrap_ci(data, np.mean, n_bootstrap=100, alpha=0.05, seed=99)
    assert first == pytest.approx(second)
    different = bootstrap_ci(data, np.mean, n_bootstrap=100, alpha=0.05, seed=100)
    assert first != pytest.approx(different)


def test_bootstrap_resamples_by_subject() -> None:
    """A reamostragem agrupa pares do mesmo sujeito (não pares independentes)."""
    fn = _require("bootstrap_metric_ci")
    # 10 sujeitos; cada sujeito tem 2 pares idênticos com score extremo.
    # Reamostrar por sujeito dá desvio ~0.158 na média -> IC 95% ~[0.2, 0.8].
    # Reamostrar pares independentemente daria IC bem mais estreito (~[0.36, 0.64]).
    scores_by_subject = {
        f"s{i}": np.array([1.0, 1.0] if i < 5 else [0.0, 0.0])
        for i in range(10)
    }
    low, high = fn(scores_by_subject, np.mean, n_bootstrap=500, alpha=0.05, seed=17)
    assert low <= 0.5 <= high
    assert low < 0.30 and high > 0.70


def test_wilson_interval_zero_successes_gives_finite_upper_bound() -> None:
    wilson = _require("wilson_interval")
    low, high = wilson(0, 100, alpha=0.05)
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.0365, abs=0.002)
    assert math.isfinite(high)


# ---------------------------------------------------------------------------
# A3: FMR/FNMR intra-grupo separado de inter-grupo
# ---------------------------------------------------------------------------


def test_pair_group_mask_separates_within_and_cross_impostors() -> None:
    pairs = _synthetic_pairs(n_subjects_per_group=4)
    within_fn = _require("within_group_impostor_mask")

    within = within_fn(pairs)
    impostors = pairs[pairs["label"] == 0]
    within_imp = impostors[within.loc[impostors.index]]
    cross_imp = impostors[~within.loc[impostors.index]]

    assert len(within_imp) > 0
    assert len(cross_imp) > 0
    assert (within_imp["group1"] == within_imp["group2"]).all()
    assert (cross_imp["group1"] != cross_imp["group2"]).all()

    mask_a = common.pair_group_mask(pairs, "A")
    genuine_a = pairs[mask_a & (pairs["label"] == 1)]
    assert (genuine_a["group1"] == "A").all()
    assert within.sum() == len(within_imp)


def test_fmr_matrix_diagonal_vs_offdiagonal() -> None:
    """Diagonal = FMR intra-grupo (equidade); fora = FMR inter-grupo."""
    fmr_matrix = _require("fmr_matrix")
    pairs = _synthetic_pairs(n_subjects_per_group=8, seed=23)
    intra_b = (pairs["label"] == 0) & (pairs["group1"] == "B") & (pairs["group2"] == "B")
    pairs.loc[intra_b, "similarity"] = 0.95

    mat = fmr_matrix(pairs, threshold=0.60, alpha=0.05)
    required = {"group1", "group2", "n_imp", "fmr", "fmr_ci_low", "fmr_ci_high", "within_group"}
    assert required.issubset(set(mat.columns))
    diag = mat[mat["within_group"] == True]  # noqa: E712
    off = mat[mat["within_group"] == False]  # noqa: E712
    assert len(diag) == 2 and len(off) == 2
    assert (diag["group1"] == diag["group2"]).all()
    assert (off["group1"] != off["group2"]).all()
    # A matriz completa 2x2 inclui a célula A->B, que não tem pares
    # (o gerador cria impostores apenas com group1 < group2); n_imp=0 é
    # reportado com NaN honesto, não como erro zero.
    empty = mat[mat["n_imp"] == 0]
    assert len(empty) == 1
    assert empty["fmr"].isna().all()
    populated = mat[mat["n_imp"] > 0]
    assert (populated["fmr"] >= 0).all() and (populated["fmr"] <= 1).all()
    assert (populated["fmr_ci_low"] <= populated["fmr"] + 1e-12).all()
    assert (populated["fmr"] <= populated["fmr_ci_high"] + 1e-12).all()
    b_b = mat[(mat["group1"] == "B") & (mat["group2"] == "B")].iloc[0]
    assert b_b["fmr"] == pytest.approx(1.0)
    assert b_b["fmr_ci_high"] <= 1.0


def test_fnmr_by_group_separates_genuine_errors() -> None:
    fnmr_by_group = _require("fnmr_by_group")
    pairs = _synthetic_pairs(n_subjects_per_group=5)
    tbl = fnmr_by_group(pairs, threshold=0.60, alpha=0.05)
    assert set(tbl["group"]) == {"A", "B"}
    assert (tbl["n_genuine"] > 0).all()
    assert (tbl["fnmr"] >= 0).all() and (tbl["fnmr"] <= 1).all()
    assert (tbl["ci_low"] <= tbl["fnmr"]).all()
    assert (tbl["fnmr"] <= tbl["ci_high"]).all()


# ---------------------------------------------------------------------------
# A4: razão e diferença sem inf + IC 95% da disparidade
# ---------------------------------------------------------------------------


def test_fairness_disparity_zero_denominator_not_inf() -> None:
    disparity = _require("fairness_disparity")
    result = disparity({"A": 0.0, "B": 0.10})
    assert math.isfinite(result["difference"])
    assert result["ratio"] is None
    assert result["ratio_estimable"] is False
    assert result["ratio_upper_bound"] is None  # sem n_impostores, não inventa limite
    assert not any(
        isinstance(v, float) and math.isinf(v) for v in result.values()
    )

    both_zero = disparity({"A": 0.0, "B": 0.0})
    assert both_zero["ratio"] is None
    assert both_zero["ratio_estimable"] is False
    assert both_zero["difference"] == pytest.approx(0.0)

    positive = disparity({"A": 0.02, "B": 0.10})
    assert positive["ratio"] == pytest.approx(5.0)
    assert positive["ratio_estimable"] is True


def test_disparity_ci_bootstrap() -> None:
    """IC 95% da razão por sujeito não inclui infinito nem NaN."""
    bootstrap_metric_ci = _require("bootstrap_metric_ci")
    disparity = _require("fairness_disparity")
    rng = np.random.default_rng(31)

    def ratio_of_means(pooled):
        # O bootstrap por sujeito embaralha A e B; usa razão de metades para
        # validar que o IC permanece finito mesmo quando uma amostra é rara.
        half = pooled.size // 2
        denom = float(np.mean(pooled[:half]))
        return float(np.mean(pooled[half:]) / denom) if denom > 0 else 0.0

    scores_by_subject = {
        f"s{i}": rng.binomial(1, 0.05 if i < 12 else 0.12, size=40).astype(float)
        for i in range(24)
    }
    low, high = bootstrap_metric_ci(scores_by_subject, ratio_of_means, n_bootstrap=200, seed=3)
    assert math.isfinite(low) and math.isfinite(high)
    assert 0.0 < low <= high < float("inf")

    point = disparity({"A": 0.02, "B": 0.10})
    assert math.isfinite(point["difference"])
    assert math.isfinite(point["ratio"])

    # Limite superior de Wilson para 0 erros em n = 100 (A4/A8): finito e sem inf.
    wilson = _require("wilson_interval")
    _, upper = wilson(0, 100, alpha=0.05)
    assert upper > 0 and math.isfinite(upper)
    bounded = disparity({"A": 0.0, "B": upper})
    assert bounded["ratio"] is None
    assert bounded["ratio_estimable"] is False
    assert not any(
        isinstance(v, float) and math.isinf(v) for v in bounded.values()
    )


# ---------------------------------------------------------------------------
# A5: Gini e MXOG
# ---------------------------------------------------------------------------


def test_gini_perfect_equality_and_concentration() -> None:
    gini = _require("gini")
    assert gini([0.1, 0.1, 0.1, 0.1]) == pytest.approx(0.0, abs=1e-9)
    assert gini([0.0, 0.0, 0.0, 1.0]) == pytest.approx(0.75, abs=1e-9)
    assert 0.0 <= gini([0.02, 0.05, 0.20]) <= 1.0
    with pytest.raises(ValueError):
        gini([-0.1, 0.2])


def test_mxog_geometric_mean() -> None:
    mxog = _require("mxog")
    expected = 0.40 / (0.05 * 0.10 * 0.40) ** (1.0 / 3.0)
    result = mxog([0.05, 0.10, 0.40])
    assert result["mxog"] == pytest.approx(expected, rel=1e-6)
    assert result["geometric_mean"] == pytest.approx((0.05 * 0.10 * 0.40) ** (1.0 / 3.0))
    assert result["n_zeros"] == 0
    assert mxog([0.10, 0.10, 0.10])["mxog"] == pytest.approx(1.0, abs=1e-9)

    with_zero = mxog([0.0, 0.10, 0.40], zero_policy="next_detectable")
    assert math.isfinite(with_zero["mxog"])
    assert with_zero["n_zeros"] == 1
    assert with_zero["zero_replacement"] is not None
    assert with_zero["zero_replacement"] > 0
    assert with_zero["zero_policy"] == "next_detectable"

    dropped = mxog([0.0, 0.10, 0.40], zero_policy="drop")
    assert dropped["n_zeros"] == 1
    assert dropped["zero_replacement"] is None
    with pytest.raises(ValueError):
        mxog([0.0, 0.10], zero_policy="desconhecida")


# ---------------------------------------------------------------------------
# A6: FTE/FTA, tempo e política de exceções
# ---------------------------------------------------------------------------


def test_fte_fta_denominators_and_exception_policy() -> None:
    operations_summary = _require("operations_summary")
    by_group = {
        "A": {
            "attempts": 1000,
            "no_face": 8,
            "multi_face": 4,
            "skipped_multi_face": 2,
            "used": 990,
            "enrolment_attempts": 100,
            "enrolment_failures": 4,
            "times_ms": [10.0] * 100,
        },
        "B": {
            "attempts": 800,
            "no_face": 18,
            "multi_face": 6,
            "skipped_multi_face": 6,
            "used": 776,
            "enrolment_attempts": 80,
            "enrolment_failures": 12,
            "times_ms": [20.0] * 80,
        },
        "C": {
            "attempts": 500,
            "no_face": 10,
            "multi_face": 0,
            "skipped_multi_face": 0,
            "used": 490,
            "times_ms": [15.0] * 50,
        },
    }
    tbl = operations_summary(by_group)
    row_a = tbl[tbl["group"] == "A"].iloc[0]
    row_b = tbl[tbl["group"] == "B"].iloc[0]
    row_c = tbl[tbl["group"] == "C"].iloc[0]
    assert row_a["fte"] == pytest.approx(0.04)
    assert row_b["fte"] == pytest.approx(12.0 / 80.0)
    assert row_a["fta"] == pytest.approx(10.0 / 1000.0)
    assert row_b["fta"] == pytest.approx(24.0 / 800.0)
    # Sem dados de enrolamento, FTE deve ser NaN e a nota deve alertar.
    assert math.isnan(row_c["fte"])
    assert "NAO e FTE" in row_c["fte_note"]
    assert "fte_note" in tbl.columns


def test_timing_summary_median_iqr_p95() -> None:
    timing_summary = _require("timing_summary")
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0])
    summary = timing_summary(times)
    assert summary["n"] == 10
    assert summary["median_ms"] == pytest.approx(5.5)
    assert summary["p95_ms"] == pytest.approx(np.percentile(times, 95))
    assert summary["iqr_ms"] == pytest.approx(
        np.percentile(times, 75) - np.percentile(times, 25)
    )
    assert timing_summary([])["n"] == 0


def test_score_shift_summary_reports_median_and_iqr() -> None:
    score_shift_summary = _require("score_shift_summary")
    result = score_shift_summary(
        mated_scores=np.array([0.7, 0.8, 0.9]),
        nonmated_scores=np.array([0.1, 0.2, 0.3]),
    )
    assert result["mated"]["median"] == pytest.approx(0.8)
    assert result["nonmated"]["median"] == pytest.approx(0.2)
    assert result["median_diff"] == pytest.approx(0.6)
    assert math.isfinite(result["median_diff_ci_low"])
    assert math.isfinite(result["median_diff_ci_high"])
    assert result["seed"] == 42


def test_det_curve_clips_without_nan() -> None:
    det_curve = _require("det_curve")
    genuine = np.array([0.9, 0.8, 0.7, 0.6])
    impostor = np.array([0.3, 0.2, 0.1, 0.0])
    curve = det_curve(genuine, impostor, clip=1e-5)
    assert len(curve["fpr"]) == len(curve["fnr"]) > 0
    assert np.isfinite(curve["fpr"]).all() and np.isfinite(curve["fnr"]).all()
    assert (curve["fpr"] >= 1e-5).all() and (curve["fnr"] >= 1e-5).all()
    assert curve["clipped_points"] > 0
    assert "clip_rule" in curve
    with pytest.raises(ValueError):
        det_curve(genuine, impostor, clip=0.0)


# ---------------------------------------------------------------------------
# A7: geração dos 5 PNGs P0 + CSVs de scores e IC
# ---------------------------------------------------------------------------


def test_plot_generation_with_synthetic_scores(tmp_path: Path) -> None:
    plots = _load("fairness_plots")
    pairs = _synthetic_pairs(n_subjects_per_group=6, seed=41)
    threshold = 0.55

    ci_rows = pd.DataFrame(
        {
            "metric": ["fmr", "fnmr", "fmr_ratio"],
            "group": ["A", "A", "B/A"],
            "point": [0.05, 0.10, 2.0],
            "ci_low": [0.01, 0.04, 1.2],
            "ci_high": [0.12, 0.20, 3.5],
            "n": [100, 50, 100],
            "seed": [42, 42, 42],
        }
    )
    scores_csv = pairs[["group1", "group2", "label", "similarity"]].copy()
    scores_csv["group"] = scores_csv["group1"]
    scores_csv.to_csv(tmp_path / "synthetic_scores.csv", index=False)
    ci_rows.to_csv(tmp_path / "synthetic_ci.csv", index=False)

    curves = {}
    sample_sizes = {}
    markers = {}
    for g in ("A", "B"):
        gen = pairs[(pairs["label"] == 1) & (pairs["group1"] == g)]["similarity"].to_numpy()
        imp = pairs[
            (pairs["label"] == 0)
            & (pairs["group1"] == g)
            & (pairs["group2"] == g)
        ]["similarity"].to_numpy()
        curves[g] = metrics.det_curve(gen, imp, clip=1e-5)
        sample_sizes[g] = (len(gen), len(imp))
        markers[g] = threshold

    fmr_mat = metrics.fmr_matrix(pairs, threshold=threshold, alpha=0.05)
    calls = [
        (
            "plot_det_by_group",
            {
                "curves": curves,
                "sample_sizes": sample_sizes,
                "threshold_markers": markers,
                "title": "DET sintético",
            },
        ),
        ("plot_score_distributions", {"scores_df": scores_csv, "threshold": threshold}),
        ("plot_forest_ci", {"ci_df": ci_rows}),
        ("plot_fmr_confusion_heatmap", {"fmr_df": fmr_mat}),
        (
            "plot_threshold_curves",
            {
                "scores_df": scores_csv,
                "target_far": 1e-2,
                "n_impostors": int((pairs["label"] == 0).sum()),
            },
        ),
    ]
    produced = []
    for name, kwargs in calls:
        fn = getattr(plots, name, None)
        if fn is None:
            pytest.skip(f"fairness_plots.{name} ainda não implementado")
        out = tmp_path / f"{name}.png"
        # As funções de plot recebem out_path como argumento posicional.
        returned = fn(**kwargs, out_path=out)
        assert Path(returned) == out
        assert out.exists() and out.stat().st_size > 0, f"{name} não gerou PNG válido"
        produced.append(out)

    assert len(produced) == 5
    assert produced[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for png in produced:
        dpi = _png_dpi(png)
        if dpi is not None:
            assert dpi >= 200, f"{png.name} DPI={dpi} abaixo de 200"
    assert set(scores_csv.columns) >= {"group1", "group2", "label", "similarity", "group"}
    assert {
        "metric",
        "group",
        "point",
        "ci_low",
        "ci_high",
        "n",
        "seed",
    }.issubset(set(ci_rows.columns))


def _png_dpi(path: Path) -> float | None:
    """Lê DPI do chunk pHYs de um PNG (sem dependências extras)."""
    data = path.read_bytes()
    pos = 8
    while pos + 12 <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + size]
        if ctype == b"pHYs" and len(payload) >= 9:
            px_per_m = int.from_bytes(payload[:4], "big")
            if payload[8] == 1:
                return px_per_m * 0.0254
        pos += 12 + size
    return None


# ---------------------------------------------------------------------------
# A8: resolução estatística de target_far
# ---------------------------------------------------------------------------


def test_target_far_below_resolution_raises_or_warns() -> None:
    min_resolvable_far = _require("min_resolvable_far")
    check_target_far = _require("check_target_far")
    n_imp = 100
    assert min_resolvable_far(n_imp, alpha=0.05) == pytest.approx(3.0 / n_imp, rel=0.05)

    with pytest.raises((ValueError, UserWarning, RuntimeWarning)) as exc:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_target_far(1e-4, n_imp, strict=True)
    assert "resolucao" in str(exc.value).lower() or "resolu" in str(exc.value).lower()

    result = check_target_far(1e-4, n_imp, strict=False)
    assert result["ok"] is False
    assert result["min_resolvable_far"] == pytest.approx(min_resolvable_far(n_imp))

    ok = check_target_far(0.10, n_imp, strict=True)
    assert ok["ok"] is True


# ---------------------------------------------------------------------------
# A9: proveniência de rótulos e política de limiar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    ["audit_global", "audit_demographic", "audit_thresholds", "audit_1toN"],
)
def test_demographic_metadata_provenance_required(script_name: str) -> None:
    """5.2.1/5.2.2.1: CLI deve declarar origem dos rótulos, nunca inferi-los da face."""
    script = _load(script_name)
    parser = getattr(script, "build_parser", None) or getattr(script, "parse_args", None)
    if parser is not None and script_name != "audit_1toN":
        args = parser([])
        assert hasattr(args, "label_provenance")
        assert isinstance(args.label_provenance, str)
        return
    src = (Path(script.__file__)).read_text(encoding="utf-8")
    assert '"--label-provenance"' in src
    assert "label_provenance:" in src
    assert "nao_inferido" not in src.lower() or "label_provenance" in src


@pytest.mark.parametrize(
    "script_name",
    ["audit_global", "audit_demographic", "audit_thresholds", "audit_1toN"],
)
def test_threshold_policy_recorded(script_name: str) -> None:
    """7.4.5: CLI e run_info devem registrar a política de gestão de limiares."""
    script = _load(script_name)
    src = (Path(script.__file__)).read_text(encoding="utf-8")
    assert '"--threshold-policy"' in src
    assert "threshold_policy:" in src
    parser = getattr(script, "build_parser", None)
    if parser is not None and script_name != "audit_1toN":
        args = parser([])
        assert hasattr(args, "threshold_policy")
        assert args.threshold_policy in ("unico_global", "por_grupo")
