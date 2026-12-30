"""Graficos P0 de avaliacao tecnologica offline (ISO/IEC 19795-10:2024).

Todas as funcoes usam backend Agg, nao abrem GUI, salvam PNG com dpi=300 e
bbox_inches='tight', e devolvem o Path de saida. Sem scipy e sem downloads.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from tests.fairness_audit.metrics import (
    det_curve,
    min_resolvable_far,
    score_shift_summary,
)


def _save(fig: plt.Figure, out_path: Path | str, dpi: int) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _probit_axis(ax: plt.Axes, is_x: bool = True) -> None:
    """Escala probit com ticks em probabilidade, nunca em quantil (A7)."""
    ticks = [1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99]
    z = [np.sqrt(2) * _erf_inv(2 * p - 1) for p in ticks]
    labels = ["0,01%", "0,1%", "1%", "5%", "10%", "20%", "50%", "80%", "90%", "95%", "99%"]
    if is_x:
        ax.set_xticks(z)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    else:
        ax.set_yticks(z)
        ax.set_yticklabels(labels, fontsize=7)


def _erf_inv(x: float) -> float:
    """Inversa da funcao erro (Winitzki), sem scipy."""
    sign = 1.0 if x >= 0 else -1.0
    x = min(abs(x), 0.999999999999)
    a = 0.147
    term = 2.0 / (math.pi * a) + math.log(1.0 - x * x) / 2.0
    root = math.sqrt(math.sqrt(term * term - math.log(1.0 - x * x) / a) - term)
    return sign * root


def plot_det_by_group(
    curves: Dict[str, Dict[str, Any]],
    sample_sizes: Dict[str, tuple[int, int]],
    out_path: Path | str,
    title: str = "",
    clip: float = 1e-5,
    threshold_markers: Mapping[str, float] | None = None,
    dpi: int = 300,
) -> Path:
    """DET probit FAR x FNR por grupo, com n, regra de clipping e limiar."""
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    clip_notes: list[str] = []
    for group, curve in curves.items():
        fpr = np.asarray(curve.get("fpr", []), dtype=float)
        fnr = np.asarray(curve.get("fnr", []), dtype=float)
        n_m, n_n = sample_sizes.get(group, (0, 0))
        if curve.get("estimavel") is False or fpr.size == 0 or fnr.size == 0:
            reason = str(curve.get("reason", "curva nao estimavel"))
            ax.plot([], [], linewidth=1.6, label=f"{group}: nao estimavel ({reason})")
            clip_notes.append(f"{group}: {reason}")
            continue
        c_low = float(curve.get("clip_low", clip))
        c_high = float(curve.get("clip_high", 1 - clip))
        # Nunca plotar taxas abaixo do limite mensuravel do grupo.
        fpr = np.clip(fpr, c_low, c_high)
        fnr = np.clip(fnr, c_low, c_high)
        z_fpr = np.array([np.sqrt(2) * _erf_inv(2 * float(p) - 1) for p in fpr])
        z_fnr = np.array([np.sqrt(2) * _erf_inv(2 * float(p) - 1) for p in fnr])
        rule = str(curve.get("clip_rule", f"taxas 0/1 -> {c_low:g} / {c_high:g}"))
        clipped = int(curve.get("clipped_points", 0))
        short_rule = rule if len(rule) <= 90 else rule[:87] + "..."
        ax.plot(z_fpr, z_fnr, linewidth=1.6,
                label=f"{group} (mated={n_m}, non={n_n}; {short_rule})")
        clip_notes.append(f"{group}: {rule}" + (" [pontos clipados]" if clipped else ""))
        if threshold_markers and group in threshold_markers:
            thr = float(threshold_markers[group])
            thresholds = np.asarray(curve.get("thresholds", []), dtype=float)
            if thresholds.size:
                idx = int(np.argmin(np.abs(thresholds - thr)))
                ax.scatter([z_fpr[idx]], [z_fnr[idx]], s=42, zorder=5,
                           marker="o", edgecolor="black")
    lim = np.sqrt(2) * _erf_inv(2 * 0.999 - 1)
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.9, alpha=0.6,
            label="Diagonal EER")
    _probit_axis(ax, is_x=True)
    _probit_axis(ax, is_x=False)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("FAR (taxa de falsa aceitacao)")
    ax.set_ylabel("FNR (taxa de falsa rejeicao)")
    ax.set_title(title or "Curva DET por grupo (avaliacao tecnologica offline)")
    ax.grid(True, alpha=0.25)
    note = "Regra de clipping: " + "; ".join(clip_notes)
    note += " Reprocessamento offline de pares, nao curva operacional ISO/IEC 19795-6 §6.4.3.2."
    ax.text(0.01, -0.22, note, transform=ax.transAxes, fontsize=7, color="0.35",
            wrap=True)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    return _save(fig, out_path, dpi)


def plot_score_distributions(
    scores_df: pd.DataFrame,
    threshold: float,
    out_path: Path | str,
    title: str = "",
    dpi: int = 300,
) -> Path:
    """Distribuicao de scores mated/non-mated por grupo, sem esconder caudas."""
    df = scores_df.copy()
    df["group"] = df["group"].astype(str)
    groups = sorted(df["group"].unique())
    fig, axes = plt.subplots(1, max(1, len(groups)), figsize=(4.2 * max(1, len(groups)), 4.8),
                             squeeze=False)
    for ax, group in zip(axes[0], groups):
        sub = df[df["group"] == group]
        for label, color, name in [(1, "tab:blue", "mated"), (0, "tab:orange", "non-mated")]:
            vals = sub[sub["label"] == label]["similarity"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            parts = ax.violinplot(vals, positions=[label], widths=0.7,
                                  showextrema=True, showmedians=False, points=100)
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.55)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.scatter([label], [med], color="black", s=18, zorder=4)
            ax.vlines(label, q25, q75, color="black", linewidth=2.0, zorder=3)
            ax.text(label + 0.14, med, f"med={med:.3f}\nIQR={q75 - q25:.3f}\nn={vals.size}",
                    fontsize=7, va="center")
        ax.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.2,
                   label=f"limiar={threshold:.3f}")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["non-mated", "mated"])
        ax.set_title(group)
        ax.set_xlabel("Score de similaridade (cosseno)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7, loc="upper left")
    shift = score_shift_summary(
        df[df["label"] == 1]["similarity"], df[df["label"] == 0]["similarity"]
    )
    note = (f"Deslocamento global da mediana (mated - non-mated): "
            f"{shift['median_diff']:.3f} [IC 95% {shift['median_diff_ci_low']:.3f}, "
            f"{shift['median_diff_ci_high']:.3f}]; caudas nao normalizadas.")
    fig.suptitle(title or "Distribuicao de scores por grupo", fontsize=11)
    fig.text(0.01, -0.02, note, fontsize=7.5, color="0.35")
    return _save(fig, out_path, dpi)


def plot_forest_ci(
    ci_df: pd.DataFrame,
    out_path: Path | str,
    title: str = "",
    dpi: int = 300,
) -> Path:
    """Forest plot com paineis por escala e ponto neutro por linha (B2).

    Taxas e diferencas usam neutro 0; razoes usam neutro 1. Linhas com ponto
    ou extremo de IC nao finito sao puladas, nunca substituidas por media do IC.
    """
    df = ci_df.copy()
    for col in ("point", "ci_low", "ci_high"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    finite = (
        df["metric"].notna()
        & np.isfinite(df["point"])
        & np.isfinite(df["ci_low"])
        & np.isfinite(df["ci_high"])
        & (df["ci_low"] <= df["point"])
        & (df["point"] <= df["ci_high"])
    )
    df = df[finite].copy()
    if df.empty:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, "Sem intervalos estimaveis", ha="center", va="center")
        ax.axis("off")
        return _save(fig, out_path, dpi)
    metric_name = df["metric"].astype(str)
    df["_family"] = np.where(
        metric_name.str.lower().str.contains("ratio"), "Razoes (neutro = 1)",
        "Taxas e diferencas (neutro = 0)"
    )
    families = ["Taxas e diferencas (neutro = 0)", "Razoes (neutro = 1)"]
    present = [f for f in families if (df["_family"] == f).any()]
    fig, axes = plt.subplots(len(present), 1, figsize=(9.5, max(3.2, 0.6 * len(df) + 1.4 * len(present))),
                             squeeze=False)
    skipped = int((~finite).sum())
    for ax, family in zip(axes[:, 0], present):
        sub = df[df["_family"] == family].copy()
        order = list(dict.fromkeys(sub["metric"].astype(str)))
        sub["_y"] = sub["metric"].astype(str).map({m: len(order) - 1 - i for i, m in enumerate(order)})
        offsets = np.linspace(-0.22, 0.22, max(1, sub.groupby("_y").size().max()))
        sub["_off"] = sub.groupby("_y").cumcount().map(lambda k: offsets[min(k, len(offsets) - 1)])
        neutral = 1.0 if family.startswith("Razoes") else 0.0
        for _, row in sub.iterrows():
            point, low, high = float(row["point"]), float(row["ci_low"]), float(row["ci_high"])
            # Sem clipping global: apenas taxas de erro sao limitadas a [0, 1].
            if family.startswith("Taxas") and not str(row["metric"]).lower().endswith("_diff"):
                low, high = min(max(low, 0.0), 1.0), min(max(high, 0.0), 1.0)
            y = row["_y"] + row["_off"]
            ax.errorbar([point], [y], xerr=[[point - low], [high - point]],
                        fmt="o", color="tab:blue", ecolor="tab:blue", capsize=3, markersize=5)
            ax.text(high + 0.01 * max(1.0, abs(high)), y,
                    f"{row['group']} (n={row.get('n', '?')})", va="center", fontsize=7)
        ax.axvline(neutral, color="0.35", linestyle="--", linewidth=1.0,
                   label=f"ponto neutro = {neutral:g}")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order[::-1])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Taxa/diferenca" if neutral == 0.0 else "Razao")
        ax.set_title(family)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(title or "Forest plot de metricas e disparidades", fontsize=11)
    if skipped:
        fig.text(0.01, -0.02, f"{skipped} linha(s) com ponto ou IC nao finito omitidas",
                 fontsize=7.5, color="0.35")
    return _save(fig, out_path, dpi)


def plot_fmr_confusion_heatmap(
    fmr_df: pd.DataFrame,
    out_path: Path | str,
    title: str = "",
    dpi: int = 300,
) -> Path:
    """Heatmap FMR group1 x group2 em escala log10 declarada, com n e limite 3/n."""
    df = fmr_df.copy()
    df["group1"] = df["group1"].astype(str)
    df["group2"] = df["group2"].astype(str)
    groups = sorted(set(df["group1"]) | set(df["group2"]))
    pivot = df.pivot(index="group1", columns="group2", values="fmr").reindex(
        index=groups, columns=groups
    )
    counts = df.pivot(index="group1", columns="group2", values="n_imp").reindex(
        index=groups, columns=groups
    )
    upper = min_resolvable_far(int(counts.to_numpy(dtype=float).max())) \
        if counts.notna().any().any() else float("nan")
    floor = max(min_resolvable_far(100000), 1e-6)
    plot_vals = pivot.copy().astype(float)
    annotations = pd.DataFrame(index=groups, columns=groups, dtype=object)
    for g1 in groups:
        for g2 in groups:
            val = pivot.loc[g1, g2]
            n = counts.loc[g1, g2]
            if pd.isna(val) or pd.isna(n) or n == 0:
                annotations.loc[g1, g2] = "sem dados"
                plot_vals.loc[g1, g2] = np.nan
            elif val == 0:
                lim = min_resolvable_far(int(n))
                annotations.loc[g1, g2] = f"0 obs\nlim<= {lim:.1e}\nn={int(n)}"
                plot_vals.loc[g1, g2] = max(floor / 2, lim / 2)
            else:
                annotations.loc[g1, g2] = f"{val:.2e}\nn={int(n)}"
                plot_vals.loc[g1, g2] = max(val, floor / 2)
    fig, ax = plt.subplots(figsize=(max(5.5, 1.3 * len(groups) + 2),
                                    max(4.5, 1.2 * len(groups) + 2)))
    norm = LogNorm(vmin=floor, vmax=max(floor * 10, float(np.nanmax(plot_vals.to_numpy()))))
    sns_heatmap = ax.imshow(plot_vals.to_numpy(dtype=float), cmap="viridis", norm=norm, aspect="auto")
    ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    for i in range(len(groups)):
        for j in range(len(groups)):
            ax.text(j, i, annotations.iloc[i, j], ha="center", va="center",
                    fontsize=7, color="white" if plot_vals.iloc[i, j] > floor * 30 else "black")
    ax.set_xlabel("group2")
    ax.set_ylabel("group1")
    ax.set_title(title or "Matriz FMR intra-grupo (diagonal) e inter-grupo")
    cbar = fig.colorbar(sns_heatmap, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("FMR (escala log10, piso de exibicao declarado)")
    note = (f"Diagonal = FMR intra-grupo (NIST IR 8429); fora da diagonal = inter-grupo. "
            f"0 observado exibe limite superior 95% ~3/n. Piso de exibicao {floor:.1e}.")
    fig.text(0.01, -0.02, note, fontsize=7.5, color="0.35")
    return _save(fig, out_path, dpi)


def plot_threshold_curves(
    scores_df: pd.DataFrame,
    target_far: float,
    n_impostors: int,
    out_path: Path | str,
    title: str = "",
    dpi: int = 300,
) -> Path:
    """FAR e FRR vs limiar, com alvo e banda de resolucao ~3/n (A8)."""
    df = scores_df.copy()
    df["similarity"] = pd.to_numeric(df["similarity"], errors="coerce")
    df = df[np.isfinite(df["similarity"])]
    genuine = df[df["label"] == 1]["similarity"].to_numpy(dtype=float)
    impostor = df[df["label"] == 0]["similarity"].to_numpy(dtype=float)
    minimum = min_resolvable_far(n_impostors)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    if genuine.size and impostor.size:
        lo = min(genuine.min(), impostor.min()) - 0.01
        hi = max(genuine.max(), impostor.max()) + 0.01
        grid = np.linspace(lo, hi, 200)
        far = np.array([np.mean(impostor >= t) for t in grid])
        frr = np.array([np.mean(genuine < t) for t in grid])
        ax.plot(grid, far, color="tab:orange", label=f"FAR (n_imp={len(impostor)})")
        ax.plot(grid, frr, color="tab:blue", label=f"FRR (n_gen={len(genuine)})")
        ax.axhline(target_far, color="tab:red", linestyle="--", linewidth=1.2,
                   label=f"alvo={target_far:.2e}")
        ax.axhspan(0.0, minimum, color="tab:red", alpha=0.12,
                   label=f"nao mensuravel: min_resolvable_far={minimum:.2e} (~3/{n_impostors})")
        ax.set_ylim(0, max(0.1, float(np.nanmax(np.concatenate([far, frr]))) * 1.1))
    else:
        ax.text(0.5, 0.5, "Sem pares validos", ha="center", va="center")
    ax.set_xlabel("Limiar de similaridade")
    ax.set_ylabel("Taxa de erro")
    ax.set_title(title or "FAR e FRR vs limiar com resolucao estatistica")
    ax.grid(True, alpha=0.25)
    note = (f"n_impostores declarado={n_impostors}; FAR=0 observado nao significa risco nulo "
            f"(limite superior 95% ~3/n = {minimum:.2e}). "
            "Avaliacao tecnologica offline, nao operacional.")
    fig.text(0.01, -0.02, note, fontsize=7.5, color="0.35")
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, out_path, dpi)
