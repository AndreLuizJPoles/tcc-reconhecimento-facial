"""Métricas de desempenho e fairness para reconhecimento facial.

Baseado em ISO/IEC 19795-6:2012, ISO/IEC 19795-10:2024 e NIST IR 8429.
Todas as rotinas são determinísticas quando recebem semente e não usam scipy.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc


def compute_far_frr(genuine_scores: np.ndarray, impostor_scores: np.ndarray, threshold: float) -> Tuple[float, float]:
    """Calcula FAR e FRR para um dado threshold."""
    genuine = np.asarray(genuine_scores, dtype=float).ravel()
    impostor = np.asarray(impostor_scores, dtype=float).ravel()
    far = float(np.mean(impostor >= threshold)) if impostor.size else float("nan")
    frr = float(np.mean(genuine < threshold)) if genuine.size else float("nan")
    return far, frr


def compute_eer(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> Tuple[float, float]:
    """Calcula Equal Error Rate (EER) e o threshold correspondente."""
    scores = np.concatenate([np.asarray(genuine_scores, dtype=float).ravel(),
                             np.asarray(impostor_scores, dtype=float).ravel()])
    labels = np.concatenate([np.ones_like(genuine_scores, dtype=float),
                             np.zeros_like(impostor_scores, dtype=float)])
    if scores.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    # Scores todos iguais fazem o sklearn inserir limiar inf no inicio da curva;
    # descarta limiares nao finitos para nao contaminar EER e relatorios CSV.
    finite = np.isfinite(thresholds)
    if not np.all(finite):
        fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    if thresholds.size == 0:
        return float("nan"), float("nan")
    fnr = 1 - tpr
    with np.errstate(divide='ignore', invalid='ignore'):
        eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float(fpr[eer_idx])
    threshold_at_eer = float(thresholds[eer_idx])
    return eer, threshold_at_eer


def compute_roc(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Calcula curva ROC e AUC."""
    scores = np.concatenate([np.asarray(genuine_scores, dtype=float).ravel(),
                             np.asarray(impostor_scores, dtype=float).ravel()])
    labels = np.concatenate([np.ones_like(genuine_scores, dtype=float),
                             np.zeros_like(impostor_scores, dtype=float)])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc


def bootstrap_ci(
    data: np.ndarray,
    statistic_func: Callable[[np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> Tuple[float, float]:
    """Calcula IC via bootstrap de observacoes, com semente opcional (A2).

    Para pares que compartilham sujeito, prefira ``bootstrap_metric_ci``.
    """
    values = np.asarray(data, dtype=float).ravel()
    if values.size == 0:
        return float("nan"), float("nan")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap deve ser >= 1")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_bootstrap):
        sample = values[rng.integers(0, values.size, size=values.size)]
        try:
            value = float(statistic_func(sample))
        except (ValueError, ZeroDivisionError, RuntimeWarning):
            continue
        if np.isfinite(value):
            stats.append(value)
    if not stats:
        return float("nan"), float("nan")
    lower = float(np.percentile(stats, 100 * alpha / 2))
    upper = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return lower, upper


def bootstrap_metric_ci(
    scores_by_subject: Dict[Any, np.ndarray],
    statistic_func: Callable[[np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """IC por reamostragem de sujeitos com reposicao (independencia, A2).

    ``scores_by_subject`` mapeia ``subject_id -> array de scores``. Cada
    replicacao sorteia sujeitos, concatena seus scores e aplica
    ``statistic_func``. Semente fixa torna o resultado reprodutivel.
    """
    subjects = [np.asarray(v, dtype=float).ravel() for v in scores_by_subject.values()]
    subjects = [s for s in subjects if s.size > 0]
    if not subjects:
        return float("nan"), float("nan")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap deve ser >= 1")
    rng = np.random.default_rng(seed)
    n = len(subjects)
    stats = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        pooled = np.concatenate([subjects[i] for i in idx])
        try:
            value = float(statistic_func(pooled))
        except (ValueError, ZeroDivisionError, RuntimeWarning):
            continue
        if np.isfinite(value):
            stats.append(value)
    if not stats:
        return float("nan"), float("nan")
    return (
        float(np.percentile(stats, 100 * alpha / 2)),
        float(np.percentile(stats, 100 * (1 - alpha / 2))),
    )


def bootstrap_pairs_ci(
    pairs_df: pd.DataFrame,
    statistic_func: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    impostor_mask: pd.Series | np.ndarray | None = None,
) -> Tuple[float, float]:
    """IC por reamostragem com reposicao das unidades amostrais do CSV (A2/B3/B5).

    ``pairs_df`` deve ter ``identity1``, ``identity2``, ``label`` e
    ``similarity``. Cada replicacao aplica ``statistic_func(genuine_scores,
    impostor_scores)`` preservando as repeticoes dos sorteios (sem ``set()``):
    par da mesma identidade (``identity1 == identity2``) e reamostrado por
    sujeito (todos os pares da pessoa viajam juntos, ``id_counts[i1]``); par de
    pessoas diferentes e reamostrado como unidade independente (``pair_counts``
    de pares), evitando o IC estreito de ``counts[i1] + counts[i2]``.
    ``impostor_mask``
    (alinhada a ``pairs_df.index``) restringe APENAS os impostores, mantendo
    genuinos de todos os pares amostrados. O ponto observado e calculado pelo
    chamador sobre todos os pares, nunca como media do IC. Devolve NaN se
    amostra insuficiente.
    """
    required = {"identity1", "identity2", "label", "similarity"}
    if not required.issubset(set(pairs_df.columns)):
        raise ValueError(f"pairs_df deve conter colunas: {sorted(required)}")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap deve ser >= 1")
    df = pairs_df.copy()
    mask: np.ndarray | None = None
    if impostor_mask is not None:
        if isinstance(impostor_mask, pd.Series):
            mask = impostor_mask.reindex(df.index).fillna(False).to_numpy(dtype=bool)
        else:
            arr = np.asarray(impostor_mask, dtype=bool)
            if arr.shape[0] != df.shape[0]:
                raise ValueError("impostor_mask deve ter o mesmo tamanho de pairs_df")
            mask = arr
    for col in ("identity1", "identity2"):
        df[col] = df[col].astype(str)
    df["similarity"] = pd.to_numeric(df["similarity"], errors="coerce")
    df = df[np.isfinite(df["similarity"])]
    if mask is not None:
        mask = mask[np.isfinite(pairs_df["similarity"]).to_numpy(dtype=bool)]
    identities = np.array(sorted(set(df["identity1"]) | set(df["identity2"])))
    if identities.size < 2:
        return float("nan"), float("nan")
    id_to_idx = {value: i for i, value in enumerate(identities)}
    i1 = df["identity1"].map(id_to_idx).to_numpy(dtype=int)
    i2 = df["identity2"].map(id_to_idx).to_numpy(dtype=int)
    labels = df["label"].to_numpy()
    scores = df["similarity"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    same_pair = i1 == i2
    stats = []
    for _ in range(n_bootstrap):
        id_counts = np.bincount(
            rng.integers(0, identities.size, size=identities.size),
            minlength=identities.size,
        )
        # Par da mesma pessoa: uma repeticao por sorteio da identidade.
        # Par de pessoas diferentes: unidade independente, reamostrada por par
        # (counts[i1] + counts[i2] manteria o par quando so uma pessoa sai,
        # estreitando o IC; counts[i1] * counts[i2] super-amplia quando ha
        # muitas identidades distintas).
        pair_counts = np.bincount(
            rng.integers(0, scores.size, size=scores.size),
            minlength=scores.size,
        )
        mult = np.where(same_pair, id_counts[i1], pair_counts)
        keep = np.repeat(np.arange(scores.size), mult)
        if not keep.any():
            continue
        genuine = scores[keep][labels[keep] == 1]
        imp_keep = keep[labels[keep] == 0]
        if mask is not None:
            imp_keep = imp_keep[mask[imp_keep]]
        impostor = scores[imp_keep]
        if genuine.size == 0 or impostor.size == 0:
            continue
        try:
            value = float(statistic_func(genuine, impostor))
        except (ValueError, ZeroDivisionError, RuntimeWarning):
            continue
        if np.isfinite(value):
            stats.append(value)
    if len(stats) < 2:
        return float("nan"), float("nan")
    return (
        float(np.percentile(stats, 100 * alpha / 2)),
        float(np.percentile(stats, 100 * (1 - alpha / 2))),
    )


def wilson_interval(successes: int, total: int, alpha: float = 0.05) -> Tuple[float, float]:
    """IC de Wilson para proporcao; util quando n pequeno ou k = 0 (A4, A8)."""
    if total <= 0:
        return float("nan"), float("nan")
    if successes < 0 or successes > total:
        raise ValueError("successes deve estar entre 0 e total")
    z = _normal_quantile(1 - alpha / 2)
    n = float(total)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = max(0.0, center - half), min(1.0, center + half)
    # Casos extremos: arredondamento de ponto flutuante pode colocar o
    # limite do lado errado da proporcao observada (p=0 ou p=1).
    if successes == 0:
        return 0.0, high
    if successes == total:
        return low, 1.0
    return min(low, p), max(high, p)


def _normal_quantile(prob: float) -> float:
    """Quantil normal padrao via inversao de Acklam (sem scipy)."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob deve estar em (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if prob < p_low:
        q = math.sqrt(-2 * math.log(prob))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if prob > p_high:
        q = math.sqrt(-2 * math.log(1 - prob))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = prob - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def _probit(prob: float) -> float:
    """Probit Phi^-1(p) com clipping explicito em (clip, 1 - clip)."""
    return math.sqrt(2) * _erf_inv(2 * min(max(prob, 1e-12), 1 - 1e-12) - 1)


def _erf_inv(x: float) -> float:
    """Inversa da funcao erro, aproximacao de Winitzki (sem scipy)."""
    sign = 1.0 if x >= 0 else -1.0
    x = min(abs(x), 0.999999999999)
    a = 0.147
    term = 2.0 / (math.pi * a) + math.log(1.0 - x * x) / 2.0
    root = math.sqrt(math.sqrt(term * term - math.log(1.0 - x * x) / a) - term)
    return sign * root


def fairness_disparity(
    metric_by_group: Dict[str, float],
    n_by_group: Dict[str, int] | None = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Disparidade max/min sem inf; razao omitida quando min = 0 (A4).

    Se ``n_by_group`` for fornecido e o grupo minimo tiver taxa zero,
    ``ratio_upper_bound`` = max / min_resolvable_far(n_min), ou seja, o
    limite superior conservador da razao com zero erros observados.
    """
    if not metric_by_group:
        return {
            "max": float("nan"), "min": float("nan"),
            "max_group": None, "min_group": None,
            "difference": float("nan"), "ratio": None,
            "ratio_estimable": False, "ratio_upper_bound": None,
        }
    values = np.array([float(v) for v in metric_by_group.values()])
    if not np.all(np.isfinite(values)):
        raise ValueError("metric_by_group nao pode conter NaN ou inf")
    names = list(metric_by_group.keys())
    max_val = float(np.max(values))
    min_val = float(np.min(values))
    max_group = names[int(np.argmax(values))]
    min_group = names[int(np.argmin(values))]
    ratio: float | None = None
    upper_bound: float | None = None
    if min_val > 0:
        ratio = max_val / min_val
        ratio_estimable = True
    else:
        ratio_estimable = False
        if n_by_group and n_by_group.get(min_group, 0) > 0:
            denom_lb = wilson_interval(1, int(n_by_group[min_group]), alpha)[0]
            if denom_lb > 0:
                upper_bound = max_val / denom_lb
    return {
        "max": max_val,
        "min": min_val,
        "max_group": max_group,
        "min_group": min_group,
        "difference": float(max_val - min_val),
        "ratio": ratio,
        "ratio_estimable": ratio_estimable,
        "ratio_upper_bound": upper_bound,
    }


def within_group_impostor_mask(pairs_df: pd.DataFrame) -> pd.Series:
    """Mascara de impostores com group1 == group2 (correcao RC9 / NIST IR 8429)."""
    return (pairs_df["label"] == 0) & (pairs_df["group1"] == pairs_df["group2"])


def _ci_rate(successes: int, total: int, alpha: float = 0.05) -> Tuple[float, float]:
    """IC de Wilson para taxa com zero erros tratado honestamente."""
    return wilson_interval(successes, total, alpha=alpha)


def fmr_matrix(pairs_df: pd.DataFrame, threshold: float, alpha: float = 0.05) -> pd.DataFrame:
    """Matriz FMR por par (group1, group2); diagonal = intra-grupo (A3)."""
    imp = pairs_df[pairs_df["label"] == 0]
    groups = sorted(set(imp["group1"].dropna().astype(str)) | set(imp["group2"].dropna().astype(str)))
    rows = []
    for g1 in groups:
        for g2 in groups:
            sub = imp[(imp["group1"].astype(str) == g1) & (imp["group2"].astype(str) == g2)]
            n = int(len(sub))
            if n == 0:
                rows.append({"group1": g1, "group2": g2, "n_imp": 0,
                             "fmr": float("nan"), "fmr_ci_low": float("nan"),
                             "fmr_ci_high": float("nan"), "within_group": g1 == g2})
                continue
            k = int(np.sum(sub["similarity"].to_numpy(dtype=float) >= threshold))
            low, high = _ci_rate(k, n, alpha)
            rows.append({"group1": g1, "group2": g2, "n_imp": n,
                         "fmr": k / n, "fmr_ci_low": low, "fmr_ci_high": high,
                         "within_group": g1 == g2})
    if not rows:
        return pd.DataFrame(columns=["group1", "group2", "n_imp", "fmr",
                                     "fmr_ci_low", "fmr_ci_high", "within_group"])
    return pd.DataFrame(rows)


def fnmr_by_group(pairs_df: pd.DataFrame, threshold: float, alpha: float = 0.05) -> pd.DataFrame:
    """FNMR por grupo sobre genuinos intra-grupo, com IC 95% (A3)."""
    gen = pairs_df[(pairs_df["label"] == 1) & (pairs_df["group1"] == pairs_df["group2"])]
    groups = sorted(gen["group1"].dropna().astype(str).unique())
    rows = []
    for group in groups:
        sub = gen[gen["group1"].astype(str) == group]
        n = int(len(sub))
        k = int(np.sum(sub["similarity"].to_numpy(dtype=float) < threshold))
        low, high = _ci_rate(k, n, alpha)
        rows.append({"group": group, "n_genuine": n, "fnmr": k / n if n else float("nan"),
                     "ci_low": low, "ci_high": high})
    if not rows:
        return pd.DataFrame(columns=["group", "n_genuine", "fnmr", "ci_low", "ci_high"])
    return pd.DataFrame(rows)


def gini(values: Iterable[float]) -> float:
    """Coeficiente de Gini em [0, 1]; 0 = igualdade perfeita (A5)."""
    arr = np.asarray(list(values), dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if np.any(arr < 0):
        raise ValueError("Gini exige valores nao negativos")
    total = arr.sum()
    if total == 0:
        return 0.0
    sorted_arr = np.sort(arr)
    idx = np.arange(1, arr.size + 1, dtype=float)
    return float((2 * np.sum(idx * sorted_arr)) / (arr.size * total) - (arr.size + 1) / arr.size)


def mxog(values: Iterable[float], zero_policy: str = "next_detectable") -> Dict[str, Any]:
    """Maior taxa / media geometrica, sem epsilon arbitrario para zero (A5).

    ``zero_policy='next_detectable'`` usa ``(rate, n)`` por grupo: substitui
    cada 0 por ``wilson_interval(1, n)[0]``, o menor valor estatisticamente
    sustentavel daquele grupo. Sem ``n`` do grupo, nao existe substituto
    defensavel e o retorno e NaN com ``estimavel=False`` e ``reason``.
    ``zero_policy='drop'`` remove zeros e declara a politica.
    """
    if zero_policy not in ("next_detectable", "drop"):
        raise ValueError("zero_policy deve ser 'next_detectable' ou 'drop'")
    raw = list(values)
    pairs: list[Tuple[float, int | None]] = []
    for item in raw:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            pairs.append((float(item[0]), int(item[1])))
        else:
            pairs.append((float(item), None))
    pairs = [(r, n) for r, n in pairs if np.isfinite(r) and r >= 0]
    if not pairs:
        return {"mxog": float("nan"), "geometric_mean": float("nan"),
                "zero_policy": zero_policy, "zero_replacement": None,
                "n_zeros": 0, "estimavel": False,
                "reason": "sem taxas validas para calcular MXOG"}
    rates = np.array([r for r, _ in pairs], dtype=float)
    n_zeros = int(np.sum(rates == 0))
    replacement: float | None = None
    reason = ""
    if n_zeros:
        if zero_policy == "drop":
            used = rates[rates > 0]
            if used.size == 0:
                return {"mxog": float("nan"), "geometric_mean": float("nan"),
                        "zero_policy": zero_policy, "zero_replacement": None,
                        "n_zeros": n_zeros, "estimavel": False,
                        "reason": "todos os grupos com taxa zero foram removidos"}
            reason = "zeros removidos por zero_policy=drop"
        else:
            if not all(n is not None and n > 0 for r, n in pairs if r == 0):
                return {"mxog": float("nan"), "geometric_mean": float("nan"),
                        "zero_policy": zero_policy, "zero_replacement": None,
                        "n_zeros": n_zeros, "estimavel": False,
                        "reason": "zero sem n: limite inferior nao sustentavel"}
            replacement = float(min(wilson_interval(1, int(n))[0]
                                    for r, n in pairs if r == 0))
            used = np.array([
                replacement if r == 0 else r for r, n in pairs
            ], dtype=float)
    else:
        used = rates
    if np.any(used <= 0):
        return {"mxog": float("nan"), "geometric_mean": float("nan"),
                "zero_policy": zero_policy, "zero_replacement": replacement,
                "n_zeros": n_zeros, "estimavel": False,
                "reason": "limite inferior de Wilson nao sustentavel (n pequeno)"}
    geom = float(np.exp(np.mean(np.log(used))))
    mxog_val = float(np.max(used) / geom)
    return {"mxog": mxog_val, "geometric_mean": geom, "zero_policy": zero_policy,
            "zero_replacement": replacement, "n_zeros": n_zeros,
            "estimavel": not bool(reason), "reason": reason}


def min_resolvable_far(n_impostors: int, alpha: float = 0.05) -> float:
    """Limite superior 95% com 0 erros = 1 - alpha**(1/n), ~3/n (A8)."""
    if n_impostors <= 0:
        return 1.0
    return float(1.0 - alpha ** (1.0 / float(n_impostors)))


def check_target_far(target_far: float, n_impostors: int, strict: bool = True) -> Dict[str, Any]:
    """Verifica se target_far e mensuravel com n_impostores (A8)."""
    if not 0 < target_far < 1:
        raise ValueError("target_far deve estar em (0, 1)")
    minimum = min_resolvable_far(n_impostors)
    ok = bool(target_far >= minimum)
    msg = (
        f"target_far={target_far:.3g} abaixo da resolucao estatistica "
        f"min_resolvable_far={minimum:.3g} com n_impostores={n_impostors}; "
        "zero erros so garante limite superior ~3/n, nao FAR alvo"
    )
    if strict and not ok:
        raise ValueError(msg)
    return {
        "ok": ok,
        "min_resolvable_far": minimum,
        "message": "" if ok else msg,
    }


def _quantile(arr: np.ndarray, q: float) -> float:
    return float(np.percentile(arr, 100 * q)) if arr.size else float("nan")


def timing_summary(times_ms: Iterable[float]) -> Dict[str, float]:
    """Resumo de tempo: n, mediana, IQR e P95 em ms (A6)."""
    arr = np.asarray(list(times_ms), dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "median_ms": float("nan"), "iqr_ms": float("nan"), "p95_ms": float("nan")}
    q25, q75 = _quantile(arr, 0.25), _quantile(arr, 0.75)
    return {"n": int(arr.size), "median_ms": _quantile(arr, 0.5),
            "iqr_ms": q75 - q25, "p95_ms": _quantile(arr, 0.95)}


def operations_summary(by_group: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Consolida FTA, FTE e tempo por grupo com denominadores explicitos (A6).

    FTA = falha de aquisicao de transacao (no_face + skipped_multi_face sobre
    attempts); FTE = falha de enrolamento, so calculada quando ha campo
    ``enrolment_attempts`` e ``enrolment_failures``. Sem dados de enrolamento,
    FTE = NaN com nota em ``fte_note``, nunca confundido com ``no_face``.
    """
    columns = ["group", "attempts", "no_face", "multi_face", "skipped_multi_face",
               "used", "fta", "fte", "median_ms", "iqr_ms", "p95_ms", "fte_note"]
    rows = []
    for group, data in by_group.items():
        attempts = int(data.get("attempts", 0))
        no_face = int(data.get("no_face", 0))
        multi_face = int(data.get("multi_face", 0))
        skipped = int(data.get("skipped_multi_face", 0))
        used = int(data.get("used", 0))
        fta = (no_face + skipped) / attempts if attempts > 0 else float("nan")
        if "enrolment_attempts" in data and "enrolment_failures" in data:
            n_enrol = int(data["enrolment_attempts"])
            fte = int(data["enrolment_failures"]) / n_enrol if n_enrol > 0 else float("nan")
            note = "FTE sobre enrolment_attempts; FTA sobre attempts de transacao"
        else:
            fte = float("nan")
            note = "FTE nao disponivel: ausentes dados de enrolamento; no_face NAO e FTE"
        timing = timing_summary(data.get("times_ms", []))
        rows.append({
            "group": group, "attempts": attempts, "no_face": no_face,
            "multi_face": multi_face, "skipped_multi_face": skipped, "used": used,
            "fta": fta, "fte": fte, "median_ms": timing["median_ms"],
            "iqr_ms": timing["iqr_ms"], "p95_ms": timing["p95_ms"],
            "fte_note": note,
        })
    return pd.DataFrame(rows, columns=columns)


def score_shift_summary(mated_scores: Iterable[float], nonmated_scores: Iterable[float]) -> Dict[str, Any]:
    """Mediana/IQR de mated e non-mated e diferenca com IC bootstrap (A7)."""
    mated = np.asarray(list(mated_scores), dtype=float).ravel()
    nonmated = np.asarray(list(nonmated_scores), dtype=float).ravel()
    mated = mated[np.isfinite(mated)]
    nonmated = nonmated[np.isfinite(nonmated)]

    def _block(arr: np.ndarray) -> Dict[str, float]:
        if arr.size == 0:
            return {"n": 0, "median": float("nan"), "iqr": float("nan"),
                    "q25": float("nan"), "q75": float("nan")}
        q25, q75 = _quantile(arr, 0.25), _quantile(arr, 0.75)
        return {"n": int(arr.size), "median": _quantile(arr, 0.5),
                "iqr": q75 - q25, "q25": q25, "q75": q75}

    m_block, n_block = _block(mated), _block(nonmated)
    diff = m_block["median"] - n_block["median"]
    diff_ci = (float("nan"), float("nan"))
    if mated.size and nonmated.size:
        rng = np.random.default_rng(42)
        diffs = []
        for _ in range(1000):
            a = mated[rng.integers(0, mated.size, size=mated.size)]
            b = nonmated[rng.integers(0, nonmated.size, size=nonmated.size)]
            diffs.append(_quantile(a, 0.5) - _quantile(b, 0.5))
        diff_ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    return {
        "mated": m_block, "nonmated": n_block, "median_diff": diff,
        "median_diff_ci_low": diff_ci[0], "median_diff_ci_high": diff_ci[1],
        "seed": 42,
    }


def det_curve(
    genuine_scores: Iterable[float],
    impostor_scores: Iterable[float],
    clip: float | None = None,
) -> Dict[str, Any]:
    """Curva DET (FAR x FNR) com clipping derivado de n ou explicito (Q1/Q3).

    Sem ``clip`` explicito, usa ``lower = 1/(2*n_impostor)`` para FAR e
    ``upper = 1 - 1/(2*n_genuine)`` para FNR, garantindo ``lower < upper``.
    Nenhuma taxa abaixo do mensuravel e plotada. Retorna ``estimavel=False``
    com ``reason`` quando faltam pares ou os scores sao constantes.
    """
    if clip is not None and not 0 < clip < 0.5:
        raise ValueError("clip deve estar em (0, 0.5) ou None")
    genuine = np.asarray(list(genuine_scores), dtype=float).ravel()
    impostor = np.asarray(list(impostor_scores), dtype=float).ravel()
    genuine = genuine[np.isfinite(genuine)]
    impostor = impostor[np.isfinite(impostor)]
    n_gen, n_imp = int(genuine.size), int(impostor.size)
    empty = {"fpr": np.array([]), "fnr": np.array([]),
             "thresholds": np.array([]), "clipped_points": 0,
             "clip_low": float("nan"), "clip_high": float("nan"),
             "clip_rule": "", "estimavel": False, "reason": ""}
    if n_gen < 1 or n_imp < 1:
        empty["reason"] = f"n_genuine={n_gen} ou n_impostor={n_imp} menor que 1"
        return empty
    if np.all(genuine == genuine[0]) or np.all(impostor == impostor[0]):
        empty["reason"] = "scores constantes: curva DET nao estimavel"
        return empty
    if clip is None:
        clip_low = 1.0 / (2.0 * n_imp)
        clip_high = 1.0 - 1.0 / (2.0 * n_gen)
        if clip_low >= clip_high:
            empty["reason"] = "limites de clipping derivados nao deixam intervalo valido"
            return empty
        clip_rule = (f"derivado de n: FAR >= 1/(2*{n_imp}) = {clip_low:.3g}; "
                     f"FNR <= 1 - 1/(2*{n_gen}) = {clip_high:.6g}")
    else:
        clip_low, clip_high = float(clip), float(1 - clip)
        if clip_low >= clip_high:
            empty["reason"] = "clip explicito nao deixa intervalo valido"
            return empty
        clip_rule = f"clip explicito: taxas 0/1 limitadas a {clip_low:g} / {clip_high:g}"
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones(n_gen), np.zeros(n_imp)])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    if thresholds.size == 0:
        empty["reason"] = "sem limiares finitos"
        return empty
    fnr = 1.0 - tpr
    before = int(np.sum((fpr == 0) | (fpr == 1) | (fnr == 0) | (fnr == 1)))
    fpr_c = np.clip(fpr, clip_low, clip_high)
    fnr_c = np.clip(fnr, clip_low, clip_high)
    return {"fpr": fpr_c, "fnr": fnr_c, "thresholds": thresholds,
            "clipped_points": before, "clip_low": clip_low, "clip_high": clip_high,
            "clip_rule": clip_rule, "estimavel": True, "reason": ""}
