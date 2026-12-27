"""Teste 2: Auditoria tecnológica por grupo demográfico (conceitos ISO/IEC 19795-10:2024).

Avaliação de pares estáticos fora de linha, NÃO conforme a ISO/IEC 19795-10:2024.
FMR intra-grupo (diagonal) é separado de FMR inter-grupo (fora da diagonal),
corrigindo a regra RC9 que misturava ambos.
"""

import argparse
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# raiz do repo: .../tcc-reconhecimento-facial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import get_embedder, resolve_device
from src.evaluation import FaceComparator
from src.preprocessing import load_image
from tests.fairness_audit.common import (
    effective_device,
    extract_embeddings,
    multi_face_parser,
    pair_group_mask,
    pair_groups,
)
from tests.fairness_audit.metrics import (
    within_group_impostor_mask,
    bootstrap_metric_ci,
    compute_eer,
    det_curve,
    fairness_disparity,
    fmr_matrix,
    fnmr_by_group,
    gini,
    min_resolvable_far,
    mxog,
    score_shift_summary,
    wilson_interval,
)
from tests.fairness_audit.fairness_plots import (
    plot_det_by_group,
    plot_fmr_confusion_heatmap,
    plot_forest_ci,
    plot_score_distributions,
    plot_threshold_curves,
)
from tests.fairness_audit.data_loader import DemographicDataset


def extra_demographic_columns(pairs_df: pd.DataFrame, requested: str | None) -> list[str]:
    """Valida colunas extras do CSV para interseccionalidade."""
    if not requested:
        return []
    cols = [c.strip() for c in requested.split(",") if c.strip()]
    missing = [c for c in cols if c not in pairs_df.columns]
    if missing:
        raise ValueError(f"Colunas demográficas extras ausentes no CSV: {missing}")
    return cols


def package_versions() -> str:
    import matplotlib as mpl
    import sklearn
    items = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": mpl.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        import seaborn as sns
        items["seaborn"] = sns.__version__
    except ImportError:
        pass
    try:
        import onnxruntime as ort
        items["onnxruntime"] = ort.__version__
    except ImportError:
        pass
    return ", ".join(f"{k}={v}" for k, v in items.items())


def main():
    parser = argparse.ArgumentParser(description="Auditoria demográfica tecnológica (conceitos 19795-10).")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--output", default="results/fairness_audit/demographic_report")
    parser.add_argument("--threshold", type=float, default=None, help="Se omitido, usa EER global.")
    parser.add_argument("--model", default="auraface", help="Modelo: auraface ou arcface")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help="cpu/cuda/auto para ambos os modelos.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente da amostragem de pares")
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="Semente do bootstrap para IC de 95 por cento")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Amostras bootstrap para IC de 95 por cento")
    parser.add_argument("--label-provenance", default="nao_informada", help="Origem declarada dos rótulos")
    parser.add_argument("--threshold-policy", default="unico_global", help="Política de gestão de limiares")
    parser.add_argument("--target-far", type=float, default=1e-4, help="FAR alvo para a curva de limiares")
    parser.add_argument("--demographic-columns", default=None, help="Colunas extras do CSV (separadas por vírgula)")
    # Padrão: manter a detecção de maior confidence (det_score), desempate por área.
    multi_face_parser(parser, default="confidence")
    args = parser.parse_args()

    dataset = DemographicDataset(args.csv, args.base_dir)
    pairs_df = dataset.generate_pairs(genuine_per_identity=2, impostor_per_identity=2, seed=args.bootstrap_seed)
    extra_cols = extra_demographic_columns(dataset.df, args.demographic_columns)
    dataset.df["_row_key"] = dataset.df["image_path"].astype(str)
    for col in extra_cols:
        lookup = dataset.df.set_index("_row_key")[col]
        pairs_df[col + "1"] = pairs_df["path1"].astype(str).map(lookup)
        pairs_df[col + "2"] = pairs_df["path2"].astype(str).map(lookup)
        pairs_df["demographic_group"] = pairs_df.apply(
            lambda r: (
                f"{r['group1']}|{r[col + '1']}/{r['group2']}|{r[col + '2']}"
                if col == extra_cols[0] else r["demographic_group"]
            ),
            axis=1,
        )

    all_paths = pd.concat([pairs_df["path1"], pairs_df["path2"]]).unique().tolist()
    ctx_id, providers = resolve_device(args.device)
    extractor = get_embedder(args.model, ctx_id=ctx_id, providers=providers)
    device_info = effective_device(extractor, args)
    embeddings, extract_stats = extract_embeddings(extractor, all_paths, args.multi_face_policy, load_image)
    print(f"Extração: {extract_stats} (policy multi-face={args.multi_face_policy})")

    valid = [row for _, row in pairs_df.iterrows() if row["path1"] in embeddings and row["path2"] in embeddings]
    pairs_df = pd.DataFrame(valid)
    if pairs_df.empty:
        print("Sem pares válidos.")
        return

    comparator = FaceComparator()
    pairs_df["similarity"] = [
        comparator.cosine_similarity(embeddings[r["path1"]], embeddings[r["path2"]])
        for _, r in pairs_df.iterrows()
    ]
    pairs_df["label"] = pairs_df["label"].astype(int)

    genuine_all = pairs_df[pairs_df["label"] == 1]["similarity"].to_numpy()
    impostor_all = pairs_df[pairs_df["label"] == 0]["similarity"].to_numpy()
    eer_global, eer_thr_global = compute_eer(genuine_all, impostor_all)
    threshold = args.threshold if args.threshold is not None else eer_thr_global
    print(f"Threshold: {threshold:.4f} (EER global: {eer_global:.4f})")

    groups = pair_groups(pairs_df)
    within_mask = within_group_impostor_mask(pairs_df)
    n_imp_global = int(((pairs_df["label"] == 0) & within_mask).sum())
    min_far = min_resolvable_far(n_imp_global, alpha=0.05)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.name
    scores_cols = ["group1", "group2", "label", "similarity"]
    if extra_cols:
        for col in extra_cols:
            scores_cols += [col + "1", col + "2"]
    pairs_df[scores_cols].to_csv(out.parent / f"{prefix}_scores.csv", index=False)

    # Matriz FMR intra-grupo (diagonal) vs inter-grupo (fora da diagonal)
    fmr_df = fmr_matrix(pairs_df, threshold, alpha=0.05)
    fmr_df.to_csv(out.parent / f"{prefix}_fmr_matrix.csv", index=False)
    fnmr_df = fnmr_by_group(pairs_df, threshold, alpha=0.05)

    ci_rows = []
    metrics = {}
    curves = {}
    sample_sizes = {}
    mated_scores = {}
    nonmated_scores = {}
    shift_rows = []

    for group in groups:
        subset = pairs_df[pair_group_mask(pairs_df, group)]
        g = subset[subset["label"] == 1]["similarity"].to_numpy()
        i = subset[subset["label"] == 0]["similarity"].to_numpy()
        if len(g) == 0 or len(i) == 0:
            continue
        diag = fmr_df[(fmr_df["group1"] == group) & (fmr_df["group2"] == group)]
        fmr_intra = float(diag["fmr"].iloc[0]) if len(diag) else float("nan")
        fmr_intra_low = float(diag["fmr_ci_low"].iloc[0]) if len(diag) else float("nan")
        fmr_intra_high = float(diag["fmr_ci_high"].iloc[0]) if len(diag) else float("nan")
        cross = fmr_df[((fmr_df["group1"] == group) | (fmr_df["group2"] == group)) & (fmr_df["group1"] != fmr_df["group2"])]
        fmr_inter_imp = int(cross["n_imp"].sum()) if len(cross) else 0
        fmr_inter_fa = int(round((cross["fmr"] * cross["n_imp"]).sum())) if len(cross) else 0
        fmr_inter = fmr_inter_fa / fmr_inter_imp if fmr_inter_imp else float("nan")

        fnmr_row = fnmr_df[fnmr_df["group"].astype(str) == group]
        fnmr_intra = float(fnmr_row["fnmr"].iloc[0]) if len(fnmr_row) else float("nan")
        fnmr_low = float(fnmr_row["ci_low"].iloc[0]) if len(fnmr_row) else float("nan")
        fnmr_high = float(fnmr_row["ci_high"].iloc[0]) if len(fnmr_row) else float("nan")
        eer_g, eer_thr_g = compute_eer(g, i)
        # FAR/FRR legados (incluem intra+inter) mantidos apenas para referência
        far_all = float(np.mean(i >= threshold))
        frr_all = float(np.mean(g < threshold))

        metrics[group] = {
            "FMR_intra": fmr_intra,
            "FMR_intra_ci_low": fmr_intra_low,
            "FMR_intra_ci_high": fmr_intra_high,
            "FMR_inter": fmr_inter,
            "FNMR_intra": fnmr_intra,
            "FNMR_intra_ci_low": fnmr_low,
            "FNMR_intra_ci_high": fnmr_high,
            "FAR_all_intra_plus_inter": far_all,
            "FRR_all_intra_plus_inter": frr_all,
            "EER": eer_g,
            "eer_threshold": eer_thr_g,
            "n_genuine": len(g),
            "n_impostor_intra": int(((subset["label"] == 0) & (within_mask.loc[subset.index])).sum()),
            "n_impostor_total": len(i),
        }
        for name, point, low, high, n in [
            ("FMR_intra", fmr_intra, fmr_intra_low, fmr_intra_high, metrics[group]["n_impostor_intra"]),
            ("FNMR_intra", fnmr_intra, fnmr_low, fnmr_high, len(g)),
            ("EER", eer_g, float("nan"), float("nan"), len(pairs_df[pair_group_mask(pairs_df, group)])),
        ]:
            ci_rows.append({
                "metric": name, "group": group, "point": point,
                "ci_low": low, "ci_high": high, "n": n, "seed": args.bootstrap_seed,
            })
        curves[group] = det_curve(g, i)
        sample_sizes[group] = (len(g), len(i))
        mated_scores[group] = g
        nonmated_scores[group] = i
        shift = score_shift_summary(g, i)
        shift_rows.append({"group": group, **shift})

    if not metrics:
        print("Sem métricas válidas.")
        return

    # Wilson para proporções por grupo quando aplicável, e bootstrap por sujeito
    for group, m in metrics.items():
        subset = pairs_df[pair_group_mask(pairs_df, group)]
        g = subset[subset["label"] == 1]["similarity"].to_numpy()
        wi_low, wi_high = wilson_interval(int(np.sum(g < threshold)), len(g), alpha=0.05)
        ci_rows.append({
            "metric": "FNMR_wilson", "group": group,
            "point": m["FNMR_intra"], "ci_low": wi_low, "ci_high": wi_high,
            "n": len(g), "seed": args.bootstrap_seed,
        })
    # IC bootstrap por sujeito/identidade via scores_by_subject (DEV1)
    def identity_key(path: str) -> str:
        name = Path(str(path)).stem
        for sep in ("_", "-", "."):
            if sep in name:
                return name.rsplit(sep, 1)[0]
        return name

    by_subject: dict[str, list[float]] = {}
    for _, r in pairs_df.iterrows():
        key = identity_key(r["path1"])
        by_subject.setdefault(key, []).append(float(r["similarity"]))
    scores_by_subject = {k: np.asarray(v, dtype=float) for k, v in by_subject.items()}
    for name, func in [
        ("FMR_intra_global", lambda pooled: float(np.mean(pooled >= threshold))),
        ("FNMR_intra_global", lambda pooled: float(np.mean(pooled < threshold))),
    ]:
        try:
            low, high = bootstrap_metric_ci(
                scores_by_subject, func, n_bootstrap=args.n_bootstrap, alpha=0.05, seed=args.bootstrap_seed
            )
        except (TypeError, ValueError):
            low, high = float("nan"), float("nan")
        ci_rows.append({
            "metric": name, "group": "global", "point": float("nan"),
            "ci_low": low, "ci_high": high, "n": len(pairs_df), "seed": args.bootstrap_seed,
        })
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(out.parent / f"{prefix}_ci.csv", index=False)

    df_metrics = pd.DataFrame.from_dict(metrics, orient="index")
    df_metrics["device"] = device_info
    df_metrics["multi_face_policy"] = args.multi_face_policy
    df_metrics["threshold"] = threshold
    df_metrics["label_provenance"] = args.label_provenance
    df_metrics["threshold_policy"] = args.threshold_policy
    df_metrics["seed"] = args.bootstrap_seed
    df_metrics.to_csv(out.parent / f"{prefix}_metrics.csv")

    pd.DataFrame(shift_rows).to_csv(out.parent / f"{prefix}_score_shift.csv", index=False)

    # Disparidades sem inf: FPD (FMR intra) e FND (FNMR intra), com IC bootstrap
    fmr_by_group = {g: m["FMR_intra"] for g, m in metrics.items()}
    fnmr_by_group_vals = {g: m["FNMR_intra"] for g, m in metrics.items()}
    far_disp = fairness_disparity(fmr_by_group)
    frr_disp = fairness_disparity(fnmr_by_group_vals)
    eer_disp = fairness_disparity({g: m["EER"] for g, m in metrics.items()})
    print("Disparidade FMR intra:", far_disp)
    print("Disparidade FNMR intra:", frr_disp)
    print("Disparidade EER:", eer_disp)

    def disparity_ci(metric_by_group: dict, denominators: dict, n_bootstrap: int, seed: int) -> dict:
        """IC 95% de diferença e razão por bootstrap binomial estratificado por grupo."""
        groups_list = list(metric_by_group)
        rng = np.random.default_rng(seed)
        diffs, ratios = [], []
        p = np.clip(np.array([metric_by_group[g] for g in groups_list], dtype=float), 0.0, 1.0)
        ns = np.array([denominators[g] for g in groups_list], dtype=float)
        for _ in range(n_bootstrap):
            sim = rng.binomial(ns.astype(int), p) / np.maximum(ns, 1.0)
            diffs.append(float(np.max(sim) - np.min(sim)))
            ratios.append(float(np.max(sim) / np.min(sim)) if np.min(sim) > 0 else float("nan"))
        def q(arr, pct):
            clean = np.array([x for x in arr if np.isfinite(x)])
            return float(np.percentile(clean, pct)) if clean.size else float("nan")
        return {
            "diff_ci_low": q(diffs, 2.5), "diff_ci_high": q(diffs, 97.5),
            "ratio_ci_low": q(ratios, 2.5), "ratio_ci_high": q(ratios, 97.5),
        }

    disp_rows = []
    for label, disp, by_group in [
        ("FP", far_disp, fmr_by_group),
        ("FN", frr_disp, fnmr_by_group_vals),
    ]:
        denom = (
            {g: m["n_impostor_intra"] for g, m in metrics.items()}
            if label == "FP" else {g: m["n_genuine"] for g, m in metrics.items()}
        )
        ci_d = disparity_ci(by_group, denom, args.n_bootstrap, args.bootstrap_seed)
        disp_rows.append({
            "metric": label,
            "max_group": disp["max_group"], "min_group": disp["min_group"],
            "fp_diff" if label == "FP" else "fn_diff": disp["difference"],
            "fp_ratio" if label == "FP" else "fn_ratio": disp["ratio"],
            "diff_ci_low": ci_d["diff_ci_low"], "diff_ci_high": ci_d["diff_ci_high"],
            "ratio_ci_low": ci_d["ratio_ci_low"], "ratio_ci_high": ci_d["ratio_ci_high"],
        })
    df_disp = pd.DataFrame(disp_rows)
    df_disp.to_csv(out.parent / f"{prefix}_disparities.csv", index=False)

    # Equitabilidade >2 grupos: Gini, MXOG e média geométrica (sem zeros/inf)
    for label, values in [("FMR_intra", fmr_by_group), ("FNMR_intra", fnmr_by_group_vals)]:
        arr = np.array(list(values.values()), dtype=float)
        mx = mxog(arr, zero_policy="next_detectable")
        df_eq = pd.DataFrame([{
            "metric": label,
            "gini": gini(arr),
            "mxog": mx["mxog"],
            "geometric_mean": mx["geometric_mean"],
            "zero_policy": mx["zero_policy"],
            "n_zeros": mx["n_zeros"],
            "n_groups": len(arr),
        }])
        df_eq.to_csv(out.parent / f"{prefix}_{label}_equitability.csv", index=False)
        if label == "FMR_intra":
            df_eq.to_csv(out.parent / f"{prefix}_equitability.csv", index=False)

    with open(out.parent / f"{prefix}_disparities.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao tecnologica de pares estaticos; NAO conforme ISO/IEC 19795-10:2024\n")
        f.write(f"model: {args.model}\ndevice: {device_info}\nthreshold: {threshold}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
        f.write(f"seed: {args.bootstrap_seed}\nlabel_provenance: {args.label_provenance}\n")
        f.write(f"threshold_policy: {args.threshold_policy}\n")
        f.write("impostor_group_rule: diagonal=FMR intra-grupo; fora da diagonal=FMR inter-grupo (correcao RC9)\n")
        f.write("disparity_rule: max-min e max/min sem inf; razao nao estimavel quando min=0\n")
        f.write(f"FMR intra disparity: {far_disp}\nFNMR intra disparity: {frr_disp}\nEER disparity: {eer_disp}\n")

    # 5 gráficos P0
    plot_det_by_group(
        curves=curves,
        sample_sizes=sample_sizes,
        out_path=out.parent / f"{prefix}_det.png",
        title=f"DET por grupo - {args.model} ({device_info})",
        threshold_markers={g: threshold for g in curves},
    )
    scores_long = []
    for group in groups:
        sub = pairs_df[pair_group_mask(pairs_df, group)]
        for label in (1, 0):
            vals = sub[sub["label"] == label]["similarity"].to_numpy()
            for v in vals:
                scores_long.append({"group": group, "label": label, "similarity": float(v)})
    plot_score_distributions(
        pd.DataFrame(scores_long),
        threshold,
        out.parent / f"{prefix}_score_distributions.png",
        title=f"Distribuicao de scores - limiar {threshold:.4f}",
    )
    forest_rows = []
    for _, r in df_ci.iterrows():
        if np.isfinite(r["ci_low"]) and np.isfinite(r["ci_high"]):
            forest_rows.append({
                "metric": f"{r['metric']}",
                "group": r["group"],
                "point": r["point"] if np.isfinite(r["point"]) else (r["ci_low"] + r["ci_high"]) / 2,
                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "n": r["n"],
            })
    for _, r in df_disp.iterrows():
        if np.isfinite(r["diff_ci_low"]) and np.isfinite(r["diff_ci_high"]):
            forest_rows.append({
                "metric": f"{r['metric']}_diff", "group": "max-min",
                "point": r["fp_diff" if r["metric"] == "FP" else "fn_diff"],
                "ci_low": r["diff_ci_low"], "ci_high": r["diff_ci_high"], "n": "",
            })
        if np.isfinite(r["ratio_ci_low"]) and np.isfinite(r["ratio_ci_high"]):
            forest_rows.append({
                "metric": f"{r['metric']}_ratio", "group": "max/min",
                "point": r["fp_ratio" if r["metric"] == "FP" else "fn_ratio"],
                "ci_low": r["ratio_ci_low"], "ci_high": r["ratio_ci_high"], "n": "",
            })
    plot_forest_ci(
        pd.DataFrame(forest_rows),
        out.parent / f"{prefix}_forest_ci.png",
        title="Intervalos de confianca 95% (bootstrap / Wilson)",
    )
    plot_fmr_confusion_heatmap(
        fmr_df,
        out.parent / f"{prefix}_confusion_heatmap.png",
        title=f"FMR group1 x group2 (limiar {threshold:.4f})",
    )
    plot_threshold_curves(
        pairs_df[["group1", "group2", "label", "similarity"]],
        args.target_far,
        n_imp_global,
        out.parent / f"{prefix}_threshold_curves.png",
        title=f"FAR/FRR vs limiar (alvo {args.target_far:g})",
    )

    with open(out.parent / f"{prefix}_run_info.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao tecnologica de pares estaticos offline; NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024\n")
        f.write(f"model: {args.model}\ndevice: {device_info}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
        f.write(f"seed: {args.bootstrap_seed}\nn_bootstrap: {args.n_bootstrap}\n")
        f.write(f"label_provenance: {args.label_provenance}\nthreshold_policy: {args.threshold_policy}\n")
        f.write(f"threshold: {threshold}\ntarget_far: {args.target_far}\n")
        f.write(f"demographic_columns_extras: {extra_cols}\n")
        f.write(f"n_pares: {len(pairs_df)}\nn_impostores_intra_grupo: {n_imp_global}\n")
        f.write(f"min_resolvable_far: {min_far}\nupper_95_bound_at_zero: {min_far}\n")
        f.write("impostor_group_rule: diagonal=FMR intra-grupo (equidade); fora diagonal=FMR inter-grupo\n")
        f.write("nota_demografia: nao inferir demografia da face (19795-10 5.2.1); differential performance != discriminacao\n")
        f.write(f"versoes: {package_versions()}\n")
    print(f"Relatório salvo em {out.parent / (prefix + '_*')}")


if __name__ == "__main__":
    main()
