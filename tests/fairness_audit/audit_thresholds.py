"""Teste 3: Thresholds por grupo para um FAR alvo (conceitos ISO/IEC 19795-10:2024).

Avaliação tecnológica de pares estáticos; falha explicitamente quando o alvo
está abaixo da resolução estatística da amostra (~3/n_impostores).
"""

import argparse
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
    bootstrap_pairs_ci,
    check_target_far,
    min_resolvable_far,
    within_group_impostor_mask,
)
from tests.fairness_audit.fairness_plots import plot_threshold_curves
from tests.fairness_audit.data_loader import DemographicDataset


def find_threshold_for_far(impostor_scores: np.ndarray, target_far: float) -> float:
    """Menor threshold que garante FAR <= target_far."""
    sorted_scores = np.sort(impostor_scores)[::-1]
    n = len(sorted_scores)
    k = int(np.floor(target_far * n))
    if k >= n:
        return float(sorted_scores[-1]) - 1e-6
    if k == 0:
        return float(sorted_scores[0]) + 1e-6
    return float(sorted_scores[k - 1])


def threshold_bootstrap_ci(
    pairs_df: pd.DataFrame,
    target_far: float,
    within: pd.Series,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """IC do limiar reamostrando identidades do CSV (identity1/identity2)."""
    def statistic(genuine: np.ndarray, impostor: np.ndarray) -> float:
        # Somente impostores entram na calibracao do limiar; genuine e ignorado
        # mas exigido pela assinatura de bootstrap_pairs_ci.
        if impostor.size == 0:
            raise ValueError("sem impostores intra-grupo na amostra")
        return find_threshold_for_far(impostor, target_far)

    return bootstrap_pairs_ci(
        pairs_df,
        statistic,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        seed=seed,
        impostor_mask=within.loc[pairs_df.index],
    )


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
    return ", ".join(f"{k}={v}" for k, v in items.items())


def main():
    parser = argparse.ArgumentParser(description="Thresholds por grupo com checagem de resolução estatística.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--target-far", type=float, default=1e-4)
    parser.add_argument("--output", default="results/fairness_audit/threshold_report")
    parser.add_argument("--model", default="auraface", help="Modelo: auraface ou arcface")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help="cpu/cuda/auto para ambos os modelos.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente da amostragem de pares e bootstrap")
    parser.add_argument("--n-bootstrap", type=int, default=500, help="Amostras bootstrap para IC do limiar")
    parser.add_argument("--allow-unresolvable", action="store_true", help="Avisar em vez de falhar quando target_far < ~3/n")
    parser.add_argument("--label-provenance", default="nao_informada", help="Origem declarada dos rótulos")
    parser.add_argument("--threshold-policy", default="unico_global", help="Política de gestão de limiares")
    # Padrão: manter a detecção de maior confidence (det_score), desempate por área.
    multi_face_parser(parser, default="confidence")
    args = parser.parse_args()

    dataset = DemographicDataset(args.csv, args.base_dir)
    # Mais impostores para estimar FAR com precisão
    pairs_df = dataset.generate_pairs(genuine_per_identity=2, impostor_per_identity=5, seed=args.seed)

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
    within = within_group_impostor_mask(pairs_df)
    n_imp_global = int(((pairs_df["label"] == 0) & within).sum())
    min_far = min_resolvable_far(n_imp_global, alpha=0.05)

    # Conferência global é informativa; a resolução que vale é a de cada grupo,
    # pois os limiares são calibrados por grupo (PR 7).
    resolution = check_target_far(args.target_far, n_imp_global, strict=False)
    resolvable = bool(resolution["ok"])
    if not resolvable:
        print(f"AVISO global: target_far={args.target_far:g} abaixo da resolução (~{min_far:g} com n_impostores={n_imp_global}); "
              "resultados apenas ilustrativos.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.name
    pairs_df[["group1", "group2", "identity1", "identity2", "label", "similarity"]].to_csv(
        out.parent / f"{prefix}_scores.csv", index=False
    )

    thresholds = {}
    for group in pair_groups(pairs_df):
        subset = pairs_df[pair_group_mask(pairs_df, group)]
        impostor = subset[(subset["label"] == 0) & within.loc[subset.index]]["similarity"].to_numpy()
        genuine = subset[subset["label"] == 1]["similarity"].to_numpy()
        if len(impostor) == 0 or len(genuine) == 0:
            continue
        group_min_far = min_resolvable_far(len(impostor), alpha=0.05)
        group_resolution = check_target_far(
            args.target_far, len(impostor), strict=not args.allow_unresolvable
        )
        if not group_resolution["ok"]:
            print(f"AVISO grupo {group}: target_far={args.target_far:g} abaixo da resolução "
                  f"(~{group_min_far:g} com n_impostores={len(impostor)}); resultados apenas ilustrativos.")
        t = find_threshold_for_far(impostor, args.target_far)
        frr = float(np.mean(genuine < t))
        far_real = float(np.mean(impostor >= t))
        low, high = threshold_bootstrap_ci(
            subset, args.target_far, within, n_bootstrap=args.n_bootstrap, seed=args.seed
        )
        thresholds[group] = {
            "group": group,
            "threshold": t,
            "threshold_ci_low": low,
            "threshold_ci_high": high,
            "frr_at_threshold": frr,
            "far_at_threshold": far_real,
            "n_genuine": len(genuine),
            "n_impostores_intra": len(impostor),
            "min_resolvable_far": group_min_far,
            "target_far_resolvavel": bool(group_resolution["ok"]),
            "device": device_info,
            "multi_face_policy": args.multi_face_policy,
        }

    if not thresholds:
        print("Sem dados de impostores.")
        return

    df_thr = pd.DataFrame(list(thresholds.values()))
    print(f"Thresholds para FAR <= {args.target_far} (resolução ~{min_far:g}):")
    print(df_thr[["group", "threshold", "frr_at_threshold", "threshold_ci_low", "threshold_ci_high"]])
    df_thr.to_csv(out.parent / f"{prefix}_thresholds.csv", index=False)

    with open(out.parent / f"{prefix}_run_info.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao tecnologica de pares estaticos offline; NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024\n")
        f.write(f"model: {args.model}\ndevice: {device_info}\ntarget_far: {args.target_far}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
        f.write(f"seed: {args.seed}\nn_bootstrap: {args.n_bootstrap}\n")
        f.write(f"label_provenance: {args.label_provenance}\nthreshold_policy: {args.threshold_policy}\n")
        f.write(f"n_pares: {len(pairs_df)}\nn_impostores_intra_grupo: {n_imp_global}\n")
        f.write(f"min_resolvable_far: {min_far}\nupper_95_bound_at_zero: {min_far}\n")
        f.write(f"target_far_resolvavel_global: {resolvable}\nallow_unresolvable: {args.allow_unresolvable}\n")
        f.write(f"check_target_far_global: {resolution}\n")
        f.write("check_target_far_rule: resolucao verificada por grupo (n_impostores_intra de cada grupo)\n")
        f.write("impostor_group_rule: apenas pares intra-grupo para calibrar FMR (correcao RC9)\n")
        f.write(f"versoes: {package_versions()}\n")

    threshold_frame = pd.concat(
        [pairs_df[pairs_df["label"] == 1], pairs_df[within & (pairs_df["label"] == 0)]]
    )
    plot_threshold_curves(
        threshold_frame[["group1", "group2", "label", "similarity"]],
        args.target_far,
        n_imp_global,
        out.parent / f"{prefix}_threshold_curves.png",
        title=f"FAR/FRR vs limiar (alvo {args.target_far:g}, resolucao ~{min_far:g})",
    )
    print(f"Relatório salvo em {out.parent / (prefix + '_*')}")


if __name__ == "__main__":
    main()
