"""Teste 2: Auditoria de fairness por grupo demográfico (ISO/IEC 19795-10:2024)."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
from tests.fairness_audit.metrics import compute_far_frr, compute_eer, fairness_disparity
from tests.fairness_audit.data_loader import DemographicDataset


def main():
    parser = argparse.ArgumentParser()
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
    # Padrão: manter a detecção de maior confidence (det_score), desempate por área.
    multi_face_parser(parser, default="confidence")
    args = parser.parse_args()

    dataset = DemographicDataset(args.csv, args.base_dir)
    pairs_df = dataset.generate_pairs(genuine_per_identity=2, impostor_per_identity=2, seed=args.seed)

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
    pairs_df["similarity"] = [comparator.cosine_similarity(embeddings[r["path1"]], embeddings[r["path2"]]) for _, r in pairs_df.iterrows()]

    genuine_all = pairs_df[pairs_df["label"] == 1]["similarity"].values
    impostor_all = pairs_df[pairs_df["label"] == 0]["similarity"].values
    eer_global, eer_thr_global = compute_eer(genuine_all, impostor_all)
    threshold = args.threshold if args.threshold is not None else eer_thr_global
    print(f"Threshold: {threshold:.4f} (EER global: {eer_global:.4f})")

    metrics = {}
    for group in pair_groups(pairs_df):
        subset = pairs_df[pair_group_mask(pairs_df, group)]
        g = subset[subset["label"] == 1]["similarity"].values
        i = subset[subset["label"] == 0]["similarity"].values
        if len(g) == 0 or len(i) == 0:
            continue
        far, frr = compute_far_frr(g, i, threshold)
        eer_g, _ = compute_eer(g, i)
        metrics[group] = {"FAR": far, "FRR": frr, "EER": eer_g, "n_genuine": len(g), "n_impostor": len(i)}

    if not metrics:
        print("Sem métricas válidas.")
        return

    df_metrics = pd.DataFrame.from_dict(metrics, orient="index")
    df_metrics["device"] = device_info
    df_metrics["multi_face_policy"] = args.multi_face_policy
    print(df_metrics)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(out.parent / f"{out.name}_metrics.csv")

    far_disp = fairness_disparity({g: m["FAR"] for g, m in metrics.items()})
    frr_disp = fairness_disparity({g: m["FRR"] for g, m in metrics.items()})
    eer_disp = fairness_disparity({g: m["EER"] for g, m in metrics.items()})
    print("\nDisparidade FAR:", far_disp)
    print("Disparidade FRR:", frr_disp)
    print("Disparidade EER:", eer_disp)

    with open(out.parent / f"{out.name}_disparities.txt", "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}\ndevice: {device_info}\nthreshold: {threshold}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
        f.write("impostor_group_rule: impostores cruzados atribuídos a group1 e group2 (RC9)\n")
        f.write(f"FAR disparity: {far_disp}\nFRR disparity: {frr_disp}\nEER disparity: {eer_disp}\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, ["FAR", "FRR", "EER"]):
        sns.barplot(x=list(metrics.keys()), y=[m[metric] for m in metrics.values()], ax=ax)
        ax.set_title(f"{metric} por grupo")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out.parent / f"{out.name}_barplots.png")
    plt.close()
    print(f"Gráficos salvos em {out.parent / (out.name + '_barplots.png')}")


if __name__ == "__main__":
    main()
