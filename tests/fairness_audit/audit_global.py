"""Teste 1: Auditoria de desempenho global (ISO/IEC 19795-6:2012)."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# raiz do repo: .../tcc-reconhecimento-facial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import get_embedder, resolve_device
from src.evaluation import FaceComparator
from src.preprocessing import load_image
from tests.fairness_audit.common import effective_device, extract_embeddings, multi_face_parser
from tests.fairness_audit.metrics import compute_eer, compute_roc, compute_far_frr
from tests.fairness_audit.data_loader import DemographicDataset


def main():
    parser = argparse.ArgumentParser(description="Auditoria global de desempenho.")
    parser.add_argument("--csv", required=True, help="CSV com image_path, identity, demographic_group")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--output", default="results/fairness_audit/global_report")
    parser.add_argument("--model", default="auraface", help="Modelo: auraface ou arcface")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help="cpu/cuda/auto para ambos os modelos.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente da amostragem de pares")
    # Comentário humano do Thiago em audit_global.py:27: manter a detecção de
    # maior confidence (det_score); desempate por área da bbox XYXY.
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
        print("Nenhum par válido.")
        return

    comparator = FaceComparator()
    sims = [comparator.cosine_similarity(embeddings[r["path1"]], embeddings[r["path2"]]) for _, r in pairs_df.iterrows()]
    pairs_df["similarity"] = sims

    genuine = pairs_df[pairs_df["label"] == 1]["similarity"].values
    impostor = pairs_df[pairs_df["label"] == 0]["similarity"].values
    eer, eer_thr = compute_eer(genuine, impostor)
    fpr, tpr, _, auc_val = compute_roc(genuine, impostor)
    far, frr = compute_far_frr(genuine, impostor, eer_thr)

    print(f"EER: {eer:.4f} (threshold: {eer_thr:.4f})")
    print(f"FAR @ EER: {far:.4f} | FRR @ EER: {frr:.4f} | AUC: {auc_val:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_val:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FAR")
    plt.ylabel("1 - FRR")
    plt.title("Curva ROC - Global")
    plt.legend()
    plt.grid(True)
    plt.savefig(out.parent / f"{out.name}_roc.png")
    plt.close()

    pd.DataFrame(
        [{
            "eer": eer,
            "eer_threshold": eer_thr,
            "far_at_eer": far,
            "frr_at_eer": frr,
            "auc": auc_val,
            "model": args.model,
            "device": device_info,
            "multi_face_policy": args.multi_face_policy,
            "extract_no_face": extract_stats["no_face"],
            "extract_multi_face": extract_stats["multi_face"],
            "extract_skipped_multi_face": extract_stats["skipped_multi_face"],
            "extract_used": extract_stats["used"],
        }]
    ).to_csv(out.parent / f"{out.name}_metrics.csv", index=False)
    with open(out.parent / f"{out.name}_run_info.txt", "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}\ndevice: {device_info}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
    print(f"Relatório salvo em {out.parent / (out.name + '_*')}")


if __name__ == "__main__":
    main()
