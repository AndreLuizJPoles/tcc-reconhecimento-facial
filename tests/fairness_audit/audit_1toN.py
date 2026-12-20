"""Teste 4: Identificação 1:N por grupo demográfico."""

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
from src.gallery import FaceGallery, GalleryRecord
from src.preprocessing import load_image


def build_gallery_from_csv(csv_path, base_dir, extractor, multi_face_policy: str):
    """Monta galeria a partir de CSV.

    Política para multi-face (RC11, explícita): 'largest' (padrão) usa a maior
    detecção (bbox), 'skip' ignora a imagem, 'error' aborta. Sempre registrado.
    """
    df = pd.read_csv(csv_path)
    required = {"image_path", "identity", "demographic_group"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV deve conter {required}")
    base_dir = Path(base_dir) if base_dir else Path(".")

    records = []
    stats = {"no_face": 0, "multi_face": 0, "used": 0}
    for _, row in df.iterrows():
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = base_dir / path
        img = load_image(path)
        dets = extractor.extract(img)
        if not dets:
            stats["no_face"] += 1
            continue
        if len(dets) > 1:
            stats["multi_face"] += 1
            if multi_face_policy == "error":
                raise ValueError(f"Multi-face detectado em {path} (policy=error)")
            if multi_face_policy == "skip":
                continue
            # largest: escolhe a maior bbox (área)
            dets = [max(dets, key=lambda d: float((d.bbox[2]) * (d.bbox[3])))]
        d = dets[0]
        records.append(
            GalleryRecord(
                identity=row["identity"],
                image_path=str(path),
                embedding=d.embedding,
                bbox=d.bbox,
                det_score=d.det_score,
            )
        )
        stats["used"] += 1
    return FaceGallery(records), stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery-csv", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--output", default="results/fairness_audit/1toN_report")
    parser.add_argument("--model", default="auraface", help="Modelo: auraface ou arcface")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help="cpu/cuda/auto para ambos os modelos.",
    )
    parser.add_argument(
        "--multi-face-policy",
        choices=["largest", "skip", "error"],
        default="largest",
        help="Política explícita para multi-face: largest|skip|error (registrada).",
    )
    args = parser.parse_args()

    ctx_id, providers = resolve_device(args.device)
    extractor = get_embedder(args.model, ctx_id=ctx_id, providers=providers)
    gallery, gallery_stats = build_gallery_from_csv(
        args.gallery_csv, args.base_dir, extractor, args.multi_face_policy
    )
    if not gallery.records:
        print("Galeria vazia.")
        return
    print(f"Galeria: {gallery_stats} (policy multi-face={args.multi_face_policy})")

    comparator = FaceComparator(threshold=args.threshold)
    df_query = pd.read_csv(args.query_csv)
    base_dir = Path(args.base_dir) if args.base_dir else Path(".")
    gallery_identities = {r.identity for r in gallery.records}

    results = []
    query_stats = {"no_face": 0, "multi_face": 0, "used": 0, "skipped_multi_face": 0}
    for _, row in df_query.iterrows():
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = base_dir / path
        img = load_image(path)
        dets = extractor.extract(img)
        if not dets:
            query_stats["no_face"] += 1
            continue
        if len(dets) > 1:
            query_stats["multi_face"] += 1
            if args.multi_face_policy == "error":
                raise ValueError(f"Multi-face detectado na query {path} (policy=error)")
            if args.multi_face_policy == "skip":
                query_stats["skipped_multi_face"] += 1
                continue
            dets = [max(dets, key=lambda d: float((d.bbox[2]) * (d.bbox[3])))]
        query_emb = dets[0].embedding
        query_stats["used"] += 1
        ident = comparator.identify(query_emb, gallery.records, top_k=1)
        predicted = ident.identity if ident.matched else None
        true_identity = row["identity"]
        in_gallery = true_identity in gallery_identities
        # RC11: separar open-set vs closed-set. Rejeição correta de quem NÃO está
        # na galeria (open-set) não é erro; false accept conta só quando rejeitou errado.
        correct_reject = (not in_gallery) and (predicted is None)
        false_accept = predicted is not None and predicted != true_identity
        results.append(
            {
                "group": row["demographic_group"],
                "true_identity": true_identity,
                "predicted": predicted,
                "in_gallery": in_gallery,
                "correct": (predicted == true_identity) if in_gallery else correct_reject,
                "correct_reject_open_set": correct_reject,
                "false_accept": false_accept,
            }
        )

    if not results:
        print("Sem queries válidas.")
        return

    df_res = pd.DataFrame(results)
    metrics = []
    for group, subset in df_res.groupby("group"):
        closed = subset[subset["in_gallery"]]
        open_set = subset[~subset["in_gallery"]]
        n = len(subset)
        metrics.append(
            {
                "group": group,
                "n": n,
                "n_closed_set": len(closed),
                "n_open_set": len(open_set),
                # rank-1 só no closed-set (identidade presente na galeria)
                "rank1_accuracy_closed_set": float(closed["correct"].mean()) if len(closed) else float("nan"),
                # rejeição correta só no open-set
                "true_reject_rate_open_set": float(open_set["correct_reject_open_set"].mean()) if len(open_set) else float("nan"),
                "false_accept_rate": float(subset["false_accept"].mean()),
                "multi_face_policy": args.multi_face_policy,
            }
        )

    df_metrics = pd.DataFrame(metrics)
    print(df_metrics)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(out.parent / f"{out.name}_metrics.csv", index=False)
    # registra política/contagens para auditoria
    with open(out.parent / f"{out.name}_run_info.txt", "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}\nthreshold: {args.threshold}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\n")
        f.write(f"gallery_stats: {gallery_stats}\nquery_stats: {query_stats}\n")
        f.write("metric_note: rank1_accuracy_closed_set usa só probes in-gallery; ")
        f.write("true_reject_rate_open_set usa só probes not-in-gallery (rejeição correta não é erro).\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df_metrics["group"], df_metrics["rank1_accuracy_closed_set"])
    axes[0].set_title("Rank-1 Accuracy (closed-set) por grupo")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(df_metrics["group"], df_metrics["false_accept_rate"])
    axes[1].set_title("False Accept Rate por grupo")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(out.parent / f"{out.name}_barplots.png")
    plt.close()
    print(f"Gráficos salvos em {out.parent / (out.name + '_barplots.png')}")


if __name__ == "__main__":
    main()
