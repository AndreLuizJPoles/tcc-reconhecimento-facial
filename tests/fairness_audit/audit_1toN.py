"""Teste 4: Identificação 1:N por grupo demográfico (conceitos ISO/IEC 19795-10:2024).

Avaliação tecnológica de galeria e queries estáticas, NÃO conforme a
ISO/IEC 19795-6:2012 nem a ISO/IEC 19795-10:2024.
FPIR/FNIR são reportados no limiar operacional; rank-1 (T=0, R=1) fica separado.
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
from src.gallery import FaceGallery, GalleryRecord
from src.preprocessing import load_image
from tests.fairness_audit.common import effective_device, multi_face_parser, select_detection
from tests.fairness_audit.metrics import wilson_interval


def build_gallery_from_csv(csv_path, base_dir, extractor, multi_face_policy: str):
    """Monta galeria a partir de CSV.

    Política para multi-face (explícita, registrada): 'largest' (padrão) usa a
    maior área da bbox XYXY com desempate por det_score; 'confidence' usa maior
    det_score; 'skip' ignora a imagem; 'error' aborta.
    """
    df = pd.read_csv(csv_path)
    required = {"image_path", "identity", "demographic_group"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV deve conter {required}")
    base_dir = Path(base_dir) if base_dir else Path(".")

    records = []
    stats = {"no_face": 0, "multi_face": 0, "skipped_multi_face": 0, "used": 0, "attempts": len(df)}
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
                stats["skipped_multi_face"] += 1
                continue
        d = select_detection(dets, multi_face_policy)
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
    parser = argparse.ArgumentParser(description="Identificação 1:N com FPIR/FNIR e rank-1 (T=0, R=1).")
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
    parser.add_argument("--seed", type=int, default=42, help="Semente para bootstrap")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Amostras bootstrap para IC de 95 por cento")
    parser.add_argument("--label-provenance", default="nao_informada", help="Origem declarada dos rótulos")
    parser.add_argument("--threshold-policy", default="unico_global", help="Política de gestão de limiares")
    multi_face_parser(parser, default="largest")
    args = parser.parse_args()

    ctx_id, providers = resolve_device(args.device)
    extractor = get_embedder(args.model, ctx_id=ctx_id, providers=providers)
    device_info = effective_device(extractor, args)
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
    query_stats = {"no_face": 0, "multi_face": 0, "used": 0, "skipped_multi_face": 0, "attempts": len(df_query)}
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
        det = select_detection(dets, args.multi_face_policy)
        query_emb = det.embedding
        query_stats["used"] += 1
        # T=0, R=1: melhor candidato independente de limiar (Investigation only)
        ident_rank1 = comparator.identify(query_emb, gallery.records, top_k=1)
        rank1_pred = ident_rank1.candidates[0].identity if ident_rank1.candidates else None
        # T=args.threshold: decisão com limiar (FPIR/FNIR)
        ident = comparator.identify(query_emb, gallery.records, top_k=1)
        predicted = ident.identity if ident.matched else None
        true_identity = row["identity"]
        in_gallery = true_identity in gallery_identities
        # RC11: separar open-set vs closed-set. Rejeição correta de quem NÃO está
        # na galeria (open-set) não é erro; false accept conta só quando rejeitou errado.
        correct_reject = (not in_gallery) and (predicted is None)
        false_accept = predicted is not None and predicted != true_identity
        # FPIR/FNIR (NIST/ISO): FPIR = probes not-in-gallery com >=1 candidato
        # acima do limiar; FNIR = probes in-gallery sem o candidato correto acima.
        fpir = (not in_gallery) and bool(ident.candidates) and (ident.candidates[0].similarity >= args.threshold)
        fnir = in_gallery and (predicted != true_identity)
        results.append(
            {
                "group": row["demographic_group"],
                "true_identity": true_identity,
                "predicted": predicted,
                "rank1_prediction_T0_R1": rank1_pred,
                "in_gallery": in_gallery,
                "correct": (predicted == true_identity) if in_gallery else correct_reject,
                "correct_reject_open_set": correct_reject,
                "false_accept": false_accept,
                "fpir": fpir,
                "fnir": fnir,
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
        fpir_n = int(open_set["fpir"].sum())
        fnir_n = int(closed["fnir"].sum())
        fpir_low, fpir_high = wilson_interval(fpir_n, len(open_set), alpha=0.05) if len(open_set) else (float("nan"), float("nan"))
        fnir_low, fnir_high = wilson_interval(fnir_n, len(closed), alpha=0.05) if len(closed) else (float("nan"), float("nan"))
        metrics.append(
            {
                "group": group,
                "n": n,
                "n_closed_set": len(closed),
                "n_open_set": len(open_set),
                "gallery_size": len(gallery.records),
                "gallery_identities": len(gallery_identities),
                "threshold": args.threshold,
                "FPIR": float(open_set["fpir"].mean()) if len(open_set) else float("nan"),
                "FPIR_ci_low": fpir_low,
                "FPIR_ci_high": fpir_high,
                "FNIR": float(closed["fnir"].mean()) if len(closed) else float("nan"),
                "FNIR_ci_low": fnir_low,
                "FNIR_ci_high": fnir_high,
                # rank-1 é T=0/R=1 (sem limiar), separado de FPIR/FNIR
                "rank1_accuracy_T0_R1_closed_set": float(
                    (closed["rank1_prediction_T0_R1"] == closed["true_identity"]).mean()
                ) if len(closed) else float("nan"),
                "true_reject_rate_open_set": float(open_set["correct_reject_open_set"].mean()) if len(open_set) else float("nan"),
                "false_accept_rate": float(subset["false_accept"].mean()),
                "multi_face_policy": args.multi_face_policy,
                "device": device_info,
            }
        )

    df_metrics = pd.DataFrame(metrics)
    print(df_metrics)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.name
    df_metrics.to_csv(out.parent / f"{prefix}_metrics.csv", index=False)
    # registra política/contagens para auditoria
    with open(out.parent / f"{prefix}_run_info.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao tecnologica de galeria/queries estaticas; NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024\n")
        f.write(f"model: {args.model}\nthreshold: {args.threshold}\n")
        f.write(f"device: {device_info}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\n")
        f.write(f"gallery_stats: {gallery_stats}\nquery_stats: {query_stats}\n")
        f.write(f"gallery_size: {len(gallery.records)}\ngallery_identities: {len(gallery_identities)}\n")
        f.write(f"seed: {args.seed}\nn_bootstrap: {args.n_bootstrap}\n")
        f.write(f"label_provenance: {args.label_provenance}\nthreshold_policy: {args.threshold_policy}\n")
        f.write("metric_note: FPIR = fracao de probes not-in-gallery com >=1 candidato acima do limiar; ")
        f.write("FNIR = fracao de probes in-gallery sem o candidato correto acima do limiar (IC Wilson 95%).\n")
        f.write("metric_note: rank1_accuracy_T0_R1_closed_set e T=0/R=1 (investigacao, sem limiar), separado de FPIR/FNIR.\n")
        f.write(f"versoes: {package_versions()}\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(df_metrics["group"], df_metrics["rank1_accuracy_T0_R1_closed_set"])
    axes[0].set_title("Rank-1 (T=0, R=1, closed-set) por grupo")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(df_metrics["group"], df_metrics["FPIR"])
    axes[1].set_title("FPIR (T>0) por grupo")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(out.parent / f"{prefix}_barplots.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gráficos salvos em {out.parent / (prefix + '_barplots.png')}")


if __name__ == "__main__":
    main()
