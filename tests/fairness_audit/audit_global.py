"""Teste 1: Auditoria tecnológica global de desempenho (conceitos ISO/IEC 19795-6:2012).

Avaliação de pares estáticos fora de linha, NÃO uma avaliação operacional
conforme a Cláusula 6 da ISO/IEC 19795-6:2012.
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
from tests.fairness_audit.common import effective_device, extract_embeddings, multi_face_parser
from tests.fairness_audit.metrics import (
    compute_eer,
    compute_far_frr,
    compute_roc,
    det_curve,
    min_resolvable_far,
)
from tests.fairness_audit.fairness_plots import plot_det_by_group
from tests.fairness_audit.data_loader import DemographicDataset


def subject_ids_from_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Atribui um par genuíno a cada sujeito/identidade e impostores ao par de identidades.

    O bootstrap por sujeito (identidade) evita tratar vários pares com a mesma
    imagem como independentes. Para impostores, usa-se a identidade de path1
    como grupo de reamostragem, preservando o pareamento mated/non-mated.
    """
    df = pairs_df.copy()
    df["id1"] = df["path1"].astype(str)
    df["id2"] = df["path2"].astype(str)
    # Chave estável por arquivo: o bootstrap reamostra identidades via id1/id2
    return df


def subject_bootstrap_ci(
    pairs_df: pd.DataFrame,
    statistic_func,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """IC por bootstrap reamostrando sujeitos/identidades (não pares soltos)."""
    # Identidade aproximada pelo prefixo do nome do arquivo antes do separador
    # de índice; quando não há separador, usa o próprio caminho como sujeito.
    def identity_key(path: str) -> str:
        name = Path(str(path)).stem
        for sep in ("_", "-", "."):
            if sep in name:
                return name.rsplit(sep, 1)[0]
        return name

    id1 = pairs_df["path1"].map(identity_key).to_numpy()
    id2 = pairs_df["path2"].map(identity_key).to_numpy()
    subjects = np.unique(np.concatenate([id1, id2]))
    # Mapa de pares por sujeito: cada par é herdado por id1 e id2 quando genuíno,
    # ou por id1 (impostor) para manter a contagem de pares estável.
    by_subject: dict[str, list[int]] = {s: [] for s in subjects}
    for idx, (a, b, label) in enumerate(zip(id1, id2, pairs_df["label"].to_numpy())):
        by_subject[a].append(idx)
        if label == 1:
            by_subject[b].append(idx)
    all_idx = np.arange(len(pairs_df))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_bootstrap):
        picked = rng.choice(subjects, size=len(subjects), replace=True)
        idx = np.concatenate([np.asarray(by_subject[s], dtype=int) for s in picked if by_subject[s]])
        if idx.size == 0:
            continue
        sample = pairs_df.iloc[np.unique(idx)]
        g = sample[sample["label"] == 1]["similarity"].to_numpy()
        i = sample[sample["label"] == 0]["similarity"].to_numpy()
        if g.size < 2 or i.size < 2:
            continue
        try:
            value = statistic_func(g, i)
        except (ValueError, IndexError):
            continue
        if np.isfinite(value):
            stats.append(float(value))
    if len(stats) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))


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
    parser = argparse.ArgumentParser(description="Auditoria global de desempenho (tecnológica, não operacional).")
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
    parser.add_argument("--seed", type=int, default=42, help="Semente da amostragem de pares e bootstrap")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Amostras bootstrap para IC de 95 por cento")
    parser.add_argument("--label-provenance", default="nao_informada", help="Origem declarada dos rótulos demográficos")
    parser.add_argument("--threshold-policy", default="unico_global", help="Política de gestão de limiares declarada")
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
    pairs_df["similarity"] = [
        comparator.cosine_similarity(embeddings[r["path1"]], embeddings[r["path2"]])
        for _, r in pairs_df.iterrows()
    ]
    pairs_df["label"] = pairs_df["label"].astype(int)

    genuine = pairs_df[pairs_df["label"] == 1]["similarity"].to_numpy()
    impostor = pairs_df[pairs_df["label"] == 0]["similarity"].to_numpy()
    eer, eer_thr = compute_eer(genuine, impostor)
    fpr, tpr, _, auc_val = compute_roc(genuine, impostor)
    far, frr = compute_far_frr(genuine, impostor, eer_thr)

    stats_funcs = {
        "EER": lambda g, i: compute_eer(g, i)[0],
        "FAR": lambda g, i: float(np.mean(i >= eer_thr)),
        "FRR": lambda g, i: float(np.mean(g < eer_thr)),
        "AUC": lambda g, i: compute_roc(g, i)[3],
    }
    ci_rows = []
    for metric_name, func in stats_funcs.items():
        point = float(func(genuine, impostor))
        low, high = subject_bootstrap_ci(
            pairs_df, func, n_bootstrap=args.n_bootstrap, alpha=0.05, seed=args.seed
        )
        ci_rows.append({
            "metric": metric_name,
            "group": "global",
            "point": point,
            "ci_low": low,
            "ci_high": high,
            "n": len(pairs_df),
            "seed": args.seed,
        })
    df_ci = pd.DataFrame(ci_rows)

    print(f"EER: {eer:.4f} (threshold: {eer_thr:.4f})")
    print(f"FAR @ EER: {far:.4f} | FRR @ EER: {frr:.4f} | AUC: {auc_val:.4f}")
    print(df_ci)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.name

    pairs_df[["group1", "group2", "label", "similarity"]].to_csv(
        out.parent / f"{prefix}_scores.csv", index=False
    )
    df_ci.to_csv(out.parent / f"{prefix}_ci.csv", index=False)

    # ROC suplementar (contexto) mantido por compatibilidade
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_val:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FAR")
    plt.ylabel("1 - FRR")
    plt.title("Curva ROC - Global (contexto suplementar)")
    plt.legend()
    plt.grid(True)
    plt.savefig(out.parent / f"{prefix}_roc.png", dpi=300, bbox_inches="tight")
    plt.close()

    # DET como manchete
    det = det_curve(genuine, impostor)
    plot_det_by_group(
        curves={"global": det},
        sample_sizes={"global": (len(genuine), len(impostor))},
        out_path=out.parent / f"{prefix}_det.png",
        title=f"DET global - {args.model} ({device_info})",
        threshold_markers={"global": eer_thr},
    )

    n_impostores = len(impostor)
    min_far = min_resolvable_far(n_impostores, alpha=0.05)
    pd.DataFrame(
        [{
            "eer": eer,
            "eer_threshold": eer_thr,
            "far_at_eer": far,
            "frr_at_eer": frr,
            "auc": auc_val,
            "n_genuine": len(genuine),
            "n_impostor": n_impostores,
            "min_resolvable_far": min_far,
            "model": args.model,
            "device": device_info,
            "multi_face_policy": args.multi_face_policy,
            "seed": args.seed,
            "label_provenance": args.label_provenance,
            "threshold_policy": args.threshold_policy,
            "extract_no_face": extract_stats["no_face"],
            "extract_multi_face": extract_stats["multi_face"],
            "extract_skipped_multi_face": extract_stats["skipped_multi_face"],
            "extract_used": extract_stats["used"],
        }]
    ).to_csv(out.parent / f"{prefix}_metrics.csv", index=False)

    with open(out.parent / f"{prefix}_run_info.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao tecnologica de pares estaticos offline; NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024\n")
        f.write(f"model: {args.model}\ndevice: {device_info}\n")
        f.write(f"multi_face_policy: {args.multi_face_policy}\nextract_stats: {extract_stats}\n")
        f.write(f"seed: {args.seed}\nn_bootstrap: {args.n_bootstrap}\n")
        f.write(f"label_provenance: {args.label_provenance}\nthreshold_policy: {args.threshold_policy}\n")
        f.write(f"n_pares: {len(pairs_df)}\nn_genuine: {len(genuine)}\nn_impostores: {n_impostores}\n")
        f.write(f"min_resolvable_far: {min_far}\nupper_95_bound_at_zero: {min_far}\n")
        f.write(f"ic_metodo: bootstrap por sujeito/identidade (alpha=0.05, seed={args.seed})\n")
        f.write(f"versoes: {package_versions()}\n")
        f.write("nota: EER/AUC sao contexto; DET + erro a FAR fixo + IC 95% sao a manchete.\n")
    print(f"Relatório salvo em {out.parent / (prefix + '_*')}")


if __name__ == "__main__":
    main()
