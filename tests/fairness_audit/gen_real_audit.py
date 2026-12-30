r"""Gera resultados REAIS da auditoria 1:1 para ArcFace e AuraFace em CPU e GPU.

Rode a partir da raiz do projeto (ou de qualquer pasta):

    python tests/fairness_audit/gen_real_audit.py
    python tests/fairness_audit/gen_real_audit.py --check-env

Ambiente (CPU vs GPU): nesta maquina o `python` do PATH e `.venv` tem
`onnxruntime` somente CPU (`CPUExecutionProvider`); para GPU e necessario
`.venv-gpu` (`CUDAExecutionProvider` + DLLs CUDA/cublasLt). Quando `--devices gpu`
esta ativo e o interpretador atual nao tem CUDA, o script **redireciona
automaticamente** para `.venv-gpu/Scripts/python.exe` (ou falha com mensagem
clara, sem rotular CPU como GPU). Para escolher o ambiente explicitamente:

    .venv-gpu\Scripts\python.exe tests/fairness_audit/gen_real_audit.py

O script usa somente dados e pesos ja presentes no projeto (sem download):

- pares reais dos benchmarks alinhados em `data/verification/*.bin`
  (`(bins, issame_list)` de faces 112x112);
- `ArcFace`: `~/.insightface/models/buffalo_l/w600k_r50.onnx`
  via `src/embedders/arcface.py`;
- `AuraFace`: `Models/glintr100.onnx` via `src/embedders/auraface.py`;
- GPU opcional via `CUDAExecutionProvider` (RTX 5060 / CUDA local).

Para cada combinacao modelo x dispositivo ele grava em
`results/fairness_audit/<modelo>_<device>/`: scores CSV, metricas, IC 95%,
matriz FMR, disparidades, equidade (Gini/MXOG), deslocamento de scores,
`_run_info.txt`, `_summary.json` e os 5 graficos P0 (300 DPI), alem de
`results/fairness_audit/RESULTADOS_AUDITORIA_REAL.MD`.

Escopo e honestidade (ISO/IEC 19795-6:2012, 19795-10:2024, CNDH 17/2025):
esta e uma avaliacao TECNOLOGICA de pares estaticos 1:1, nao um teste
operacional, e NAO declara conformidade com nenhuma das duas normas.
Nao existe ground truth demografico nesta maquina: os "grupos" sao as
condicoes de verificacao dos benchmarks, nao grupos demograficos. Inferir
demografia diretamente da face e desaconselhado pela 19795-10 5.2.1.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import onnxruntime as ort

from src.data.verification import load_aligned_bin
from src.embedders.auraface import AuraFaceExtractor
from src.embedders.arcface import ArcFaceExtractor
from tests.fairness_audit.audit_demographic import subject_pool_ci
from tests.fairness_audit.common import pair_groups
from tests.fairness_audit.fairness_plots import (
    plot_det_by_group,
    plot_fmr_confusion_heatmap,
    plot_forest_ci,
    plot_score_distributions,
    plot_threshold_curves,
)
from tests.fairness_audit.metrics import (
    bootstrap_pairs_ci,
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
    within_group_impostor_mask,
)

BENCHMARKS = ["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"]
COND_DESC = {
    "lfw": "Labeled Faces in the Wild (variação de pose/expressão/idade em ambiente aberto)",
    "cfp_fp": "CFP-FP (faces de perfil / frontais — dificuldade de pose)",
    "agedb_30": "AgeDB-30 (diferença mínima de 30 anos entre as imagens do par)",
    "calfw": "CALFW (variação de idade em condições menos restritas que AgeDB)",
    "cplfw": "CPLFW (pose + idade combinados)",
}
MODEL_LABEL = {"arcface": "ArcFace", "auraface": "AuraFace"}

EXTRACTORS = {
    "arcface": ArcFaceExtractor,
    "auraface": AuraFaceExtractor,
}


def preload_cuda_dlls() -> bool:
    """Carrega DLLs CUDA antes de criar a sessao ONNX (necessario no Windows)."""
    if not hasattr(ort, "preload_dlls"):
        return False
    try:
        ort.preload_dlls()
        return True
    except Exception as exc:  # sem CUDA, segue em CPU
        print(f"Aviso: preload_dlls indisponivel ({exc}); seguindo sem preload.", flush=True)
        return False


def gpu_venv_python() -> Path:
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return ROOT / ".venv-gpu" / exe


def check_env() -> None:
    """Mostra o ambiente atual e orienta sobre CPU vs GPU."""
    preload_cuda_dlls()
    providers = ort.get_available_providers()
    has_cuda = "CUDAExecutionProvider" in providers
    print(f"Interpretador: {sys.executable}")
    print(f"onnxruntime:   {ort.__version__}")
    print(f"Providers:     {', '.join(providers)}")
    print(f"GPU pronta:    {'sim' if has_cuda else 'nao'}")
    venv = gpu_venv_python()
    print(f".venv-gpu:     {venv} ({'encontrado' if venv.is_file() else 'ausente'})")
    if has_cuda:
        print("Uso: python tests/fairness_audit/gen_real_audit.py  (CPU + GPU reais)")
    elif venv.is_file():
        print("Uso: python tests/fairness_audit/gen_real_audit.py  (redireciona para .venv-gpu automaticamente)")
        print(f"Ou direto: {venv} tests/fairness_audit/gen_real_audit.py")
    else:
        print("Sem GPU: instale onnxruntime com CUDAExecutionProvider em .venv-gpu ou rode --devices cpu.")


def ensure_gpu_runtime() -> None:
    """Se GPU foi pedida e este Python nao tem CUDA, reexecuta em .venv-gpu."""
    preload_cuda_dlls()
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return
    if os.environ.get("GEN_REAL_AUDIT_REEXEC") == "1":
        raise RuntimeError(
            "GPU solicitada, mas nem o interpretador atual nem .venv-gpu oferecem "
            "CUDAExecutionProvider. Verifique a instalacao CUDA/onnxruntime ou rode --devices cpu."
        )
    venv = gpu_venv_python()
    if not venv.is_file():
        raise RuntimeError(
            "GPU solicitada, mas o interpretador atual so tem CPU e .venv-gpu nao foi encontrado. "
            "Rode --devices cpu ou configure .venv-gpu com onnxruntime CUDA + DLLs cublasLt."
        )
    print(
        f"Ambiente atual sem CUDAExecutionProvider; redirecionando para {venv} ...",
        flush=True,
    )
    env = os.environ.copy()
    env["GEN_REAL_AUDIT_REEXEC"] = "1"
    script = Path(__file__).resolve()
    proc = subprocess.run([str(venv), str(script), *sys.argv[1:]], env=env)
    sys.exit(proc.returncode)


def make_extractor(model: str, device: str):
    """Instancia o extrator e confirma que o provider efetivo e o pedido."""
    cls = EXTRACTORS[model]
    if device == "cpu":
        if model == "arcface":
            extractor = cls(ctx_id=-1)
        else:
            extractor = cls(providers=["CPUExecutionProvider"])
    elif device == "gpu":
        if model == "arcface":
            extractor = cls(ctx_id=0)
        else:
            extractor = cls(ctx_id=0)
    else:
        raise ValueError(f"device invalido: {device}")

    effective = str(extractor.device_info)
    if device == "gpu" and "cuda (cudaexecutionprovider" not in effective.lower():
        raise RuntimeError(
            f"GPU solicitada para {model}, mas o provider efetivo foi '{effective}'. "
            "Verifique CUDA/cublasLt ou rode com --devices cpu para nao rotular CPU como GPU."
        )
    return extractor, effective


def build_real_pairs(
    benchmarks: list[str],
    n_genuine: int,
    n_impostor: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, tuple[str, str]]]:
    """Monta pares reais dos .bin e devolve (pairs_df, imagens_por_id, imagens_do_par)."""
    rows = []
    images: dict[str, np.ndarray] = {}
    pair_images: dict[str, tuple[str, str]] = {}
    for bench in benchmarks:
        bin_path = ROOT / "data" / "verification" / f"{bench}.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(
                f"Benchmark ausente: {bin_path}. Rode primeiro a preparacao dos .bin 1:1."
            )
        ds = load_aligned_bin(bin_path)
        gen_idx = [i for i, same in enumerate(ds.issame) if bool(same)][:n_genuine]
        imp_idx = [i for i, same in enumerate(ds.issame) if not bool(same)][:n_impostor]
        if not gen_idx or not imp_idx:
            raise ValueError(f"Pares genuinos/impostores insuficientes em {bin_path}")
        for pair_idx, i in enumerate(sorted(gen_idx + imp_idx)):
            left = f"{bench}_p{pair_idx:04d}_a"
            right = f"{bench}_p{pair_idx:04d}_b"
            pair_id = f"{bench}_p{pair_idx:04d}"
            images[left] = ds.images[2 * i]
            images[right] = ds.images[2 * i + 1]
            pair_images[pair_id] = (left, right)
            rows.append({
                "group1": bench,
                "group2": bench,
                # Os .bin nao trazem identidade de sujeito: o indice do par e a
                # unidade amostral. identity1 == identity2 faz o bootstrap por
                # identidade equivaler ao bootstrap de pares completos (PR 7).
                "identity1": pair_id,
                "identity2": pair_id,
                "label": int(bool(ds.issame[i])),
                "similarity": float("nan"),
            })
    return pd.DataFrame(rows), images, pair_images


def embed_all(extractor, images: dict[str, np.ndarray], batch_size: int) -> dict[str, np.ndarray]:
    keys = list(images)
    stack = np.stack([images[k] for k in keys], axis=0)
    parts = [
        extractor.embed_aligned(
            stack[start : start + batch_size], flip=False, batch_size=batch_size
        )
        for start in range(0, len(keys), batch_size)
    ]
    emb = np.concatenate(parts, axis=0)
    return {k: emb[i] for i, k in enumerate(keys)}


def run_combo(
    model: str,
    device: str,
    pairs_base: pd.DataFrame,
    images: dict[str, np.ndarray],
    pair_images: dict[str, tuple[str, str]],
    args: argparse.Namespace,
    out_root: Path,
) -> dict:
    t0 = time.perf_counter()
    out = out_root / f"{model}_{device}"
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"audit_{model}_{device}"

    extractor, device_info = make_extractor(model, device)
    print(f"[{model}/{device}] iniciando embeddings em {device_info} ...", flush=True)
    embeddings = embed_all(extractor, images, batch_size=args.batch_size)
    embed_seconds = time.perf_counter() - t0
    print(f"[{model}/{device}] {len(embeddings)} imagens em {embed_seconds:.1f}s", flush=True)

    pairs_df = pairs_base.copy()
    pairs_df["similarity"] = [
        float(np.dot(*(embeddings[k] for k in pair_images[r["identity1"]])))
        for _, r in pairs_df.iterrows()
    ]
    pairs_df["label"] = pairs_df["label"].astype(int)
    pairs_df[["group1", "group2", "identity1", "identity2", "label", "similarity"]].to_csv(
        out / f"{prefix}_scores.csv", index=False
    )

    genuine_all = pairs_df[pairs_df["label"] == 1]["similarity"].to_numpy(dtype=float)
    impostor_all = pairs_df[pairs_df["label"] == 0]["similarity"].to_numpy(dtype=float)
    eer_global, eer_thr_global = compute_eer(genuine_all, impostor_all)
    threshold = eer_thr_global

    fmr_df = fmr_matrix(pairs_df, threshold, alpha=0.05)
    fmr_df.to_csv(out / f"{prefix}_fmr_matrix.csv", index=False)
    fnmr_df = fnmr_by_group(pairs_df, threshold, alpha=0.05)
    within_mask = within_group_impostor_mask(pairs_df)
    n_imp_global = int(((pairs_df["label"] == 0) & within_mask).sum())
    min_far = min_resolvable_far(n_imp_global, alpha=0.05)

    groups = pair_groups(pairs_df)
    ci_rows, metrics, curves, sample_sizes, shift_rows = [], {}, {}, {}, []
    for group in groups:
        same_group = (pairs_df["group1"].astype(str) == group) & (pairs_df["group2"].astype(str) == group)
        subset = pairs_df[same_group].copy()
        g = subset[subset["label"] == 1]["similarity"].to_numpy(dtype=float)
        i = subset[(subset["label"] == 0) & within_mask.loc[subset.index]][
            "similarity"
        ].to_numpy(dtype=float)
        if len(g) == 0 or len(i) == 0:
            continue
        diag = fmr_df[(fmr_df["group1"] == group) & (fmr_df["group2"] == group)]
        fmr_intra = float(diag["fmr"].iloc[0])
        fmr_intra_low = float(diag["fmr_ci_low"].iloc[0])
        fmr_intra_high = float(diag["fmr_ci_high"].iloc[0])
        cross = fmr_df[
            ((fmr_df["group1"] == group) | (fmr_df["group2"] == group))
            & (fmr_df["group1"] != fmr_df["group2"])
        ]
        fmr_inter_imp = int(cross["n_imp"].sum())
        fmr_inter_fa = int(round((cross["fmr"] * cross["n_imp"]).sum()))
        fmr_inter = fmr_inter_fa / fmr_inter_imp if fmr_inter_imp else float("nan")
        fnmr_row = fnmr_df[fnmr_df["group"].astype(str) == group]
        fnmr_intra = float(fnmr_row["fnmr"].iloc[0])
        fnmr_low = float(fnmr_row["ci_low"].iloc[0])
        fnmr_high = float(fnmr_row["ci_high"].iloc[0])
        eer_g, eer_thr_g = compute_eer(g, i)
        metrics[group] = {
            "FMR_intra": fmr_intra,
            "FMR_intra_ci_low": fmr_intra_low,
            "FMR_intra_ci_high": fmr_intra_high,
            "FMR_inter": fmr_inter,
            "FNMR_intra": fnmr_intra,
            "FNMR_intra_ci_low": fnmr_low,
            "FNMR_intra_ci_high": fnmr_high,
            "EER": eer_g,
            "eer_threshold": eer_thr_g,
            "n_genuine": len(g),
            "n_impostor_intra": len(i),
            "n_impostor_inter_ref": fmr_inter_imp,
        }
        eer_low, eer_high = bootstrap_pairs_ci(
            subset,
            lambda gg, ii: compute_eer(gg, ii)[0],
            n_bootstrap=args.n_bootstrap,
            alpha=0.05,
            seed=args.seed,
        )
        for name, point, low, high, n in [
            ("FMR_intra", fmr_intra, fmr_intra_low, fmr_intra_high, len(i)),
            ("FNMR_intra", fnmr_intra, fnmr_low, fnmr_high, len(g)),
            ("EER_intra", eer_g, eer_low, eer_high, len(subset)),
        ]:
            ci_rows.append({
                "metric": name, "group": group, "point": point,
                "ci_low": low, "ci_high": high, "n": n, "seed": args.seed,
            })
        curves[group] = det_curve(g, i)
        sample_sizes[group] = (len(g), len(i))
        sh = score_shift_summary(g, i)
        shift_rows.append({
            "group": group,
            "mated_n": sh["mated"]["n"],
            "mated_median": sh["mated"]["median"],
            "mated_iqr": sh["mated"]["iqr"],
            "nonmated_n": sh["nonmated"]["n"],
            "nonmated_median": sh["nonmated"]["median"],
            "nonmated_iqr": sh["nonmated"]["iqr"],
            "median_diff": sh["median_diff"],
            "median_diff_ci_low": sh["median_diff_ci_low"],
            "median_diff_ci_high": sh["median_diff_ci_high"],
            "seed": sh["seed"],
        })

    for group, m in metrics.items():
        same_group = (pairs_df["group1"].astype(str) == group) & (pairs_df["group2"].astype(str) == group)
        g = pairs_df[same_group & (pairs_df["label"] == 1)]["similarity"].to_numpy()
        wi_low, wi_high = wilson_interval(int(np.sum(g < threshold)), len(g), alpha=0.05)
        ci_rows.append({
            "metric": "FNMR_wilson", "group": group, "point": m["FNMR_intra"],
            "ci_low": wi_low, "ci_high": wi_high, "n": len(g), "seed": args.seed,
        })
    impostor_intra = pairs_df[within_mask]
    genuine_frame = pairs_df[pairs_df["label"] == 1]
    for name, frame, func in [
        ("FMR_intra_global", impostor_intra, lambda arr: float(np.mean(arr >= threshold))),
        ("FNMR_intra_global", genuine_frame, lambda arr: float(np.mean(arr < threshold))),
    ]:
        scores = frame["similarity"].to_numpy(dtype=float)
        low, high = subject_pool_ci(
            frame, func, n_bootstrap=args.n_bootstrap, alpha=0.05, seed=args.bootstrap_seed
        )
        ci_rows.append({
            "metric": name, "group": "global", "point": float(func(scores)),
            "ci_low": low, "ci_high": high, "n": len(frame), "seed": args.bootstrap_seed,
        })
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(out / f"{prefix}_ci.csv", index=False)

    df_metrics = pd.DataFrame.from_dict(metrics, orient="index")
    df_metrics["device"] = device_info
    df_metrics["threshold"] = threshold
    df_metrics["label_provenance"] = "nao_informada"
    df_metrics["threshold_policy"] = "unico_global"
    df_metrics["seed"] = args.seed
    df_metrics.to_csv(out / f"{prefix}_metrics.csv")
    pd.DataFrame(shift_rows).to_csv(out / f"{prefix}_score_shift.csv", index=False)

    fmr_by_group = {g: m["FMR_intra"] for g, m in metrics.items()}
    fnmr_by_group_vals = {g: m["FNMR_intra"] for g, m in metrics.items()}
    far_disp = fairness_disparity(fmr_by_group)
    frr_disp = fairness_disparity(fnmr_by_group_vals)
    eer_disp = fairness_disparity({g: m["EER"] for g, m in metrics.items()})

    def disparity_ci(by_group: dict, denominators: dict) -> dict:
        keys = list(by_group)
        rng = np.random.default_rng(args.bootstrap_seed)
        diffs, ratios = [], []
        p = np.clip(np.array([by_group[k] for k in keys], dtype=float), 0.0, 1.0)
        ns = np.array([denominators[k] for k in keys], dtype=float)
        for _ in range(args.n_bootstrap):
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

    disp_rows, forest_rate_rows = [], []
    for tag, disp, by_group in [
        ("FP", far_disp, fmr_by_group), ("FN", frr_disp, fnmr_by_group_vals)
    ]:
        denom = (
            {g: m["n_impostor_intra"] for g, m in metrics.items()}
            if tag == "FP"
            else {g: m["n_genuine"] for g, m in metrics.items()}
        )
        ci_d = disparity_ci(by_group, denom)
        disp_rows.append({
            "metric": tag, "max_group": disp["max_group"], "min_group": disp["min_group"],
            "fp_diff" if tag == "FP" else "fn_diff": disp["difference"],
            "fp_ratio" if tag == "FP" else "fn_ratio": disp["ratio"],
            "diff_ci_low": ci_d["diff_ci_low"], "diff_ci_high": ci_d["diff_ci_high"],
            "ratio_ci_low": ci_d["ratio_ci_low"], "ratio_ci_high": ci_d["ratio_ci_high"],
        })
        n_total = int(sum(denom.values()))
        forest_rate_rows.append({
            "metric": f"{tag}_diff", "group": "max-min", "point": disp["difference"],
            "ci_low": ci_d["diff_ci_low"], "ci_high": ci_d["diff_ci_high"], "n": n_total,
        })
        if disp["ratio"] is not None and np.isfinite(disp["ratio"]):
            forest_rate_rows.append({
                "metric": f"{tag}_ratio", "group": "max/min", "point": disp["ratio"],
                "ci_low": ci_d["ratio_ci_low"], "ci_high": ci_d["ratio_ci_high"], "n": n_total,
            })
    pd.DataFrame(disp_rows).to_csv(out / f"{prefix}_disparities.csv", index=False)

    eq_notes = []
    for label, values, n_key in [
        ("FMR_intra", fmr_by_group, "n_impostor_intra"),
        ("FNMR_intra", fnmr_by_group_vals, "n_genuine"),
    ]:
        arr = np.array([values[g] for g in values], dtype=float)
        rated = [(values[g], metrics[g][n_key]) for g in values]
        mx = mxog(rated, zero_policy="next_detectable")
        not_estimable = not np.isfinite(mx["mxog"]) or not bool(mx.get("estimavel", True))
        reason = str(mx.get("reason", "") or "")
        note = (
            f"MXOG nao estimavel: {reason}"
            if reason
            else ("MXOG nao estimavel: NaN" if not_estimable else "")
        )
        eq_notes.append(f"{label}: {note}" if note else "")
        df_eq = pd.DataFrame([{
            "metric": label, "gini": gini(arr), "mxog": mx["mxog"],
            "geometric_mean": mx["geometric_mean"], "zero_policy": mx["zero_policy"],
            "zero_replacement": mx["zero_replacement"], "n_zeros": mx["n_zeros"],
            "n_groups": len(arr), "estimavel": not not_estimable,
            "reason": reason, "note": note,
        }])
        df_eq.to_csv(out / f"{prefix}_{label}_equitability.csv", index=False)
        if label == "FMR_intra":
            df_eq.to_csv(out / f"{prefix}_equitability.csv", index=False)

    for _, r in df_ci.iterrows():
        if all(np.isfinite(r[k]) for k in ("point", "ci_low", "ci_high")):
            forest_rate_rows.append({
                "metric": str(r["metric"]), "group": r["group"],
                "point": float(r["point"]), "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]), "n": int(r["n"]),
            })

    tag = f"{model} / {device}"
    plot_det_by_group(
        curves, sample_sizes, out / f"{prefix}_det.png",
        title=f"DET por condicao de verificacao - {tag} ({device_info})",
        threshold_markers={g: threshold for g in curves},
    )
    score_rows = []
    for group in groups:
        same = (pairs_df["group1"].astype(str) == group) & (pairs_df["group2"].astype(str) == group)
        sub = pairs_df[same & within_mask.loc[pairs_df.index]]
        gen = pairs_df[same & (pairs_df["label"] == 1)]
        for label, frame in [(1, gen), (0, sub)]:
            for v in frame["similarity"].to_numpy():
                score_rows.append({"group": group, "label": label, "similarity": float(v)})
    plot_score_distributions(
        pd.DataFrame(score_rows), threshold, out / f"{prefix}_score_distributions.png",
        title=f"Distribuicao de scores intra-condicao - {tag} - limiar {threshold:.4f}",
    )
    plot_forest_ci(
        pd.DataFrame(forest_rate_rows), out / f"{prefix}_forest_ci.png",
        title=f"Taxas e disparidades com IC 95% - {tag} (condicoes de verificacao)",
    )
    plot_fmr_confusion_heatmap(
        fmr_df, out / f"{prefix}_confusion_heatmap.png",
        title=f"FMR condicao1 x condicao2 - {tag} (limiar {threshold:.4f})",
    )
    thr_frame = pd.concat([
        pairs_df[pairs_df["label"] == 1],
        pairs_df[within_mask & (pairs_df["label"] == 0)],
    ])
    plot_threshold_curves(
        thr_frame[["group1", "group2", "label", "similarity"]],
        args.target_far, n_imp_global, out / f"{prefix}_threshold_curves.png",
        title=f"FAR/FRR intra-condicao vs limiar - {tag}",
    )

    with open(out / f"{prefix}_run_info.txt", "w", encoding="utf-8") as f:
        f.write("escopo: avaliacao TECNOLOGICA de pares estaticos 1:1 reais; NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024\n")
        f.write("grupo_tipo: condicao_de_verificacao_NAO_DEMOGRAFICA (benchmarks alinhados InsightFace)\n")
        f.write("aviso: nao existe ground truth demografico auto-declarado nesta maquina; NAO inferir demografia da face (19795-10 5.2.1)\n")
        f.write(f"model: {model}\ndevice_solicitado: {device}\ndevice_efetivo: {device_info}\n")
        f.write(f"dados: {', '.join(args.benchmarks)} ({args.n_genuine_per_bench} genuinos + {args.n_impostor_per_bench} impostores por benchmark)\n")
        f.write("preprocessamento: faces ja alinhadas 112x112 dos .bin, sem detector\n")
        f.write(f"n_pares: {len(pairs_df)}\nn_impostores_intra_condicao: {n_imp_global}\n")
        f.write(f"seed: {args.seed}\nn_bootstrap: {args.n_bootstrap}\nbootstrap_seed: {args.bootstrap_seed}\n")
        f.write("label_provenance: nao_informada\nthreshold_policy: unico_global\n")
        f.write(f"threshold (EER global): {threshold:.8f}\nEER global: {eer_global:.8f}\n")
        f.write(f"target_far: {args.target_far}\nmin_resolvable_far: {min_far:.8f}\n")
        f.write(f"embed_seconds: {embed_seconds:.2f}\n")
        f.write("bootstrap_rule: identity1 = identity2 = indice do par (benchmarks nao trazem identidade de sujeito); bootstrap por identidade equivale a reamostrar pares completos.\n")
        f.write(f"disparidades FMR intra: {far_disp}\n")
        f.write(f"disparidades FNMR intra: {frr_disp}\n")
        for note in eq_notes:
            if note:
                f.write(note + "\n")

    summary = {
        "model": model,
        "device_requested": device,
        "device_effective": device_info,
        "n_pairs": int(len(pairs_df)),
        "n_genuine": int(len(genuine_frame)),
        "n_impostor_intra": n_imp_global,
        "threshold": threshold,
        "eer_global": eer_global,
        "min_resolvable_far": min_far,
        "embed_seconds": embed_seconds,
        "metrics": metrics,
        "far_disp": far_disp,
        "frr_disp": frr_disp,
        "eer_disp": eer_disp,
    }
    with open(out / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[{model}/{device}] CONCLUIDO em {time.perf_counter() - t0:.1f}s -> {out}", flush=True)
    return summary


def _pct(x: float, digits: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return "não estimável"
    return f"{100 * x:.{digits}f}%"


def write_report_md(out_root: Path, summaries: dict, args: argparse.Namespace) -> Path:
    """Gera RESULTADOS_AUDITORIA_REAL.MD a partir dos JSONs/CSVs produzidos."""
    combos = list(summaries)
    labels = {k: f"{MODEL_LABEL[k.split('_')[0]]} / {k.split('_')[1].upper()}" for k in combos}
    s0 = summaries[combos[0]]
    n_pairs = s0["n_pairs"]
    n_gen = s0["n_genuine"]
    n_imp = s0["n_impostor_intra"]
    min_far = s0["min_resolvable_far"]
    n_per_bench = args.n_genuine_per_bench + args.n_impostor_per_bench

    def table_summary() -> str:
        lines = [
            "| Modelo / dispositivo | Provider efetivo | Limiar (EER global) | EER global | FMR intra (global) | FNMR intra (global) | Espalhamento FMR (pp) | Razão FMR máx/mín | Espalhamento FNMR (pp) | Razão FNMR máx/mín | Tempo embedding |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in combos:
            s = summaries[k]
            ci = pd.read_csv(out_root / k / f"audit_{k}_ci.csv")
            fmr_g = float(ci[ci["metric"] == "FMR_intra_global"]["point"].iloc[0])
            fnmr_g = float(ci[ci["metric"] == "FNMR_intra_global"]["point"].iloc[0])
            fd, fr = s["far_disp"], s["frr_disp"]
            r_fmr = "não estimável" if pd.isna(fd["ratio"]) or not np.isfinite(fd["ratio"]) else f"{fd['ratio']:.2f}"
            r_fnmr = "não estimável" if pd.isna(fr["ratio"]) or not np.isfinite(fr["ratio"]) else f"{fr['ratio']:.2f}"
            dev = s["device_effective"].replace("|", "/")
            lines.append(
                f"| {labels[k]} | `{dev}` | {s['threshold']:.4f} | {_pct(s['eer_global'])} | "
                f"{_pct(fmr_g)} | {_pct(fnmr_g)} | {100 * fd['difference']:.3f} | {r_fmr} | "
                f"{100 * fr['difference']:.3f} | {r_fnmr} | {s['embed_seconds']:.1f} s |"
            )
        return "\n".join(lines)

    def table_conditions(metric: str) -> str:
        lines = (
            ["| Condição | " + " | ".join(labels[k] for k in combos) + " |",
             "|---|" + "---:|" * len(combos)]
        )
        for c in args.benchmarks:
            vals = []
            for k in combos:
                v = summaries[k]["metrics"].get(c, {}).get(metric, float("nan"))
                vals.append(_pct(v))
            lines.append(f"| `{c}` | " + " | ".join(vals) + " |")
        return "\n".join(lines)

    def table_equitability(metric: str) -> str:
        lines = (
            ["| Modelo / dispositivo | " + " | ".join(labels[k] for k in combos) + " |",
             "|---|" + "---:|" * len(combos)]
        )
        for label, suffix in [("Gini", "gini"), ("MXOG", "mxog"), ("Média geométrica", "geometric_mean")]:
            vals = []
            for k in combos:
                df = pd.read_csv(out_root / k / f"audit_{k}_{metric}_equitability.csv")
                v = float(df[suffix].iloc[0])
                vals.append("não estimável" if not np.isfinite(v) else f"{v:.4f}")
            lines.append(f"| {metric} — {label} | " + " | ".join(vals) + " |")
        return "\n".join(lines)

    def table_shift() -> str:
        lines = [
            "| Modelo / dispositivo | Condição | Mediana mated (IQR) | Mediana non-mated (IQR) | Δ mediana [IC 95%] |",
            "|---|---|---:|---:|---:|",
        ]
        for k in combos:
            df = pd.read_csv(out_root / k / f"audit_{k}_score_shift.csv")
            for _, r in df.iterrows():
                lines.append(
                    f"| {labels[k]} | `{r['group']}` | "
                    f"{float(r['mated_median']):.4f} ({float(r['mated_iqr']):.4f}) | "
                    f"{float(r['nonmated_median']):.4f} ({float(r['nonmated_iqr']):.4f}) | "
                    f"{float(r['median_diff']):+.4f} [{float(r['median_diff_ci_low']):+.4f}, "
                    f"{float(r['median_diff_ci_high']):+.4f}] |"
                )
        return "\n".join(lines)

    def cpu_vs_gpu() -> str:
        lines = [
            "| Modelo | Δ máximo de score (CPU vs GPU) | Δ EER (pp) | Pares com decisão divergente no limiar CPU |",
            "|---|---:|---:|---:|",
        ]
        any_pair = False
        for model in args.models:
            ck, gk = f"{model}_cpu", f"{model}_gpu"
            if ck not in summaries or gk not in summaries:
                continue
            any_pair = True
            a = pd.read_csv(out_root / ck / f"audit_{ck}_scores.csv")
            b = pd.read_csv(out_root / gk / f"audit_{gk}_scores.csv")
            diff = float(np.max(np.abs(a["similarity"].to_numpy() - b["similarity"].to_numpy())))
            thr = summaries[ck]["threshold"]
            diverging = int(np.sum((a["similarity"].to_numpy() >= thr) != (b["similarity"].to_numpy() >= thr)))
            de = (summaries[gk]["eer_global"] - summaries[ck]["eer_global"]) * 100
            lines.append(
                f"| {MODEL_LABEL[model]} | {diff:.2e} | {de:+.4f} | "
                f"{diverging} ({100 * diverging / len(a):.2f}%) |"
            )
        return "\n".join(lines) if any_pair else "_Execute CPU e GPU do mesmo modelo para comparar._"

    def inventory() -> str:
        parts = []
        for k in combos:
            files = sorted(p.name for p in (out_root / k).glob("*"))
            parts.append(f"### `{k}/` ({len(files)} arquivos)\n")
            parts.append("\n".join(f"- `{f}`" for f in files))
            parts.append("")
        return "\n".join(parts)

    cond_rows = "\n".join(
        f"| `{c}` | {COND_DESC.get(c, 'condição de verificação')} |" for c in args.benchmarks
    )
    md = rf"""# Resultados reais da auditoria de verificação 1:1 — ArcFace e AuraFace, CPU e GPU

**Escopo:** avaliação **tecnológica** (`pares estáticos 1:1`) de dois modelos reais em duas condições de dispositivo (CPU e GPU), com os 5 gráficos P0 e as métricas estatísticas de `tests/fairness_audit/`.
**Não é** avaliação operacional e **não declara conformidade** com ISO/IEC 19795-6:2012 nem ISO/IEC 19795-10:2024 (ver [§ Conformidade](#conformidade-com-as-normas-e-a-resolução-cndh-nº-172025)).

---

## 1. O que foi medido (dados reais, sem download adicional)

- **Modelos e pesos locais:**
  - `ArcFace` — `~/.insightface/models/buffalo_l/w600k_r50.onnx` via `src/embedders/arcface.py` (InsightFace `FaceAnalysis`, detector `det_10g.onnx`).
  - `AuraFace` — `Models/glintr100.onnx` via `src/embedders/auraface.py` (`embed_aligned`, sem detector).
- **Dispositivos e ambiente:** CPU (`CPUExecutionProvider`) e GPU com `CUDAExecutionProvider` efetivo confirmado no `_run_info.txt` de cada execução; `onnxruntime.preload_dlls()` carrega as DLLs CUDA no Windows. **Precisa trocar de ambiente para GPU?** Sim, se o `python` usado tiver `onnxruntime` só CPU: nesta máquina o `python` do PATH e `.venv` oferecem apenas `CPUExecutionProvider`, enquanto `.venv-gpu` oferece `CUDAExecutionProvider` (com `cublasLt64_13.dll` do pacote NVIDIA instalado). O `gen_real_audit.py` detecta isso e **redireciona automaticamente para `.venv-gpu`** quando GPU é pedida; também falha explicitamente em vez de rotular CPU como GPU. Diagnóstico: `python tests/fairness_audit/gen_real_audit.py --check-env`.
- **Dados:** {len(args.benchmarks)} benchmarks 1:1 já alinhados em 112×112 (`data/verification/<benchmark>.bin`, formato `(bins, issame_list)`).
  - Amostragem determinística (`seed={args.seed}`): **{n_gen} pares genuínos** + **{n_imp} pares impostores intra-benchmark** = **{n_pairs} pares** ({n_per_bench} pares por benchmark), **{2 * n_pairs} imagens** únicas.
  - Similaridade: produto interno entre embeddings L2 normalizados (equivalente à similaridade de cosseno); **`flip=False`** em ambos os modelos; sem detector (faces já alinhadas).
  - Os `.bin` não trazem identidade de sujeito, então `identity1 = identity2 = <benchmark>_p<pair_idx>` identifica cada par como unidade amostral: o bootstrap por identidade equivale a reamostrar **pares completos** com reposição, preservando as duas imagens do par (PR 7).
- **Limiar único global:** o EER global calculado sobre todos os pares daquela combinação modelo/dispositivo; política declarada em `_run_info.txt` (`threshold_policy: unico_global`).
- **Incerteza:** IC 95% por bootstrap (`n_bootstrap={args.n_bootstrap}`, `seed={args.bootstrap_seed}`) reamostrando os pares completos via `identity1`/`identity2`, mais intervalo de Wilson (1, n) para taxas zero em FMR/FN; `alpha=0.05`.
- **Resolução estatística (A8):** com `n_impostores_intra={n_imp}`, a menor taxa empiricamente observável é `1/n = {1/n_imp:.2e}` e o limite superior de 95% com 0 erros é `min_resolvable_far = 1 − 0.05^(1/n) = {min_far:.2e}` (`≈ 3/n = {3/n_imp:.2e}`). O alvo de referência `target_far={args.target_far}` está **abaixo da resolução da amostra e não é estimável** quando menor que `min_resolvable_far`; a curva `_threshold_curves.png` mostra explicitamente essa faixa e o `_run_info.txt` registra `min_resolvable_far`.

### ⚠️ Sobre "grupos": não há rótulos demográficos nesta máquina

Não existem colunas de sexo, raça/cor, idade auto-declarada nem arquivos de *ground truth* demográfico no repositório ou no disco local. A ISO/IEC 19795-10:2024 §5.2.1 **desaconselha inferir pertencimento demográfico diretamente da amostra biométrica** — fazer isso geraria correlações espúrias e violaria a exigência de *ground truth* associado ao sujeito (§5.2.2.1: auto-relato ou DNA quando sexo é incluído).

Por isso, **os "grupos" destes resultados são as condições de verificação dos benchmarks**, não grupos demográficos:

| Condição (`group`) | Característica |
|---|---|
{cond_rows}

A mesma infraestrutura estatística e os mesmos 5 gráficos servem para auditoria demográfica assim que um CSV com `group1,group2,identity1,identity2,label,similarity` e `label_provenance` (auto-relato) for fornecido; até lá, **qualquer conclusão sobre populações vulneráveis ou sobre o Brasil é inadmissível** (Resolução CNDH nº 17/2025, art. 6º).

---

## 2. Conformidade com as normas e a Resolução CNDH nº 17/2025

A Resolução CNDH nº 17/2025, art. 4º §1º, sugere adotar **ISO/IEC 19795-6:2012** e **ISO/IEC 19795-10:2024** como referência para demonstração científica de eficácia (e §2º recomenda testes conduzidos/validados por terceira parte). A análise documental completa está em [relatorio_resourcer_iso19795](./relatorio_resourcer_iso19795.md).

| Norma / exigência | Situação nesta entrega | O que falta para conformidade |
|---|---|---|
| **19795-6:2012, Cláusula 6** (teste operacional: planejamento, população, ground truth independente, taxa de aceitação/rejeição no limiar operacional, throughput 6.4.1, FTE 6.4.2, relatório Anexo G, registros 6.6) | **Cobertura parcial de conceitos de métrica e reporte** — FAR/FRR/EER intra-benchmark, `n` explícito, IC 95%, dispositivo efetivo, semente, política de limiar, CSV de scores | Não é teste operacional: não há câmera/fluxo, *ground truth* independente em operação, tempo de transação, FTE, FTA, taxa de aceitação/rejeição sem *ground truth*, plano pré-registrado, desvios/exclusões nem relatório no formato Anexo G. A curva DET aqui é **reprocessamento offline de pares**, não curva de operação (nota §6.4.3.2) |
| **19795-10:2024, Cláusulas 5–7** (DPM FPD/FND, >2 grupos MXOG/Gini/AEM, deslocamento de score, incerteza 6.10, FTE/FTA/tempo 6.7, plano 5.1, relato 7.1–7.6, *ground truth* demográfico 5.2.1) | **Cobertura parcial das quantidades calculáveis sobre pares estáticos** — FMR/FNMR intra-grupo separados de inter-grupo, FPD/FND (diferença + razão, sem `inf`) com IC, Gini e MXOG com Wilson para zeros, deslocamento de score, IC 95%, `*_scores.csv`, `*_run_info.txt` | **Sem AEM** (Anexo B não verificado no texto normativo oficial), **FTE/FTA e tempo de transação não medidos**, **sem *ground truth* demográfico** (os grupos são condições de benchmark), sem plano estatístico pré-registrado/tamanho amostral/potência, sem variáveis interseccionais, sem validação por terceira parte |
| **Resolução CNDH 17/2025** (art. 4º §1º, §2º; art. 6º) | Fornece evidência tecnológica reprodutível e transparente sobre dois modelos em CPU/GPU | Não substitui relatório público de impacto sobre populações vulneráveis, nem validação independente por terceira parte |

**Veredito:** **cobertura parcial, NÃO conformidade formal com nenhuma das duas normas.** Nenhum resultado desta pasta deve ser citado no TCC como "conforme à ISO/IEC 19795-6:2012" ou "conforme à ISO/IEC 19795-10:2024".

---

## 3. Como ler os 5 gráficos P0 (presentes em cada uma das pastas)

Todos os PNGs são gerados a 300 DPI por `tests/fairness_audit/fairness_plots.py` com o mesmo `threshold` do limiar único global da combinação.

1. **`*_det.png` — curva DET por condição (escala probit)**
   - Eixo X = FMR (falso positivo), eixo Y = FNMR (falso negativo), ambos em escala probit `Φ⁻¹`, com ticks anotados em probabilidade (0,1%; 1%; 5%…). Preserva resolução na cauda de baixas taxas, onde o ROC comprime tudo.
   - Curva por condição de verificação + curva global; marcadores no limiar único e `n_genuine`/`n_impostor` na legenda.
   - **Ressalva:** taxas 0 ou 1 recebem clipping derivado de `n` (`1/(2·n_gen)` e `1 − 1/(2·n_imp)`), declarado no gráfico; 0 erros observados **não** significa FAR nula (limite superior 95% ≈ `3/n`). É curva de reprocessamento *offline*, não curva operacional 19795-6 §6.4.3.2.

2. **`*_score_distributions.png` — distribuição de scores (`mated` e `non-mated`)**
   - Histograma/densidade da similaridade de cosseno por condição, separando pares genuínos (`label=1`) e impostores intra-condição (`label=0`), com a linha vertical do limiar.
   - Mostra **deslocamento de distribuição** (conceito 19795-10 §3.4–3.6, §6.9, §7.5), não apenas caudas; mediana/IQR e resumo de deslocamento também exportados em `*_score_shift.csv`.
   - **Ressalva:** diferença entre condições é *differential performance*, não prova de viés discriminatório nem de causalidade — pose, idade, compressão e iluminação são confundidores.

3. **`*_forest_ci.png` — forest plot de taxas e disparidades com IC 95%**
   - Painéis separados: **esquerda** = taxas (`FMR_intra`, `FNMR_intra`, `EER_intra` por condição) e diferenças FPD/FND, com referência neutra `0`; **direita** = razões máx/mín, com referência neutra `1`. Razão não estimável (denominador 0) aparece como tal, nunca `∞` nem ponto inventado.
   - ICs por bootstrap de pares (`seed={args.bootstrap_seed}`, `n_bootstrap={args.n_bootstrap}`) e Wilson para taxas zero; `n` anotado por linha.
   - **Ressalva:** ICs largos refletem o tamanho amostral de {n_per_bench} pares/condição; sobreposição de ICs não é teste formal de equivalência.

4. **`*_confusion_heatmap.png` — matriz `group1 × group2` de FMR**
   - Diagonal = **FMR intra-condição** (usada nas métricas de equidade, conforme NIST IR 8429 §2); fora da diagonal = **FMR inter-condição** (mantido separado, sem misturar na equidade).
   - Escala log10, `n_imp` e limite superior (3/n) anotados nas células sem erro.

5. **`*_threshold_curves.png` — FAR e FRR vs limiar**
   - Curvas de FAR (impostores intra-condição) e FRR (genuínos) ao variar o limiar, com a linha do `target_far={args.target_far}` e a faixa de resolução mínima `≈ 1/n … 3/n`.
   - Mostra explicitamente se `target_far` está **abaixo da resolução** de `n_imp={n_imp}`; não se plota "FAR = 0" como sucesso.

---

## 4. Resultados reais consolidados

### 4.1 Visão geral ({len(combos)} combinações)

{table_summary()}

### 4.2 FMR intra-condição no limiar único (EER global)

{table_conditions('FMR_intra')}

### 4.3 FNMR intra-condição no limiar único (EER global)

{table_conditions('FNMR_intra')}

### 4.4 EER intra-condição (contexto, não manchete operacional)

{table_conditions('EER')}

### 4.5 Equidade entre as condições (>2 grupos: 19795-10 §6.5.2/§6.5.3)

{table_equitability('FMR_intra')}

{table_equitability('FNMR_intra')}

> Menor Gini e menor MXOG indicam menor concentração de erro. Zeros são substituídos pelo limite inferior de Wilson `(1, n)` — o menor valor estatisticamente sustentável — e não por `ε` arbitrário; quando não há `n`, o valor é reportado como `não estimável`.

### 4.6 Deslocamento de scores (mated vs non-mated, por condição)

{table_shift()}

### 4.7 Reproduzibilidade CPU × GPU

{cpu_vs_gpu()}

> Provider efetivo conferido no `_run_info.txt` de cada execução. Pequenas divergências de ponto flutuante entre CUDA e CPU são esperadas e podem inverter decisões de pares exatamente próximos do limiar (contagem explícita na tabela); por isso o limiar e o EER são reportados **por combinação**, não substituídos entre dispositivos. O tempo de embedding é informativo (lote de faces já alinhadas, sem detector e sem carga controlada — não é *throughput* normativo de 19795-6 §6.4.1 nem duração de transação de 19795-10 §6.7).

---

## 5. O que **NÃO** afirmar a partir destes resultados

- ❌ "Os scripts / o sistema são **conformes** à ISO/IEC 19795-6:2012 ou à ISO/IEC 19795-10:2024." → **Cobertura parcial de conceitos**; não há protocolo operacional, FTE/FTA, tempo de transação, *ground truth* demográfico nem relatório padronizado.
- ❌ "A taxa de erro operacional é FAR = x% / FRR = y%." → São FMR/FNMR de **pares estáticos com *ground truth* de benchmark**; em operação real sem *ground truth* independente, reporta-se taxa de aceitação/rejeição do sistema (19795-6 §5.2, §6.4.3.2).
- ❌ "A curva DET/ROC descreve o desempenho em todos os limiares da operação." → É reprocessamento *offline*; a captura operacional pode parar no limiar e o comportamento do sujeito pode mudar (§6.4.3.2).
- ❌ "FAR = 0 para a condição X" ou "atingimos FAR ≤ 10⁻⁴". → Com `n_imp={n_imp}`, 0 erros implica apenas limite superior 95% ≈ `3/n = {3/n_imp:.2e}`; alvos abaixo de `min_resolvable_far` são **não mensuráveis** nesta amostra.
- ❌ "Há viés demográfico / racismo algorítmico no Brasil." → Não há rótulos demográficos nem amostra brasileira aqui; as condições são benchmarks 1:1 alinhados, e disparidade medida é *differential performance*, não causalidade ou discriminação intencional.
- ❌ "Raça/etnia/gênero foram inferidos da face." → Vedado pela lógica da 19795-10 §5.2.1; demografia exige *ground truth* associado ao sujeito (auto-relato/DNA, §5.2.2.1).
- ❌ "AUC/EER comprovam equivalência entre modelos/condições." → AUC integral pode inverter a ordenação na região de baixo FMR; usar DET + erro a FAR fixo + ICs.
- ❌ "Este tempo de embedding é o throughput do sistema." → É tempo de processamento em lote de faces já alinhadas, sem detector e sem carga controlada; não mede transação completa.

---

## 6. Arquivos por combinação

Cada pasta `results/fairness_audit/<modelo>_<device>/` contém:
`*_scores.csv` (todos os pares e scores reais), `*_fmr_matrix.csv`, `*_ci.csv`, `*_metrics.csv`, `*_score_shift.csv`, `*_disparities.csv`, `*_equitability.csv` (e `*_FMR_intra_equitability.csv`, `*_FNMR_intra_equitability.csv`), `*_summary.json`, `*_run_info.txt` e os **5 PNGs P0** (`*_det.png`, `*_score_distributions.png`, `*_forest_ci.png`, `*_confusion_heatmap.png`, `*_threshold_curves.png`).

{inventory()}

### Reprodutibilidade

A partir da raiz do projeto (sem download; usa apenas os `.bin` e os pesos locais):

```powershell
# Diagnostico de ambiente (mostra interpretador, onnxruntime e providers)
python tests/fairness_audit/gen_real_audit.py --check-env

# Todas as 4 combinacoes reais + este .MD (~15 min em CPU + GPU)
# Funciona com o python do PATH: o script redireciona automaticamente para .venv-gpu quando GPU e pedida
python tests/fairness_audit/gen_real_audit.py

# Se quiser escolher o ambiente explicitamente (equivalente ao comando acima nesta maquina):
.venv-gpu\Scripts\python.exe tests/fairness_audit/gen_real_audit.py

# Somente CPU (funciona em qualquer ambiente com onnxruntime CPU, sem GPU/CUDA):
python tests/fairness_audit/gen_real_audit.py --devices cpu

# Exemplo rapido, só AuraFace na GPU e 20 pares por benchmark (nao substitui os resultados completos)
python tests/fairness_audit/gen_real_audit.py --models auraface --devices gpu --n-genuine-per-bench 10 --n-impostor-per-bench 10 --output results/fairness_audit/teste_rapido

# Auditoria com CSV proprio (colunas group1,group2,identity1,identity2,label,similarity)
python tests/fairness_audit/audit_demographic.py --csv <seu_csv> --output results/fairness_audit/<prefixo> --model arcface --device cpu
```

**Ambiente para GPU, em resumo:** o `python` do PATH e `.venv` rodam só CPU (`CPUExecutionProvider`); `.venv-gpu` roda CPU e GPU (`CUDAExecutionProvider`, RTX 5060, driver 617.14). Não é preciso ativar manualmente o `.venv-gpu` para o comando padrão, porque o script faz o redirecionamento; se `.venv-gpu` não existir ou CUDA não estiver disponível, o script avisa e falha em vez de gerar resultado GPU falso.

Opções principais: `--models arcface auraface`, `--devices cpu gpu`, `--benchmarks lfw cfp_fp agedb_30 calfw cplfw`, `--n-genuine-per-bench`, `--n-impostor-per-bench`, `--seed`, `--bootstrap-seed`, `--n-bootstrap`, `--target-far`, `--batch-size`, `--output`, `--no-md`, `--check-env`.

**Última observação sobre o limiar:** o valor reportado é o EER global de cada combinação, calculado sobre os mesmos pares reais; os CSVs `_scores.csv` permitem recalcular qualquer limiar, FMR/FNMR e IC sem re-executar os modelos.
"""
    path = out_root / "RESULTADOS_AUDITORIA_REAL.MD"
    path.write_text(md, encoding="utf-8")
    print(f"Relatorio MD gerado: {path} ({len(md)} caracteres)", flush=True)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gera resultados REAIS (ArcFace/AuraFace x CPU/GPU) dos 5 graficos P0 e do .MD explicativo."
    )
    p.add_argument("--output", default="results/fairness_audit", help="Pasta de saida (relativa a raiz do repo, se nao absoluta)")
    p.add_argument("--models", nargs="+", choices=list(EXTRACTORS), default=list(EXTRACTORS))
    p.add_argument("--devices", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    p.add_argument("--n-genuine-per-bench", type=int, default=500)
    p.add_argument("--n-impostor-per-bench", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--n-bootstrap", type=int, default=300)
    p.add_argument("--target-far", type=float, default=1e-4)
    p.add_argument("--no-md", action="store_true", help="Nao reescreve RESULTADOS_AUDITORIA_REAL.MD")
    p.add_argument("--check-env", action="store_true", help="Mostra interpretador/providers e orienta CPU vs GPU, sem gerar resultados")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_env:
        check_env()
        return
    if "gpu" in args.devices:
        ensure_gpu_runtime()
    out_root = Path(args.output)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore", message="Expected shape from model")
    preload_cuda_dlls()

    t0 = time.perf_counter()
    pairs_base, images, pair_images = build_real_pairs(
        args.benchmarks, args.n_genuine_per_bench, args.n_impostor_per_bench
    )
    print(
        f"Pares reais carregados: {len(pairs_base)} pares, {len(images)} imagens "
        f"(raiz do projeto: {ROOT})",
        flush=True,
    )

    summaries = {}
    for model in args.models:
        for device in args.devices:
            key = f"{model}_{device}"
            summaries[key] = run_combo(model, device, pairs_base, images, pair_images, args, out_root)

    with open(out_root / "resultados_reais_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    if not args.no_md:
        write_report_md(out_root, summaries, args)
    print(f"TODAS AS {len(summaries)} COMBINACOES CONCLUIDAS em {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
