"""CLI: enroll, identify, gallery, prepare-lfw, train-adapter, evaluate, verify, plot-comparison."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from typing import Callable
from pathlib import Path

from src.data.lfw import LFW_ROOT, load_splits, prepare_lfw
from src.data.identity_datasets import SUPPORTED_DATASETS, prepare_identity_dataset
from src.data.verification import (
    DEFAULT_VERIFICATION_DIR,
    VERIFICATION_BENCHMARKS,
    format_dataset_sources,
    load_aligned_bin,
    prepare_verification_bins,
    resolve_benchmark_names,
)
from src.evaluation import DEFAULT_THRESHOLD, FaceComparator
from src.finetuning import (
    DEFAULT_ADAPTER_PATH,
    extract_frozen_embeddings,
    train_linear_adapter,
)
from src.gallery import FaceGallery
from src.gallery_builder import GalleryJob
from src.metrics import (
    append_metrics_table_row,
    calibrate_threshold,
    collect_calibration_scores,
    enroll_from_split_items,
    evaluate_identification,
    save_metrics_csv,
    save_metrics_summary,
)
from src.embedders.base import FaceEmbedder
from src.models import FaceDetection, get_embedder, resolve_device
from src.preprocessing import ImageLoadError, load_image
from src.visualization import save_identification_figure

RESULTS_DIR = Path("results")
DEFAULT_GALLERY_DIR = Path("data/gallery")
DEFAULT_INDEX_PATH = RESULTS_DIR / "gallery.npz"
DEFAULT_JSON_PATH = RESULTS_DIR / "identification.json"
DEFAULT_FIGURE_PATH = RESULTS_DIR / "identification.png"
DEFAULT_SPLITS_PATH = LFW_ROOT / "splits.json"
DEFAULT_METRICS_CSV = RESULTS_DIR / "metrics.csv"
DEFAULT_VERIFICATION_RESULTS = RESULTS_DIR / "verification"
DEFAULT_COMPARISON_FIGURES = RESULTS_DIR / "figures"


def _add_model_adapter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="arcface",
        help="Extrator: arcface (buffalo_l) ou auraface (glintr100+YuNet); cosface é stub.",
    )
    parser.add_argument(
        "--adapter",
        default="none",
        help="none = modelo puro; ou caminho para results/adapters/*.pt (só ArcFace).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help=(
            "cpu força CPU nos dois modelos; cuda pede GPU; auto usa GPU se "
            "haver e cai para CPU com aviso no resultado."
        ),
    )
    parser.add_argument(
        "--ctx-id",
        type=int,
        default=-1,
        help="Legado InsightFace: -1 CPU, 0 GPU. Use --device para os dois modelos.",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "ArcFace (buffalo_l) e AuraFace (glintr100 + YuNet): galeria 1:N, "
            "adaptador leve e verificação 1:1 nos benchmarks InsightFace."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll_parser = subparsers.add_parser(
        "enroll",
        help="Cadastra identidades a partir de data/gallery/<identidade>/",
    )
    enroll_parser.add_argument(
        "--gallery",
        default=str(DEFAULT_GALLERY_DIR),
        help="Pasta raiz da galeria (subpastas = identidades).",
    )
    enroll_parser.add_argument(
        "--output",
        default=str(DEFAULT_INDEX_PATH),
        help="Arquivo .npz com o índice da galeria (gitignored).",
    )
    _add_model_adapter_args(enroll_parser)

    identify_parser = subparsers.add_parser(
        "identify",
        help="Busca a identidade de uma imagem na galeria.",
    )
    identify_parser.add_argument("--image", required=True, help="Imagem de consulta.")
    identify_parser.add_argument(
        "--gallery",
        default=None,
        help="Pasta da galeria. Se omitido, use --index.",
    )
    identify_parser.add_argument(
        "--index",
        default=None,
        help="Índice .npz gerado pelo enroll. Alternativa a --gallery.",
    )
    identify_parser.add_argument(
        "--face-index",
        type=int,
        default=None,
        help=(
            "Índice do rosto na consulta quando houver mais de uma detecção. "
            "No AuraFace as faces saem da maior para a menor área da bbox "
            "(índice 0 = maior rosto)."
        ),
    )
    identify_parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Limiar de similaridade de cosseno (prefira o valor calibrado na val).",
    )
    identify_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Quantidade de candidatos no ranking do JSON.",
    )
    identify_parser.add_argument(
        "--output-json",
        default=str(DEFAULT_JSON_PATH),
        help="Arquivo JSON de saída (sem embeddings).",
    )
    identify_parser.add_argument(
        "--output-figure",
        default=str(DEFAULT_FIGURE_PATH),
        help="Figura Matplotlib com o resultado.",
    )
    _add_model_adapter_args(identify_parser)

    prepare_parser = subparsers.add_parser(
        "prepare-lfw",
        help="Baixa LFW, gera splits train/val/test e layout gallery/query.",
    )
    prepare_parser.add_argument(
        "--root",
        default=str(LFW_ROOT),
        help="Pasta raiz do LFW (gitignored).",
    )
    prepare_parser.add_argument(
        "--min-images",
        type=int,
        default=5,
        help="Mínimo de fotos por identidade no treino do adaptador.",
    )
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.add_argument(
        "--no-download",
        action="store_true",
        help="Não baixa; espera data/lfw/raw já populado.",
    )
    prepare_parser.add_argument(
        "--force-download",
        action="store_true",
        help="Baixa de novo mesmo se raw/ já existir.",
    )
    prepare_parser.add_argument(
        "--archive",
        default=None,
        help="Caminho local para lfw.tgz (pula o download pela rede).",
    )

    prepare_dataset_parser = subparsers.add_parser(
        "prepare-dataset",
        help=(
            "Prepara dataset em 1:N: splits + gallery/query. "
            "Baixa automaticamente apenas lfw quando --raw-dir não é informado; "
            "os demais exigem download manual com --raw-dir. "
            "Benchmarks 1:1 (.bin) usam prepare-verification."
        ),
    )
    prepare_dataset_parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        required=True,
        help="Layout de entrada: celeba, celeba_hq, vggface2, generic, lfw ou facescrub.",
    )
    prepare_dataset_parser.add_argument(
        "--raw-dir",
        default=None,
        help="Pasta local já baixada (sem tocar na rede).",
    )
    prepare_dataset_parser.add_argument(
        "--download",
        action="store_true",
        help="Força tentativa de auto-download (padrão quando --raw-dir é omitido).",
    )
    prepare_dataset_parser.add_argument(
        "--no-download",
        action="store_true",
        help="Nunca baixa; exige --raw-dir apontando para dados locais.",
    )
    prepare_dataset_parser.add_argument(
        "--root",
        default=None,
        help="Pasta de saída (default: data/<dataset>).",
    )
    prepare_dataset_parser.add_argument(
        "--min-images",
        type=int,
        default=5,
        help="Mínimo de fotos por identidade no treino do adaptador.",
    )
    prepare_dataset_parser.add_argument("--seed", type=int, default=42)
    prepare_dataset_parser.add_argument(
        "--no-materialize",
        action="store_true",
        help="Não cria gallery/ e query/ a partir do split de teste.",
    )

    train_parser = subparsers.add_parser(
        "train-adapter",
        help="Treina LinearAdapter com embeddings congelados buffalo_l (CE).",
    )
    train_parser.add_argument(
        "--splits",
        default=str(DEFAULT_SPLITS_PATH),
        help="JSON de splits gerado por prepare-lfw.",
    )
    train_parser.add_argument(
        "--output",
        default=str(DEFAULT_ADAPTER_PATH),
        help="Checkpoint do adaptador.",
    )
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    _add_model_adapter_args(train_parser)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Avalia baseline ou adaptador no split de teste (threshold na val).",
    )
    evaluate_parser.add_argument(
        "--splits",
        default=str(DEFAULT_SPLITS_PATH),
        help="JSON de splits gerado por prepare-lfw.",
    )
    evaluate_parser.add_argument(
        "--metrics-csv",
        default=str(DEFAULT_METRICS_CSV),
        help="CSV resumo acumulado (sem embeddings).",
    )
    evaluate_parser.add_argument(
        "--output-json",
        default=str(RESULTS_DIR / "evaluation_summary.json"),
        help="JSON resumo desta execução.",
    )
    evaluate_parser.add_argument(
        "--output-detail-csv",
        default=str(RESULTS_DIR / "evaluation_detail.csv"),
        help="CSV por query.",
    )
    evaluate_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Se informado, fixa o threshold (pula calibração na val).",
    )
    _add_model_adapter_args(evaluate_parser)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Verificação 1:1 nos .bin InsightFace (LFW, CFP-FP, AgeDB-30, CALFW, CPLFW).",
    )
    verify_parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(VERIFICATION_BENCHMARKS),
        help="Benchmarks: lfw cfp_fp agedb_30 calfw cplfw.",
    )
    verify_parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_VERIFICATION_DIR),
        help="Pasta com os .bin (prepare-verification).",
    )
    verify_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_VERIFICATION_RESULTS),
        help=(
            "Pasta dos resultados. Cada modelo grava em <output-dir>/<modelo>/ "
            "(JSON e CSV por base, ROC e summary remontado)."
        ),
    )
    verify_parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
        help=(
            "cpu força CPUExecutionProvider/ctx_id=-1; cuda pede "
            "CUDAExecutionProvider/ctx_id=0; auto escolhe GPU se houver."
        ),
    )
    verify_parser.add_argument(
        "--flip",
        action="store_true",
        help="Soma embedding original + espelhado e renormaliza (protocolo InsightFace).",
    )
    verify_parser.add_argument(
        "--roc",
        action="store_true",
        help="Salva a curva ROC (JSON + PNG) de cada benchmark.",
    )
    verify_parser.add_argument("--batch-size", type=int, default=64)
    verify_parser.add_argument("--n-folds", type=int, default=10)
    verify_parser.add_argument(
        "--model",
        default="arcface",
        help="Extrator: arcface ou auraface (ambos com embed_aligned).",
    )
    verify_parser.add_argument(
        "--adapter",
        default="none",
        help="none = modelo puro; ou caminho para results/adapters/*.pt (só ArcFace).",
    )

    plot_parser = subparsers.add_parser(
        "plot-comparison",
        help="Gera figuras e tabelas comparativas da verificação 1:1.",
    )
    plot_parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_VERIFICATION_RESULTS),
        help="Pasta com results/verification/<modelo>/ (JSON e ROC).",
    )
    plot_parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Pasta das figuras PNG e dos resumos CSV/MD. "
            "Padrão: results/figures/cpu ou results/figures/gpu, "
            "conforme o dispositivo efetivo."
        ),
    )
    plot_parser.add_argument(
        "--device-label",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help=(
            "Rótulo de dispositivo gravado nos resumos e usado na pasta "
            "padrão (auto detecta pelo provider efetivo nos JSON)."
        ),
    )
    plot_parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Modelos a comparar. Padrão: todas as pastas em --results-dir.",
    )
    plot_parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        help="Benchmarks: lfw cfp_fp agedb_30 calfw cplfw. Padrão: os encontrados.",
    )
    plot_parser.add_argument(
        "--efficiency-file",
        default=None,
        help=(
            "CSV ou JSON com latência/vazão no mesmo hardware. "
            "Sem este arquivo, quality_vs_efficiency.png não é gerado."
        ),
    )
    plot_parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolução das figuras PNG (padrão: 300).",
    )

    prepare_verification_parser = subparsers.add_parser(
        "prepare-verification",
        help="Baixa ou extrai os .bin de verificação (não versionar).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=format_dataset_sources(),
    )
    prepare_verification_parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(VERIFICATION_BENCHMARKS),
        help="Quais .bin preparar. Padrão: os cinco.",
    )
    prepare_verification_parser.add_argument(
        "--output",
        default=str(DEFAULT_VERIFICATION_DIR),
        help="Pasta de destino (gitignored).",
    )
    prepare_verification_parser.add_argument(
        "--source",
        choices=("huggingface", "archive", "local"),
        default="huggingface",
        help="huggingface baixa o espelho dos .bin; archive lê zip/tar/pasta; local só confere.",
    )
    prepare_verification_parser.add_argument(
        "--archive",
        default=None,
        help="Zip, tar ou pasta do faces_emore / MS1M-RetinaFace. Copia só os .bin.",
    )
    prepare_verification_parser.add_argument(
        "--url-template",
        default=None,
        help="URL alternativa com {filename}. Padrão: espelho Hugging Face.",
    )
    prepare_verification_parser.add_argument(
        "--force",
        action="store_true",
        help="Baixa ou extrai de novo mesmo se o .bin já existir.",
    )

    gallery_parser = subparsers.add_parser(
        "gallery",
        help="Gera galeria facial com detecção YuNet (interface Desktop ou --headless).",
    )
    gallery_parser.add_argument(
        "--input",
        required=True,
        help="Pasta com as imagens de exemplo (varredura recursiva).",
    )
    gallery_parser.add_argument(
        "--output",
        default=str(DEFAULT_GALLERY_DIR),
        help="Pasta da galeria gerada (padrão: data/gallery).",
    )
    gallery_parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.8,
        help="Confiança mínima do YuNet para aceitar uma detecção (padrão: 0.8).",
    )
    gallery_parser.add_argument(
        "--det-size",
        type=int,
        default=640,
        help=(
            "Lado da escala menor da detecção YuNet em múltiplas escalas "
            "(padrão: 640)."
        ),
    )
    gallery_parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help=(
            "Maior lado da escala maior da detecção YuNet; 0 usa a imagem "
            "original (padrão: 1280)."
        ),
    )
    gallery_parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Reprocessa imagens marcadas como erro no manifesto.",
    )
    gallery_parser.add_argument(
        "--headless",
        action="store_true",
        help="Processa todas as imagens pendentes sem abrir a interface Desktop.",
    )

    return parser.parse_args(argv)


def build_extractor(args: argparse.Namespace) -> FaceEmbedder:
    adapter = getattr(args, "adapter", "none")
    model = getattr(args, "model", "arcface")
    ctx_id, providers = resolve_device(
        getattr(args, "device", None),
        ctx_id=getattr(args, "ctx_id", -1),
        providers=getattr(args, "providers", None),
    )
    return get_embedder(
        model_name=model,
        adapter=adapter,
        ctx_id=ctx_id,
        providers=providers,
    )


def select_face(
    detections: list[FaceDetection],
    face_index: int | None,
    label: str = "consulta",
) -> tuple[FaceDetection, int]:
    if not detections:
        raise ValueError(f"Nenhum rosto detectado na imagem de {label}.")

    if len(detections) == 1:
        index = 0 if face_index is None else face_index
    elif face_index is None:
        raise ValueError(
            f"A imagem de {label} tem {len(detections)} rostos. "
            "Informe --face-index explicitamente."
        )
    else:
        index = face_index

    if index < 0 or index >= len(detections):
        raise ValueError(
            f"Índice {index} inválido para a imagem de {label} "
            f"({len(detections)} rosto(s) detectado(s))."
        )
    return detections[index], index


def run_enroll(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    args = parse_args(argv)
    if args.command != "enroll":
        raise ValueError("Comando esperado: enroll")

    extractor = extractor or build_extractor(args)
    gallery, report = FaceGallery.enroll(
        args.gallery,
        extractor,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Geração cancelada pelo usuário.")
    if not gallery.records:
        raise ValueError(
            "Nenhum rosto cadastrado. Verifique as pastas em "
            f"{args.gallery} (uma subpasta por identidade, uma face por foto)."
        )

    output_path = gallery.save(args.output)
    print(f"Modelo: {getattr(extractor, 'name', args.model)}")
    print(f"Identidades cadastradas: {len({record.identity for record in gallery.records})}")
    print(f"Registros (fotos) cadastrados: {report.enrolled}")
    if report.skipped:
        print(f"Arquivos ignorados: {len(report.skipped)}")
        for item in report.skipped:
            print(f"  - {item}")
    print(f"Índice salvo em: {output_path}")
    return {
        "gallery": str(Path(args.gallery)),
        "output": str(output_path),
        "enrolled": report.enrolled,
        "skipped": report.skipped,
        "identities": sorted({record.identity for record in gallery.records}),
        "model": getattr(extractor, "name", args.model),
        "adapter": args.adapter,
    }


def _load_gallery_for_identify(
    args: argparse.Namespace,
    extractor: FaceEmbedder,
) -> FaceGallery:
    if args.index:
        return FaceGallery.load(args.index)
    if args.gallery:
        gallery, report = FaceGallery.enroll(args.gallery, extractor)
        if report.skipped:
            print(f"Arquivos ignorados no cadastro sob demanda: {len(report.skipped)}")
            for item in report.skipped:
                print(f"  - {item}")
        return gallery
    raise ValueError("Informe --index ou --gallery para a busca.")


def run_identify(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
) -> dict:
    args = parse_args(argv if argv is not None else None)
    if args.command != "identify":
        raise ValueError("Comando esperado: identify")
    if args.index is None and args.gallery is None:
        args.gallery = str(DEFAULT_GALLERY_DIR)

    extractor = extractor or build_extractor(args)
    query_image = load_image(args.image)
    query_detections = extractor.extract(query_image)
    print(f"Consulta: {len(query_detections)} rosto(s) detectado(s).")
    query_face, query_index = select_face(query_detections, args.face_index)

    gallery = _load_gallery_for_identify(args, extractor)
    if not gallery.records:
        raise ValueError("A galeria está vazia. Cadastre identidades antes de buscar.")

    comparator = FaceComparator(threshold=args.threshold)
    identification = comparator.identify(
        query_face.embedding,
        gallery.records,
        top_k=args.top_k,
    )

    print(f"Modelo: {getattr(extractor, 'name', args.model)} | adapter: {args.adapter}")
    print(f"Índice selecionado na consulta: {query_index}")
    print(f"Registros na galeria: {len(gallery.records)}")
    print(f"Melhor similaridade: {identification.similarity:.4f}")
    print(f"Threshold: {identification.threshold:.4f}")
    if identification.matched:
        print(f"Resultado: match com '{identification.identity}'.")
    else:
        print("Resultado: não encontrado na galeria.")

    payload = {
        "query_image": str(Path(args.image)),
        "n_faces_query": len(query_detections),
        "face_index": query_index,
        "matched": identification.matched,
        "identity": identification.identity,
        "similarity": identification.similarity,
        "threshold": identification.threshold,
        "best_gallery_image": identification.best_gallery_path,
        "model": getattr(extractor, "name", args.model),
        "adapter": args.adapter,
        "candidates": [
            {
                "identity": candidate.identity,
                "similarity": candidate.similarity,
                "image_path": candidate.image_path,
            }
            for candidate in identification.candidates
        ],
    }

    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"JSON salvo em: {json_path}")

    gallery_image = None
    gallery_detections = None
    if identification.matched and identification.best_gallery_path:
        gallery_image = load_image(identification.best_gallery_path)
        matched_record = next(
            record
            for record in gallery.records
            if record.image_path == identification.best_gallery_path
            and record.identity == identification.identity
        )
        gallery_detections = [gallery.as_detection(matched_record)]

    figure_path = save_identification_figure(
        query_image,
        query_detections,
        query_index,
        identification,
        args.output_figure,
        gallery_image=gallery_image,
        gallery_detections=gallery_detections,
    )
    print(f"Figura salva em: {figure_path}")
    return payload


def run_gallery(
    argv: list[str] | None = None,
    job: GalleryJob | None = None,
) -> dict:
    """Constrói a galeria em modo headless ou abre a interface Desktop."""
    args = parse_args(argv)
    if args.command != "gallery":
        raise ValueError("Comando esperado: gallery")

    if job is None:
        job = GalleryJob(
            input_dir=args.input,
            output_dir=args.output,
            score_threshold=args.score_threshold,
            det_size=(args.det_size, args.det_size),
            max_side=args.max_side,
            retry_errors=args.retry_errors,
        )

    if args.headless:
        for path in job.iter_new_images():
            try:
                faces = job.detect_image(path)
            except (ImageLoadError, ValueError, FileNotFoundError, OSError) as error:
                job.record_result(path, [], error=error)
            else:
                job.record_result(path, faces)

        stats = job.stats()
        print(f"Entrada: {job.input_dir} | galeria: {job.output_dir}")
        print(
            f"Processadas: {stats['processed']}/{stats['total']} | "
            f"com rosto: {stats['with_face']} | sem rosto: {stats['no_face']} | "
            f"erros: {stats['errors']}"
        )
        print(f"Manifesto: {job.manifest_path}")
        return {"stats": stats, "manifest": str(job.manifest_path)}

    from src.gallery_ui import launch_gallery

    launch_gallery(job)
    return {"launched_ui": True, "manifest": str(job.manifest_path)}


def run_prepare_lfw(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.command != "prepare-lfw":
        raise ValueError("Comando esperado: prepare-lfw")

    report = prepare_lfw(
        root=args.root,
        download=not args.no_download,
        force_download=args.force_download,
        min_images=args.min_images,
        seed=args.seed,
        materialize=True,
        archive=args.archive,
    )
    print(f"LFW em: {report.root}")
    print(f"Identidades raw: {report.n_identities_raw}")
    print(f"Train adapter: {report.n_train_identities} identidades")
    print(f"Val: {report.n_val_identities} | Test gallery: {report.n_test_gallery_identities}")
    print(f"Open-set: {report.n_test_open_set_identities}")
    print(f"Galeria teste: {report.n_gallery_images} | Queries: {report.n_query_images}")
    print(f"Splits: {report.splits_path}")
    return {
        "root": report.root,
        "splits_path": report.splits_path,
        "n_identities_raw": report.n_identities_raw,
        "n_train_identities": report.n_train_identities,
        "n_val_identities": report.n_val_identities,
        "n_test_gallery_identities": report.n_test_gallery_identities,
        "n_test_open_set_identities": report.n_test_open_set_identities,
        "n_gallery_images": report.n_gallery_images,
        "n_query_images": report.n_query_images,
    }


# Orientação para datasets com portão de registro/licença ou layout próprio do usuário.
MANUAL_DOWNLOAD_GUIDANCE: dict[str, str] = {
    "celeba": (
        "CelebA exige registro e as anotações de identidade são liberadas mediante solicitação. "
        "Baixe img_align_celeba/ e Anno/identity_CelebA.txt em "
        "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html e execute "
        "python -m src.main prepare-dataset --dataset celeba --raw-dir CAMINHO"
    ),
    "celeba_hq": (
        "CelebA-HQ exige aceite de termos e download manual. "
        "Baixe CelebA-HQ-img/ e CelebA-HQ-identity.txt da origem oficial "
        "(https://github.com/NVlabs/CelebA-HQ) e execute "
        "python -m src.main prepare-dataset --dataset celeba_hq --raw-dir CAMINHO"
    ),
    "vggface2": (
        "VGGFace2 exige registro e uso acadêmico/não comercial. "
        "Baixe o subset desejado em https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/ "
        "e execute python -m src.main prepare-dataset --dataset vggface2 --raw-dir CAMINHO "
        "(aponte para test/ ou para a raiz com subpasta test/)"
    ),
    "facescrub": (
        "FaceScrub exige solicitação aos autores. "
        "Baixe actors/ e actresses/ com seus arquivos_users_normal_bbox.txt "
        "(http://vintage.winklerbros.net/facescrub.html) e execute "
        "python -m src.main prepare-dataset --dataset facescrub --raw-dir CAMINHO"
    ),
    "generic": (
        "O dataset genérico não tem fonte oficial de download. "
        "Organize pastas por identidade (<pasta>/<id>/*.jpg) e execute "
        "python -m src.main prepare-dataset --dataset generic --raw-dir CAMINHO"
    ),
}

def _download_dataset(dataset: str, raw_dir: Path | None, download: bool) -> Path:
    """Resolve a pasta raw para prepare-dataset, baixando somente LFW.

    CelebA e os demais exigem download manual com --raw-dir por licença/registro.
    Benchmarks 1:1 (.bin: cfp_fp, agedb_30, calfw, cplfw) pertencem a
    prepare-verification e não são aceitos aqui.
    """
    if raw_dir is not None:
        return Path(raw_dir)

    if not download:
        raise ValueError(
            "É necessário informar --raw-dir quando --no-download é usado."
        )

    if dataset in MANUAL_DOWNLOAD_GUIDANCE:
        raise ValueError(
            f"Download automático não disponível para {dataset}. "
            + MANUAL_DOWNLOAD_GUIDANCE[dataset]
        )

    if dataset != "lfw":
        raise ValueError(f"Download automático não implementado para {dataset}.")

    target = Path("data") / dataset / "raw"
    try:
        from src.data.lfw import download_lfw

        download_lfw(target)
        return target
    except Exception as error:
        # Não deixa pastas parciais/enganosas quando o download falha.
        import shutil

        shutil.rmtree(target, ignore_errors=True)
        parent = target.parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
        for leftover in (parent / "lfw.tgz.part", parent / "lfw.tgz"):
            leftover.unlink(missing_ok=True)
        raise ValueError(
            f"Falha ao baixar LFW: {error}. "
            "Baixe lfw.tgz manualmente e execute "
            "python -m src.main prepare-dataset --dataset lfw --raw-dir CAMINHO"
        ) from error


def run_prepare_dataset(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.command != "prepare-dataset":
        raise ValueError("Comando esperado: prepare-dataset")

    if args.no_download and args.download:
        raise ValueError("Não use --download junto com --no-download.")

    should_download = args.download or (args.raw_dir is None and not args.no_download)
    raw_dir = _download_dataset(args.dataset, args.raw_dir, should_download)

    root = Path(args.root) if args.root else Path("data") / args.dataset
    report = prepare_identity_dataset(
        root,
        dataset=args.dataset,
        raw_dir=raw_dir,
        min_images=args.min_images,
        seed=args.seed,
        materialize=not args.no_materialize,
    )
    print(f"Dataset {report.dataset} em: {report.root}")
    print(f"Identidades raw: {report.n_identities_raw}")
    print(f"Linhas de anotação ignoradas: {report.ignored_annotation_lines}")
    print(f"Train adapter: {report.n_train_identities} identidades")
    print(
        f"Val: {report.n_val_identities} | "
        f"Test gallery: {report.n_test_gallery_identities}"
    )
    print(f"Open-set: {report.n_test_open_set_identities}")
    print(f"Identidades escassas/ignoradas: {report.n_identities_ignored}")
    print(
        f"Galeria teste: {report.n_gallery_images} | "
        f"Queries: {report.n_query_images}"
    )
    print(f"Splits: {report.splits_path}")
    return {
        "root": report.root,
        "dataset": report.dataset,
        "splits_path": report.splits_path,
        "n_identities_raw": report.n_identities_raw,
        "n_train_identities": report.n_train_identities,
        "n_val_identities": report.n_val_identities,
        "n_test_gallery_identities": report.n_test_gallery_identities,
        "n_test_open_set_identities": report.n_test_open_set_identities,
        "n_identities_ignored": report.n_identities_ignored,
        "n_identities_scarce": report.n_identities_scarce,
        "n_gallery_images": report.n_gallery_images,
        "n_query_images": report.n_query_images,
        "ignored_annotation_lines": report.ignored_annotation_lines,
    }


def run_train_adapter(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
) -> dict:
    args = parse_args(argv)
    if args.command != "train-adapter":
        raise ValueError("Comando esperado: train-adapter")

    # Treino sempre sobre embeddings congelados do buffalo_l (sem adaptador).
    # build_extractor resolve --device para a extração (e args.device vale no torch).
    if extractor is None:
        args.adapter = "none"
        extractor = build_extractor(args)

    splits = load_splits(args.splits)
    train_images = splits["train_adapter"]["images"]
    if not train_images:
        raise ValueError("Split train_adapter vazio. Rode prepare-lfw antes.")

    paths = [item.get("absolute_path") or item["path"] for item in train_images]
    identities = [str(item["identity"]) for item in train_images]
    print(f"Extraindo embeddings congelados ({len(paths)} imagens)...")
    embeddings, labels, kept, skipped = extract_frozen_embeddings(
        paths, identities, extractor
    )
    print(f"Embeddings válidos: {len(kept)} | ignorados: {len(skipped)}")

    report = train_linear_adapter(
        embeddings,
        labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        output_path=args.output,
        seed=args.seed,
    )
    print(f"Adaptador salvo em: {report.checkpoint}")
    print(
        f"Identidades: {report.n_identities} | samples: {report.n_samples} | "
        f"loss final: {report.final_loss:.4f} | device: {report.device}"
    )
    return {
        "checkpoint": report.checkpoint,
        "epochs": report.epochs,
        "final_loss": report.final_loss,
        "n_identities": report.n_identities,
        "n_samples": report.n_samples,
        "device": report.device,
        "skipped": skipped,
    }


def run_evaluate(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
) -> dict:
    args = parse_args(argv)
    if args.command != "evaluate":
        raise ValueError("Comando esperado: evaluate")

    extractor = extractor or build_extractor(args)
    model_name = getattr(extractor, "name", args.model)
    effective_device = str(getattr(extractor, "device_info", None) or args.device)
    splits = load_splits(args.splits)
    mode = (
        "adapter"
        if args.adapter not in (None, "", "none")
        else "baseline"
    )
    print(f"Modelo: {model_name} | device={effective_device}")

    print(f"Enroll da galeria de validação ({mode})...")
    val_gallery = enroll_from_split_items(splits["val"]["gallery"], extractor)
    if not val_gallery.records:
        raise ValueError("Galeria de validação vazia após extração.")

    if args.threshold is None:
        print("Calibrando threshold na validação (maximiza F1)...")
        scores, genuine = collect_calibration_scores(
            val_gallery,
            splits["val"]["queries"],
            extractor,
        )
        if not scores:
            raise ValueError("Não foi possível calibrar: sem scores na validação.")
        threshold, val_counts = calibrate_threshold(scores, genuine, metric="f1")
        threshold_source = "val_f1"
        print(
            f"Threshold calibrado: {threshold:.4f} "
            f"(val F1={val_counts.f1():.4f}, TP={val_counts.tp} FP={val_counts.fp} "
            f"TN={val_counts.tn} FN={val_counts.fn})"
        )
    else:
        threshold = float(args.threshold)
        threshold_source = "cli"
        print(f"Threshold fixo via CLI: {threshold:.4f}")

    print("Enroll da galeria de teste...")
    test_gallery = enroll_from_split_items(splits["test"]["gallery"], extractor)
    if not test_gallery.records:
        raise ValueError("Galeria de teste vazia após extração.")

    report = evaluate_identification(
        test_gallery,
        splits["test"]["queries"],
        extractor,
        threshold=threshold,
        mode=mode,
        threshold_source=threshold_source,
        device=effective_device,
    )

    detail_csv = save_metrics_csv(report, args.output_detail_csv)
    summary_json = save_metrics_summary(report, args.output_json)
    table_csv = append_metrics_table_row(report, args.metrics_csv)

    print(f"Modo: {report.mode} | queries: {report.n_queries}")
    print(
        f"Identification rate: {report.identification_rate:.4f} | "
        f"closed-set: {report.closed_set_accuracy:.4f} | "
        f"open-set reject: {report.open_set_rejection_rate:.4f}"
    )
    print(
        f"Rank-1: {report.rank1:.4f} | P/R/F1: "
        f"{report.precision:.4f}/{report.recall:.4f}/{report.f1:.4f}"
    )
    print(
        f"FP/FN matrix: TP={report.confusion.tp} FP={report.confusion.fp} "
        f"TN={report.confusion.tn} FN={report.confusion.fn}"
    )
    print(
        f"Latência média: extract={report.mean_extract_ms:.1f} ms | "
        f"identify={report.mean_identify_ms:.1f} ms"
    )
    print(f"Detalhe: {detail_csv}")
    print(f"Resumo: {summary_json}")
    print(f"Tabela: {table_csv}")

    payload = report.to_summary_dict()
    payload["detail_csv"] = str(detail_csv)
    payload["summary_json"] = str(summary_json)
    payload["metrics_csv"] = str(table_csv)
    payload["model"] = model_name
    payload["adapter"] = args.adapter
    payload["device"] = effective_device
    return payload


def run_prepare_verification(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.command != "prepare-verification":
        raise ValueError("Comando esperado: prepare-verification")

    print(format_dataset_sources())
    report = prepare_verification_bins(
        benchmarks=args.benchmarks,
        output_dir=args.output,
        source=args.source,
        archive=args.archive,
        force=args.force,
        url_template=args.url_template,
    )
    print(f"Benchmarks em: {report['output_dir']} (fonte: {report['source']})")
    for item in report["files"]:
        state = "novo" if item["downloaded"] else "já existia"
        print(
            f"  {item['name']}: {item['n_pairs']} pares, "
            f"{item['bytes']} bytes, sha256={item['sha256'][:12]}… ({state})"
        )
    return report


def run_verify(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
) -> dict:
    args = parse_args(argv)
    if args.command != "verify":
        raise ValueError("Comando esperado: verify")

    from src.verification import (
        evaluate_aligned_benchmark,
        format_verification_table,
        load_saved_benchmark_payloads,
        save_verification_report,
        save_verification_summary,
    )

    names = resolve_benchmark_names(args.benchmarks)
    data_dir = Path(args.data_dir)
    missing: list[str] = []
    paths: dict[str, Path] = {}
    for name in names:
        path = data_dir / VERIFICATION_BENCHMARKS[name].filename
        paths[name] = path
        if not path.is_file():
            missing.append(str(path))
    if missing:
        raise ValueError(
            "Benchmarks ausentes:\n- "
            + "\n- ".join(missing)
            + "\nRode: python scripts/prepare_verification.py "
            "(ou python -m src.main prepare-verification)."
        )

    if extractor is None:
        extractor = build_extractor(args)
    if not hasattr(extractor, "embed_aligned"):
        raise ValueError(
            f"O modelo {getattr(extractor, 'name', args.model)} não implementa "
            "embed_aligned. Os .bin já estão alinhados; o detector não entra."
        )

    model_name = getattr(extractor, "name", args.model)
    effective_device = str(getattr(extractor, "device_info", None) or args.device)
    print(
        f"Verificação 1:1 | modelo={model_name} | device={effective_device} | "
        f"flip={args.flip} | folds={args.n_folds}"
    )
    reports = []
    saved: list[dict[str, str]] = []
    for name in names:
        dataset = load_aligned_bin(paths[name], name=name)
        expected = VERIFICATION_BENCHMARKS[name].n_pairs
        if dataset.n_pairs != expected:
            print(
                f"Aviso: {name} tem {dataset.n_pairs} pares "
                f"(protocolo padrão: {expected})."
            )
        print(f"{name}: {dataset.n_pairs} pares, {dataset.n_images} imagens")
        report = evaluate_aligned_benchmark(
            extractor,
            dataset,
            flip=args.flip,
            batch_size=args.batch_size,
            n_folds=args.n_folds,
            progress=True,
            model=str(model_name),
            device=effective_device,
        )
        del dataset
        paths_saved = save_verification_report(
            report,
            args.output_dir,
            save_roc=args.roc,
        )
        reports.append(report)
        saved.append(paths_saved)
        print(
            f"{name}: acc {100.0 * report.accuracy_mean:.2f}% "
            f"± {100.0 * report.accuracy_std:.2f} | "
            f"AUC {report.auc:.4f} | EER {report.eer:.4f} | "
            f"TAR@1e-3 {report.tar_at_far.get('1e-03', float('nan')):.4f}"
        )

    summary_csv, summary_json = save_verification_summary(reports, args.output_dir)
    merged = load_saved_benchmark_payloads(summary_csv.parent)
    print(format_verification_table(merged))
    print(f"Tabela: {summary_csv}")
    print(f"JSON: {summary_json}")
    return {
        "model": model_name,
        "device": effective_device,
        "flip": bool(args.flip),
        "benchmarks": [report.to_dict() for report in reports],
        "files": saved,
        "summary_csv": str(summary_csv),
        "summary_json": str(summary_json),
    }


def run_plot_comparison(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.command != "plot-comparison":
        raise ValueError("Comando esperado: plot-comparison")

    from src.plots_comparison import generate_comparison_charts

    payload = generate_comparison_charts(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        models=args.models,
        benchmarks=args.benchmarks,
        efficiency_file=args.efficiency_file,
        dpi=args.dpi,
        device_label=None if args.device_label == "auto" else args.device_label,
    )
    print(
        "Comparação (" + str(payload["device_label"]) + "): "
        + ", ".join(payload["models"])
        + " | benchmarks: "
        + ", ".join(payload["benchmarks"])
    )
    files = payload["files"]
    if isinstance(files, dict):
        for name, path in files.items():
            print(f"{name}: {path}")
    print(f"Saída: {payload['output_dir']}")
    return payload


def run(
    argv: list[str] | None = None,
    extractor: FaceEmbedder | None = None,
) -> dict:
    args = parse_args(argv)
    if args.command == "enroll":
        return run_enroll(argv, extractor=extractor)
    if args.command == "identify":
        return run_identify(argv, extractor=extractor)
    if args.command == "gallery":
        return run_gallery(argv)
    if args.command == "prepare-lfw":
        return run_prepare_lfw(argv)
    if args.command == "prepare-dataset":
        return run_prepare_dataset(argv)
    if args.command == "train-adapter":
        return run_train_adapter(argv, extractor=extractor)
    if args.command == "evaluate":
        return run_evaluate(argv, extractor=extractor)
    if args.command == "prepare-verification":
        return run_prepare_verification(argv)
    if args.command == "verify":
        return run_verify(argv, extractor=extractor)
    if args.command == "plot-comparison":
        return run_plot_comparison(argv)
    raise ValueError(f"Comando desconhecido: {args.command}")


def main() -> None:
    try:
        run()
    except (ImageLoadError, ValueError, NotImplementedError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
