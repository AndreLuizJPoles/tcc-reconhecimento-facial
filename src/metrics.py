"""Métricas de identificação 1:N e de verificação 1:1 (10-fold)."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from src.evaluation import FaceComparator
from src.gallery import FaceGallery, GalleryRecord
from src.embedders.base import FaceEmbedder
from src.preprocessing import ImageLoadError, load_image


@dataclass
class ConfusionCounts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def precision(self) -> float:
        denom = self.tp + self.fp
        return float(self.tp / denom) if denom else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp / denom) if denom else 0.0

    def f1(self) -> float:
        precision = self.precision()
        recall = self.recall()
        denom = precision + recall
        return float(2 * precision * recall / denom) if denom else 0.0

    def accuracy(self) -> float:
        return float((self.tp + self.tn) / self.total) if self.total else 0.0


@dataclass
class QueryEvalRow:
    query_path: str
    true_identity: str
    in_gallery: bool
    predicted_identity: str | None
    matched: bool
    similarity: float
    correct: bool
    latency_extract_ms: float
    latency_identify_ms: float


@dataclass
class EvaluationReport:
    mode: str
    threshold: float
    threshold_source: str
    confusion: ConfusionCounts
    identification_rate: float
    closed_set_accuracy: float
    open_set_rejection_rate: float
    rank1: float
    precision: float
    recall: float
    f1: float
    mean_extract_ms: float
    mean_identify_ms: float
    n_queries: int
    n_gallery: int
    rows: list[QueryEvalRow] = field(default_factory=list)
    device: str = ""

    def to_summary_dict(self) -> dict:
        return {
            "mode": self.mode,
            "device": self.device,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "confusion": asdict(self.confusion),
            "identification_rate": self.identification_rate,
            "closed_set_accuracy": self.closed_set_accuracy,
            "open_set_rejection_rate": self.open_set_rejection_rate,
            "rank1": self.rank1,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mean_extract_ms": self.mean_extract_ms,
            "mean_identify_ms": self.mean_identify_ms,
            "n_queries": self.n_queries,
            "n_gallery": self.n_gallery,
        }


def confusion_from_decisions(
    y_true_match: Iterable[bool],
    y_pred_match: Iterable[bool],
) -> ConfusionCounts:
    """TP/FP/TN/FN no critério match vs não-match (open-set friendly)."""
    counts = ConfusionCounts()
    for truth, pred in zip(y_true_match, y_pred_match, strict=True):
        if truth and pred:
            counts.tp += 1
        elif not truth and pred:
            counts.fp += 1
        elif not truth and not pred:
            counts.tn += 1
        else:
            counts.fn += 1
    return counts


def calibrate_threshold(
    scores: list[float],
    is_genuine: list[bool],
    *,
    metric: str = "f1",
    grid_size: int = 101,
) -> tuple[float, ConfusionCounts]:
    """Escolhe threshold na validação (maximiza F1 por padrão)."""
    if not scores or len(scores) != len(is_genuine):
        raise ValueError("scores e is_genuine precisam ter o mesmo tamanho não vazio.")

    best_threshold = 0.5
    best_counts = ConfusionCounts()
    best_value = -1.0

    for threshold in np.linspace(-1.0, 1.0, grid_size):
        preds = [score >= threshold for score in scores]
        counts = confusion_from_decisions(is_genuine, preds)
        if metric == "f1":
            value = counts.f1()
        elif metric == "accuracy":
            value = counts.accuracy()
        else:
            raise ValueError(f"Métrica de calibração desconhecida: {metric}")
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
            best_counts = counts

    return best_threshold, best_counts


def collect_calibration_scores(
    gallery: FaceGallery,
    queries: list[dict],
    extractor: FaceEmbedder,
) -> tuple[list[float], list[bool]]:
    """Scores para calibrar threshold: genuine = similaridade com a id correta;
    impostor = melhor similaridade na galeria (query fora da galeria).
    """
    comparator = FaceComparator(threshold=-1.0)
    scores: list[float] = []
    genuine_flags: list[bool] = []

    for item in queries:
        path = item.get("absolute_path") or item["path"]
        true_identity = str(item["identity"])
        in_gallery = bool(item.get("in_gallery", True))
        try:
            image = load_image(path)
            detections = extractor.extract(image)
        except (ImageLoadError, ValueError):
            continue
        if not detections:
            continue
        detection = max(detections, key=lambda face: face.det_score)
        ranked = comparator.identify(detection.embedding, gallery.records, top_k=5)

        if in_gallery:
            same_id = [
                record for record in gallery.records if record.identity == true_identity
            ]
            if not same_id:
                continue
            genuine_score = max(
                comparator.cosine_similarity(detection.embedding, record.embedding)
                for record in same_id
            )
            scores.append(float(genuine_score))
            genuine_flags.append(True)

            other_ids = [
                record for record in gallery.records if record.identity != true_identity
            ]
            if other_ids:
                impostor_score = max(
                    comparator.cosine_similarity(detection.embedding, record.embedding)
                    for record in other_ids
                )
                scores.append(float(impostor_score))
                genuine_flags.append(False)
        else:
            scores.append(float(ranked.similarity))
            genuine_flags.append(False)

    return scores, genuine_flags


def evaluate_identification(
    gallery: FaceGallery,
    queries: list[dict],
    extractor: FaceEmbedder,
    *,
    threshold: float,
    mode: str = "baseline",
    threshold_source: str = "val",
    device: str = "",
) -> EvaluationReport:
    """Avalia 1:N com threshold fixo (calibrado na val, aplicado no test)."""
    ranker = FaceComparator(threshold=-1.0)
    rows: list[QueryEvalRow] = []
    extract_times: list[float] = []
    identify_times: list[float] = []

    y_true: list[bool] = []
    y_pred: list[bool] = []
    closed_correct = 0
    closed_total = 0
    open_reject = 0
    open_total = 0
    rank1_hits = 0
    closed_for_rank = 0

    for item in queries:
        path = item.get("absolute_path") or item["path"]
        true_identity = str(item["identity"])
        in_gallery = bool(item.get("in_gallery", True))

        try:
            t0 = time.perf_counter()
            image = load_image(path)
            detections = extractor.extract(image)
            extract_ms = (time.perf_counter() - t0) * 1000.0
        except (ImageLoadError, ValueError):
            continue
        if not detections:
            continue

        detection = max(detections, key=lambda face: face.det_score)
        t1 = time.perf_counter()
        ranked = ranker.identify(detection.embedding, gallery.records, top_k=5)
        identify_ms = (time.perf_counter() - t1) * 1000.0
        extract_times.append(extract_ms)
        identify_times.append(identify_ms)

        best_identity = ranked.candidates[0].identity if ranked.candidates else None
        best_similarity = float(ranked.similarity)
        matched = best_similarity >= threshold
        predicted = best_identity if matched else None

        if in_gallery:
            closed_total += 1
            closed_for_rank += 1
            if best_identity == true_identity:
                rank1_hits += 1
            correct = predicted == true_identity
            if correct:
                closed_correct += 1
            y_true.append(True)
            y_pred.append(predicted == true_identity)
        else:
            open_total += 1
            correct = not matched
            if not matched:
                open_reject += 1
            y_true.append(False)
            y_pred.append(matched)

        rows.append(
            QueryEvalRow(
                query_path=str(path),
                true_identity=true_identity,
                in_gallery=in_gallery,
                predicted_identity=predicted,
                matched=matched,
                similarity=best_similarity,
                correct=correct,
                latency_extract_ms=extract_ms,
                latency_identify_ms=identify_ms,
            )
        )

    confusion = confusion_from_decisions(y_true, y_pred)
    n_queries = len(rows)
    identification_rate = (
        float(sum(1 for row in rows if row.correct) / n_queries) if n_queries else 0.0
    )

    return EvaluationReport(
        mode=mode,
        threshold=float(threshold),
        threshold_source=threshold_source,
        confusion=confusion,
        identification_rate=identification_rate,
        closed_set_accuracy=(
            float(closed_correct / closed_total) if closed_total else 0.0
        ),
        open_set_rejection_rate=(
            float(open_reject / open_total) if open_total else 0.0
        ),
        rank1=float(rank1_hits / closed_for_rank) if closed_for_rank else 0.0,
        precision=confusion.precision(),
        recall=confusion.recall(),
        f1=confusion.f1(),
        mean_extract_ms=float(np.mean(extract_times)) if extract_times else 0.0,
        mean_identify_ms=float(np.mean(identify_times)) if identify_times else 0.0,
        n_queries=n_queries,
        n_gallery=len(gallery.records),
        rows=rows,
        device=device,
    )


def enroll_from_split_items(
    items: list[dict],
    extractor: FaceEmbedder,
) -> FaceGallery:
    """Monta galeria a partir de itens do splits.json."""
    records: list[GalleryRecord] = []
    for item in items:
        path = item.get("absolute_path") or item["path"]
        try:
            image = load_image(path)
            detections = extractor.extract(image)
        except (ImageLoadError, ValueError):
            continue
        if len(detections) != 1:
            continue
        detection = detections[0]
        records.append(
            GalleryRecord(
                identity=str(item["identity"]),
                image_path=str(path),
                embedding=detection.embedding,
                bbox=detection.bbox,
                det_score=detection.det_score,
            )
        )
    return FaceGallery(records)


def save_metrics_csv(report: EvaluationReport, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "query_path",
                "true_identity",
                "in_gallery",
                "predicted_identity",
                "matched",
                "similarity",
                "correct",
                "latency_extract_ms",
                "latency_identify_ms",
                "device",
            ],
        )
        writer.writeheader()
        for row in report.rows:
            record = asdict(row)
            record["device"] = report.device
            writer.writerow(record)
    return output


def save_metrics_summary(report: EvaluationReport, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_summary_dict(), indent=2), encoding="utf-8")
    return output


VERIFICATION_PROTOCOL = (
    "10-fold (KFold shuffle=False): o limiar maximiza a acurácia nos 9 folds "
    "e a acurácia é medida no fold restante; reporta-se média e desvio-padrão "
    "(populacional, como no InsightFace). Similaridade de cosseno em embeddings "
    "L2; par é match se score >= limiar. TAR@FAR: limiar = quantil (1 - FAR) "
    "dos impostores de treino, TAR nos genuínos do fold de teste."
)
FAR_TARGETS = (1e-2, 1e-3, 1e-4)


def _far_key(far: float) -> str:
    return f"{far:.0e}"


def pair_cosine_scores(embeddings: np.ndarray) -> np.ndarray:
    """Cosseno entre pares ``(0,1), (2,3), ...`` de um lote já empilhado."""
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[0] % 2 != 0:
        raise ValueError(
            "embeddings deve ter shape (2P, D) com um par a cada duas linhas."
        )
    left = matrix[0::2]
    right = matrix[1::2]
    left_norm = np.linalg.norm(left, axis=1, keepdims=True)
    right_norm = np.linalg.norm(right, axis=1, keepdims=True)
    if np.any(left_norm == 0) or np.any(right_norm == 0):
        raise ValueError("Não é possível comparar embeddings nulos.")
    scores = np.sum((left / left_norm) * (right / right_norm), axis=1)
    return np.clip(scores, -1.0, 1.0)


def _best_accuracy_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Maior limiar de cosseno que maximiza a acurácia (empate -> mais estrito)."""
    unique = np.unique(scores)
    if unique.size == 0:
        raise ValueError("Sem scores para escolher o limiar.")
    thresholds = np.concatenate([unique, [float(unique[-1]) + 1.0]])
    predictions = scores[:, None] >= thresholds[None, :]
    accuracy = np.mean(predictions == labels[:, None], axis=0)
    best_index = int(np.flatnonzero(accuracy == accuracy.max())[-1])
    return float(thresholds[best_index]), float(accuracy[best_index])


def _equal_error_rate(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[float, float]:
    """EER interpolado no cruzamento FAR = FRR, e o limiar correspondente."""
    false_negative = 1.0 - tpr
    difference = fpr - false_negative
    crossings = np.where(np.diff(np.sign(difference)))[0]
    if crossings.size == 0:
        index = int(np.argmin(np.abs(difference)))
        eer = float((fpr[index] + false_negative[index]) / 2.0)
        threshold = float(thresholds[min(index, len(thresholds) - 1)])
        return eer, threshold

    index = int(crossings[0])
    gap = float(difference[index + 1] - difference[index])
    alpha = 0.0 if gap == 0 else float(-difference[index] / gap)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    eer = float(fpr[index] + alpha * (fpr[index + 1] - fpr[index]))
    if index + 1 < len(thresholds):
        left = thresholds[index]
        right = thresholds[index + 1]
        if np.isfinite(left) and np.isfinite(right):
            threshold = float(left + alpha * (right - left))
        elif np.isfinite(right):
            threshold = float(right)
        else:
            threshold = float(left) if np.isfinite(left) else float("nan")
    else:
        threshold = float(thresholds[index]) if np.isfinite(thresholds[index]) else float("nan")
    return eer, threshold


@dataclass
class VerificationReport:
    """Resultado do protocolo 1:1 em um benchmark."""

    accuracy_mean: float
    accuracy_std: float
    fold_accuracies: list[float]
    fold_thresholds: list[float]
    auc: float
    eer: float
    eer_threshold: float
    tar_at_far: dict[str, float]
    far_at_target: dict[str, float]
    best_threshold: float
    best_threshold_mean: float
    best_threshold_std: float
    n_pairs: int
    n_genuine: int
    n_impostor: int
    n_folds: int
    benchmark: str = ""
    model: str = ""
    flip: bool = False
    device: str = ""
    batch_size: int = 0
    embed_seconds: float = 0.0
    roc_fpr: np.ndarray | None = None
    roc_tpr: np.ndarray | None = None
    roc_thresholds: np.ndarray | None = None

    def to_dict(self) -> dict:
        return {
            "benchmark": self.benchmark,
            "model": self.model,
            "flip": self.flip,
            "device": self.device,
            "batch_size": self.batch_size,
            "protocol": VERIFICATION_PROTOCOL,
            "similarity": "cosine",
            "n_pairs": self.n_pairs,
            "n_genuine": self.n_genuine,
            "n_impostor": self.n_impostor,
            "n_folds": self.n_folds,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "accuracy_percent": self.accuracy_mean * 100.0,
            "accuracy_std_percent": self.accuracy_std * 100.0,
            "fold_accuracies": list(self.fold_accuracies),
            "fold_thresholds": list(self.fold_thresholds),
            "auc": self.auc,
            "eer": self.eer,
            "eer_threshold": self.eer_threshold,
            "tar_at_far": dict(self.tar_at_far),
            "far_at_target": dict(self.far_at_target),
            "best_threshold": self.best_threshold,
            "best_threshold_mean": self.best_threshold_mean,
            "best_threshold_std": self.best_threshold_std,
            "embed_seconds": self.embed_seconds,
        }


def evaluate_verification(
    scores: Iterable[float] | np.ndarray,
    issame: Iterable[bool] | np.ndarray,
    *,
    n_folds: int = 10,
    far_targets: tuple[float, ...] = FAR_TARGETS,
) -> VerificationReport:
    """Protocolo padrão de verificação: 10-fold, ROC/AUC, EER e TAR@FAR.

    ``scores`` é a similaridade de cosseno de cada par (maior = mais parecido).
    Os folds não são embaralhados: os ``.bin`` do InsightFace já vêm na ordem
    dos folds oficiais.
    """
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import KFold

    pair_scores = np.asarray(list(scores) if not isinstance(scores, np.ndarray) else scores, dtype=np.float64)
    pair_scores = pair_scores.reshape(-1)
    labels = np.asarray(list(issame) if not isinstance(issame, np.ndarray) else issame).reshape(-1)
    if labels.dtype != bool:
        if not np.issubdtype(labels.dtype, np.number):
            raise ValueError("issame precisa ser booleano ou 0/1.")
        labels = labels.astype(np.int64).astype(bool)
    if pair_scores.shape != labels.shape or pair_scores.size == 0:
        raise ValueError("scores e issame precisam ter o mesmo tamanho não vazio.")
    if not np.all(np.isfinite(pair_scores)):
        raise ValueError("scores contêm NaN ou infinito.")
    if n_folds < 2:
        raise ValueError("n_folds precisa ser >= 2 (há um fold de teste).")
    if pair_scores.size < n_folds:
        raise ValueError(
            f"Há {pair_scores.size} pares e n_folds={n_folds}. "
            "Cada fold precisa de pelo menos um par."
        )
    if not labels.any() or bool(np.all(labels)):
        raise ValueError("issame precisa ter pares genuínos e impostores.")

    splitter = KFold(n_splits=n_folds, shuffle=False)
    fold_accuracies: list[float] = []
    fold_thresholds: list[float] = []
    tar_values = { _far_key(far): [] for far in far_targets }
    far_values = { _far_key(far): [] for far in far_targets }

    for train_index, test_index in splitter.split(pair_scores):
        threshold, _train_accuracy = _best_accuracy_threshold(
            pair_scores[train_index],
            labels[train_index],
        )
        test_scores = pair_scores[test_index]
        test_labels = labels[test_index]
        test_accuracy = float(np.mean((test_scores >= threshold) == test_labels))
        fold_accuracies.append(test_accuracy)
        fold_thresholds.append(threshold)

        train_impostors = pair_scores[train_index][~labels[train_index]]
        if train_impostors.size == 0:
            raise ValueError("Um fold de treino ficou sem impostores; não dá para fixar FAR.")
        test_genuine = test_scores[test_labels]
        test_impostors = test_scores[~test_labels]
        if test_genuine.size == 0:
            raise ValueError("Um fold de teste ficou sem genuínos; TAR indefinido.")
        for far in far_targets:
            key = _far_key(far)
            operating = float(np.quantile(train_impostors, 1.0 - far))
            tar_values[key].append(float(np.mean(test_genuine >= operating)))
            if test_impostors.size == 0:
                far_values[key].append(0.0)
            else:
                far_values[key].append(float(np.mean(test_impostors >= operating)))

    fpr, tpr, roc_thresholds = roc_curve(labels.astype(np.int64), pair_scores)
    try:
        auc = float(roc_auc_score(labels.astype(np.int64), pair_scores))
    except ValueError as error:
        raise ValueError("Não foi possível calcular a AUC.") from error
    eer, eer_threshold = _equal_error_rate(fpr, tpr, roc_thresholds)
    if not np.isfinite(eer_threshold):
        eer_threshold = float(np.max(pair_scores))

    best_threshold, _global_accuracy = _best_accuracy_threshold(pair_scores, labels)
    accuracy = np.asarray(fold_accuracies, dtype=np.float64)
    chosen = np.asarray(fold_thresholds, dtype=np.float64)

    return VerificationReport(
        accuracy_mean=float(np.mean(accuracy)),
        accuracy_std=float(np.std(accuracy)),
        fold_accuracies=[float(value) for value in accuracy],
        fold_thresholds=[float(value) for value in chosen],
        auc=auc,
        eer=float(eer),
        eer_threshold=float(eer_threshold),
        tar_at_far={key: float(np.mean(values)) for key, values in tar_values.items()},
        far_at_target={key: float(np.mean(values)) for key, values in far_values.items()},
        best_threshold=best_threshold,
        best_threshold_mean=float(np.mean(chosen)),
        best_threshold_std=float(np.std(chosen)),
        n_pairs=int(pair_scores.size),
        n_genuine=int(np.sum(labels)),
        n_impostor=int(np.sum(~labels)),
        n_folds=n_folds,
        roc_fpr=np.asarray(fpr, dtype=np.float64),
        roc_tpr=np.asarray(tpr, dtype=np.float64),
        roc_thresholds=np.asarray(roc_thresholds, dtype=np.float64),
    )


def append_metrics_table_row(
    report: EvaluationReport,
    csv_path: str | Path,
) -> Path:
    """Acrescenta uma linha resumo em results/metrics.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "threshold",
        "threshold_source",
        "identification_rate",
        "closed_set_accuracy",
        "open_set_rejection_rate",
        "rank1",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
        "mean_extract_ms",
        "mean_identify_ms",
        "n_queries",
        "n_gallery",
        "device",
    ]
    row = {
        "mode": report.mode,
        "threshold": report.threshold,
        "threshold_source": report.threshold_source,
        "identification_rate": report.identification_rate,
        "closed_set_accuracy": report.closed_set_accuracy,
        "open_set_rejection_rate": report.open_set_rejection_rate,
        "rank1": report.rank1,
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "tp": report.confusion.tp,
        "fp": report.confusion.fp,
        "tn": report.confusion.tn,
        "fn": report.confusion.fn,
        "mean_extract_ms": report.mean_extract_ms,
        "mean_identify_ms": report.mean_identify_ms,
        "n_queries": report.n_queries,
        "n_gallery": report.n_gallery,
        "device": report.device,
    }
    write_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path
