"""Protocolo 10-fold de verificação com scores sintéticos (sem .bin grande)."""

import numpy as np
import pytest

from src.metrics import evaluate_verification, pair_cosine_scores


def _separated(n_pairs: int = 100) -> tuple[np.ndarray, np.ndarray]:
    issame = np.zeros(n_pairs, dtype=bool)
    issame[0::2] = True
    scores = np.where(issame, 0.95, 0.05).astype(np.float64)
    return scores, issame


def test_perfect_separation_is_perfect() -> None:
    scores, issame = _separated()
    report = evaluate_verification(scores, issame, n_folds=10)
    assert report.n_pairs == 100
    assert report.n_genuine == 50
    assert report.n_impostor == 50
    assert report.accuracy_mean == pytest.approx(1.0)
    assert report.accuracy_std == pytest.approx(0.0)
    assert report.auc == pytest.approx(1.0)
    assert report.eer == pytest.approx(0.0, abs=1e-8)
    assert report.best_threshold == pytest.approx(0.95)
    assert report.tar_at_far["1e-02"] == pytest.approx(1.0)
    assert report.tar_at_far["1e-03"] == pytest.approx(1.0)
    assert report.tar_at_far["1e-04"] == pytest.approx(1.0)
    assert report.roc_fpr is not None and report.roc_tpr is not None
    assert "10-fold" in report.to_dict()["protocol"]


def test_held_out_fold_and_stricter_threshold_on_ties() -> None:
    # Fold 0 (teste 0,1 / treino 2,3): limiar 0.9 erra os dois do teste.
    # Fold 1 (teste 2,3 / treino 0,1): acurácia de treino empata em 0.5;
    # o limiar mais alto (rejeita todos) acerta só o impostor no teste.
    scores = np.array([0.2, 0.9, 0.9, 0.1], dtype=np.float64)
    issame = np.array([True, False, True, False])
    report = evaluate_verification(scores, issame, n_folds=2)
    assert report.fold_accuracies == pytest.approx([0.0, 0.5])
    assert report.accuracy_mean == pytest.approx(0.25)
    assert report.accuracy_std == pytest.approx(0.25)
    assert report.fold_thresholds[1] > 1.0


def test_tar_falls_as_far_gets_stricter() -> None:
    rng = np.random.default_rng(0)
    issame = np.zeros(400, dtype=bool)
    issame[0::2] = True
    scores = np.where(
        issame,
        rng.normal(0.55, 0.12, 400),
        rng.normal(0.15, 0.12, 400),
    )
    report = evaluate_verification(scores, issame, n_folds=10)
    tar = report.tar_at_far
    assert tar["1e-02"] >= tar["1e-03"] - 1e-9
    assert tar["1e-03"] >= tar["1e-04"] - 1e-9
    assert 0.5 < report.auc <= 1.0
    assert 0.0 <= report.eer <= 0.5


def test_verification_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="mesmo tamanho"):
        evaluate_verification([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="n_folds"):
        evaluate_verification([0.2, 0.8], [False, True], n_folds=1)
    with pytest.raises(ValueError, match="genuínos e impostores"):
        evaluate_verification([0.2, 0.8], [True, True], n_folds=2)


def test_pair_cosine_scores_matches_normalized_dot() -> None:
    embeddings = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 2.0],
        ],
        dtype=np.float32,
    )
    scores = pair_cosine_scores(embeddings)
    assert scores.shape == (2,)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
