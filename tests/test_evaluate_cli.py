"""Evaluate e train-adapter com mocks (sem LFW real nem buffalo_l)."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.embedders.arcface import ArcFaceExtractor
from src.main import run, run_evaluate, run_train_adapter


def _write_jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok
    path.write_bytes(encoded.tobytes())


def _tiny_splits(root: Path) -> Path:
    identities = {
        "alice": 4,
        "bob": 4,
        "carol": 4,
        "dave": 3,
    }
    raw = root / "raw"
    paths: dict[str, list[Path]] = {}
    for name, count in identities.items():
        paths[name] = []
        for index in range(count):
            path = raw / name / f"{name}_{index}.jpg"
            _write_jpg(path)
            paths[name].append(path)

    splits = {
        "dataset": "lfw",
        "seed": 0,
        "min_images": 3,
        "train_adapter": {
            "identities": ["alice", "bob"],
            "images": [
                {
                    "identity": "alice",
                    "path": str(paths["alice"][0].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["alice"][0]),
                },
                {
                    "identity": "alice",
                    "path": str(paths["alice"][1].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["alice"][1]),
                },
                {
                    "identity": "bob",
                    "path": str(paths["bob"][0].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["bob"][0]),
                },
                {
                    "identity": "bob",
                    "path": str(paths["bob"][1].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["bob"][1]),
                },
            ],
        },
        "val": {
            "identities": ["carol"],
            "gallery": [
                {
                    "identity": "carol",
                    "path": str(paths["carol"][0].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["carol"][0]),
                }
            ],
            "queries": [
                {
                    "identity": "carol",
                    "path": str(paths["carol"][1].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["carol"][1]),
                    "in_gallery": True,
                }
            ],
        },
        "test": {
            "identities_in_gallery": ["carol"],
            "identities_open_set": ["dave"],
            "gallery": [
                {
                    "identity": "carol",
                    "path": str(paths["carol"][2].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["carol"][2]),
                }
            ],
            "queries": [
                {
                    "identity": "carol",
                    "path": str(paths["carol"][3].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["carol"][3]),
                    "in_gallery": True,
                },
                {
                    "identity": "dave",
                    "path": str(paths["dave"][0].relative_to(root)).replace("\\", "/"),
                    "absolute_path": str(paths["dave"][0]),
                    "in_gallery": False,
                },
            ],
        },
    }
    splits_path = root / "splits.json"
    import json

    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    return splits_path


def _face(embedding: np.ndarray):
    return SimpleNamespace(
        embedding=embedding,
        bbox=np.array([0, 0, 5, 5], dtype=np.float32),
        det_score=0.95,
    )


def test_train_adapter_and_evaluate_with_mocks(tmp_path) -> None:
    root = tmp_path / "lfw"
    splits_path = _tiny_splits(root)
    adapter_path = tmp_path / "adapter.pt"

    # Embeddings determinísticos por identidade (via contador de chamadas)
    identity_vectors = {
        "alice": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "bob": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "carol": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "dave": np.array([0.7, 0.7, 0.0], dtype=np.float32),
    }

    def side_effect(image):
        # OpenCV decode não carrega identidade; usamos ordem das chamadas + mapa
        # Alternativa: hash do caminho não está disponível. Usamos fila.
        key = side_effect.queue.pop(0)
        return [_face(identity_vectors[key])]

    side_effect.queue = [
        "alice",
        "alice",
        "bob",
        "bob",
        # evaluate val gallery + query
        "carol",
        "carol",
        # evaluate test gallery + queries
        "carol",
        "carol",
        "dave",
    ]

    app = MagicMock()
    app.get.side_effect = side_effect
    extractor = ArcFaceExtractor(app=app)

    train_payload = run(
        [
            "train-adapter",
            "--splits",
            str(splits_path),
            "--output",
            str(adapter_path),
            "--epochs",
            "2",
            "--device",
            "cpu",
            "--batch-size",
            "2",
        ],
        extractor=extractor,
    )
    assert adapter_path.exists()
    assert train_payload["n_samples"] == 4

    # evaluate com --threshold fixo: val gallery + test gallery + 2 queries
    side_effect.queue = ["carol", "carol", "carol", "dave"]
    app.get.side_effect = side_effect
    extractor = ArcFaceExtractor(app=app)

    eval_payload = run(
        [
            "evaluate",
            "--splits",
            str(splits_path),
            "--adapter",
            "none",
            "--model",
            "arcface",
            "--metrics-csv",
            str(tmp_path / "metrics.csv"),
            "--output-json",
            str(tmp_path / "summary.json"),
            "--output-detail-csv",
            str(tmp_path / "detail.csv"),
            "--threshold",
            "0.5",
        ],
        extractor=extractor,
    )
    assert eval_payload["mode"] == "baseline"
    assert eval_payload["n_queries"] >= 1
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "summary.json").exists()


def test_run_evaluate_preserves_sys_argv_flags(tmp_path, monkeypatch) -> None:
    import sys

    root = tmp_path / "lfw"
    splits_path = _tiny_splits(root)
    metrics_csv = tmp_path / "metrics.csv"
    summary_json = tmp_path / "summary.json"
    detail_csv = tmp_path / "detail.csv"

    app = MagicMock()
    app.get.side_effect = [
        [_face(np.array([0.0, 0.0, 1.0], dtype=np.float32))],
        [_face(np.array([0.0, 0.0, 1.0], dtype=np.float32))],
        [_face(np.array([0.0, 0.0, 1.0], dtype=np.float32))],
        [_face(np.array([0.7, 0.7, 0.0], dtype=np.float32))],
    ]
    extractor = ArcFaceExtractor(app=app)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.main",
            "evaluate",
            "--splits",
            str(splits_path),
            "--adapter",
            "results/adapters/arcface_linear.pt",
            "--threshold",
            "0.5",
            "--metrics-csv",
            str(metrics_csv),
            "--output-json",
            str(summary_json),
            "--output-detail-csv",
            str(detail_csv),
        ],
    )
    payload = run(None, extractor=extractor)
    assert payload["mode"] == "adapter"
    assert payload["adapter"] == "results/adapters/arcface_linear.pt"
    assert payload["threshold"] == 0.5


def test_train_adapter_uses_build_extractor_device_and_frozen_model(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "lfw"
    splits_path = _tiny_splits(root)
    adapter_path = tmp_path / "adapter.pt"
    vectors = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.9, 0.1, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.9, 0.1], dtype=np.float32),
    ]

    class _QueueExtractor:
        name = "arcface"
        device_info = "cpu (ctx_id=-1)"

        def extract(self, image):
            del image
            return [_face(vectors.pop(0))]

    captured: dict = {}

    def fake_get_embedder(**kwargs):
        captured.update(kwargs)
        return _QueueExtractor()

    monkeypatch.setattr("src.main.get_embedder", fake_get_embedder)
    payload = run(
        [
            "train-adapter",
            "--splits",
            str(splits_path),
            "--output",
            str(adapter_path),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--ctx-id",
            "0",
            "--model",
            "arcface",
        ]
    )

    assert adapter_path.exists()
    assert captured == {
        "model_name": "arcface",
        "adapter": "none",
        "ctx_id": -1,
        "providers": ["CPUExecutionProvider"],
    }
    assert payload["device"] == "cpu"


def test_evaluate_records_effective_device_in_payload_json_and_csvs(
    tmp_path, capsys
) -> None:
    root = tmp_path / "lfw"
    splits_path = _tiny_splits(root)
    metrics_csv = tmp_path / "metrics.csv"
    summary_json = tmp_path / "summary.json"
    detail_csv = tmp_path / "detail.csv"
    vectors = {
        "carol": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "dave": np.array([0.7, 0.7, 0.0], dtype=np.float32),
    }
    queue = ["carol", "carol", "carol", "dave"]

    def side_effect(image):
        del image
        return [_face(vectors[queue.pop(0)])]

    app = MagicMock()
    app.get.side_effect = side_effect
    extractor = ArcFaceExtractor(app=app)
    effective = "cuda (CUDAExecutionProvider, CPUExecutionProvider)"
    extractor.device_info = effective

    payload = run(
        [
            "evaluate",
            "--splits",
            str(splits_path),
            "--adapter",
            "none",
            "--model",
            "arcface",
            "--device",
            "cpu",
            "--threshold",
            "0.5",
            "--metrics-csv",
            str(metrics_csv),
            "--output-json",
            str(summary_json),
            "--output-detail-csv",
            str(detail_csv),
        ],
        extractor=extractor,
    )

    assert payload["device"] == effective
    saved_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert saved_summary["device"] == effective
    with metrics_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1]["device"] == effective
    with detail_csv.open(newline="", encoding="utf-8") as handle:
        detail_rows = list(csv.DictReader(handle))
    assert detail_rows
    assert all(row["device"] == effective for row in detail_rows)
    assert f"device={effective}" in capsys.readouterr().out


@pytest.mark.parametrize("dataset", ["celeba", "generic"])
def test_train_adapter_and_run_evaluate_with_non_lfw_splits(tmp_path, dataset) -> None:
    """Splits de dataset nao-LFW (prepare-dataset) ja funcionam sem mudanca no CLI."""
    root = tmp_path / dataset
    splits_path = _tiny_splits(root)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    splits["dataset"] = dataset
    splits_path.write_text(json.dumps(splits), encoding="utf-8")

    vectors = {
        "alice": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "bob": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "carol": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "dave": np.array([0.7, 0.7, 0.0], dtype=np.float32),
    }
    queue: list[str] = []

    def side_effect(image):
        del image
        return [_face(vectors[queue.pop(0)])]

    app = MagicMock()
    app.get.side_effect = side_effect
    extractor = ArcFaceExtractor(app=app)
    adapter_path = tmp_path / "adapter.pt"

    # train-adapter: 4 imagens em train_adapter (mesmo formato do prepare-lfw)
    queue.extend(["alice", "alice", "bob", "bob"])
    train_payload = run_train_adapter(
        [
            "train-adapter",
            "--splits", str(splits_path),
            "--output", str(adapter_path),
            "--epochs", "1",
            "--batch-size", "2",
            "--device", "cpu",
        ],
        extractor=extractor,
    )
    assert train_payload["n_samples"] == 4
    assert adapter_path.exists()

    # evaluate: val gallery + test gallery + 2 queries (threshold fixo)
    queue.extend(["carol", "carol", "carol", "dave"])
    extractor = ArcFaceExtractor(app=app)
    eval_payload = run_evaluate(
        [
            "evaluate",
            "--splits", str(splits_path),
            "--adapter", "none",
            "--model", "arcface",
            "--threshold", "0.5",
            "--metrics-csv", str(tmp_path / "metrics.csv"),
            "--output-json", str(tmp_path / "summary.json"),
            "--output-detail-csv", str(tmp_path / "detail.csv"),
        ],
        extractor=extractor,
    )
    assert eval_payload["mode"] == "baseline"
    assert eval_payload["n_queries"] == 2
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["n_queries"] == 2
    assert (tmp_path / "metrics.csv").exists()


def test_facescrub_prepare_dataset_integrates_with_train_adapter_and_evaluate(tmp_path) -> None:
    """Fluxo sintetico --dataset facescrub -> train-adapter -> evaluate (sem download)."""
    raw = tmp_path / "facescrub_raw"
    root = tmp_path / "facescrub"
    annotations = {
        "actors": ("actors_users_normal_bbox.txt", "actor_", "Actor"),
        "actresses": ("actresses_users_normal_bbox.txt", "actress_", "Actress"),
    }
    for folder, (annotation_name, prefix, label) in annotations.items():
        image_dir = raw / folder
        image_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for number in range(1, 4):
            identity_id = f"nm{1000000 + (0 if folder == 'actors' else 100) + number}"
            for index in range(3):
                filename = f"{prefix}{number}_{index}.jpg"
                _write_jpg(image_dir / filename)
                lines.append(
                    f"{label} {number} {identity_id} "
                    f"https://example.com/{filename} 10 20 30 40"
                )
        (raw / annotation_name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    prepare_payload = run(
        [
            "prepare-dataset",
            "--dataset", "facescrub",
            "--raw-dir", str(raw),
            "--root", str(root),
            "--min-images", "2",
            "--seed", "42",
        ]
    )
    assert prepare_payload["dataset"] == "facescrub"
    splits_path = Path(prepare_payload["splits_path"])
    assert splits_path.exists()
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    assert splits["dataset"] == "facescrub"
    all_identities = (
        splits["train_adapter"]["identities"]
        + splits["val"]["identities"]
        + splits["test"]["identities_in_gallery"]
        + splits["test"]["identities_open_set"]
    )
    assert any(name.startswith("actor_") for name in all_identities)
    assert any(name.startswith("actress_") for name in all_identities)

    class _ConstantExtractor:
        name = "arcface"
        device_info = "cpu (ctx_id=-1)"

        def extract(self, image):
            del image
            return [_face(np.array([0.0, 0.0, 1.0], dtype=np.float32))]

    adapter_path = tmp_path / "facescrub_adapter.pt"
    train_payload = run_train_adapter(
        [
            "train-adapter",
            "--splits", str(splits_path),
            "--output", str(adapter_path),
            "--epochs", "1",
            "--batch-size", "2",
            "--device", "cpu",
        ],
        extractor=_ConstantExtractor(),
    )
    assert train_payload["n_samples"] >= 1
    assert adapter_path.exists()

    eval_payload = run_evaluate(
        [
            "evaluate",
            "--splits", str(splits_path),
            "--adapter", "none",
            "--model", "arcface",
            "--threshold", "0.5",
            "--metrics-csv", str(tmp_path / "metrics.csv"),
            "--output-json", str(tmp_path / "summary.json"),
            "--output-detail-csv", str(tmp_path / "detail.csv"),
        ],
        extractor=_ConstantExtractor(),
    )
    assert eval_payload["mode"] == "baseline"
    assert eval_payload["n_queries"] >= 1
    assert (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("dataset", ["celeba", "celeba_hq", "vggface2", "facescrub", "generic"])
def test_prepare_dataset_manual_download_falha_sem_criar_pastas(tmp_path, monkeypatch, dataset) -> None:
    """Datasets com portão/licença exigem --raw-dir e não criam pastas vazias."""
    monkeypatch.chdir(tmp_path)
    with patch("urllib.request.urlopen", side_effect=AssertionError("rede não deve ser tocada")):
        with pytest.raises(ValueError, match="--raw-dir"):
            run(["prepare-dataset", "--dataset", dataset, "--download"])
        with pytest.raises(ValueError, match="--raw-dir"):
            run(["prepare-dataset", "--dataset", dataset])
    assert not (tmp_path / "data").exists()


def test_prepare_dataset_download_e_no_download_sao_incompativeis(tmp_path) -> None:
    with pytest.raises(ValueError, match="--no-download"):
        run(
            [
                "prepare-dataset",
                "--dataset", "lfw",
                "--download",
                "--no-download",
                "--root", str(tmp_path / "lfw"),
            ]
        )


def test_prepare_dataset_lfw_auto_download_mockado_integra_com_evaluate(tmp_path, monkeypatch) -> None:
    """Fluxo CLI --dataset lfw (rede mockada) -> evaluate, sem baixar LFW real."""
    import io
    import tarfile

    monkeypatch.chdir(tmp_path)
    ok, encoded = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok
    jpg = encoded.tobytes()
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz") as archive:
        for identity in ("alice", "bob", "carol", "dave"):
            for index in range(4):
                name = f"lfw/{identity}/{identity}_{index:04d}.jpg"
                info = tarfile.TarInfo(name)
                info.size = len(jpg)
                archive.addfile(info, io.BytesIO(jpg))
    tgz_payload = bundle.getvalue()

    def fake_urlopen(request, timeout=120):
        del timeout
        return io.BytesIO(tgz_payload)

    class _ConstantExtractor:
        name = "arcface"
        device_info = "cpu (ctx_id=-1)"

        def extract(self, image):
            del image
            return [_face(np.array([0.0, 0.0, 1.0], dtype=np.float32))]

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        prepare_payload = run(
            [
                "prepare-dataset",
                "--dataset", "lfw",
                "--root", str(tmp_path / "data" / "lfw"),
                "--min-images", "2",
                "--seed", "42",
            ]
        )
        assert prepare_payload["dataset"] == "lfw"
        splits_path = Path(prepare_payload["splits_path"])
        assert splits_path.exists()
        assert json.loads(splits_path.read_text(encoding="utf-8"))["dataset"] == "lfw"

        eval_payload = run_evaluate(
            [
                "evaluate",
                "--splits", str(splits_path),
                "--adapter", "none",
                "--model", "arcface",
                "--threshold", "0.5",
                "--metrics-csv", str(tmp_path / "metrics.csv"),
                "--output-json", str(tmp_path / "summary.json"),
                "--output-detail-csv", str(tmp_path / "detail.csv"),
            ],
            extractor=_ConstantExtractor(),
        )

    assert eval_payload["mode"] == "baseline"
    assert eval_payload["n_queries"] >= 1
    assert (tmp_path / "summary.json").exists()

