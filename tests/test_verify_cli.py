"""CLI verify com embedder falso e .bin sintético (sem buffalo_l)."""

import json
import pickle

import cv2
import numpy as np
import pytest

from src.embedders.adapted import AdaptedArcFaceExtractor
from src.embedders.arcface import ArcFaceExtractor
from src.finetuning import LinearAdapter
from src.main import run
from src.metrics import VerificationReport
from src.verification import save_verification_report, save_verification_summary


def _jpeg(color: tuple[int, int, int]) -> bytes:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :] = color
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _write_lfw_bin(path, n_pairs: int = 20) -> None:
    bins: list[bytes] = []
    issame: list[bool] = []
    same = (30, 40, 200)
    other = (180, 20, 20)
    for index in range(n_pairs):
        if index % 2 == 0:
            bins.append(_jpeg(same))
            bins.append(_jpeg(same))
            issame.append(True)
        else:
            bins.append(_jpeg(same))
            bins.append(_jpeg(other))
            issame.append(False)
    path.write_bytes(pickle.dumps((bins, issame)))


class _ColorEmbedder:
    name = "toy"

    def embed_aligned(self, images, *, flip: bool = False, batch_size: int = 32):
        del flip, batch_size
        array = np.asarray(images)
        if array.ndim == 3:
            array = array[None, ...]
        color = array.mean(axis=(1, 2)).astype(np.float32)
        norms = np.linalg.norm(color, axis=1, keepdims=True)
        return color / np.clip(norms, 1e-8, None)


def test_verify_writes_table_and_roc(tmp_path) -> None:
    data_dir = tmp_path / "verification"
    data_dir.mkdir()
    _write_lfw_bin(data_dir / "lfw.bin")
    output_dir = tmp_path / "results"
    payload = run(
        [
            "verify",
            "--model",
            "arcface",
            "--benchmarks",
            "lfw",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--n-folds",
            "5",
            "--batch-size",
            "4",
            "--roc",
            "--device",
            "cpu",
        ],
        extractor=_ColorEmbedder(),
    )
    assert payload["benchmarks"][0]["accuracy_mean"] == pytest.approx(1.0)
    assert payload["benchmarks"][0]["auc"] == pytest.approx(1.0)
    model_dir = output_dir / "toy"
    assert (model_dir / "lfw.json").is_file()
    assert (model_dir / "lfw.csv").is_file()
    assert (model_dir / "summary.csv").is_file()
    assert (model_dir / "summary.json").is_file()
    assert (model_dir / "lfw_roc.json").is_file()
    assert (model_dir / "lfw_roc.png").is_file()
    summary = (model_dir / "summary.csv").read_text(encoding="utf-8")
    assert "lfw" in summary
    assert "accuracy_mean" in summary


def _report(name: str, accuracy: float, model: str = "arcface") -> VerificationReport:
    return VerificationReport(
        accuracy_mean=accuracy,
        accuracy_std=0.0,
        fold_accuracies=[accuracy, accuracy],
        fold_thresholds=[0.2, 0.2],
        auc=accuracy,
        eer=0.0,
        eer_threshold=0.2,
        tar_at_far={"1e-02": 1.0, "1e-03": 1.0, "1e-04": 1.0},
        far_at_target={"1e-02": 0.0, "1e-03": 0.0, "1e-04": 0.0},
        best_threshold=0.2,
        best_threshold_mean=0.2,
        best_threshold_std=0.0,
        n_pairs=4,
        n_genuine=2,
        n_impostor=2,
        n_folds=2,
        benchmark=name,
        model=model,
        flip=True,
        device="cpu",
        batch_size=4,
        embed_seconds=1.0,
    )


def test_summary_keeps_other_benchmarks_and_models(tmp_path) -> None:
    lfw = _report("lfw", 0.99)
    save_verification_report(lfw, tmp_path)
    save_verification_summary([lfw], tmp_path)

    cfp = _report("cfp_fp", 0.97)
    save_verification_report(cfp, tmp_path)
    summary_csv, summary_json = save_verification_summary([cfp], tmp_path)
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert [item["benchmark"] for item in payload] == ["lfw", "cfp_fp"]
    assert payload[0]["accuracy_mean"] == pytest.approx(0.99)
    assert "lfw" in summary_csv.read_text(encoding="utf-8")
    assert summary_csv.parent == tmp_path / "arcface"

    overwritten = _report("lfw", 0.5)
    save_verification_report(overwritten, tmp_path)
    _, summary_json = save_verification_summary([overwritten], tmp_path)
    by_name = {
        item["benchmark"]: item
        for item in json.loads(summary_json.read_text(encoding="utf-8"))
    }
    assert by_name["lfw"]["accuracy_mean"] == pytest.approx(0.5)
    assert by_name["cfp_fp"]["accuracy_mean"] == pytest.approx(0.97)
    assert json.loads((tmp_path / "arcface" / "lfw.json").read_text(encoding="utf-8"))[
        "accuracy_mean"
    ] == pytest.approx(0.5)

    other = _report("lfw", 0.1, model="auraface")
    save_verification_report(other, tmp_path)
    save_verification_summary([other], tmp_path)
    assert json.loads((tmp_path / "arcface" / "lfw.json").read_text(encoding="utf-8"))[
        "accuracy_mean"
    ] == pytest.approx(0.5)
    assert json.loads((tmp_path / "auraface" / "lfw.json").read_text(encoding="utf-8"))[
        "accuracy_mean"
    ] == pytest.approx(0.1)
    aura = json.loads((tmp_path / "auraface" / "summary.json").read_text(encoding="utf-8"))
    assert [item["benchmark"] for item in aura] == ["lfw"]


class _DeviceEmbedder(_ColorEmbedder):
    device_info = "cuda (CUDAExecutionProvider, CPUExecutionProvider)"


def test_verify_records_effective_device_not_request(tmp_path) -> None:
    data_dir = tmp_path / "verification"
    data_dir.mkdir()
    _write_lfw_bin(data_dir / "lfw.bin")
    output_dir = tmp_path / "results"

    payload = run(
        [
            "verify",
            "--benchmarks",
            "lfw",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--n-folds",
            "5",
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ],
        extractor=_DeviceEmbedder(),
    )

    expected = _DeviceEmbedder.device_info
    assert payload["device"] == expected
    assert payload["benchmarks"][0]["device"] == expected
    saved = json.loads(
        (output_dir / "toy" / "lfw.json").read_text(encoding="utf-8")
    )
    assert saved["device"] == expected


def test_verify_missing_bin_names_prepare(tmp_path) -> None:
    with pytest.raises(ValueError, match="ausentes"):
        run(
            [
                "verify",
                "--benchmarks",
                "lfw",
                "cplfw",
                "--data-dir",
                str(tmp_path),
            ],
            extractor=_ColorEmbedder(),
        )


def test_embed_aligned_skips_detector_and_sums_flip() -> None:
    class _Recognition:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def get_feat(self, imgs):
            self.calls.append(len(imgs))
            rows = []
            for image in imgs:
                half = image.shape[1] // 2
                rows.append(
                    [
                        1.0 + float(image[:, :half, 0].mean()),
                        float(image[:, half:, 0].mean()),
                    ]
                )
            return np.asarray(rows, dtype=np.float32)

    recognition = _Recognition()
    extractor = ArcFaceExtractor(recognition=recognition)
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :56, 0] = 200
    image[:, 56:, 0] = 10
    single = extractor.embed_aligned(image, flip=False)
    assert single.shape == (1, 2)
    assert np.isclose(np.linalg.norm(single), 1.0)

    seen = recognition.calls
    recognition.calls = []
    flipped = extractor.embed_aligned([image, image], flip=True, batch_size=8)
    raw = _Recognition().get_feat([image])[0]
    raw_flip = _Recognition().get_feat([cv2.flip(image, 1)])[0]
    expected = raw + raw_flip
    expected = expected / np.linalg.norm(expected)
    assert flipped.shape == (2, 2)
    assert flipped[0] == pytest.approx(expected, abs=1e-5)
    assert flipped[1] == pytest.approx(expected, abs=1e-5)
    # Um lote, duas chamadas (original + espelho). O detector não entra.
    assert recognition.calls == [2, 2]
    assert seen == [1]

    batched = ArcFaceExtractor(recognition=_Recognition())
    count = _Recognition()
    batched._recognition = count
    out = batched.embed_aligned(np.zeros((5, 8, 8, 3), dtype=np.uint8), batch_size=2)
    assert out.shape == (5, 2)
    assert count.calls == [2, 2, 1]
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_embed_aligned_requires_recognition_model() -> None:
    from unittest.mock import MagicMock

    extractor = ArcFaceExtractor(app=MagicMock())
    with pytest.raises(RuntimeError, match="reconhecimento"):
        extractor.embed_aligned(np.zeros((1, 16, 16, 3), dtype=np.uint8))


def test_embed_aligned_passes_bgr_through() -> None:
    captured: list[np.ndarray] = []

    class _Capture:
        def get_feat(self, imgs):
            captured.extend(np.asarray(image) for image in imgs)
            return np.ones((len(imgs), 4), dtype=np.float32)

    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[:, :, 0] = 7
    image[:, :, 1] = 8
    image[:, :, 2] = 9
    extractor = ArcFaceExtractor(recognition=_Capture())
    extractor.embed_aligned(image[None, ...])
    assert captured[0][:, :, 0].mean() == pytest.approx(7)
    assert captured[0][:, :, 2].mean() == pytest.approx(9)


def test_adapted_embed_aligned_is_l2(tmp_path) -> None:
    del tmp_path

    class _Ones:
        def get_feat(self, imgs):
            return np.ones((len(imgs), 8), dtype=np.float32)

    base = ArcFaceExtractor(recognition=_Ones())
    adapted = AdaptedArcFaceExtractor(
        base=base,
        adapter=LinearAdapter(dim=8),
        device="cpu",
    )
    output = adapted.embed_aligned(np.zeros((2, 112, 112, 3), dtype=np.uint8))
    assert output.shape == (2, 8)
    assert np.allclose(np.linalg.norm(output, axis=1), 1.0, atol=1e-5)
    assert adapted.device_info == "cpu (ctx_id=-1) + adapter cpu"


def test_verify_adapted_records_effective_device_in_json_and_print(
    tmp_path, capsys
) -> None:
    class _ColorFeatures:
        def get_feat(self, imgs):
            rows = []
            for image in imgs:
                means = image.reshape(-1, 3).mean(axis=0) / 255.0
                rows.append([*means, 1.0])
            return np.asarray(rows, dtype=np.float32)

    data_dir = tmp_path / "verification"
    data_dir.mkdir()
    _write_lfw_bin(data_dir / "lfw.bin")
    output_dir = tmp_path / "results"
    base = ArcFaceExtractor(recognition=_ColorFeatures())
    adapted = AdaptedArcFaceExtractor(
        base=base,
        adapter=LinearAdapter(dim=4),
        device="cpu",
    )
    expected = "cpu (ctx_id=-1) + adapter cpu"
    assert adapted.device_info == expected

    payload = run(
        [
            "verify",
            "--benchmarks",
            "lfw",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--n-folds",
            "5",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--adapter",
            "results/adapters/arcface_linear.pt",
        ],
        extractor=adapted,
    )

    assert payload["device"] == expected
    assert payload["benchmarks"][0]["device"] == expected
    saved = json.loads(
        (output_dir / "arcface-adapted" / "lfw.json").read_text(encoding="utf-8")
    )
    assert saved["device"] == expected
    assert f"device={expected}" in capsys.readouterr().out
