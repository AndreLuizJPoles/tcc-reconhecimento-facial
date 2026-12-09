"""Loader dos .bin InsightFace e prepare a partir de um zip local."""

import pickle
import zipfile

import cv2
import numpy as np
import pytest

from src.data.verification import (
    VERIFICATION_BENCHMARKS,
    format_dataset_sources,
    load_aligned_bin,
    prepare_verification_bins,
    resolve_benchmark_names,
)
from src.main import run


def _jpeg(color: tuple[int, int, int]) -> bytes:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :] = color
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _toy_pair_bins(n_pairs: int = 4) -> tuple[list[bytes], list[bool]]:
    bins: list[bytes] = []
    issame: list[bool] = []
    same = (255, 0, 0)  # BGR: canal 0 alto, sobrevive ao JPEG
    other = (0, 255, 0)
    for index in range(n_pairs):
        if index % 2 == 0:
            bins.append(_jpeg(same))
            bins.append(_jpeg(same))
            issame.append(True)
        else:
            bins.append(_jpeg(same))
            bins.append(_jpeg(other))
            issame.append(False)
    return bins, issame


def test_sources_document_insightface_zoo() -> None:
    text = format_dataset_sources()
    assert "faces_emore" in text
    assert "MS1M-RetinaFace" in text
    for filename in ("lfw.bin", "cfp_fp.bin", "agedb_30.bin", "calfw.bin", "cplfw.bin"):
        assert filename in text
    assert "1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR" in text
    assert "1JgmzL9OLTqDAZE86pBgETtSQL4USKTFy" in text


def test_resolve_benchmark_aliases() -> None:
    assert resolve_benchmark_names(None) == list(VERIFICATION_BENCHMARKS)
    assert resolve_benchmark_names(["LFW", "cfp-fp", "agedb"]) == [
        "lfw",
        "cfp_fp",
        "agedb_30",
    ]
    with pytest.raises(ValueError, match="desconhecido"):
        resolve_benchmark_names(["megaface"])


def test_load_jpeg_bin_is_bgr(tmp_path) -> None:
    bins, issame = _toy_pair_bins()
    path = tmp_path / "lfw.bin"
    path.write_bytes(pickle.dumps((bins, issame), protocol=pickle.HIGHEST_PROTOCOL))
    dataset = load_aligned_bin(path, name="lfw")
    assert dataset.name == "lfw"
    assert dataset.n_pairs == 4
    assert dataset.images.shape == (8, 112, 112, 3)
    assert dataset.images.dtype == np.uint8
    assert dataset.issame.tolist() == issame
    # cv2.imencode/imdecode preserva BGR: azul puro continua no canal 0.
    assert int(dataset.images[0, 0, 0, 0]) > 200
    assert int(dataset.images[0, 0, 0, 1]) < 30
    assert int(dataset.images[0, 0, 0, 2]) < 30


def test_load_accepts_swapped_tuple_and_numeric_labels(tmp_path) -> None:
    bins, issame = _toy_pair_bins(n_pairs=2)
    path = tmp_path / "cfp_fp.bin"
    labels = np.asarray(issame, dtype=np.int64)
    path.write_bytes(pickle.dumps((labels, bins)))
    dataset = load_aligned_bin(path)
    assert dataset.n_pairs == 2
    assert dataset.issame.dtype == bool
    assert dataset.issame.tolist() == issame


def test_load_jpeg_stored_as_uint8_ndarray(tmp_path) -> None:
    """CFP-FP, AgeDB-30, CALFW e CPLFW guardam o JPEG como ndarray uint8."""
    encoded = _jpeg((255, 0, 0))
    flat = np.frombuffer(encoded, dtype=np.uint8).copy()
    column = flat.reshape(-1, 1)
    path = tmp_path / "cfp_fp.bin"
    path.write_bytes(pickle.dumps(([column, flat], [True]), protocol=pickle.HIGHEST_PROTOCOL))
    dataset = load_aligned_bin(path, name="cfp_fp")
    assert dataset.n_pairs == 1
    assert dataset.images.shape == (2, 112, 112, 3)
    assert dataset.images.dtype == np.uint8
    for image in dataset.images:
        assert int(image[0, 0, 0]) > 200
        assert int(image[0, 0, 1]) < 30
        assert int(image[0, 0, 2]) < 30


def test_load_rgb_ndarray_converts_to_bgr(tmp_path) -> None:
    rgb = np.zeros((112, 112, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # R
    path = tmp_path / "agedb_30.bin"
    path.write_bytes(pickle.dumps(([rgb, rgb], [True])))
    dataset = load_aligned_bin(path)
    # RGB (255, 0, 0) vira BGR (0, 0, 255).
    assert int(dataset.images[0, 0, 0, 0]) == 0
    assert int(dataset.images[0, 0, 0, 2]) == 255


def test_load_rejects_bad_payload_and_count_mismatch(tmp_path) -> None:
    broken = tmp_path / "bad.bin"
    broken.write_bytes(pickle.dumps({"nope": 1}))
    with pytest.raises(ValueError, match="issame"):
        load_aligned_bin(broken)

    mismatch = tmp_path / "lfw.bin"
    mismatch.write_bytes(pickle.dumps(([_jpeg((1, 2, 3))], [True])))
    with pytest.raises(ValueError, match="imagens"):
        load_aligned_bin(mismatch)


def test_prepare_extracts_only_requested_bins(tmp_path) -> None:
    bins, issame = _toy_pair_bins()
    raw = tmp_path / "faces_emore"
    raw.mkdir()
    (raw / "lfw.bin").write_bytes(pickle.dumps((bins, issame)))
    (raw / "train.rec").write_bytes(b"nao-extrair")
    archive_path = tmp_path / "faces_emore.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(raw / "lfw.bin", "faces_emore/lfw.bin")
        archive.write(raw / "train.rec", "faces_emore/train.rec")

    dest = tmp_path / "verification"
    first = prepare_verification_bins(
        ["lfw"],
        dest,
        archive=archive_path,
    )
    assert (dest / "lfw.bin").is_file()
    assert not (dest / "train.rec").exists()
    assert first["source"] == "archive"
    assert first["files"][0]["downloaded"] is True
    assert first["files"][0]["n_pairs"] == 4

    second = prepare_verification_bins(["lfw"], dest, archive=archive_path)
    assert second["files"][0]["downloaded"] is False

    payload = run(
        [
            "prepare-verification",
            "--benchmarks",
            "lfw",
            "--output",
            str(dest),
            "--archive",
            str(archive_path),
        ]
    )
    assert payload["files"][0]["n_pairs"] == 4
