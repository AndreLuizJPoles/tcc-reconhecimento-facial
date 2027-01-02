"""Testes da galeria e da identificação 1:N (sem InsightFace real)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.evaluation import FaceComparator
from src.gallery import FaceGallery, GalleryRecord
from src.models import ArcFaceExtractor


def _write_jpg(path, shape: tuple[int, int] = (40, 40)) -> None:
    blank = np.zeros((*shape, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok
    path.write_bytes(encoded.tobytes())


def _record(identity: str, values: list[float], path: str = "x.jpg") -> GalleryRecord:
    return GalleryRecord(
        identity=identity,
        image_path=path,
        embedding=np.array(values, dtype=np.float32),
        bbox=np.array([0, 0, 10, 10], dtype=np.float32),
        det_score=0.9,
    )


def test_identify_returns_best_identity_above_threshold() -> None:
    records = [
        _record("joao", [1.0, 0.0], "joao.jpg"),
        _record("maria", [0.0, 1.0], "maria.jpg"),
    ]
    result = FaceComparator(threshold=0.4).identify(
        np.array([0.9, 0.1], dtype=np.float32),
        records,
    )
    assert result.matched is True
    assert result.identity == "joao"
    assert result.best_gallery_path == "joao.jpg"
    assert result.candidates[0].identity == "joao"


def test_identify_rejects_below_threshold() -> None:
    records = [_record("joao", [1.0, 0.0])]
    result = FaceComparator(threshold=0.9).identify(
        np.array([0.0, 1.0], dtype=np.float32),
        records,
    )
    assert result.matched is False
    assert result.identity is None
    assert result.best_gallery_path is None
    assert result.similarity == pytest.approx(0.0)


def test_identify_uses_max_score_per_identity() -> None:
    records = [
        _record("joao", [1.0, 0.0], "joao_a.jpg"),
        _record("joao", [0.0, 1.0], "joao_b.jpg"),
    ]
    result = FaceComparator(threshold=0.5).identify(
        np.array([1.0, 0.0], dtype=np.float32),
        records,
    )
    assert result.matched is True
    assert result.identity == "joao"
    assert result.similarity == pytest.approx(1.0)
    assert result.best_gallery_path == "joao_a.jpg"


def test_identify_empty_gallery_raises() -> None:
    with pytest.raises(ValueError, match="vazia"):
        FaceComparator().identify(np.array([1.0, 0.0], dtype=np.float32), [])


def test_enroll_from_identity_folders(tmp_path) -> None:
    joao = tmp_path / "joao"
    maria = tmp_path / "maria"
    joao.mkdir()
    maria.mkdir()
    _write_jpg(joao / "1.jpg")
    _write_jpg(maria / "1.jpg")

    app = MagicMock()
    app.get.side_effect = [
        [
            SimpleNamespace(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                bbox=np.array([0, 0, 5, 5], dtype=np.float32),
                det_score=0.9,
            )
        ],
        [
            SimpleNamespace(
                embedding=np.array([0.0, 1.0], dtype=np.float32),
                bbox=np.array([0, 0, 6, 6], dtype=np.float32),
                det_score=0.8,
            )
        ],
    ]
    gallery, report = FaceGallery.enroll(tmp_path, ArcFaceExtractor(app=app))
    assert report.enrolled == 2
    assert {record.identity for record in gallery.records} == {"joao", "maria"}

    index_path = tmp_path / "gallery.npz"
    gallery.save(index_path)
    loaded = FaceGallery.load(index_path)
    assert len(loaded) == 2


def test_enroll_skips_image_without_faces(tmp_path) -> None:
    person = tmp_path / "ana"
    person.mkdir()
    _write_jpg(person / "sem_rosto.jpg")
    app = MagicMock()
    app.get.return_value = []
    gallery, report = FaceGallery.enroll(tmp_path, ArcFaceExtractor(app=app))
    assert report.enrolled == 0
    assert len(gallery) == 0
    assert any("nenhum rosto" in item for item in report.skipped)


def test_enroll_skips_multiple_faces_in_gallery_image(tmp_path) -> None:
    person = tmp_path / "ana"
    person.mkdir()
    _write_jpg(person / "grupo.jpg")
    app = MagicMock()
    app.get.return_value = [
        SimpleNamespace(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            bbox=np.array([0, 0, 5, 5], dtype=np.float32),
            det_score=0.9,
        ),
        SimpleNamespace(
            embedding=np.array([0.0, 1.0], dtype=np.float32),
            bbox=np.array([6, 0, 10, 5], dtype=np.float32),
            det_score=0.8,
        ),
    ]
    gallery, report = FaceGallery.enroll(tmp_path, ArcFaceExtractor(app=app))
    assert report.enrolled == 0
    assert any("rostos" in item for item in report.skipped)


def test_enroll_aligned_112_uses_embed_aligned_without_extract(tmp_path) -> None:
    person = tmp_path / "ana"
    person.mkdir()
    _write_jpg(person / "ana_0001.jpg", shape=(112, 112))

    extractor = MagicMock()
    extractor.embed_aligned.return_value = np.array([[0.6, 0.8]], dtype=np.float32)

    gallery, report = FaceGallery.enroll(tmp_path, extractor)

    assert report.enrolled == 1
    assert report.skipped == []
    extractor.extract.assert_not_called()
    extractor.embed_aligned.assert_called_once()
    args, kwargs = extractor.embed_aligned.call_args
    assert kwargs.get("flip") is False
    assert len(args[0]) == 1
    assert args[0][0].shape[:2] == (112, 112)
    record = gallery.records[0]
    assert record.identity == "ana"
    assert record.embedding == pytest.approx(np.array([0.6, 0.8], dtype=np.float32))
    assert record.bbox.tolist() == [0.0, 0.0, 112.0, 112.0]
    assert record.bbox.dtype == np.float32
    assert record.det_score == pytest.approx(1.0)


def test_enroll_non_112_image_still_uses_extract(tmp_path) -> None:
    person = tmp_path / "ana"
    person.mkdir()
    _write_jpg(person / "foto.jpg", shape=(40, 40))

    extractor = MagicMock()
    extractor.extract.return_value = [
        SimpleNamespace(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            bbox=np.array([1, 2, 10, 20], dtype=np.float32),
            det_score=0.91,
        )
    ]

    gallery, report = FaceGallery.enroll(tmp_path, extractor)

    assert report.enrolled == 1
    extractor.extract.assert_called_once()
    extractor.embed_aligned.assert_not_called()
    record = gallery.records[0]
    assert record.embedding == pytest.approx(np.array([1.0, 0.0], dtype=np.float32))
    assert record.bbox.tolist() == [1.0, 2.0, 10.0, 20.0]
    assert record.det_score == pytest.approx(0.91)


def test_enroll_normal_photo_skips_zero_and_multiple_faces(tmp_path) -> None:
    sem_rosto = tmp_path / "ana"
    grupo = tmp_path / "bruno"
    sem_rosto.mkdir()
    grupo.mkdir()
    _write_jpg(sem_rosto / "sem_rosto.jpg", shape=(80, 80))
    _write_jpg(grupo / "grupo.jpg", shape=(80, 80))

    extractor = MagicMock()
    extractor.extract.side_effect = [
        [],
        [
            SimpleNamespace(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                bbox=np.array([0, 0, 5, 5], dtype=np.float32),
                det_score=0.9,
            ),
            SimpleNamespace(
                embedding=np.array([0.0, 1.0], dtype=np.float32),
                bbox=np.array([6, 0, 10, 5], dtype=np.float32),
                det_score=0.8,
            ),
        ],
    ]

    gallery, report = FaceGallery.enroll(tmp_path, extractor)

    assert report.enrolled == 0
    assert len(gallery) == 0
    extractor.embed_aligned.assert_not_called()
    assert extractor.extract.call_count == 2
    assert any("nenhum rosto" in item for item in report.skipped)
    assert any("rostos" in item for item in report.skipped)


def test_identify_figure_draws_full_bbox_on_aligned_crop() -> None:
    from src.models import FaceDetection
    from src.visualization import _draw_boxes

    image = np.zeros((112, 112, 3), dtype=np.uint8)
    detection = FaceDetection(
        embedding=np.ones(2, dtype=np.float32),
        bbox=np.array([0, 0, 112, 112], dtype=np.float32),
        det_score=1.0,
    )
    canvas = _draw_boxes(image, [detection], selected_index=0)
    assert canvas.shape == image.shape
    assert np.any(canvas != image)
