"""Testes offline do gerador de galeria com detector YuNet mockado."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import gallery_builder
from src.gallery_builder import DetectedFace, GalleryJob, normalize_identity
from src.main import run, run_gallery


def _write_image(path: Path, size: tuple[int, int] = (80, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def _face(
    source: Path,
    face_index: int = 0,
    score: float = 0.95,
    color: int = 200,
) -> DetectedFace:
    return DetectedFace(
        source_path=source,
        face_index=face_index,
        bbox=(5.0, 6.0, 25.0, 30.0),
        det_score=score,
        aligned=np.full((112, 112, 3), color, dtype=np.uint8),
    )


class _FakeDetector:
    """Implementa a API de cv2.FaceDetectorYN usada por GalleryJob."""

    def __init__(
        self,
        rows: np.ndarray | None = None,
        original_size: tuple[int, int] | None = None,
    ) -> None:
        self.rows = rows
        self.original_size = original_size
        self.input_size: tuple[int, int] | None = None
        self.input_sizes: list[tuple[int, int]] = []

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 - API OpenCV
        self.input_size = (int(size[0]), int(size[1]))
        self.input_sizes.append(self.input_size)

    def detect(self, image: np.ndarray) -> tuple[float, np.ndarray | None]:
        if self.rows is None:
            return 0.0, None
        if self.original_size is None:
            return 0.0, self.rows
        height, width = image.shape[:2]
        orig_w, orig_h = self.original_size
        scale_x = width / float(orig_w)
        scale_y = height / float(orig_h)
        scaled = []
        for row in np.asarray(self.rows, dtype=np.float32).reshape(-1, 15):
            item = row.copy()
            item[0] *= scale_x
            item[2] *= scale_x
            item[1] *= scale_y
            item[3] *= scale_y
            item[4:14:2] *= scale_x
            item[5:14:2] *= scale_y
            scaled.append(item)
        return 0.0, np.stack(scaled)


def _patch_detector(
    monkeypatch,
    rows: np.ndarray | None = None,
    original_size: tuple[int, int] | None = None,
):
    fake = _FakeDetector(rows, original_size=original_size)

    def _create(*args, **kwargs):
        return fake

    monkeypatch.setattr(gallery_builder.cv2.FaceDetectorYN, "create", _create)
    monkeypatch.setattr(
        gallery_builder,
        "_align_face",
        lambda image, kps, bbox: np.full((112, 112, 3), 200, dtype=np.uint8),
    )
    return fake


def _yunet_row(x: float = 5.0, y: float = 6.0, w: float = 20.0, h: float = 24.0, score: float = 0.95) -> np.ndarray:
    # [x, y, w, h, 5 landmark pairs (10 values), score]
    kps = [x + 4, y + 5, x + 15, y + 5, x + 10, y + 12, x + 6, y + 19, x + 14, y + 19]
    return np.array([x, y, w, h, *kps, score], dtype=np.float32)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("João Silva", "João_Silva"),
        ("maria_oliveira_santos", "maria_oliveira_santos"),
        ("  Ana   Souza  ", "Ana_Souza"),
        ("O'Connor-Smith Costa", "O'Connor-Smith_Costa"),
        ("Élodie D'Ávila", "Élodie_D'Ávila"),
    ],
)
def test_normalize_identity_valid(raw: str, expected: str) -> None:
    assert normalize_identity(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "João", "A B C D", "../João_Silva", "João/Silva", "João..Silva", "João 123", "João@Silva"],
)
def test_normalize_identity_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_identity(raw)


def test_next_available_path_and_assign_identity_never_overwrite(tmp_path) -> None:
    source = _write_image(tmp_path / "all" / "foto.jpg")
    job = GalleryJob(tmp_path / "all", tmp_path / "out")
    faces = [_face(source, 0), _face(source, 1, color=100)]

    first = job.next_available_path("Ana Souza")
    assert first == tmp_path / "out" / "Ana_Souza" / "Ana_Souza_0001.jpg"

    saved = job.assign_identity("Ana Souza", faces)
    assert len(saved) == 2
    assert [path.name for path in saved] == ["Ana_Souza_0001.jpg", "Ana_Souza_0002.jpg"]
    assert all(path.is_file() for path in saved)
    assert saved[0].read_bytes() != saved[1].read_bytes()

    # Nova chamada com recorte distinto não sobrescreve os arquivos anteriores.
    before = [path.read_bytes() for path in saved]
    more = job.assign_identity("Ana_Souza", [_face(source, color=150)])
    assert more == [tmp_path / "out" / "Ana_Souza" / "Ana_Souza_0003.jpg"]
    assert [path.read_bytes() for path in saved] == before
    assert "Ana_Souza" in job.identities()
    assert job.stats()["assigned"] == 3


def test_list_input_images_extensions_and_subfolders(tmp_path) -> None:
    root = tmp_path / "all"
    expected = [
        root / "sub" / "a.JPG",
        root / "sub" / "b.png",
        root / "c.bmp",
        root / "d.webp",
        root / "e.tif",
        root / "f.tiff",
        root / "g.jpeg",
    ]
    for path in expected:
        _write_image(path)
    _write_image(root / "ignore.txt")
    (root / "ignore.txt").write_text("not an image", encoding="utf-8")

    job = GalleryJob(root, tmp_path / "out")
    assert job.list_input_images() == sorted(expected)


def test_manifest_resume_and_detect_scaling(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    first = _write_image(root / "a.jpg", size=(2000, 1000))
    second = _write_image(root / "b.jpg", size=(80, 60))
    # bbox/landmarks na imagem original 2000x1000; o fake reescala por tamanho.
    rows = np.array([_yunet_row(x=10.0, y=12.0, w=40.0, h=48.0)], dtype=np.float32)
    fake = _patch_detector(monkeypatch, rows, original_size=(2000, 1000))

    weights = tmp_path / "yunet.onnx"
    weights.write_bytes(b"fake-yunet")
    job = GalleryJob(
        root,
        tmp_path / "out",
        detector_path=weights,
        max_side=1000,
        score_threshold=0.75,
    )
    assert job.manifest_path == tmp_path / "out" / "gallery_manifest.json"

    faces_a = job.detect_image(first)
    assert len(faces_a) == 1
    # 2000x1000: escalas 640x320 e 1000x500; bbox permanece na original.
    assert fake.input_sizes == [(640, 320), (1000, 500)]
    assert faces_a[0].bbox == pytest.approx((10.0, 12.0, 50.0, 60.0))
    assert faces_a[0].aligned.shape == (112, 112, 3)
    job.record_result(first, faces_a)

    fake.rows = None
    fake.original_size = None
    faces_b = job.detect_image(second)
    assert faces_b == []
    job.record_result(second, faces_b)

    data = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert set(data["status"]) == {"a.jpg", "b.jpg"}
    assert data["status"]["a.jpg"]["status"] == "detected"
    assert data["status"]["b.jpg"]["status"] == "no_face"

    # Segunda execução não reprocessa nada.
    job2 = GalleryJob(root, tmp_path / "out", detector_path=weights, max_side=1000)
    assert list(job2.iter_new_images()) == []
    assert job2.stats() == {
        "total": 2,
        "processed": 2,
        "with_face": 1,
        "no_face": 1,
        "errors": 0,
        "assigned": 0,
        "ignored": 0,
    }


def test_log_of_no_face_and_error_and_retry_errors(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    ok = _write_image(root / "ok.jpg")
    broken = _write_image(root / "broken.jpg")
    no_face = _write_image(root / "empty.jpg")

    calls: list[str] = []

    def _detect_image(path: Path):
        calls.append(path.name)
        if path.name == "broken.jpg":
            raise ValueError("imagem corrompida de teste")
        return [_face(path)] if path.name == "ok.jpg" else []

    monkeypatch.setattr(GalleryJob, "detect_image", lambda self, path: _detect_image(Path(path)))

    job = GalleryJob(root, tmp_path / "out", retry_errors=False)
    for path in job.iter_new_images():
        faces: list[DetectedFace] = []
        try:
            faces = job.detect_image(path)
        except ValueError as error:
            job.record_result(path, [], error=error)
        else:
            job.record_result(path, faces)

    assert sorted(calls) == ["broken.jpg", "empty.jpg", "ok.jpg"]
    log_text = job.log_path.read_text(encoding="utf-8")
    assert "NO_FACE empty.jpg" in log_text
    assert "ERRO broken.jpg: imagem corrompida de teste" in log_text
    assert job.stats()["errors"] == 1

    # Sem retry, erro não volta; com retry, volta apenas broken.jpg.
    assert list(GalleryJob(root, tmp_path / "out").iter_new_images()) == []
    retry_job = GalleryJob(root, tmp_path / "out", retry_errors=True)
    assert [path.name for path in retry_job.iter_new_images()] == ["broken.jpg"]


def test_ignore_faces_and_stats(tmp_path) -> None:
    root = tmp_path / "all"
    a = _write_image(root / "a.jpg")
    b = _write_image(root / "b.jpg")
    job = GalleryJob(root, tmp_path / "out")
    job.record_result(a, [_face(a)])
    job.record_result(b, [])

    job.ignore_faces([_face(a)])
    assert job.stats()["ignored"] == 1
    assert json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]["status"] == "ignored"
    assert "IGNORED a.jpg" in job.log_path.read_text(encoding="utf-8")
    assert job.identities() == []


def test_run_gallery_headless_and_dispatch(monkeypatch, tmp_path, capsys) -> None:
    root = tmp_path / "all"
    _write_image(root / "a.jpg")
    _write_image(root / "b.png")

    def _detect_image(self, path: Path):
        return [_face(Path(path))] if Path(path).suffix == ".jpg" else []

    monkeypatch.setattr(GalleryJob, "detect_image", _detect_image)

    argv = ["gallery", "--input", str(root), "--output", str(tmp_path / "out"), "--headless"]
    payload = run_gallery(argv)
    assert payload["stats"]["total"] == 2
    assert payload["stats"]["with_face"] == 1
    assert payload["stats"]["no_face"] == 1
    assert "Processadas: 2/2" in capsys.readouterr().out

    # Segunda chamada via run() não reprocessa (retomada pelo manifesto).
    payload2 = run(argv)
    assert payload2["stats"]["processed"] == 2

    # Nenhuma atribuição automática em modo headless.
    assert json.loads((tmp_path / "out" / "gallery_manifest.json").read_text(encoding="utf-8"))["assignments"] == []

    # Sem --headless, delega lazy para src.gallery_ui.launch_gallery.
    launched: list[GalleryJob] = []
    monkeypatch.setattr("src.gallery_ui.launch_gallery", lambda job: launched.append(job), raising=False)
    ui_payload = run(["gallery", "--input", str(root), "--output", str(tmp_path / "out")])
    assert ui_payload == {"launched_ui": True, "manifest": str(tmp_path / "out" / "gallery_manifest.json")}
    assert len(launched) == 1


def test_offline_detector_only_local_and_weights_tracking(tmp_path, monkeypatch) -> None:
    """Bloqueio 2: apenas o ONNX local, sem rede, com SHA-256 calculado uma vez."""
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    weights = tmp_path / "face_detection_yunet_2023mar.onnx"
    expected_hash = hashlib.sha256(b"fake-local-yunet-weights").hexdigest()
    weights.write_bytes(b"fake-local-yunet-weights")
    read_calls: list[Path] = []

    real_sha_file = gallery_builder._sha256_file

    def _counting_sha(path: Path) -> str:
        read_calls.append(path)
        return real_sha_file(path)

    monkeypatch.setattr(gallery_builder, "_sha256_file", _counting_sha)
    fake = _patch_detector(monkeypatch, np.array([_yunet_row()], dtype=np.float32))

    job = GalleryJob(root, tmp_path / "out", detector_path=weights)
    job.detect_image(source)
    assert fake.input_size == (80, 60)
    assert job.weights_sha256 == expected_hash
    assert len(read_calls) == 1
    assert job.detector_model == "YuNet (face_detection_yunet_2023mar.onnx)"
    data = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert data["weights_sha256"] == expected_hash
    assert data["detector_model"] == "YuNet (face_detection_yunet_2023mar.onnx)"

    # Ausência do ONNX local falha com mensagem clara, sem tentar baixar nada.
    missing = GalleryJob(root, tmp_path / "out", detector_path=tmp_path / "ausente.onnx")
    with pytest.raises(FileNotFoundError, match="YuNet"):
        missing.detect_image(source)


def test_identity_collision_and_sha256_duplicate_blocks(tmp_path) -> None:
    """Bloqueio 3: colisão de nome normalizado e SHA-256 entre identidades."""
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=200)

    saved = job.assign_identity("João Silva", [face])
    assert len(saved) == 1

    # Mesmo nome ignorando caixa/acentos não pode criar outra pasta.
    with pytest.raises(ValueError, match="Colisão de identidade"):
        job.assign_identity("joao_silva", [_face(source, color=100)])
    assert not (tmp_path / "out" / "joao_silva").exists()

    # Mesmo recorte na mesma identidade: pulado e logado como duplicata.
    same = job.assign_identity("João Silva", [_face(source, color=200)])
    assert same == []
    log_text = job.log_path.read_text(encoding="utf-8")
    assert "SKIP" in log_text and "duplicata na mesma identidade" in log_text

    # Mesmo recorte em identidade diferente: bloqueado com ValueError claro.
    with pytest.raises(ValueError, match="sha256"):
        job.assign_identity("Maria Souza", [_face(source, color=200)])

    # Recorte distinto em outra identidade é aceito.
    other = job.assign_identity("Maria Souza", [_face(source, color=50)])
    assert len(other) == 1

    # Colisão pré-existente entre pastas no disco também é detectada ao abrir.
    (tmp_path / "other_out" / "Joao_Silva").mkdir(parents=True)
    (tmp_path / "other_out" / "João_Silva").mkdir(parents=True)
    with pytest.raises(ValueError, match="Colisão de identidade"):
        GalleryJob(root, tmp_path / "other_out")


def test_traceability_fields_in_manifest(tmp_path) -> None:
    """Campos de rastreabilidade por registro confirmado, sem dados demográficos."""
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    monkeypatch_hash = hashlib.sha256(b"traceable-weights").hexdigest()
    job = GalleryJob(root, tmp_path / "out")
    job._weights_sha256 = monkeypatch_hash
    job.record_result(source, [_face(source)])

    face = _face(source)
    saved = job.assign_identity("Ana Souza", [face])
    data = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert len(data["assignments"]) == 1
    record = data["assignments"][0]
    expected_sha = hashlib.sha256(saved[0].read_bytes()).hexdigest()
    assert record["source_path"] == "a.jpg"
    assert record["sha256"] == expected_sha
    assert record["identity"] == "Ana_Souza"
    assert record["confirmed_by"] == "operador_local"
    assert record["detector_model"] == "YuNet (face_detection_yunet_2023mar.onnx)"
    assert record["weights_sha256"] == monkeypatch_hash
    assert record["bbox"] == [5.0, 6.0, 25.0, 30.0]
    assert record["det_score"] == 0.95
    assert record["skip_reason"] is None
    assert "T" in record["timestamp"]
    assert set(record) & {"gender", "age", "race", "ethnicity"} == set()

    job.ignore_faces([face])
    status = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
    assert status["status"] == "ignored"
    assert status["skip_reason"] == "ignorado pelo operador local"
