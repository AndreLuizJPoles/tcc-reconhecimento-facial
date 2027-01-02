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


def _crop_jpeg(face: DetectedFace) -> bytes:
    ok, encoded = cv2.imencode(".jpg", face.aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return encoded.tobytes()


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
        ("thiago souza", "Thiago_Souza"),
        ("thiago souza silva", "Thiago_Souza_Silva"),
        ("maria_oliveira_santos", "Maria_Oliveira_Santos"),
        ("  ana   souza  ", "Ana_Souza"),
        ("o'connor-smith costa", "O'Connor-Smith_Costa"),
        ("élodie d'ávila", "Élodie_D'Ávila"),
        ("A B C D", "A_B_C_D"),
        ("  maria   das   Neves  de  Souza  e  Silva  ", "Maria_Das_Neves_De_Souza_E_Silva"),
    ],
)
def test_normalize_identity_valid(raw: str, expected: str) -> None:
    assert normalize_identity(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "João", "../João_Silva", "João/Silva", "João..Silva", "João 123", "João@Silva"],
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


def test_ignore_single_face_does_not_resolve_other_faces(tmp_path) -> None:
    root = tmp_path / "all"
    a = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    faces = [_face(a, 0, color=50), _face(a, 1, color=150)]
    job.record_result(a, faces)

    job.ignore_faces([faces[0]])
    entry = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
    assert entry["ignored_faces"] == [0]
    assert entry["status"] == "detected"
    assert job.pending_review_count() == 1

    job.assign_identity("Maria Das Neves De Souza E Silva", [faces[1]])
    assert job.pending_review_count() == 0
    assigned = job.list_assignments()
    assert assigned[0]["face_index"] == 1
    assert assigned[0]["identity"] == "Maria_Das_Neves_De_Souza_E_Silva"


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

    # A verificação de dispatch da UI fica no teste isolado abaixo (sem tkinter).


def test_run_gallery_ui_dispatch_requires_tkinter(monkeypatch, tmp_path) -> None:
    """A verificação da UI fica isolada para não quebrar a coleta sem tkinter."""
    pytest.importorskip("tkinter")
    root = tmp_path / "all"
    _write_image(root / "a.jpg")
    launched: list[GalleryJob] = []
    monkeypatch.setattr("src.gallery_ui.launch_gallery", lambda job: launched.append(job), raising=False)
    payload = run(["gallery", "--input", str(root), "--output", str(tmp_path / "out")])
    assert payload == {"launched_ui": True, "manifest": str(tmp_path / "out" / "gallery_manifest.json")}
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

def test_unassign_and_delete_crop(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=77)
    saved = job.assign_identity("Ana Souza", [face])
    assert len(saved) == 1
    assert saved[0].is_file()
    crop_sha = hashlib.sha256(saved[0].read_bytes()).hexdigest()

    items = job.list_assignments()
    assert len(items) == 1
    assert items[0]["identity"] == "Ana_Souza"
    assert items[0]["crop_exists"] is True

    record = job.unassign(items[0]["index"])
    assert record["unassigned_at"]
    assert record["unassigned_by"] == "operador_local"
    assert record["crop_deleted_at"]
    assert not saved[0].exists()
    assert not saved[0].parent.exists()
    assert crop_sha not in job._manifest.get("sha256_index", {})
    assert job.list_assignments() == []
    assert job.list_assignments(include_unassigned=True)[0]["unassigned_at"]

    saved2 = job.assign_identity("Ana Souza", [_face(source, color=77)])
    assert len(saved2) == 1

    items2 = job.list_assignments()
    rec = job.delete_crop(items2[0]["index"])
    assert rec["crop_deleted_at"]
    assert not saved2[0].exists()
    assert "CROP_DELETED" in job.log_path.read_text(encoding="utf-8")


def test_unassign_with_delete_crop(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    saved = job.assign_identity("Ana Souza", [_face(source, color=55)])
    assert saved[0].is_file()
    items = job.list_assignments()
    record = job.unassign(items[0]["index"], delete_crop=True)
    assert record["crop_deleted_at"]
    assert not saved[0].exists()
    assert "DESASSIGNED+DELETED_CROP" in job.log_path.read_text(encoding="utf-8")


def test_refresh_total_sees_new_images(tmp_path) -> None:
    root = tmp_path / "all"
    _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    job._update_stats(); job.save_manifest()
    assert job.stats()["total"] == 1
    _write_image(root / "b.jpg")
    assert job.refresh_total() == 2
    assert [p.name for p in job.iter_new_images()] == ["a.jpg", "b.jpg"]


def test_reassign_moves_identity_and_keeps_history(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=88)
    saved = job.assign_identity("thiago souza", [face])
    assert saved[0].parent.name == "Thiago_Souza"
    items = job.list_assignments()
    assert len(items) == 1
    crop_sha = hashlib.sha256(saved[0].read_bytes()).hexdigest()

    moved = job.reassign([items[0]["index"]], "bruno lima", [face])
    assert len(moved) == 1
    assert moved[0].parent.name == "Bruno_Lima"
    assert moved[0].is_file()
    assert hashlib.sha256(moved[0].read_bytes()).hexdigest() == crop_sha
    assert job._manifest["sha256_index"][crop_sha] == "Bruno_Lima"
    assert not saved[0].exists()
    assert not saved[0].parent.exists()
    status = job._manifest["status"]["a.jpg"]
    assert status["assigned"] == 1
    assert status["identities"] == ["Bruno_Lima"]

    all_items = job.list_assignments(include_unassigned=True)
    assert len(all_items) == 2
    assert all_items[0]["identity"] == "Thiago_Souza"
    assert all_items[0]["moved_to"] == "Bruno_Lima"
    assert all_items[0]["edited_at"]
    assert all_items[1]["identity"] == "Bruno_Lima"
    assert all_items[1]["edit_of"] == items[0]["index"]
    assert len(job.list_assignments()) == 1
    assert "Bruno_Lima" in job.identities()
    assert job.stats()["assigned"] == 1


def test_reassign_blocks_duplicate_and_name_collision(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face1 = _face(source, color=91)
    face2 = _face(source, color=92)
    job.assign_identity("Ana Souza", [face1])
    job.assign_identity("Bruno Lima", [face2])
    bruno_idx = job.list_assignments()[1]["index"]
    with pytest.raises(ValueError, match="não corresponde ao registro"):
        job.reassign([bruno_idx], "Bruno Lima", [_face(source, face_index=1, color=91)])
    assert len(job.list_assignments()) == 2

    # SHA divergente não pode sobrescrever o índice nem deixar crop antigo órfão.
    with pytest.raises(ValueError, match="não corresponde ao registro"):
        job.reassign([bruno_idx], "Carla Souza", [_face(source, face_index=1, color=91)])
    assert job._manifest["sha256_index"].get(hashlib.sha256(_crop_jpeg(face1)).hexdigest()) == "Ana_Souza"
    assert not (tmp_path / "out" / "Carla_Souza").exists()

    (tmp_path / "out" / "carla_souza").mkdir(parents=True)
    ana_idx = job.list_assignments()[0]["index"]
    with pytest.raises(ValueError, match="Colisão de identidade"):
        job.reassign([ana_idx], "Carla Souza", [face1])
    assert len(job.list_assignments()) == 2


def test_unassign_last_association_returns_image_to_review(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    faces = [_face(source, 0, color=50), _face(source, 1, color=100)]
    job.record_result(source, faces)
    job.ignore_faces([faces[0]])
    assert json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]["ignored_faces"] == [0]
    assert job.pending_review_count() == 1

    job.assign_identity("Ana Souza", [faces[1]])
    assert job.pending_review_count() == 0
    items = job.list_assignments()
    assert len(items) == 1

    record = job.unassign(items[0]["index"])
    assert record["unassigned_at"]
    assert record["unassigned_by"] == "operador_local"

    data = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    entry = data["status"]["a.jpg"]
    assert entry["status"] == "detected"
    assert entry["assigned"] == 0
    assert entry["identities"] == []
    assert "ignored_faces" not in entry
    assert "skip_reason" not in entry
    assert job.pending_review_count() == 1
    assert job.stats()["assigned"] == 0
    assert job.list_assignments() == []
    assert job.list_assignments(include_unassigned=True)[0]["unassigned_at"]
    assert "DESASSIGNED+DELETED_CROP a.jpg <- Ana_Souza" in job.log_path.read_text(encoding="utf-8")
    assert not (tmp_path / "out" / "Ana_Souza").exists()


def test_unassign_one_of_two_associations_keeps_image_pending(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    faces = [_face(source, 0, color=50), _face(source, 1, color=100)]
    job.record_result(source, faces)
    job.assign_identity("Ana Souza", [faces[0]])
    job.assign_identity("Bruno Lima", [faces[1]])

    entry = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
    assert entry["status"] == "assigned"
    assert entry["assigned"] == 2
    assert job.pending_review_count() == 0
    items = job.list_assignments()
    assert len(items) == 2
    first_crop = Path(items[0]["saved_path"])
    assert first_crop.is_file()

    job.unassign(items[0]["index"])
    entry = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
    assert entry["status"] == "detected"
    assert entry["assigned"] == 1
    assert entry["identities"] == ["Bruno_Lima"]
    assert job.pending_review_count() == 1
    assert job.stats()["assigned"] == 1
    assert not first_crop.exists()
    assert not first_crop.parent.exists()
    remaining = job.list_assignments()
    assert len(remaining) == 1
    assert remaining[0]["identity"] == "Bruno_Lima"


def test_remove_identity_blocks_active_crops_and_respects_nonempty_folder(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    saved = job.assign_identity("Ana Souza", [_face(source, color=77)])
    folder = tmp_path / "out" / "Ana_Souza"
    assert saved[0].is_file()

    with pytest.raises(ValueError, match="crop"):
        job.remove_identity("Ana Souza")
    assert "Ana_Souza" in job._manifest["identities"]
    assert folder.is_dir()

    items = job.list_assignments()
    job.unassign(items[0]["index"])
    history_count = len(job.list_assignments(include_unassigned=True))
    job.remove_identity("ana_souza")  # comparação por identity_key
    assert "Ana_Souza" not in job._manifest["identities"]
    assert "Ana_Souza" not in job.identities()
    assert not folder.exists() and not saved[0].exists()
    assert len(job.list_assignments(include_unassigned=True)) == history_count
    assert "IDENTITY_REMOVED Ana_Souza" in job.log_path.read_text(encoding="utf-8")


def test_remove_identity_allows_only_superseded_records(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=88)
    job.assign_identity("Thiago Souza", [face])
    idx = job.list_assignments()[0]["index"]
    job.reassign([idx], "Bruno Lima", [face])

    with pytest.raises(ValueError, match="crop"):
        job.remove_identity("Bruno Lima")

    job.remove_identity("thiago_souza")
    assert "Thiago_Souza" not in job._manifest["identities"]
    assert "Bruno_Lima" in job.identities()
    assert len(job.list_assignments()) == 1


def test_sync_input_files_prunes_status_without_touching_assignments(tmp_path) -> None:
    root = tmp_path / "all"
    a = _write_image(root / "a.jpg")
    b = _write_image(root / "b.jpg")
    c = _write_image(root / "c.jpg")
    job = GalleryJob(root, tmp_path / "out")
    job.record_result(a, [_face(a)])
    job.record_result(b, [])
    job.record_result(c, [_face(c, color=120)])
    job.assign_identity("Ana Souza", [_face(a)])

    assert job.stats()["total"] == 3
    assert job.stats()["processed"] == 3
    assert job.pending_review_count() == 1
    assignments_before = job.list_assignments()
    assert len(assignments_before) == 1

    b.unlink()
    files = job.sync_input_files()
    assert files == [a, c]
    status = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]
    assert set(status) == {"a.jpg", "c.jpg"}
    assert status["a.jpg"]["status"] == "assigned"
    assert "REMOVED_FROM_INPUT b.jpg" in job.log_path.read_text(encoding="utf-8")
    assert job.stats()["total"] == 2
    assert job.stats()["processed"] == 2
    assert job.stats()["no_face"] == 0
    assert job.pending_review_count() == 1
    assert job.list_assignments() == assignments_before

    c.unlink()
    assert [path.name for path in job.sync_input_files()] == ["a.jpg"]
    assert job.pending_review_count() == 0
    assert job.stats()["total"] == 1
    assert job.stats()["processed"] == 1
    assert job.list_assignments() == assignments_before


def _assert_no_residue(job: GalleryJob) -> None:
    """Invariante: disco e manifesto coerentes com os registros ativos."""
    active = job.list_assignments()
    active_paths = {Path(r["saved_path"]).resolve() for r in active if r.get("saved_path")}
    disk_images = {
        p.resolve()
        for p in job.output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    } if job.output_dir.is_dir() else set()
    assert disk_images == active_paths
    for folder in job.output_dir.iterdir():
        if folder.is_dir():
            assert any(folder.iterdir()), f"pasta de identidade vazia: {folder}"
    active_shas = {r["sha256"] for r in active}
    assert set(job._manifest["sha256_index"]) <= active_shas
    for key, entry in job._manifest["status"].items():
        active_for_key = [r for r in active if r["source_path"] == key]
        assert entry["assigned"] == len({int(r["face_index"]) for r in active_for_key})
        assert entry["identities"] == sorted({r["identity"] for r in active_for_key})


class _StubExtractor:
    """Extrator offline mínimo para FaceGallery.enroll (112x112 já alinhado)."""

    name = "stub"

    def embed_aligned(self, images, *, flip=False, batch_size=32):
        import numpy as np

        if isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(images), 1))

    def extract(self, image):
        raise AssertionError("crops gravados devem vir alinhados 112x112")


def _enroll_identities(job: GalleryJob) -> set[str]:
    from src.gallery import FaceGallery

    gallery, _report = FaceGallery.enroll(job.output_dir, _StubExtractor())
    return {r.identity for r in gallery.records}


def test_unassign_default_removes_crop_folder_sha_status_and_enroll(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    job.record_result(source, [_face(source, color=77)])
    saved = job.assign_identity("Ana Souza", [_face(source, color=77)])
    assert _enroll_identities(job) == {"Ana_Souza"}

    record = job.unassign(job.list_assignments()[0]["index"])
    assert record["crop_deleted_at"] and record["crop_deleted_by"] == "operador_local"
    assert record["crop_deleted_reason"]
    assert not saved[0].exists()
    assert not (tmp_path / "out" / "Ana_Souza").exists()
    assert job._manifest["sha256_index"] == {}
    assert job._manifest["status"]["a.jpg"]["assigned"] == 0
    assert job._manifest["status"]["a.jpg"]["identities"] == []
    assert job._manifest["status"]["a.jpg"]["status"] == "detected"
    assert len(job.list_assignments(include_unassigned=True)) == 1  # histórico preservado
    _assert_no_residue(job)
    with pytest.raises(ValueError, match="Nenhuma identidade"):
        _enroll_identities(job)


def test_reassign_removes_old_crop_updates_status_and_enroll(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=88)
    job.record_result(source, [face])
    saved = job.assign_identity("Ana Souza", [face])
    idx = job.list_assignments()[0]["index"]
    moved = job.reassign([idx], "Bruno Costa", [face])
    assert not saved[0].exists()
    assert not saved[0].parent.exists()
    assert job._manifest["status"]["a.jpg"]["assigned"] == 1
    assert job._manifest["status"]["a.jpg"]["identities"] == ["Bruno_Costa"]
    assert _enroll_identities(job) == {"Bruno_Costa"}
    _assert_no_residue(job)

    # SHA divergente é rejeitado sem alterar índice, arquivos nem manifesto.
    other = _face(source, face_index=1, color=99)
    with pytest.raises(ValueError, match="não corresponde ao registro"):
        job.reassign([job.list_assignments()[0]["index"]], "Carla Souza", [other])
    assert job._manifest["sha256_index"] == {hashlib.sha256(_crop_jpeg(face)).hexdigest(): "Bruno_Costa"}
    assert len(job.list_assignments()) == 1
    assert not (tmp_path / "out" / "Carla_Souza").exists()
    _assert_no_residue(job)


def test_remove_identity_cleans_orphan_files(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    saved = job.assign_identity("Ana Souza", [_face(source, color=77)])
    job.unassign(job.list_assignments()[0]["index"])
    folder = saved[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    _write_image(folder / "orfao.jpg")  # resíduo sem registro ativo
    _write_image(folder / "sub" / "outro_orfao.jpg")
    job.remove_identity("Ana Souza")
    assert not folder.exists()
    assert "Ana_Souza" not in job.identities()
    assert job._manifest["sha256_index"] == {}
    _assert_no_residue(job)


def test_output_dir_inside_input_dir_is_ignored(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, root / "galeria")
    saved = job.assign_identity("Ana Souza", [_face(source, color=77)])
    assert saved[0].is_file()
    assert [p.name for p in job.list_input_images()] == ["a.jpg"]
    assert list(job.iter_new_images()) == []  # a.jpg já tem status registrado
    assert job.sync_input_files() == [source]
    assert job.stats()["total"] == 1
    _assert_no_residue(job)


def test_sync_input_files_preserves_state_when_input_unavailable(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    job.record_result(source, [_face(source, color=77)])
    job.assign_identity("Ana Souza", [_face(source, color=77)])
    before = json.loads(job.manifest_path.read_text(encoding="utf-8"))

    root.rename(tmp_path / "all_renamed")
    assert job.sync_input_files() == []
    assert json.loads(job.manifest_path.read_text(encoding="utf-8")) == before
    assert "SYNC_SKIPPED" in job.log_path.read_text(encoding="utf-8")

    (tmp_path / "all").mkdir()
    monkeypatch.setattr(job, "list_input_images", lambda: (_ for _ in ()).throw(OSError("acesso negado")))
    assert job.sync_input_files() == []
    assert json.loads(job.manifest_path.read_text(encoding="utf-8")) == before


def test_delete_crop_cleans_empty_folder_sha_and_status(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=77)
    job.record_result(source, [face])
    job.assign_identity("Ana Souza", [face])
    idx = job.list_assignments()[0]["index"]
    saved = Path(job.list_assignments()[0]["saved_path"])
    job.delete_crop(idx)
    assert not saved.exists()
    assert not saved.parent.exists()
    assert job._manifest["sha256_index"] == {}
    assert job._manifest["status"]["a.jpg"]["assigned"] == 0
    _assert_no_residue(job)


def test_unassign_shared_crop_never_deletes_other_active_file(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=77)
    job.record_result(source, [face])
    job.assign_identity("Ana Souza", [face])
    shared = Path(job.list_assignments()[0]["saved_path"])
    # Segundo registro ativo aponta para o mesmo arquivo físico.
    records = job._manifest["assignments"]
    twin = dict(records[0])
    twin["identity"] = "Bruno Costa"
    twin["saved_path"] = str(shared)
    records.append(twin)
    job.unassign(0)
    assert shared.is_file()
    assert len(job.list_assignments()) == 1


def test_reassign_accepts_manifest_index_different_from_face_index(tmp_path) -> None:
    root = tmp_path / "all"
    first_source = _write_image(root / "a.jpg")
    source = _write_image(root / "b.jpg")
    job = GalleryJob(root, tmp_path / "out")
    first = _face(first_source, face_index=0, color=31)
    face = _face(source, face_index=0, color=47)
    job.record_result(first_source, [first])
    job.record_result(source, [face])
    job.assign_identity("Ana Souza", [first])
    job.assign_identity("Bruno Lima", [face])

    record = next(r for r in job.list_assignments() if r["source_path"] == "b.jpg")
    assert record["index"] == 1 and record["face_index"] == 0
    changed_face = _face(source, face_index=0, color=48)
    moved = job.reassign([record["index"]], "Carla Souza", [changed_face])

    assert len(moved) == 1
    assert {r["identity"] for r in job.list_assignments()} == {"Ana_Souza", "Carla_Souza"}


def test_unassign_and_delete_crop_refuse_paths_outside_output(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    for operation in ("unassign", "delete_crop"):
        job = GalleryJob(root, tmp_path / f"out_{operation}")
        face = _face(source, color=66)
        job.assign_identity("Ana Souza", [face])
        external = tmp_path / f"important_{operation}.jpg"
        external.write_bytes(b"keep this file")
        idx = job.list_assignments()[0]["index"]
        job._manifest["assignments"][idx]["saved_path"] = str(external)

        with pytest.raises(ValueError, match="fora da pasta de saída"):
            getattr(job, operation)(idx)

        assert external.read_bytes() == b"keep this file"
        assert len(job.list_assignments()) == 1
        assert not job.list_assignments()[0].get("unassigned_at")

    job = GalleryJob(root, tmp_path / "out_reassign")
    face = _face(source, color=75)
    job.assign_identity("Ana Souza", [face])
    external = tmp_path / "important_reassign.jpg"
    external.write_bytes(b"keep this file")
    job._manifest["assignments"][0]["saved_path"] = str(external)
    with pytest.raises(ValueError, match="fora da pasta de saída"):
        job.reassign([0], "Bruno Lima", [face])
    assert external.read_bytes() == b"keep this file"
    assert job.list_assignments()[0]["identity"] == "Ana_Souza"


def test_reassign_to_existing_same_sha_does_not_leave_orphan(tmp_path) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, face_index=0, color=99)
    old_path = job.assign_identity("Ana Souza", [face])[0]
    digest = hashlib.sha256(old_path.read_bytes()).hexdigest()

    target_dir = job.output_dir / "Carla_Souza"
    target_dir.mkdir(parents=True)
    target_path = target_dir / "Carla_Souza_0001.jpg"
    target_path.write_bytes(old_path.read_bytes())
    target_record = dict(job._manifest["assignments"][0])
    target_record["identity"] = "Carla_Souza"
    target_record["saved_path"] = str(target_path)
    job._manifest["assignments"].append(target_record)
    job._manifest["sha256_index"][digest] = "Carla_Souza"

    moved = job.reassign([0], "Carla Souza", [face])

    assert moved == []
    assert not old_path.exists()
    assert list(target_dir.glob("*.jpg")) == [target_path]
    _assert_no_residue(job)


def test_reassign_write_failure_rolls_back_entire_batch(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    faces = [_face(source, face_index=0, color=108), _face(source, face_index=1, color=138)]
    old_paths = job.assign_identity("Ana Souza", faces)
    new_dir = job.output_dir / "Bruno_Lima"
    new_paths = [new_dir / f"Bruno_Lima_{index:04d}.jpg" for index in (1, 2)]
    paths = iter(new_paths)
    monkeypatch.setattr(job, "next_available_path", lambda _identity: next(paths))
    original_open = Path.open

    def fail_second_crop(path, *args, **kwargs):
        if path == new_paths[1]:
            raise OSError("disco cheio")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_second_crop)
    with pytest.raises(OSError, match="disco cheio"):
        job.reassign([0, 1], "Bruno Lima", faces)

    assert all(path.is_file() for path in old_paths)
    assert len(job.list_assignments()) == 2
    assert {r["identity"] for r in job.list_assignments()} == {"Ana_Souza"}
    assert not new_dir.exists() or not list(new_dir.iterdir())


def test_reassign_manifest_failure_rolls_back_files_and_state(tmp_path, monkeypatch) -> None:
    root = tmp_path / "all"
    source = _write_image(root / "a.jpg")
    job = GalleryJob(root, tmp_path / "out")
    face = _face(source, color=188)
    old_path = job.assign_identity("Ana Souza", [face])[0]

    def fail_save():
        raise OSError("manifesto indisponível")

    monkeypatch.setattr(job, "save_manifest", fail_save)
    with pytest.raises(OSError, match="manifesto indisponível"):
        job.reassign([0], "Bruno Lima", [face])

    assert old_path.is_file()
    assert len(job.list_assignments()) == 1
    assert job.list_assignments()[0]["identity"] == "Ana_Souza"
    assert not (job.output_dir / "Bruno_Lima").exists()
