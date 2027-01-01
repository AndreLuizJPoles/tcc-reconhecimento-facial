"""Núcleo headless do gerador de galerias faciais (100% offline).

Detecta rostos com YuNet em múltiplas escalas (mesmo helper do AuraFace),
alinha cada detecção na imagem original para 112x112 BGR com o helper
de ``src.embedders.auraface`` e grava uma face por arquivo em
``<output>/<Identidade>/<Identidade>_0001.jpg``, compatível com
``FaceGallery.enroll``.

Nenhum cadastro acontece automaticamente: ``assign_identity`` só deve ser
chamado após confirmação explícita do operador local pela interface. Nenhuma
imagem é sobrescrita; colisões de identidade normalizada ou de recorte
duplicado entre identidades diferentes são bloqueadas.

O progresso fica em ``gallery_manifest.json`` (escrita atômica a cada arquivo),
o que permite retomar uma execução sem reprocessar imagens já vistas.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.embedders.auraface import DEFAULT_YUNET_PATH, _align_face
from src.face_detection import DEFAULT_NMS_IOU, detect_yunet_multiscale
from src.preprocessing import ImageLoadError, load_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MANIFEST_VERSION = 1
LOG_FILENAME = "gallery_builder.log"
DETECTOR_MODEL = "YuNet (face_detection_yunet_2023mar.onnx)"
CONFIRMER = "operador_local"

# Letras (incluindo acentos), hífen e apóstrofo; espaços ou '_' separam tokens.
_TOKEN_RE = re.compile(r"^[^\W\d_]+(?:['-][^\W\d_]+)*$", re.UNICODE)
_STATUS_ORDER = ("detected", "no_face", "error", "ignored", "assigned")


def _unicode_letters(text: str) -> str:
    """Remove marcas diacríticas para comparar nomes e validar letras acentuadas."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def identity_key(name: str) -> str:
    """Chave de comparação de identidade: minúsculas, sem acentos nem separadores."""
    return _unicode_letters(name).casefold().replace("_", "").replace(" ", "").replace("-", "").replace("'", "")


def normalize_identity(name: str) -> str:
    """Valida e normaliza 'nome sobrenome [sobrenome ...]' para Nome_Sobrenome_...

    Aceita 2 ou mais tokens separados por espaço ou '_', sem limite de
    sobrenomes nem de comprimento; cada token com letras (incluindo acentos),
    hífen ou apóstrofo. Todos os tokens vão em TitleCase. Levanta ValueError
    para entradas vazias, com barras, '..', números ou símbolos.
    """
    if not isinstance(name, str):
        raise ValueError("Identidade inválida: informe um texto com Nome e Sobrenome.")

    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Identidade vazia: informe Nome Sobrenome.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Identidade inválida '{name}': barras e '..' não são permitidos.")

    tokens = re.split(r"[\s_]+", cleaned)
    if len(tokens) < 2:
        raise ValueError(
            f"Identidade inválida '{name}': informe ao menos 2 tokens "
            "(Nome Sobrenome), separados por espaço ou '_'."
        )

    normalized: list[str] = []
    for token in tokens:
        folded = _unicode_letters(token)
        if not _TOKEN_RE.match(folded):
            raise ValueError(
                f"Identidade inválida '{name}': o token '{token}' deve conter "
                "apenas letras, hífen ou apóstrofo."
            )
        normalized.append(token.title())

    return "_".join(normalized)


def _sha256_bytes(data: bytes) -> str:
    """Hash SHA-256 de bytes (usado para pesos e recortes)."""
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    """Hash SHA-256 de um arquivo, lido em blocos."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class DetectedFace:
    """Uma face detectada, com bbox na imagem original e recorte alinhado."""

    source_path: Path
    face_index: int
    bbox: tuple[float, float, float, float]
    det_score: float
    aligned: np.ndarray
    # Campos auxiliares para o manifesto/localização na imagem reduzida.
    kps: np.ndarray = field(default_factory=lambda: np.zeros((5, 2), dtype=np.float32))
    scale: float = 1.0

    def to_manifest_entry(self) -> dict[str, Any]:
        """Resumo serializável da detecção (sem o array de pixels)."""
        return {
            "face_index": self.face_index,
            "bbox": [round(float(value), 2) for value in self.bbox],
            "det_score": round(float(self.det_score), 4),
        }


class GalleryJob:
    """Estado de uma sessão de construção de galeria, com manifesto retomável."""

    def __init__(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        detector_path: str | Path = DEFAULT_YUNET_PATH,
        score_threshold: float = 0.8,
        det_size: tuple[int, int] = (640, 640),
        max_side: int = 1280,
        nms_iou: float = DEFAULT_NMS_IOU,
        retry_errors: bool = False,
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.detector_path = Path(detector_path)
        self.score_threshold = float(score_threshold)
        self.det_size = (int(det_size[0]), int(det_size[1]))
        self.max_side = int(max_side)
        self.nms_iou = float(nms_iou)
        self.retry_errors = bool(retry_errors)
        self.log_callback = log_callback

        self.stop_requested = threading.Event()
        self._detector: Any = None
        self._detector_lock = threading.Lock()
        self._manifest_lock = threading.Lock()
        self._weights_sha256: str | None = None
        self._manifest = self.load_manifest()
        if self.detector_path.is_file() and self.weights_sha256:
            self._manifest["weights_sha256"] = self._weights_sha256
            self._manifest["detector_model"] = self.detector_model
            self.save_manifest()
        self._check_identity_collisions()

    @property
    def manifest_path(self) -> Path:
        """Caminho do JSON com o estado da sessão."""
        return self.output_dir / "gallery_manifest.json"

    @property
    def log_path(self) -> Path:
        """Caminho do log textual da sessão."""
        return self.output_dir / LOG_FILENAME

    @property
    def detector_model(self) -> str:
        """Identificação legível do detector usado (somente YuNet local)."""
        return DETECTOR_MODEL

    @property
    def weights_sha256(self) -> str | None:
        """SHA-256 do ONNX local, calculado uma única vez (sem rede)."""
        if self._weights_sha256 is None:
            if self.detector_path.is_file():
                self._weights_sha256 = _sha256_file(self.detector_path)
        return self._weights_sha256

    def _relative_key(self, path: str | Path) -> str:
        """Chave estável de uma imagem de entrada, relativa a input_dir."""
        candidate = Path(path)
        try:
            return candidate.resolve().relative_to(self.input_dir.resolve()).as_posix()
        except ValueError:
            return candidate.as_posix()

    def _empty_manifest(self) -> dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "input_dir": str(self.input_dir),
            "detector": str(self.detector_path),
            "detector_model": self.detector_model,
            "weights_sha256": self.weights_sha256,
            "score_threshold": self.score_threshold,
            "det_size": list(self.det_size),
            "max_side": self.max_side,
            "status": {},
            "identities": [],
            "assignments": [],
            "sha256_index": {},
            "stats": {
                "total": 0,
                "processed": 0,
                "with_face": 0,
                "no_face": 0,
                "errors": 0,
                "assigned": 0,
                "ignored": 0,
            },
        }

    def load_manifest(self) -> dict[str, Any]:
        """Carrega o manifesto do disco, criando um vazio se não existir ou estiver corrompido."""
        base = self._empty_manifest()
        if not self.manifest_path.is_file():
            return base
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._log("Manifesto ilegível; reiniciando estado da sessão.")
            return base
        if not isinstance(data, dict):
            self._log("Manifesto inválido; reiniciando estado da sessão.")
            return base

        base["input_dir"] = data.get("input_dir", base["input_dir"])
        base["detector"] = data.get("detector", base["detector"])
        base["detector_model"] = data.get("detector_model", base["detector_model"])
        base["weights_sha256"] = self.weights_sha256 or data.get("weights_sha256")
        base["score_threshold"] = data.get("score_threshold", base["score_threshold"])
        base["det_size"] = data.get("det_size", base["det_size"])
        base["max_side"] = data.get("max_side", base["max_side"])
        if isinstance(data.get("status"), dict):
            base["status"] = data["status"]
        if isinstance(data.get("identities"), list):
            base["identities"] = [str(item) for item in data["identities"]]
        if isinstance(data.get("assignments"), list):
            base["assignments"] = data["assignments"]
        if isinstance(data.get("sha256_index"), dict):
            base["sha256_index"] = data["sha256_index"]
        if isinstance(data.get("stats"), dict):
            for key in base["stats"]:
                value = data["stats"].get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    base["stats"][key] = value
        return base

    def save_manifest(self) -> Path:
        """Grava o manifesto de forma atômica (temporário + replace)."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.manifest_path
        temp = path.with_name(path.name + ".tmp")
        payload = json.dumps(self._manifest, indent=2, ensure_ascii=False)
        with self._manifest_lock:
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, path)
        return path

    def _log(self, message: str) -> None:
        """Registra uma linha timestampada no log e chama o callback, se houver."""
        line = f"{datetime.now().isoformat(timespec='seconds')} | {message}"
        try:
            with self._manifest_lock:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError:
            pass
        if self.log_callback is not None:
            self.log_callback(line)

    def list_input_images(self) -> list[Path]:
        """Lista imagens de entrada recursivamente, ordenadas, por extensão."""
        if not self.input_dir.is_dir():
            raise ValueError(f"A pasta de entrada não existe: {self.input_dir}")
        return sorted(
            path
            for path in self.input_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def iter_new_images(self) -> Iterator[Path]:
        """Itera imagens pendentes no manifesto (inclui 'error' com retry_errors)."""
        statuses = self._manifest["status"]
        for path in self.list_input_images():
            if self.stop_requested.is_set():
                return
            key = self._relative_key(path)
            entry = statuses.get(key)
            if entry is None:
                yield path
            elif entry.get("status") == "pending":
                yield path
            elif self.retry_errors and entry.get("status") == "error":
                yield path

    def _ensure_detector(self) -> Any:
        """Cria/valida o detector YuNet local uma única vez (lazy, thread-safe)."""
        with self._detector_lock:
            if self._detector is None:
                if not self.detector_path.is_file():
                    raise FileNotFoundError(
                        f"Modelo YuNet não encontrado em '{self.detector_path}'. "
                        "Verifique Models/face_detection_yunet_2023mar.onnx."
                    )
                # Cacheia o hash do ONNX uma única vez para rastreabilidade.
                if self._weights_sha256 is None:
                    self.weights_sha256
                    self._manifest["weights_sha256"] = self._weights_sha256
                    self._manifest["detector_model"] = self.detector_model
                    self.save_manifest()
                self._detector = cv2.FaceDetectorYN.create(
                    str(self.detector_path),
                    "",
                    self.det_size,
                    score_threshold=self.score_threshold,
                )
            return self._detector

    def detect_image(self, path: str | Path) -> list[DetectedFace]:
        """Detecta e alinha rostos de uma imagem nas coordenadas originais."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        source = Path(path)
        image = load_image(source)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        detector = self._ensure_detector()
        small_side = max(int(self.det_size[0]), int(self.det_size[1]))
        with self._detector_lock:
            faces = detect_yunet_multiscale(
                detector,
                image,
                small_side=small_side,
                max_side=self.max_side,
                score_threshold=self.score_threshold,
                nms_iou=self.nms_iou,
            )

        results: list[DetectedFace] = []
        for face_index, face in enumerate(faces):
            try:
                aligned = _align_face(image, face.kps, face.bbox_xyxy)
            except ValueError:
                continue
            results.append(
                DetectedFace(
                    source_path=source,
                    face_index=face_index,
                    bbox=tuple(float(value) for value in face.bbox_xyxy),
                    det_score=face.score,
                    aligned=aligned,
                    kps=face.kps,
                    scale=face.scale,
                )
            )
        return results

    def _update_stats(self) -> None:
        """Atualiza contadores derivados do manifesto."""
        stats = self._manifest["stats"]
        entries = list(self._manifest["status"].values())
        stats["total"] = len(self.list_input_images()) if self.input_dir.is_dir() else len(entries)
        stats["processed"] = sum(1 for item in entries if item.get("status") in _STATUS_ORDER)
        stats["with_face"] = sum(1 for item in entries if item.get("n_faces", 0) > 0)
        stats["no_face"] = sum(1 for item in entries if item.get("status") == "no_face")
        stats["errors"] = sum(1 for item in entries if item.get("status") == "error")
        stats["assigned"] = sum(int(item.get("assigned", 0)) for item in entries)
        stats["ignored"] = sum(1 for item in entries if item.get("status") == "ignored")

    def record_result(
        self,
        path: str | Path,
        faces: Sequence[DetectedFace],
        error: Exception | str | None = None,
    ) -> None:
        """Registra o resultado de uma imagem no manifesto e no log."""
        key = self._relative_key(path)
        if error is not None:
            message = str(error)
            entry = {
                "status": "error",
                "n_faces": 0,
                "source_path": key,
                "skip_reason": message,
                "error": message,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            self._manifest["status"][key] = entry
            self._log(f"ERRO {key}: {message}")
        elif faces:
            entry = {
                "status": "detected",
                "n_faces": len(faces),
                "source_path": key,
                "faces": [face.to_manifest_entry() for face in faces],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            self._manifest["status"][key] = entry
            self._log(f"DETECTED {key}: {len(faces)} rosto(s)")
        else:
            entry = {
                "status": "no_face",
                "n_faces": 0,
                "source_path": key,
                "skip_reason": "nenhum rosto detectado",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            self._manifest["status"][key] = entry
            self._log(f"NO_FACE {key}: nenhum rosto detectado")

        self._update_stats()
        self.save_manifest()

    def identities(self) -> list[str]:
        """União ordenada das subpastas existentes e das identidades do manifesto."""
        found: set[str] = set(self._manifest.get("identities", []))
        if self.output_dir.is_dir():
            for child in self.output_dir.iterdir():
                if child.is_dir():
                    found.add(child.name)
        return sorted(found)

    def _check_identity_collisions(self) -> None:
        """Bloqueia pastas de identidade que colidem ignorando caixa/acentos."""
        seen: dict[str, str] = {}
        for name in self.identities():
            key = identity_key(name)
            if key in seen and seen[key] != name:
                raise ValueError(
                    f"Colisão de identidade: '{seen[key]}' e '{name}' representam "
                    "o mesmo nome (ignorando caixa/acentos). Unifique a pasta "
                    "antes de continuar para não dividir a identidade."
                )
            seen[key] = name

    def _remember_identity(self, identity: str) -> None:
        identities = set(self._manifest.get("identities", []))
        identities.add(identity)
        self._manifest["identities"] = sorted(identities)

    def next_available_path(self, identity: str) -> Path:
        """Próximo caminho livre <output>/<identity>/<identity>_<seq:04d>.jpg."""
        normalized = normalize_identity(identity)
        target_dir = self.output_dir / normalized
        target_dir.mkdir(parents=True, exist_ok=True)
        seq = 1
        while True:
            candidate = target_dir / f"{normalized}_{seq:04d}.jpg"
            if not candidate.exists():
                return candidate
            seq += 1

    def assign_identity(
        self,
        identity: str,
        faces: Sequence[DetectedFace],
    ) -> list[Path]:
        """Salva cada face confirmada sob a identidade, sem sobrescrever nada.

        Chamada reservada para após confirmação humana explícita. Bloqueia:
        - colisão de nome normalizado com identidade já existente;
        - recorte com SHA-256 já vinculado a outra identidade.
        Recortes repetidos na mesma identidade são pulados e logados.
        """
        normalized = normalize_identity(identity)
        if not faces:
            raise ValueError("Nenhuma face selecionada para associar.")

        existing = self.identities()
        current_key = identity_key(normalized)
        for name in existing:
            if name != normalized and identity_key(name) == current_key:
                raise ValueError(
                    f"Colisão de identidade: '{normalized}' conflita com a pasta "
                    f"existente '{name}' (mesmo nome ignorando caixa/acentos). "
                    "Use a identidade já existente para não dividir a pessoa."
                )

        sha_index: dict[str, str] = self._manifest.setdefault("sha256_index", {})
        assignments: list[dict[str, Any]] = self._manifest.setdefault("assignments", [])
        weights_sha = self.weights_sha256
        timestamp = datetime.now().isoformat(timespec="seconds")

        target_dir = self.output_dir / normalized
        target_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for face in faces:
            ok, encoded = cv2.imencode(
                ".jpg", face.aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
            if not ok:
                raise ValueError("Falha ao codificar o recorte em JPEG.")
            crop_sha = _sha256_bytes(encoded.tobytes())
            source_key = self._relative_key(face.source_path)

            owner = sha_index.get(crop_sha)
            if owner is not None and owner != normalized:
                reason = "sha256 duplicado em identidade diferente"
                self._log(
                    f"BLOCKED {source_key} -> {normalized}: {reason} "
                    f"(sha256={crop_sha}, existente={owner})"
                )
                raise ValueError(
                    f"Recorte duplicado (sha256={crop_sha}): já pertence à "
                    f"identidade '{owner}' e não pode ser associado a '{normalized}'."
                )
            if owner == normalized:
                reason = "duplicata na mesma identidade"
                self._log(
                    f"SKIP {source_key} -> {normalized}: {reason} (sha256={crop_sha})"
                )
                assignments.append(
                    self._assignment_record(
                        source_path=source_key,
                        crop_sha256=crop_sha,
                        identity=normalized,
                        face=face,
                        timestamp=timestamp,
                        weights_sha=weights_sha,
                        skip_reason=reason,
                        saved_path=None,
                    )
                )
                continue

            path = self.next_available_path(normalized)
            with path.open("xb") as handle:
                handle.write(encoded.tobytes())
            saved.append(path)
            sha_index[crop_sha] = normalized
            assignments.append(
                self._assignment_record(
                    source_path=source_key,
                    crop_sha256=crop_sha,
                    identity=normalized,
                    face=face,
                    timestamp=timestamp,
                    weights_sha=weights_sha,
                    skip_reason=None,
                    saved_path=path,
                )
            )

        self._remember_identity(normalized)
        self._check_identity_collisions()
        by_source: dict[str, int] = {}
        for face in faces:
            key = self._relative_key(face.source_path)
            by_source[key] = by_source.get(key, 0) + 1
        for key, count in by_source.items():
            entry = self._manifest["status"].setdefault(
                key,
                {"status": "detected", "n_faces": count},
            )
            entry["assigned"] = int(entry.get("assigned", 0)) + count
            entry["identities"] = sorted(set(entry.get("identities", [])) | {normalized})
            n_faces = int(entry.get("n_faces", 0))
            if n_faces > 0 and self._resolved_face_count(entry, key) >= n_faces:
                entry["status"] = "assigned"
                entry.pop("skip_reason", None)
        self._log(
            f"ASSIGNED {normalized}: {len(saved)} face(s) gravada(s) "
            f"de {len(faces)} selecionada(s), confirmado por {CONFIRMER}"
        )
        self._update_stats()
        self.save_manifest()
        return saved

    def reassign(
        self,
        assignment_indices: Sequence[int],
        identity: str,
        faces: Sequence[DetectedFace],
    ) -> list[Path]:
        """Edita associações já confirmadas, movendo-as para outra identidade.

        Preserva o registro anterior no manifesto (marcado como editado) e cria
        um novo registro rastreável com ``edit_of`` apontando para a origem.
        Bloqueia colisão de nome normalizado e SHA-256 duplicado entre
        identidades, da mesma forma que ``assign_identity``.
        """
        normalized = normalize_identity(identity)
        if not assignment_indices or len(assignment_indices) != len(faces):
            raise ValueError("Selecione os registros e os rostos correspondentes para editar.")

        existing = self.identities()
        current_key = identity_key(normalized)
        for name in existing:
            if name != normalized and identity_key(name) == current_key:
                raise ValueError(
                    f"Colisão de identidade: '{normalized}' conflita com a pasta "
                    f"existente '{name}' (mesmo nome ignorando caixa/acentos). "
                    "Use a identidade já existente para não dividir a pessoa."
                )

        assignments: list[dict[str, Any]] = self._manifest.setdefault("assignments", [])
        sha_index: dict[str, str] = self._manifest.setdefault("sha256_index", {})
        weights_sha = self.weights_sha256
        timestamp = datetime.now().isoformat(timespec="seconds")

        planned: list[tuple[int, dict[str, Any], str, bytes, DetectedFace]] = []
        for idx, face in zip(assignment_indices, faces):
            if idx < 0 or idx >= len(assignments):
                raise ValueError("Registro de associação inválido.")
            record = assignments[idx]
            if not isinstance(record, dict) or record.get("unassigned_at"):
                raise ValueError("Registro de associação inválido ou já desatribuído.")
            ok, encoded = cv2.imencode(
                ".jpg", face.aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
            if not ok:
                raise ValueError("Falha ao codificar o recorte em JPEG.")
            crop_sha = _sha256_bytes(encoded.tobytes())
            owner = sha_index.get(crop_sha)
            if owner is not None and owner != normalized and owner != record.get("identity"):
                raise ValueError(
                    f"Recorte duplicado (sha256={crop_sha}): já pertence à "
                    f"identidade '{owner}' e não pode ser associado a '{normalized}'."
                )
            planned.append((idx, record, crop_sha, encoded.tobytes(), face))

        saved: list[Path] = []
        for idx, record, crop_sha, encoded_bytes, face in planned:
            old_identity = str(record.get("identity", ""))
            record["edited_at"] = timestamp
            record["edited_by"] = CONFIRMER
            if old_identity == normalized:
                record["edit_reason"] = "revisado sem troca de identidade"
                continue
            still_used = any(
                other_idx != idx
                and isinstance(other, dict)
                and not other.get("unassigned_at")
                and other.get("identity") == old_identity
                and other.get("sha256") == crop_sha
                for other_idx, other in enumerate(assignments)
            )
            if not still_used and sha_index.get(crop_sha) == old_identity:
                sha_index.pop(crop_sha, None)
            path = self.next_available_path(normalized)
            with path.open("xb") as handle:
                handle.write(encoded_bytes)
            sha_index[crop_sha] = normalized
            record["edit_reason"] = "reatribuído pelo operador local"
            record["moved_to"] = normalized
            record["superseded_at"] = timestamp
            new_record = self._assignment_record(
                source_path=self._relative_key(face.source_path),
                crop_sha256=crop_sha,
                identity=normalized,
                face=face,
                timestamp=timestamp,
                weights_sha=weights_sha,
                skip_reason=None,
                saved_path=path,
            )
            new_record["edit_of"] = idx
            assignments.append(new_record)
            saved.append(path)

        self._remember_identity(normalized)
        self._check_identity_collisions()
        self._update_stats()
        self.save_manifest()
        return saved

    @staticmethod
    def _assignment_record(
        *,
        source_path: str,
        crop_sha256: str,
        identity: str,
        face: DetectedFace,
        timestamp: str,
        weights_sha: str | None,
        skip_reason: str | None,
        saved_path: Path | None,
    ) -> dict[str, Any]:
        """Monta o registro rastreável de uma confirmação ou skip."""
        record: dict[str, Any] = {
            "source_path": source_path,
            "face_index": int(face.face_index),
            "sha256": crop_sha256,
            "identity": identity,
            "timestamp": timestamp,
            "confirmed_by": CONFIRMER,
            "detector_model": DETECTOR_MODEL,
            "weights_sha256": weights_sha,
            "bbox": [round(float(value), 2) for value in face.bbox],
            "det_score": round(float(face.det_score), 4),
            "skip_reason": skip_reason,
        }
        if saved_path is not None:
            record["saved_path"] = str(saved_path)
        return record

    def _assigned_face_indices(self, source_key: str) -> set[int]:
        """Índices de rosto já associados a alguma identidade na imagem de origem."""
        result: set[int] = set()
        for record in self._manifest.get("assignments", []):
            if not isinstance(record, dict) or record.get("unassigned_at") or record.get("superseded_at"):
                continue
            if str(record.get("source_path", "")) == source_key:
                result.add(int(record.get("face_index", -1)))
        return result

    def _resolved_face_count(self, entry: dict[str, Any], source_key: str) -> int:
        """Quantidade de rostos resolvidos (atribuídos ou ignorados) de uma imagem."""
        assigned = self._assigned_face_indices(source_key) or None
        ignored = {
            int(index)
            for index in entry.get("ignored_faces", [])
            if assigned is None or int(index) not in assigned
        }
        count = int(entry.get("assigned", 0)) + len(ignored)
        return min(max(0, count), max(0, int(entry.get("n_faces", count))))

    def ignore_faces(self, faces: Sequence[DetectedFace]) -> None:
        """Marca somente os rostos selecionados como ignorados pelo operador.

        A imagem só recebe status ``ignored`` quando todos os rostos detectados
        foram atribuídos ou ignorados; em imagens com vários rostos, ignorar um
        rosto não resolve os demais.
        """
        if not faces:
            return
        timestamp = datetime.now().isoformat(timespec="seconds")
        by_key: dict[str, set[int]] = {}
        for face in faces:
            by_key.setdefault(self._relative_key(face.source_path), set()).add(int(face.face_index))
        for key, requested in sorted(by_key.items()):
            entry = self._manifest["status"].setdefault(key, {"status": "detected"})
            assigned = self._assigned_face_indices(key)
            ignored = {
                int(index)
                for index in entry.get("ignored_faces", [])
                if int(index) not in assigned
            } | (requested - assigned)
            entry["ignored_faces"] = sorted(ignored)
            entry["timestamp"] = timestamp
            n_faces = int(entry.get("n_faces", 0))
            if n_faces > 0 and self._resolved_face_count(entry, key) >= n_faces:
                if len(ignored) >= n_faces or (requested & assigned):
                    entry["status"] = "ignored"
                    entry["skip_reason"] = "ignorado pelo operador local"
                    self._log(f"IGNORED {key}: todos os rostos resolvidos/ignorados pelo operador local")
                else:
                    entry["status"] = "assigned"
                    entry.pop("skip_reason", None)
                    self._log(f"IGNORED {key}: rosto(s) {sorted(requested - assigned)} ignorado(s); imagem resolvida")
            else:
                entry["status"] = "detected"
                entry.pop("skip_reason", None)
                self._log(f"IGNORED {key}: rosto(s) {sorted(requested - assigned)} ignorado(s) pelo operador local")
        self._update_stats()
        self.save_manifest()

    def list_ignored(self) -> dict[str, list[dict[str, Any]]]:
        """Lista separadamente rostos ignorados e imagens ignoradas pelo operador."""
        faces: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        for source_key, entry in self._manifest.get("status", {}).items():
            if not isinstance(entry, dict):
                continue
            for face_index in entry.get("ignored_faces", []):
                faces.append({
                    "source_path": str(source_key),
                    "face_index": int(face_index),
                    "timestamp": entry.get("timestamp"),
                    "reason": "rosto ignorado pelo operador local",
                })
            # Status ignored com n_faces > 0 representa rostos resolvidos por
            # ignorância; não deve duplicar a mesma ocorrência na lista de imagens.
            if entry.get("status") == "ignored" and int(entry.get("n_faces", 0)) == 0:
                images.append({
                    "source_path": str(source_key),
                    "timestamp": entry.get("timestamp"),
                    "reason": entry.get("skip_reason", "imagem ignorada pelo operador local"),
                })
        faces.sort(key=lambda item: (item["source_path"].casefold(), item["face_index"]))
        images.sort(key=lambda item: item["source_path"].casefold())
        return {"faces": faces, "images": images}

    def restore_ignored_face(self, path: str | Path, face_index: int) -> None:
        """Devolve um rosto ignorado à revisão sem alterar os demais rostos."""
        key = self._relative_key(path)
        entry = self._manifest.get("status", {}).get(key)
        if not isinstance(entry, dict):
            raise ValueError("A imagem não possui estado de detecção no manifesto.")
        ignored = {int(index) for index in entry.get("ignored_faces", [])}
        if int(face_index) not in ignored:
            raise ValueError("Este rosto não está marcado como ignorado.")
        ignored.discard(int(face_index))
        if ignored:
            entry["ignored_faces"] = sorted(ignored)
        else:
            entry.pop("ignored_faces", None)
        entry.pop("skip_reason", None)
        entry["timestamp"] = datetime.now().isoformat(timespec="seconds")
        active = self._assigned_face_indices(key)
        n_faces = int(entry.get("n_faces", 0))
        entry["status"] = "assigned" if n_faces and len(active | ignored) >= n_faces and active else "detected"
        self._log(f"RESTORED_FACE {key} face_index={face_index}: devolvido à revisão")
        self._update_stats()
        self.save_manifest()

    def restore_ignored_image(self, path: str | Path) -> None:
        """Marca uma imagem ignorada para nova detecção pelo worker."""
        key = self._relative_key(path)
        entry = self._manifest.get("status", {}).get(key)
        if not isinstance(entry, dict) or entry.get("status") != "ignored" or int(entry.get("n_faces", 0)) != 0:
            raise ValueError("A imagem não está na lista de imagens ignoradas.")
        entry["status"] = "pending"
        entry.pop("skip_reason", None)
        entry.pop("error", None)
        entry["timestamp"] = datetime.now().isoformat(timespec="seconds")
        self._log(f"RESTORED_IMAGE {key}: devolvida à revisão/detecção")
        self._update_stats()
        self.save_manifest()

    def list_assignments(self, include_unassigned: bool = False) -> list[dict[str, Any]]:
        """Lista registros de associação (para exibir/desagregar na UI)."""
        items = []
        for index, record in enumerate(self._manifest.get("assignments", [])):
            if not isinstance(record, dict):
                continue
            if not include_unassigned and (record.get("unassigned_at") or record.get("superseded_at")):
                continue
            item = dict(record)
            item["index"] = index
            saved = item.get("saved_path")
            item["crop_exists"] = bool(saved) and Path(str(saved)).is_file()
            items.append(item)
        return items

    def unassign(self, assignment_index: int, *, delete_crop: bool = False) -> dict[str, Any]:
        """Remove a associação foto-identidade, mantendo rastreabilidade no manifesto.

        Não apaga o registro: marca como desatribuído. Remove o SHA-256 do índice
        para permitir reatribuição futura do mesmo recorte. Opcionalmente exclui
        o arquivo de crop gravado.
        """
        assignments = self._manifest.setdefault("assignments", [])
        if assignment_index < 0 or assignment_index >= len(assignments):
            raise ValueError("Registro de associação inválido.")
        record = assignments[assignment_index]
        if not isinstance(record, dict):
            raise ValueError("Registro de associação inválido.")
        if record.get("unassigned_at"):
            raise ValueError("Esta associação já foi desagregada.")

        identity = str(record.get("identity", ""))
        crop_sha = str(record.get("sha256", ""))
        source_key = str(record.get("source_path", ""))
        saved_path = record.get("saved_path")
        timestamp = datetime.now().isoformat(timespec="seconds")

        sha_index: dict[str, str] = self._manifest.setdefault("sha256_index", {})
        if crop_sha and sha_index.get(crop_sha) == identity:
            # Só remove se nenhum outro registro ativo da mesma identidade usa este SHA.
            still_used = any(
                i != assignment_index
                and isinstance(other, dict)
                and not other.get("unassigned_at")
                and other.get("sha256") == crop_sha
                and other.get("identity") == identity
                for i, other in enumerate(assignments)
            )
            if not still_used:
                del sha_index[crop_sha]

        crop_deleted = False
        if delete_crop and saved_path:
            path = Path(str(saved_path))
            if path.is_file():
                path.unlink()
                crop_deleted = True

        record["unassigned_at"] = timestamp
        record["unassigned_by"] = CONFIRMER
        record["unassign_reason"] = "desatribuído pelo operador local"
        if crop_deleted:
            record["crop_deleted_at"] = timestamp
            record["crop_deleted_by"] = CONFIRMER

        # Atualiza contagem por imagem de origem e devolve a imagem à revisão
        # como se o vínculo tivesse sido removido totalmente (novo item pendente).
        status_entry = self._manifest.setdefault("status", {}).setdefault(source_key, {"status": "detected"})
        active_for_source = [
            other for other in assignments
            if isinstance(other, dict)
            and not other.get("unassigned_at")
            and not other.get("superseded_at")
            and str(other.get("source_path", "")) == source_key
        ]
        status_entry["assigned"] = len(active_for_source)
        status_entry["identities"] = sorted({str(other.get("identity", "")) for other in active_for_source})
        n_faces = int(status_entry.get("n_faces", 0))
        resolved = self._resolved_face_count(status_entry, source_key)
        if status_entry.get("status") in ("assigned", "ignored") or (n_faces > 0 and resolved < n_faces):
            status_entry["status"] = "detected"
            status_entry.pop("skip_reason", None)
            # Se nenhum rosto ficou atribuído, libera também os ignorados para
            # que todos os crops voltem a estar disponíveis como um novo item.
            if not active_for_source:
                status_entry.pop("ignored_faces", None)
        self._log(
            f"{'DESASSIGNED+DELETED_CROP' if crop_deleted else 'DESASSIGNED'} "
            f"{source_key} <- {identity} (sha256={crop_sha}); imagem devolvida à revisão"
        )
        self._update_stats()
        self.save_manifest()
        return dict(record)

    def remove_identity(self, identity: str) -> None:
        """Remove uma identidade sem crops associados/atribuídos ativos.

        Não apaga pastas com arquivos nem registros históricos do manifesto.
        """
        normalized = normalize_identity(identity)
        active = [
            record for record in self._manifest.get("assignments", [])
            if isinstance(record, dict)
            and not record.get("unassigned_at")
            and not record.get("superseded_at")
            and identity_key(str(record.get("identity", ""))) == identity_key(normalized)
        ]
        if active:
            raise ValueError(
                f"A identidade '{normalized}' ainda possui {len(active)} crop(s) "
                "associado(s)/atribuído(s). Remova os crops antes de excluir a identidade."
            )
        identities = [str(item) for item in self._manifest.get("identities", [])]
        self._manifest["identities"] = [
            item for item in identities if identity_key(item) != identity_key(normalized)
        ]
        folder = self.output_dir / normalized
        if folder.is_dir() and not any(folder.iterdir()):
            try:
                folder.rmdir()
            except OSError:
                pass
        self._log(f"IDENTITY_REMOVED {normalized} (sem crops associados/atribuídos)")
        self._update_stats()
        self.save_manifest()

    def sync_input_files(self) -> list[Path]:
        """Reconcilia o manifesto com os arquivos presentes na pasta de entrada.

        Imagens removidas da pasta saem de ``status`` e dos contadores (sem
        apagar o histórico de ``assignments``), e imagens novas ficam prontas
        para detecção pelo watcher.
        """
        files = self.list_input_images() if self.input_dir.is_dir() else []
        present = {self._relative_key(path) for path in files}
        statuses = self._manifest.setdefault("status", {})
        removed = sorted(key for key in statuses if key not in present)
        for key in removed:
            entry = statuses.pop(key)
            self._log(f"REMOVED_FROM_INPUT {key}: arquivo não está mais na pasta (status={entry.get('status')})")
        self._update_stats()
        self.save_manifest()
        return files

    def delete_crop(self, assignment_index: int) -> dict[str, Any]:
        """Exclui o arquivo de crop de um registro, mantendo rastreabilidade."""
        assignments = self._manifest.setdefault("assignments", [])
        if assignment_index < 0 or assignment_index >= len(assignments):
            raise ValueError("Registro de associação inválido.")
        record = assignments[assignment_index]
        if not isinstance(record, dict):
            raise ValueError("Registro de associação inválido.")
        saved_path = record.get("saved_path")
        if not saved_path:
            raise ValueError("Este registro não possui arquivo de crop.")
        path = Path(str(saved_path))
        if not path.is_file():
            raise ValueError("O arquivo de crop já não existe no disco.")
        path.unlink()
        timestamp = datetime.now().isoformat(timespec="seconds")
        record["crop_deleted_at"] = timestamp
        record["crop_deleted_by"] = CONFIRMER
        record["crop_deleted_reason"] = "excluído pelo operador local"
        self._log(f"CROP_DELETED {record.get('source_path', '')} <- {record.get('identity', '')} ({path.name})")
        self.save_manifest()
        return dict(record)

    def refresh_total(self) -> int:
        """Reconta imagens da pasta (usado pelo watcher para novas imagens)."""
        self._update_stats()
        self.save_manifest()
        return int(self._manifest["stats"].get("total", 0))

    def pending_review_count(self) -> int:
        """Imagens com rostos ainda não atribuídos nem ignorados pelo operador."""
        pending = 0
        for key, entry in self._manifest.get("status", {}).items():
            if not isinstance(entry, dict):
                continue
            if entry.get("status") in ("ignored", "no_face", "error"):
                continue
            n_faces = int(entry.get("n_faces", 0))
            if n_faces > 0 and self._resolved_face_count(entry, str(key)) < n_faces:
                pending += 1
        return pending

    def stats(self) -> dict[str, int]:
        """Resumo numérico do progresso da sessão."""
        return dict(self._manifest["stats"])

    def ignore_image(self, path: str | Path) -> None:
        """Marca como ignorada uma imagem sem rostos detectados (ou com erro)."""
        key = self._relative_key(path)
        entry = self._manifest["status"].setdefault(key, {"n_faces": 0})
        entry["status"] = "ignored"
        entry["skip_reason"] = "ignorado pelo operador local"
        entry["timestamp"] = datetime.now().isoformat(timespec="seconds")
        self._log(f"IGNORED {key}: imagem sem rosto ignorada pelo operador local")
        self._update_stats()
        self.save_manifest()
