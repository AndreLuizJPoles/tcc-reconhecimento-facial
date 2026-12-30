"""Núcleo headless do gerador de galerias faciais (100% offline).

Detecta rostos com YuNet, alinha cada detecção para 112x112 BGR com o helper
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
    """Valida e normaliza 'Nome Sobrenome [Sobrenome]' para Nome_Sobrenome[_Sobrenome].

    Aceita 2 ou 3 tokens separados por espaço ou '_', cada token com letras
    (incluindo acentos), hífen ou apóstrofo. Levanta ValueError para entradas
    vazias, com barras, '..', números, símbolos ou tokens demais.
    """
    if not isinstance(name, str):
        raise ValueError("Identidade inválida: informe um texto com Nome e Sobrenome.")

    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Identidade vazia: informe Nome Sobrenome [Sobrenome].")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Identidade inválida '{name}': barras e '..' não são permitidos.")

    tokens = re.split(r"[\s_]+", cleaned)
    if len(tokens) not in (2, 3):
        raise ValueError(
            f"Identidade inválida '{name}': informe 2 ou 3 tokens "
            "(Nome Sobrenome [Sobrenome]), separados por espaço ou '_'."
        )

    normalized: list[str] = []
    for token in tokens:
        folded = _unicode_letters(token)
        if not _TOKEN_RE.match(folded):
            raise ValueError(
                f"Identidade inválida '{name}': o token '{token}' deve conter "
                "apenas letras, hífen ou apóstrofo."
            )
        normalized.append(token)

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
        retry_errors: bool = False,
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.detector_path = Path(detector_path)
        self.score_threshold = float(score_threshold)
        self.det_size = (int(det_size[0]), int(det_size[1]))
        self.max_side = int(max_side)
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
        """Detecta e alinha rostos de uma imagem, reescalando bbox/landmarks."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        source = Path(path)
        image = load_image(source)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        height, width = image.shape[:2]
        scale = 1.0
        if self.max_side > 0 and max(height, width) > self.max_side:
            scale = self.max_side / float(max(height, width))
            resized = cv2.resize(
                image,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = image

        detector = self._ensure_detector()
        det_h, det_w = resized.shape[:2]
        with self._detector_lock:
            detector.setInputSize((det_w, det_h))
            _, faces = detector.detect(resized)

        if faces is None or len(faces) == 0:
            return []

        results: list[DetectedFace] = []
        inv_scale = 1.0 / scale
        for face_index, face in enumerate(faces):
            face = np.asarray(face, dtype=np.float32).ravel()
            if face.size < 15:
                continue
            x, y, w, h = (float(value) for value in face[:4])
            bbox = np.array(
                [x * inv_scale, y * inv_scale, (x + w) * inv_scale, (y + h) * inv_scale],
                dtype=np.float32,
            )
            kps = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2) * inv_scale
            score = float(face[-1])
            try:
                aligned = _align_face(
                    resized,
                    kps * scale,
                    np.array([x, y, x + w, y + h], dtype=np.float32),
                )
            except ValueError:
                continue
            results.append(
                DetectedFace(
                    source_path=source,
                    face_index=face_index,
                    bbox=tuple(float(value) for value in bbox),
                    det_score=score,
                    aligned=aligned,
                    kps=kps,
                    scale=scale,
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
        self._log(
            f"ASSIGNED {normalized}: {len(saved)} face(s) gravada(s) "
            f"de {len(faces)} selecionada(s), confirmado por {CONFIRMER}"
        )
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

    def ignore_faces(self, faces: Sequence[DetectedFace]) -> None:
        """Marca as imagens de origem como ignoradas no manifesto."""
        if not faces:
            return
        timestamp = datetime.now().isoformat(timespec="seconds")
        keys = sorted({self._relative_key(face.source_path) for face in faces})
        for key in keys:
            entry = self._manifest["status"].setdefault(key, {"status": "detected"})
            entry["status"] = "ignored"
            entry["skip_reason"] = "ignorado pelo operador local"
            entry["timestamp"] = timestamp
            self._log(f"IGNORED {key}: ignorado pelo operador local")
        self._update_stats()
        self.save_manifest()

    def stats(self) -> dict[str, int]:
        """Resumo numérico do progresso da sessão."""
        return dict(self._manifest["stats"])
