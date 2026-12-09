"""Benchmarks 1:1 pré-alinhados do InsightFace (pickle ``.bin``).

Cada arquivo é um pickle ``(bins, issame_list)``: ``bins`` são JPEG/PNG das
faces já alinhadas em 112x112 (par a par) e ``issame_list`` diz se o par é
a mesma pessoa. É o protocolo usado em LFW, CFP-FP, AgeDB-30, CALFW e CPLFW
no Dataset Zoo do InsightFace. Os pacotes grandes (faces_emore /
MS1M-RetinaFace) trazem esses ``.bin`` junto do ``train.rec``; este módulo
não baixa o treino.

O loader devolve imagens **BGR uint8** (``cv2.imdecode``). O reconhecimento
do buffalo_l espera BGR e faz ``swapRB`` sozinho.

O LFW guarda cada JPEG como ``bytes``. CFP-FP, AgeDB-30, CALFW e CPLFW
guardam o mesmo JPEG como ``ndarray`` uint8 de shape ``(N, 1)`` ou ``(N,)``.
Os dois formatos passam por ``cv2.imdecode`` quando os bytes começam com
assinatura JPEG ou PNG.
"""

from __future__ import annotations

import hashlib
import pickle
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

DEFAULT_VERIFICATION_DIR = Path("data/verification")
ALIGNED_IMAGE_SIZE = (112, 112)
DOWNLOAD_TIMEOUT_SECONDS = 120
MIN_REMOTE_BIN_BYTES = 1_000_000
DATASET_ZOO_URL = (
    "https://github.com/deepinsight/insightface/blob/master/recognition/_datasets_/README.md"
)
# Espelho comunitário só dos .bin de validação (mesmo pickle do InsightFace).
# O zoo oficial não publica os .bin separados do train.rec.
HUGGINGFACE_VAL_URL = (
    "https://huggingface.co/datasets/Icar/val_sets/resolve/main/{filename}?download=true"
)


@dataclass(frozen=True)
class VerificationBenchmarkInfo:
    name: str
    filename: str
    n_pairs: int
    description: str


VERIFICATION_BENCHMARKS: dict[str, VerificationBenchmarkInfo] = {
    "lfw": VerificationBenchmarkInfo(
        name="lfw",
        filename="lfw.bin",
        n_pairs=6000,
        description="LFW, 6000 pares",
    ),
    "cfp_fp": VerificationBenchmarkInfo(
        name="cfp_fp",
        filename="cfp_fp.bin",
        n_pairs=7000,
        description="CFP-FP (frontal-profile), 7000 pares",
    ),
    "agedb_30": VerificationBenchmarkInfo(
        name="agedb_30",
        filename="agedb_30.bin",
        n_pairs=6000,
        description="AgeDB-30, 6000 pares",
    ),
    "calfw": VerificationBenchmarkInfo(
        name="calfw",
        filename="calfw.bin",
        n_pairs=6000,
        description="CALFW (cross-age LFW), 6000 pares",
    ),
    "cplfw": VerificationBenchmarkInfo(
        name="cplfw",
        filename="cplfw.bin",
        n_pairs=6000,
        description="CPLFW (cross-pose LFW), 6000 pares",
    ),
}

_ALIASES = {
    "agedb": "agedb_30",
    "agedb30": "agedb_30",
    "age_db_30": "agedb_30",
    "cfp": "cfp_fp",
    "cfp-fp": "cfp_fp",
    "cfpfp": "cfp_fp",
}


@dataclass
class AlignedPairDataset:
    """Faces já alinhadas (BGR uint8 NHWC) e rótulos de par."""

    name: str
    images: np.ndarray
    issame: np.ndarray
    source_path: str

    @property
    def n_pairs(self) -> int:
        return int(self.issame.shape[0])

    @property
    def n_images(self) -> int:
        return int(self.images.shape[0])


def format_dataset_sources() -> str:
    """Onde conseguir os ``.bin`` oficiais (não entram no Git)."""
    return """\
Fontes dos .bin de verificação (lfw, cfp_fp, agedb_30, calfw, cplfw)
=====================================================================
Os arquivos não são um download à parte no site do LFW. Eles vêm dentro
dos pacotes de treino do Dataset Zoo do InsightFace:

  {zoo}

MS1M-ArcFace (pasta faces_emore) — contém lfw.bin, cfp_fp.bin,
agedb_30.bin, calfw.bin, cplfw.bin (e também cfp_ff.bin, vgg2_fp.bin):
  Google Drive: https://drive.google.com/file/d/1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR/view?usp=sharing
  Baidu:        https://pan.baidu.com/s/1S6LJZGdqcZRle1vlcMzHOQ

MS1M-RetinaFace — mesmo tipo de validação (lfw.bin, cfp_fp.bin,
agedb_30.bin, cfp_ff.bin; calfw/cplfw estão no pacote faces_emore):
  Google Drive: https://drive.google.com/file/d/1JgmzL9OLTqDAZE86pBgETtSQL4USKTFy/view?usp=sharing
  Baidu:        https://pan.baidu.com/s/1RBnaW88PC6cKqtYwgfVX8Q  (código 8eb3)

O train.rec desses pacotes é grande. Extraia só os .bin, ou aponte
--archive para o zip/tar (ou para a pasta já extraída). O script copia
apenas os .bin pedidos.

Atalho: --source huggingface baixa só os .bin de validação do espelho
comunitário https://huggingface.co/datasets/Icar/val_sets (mesmo formato
pickle). Não é o zoo oficial; confira a acurácia no LFW (~99.8% no
buffalo_l com --flip) se usar esse espelho.

Uso acadêmico. Não versione data/verification/.
""".format(zoo=DATASET_ZOO_URL)


def resolve_benchmark_names(names: Iterable[str] | None) -> list[str]:
    """Nomes canônicos. ``None`` ou vazio devolve os cinco benchmarks."""
    if names is None:
        return list(VERIFICATION_BENCHMARKS)
    resolved: list[str] = []
    for raw in names:
        key = raw.strip().lower().replace("-", "_")
        key = _ALIASES.get(key, key)
        if key not in VERIFICATION_BENCHMARKS:
            known = ", ".join(VERIFICATION_BENCHMARKS)
            raise ValueError(f"Benchmark desconhecido: {raw!r}. Opções: {known}.")
        if key not in resolved:
            resolved.append(key)
    if not resolved:
        raise ValueError("Nenhum benchmark informado.")
    return resolved


def benchmark_path(root: str | Path, name: str) -> Path:
    info = VERIFICATION_BENCHMARKS[resolve_benchmark_names([name])[0]]
    return Path(root) / info.filename


def _as_encoded_bytes(item: object) -> bytes | None:
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    if isinstance(item, str):
        return item.encode("latin1")
    if isinstance(item, np.ndarray) and item.dtype == np.uint8 and item.size >= 4:
        # Alguns .bin (CFP-FP, AgeDB-30, CALFW, CPLFW) guardam o JPEG como
        # ndarray uint8 (N, 1) ou (N,), e não como bytes.
        raw = np.ascontiguousarray(item).tobytes()
        if raw[:3] == b"\xff\xd8\xff" or raw[:8] == b"\x89PNG\r\n\x1a\n":
            return raw
    return None


def _looks_like_labels(obj: object) -> bool:
    if isinstance(obj, (bytes, bytearray, memoryview, str)):
        return False
    try:
        array = np.asarray(obj)
    except (ValueError, TypeError):
        return False
    if array.ndim != 1 or array.size == 0 or array.dtype == object:
        return False
    if array.dtype == bool:
        return True
    if np.issubdtype(array.dtype, np.number):
        unique = np.unique(array)
        return unique.size <= 2 and set(np.asarray(unique).tolist()).issubset({0, 1, 0.0, 1.0})
    return False


def _as_issame(obj: object) -> np.ndarray:
    if not _looks_like_labels(obj):
        raise ValueError("issame_list inválida (esperado vetor booleano ou 0/1).")
    labels = np.asarray(obj).reshape(-1)
    if labels.dtype != bool:
        labels = labels.astype(np.int64).astype(bool)
    return labels


def _read_pickle_pair(path: Path) -> tuple[object, object]:
    if not path.is_file():
        raise ValueError(f"Benchmark .bin inexistente: {path}")
    with path.open("rb") as handle:
        try:
            payload = pickle.load(handle)
        except UnicodeDecodeError:
            handle.seek(0)
            payload = pickle.load(handle, encoding="bytes")
        except ModuleNotFoundError as error:
            raise ValueError(
                f"Não foi possível ler {path.name}: o pickle depende de {error.name}. "
                "Use os .bin de validação do InsightFace (JPEG + issame_list), "
                "como os que vêm em faces_emore."
            ) from error
    if not isinstance(payload, (tuple, list)) or len(payload) != 2:
        raise ValueError(
            f"{path.name} não é um pickle (bins, issame_list) do InsightFace."
        )
    first, second = payload
    if _looks_like_labels(first) and not _looks_like_labels(second):
        return second, first
    return first, second


def _ndarray_to_bgr(image: np.ndarray) -> np.ndarray:
    """ndarray do MXNet (RGB, HWC ou CHW) -> BGR uint8 HWC."""
    array = image
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 2:
        gray = array.astype(np.uint8) if array.dtype == np.uint8 else np.clip(array, 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"Shape de imagem inesperado no .bin: {image.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    else:
        array = np.ascontiguousarray(array)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def _decode_stored_image(item: object) -> np.ndarray:
    raw = _as_encoded_bytes(item)
    if raw is not None:
        buffer = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Falha ao decodificar JPEG/PNG dentro do .bin.")
        return image
    if isinstance(item, np.ndarray):
        return _ndarray_to_bgr(item)
    raise ValueError(f"Item de imagem não suportado no .bin: {type(item).__name__}.")


def _fit_aligned(image: np.ndarray, size: tuple[int, int] = ALIGNED_IMAGE_SIZE) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[1] != size[0] or image.shape[0] != size[1]:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image)


def inspect_aligned_bin(path: str | Path) -> dict[str, int]:
    """Conta imagens e pares sem decodificar os JPEG."""
    bins, issame = _read_pickle_pair(Path(path))
    try:
        n_images = len(bins)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"Lista de imagens ilegível em {path}.") from error
    n_pairs = int(_as_issame(issame).shape[0])
    if n_images != 2 * n_pairs:
        raise ValueError(
            f"{Path(path).name}: {n_images} imagens para {n_pairs} pares "
            "(esperado 2 imagens por par)."
        )
    return {"n_images": n_images, "n_pairs": n_pairs}


def load_aligned_bin(path: str | Path, name: str | None = None) -> AlignedPairDataset:
    """Carrega um ``.bin`` InsightFace para BGR uint8 ``(2P, 112, 112, 3)``."""
    source = Path(path)
    bins, issame_raw = _read_pickle_pair(source)
    issame = _as_issame(issame_raw)
    try:
        stored = list(bins)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"Lista de imagens ilegível em {source}.") from error
    if len(stored) != 2 * int(issame.shape[0]):
        raise ValueError(
            f"{source.name}: {len(stored)} imagens para {issame.shape[0]} pares "
            "(esperado 2 imagens por par)."
        )
    decoded = [_fit_aligned(_decode_stored_image(item)) for item in stored]
    images = np.stack(decoded, axis=0)
    dataset_name = name or source.stem
    return AlignedPairDataset(
        name=dataset_name,
        images=images,
        issame=issame,
        source_path=str(source),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "tcc-reconhecimento-facial/1.0"},
    )
    try:
        from tqdm import tqdm

        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else None
            with temporary.open("wb") as handle, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=destination.name,
            ) as bar:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
                    bar.update(len(chunk))
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(destination)


def _assert_remote_bin(path: Path) -> None:
    size = path.stat().st_size
    if size < MIN_REMOTE_BIN_BYTES:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"{path.name} baixado está pequeno demais ({size} bytes); "
            "a resposta não parece um .bin do InsightFace."
        )
    with path.open("rb") as handle:
        head = handle.read(32).lstrip()
    if head.startswith((b"<", b"{")):
        path.unlink(missing_ok=True)
        raise ValueError(
            f"{path.name} não é um pickle .bin (a URL devolveu HTML ou JSON)."
        )


def _copy_member(source, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        shutil.copyfileobj(source, handle)


def _extract_bins_from_archive(
    archive_path: Path,
    dest: Path,
    filenames: set[str],
) -> dict[str, Path]:
    """Copia só os .bin pedidos. Não extrai train.rec."""
    dest.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}

    if archive_path.is_dir():
        for path in archive_path.rglob("*"):
            if path.is_file() and path.name in filenames and path.name not in found:
                target = dest / path.name
                if path.resolve() != target.resolve():
                    shutil.copy2(path, target)
                found[path.name] = target
        return found

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                if name in filenames and name not in found:
                    target = dest / name
                    with archive.open(info) as source:
                        _copy_member(source, target)
                    found[name] = target
        return found

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name in filenames and name not in found:
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    target = dest / name
                    with extracted:
                        _copy_member(extracted, target)
                    found[name] = target
        return found

    raise ValueError(
        f"Não sei ler {archive_path}. Use um .zip, .tar ou a pasta do faces_emore."
    )


def prepare_verification_bins(
    benchmarks: Iterable[str] | None = None,
    output_dir: str | Path = DEFAULT_VERIFICATION_DIR,
    *,
    source: str = "huggingface",
    archive: str | Path | None = None,
    force: bool = False,
    url_template: str | None = None,
) -> dict:
    """Garante os ``.bin`` em ``output_dir``.

    ``source``:
      - ``huggingface``: baixa o espelho dos .bin (padrão).
      - ``archive``: extrai de um zip/tar/pasta (faces_emore ou ms1m-retinaface).
      - ``local``: só confere o que já está na pasta.

    ``--archive`` força ``source=archive``. Arquivos já presentes são mantidos,
    a menos que ``force=True``.
    """
    names = resolve_benchmark_names(benchmarks)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    chosen = "archive" if archive is not None else source
    if chosen not in {"huggingface", "archive", "local"}:
        raise ValueError(
            f"Fonte desconhecida: {source!r}. Use huggingface, archive ou local."
        )
    if chosen == "archive" and archive is None:
        raise ValueError("source=archive exige --archive (zip, tar ou pasta).")

    filenames = {VERIFICATION_BENCHMARKS[name].filename: name for name in names}
    extracted: dict[str, Path] = {}
    if chosen == "archive":
        archive_path = Path(archive)  # type: ignore[arg-type]
        if not archive_path.exists():
            raise ValueError(f"Arquivo inexistente: {archive_path}")
        needed = {
            filename
            for filename in filenames
            if force or not (destination / filename).is_file()
        }
        if needed:
            extracted = _extract_bins_from_archive(archive_path, destination, needed)
        missing = needed - set(extracted)
        if missing:
            raise ValueError(
                "O arquivo não contém: "
                + ", ".join(sorted(missing))
                + ". faces_emore traz lfw.bin, cfp_fp.bin, agedb_30.bin, "
                "calfw.bin e cplfw.bin."
            )

    template = url_template or HUGGINGFACE_VAL_URL
    files: list[dict] = []
    for filename, name in filenames.items():
        target = destination / filename
        downloaded = filename in extracted
        if force and chosen == "huggingface":
            target.unlink(missing_ok=True)
            downloaded = False

        if not target.is_file():
            if chosen == "huggingface":
                url = template.format(filename=filename)
                print(f"Baixando {filename} de {url}")
                try:
                    _download_file(url, target)
                except (urllib.error.URLError, TimeoutError, OSError) as error:
                    raise ValueError(
                        f"Falha ao baixar {filename}: {error}. "
                        "Baixe o pacote no Dataset Zoo do InsightFace e use "
                        "--archive, ou copie o .bin para "
                        f"{destination}."
                    ) from error
                _assert_remote_bin(target)
                downloaded = True
            elif chosen == "archive":
                raise ValueError(
                    f"{filename} não está em {archive}. "
                    "faces_emore traz lfw.bin, cfp_fp.bin, agedb_30.bin, "
                    "calfw.bin e cplfw.bin."
                )
            else:
                raise ValueError(
                    f"{filename} não está em {destination}. "
                    "Rode o prepare com --source huggingface ou --archive."
                )

        info = inspect_aligned_bin(target)
        expected = VERIFICATION_BENCHMARKS[name].n_pairs
        files.append(
            {
                "name": name,
                "path": str(target),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
                "n_pairs": info["n_pairs"],
                "n_images": info["n_images"],
                "expected_pairs": expected,
                "downloaded": downloaded,
            }
        )
        if info["n_pairs"] != expected:
            print(
                f"Aviso: {filename} tem {info['n_pairs']} pares "
                f"(o protocolo padrão tem {expected})."
            )
        else:
            print(f"{filename}: {info['n_pairs']} pares em {target}")

    return {
        "output_dir": str(destination),
        "source": chosen,
        "files": files,
    }


if __name__ == "__main__":
    import sys

    from src.main import main

    sys.argv = ["src.data.verification", "prepare-verification", *sys.argv[1:]]
    main()
