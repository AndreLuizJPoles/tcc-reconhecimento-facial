"""Prepara datasets de identidade locais (sem download) para avaliação 1:N.

Layouts aceitos:
- ``generic``: ``<raw>/<identidade>/*.{jpg,jpeg,png,bmp,webp}``.
- ``vggface2``: igual ao genérico, preferindo ``<raw>/test`` e depois
  ``<raw>/train`` quando ``--raw-dir`` aponta para a raiz do dataset.
- ``celeba``: ``<raw>/img_align_celeba`` (ou ``img_celeba``) + anotação
  ``<raw>/Anno/identity_CelebA.txt`` (ou ``<raw>/identity_CelebA.txt``).
- ``celeba_hq``: ``<raw>/CelebA-HQ-img`` + ``<raw>/CelebA-HQ-identity.txt``.
- ``facescrub``: ``<raw>/actors`` + ``actors_users_normal_bbox.txt`` e/ou
  ``<raw>/actresses`` + ``actresses_users_normal_bbox.txt``, linhas
  ``<nome> <id> <url> <x> <y> <w> <h>``; ids viram ``actor_<id>``/``actress_<id>``.

Nos layouts planos, cada linha da anotação é ``<arquivo> <id>`` (ou o formato
próprio do parser do dataset) e as imagens são normalizadas para
``<root>/raw/<id>/<arquivo>`` com hardlink e fallback para cópia (sem symlink no
Windows). Nada é baixado pela rede.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import unquote

from src.data.lfw import (
    DEFAULT_MIN_IMAGES,
    DEFAULT_SEED,
    IMAGE_SUFFIXES,
    build_splits,
    materialize_gallery_query,
    scan_identity_folders,
)

@dataclass
class IdentityDatasetPrepareReport:
    root: str
    dataset: str
    n_identities_raw: int
    n_train_identities: int
    n_val_identities: int
    n_test_gallery_identities: int
    n_test_open_set_identities: int
    n_identities_ignored: int
    n_gallery_images: int
    n_query_images: int
    splits_path: str
    ignored_annotation_lines: int = 0

    @property
    def n_ignored_annotation_lines(self) -> int:
        return self.ignored_annotation_lines

    @property
    def n_identities_scarce(self) -> int:
        """Identidades fora dos splits (escassas além do limite open-set)."""
        return self.n_identities_ignored


# Aliases de conveniência para importadores.
IdentityDatasetReport = IdentityDatasetPrepareReport
DatasetPrepareReport = IdentityDatasetPrepareReport


def _first_existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _unsafe_path_token(token: str) -> bool:
    """Rejeita absolutos, ``..`` e caminhos de unidade antes de resolver."""
    candidate = Path(token)
    if candidate.is_absolute() or candidate.drive:
        return True
    return any(part == ".." for part in candidate.parts)


def _safe_identity(value: str) -> bool:
    if not value or value in (".", ".."):
        return False
    if any(separator in value for separator in ("/", "\\", ":")):
        return False
    return True


def parse_filename_id_line(line: str) -> tuple[str, str] | None:
    """Parser padrão de anotação: ``<arquivo> <id>`` (ignora colunas extras)."""
    parts = line.split()
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


AnnotationLineParser = Callable[[str], tuple[str | tuple[str, ...], str] | None]
DatasetScan = Callable[[Path, Path], tuple[dict[str, list[Path]], int]]


@dataclass(frozen=True)
class IdentityDatasetAdapter:
    """Como localizar/(normalizar) um dataset de identidade local.

    - Layout pasta-por-identidade: ``scan`` lê ``raw_dir`` e devolve
      ``(identidades, linhas_ignoradas)``.
    - Layout plano com anotação: ``image_candidates`` e
      ``annotation_candidates`` são relativos a ``raw_dir``; ``parse_line``
      converte uma linha em ``(arquivo, identidade)`` ou ``None``.
    """

    name: str
    image_candidates: tuple[str, ...] = ()
    annotation_candidates: tuple[str, ...] = ()
    parse_line: AnnotationLineParser = parse_filename_id_line
    scan: DatasetScan | None = None


def _normalize_flat_layout(
    raw_dir: Path,
    target_raw: Path,
    *,
    dataset: str,
    image_candidates: tuple[str, ...],
    annotation_candidates: tuple[str, ...],
    parse_line: AnnotationLineParser = parse_filename_id_line,
    require_identities: bool = True,
) -> tuple[dict[str, list[Path]], int]:
    """Converte layout plano com anotação em ``target_raw/<id>/<arquivo>``.

    Devolve ``(identidades, linhas_ignoradas)``. Linhas malformadas, caminhos
    fora de ``raw_dir``, extensões não-imagem e arquivos ausentes são ignorados.
    ``require_identities=False`` permite compor vários layouts e falhar apenas
    se o conjunto completo ficar vazio.
    """
    image_dir = _first_existing_path([raw_dir / name for name in image_candidates])
    if image_dir is None or not image_dir.is_dir():
        expected = ", ".join(str(raw_dir / name) for name in image_candidates)
        raise ValueError(
            f"Pasta de imagens do {dataset} não encontrada em {raw_dir}. "
            f"Esperado um destes caminhos: {expected}."
        )
    annotation = _first_existing_path(
        [raw_dir / name for name in annotation_candidates]
    )
    if annotation is None or not annotation.is_file():
        expected = ", ".join(str(raw_dir / name) for name in annotation_candidates)
        raise ValueError(
            f"Arquivo de anotação do {dataset} não encontrado em {raw_dir}. "
            f"Esperado um destes caminhos: {expected}."
        )

    target_raw.mkdir(parents=True, exist_ok=True)
    image_root = image_dir.resolve()
    identities: dict[str, list[Path]] = {}
    seen: set[tuple[str, str]] = set()
    ignored = 0
    lines = annotation.read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed = parse_line(stripped)
        if parsed is None:
            ignored += 1
            continue
        raw_tokens, identity = parsed
        if not _safe_identity(identity):
            ignored += 1
            continue
        tokens = (raw_tokens,) if isinstance(raw_tokens, str) else tuple(raw_tokens)
        source: Path | None = None
        for token in tokens:
            candidate = Path(token)
            if (
                _unsafe_path_token(token)
                or candidate.suffix.lower() not in IMAGE_SUFFIXES
            ):
                continue
            unresolved = image_root / candidate
            if unresolved.is_symlink() or not unresolved.is_file():
                continue
            resolved = unresolved.resolve()
            try:
                resolved.relative_to(image_root)
            except ValueError:
                continue
            source = resolved
            break
        if source is None:
            ignored += 1
            continue
        filename = source.name
        key = (identity, filename)
        if key in seen:
            ignored += 1
            continue
        destination = target_raw / identity / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        identities.setdefault(identity, []).append(destination)
        seen.add(key)

    if not identities and require_identities:
        raise ValueError(
            f"Nenhuma imagem válida do {dataset} em {raw_dir} ({annotation}); "
            f"{ignored} linha(s) ignorada(s)."
        )
    return identities, ignored


def _scan_vggface2(
    raw_dir: Path, target_raw: Path | None = None
) -> tuple[dict[str, list[Path]], int]:
    """VGGFace2: usa ``<raw>/test`` por padrão quando existir, depois train/raw."""
    candidates = [raw_dir / "test", raw_dir / "train", raw_dir]
    errors: list[str] = []
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        try:
            return scan_identity_folders(candidate), 0
        except ValueError as error:
            errors.append(f"{candidate}: {error}")
    detail = "; ".join(errors) if errors else f"{raw_dir} não contém test/, train/ ou identidades"
    raise ValueError(
        "Nenhuma identidade VGGFace2 com imagens encontrada. " + detail
    )


def _scan_generic(
    raw_dir: Path, target_raw: Path | None = None
) -> tuple[dict[str, list[Path]], int]:
    return scan_identity_folders(raw_dir), 0


_FACESCRUB_LAYOUTS = (
    ("actors", "actors_users_normal_bbox.txt", "actor_"),
    ("actresses", "actresses_users_normal_bbox.txt", "actress_"),
)


def parse_facescrub_line(
    line: str, *, identity_prefix: str = ""
) -> tuple[str | tuple[str, ...], str] | None:
    """Parser do FaceScrub nas duas convenções conhecidas de anotação.

    1. TSV oficial (6 colunas): ``nome\\timage_id\\tface_id\\turl\\t
    bbox(x1,y1,x2,y2)\\tsha256``. A identidade é ``<prefixo><nome_com_underscores>``.
    Os candidatos de arquivo são o basename (URL-decoded) da URL e
    ``<nome>_<image_id><ext>`` para qualquer ``IMAGE_SUFFIXES``, procurados na
    pasta plana, em ``<nome_com_underscores>/`` (layout oficial), na pasta da
    identidade e sob ``faces/``.
    2. Espaços: ``nome id url x y w h`` com id ``nm...``. A identidade é
    ``<prefixo><id>`` e o arquivo é o basename (URL-decoded) da URL, procurado
    também nas subpastas por pessoa/identidade e em ``faces/``.

    A URL nunca é usada como caminho: apenas seu basename, depois validado por
    ``_unsafe_path_token``/``_safe_identity`` e ``relative_to(image_root)`` em
    ``_normalize_flat_layout``. Suposição documentada: imagens podem estar
    soltas na pasta, em subpasta por pessoa ou sob ``faces/``, com nome vindo
    da URL ou ``<nome>_<image_id>.<ext>``. Linhas malformadas retornam ``None``.
    """
    if "\t" in line:
        columns = line.split("\t")
        if len(columns) != 6:
            return None
        name, image_id, face_id, url, bbox, sha256 = (
            column.strip() for column in columns
        )
        if (
            not name
            or not re.fullmatch(r"\d+", image_id)
            or not re.fullmatch(r"\d+", face_id)
            or not url
            or not re.fullmatch(
                r"\(\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\)", bbox
            )
            or not sha256
        ):
            return None
        name_us = "_".join(name.split())
        if not name_us:
            return None
        identity = f"{identity_prefix}{name_us}"
        url_name = _url_basename(url)
        candidates: list[str] = []

        def add(token: str) -> None:
            if token and token not in candidates:
                candidates.append(token)

        add(url_name)
        for extension in sorted(IMAGE_SUFFIXES):
            base = f"{name_us}_{image_id}{extension}"
            add(base)
            for folder in (
                name_us,
                identity,
                f"faces/{name_us}",
                f"faces/{identity}",
            ):
                add(f"{folder}/{base}")
        for folder in (name_us, identity, f"faces/{name_us}", f"faces/{identity}"):
            add(f"{folder}/{url_name}")
        add(f"faces/{url_name}")
        return tuple(candidates), identity

    tokens = line.split()
    if len(tokens) < 7:
        return None
    raw_id = tokens[-6]
    url = tokens[-5]
    bbox = tokens[-4:]
    if not re.fullmatch(r"nm\d+", raw_id):
        return None
    try:
        for value in bbox:
            int(value)
    except ValueError:
        return None
    url_name = _url_basename(url)
    if not url_name:
        return None
    name_us = "_".join(" ".join(tokens[:-6]).split())
    identity = f"{identity_prefix}{raw_id}"
    candidates = []
    for token in (
        url_name,
        f"{name_us}/{url_name}" if name_us else "",
        f"{identity}/{url_name}",
        f"faces/{name_us}/{url_name}" if name_us else "",
        f"faces/{identity}/{url_name}",
        f"faces/{url_name}",
    ):
        if token and token not in candidates:
            candidates.append(token)
    return tuple(candidates), identity


def _url_basename(url: str) -> str:
    path = url.split("?", 1)[0].split("#", 1)[0].replace("\\", "/")
    return unquote(path.rstrip("/").rsplit("/", 1)[-1])


def _scan_facescrub(
    raw_dir: Path, target_raw: Path
) -> tuple[dict[str, list[Path]], int]:
    """Normaliza actors/actresses juntos para ``target_raw/<prefixo><id>/``.

    Recomenda-se ``--min-images`` baixo (~106k imagens ao todo, muitas
    identidades escassas) para não descartar a maioria das identidades.
    Cada par (pasta, anotação) presente é processado com o parser próprio;
    se só ``actors`` ou só ``actresses`` existir, ele basta. Linhas malformadas,
    caminhos inseguros, extensões não-imagem e arquivos ausentes são ignorados
    e somados em ``ignored_annotation_lines``.
    """
    identities: dict[str, list[Path]] = {}
    ignored_total = 0
    found = False
    for image_dir_name, annotation_name, prefix in _FACESCRUB_LAYOUTS:
        image_dir = raw_dir / image_dir_name
        annotation = raw_dir / annotation_name
        if not image_dir.is_dir() and not annotation.is_file():
            continue
        found = True
        part, ignored = _normalize_flat_layout(
            raw_dir,
            target_raw,
            dataset="facescrub",
            image_candidates=(image_dir_name,),
            annotation_candidates=(annotation_name,),
            parse_line=partial(parse_facescrub_line, identity_prefix=prefix),
            require_identities=False,
        )
        ignored_total += ignored
        for identity, paths in part.items():
            bucket = identities.setdefault(identity, [])
            for path in paths:
                if path not in bucket:
                    bucket.append(path)

    if not found:
        expected_dirs = ", ".join(
            str(raw_dir / dirname) for dirname, _, _ in _FACESCRUB_LAYOUTS
        )
        expected_annotations = ", ".join(
            str(raw_dir / annotation) for _, annotation, _ in _FACESCRUB_LAYOUTS
        )
        raise ValueError(
            f"Pasta de imagens do facescrub não encontrada em {raw_dir}. "
            f"Esperado um destes caminhos: {expected_dirs}. "
            f"Anotações esperadas: {expected_annotations}."
        )
    if not identities:
        annotations = ", ".join(
            annotation for _, annotation, _ in _FACESCRUB_LAYOUTS
        )
        raise ValueError(
            f"Nenhuma imagem válida do facescrub em {raw_dir} ({annotations}); "
            f"{ignored_total} linha(s) ignorada(s)."
        )
    return identities, ignored_total


def _flat_adapter(
    name: str,
    *,
    image_candidates: tuple[str, ...],
    annotation_candidates: tuple[str, ...],
    parse_line: AnnotationLineParser = parse_filename_id_line,
) -> IdentityDatasetAdapter:
    return IdentityDatasetAdapter(
        name=name,
        image_candidates=image_candidates,
        annotation_candidates=annotation_candidates,
        parse_line=parse_line,
    )


# Registro de adaptadores por dataset. Para suportar um novo layout, registre
# aqui um adaptador com candidatos de imagens/anotação e parser (layout plano)
# ou uma função de scan (pasta-por-identidade); o núcleo não muda.
IDENTITY_DATASET_ADAPTERS: dict[str, IdentityDatasetAdapter] = {
    "celeba": _flat_adapter(
        "celeba",
        image_candidates=("img_align_celeba", "img_celeba"),
        annotation_candidates=(
            "Anno/identity_CelebA.txt",
            "identity_CelebA.txt",
        ),
    ),
    "celeba_hq": _flat_adapter(
        "celeba_hq",
        image_candidates=("CelebA-HQ-img",),
        annotation_candidates=("CelebA-HQ-identity.txt",),
    ),
    "vggface2": IdentityDatasetAdapter(name="vggface2", scan=_scan_vggface2),
    "generic": IdentityDatasetAdapter(name="generic", scan=_scan_generic),
    "lfw": IdentityDatasetAdapter(name="lfw", scan=_scan_generic),
    "facescrub": IdentityDatasetAdapter(
        name="facescrub",
        image_candidates=tuple(dirname for dirname, _, _ in _FACESCRUB_LAYOUTS),
        annotation_candidates=tuple(
            annotation for _, annotation, _ in _FACESCRUB_LAYOUTS
        ),
        parse_line=partial(parse_facescrub_line, identity_prefix="actor_"),
        scan=_scan_facescrub,
    ),
}
SUPPORTED_DATASETS = tuple(IDENTITY_DATASET_ADAPTERS)


def _collect_identities(
    raw_dir: Path,
    target_raw: Path,
    dataset: str,
) -> tuple[dict[str, list[Path]], int]:
    adapter = IDENTITY_DATASET_ADAPTERS.get(dataset)
    if adapter is None:
        raise ValueError(
            f"Dataset desconhecido: {dataset!r}. "
            f"Suportados: {', '.join(SUPPORTED_DATASETS)}."
        )
    if adapter.scan is not None:
        return adapter.scan(raw_dir, target_raw)
    return _normalize_flat_layout(
        raw_dir,
        target_raw,
        dataset=dataset,
        image_candidates=adapter.image_candidates,
        annotation_candidates=adapter.annotation_candidates,
        parse_line=adapter.parse_line,
    )


def prepare_identity_dataset(
    root: str | Path,
    *,
    dataset: str,
    raw_dir: str | Path,
    min_images: int = DEFAULT_MIN_IMAGES,
    seed: int = DEFAULT_SEED,
    materialize: bool = True,
) -> IdentityDatasetPrepareReport:
    """Gera splits por identidade a partir de um dataset local, sem download."""
    name = str(dataset).strip().lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Dataset desconhecido: {dataset!r}. "
            f"Suportados: {', '.join(SUPPORTED_DATASETS)}."
        )

    root_path = Path(root)
    raw_path = Path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise ValueError(f"Pasta raw não existe ou não é diretório: {raw_path}")

    root_path.mkdir(parents=True, exist_ok=True)
    target_raw = root_path / "raw"
    identities, ignored = _collect_identities(raw_path, target_raw, name)
    splits = build_splits(
        identities,
        root=root_path,
        min_images=min_images,
        seed=seed,
        dataset=name,
    )
    splits_path = root_path / "splits.json"
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    if materialize:
        materialize_gallery_query(splits, root_path, split_name="test")

    n_train = len(splits["train_adapter"]["identities"])
    n_val = len(splits["val"]["identities"])
    n_test_gallery = len(splits["test"]["identities_in_gallery"])
    n_test_open_set = len(splits["test"]["identities_open_set"])
    n_ignored = max(0, len(identities) - (n_train + n_val + n_test_gallery + n_test_open_set))

    return IdentityDatasetPrepareReport(
        root=str(root_path),
        dataset=name,
        n_identities_raw=len(identities),
        n_train_identities=n_train,
        n_val_identities=n_val,
        n_test_gallery_identities=n_test_gallery,
        n_test_open_set_identities=n_test_open_set,
        n_identities_ignored=n_ignored,
        n_gallery_images=len(splits["test"]["gallery"]),
        n_query_images=len(splits["test"]["queries"]),
        splits_path=str(splits_path),
        ignored_annotation_lines=ignored,
    )
