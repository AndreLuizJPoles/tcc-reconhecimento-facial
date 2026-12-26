"""Testes sintéticos do prepare-dataset (sem download, sem modelos)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.identity_datasets import (
    SUPPORTED_DATASETS,
    prepare_identity_dataset,
)
from src.data.lfw import (
    build_splits,
    load_splits,
    scan_identity_folders,
    scan_lfw_identities,
)
from src.main import parse_args, run

# JPEG mínimo válido (SOI + EOI); a preparação não decodifica pixels.
FAKE_JPG = b"\xff\xd8\xff\xd9"


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(FAKE_JPG)


def _make_flat(
    raw: Path,
    *,
    image_dir_name: str,
    annotation_rel: str,
    ids: list[str],
    images_per_id: int,
    scarce: int = 0,
) -> list[tuple[str, str]]:
    image_dir = raw / image_dir_name
    image_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    counter = 0
    for identity in ids:
        for _ in range(images_per_id):
            counter += 1
            filename = f"{counter:06d}.jpg"
            _write_image(image_dir / filename)
            lines.append(f"{filename} {identity}")
    for index in range(scarce):
        counter += 1
        filename = f"{counter:06d}.jpg"
        _write_image(image_dir / filename)
        lines.append(f"{filename} scarce{index:02d}")
    annotation = raw / annotation_rel
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [(identity, f"{i:06d}.jpg") for i, identity in enumerate(ids, start=1)]


def _make_source(
    raw: Path,
    dataset: str,
    *,
    n_ids: int = 4,
    per_id: int = 3,
    scarce: int = 0,
) -> None:
    ids = [f"id{index:02d}" for index in range(n_ids)]
    if dataset in ("generic", "lfw"):
        for identity in ids:
            for photo in range(per_id):
                _write_image(raw / identity / f"{identity}_{photo}.jpg")
        for index in range(scarce):
            _write_image(raw / f"scarce{index:02d}" / "unica.jpg")
    elif dataset == "vggface2":
        # Raiz do VGGFace2 com train/ e test/: deve preferir test/.
        for identity in [f"n{index:06d}" for index in range(n_ids, n_ids + 3)]:
            for photo in range(per_id):
                _write_image(raw / "train" / identity / f"{identity}_{photo}.jpg")
        for index in range(1, n_ids + 1):
            identity = f"n{index:06d}"
            for photo in range(per_id):
                _write_image(
                    raw / "test" / identity / f"{index:04d}_{photo:02d}.jpg"
                )
        for index in range(scarce):
            _write_image(
                raw / "test" / f"n9{index:05d}" / f"0001_{index:02d}.jpg"
            )
    elif dataset == "celeba":
        _make_flat(
            raw,
            image_dir_name="img_align_celeba",
            annotation_rel="Anno/identity_CelebA.txt",
            ids=["2880", "2881", "2882", "2883"][:n_ids],
            images_per_id=per_id,
            scarce=scarce,
        )
    elif dataset == "celeba_hq":
        _make_flat(
            raw,
            image_dir_name="CelebA-HQ-img",
            annotation_rel="CelebA-HQ-identity.txt",
            ids=[f"hq{index}" for index in range(n_ids)],
            images_per_id=per_id,
            scarce=scarce,
        )
    elif dataset == "facescrub":
        actors_dir = raw / "actors"
        actresses_dir = raw / "actresses"
        actors_lines: list[str] = []
        actresses_lines: list[str] = []
        for index in range(n_ids + scarce):
            photos = per_id if index < n_ids else 1
            if index % 2 == 0:
                # Convenção TSV oficial, imagem em subpasta por pessoa e URL
                # com basename diferente para exercitar <nome>_<image_id>.
                name = f"Actor Example {index}"
                name_us = "_".join(name.split())
                for photo in range(photos):
                    image_id = f"{index * 10 + photo:04d}"
                    _write_image(
                        actors_dir / name_us / f"{name_us}_{image_id}.jpg"
                    )
                    actors_lines.append(
                        f"{name}\t{image_id}\t{photo + 1}\t"
                        f"http://example.invalid/facescrub/remote_{image_id}.jpg"
                        f"\t(10, 20, 100, 120)\t{'a' * 64}"
                    )
            else:
                # Convenção legada por espaços, imagem solta na pasta.
                name = f"Actress Example {index}"
                name_us = "_".join(name.split())
                raw_id = f"nm{index:07d}"
                for photo in range(photos):
                    filename = f"{name_us}_{index:04d}_{photo}.jpg"
                    _write_image(actresses_dir / filename)
                    actresses_lines.append(
                        f"{name} {raw_id} "
                        f"http://example.invalid/facescrub/{filename} "
                        f"10 20 100 120"
                    )
        (raw / "actors_users_normal_bbox.txt").write_text(
            "\n".join(actors_lines) + "\n", encoding="utf-8"
        )
        (raw / "actresses_users_normal_bbox.txt").write_text(
            "\n".join(actresses_lines) + "\n", encoding="utf-8"
        )
    else:  # pragma: no cover - protege a parametrização
        raise AssertionError(dataset)


def _split_identity_sets(splits: dict) -> dict[str, set[str]]:
    return {
        "train": set(splits["train_adapter"]["identities"]),
        "val": set(splits["val"]["identities"]),
        "test": set(splits["test"]["identities_in_gallery"]),
        "open_set": set(splits["test"]["identities_open_set"]),
    }


def _stable_splits(splits: dict) -> dict:
    """Visão determinística dos splits, sem caminhos absolutos."""

    def item_key(item: dict) -> tuple:
        return (
            item["identity"],
            Path(item["path"]).name,
            bool(item.get("in_gallery", False)),
        )

    return {
        "dataset": splits["dataset"],
        "seed": splits["seed"],
        "min_images": splits["min_images"],
        "train": (
            splits["train_adapter"]["identities"],
            [item_key(item) for item in splits["train_adapter"]["images"]],
        ),
        "val": (
            splits["val"]["identities"],
            [item_key(item) for item in splits["val"]["gallery"]],
            [item_key(item) for item in splits["val"]["queries"]],
        ),
        "test": (
            splits["test"]["identities_in_gallery"],
            splits["test"]["identities_open_set"],
            [item_key(item) for item in splits["test"]["gallery"]],
            [item_key(item) for item in splits["test"]["queries"]],
        ),
    }


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_prepare_identity_dataset_layouts_and_no_identity_leak(
    tmp_path: Path, dataset: str
) -> None:
    raw = tmp_path / "raw com espaco" / dataset
    root = tmp_path / "root com espaco" / dataset
    _make_source(raw, dataset, scarce=2)

    report = prepare_identity_dataset(
        root,
        dataset=dataset,
        raw_dir=raw,
        min_images=3,
        seed=7,
        materialize=True,
    )

    splits_path = root / "splits.json"
    assert Path(report.splits_path) == splits_path
    assert splits_path.exists()
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    assert splits["dataset"] == dataset
    assert splits["seed"] == 7
    assert splits["min_images"] == 3
    assert report.dataset == dataset
    # 4 identidades elegíveis (3 fotos) + 2 escassas (1 foto) para open-set.
    assert report.n_identities_raw == 6
    assert report.n_identities_ignored == 1
    assert report.n_identities_scarce == 1
    assert (
        report.n_train_identities
        + report.n_val_identities
        + report.n_test_gallery_identities
        + report.n_test_open_set_identities
        + report.n_identities_ignored
        == report.n_identities_raw
    )

    # Contrato do splits.json inalterado.
    assert set(splits) == {"dataset", "seed", "min_images", "train_adapter", "val", "test"}
    assert set(splits["train_adapter"]) == {"identities", "images"}
    assert set(splits["val"]) == {"identities", "gallery", "queries"}
    assert set(splits["test"]) == {
        "identities_in_gallery",
        "identities_open_set",
        "gallery",
        "queries",
    }
    for split_name in ("val", "test"):
        for item in splits[split_name]["gallery"]:
            assert {"identity", "path", "absolute_path"} <= set(item)
            assert Path(item["absolute_path"]).is_file()
        for item in splits[split_name]["queries"]:
            assert {"identity", "path", "absolute_path", "in_gallery"} <= set(item)
            assert Path(item["absolute_path"]).is_file()
    for item in splits["train_adapter"]["images"]:
        assert set(item) == {"identity", "path", "absolute_path"}
        assert Path(item["absolute_path"]).is_file()

    # Sem leak de identidade entre train, val, test (galeria) e open-set.
    id_sets = _split_identity_sets(splits)
    names = list(id_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            assert id_sets[left].isdisjoint(id_sets[right]), (left, right)
    assert id_sets["train"] and id_sets["val"] and id_sets["test"]
    assert id_sets["open_set"]
    gallery_ids = {item["identity"] for item in splits["test"]["gallery"]}
    assert gallery_ids == id_sets["test"]
    assert id_sets["open_set"].isdisjoint(gallery_ids)
    for item in splits["test"]["queries"]:
        if item["in_gallery"]:
            assert item["identity"] in gallery_ids
            assert item["identity"] not in id_sets["open_set"]
        else:
            assert item["identity"] in id_sets["open_set"]
            assert item["identity"] not in gallery_ids
    assert any(item["in_gallery"] for item in splits["test"]["queries"])

    # Galeria e queries de teste não repetem imagens.
    gallery_paths = [item["absolute_path"] for item in splits["test"]["gallery"]]
    query_paths = [item["absolute_path"] for item in splits["test"]["queries"]]
    assert len(gallery_paths) == len(set(gallery_paths))
    assert len(query_paths) == len(set(query_paths))
    assert set(gallery_paths).isdisjoint(query_paths)

    # Mesmo seed => mesmos splits e mesmas imagens (determinismo).
    other_root = tmp_path / "outro root" / dataset
    other = prepare_identity_dataset(
        other_root,
        dataset=dataset,
        raw_dir=raw,
        min_images=3,
        seed=7,
        materialize=True,
    )
    other_splits = json.loads(
        Path(other.splits_path).read_text(encoding="utf-8")
    )
    assert _stable_splits(splits) == _stable_splits(other_splits)
    assert other.n_identities_ignored == report.n_identities_ignored

    # Layout normalizado sem symlink: planos vão para <root>/raw/<id>/<arquivo>;
    # pasta-por-id aponta para o raw local informado.
    if dataset in ("celeba", "celeba_hq", "facescrub"):
        raw_out = root / "raw"
        assert raw_out.is_dir()
        for identity in (
            _split_identity_sets(splits)["train"]
            | id_sets["val"]
            | id_sets["test"]
        ):
            files = list((raw_out / identity).iterdir())
            assert files and all(path.is_file() for path in files)
        for split_name in ("val", "test"):
            for item in splits[split_name]["gallery"]:
                assert Path(item["absolute_path"]).resolve().is_relative_to(
                    raw_out.resolve()
                )
    else:
        for item in splits["train_adapter"]["images"]:
            assert Path(item["absolute_path"]).resolve().is_relative_to(raw.resolve())
        for split_name in ("val", "test"):
            for item in splits[split_name]["gallery"]:
                assert Path(item["absolute_path"]).resolve().is_relative_to(
                    raw.resolve()
                )
    assert not any(path.is_symlink() for path in root.rglob("*"))
    for split_name in ("val", "test"):
        for item in splits[split_name]["gallery"]:
            assert Path(item["absolute_path"]).is_absolute()

    # Materialização e leitura posterior por evaluate/train-adapter.
    assert (root / "gallery").is_dir()
    assert (root / "query").is_dir()
    assert report.n_gallery_images == len(gallery_paths)
    assert report.n_query_images == len(query_paths)
    assert load_splits(report.splits_path) == splits
    # evaluate/train-adapter aceitam o splits.json sem adaptação.
    assert parse_args(
        ["evaluate", "--splits", report.splits_path]
    ).splits == report.splits_path
    assert parse_args(
        ["train-adapter", "--splits", report.splits_path]
    ).splits == report.splits_path


def test_prepare_dataset_cli_with_spaces_and_default_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "meu raw" / "generico"
    _make_source(raw, "generic")
    root = tmp_path / "saida com espaco" / "dataset"
    payload = run(
        [
            "prepare-dataset",
            "--dataset",
            "generic",
            "--raw-dir",
            str(raw),
            "--root",
            str(root),
            "--min-images",
            "3",
            "--seed",
            "11",
        ]
    )
    assert payload["dataset"] == "generic"
    assert payload["n_train_identities"] >= 1
    assert payload["ignored_annotation_lines"] == 0
    assert Path(payload["splits_path"]) == root / "splits.json"
    assert (root / "gallery").is_dir() and (root / "query").is_dir()

    # Sem --root: default data/<dataset> relativo ao cwd.
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    payload_default = run(
        [
            "prepare-dataset",
            "--dataset",
            "generic",
            "--raw-dir",
            str(raw),
            "--min-images",
            "3",
        ]
    )
    assert Path(payload_default["root"]) == Path("data") / "generic"
    assert (tmp_path / "work" / "data" / "generic" / "splits.json").exists()
    splits = json.loads(
        (tmp_path / "work" / "data" / "generic" / "splits.json").read_text(
            encoding="utf-8"
        )
    )
    assert splits["dataset"] == "generic"


def test_celeba_fallback_flat_names(tmp_path: Path) -> None:
    raw = tmp_path / "celeba"
    _make_flat(
        raw,
        image_dir_name="img_celeba",
        annotation_rel="identity_CelebA.txt",
        ids=["10", "11", "12", "13"],
        images_per_id=3,
    )
    root = tmp_path / "out"
    report = prepare_identity_dataset(
        root, dataset="celeba", raw_dir=raw, min_images=3, seed=1
    )
    assert report.n_identities_raw == 4
    assert (root / "raw" / "10" / "000001.jpg").is_file()


def test_flat_annotation_ignores_malformed_and_unsafe_lines(tmp_path: Path) -> None:
    raw = tmp_path / "celeba"
    image_dir = raw / "img_align_celeba"
    annotation = raw / "Anno" / "identity_CelebA.txt"
    annotation.parent.mkdir(parents=True)
    good_lines: list[str] = []
    counter = 0
    for identity in ("1", "2", "3"):
        for _ in range(2):
            counter += 1
            name = f"{counter:06d}.jpg"
            _write_image(image_dir / name)
            good_lines.append(f"{name} {identity}")
    bad_lines = [
        "",
        "# comentario",
        "linhasemid",
        "../fora.jpg 1",
        "..\\fora.jpg 1",
        "C:/absoluto.jpg 1",
        "nao_imagem.png.txt 1",
        "naoexiste.jpg 1",
        "000001.jpg ../fuga",
        "000001.jpg 1",  # duplicada
    ]
    annotation.write_text("\n".join(good_lines + bad_lines) + "\n", encoding="utf-8")

    root = tmp_path / "out"
    report = prepare_identity_dataset(
        root, dataset="celeba", raw_dir=raw, min_images=2, seed=2
    )
    # Ignoradas: as 8 não vazias/comentário malformadas ou duplicadas.
    assert report.ignored_annotation_lines == 8
    assert report.n_identities_raw == 3
    assert not (root / "raw" / "fuga").exists()
    assert not (root.parent / "fora.jpg").exists()


def test_flat_annotation_zero_valid_raises(tmp_path: Path) -> None:
    raw = tmp_path / "celeba_hq"
    (raw / "CelebA-HQ-img").mkdir(parents=True)
    (raw / "CelebA-HQ-identity.txt").write_text(
        "so_um_campo\n../escapa.jpg 1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Nenhuma imagem válida"):
        prepare_identity_dataset(
            tmp_path / "out", dataset="celeba_hq", raw_dir=raw, min_images=1
        )


def test_missing_raw_and_missing_annotation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="não existe"):
        prepare_identity_dataset(
            tmp_path / "out",
            dataset="generic",
            raw_dir=tmp_path / "nao_existe",
        )

    raw = tmp_path / "celeba"
    (raw / "img_align_celeba").mkdir(parents=True)
    with pytest.raises(ValueError, match="anotação"):
        prepare_identity_dataset(
            tmp_path / "out", dataset="celeba", raw_dir=raw, min_images=1
        )

    with pytest.raises(ValueError, match="desconhecido"):
        prepare_identity_dataset(
            tmp_path / "out",
            dataset="outro",
            raw_dir=raw,
        )


def test_min_images_too_high_raises_actionable(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_source(raw, "generic", n_ids=4, per_id=2)
    with pytest.raises(ValueError, match="Poucas identidades"):
        prepare_identity_dataset(
            tmp_path / "out",
            dataset="generic",
            raw_dir=raw,
            min_images=99,
            materialize=False,
        )


def test_generic_scan_ignores_empty_loose_and_symlinks(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_source(raw, "generic", n_ids=3, per_id=2)
    (raw / "pasta_vazia").mkdir()
    (raw / "solto.jpg").write_bytes(FAKE_JPG)
    outside = tmp_path / "fora.jpg"
    outside.write_bytes(FAKE_JPG)
    symlink_dir = raw / "link_id"
    try:
        symlink_dir.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        symlink_dir = None  # Windows sem privilégio: cenário opcional

    report = prepare_identity_dataset(
        tmp_path / "out",
        dataset="generic",
        raw_dir=raw,
        min_images=2,
        seed=3,
    )
    assert report.n_identities_raw == 3
    assert not (tmp_path / "out" / "raw" / "pasta_vazia").exists()
    assert not (tmp_path / "out" / "raw" / "link_id").exists()


def test_build_splits_dataset_field_and_scan_alias(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_source(raw, "generic", n_ids=4, per_id=2)
    identities = scan_identity_folders(raw)
    assert identities == scan_lfw_identities(raw)
    splits_lfw = build_splits(identities, root=tmp_path, min_images=2, seed=0)
    splits_custom = build_splits(
        identities, root=tmp_path, min_images=2, seed=0, dataset="meu_dataset"
    )
    assert splits_lfw["dataset"] == "lfw"
    assert splits_custom["dataset"] == "meu_dataset"


def _tsv_line(
    name: str,
    image_id: str,
    face_id: str = "1",
    url: str = "http://example.invalid/remote.jpg",
    bbox: str = "(10, 20, 100, 120)",
    sha256: str = "a" * 64,
) -> str:
    return f"{name}\t{image_id}\t{face_id}\t{url}\t{bbox}\t{sha256}"


def test_facescrub_tsv_subfolders_prefixes_and_fallback(tmp_path: Path) -> None:
    raw = tmp_path / "facescrub"
    # Ator 1: imagem na subpasta da pessoa; 1ª linha só casa pelo basename da
    # URL, 2ª só casa pelo fallback <nome>_<image_id> (URL remota diferente).
    _write_image(raw / "actors" / "Jane_Doe" / "Jane_Doe_photo.jpg")
    _write_image(raw / "actors" / "Jane_Doe" / "Jane_Doe_0002.png")
    # Ator 2: um arquivo direto na pasta e outro sob faces/<pessoa>/.
    _write_image(raw / "actors" / "John_Smith_0004.webp")
    _write_image(raw / "actors" / "faces" / "John_Smith" / "John_Smith_0003.jpg")
    # Atriz: prefixo actress_ e subpastas por pessoa/faces.
    _write_image(
        raw / "actresses" / "faces" / "Mary_Major" / "Mary_Major_0005.jpg"
    )
    _write_image(raw / "actresses" / "Mary_Major" / "Mary_Major_0006.jpeg")

    actors_lines = [
        _tsv_line(
            "Jane Doe",
            "0001",
            url="http://example.invalid/facescrub/Jane_Doe_photo.jpg",
        ),
        _tsv_line(
            "Jane Doe",
            "0002",
            face_id="2",
            url="http://example.invalid/facescrub/remote_0002.jpg",
        ),
        _tsv_line(
            "John Smith",
            "0003",
            url="http://example.invalid/facescrub/remote_0003.jpg",
        ),
        _tsv_line(
            "John Smith",
            "0004",
            face_id="2",
            url="http://example.invalid/facescrub/remote_0004.jpg",
        ),
    ]
    actresses_lines = [
        _tsv_line(
            "Mary Major",
            "0005",
            url="http://example.invalid/facescrub/remote_0005.jpg",
        ),
        _tsv_line(
            "Mary Major",
            "0006",
            face_id="2",
            url="http://example.invalid/facescrub/remote_0006.jpg",
        ),
    ]
    (raw / "actors_users_normal_bbox.txt").write_text(
        "\n".join(actors_lines) + "\n", encoding="utf-8"
    )
    (raw / "actresses_users_normal_bbox.txt").write_text(
        "\n".join(actresses_lines) + "\n", encoding="utf-8"
    )

    root = tmp_path / "out"
    report = prepare_identity_dataset(
        root,
        dataset="facescrub",
        raw_dir=raw,
        min_images=2,
        seed=4,
        materialize=True,
    )
    assert report.n_identities_raw == 3
    assert report.ignored_annotation_lines == 0
    assert report.n_train_identities + report.n_val_identities + report.n_test_gallery_identities + report.n_test_open_set_identities == 3
    raw_out = root / "raw"
    assert set(path.name for path in raw_out.iterdir()) == {
        "actor_Jane_Doe",
        "actor_John_Smith",
        "actress_Mary_Major",
    }
    assert (raw_out / "actor_Jane_Doe" / "Jane_Doe_photo.jpg").is_file()
    assert (raw_out / "actor_Jane_Doe" / "Jane_Doe_0002.png").is_file()
    assert (raw_out / "actor_John_Smith" / "John_Smith_0003.jpg").is_file()
    assert (raw_out / "actor_John_Smith" / "John_Smith_0004.webp").is_file()
    assert (raw_out / "actress_Mary_Major" / "Mary_Major_0005.jpg").is_file()
    assert (raw_out / "actress_Mary_Major" / "Mary_Major_0006.jpeg").is_file()
    splits = json.loads(Path(report.splits_path).read_text(encoding="utf-8"))
    assert splits["dataset"] == "facescrub"
    for split_name in ("val", "test"):
        for item in splits[split_name]["gallery"]:
            assert Path(item["absolute_path"]).resolve().is_relative_to(
                raw_out.resolve()
            )
    assert not any(path.is_symlink() for path in root.rglob("*"))


@pytest.mark.parametrize(
    ("role", "annotation", "prefix"),
    [
        ("actors", "actors_users_normal_bbox.txt", "actor_"),
        ("actresses", "actresses_users_normal_bbox.txt", "actress_"),
    ],
)
def test_facescrub_single_role_only_works(
    tmp_path: Path, role: str, annotation: str, prefix: str
) -> None:
    raw = tmp_path / "facescrub"
    lines: list[str] = []
    for index in range(3):
        name = f"Person Example {index}"
        name_us = "_".join(name.split())
        if role == "actors":
            for photo in range(2):
                image_id = f"{index * 10 + photo:04d}"
                _write_image(
                    raw / role / name_us / f"{name_us}_{image_id}.jpg"
                )
                lines.append(
                    _tsv_line(
                        name,
                        image_id,
                        url=(
                            "http://example.invalid/facescrub/"
                            f"remote_{image_id}.jpg"
                        ),
                    )
                )
        else:
            raw_id = f"nm{index:07d}"
            for photo in range(2):
                filename = f"{name_us}_{index}_{photo}.jpg"
                _write_image(raw / role / filename)
                lines.append(
                    f"{name} {raw_id} http://example.invalid/{filename} "
                    f"10 20 100 120"
                )
    (raw / annotation).write_text("\n".join(lines) + "\n", encoding="utf-8")

    root = tmp_path / "out"
    report = prepare_identity_dataset(
        root,
        dataset="facescrub",
        raw_dir=raw,
        min_images=2,
        seed=6,
        materialize=False,
    )
    assert report.n_identities_raw == 3
    assert report.ignored_annotation_lines == 0
    identities = {path.name for path in (root / "raw").iterdir()}
    assert len(identities) == 3
    assert all(identity.startswith(prefix) for identity in identities)


def test_facescrub_ignores_malformed_unsafe_and_missing_lines(tmp_path: Path) -> None:
    raw = tmp_path / "facescrub"
    valid_actors: list[str] = []
    for index in range(3):
        name = f"Valid Person {index}"
        name_us = "_".join(name.split())
        for photo in range(2):
            image_id = f"{index * 10 + photo:04d}"
            _write_image(raw / "actors" / name_us / f"{name_us}_{image_id}.jpg")
            valid_actors.append(
                _tsv_line(
                    name,
                    image_id,
                    url=f"http://example.invalid/remote_{image_id}.jpg",
                )
            )
    # Non-image existente não deve ser aceito nem confundir o fallback.
    _write_image(raw / "actors" / "Non_Image" / "Non_Image_0097.txt")
    _write_image(raw / "actresses" / "arquivo.txt")
    malformed_actors = [
        _tsv_line("Malformed ID", "not-a-number"),
        _tsv_line("Bad Bbox", "0001", bbox="(1, 2, 3)"),
        _tsv_line("Too Many Columns", "0001") + "\textra",
        _tsv_line("Missing File", "0099"),
        _tsv_line(
            "Traversal",
            "0098",
            url="http://example.invalid/%2e%2e%2f%2e%2e%2fsegredo.jpg",
        ),
        _tsv_line(
            "Non Image",
            "0097",
            url="http://example.invalid/Non_Image_0097.txt",
        ),
    ]
    actresses_lines = [
        "Sem Colunas",
        "Ana Paula idinvalido http://example.invalid/ana.jpg 1 2 3 4",
        "Ana Paula nm0000001 http://example.invalid/ana.jpg 1 2 tres 4",
        (
            "Ana Paula nm0000002 "
            "http://example.invalid/%2e%2e%2f%2e%2e%2fescape.jpg 1 2 3 4"
        ),
        "Ana Paula nm0000003 http://example.invalid/nao_existe.jpg 1 2 3 4",
        "Ana Paula nm0000004 http://example.invalid/arquivo.txt 1 2 3 4",
    ]
    (raw / "actors_users_normal_bbox.txt").write_text(
        "\n".join(valid_actors + malformed_actors) + "\n", encoding="utf-8"
    )
    (raw / "actresses_users_normal_bbox.txt").write_text(
        "\n".join(actresses_lines) + "\n", encoding="utf-8"
    )

    root = tmp_path / "out"
    report = prepare_identity_dataset(
        root,
        dataset="facescrub",
        raw_dir=raw,
        min_images=2,
        seed=8,
        materialize=False,
    )
    assert report.n_identities_raw == 3
    assert report.ignored_annotation_lines == len(malformed_actors) + len(
        actresses_lines
    )
    assert set(path.name for path in (root / "raw").iterdir()) == {
        "actor_Valid_Person_0",
        "actor_Valid_Person_1",
        "actor_Valid_Person_2",
    }
    assert not (tmp_path / "segredo.jpg").exists()
    assert not (tmp_path / "escape.jpg").exists()
    assert not (root / "raw" / "actor_Traversal").exists()
    assert not (root / "raw" / "actor_Non_Image").exists()
    assert not (root / "raw" / "actress_nm0000004").exists()


def test_facescrub_errors_for_missing_folders_or_zero_valid(tmp_path: Path) -> None:
    raw = tmp_path / "vazio"
    raw.mkdir()
    with pytest.raises(ValueError, match="Pasta de imagens do facescrub"):
        prepare_identity_dataset(
            tmp_path / "out", dataset="facescrub", raw_dir=raw, min_images=1
        )

    raw2 = tmp_path / "facescrub"
    (raw2 / "actors").mkdir(parents=True)
    (raw2 / "actors_users_normal_bbox.txt").write_text(
        "Linha ruim sem colunas\n" + _tsv_line("Bad", "x") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Nenhuma imagem válida do facescrub"):
        prepare_identity_dataset(
            tmp_path / "out2", dataset="facescrub", raw_dir=raw2, min_images=1
        )


# --- Auto-download (somente LFW; rede sempre mockada) ---


def test_prepare_dataset_lfw_auto_download_without_raw_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.data.lfw as lfw_module

    calls: list[Path] = []

    def fake_download_lfw(raw_dir: Path, **kwargs) -> Path:
        calls.append(Path(raw_dir))
        raw_dir.mkdir(parents=True, exist_ok=True)
        for identity in ("A", "B", "C"):
            folder = raw_dir / identity
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(3):
                (folder / f"{identity}_{index}.jpg").write_bytes(FAKE_JPG)
        return raw_dir

    monkeypatch.setattr(lfw_module, "download_lfw", fake_download_lfw)
    monkeypatch.chdir(tmp_path)

    payload = run(["prepare-dataset", "--dataset", "lfw", "--min-images", "3"])
    assert len(calls) == 1
    assert calls[0] == Path("data/lfw/raw")
    assert payload["n_identities_raw"] == 3
    assert (tmp_path / "data" / "lfw" / "splits.json").is_file()


def test_prepare_dataset_raw_dir_never_uses_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.main as main_module

    raw = tmp_path / "raw lfw"
    for identity in ("A", "B", "C"):
        folder = raw / identity
        for index in range(3):
            _write_image(folder / f"{identity}_{index}.jpg")

    def boom(*args, **kwargs):
        raise AssertionError("rede não deve ser usada com --raw-dir")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("urllib.request.urlretrieve", boom)

    payload = run(
        [
            "prepare-dataset",
            "--dataset",
            "lfw",
            "--raw-dir",
            str(raw),
            "--root",
            str(tmp_path / "out"),
            "--min-images",
            "3",
        ]
    )
    assert payload["n_identities_raw"] == 3


def test_prepare_dataset_no_download_without_raw_dir_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.main as main_module

    def boom(*args, **kwargs):
        raise AssertionError("rede não deve ser usada com --no-download")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("urllib.request.urlretrieve", boom)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="--raw-dir"):
        run(["prepare-dataset", "--dataset", "lfw", "--no-download"])


@pytest.mark.parametrize(
    "dataset",
    ["celeba", "celeba_hq", "vggface2", "facescrub", "generic"],
)
def test_prepare_dataset_gated_datasets_fail_with_guidance(
    dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("rede não deve ser usada em dataset com portão")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("urllib.request.urlretrieve", boom)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="--raw-dir") as info:
        run(["prepare-dataset", "--dataset", dataset])
    assert "http" in str(info.value) or dataset == "generic"
    assert not (tmp_path / "data" / dataset).exists()


def test_prepare_dataset_download_and_no_download_flags_conflict() -> None:
    with pytest.raises(ValueError, match="--no-download"):
        run(["prepare-dataset", "--dataset", "lfw", "--download", "--no-download"])


def test_prepare_dataset_network_failure_leaves_no_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Falha parcial (imagens extraídas, anotação ausente) não deixa lixo nem splits."""
    import src.data.lfw as lfw_module

    def fake_download_lfw(raw_dir: Path, **kwargs) -> Path:
        raw_dir.mkdir(parents=True, exist_ok=True)
        folder = raw_dir / "A"
        folder.mkdir()
        for index in range(3):
            (folder / f"A_{index}.jpg").write_bytes(FAKE_JPG)
        raise OSError("rede caiu no meio da anotação")

    monkeypatch.setattr(lfw_module, "download_lfw", fake_download_lfw)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="Falha ao baixar LFW"):
        run(["prepare-dataset", "--dataset", "lfw"])
    root = tmp_path / "data" / "lfw"
    assert not (root / "splits.json").exists()
    assert not (root / "gallery").exists()
    assert not (root / "query").exists()
    assert not (root / "lfw.tgz.part").exists()
    assert not root.exists()

