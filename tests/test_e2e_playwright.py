"""Testes E2E com Playwright sobre o harness localhost do núcleo da galeria.

Requer ``playwright`` e um navegador Chromium instalado no ambiente de testes
(``pip install playwright`` e ``playwright install chromium``). Sem esses
recursos o módulo é ignorado; a suíte ``test_gallery_ui_e2e.py`` cobre a
interface Tkinter real 100% offline, sem dependências adicionais.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.gallery_builder import DetectedFace, GalleryJob
from tests.gallery_e2e_harness import run_with_harness

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402


def _write_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((120, 160, 3), 210, dtype=np.uint8))
    return path


def _face(source: Path, face_index: int, score: float, color: int) -> DetectedFace:
    return DetectedFace(
        source_path=source,
        face_index=face_index,
        bbox=(10.0 + face_index * 40, 10.0, 50.0 + face_index * 40, 70.0),
        det_score=score,
        aligned=np.full((112, 112, 3), color, dtype=np.uint8),
    )


def _setup(tmp_path: Path, *, with_assignments: bool = False) -> tuple[GalleryJob, dict[str, list[DetectedFace]]]:
    input_dir = tmp_path / "in"
    a = _write_image(input_dir / "a.jpg")
    b = _write_image(input_dir / "b.jpg")
    job = GalleryJob(input_dir, tmp_path / "out")
    faces: dict[str, list[DetectedFace]] = {
        "a.jpg": [_face(a, 0, 0.93, 40), _face(a, 1, 0.71, 160)],
        "b.jpg": [_face(b, 0, 0.88, 90)],
    }
    for key, detected in faces.items():
        job.record_result(input_dir / key, detected)
    if with_assignments:
        job.assign_identity("Ana Souza", faces["a.jpg"])
        job.assign_identity("Bruno Costa", [_face(a, 1, 0.71, 220)])
        faces["a.jpg"].append(_face(a, 2, 0.50, 230))
        job._manifest["status"]["a.jpg"]["n_faces"] = 3
        job.save_manifest()
    return job, faces


def test_e2e_rank_keys_ignore_enter_and_long_identity(tmp_path) -> None:
    job, faces = _setup(tmp_path)

    def _drive(url: str) -> None:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(url)
            page.wait_for_selector(".face")

            page.keyboard.press("2")
            assert "selected" in page.locator('.face[data-index="1"]').get_attribute("class")
            page.keyboard.press("1")
            assert "selected" in page.locator('.face[data-index="0"]').get_attribute("class")

            page.fill("#new-identity", "  maria   das   Neves   de   Souza   e   Silva  ")
            page.locator("#new-identity").press("Enter")
            page.wait_for_function("() => document.getElementById('identity-list').options.length > 0")

            # Espaço ignora só o rosto #1; Enter confirma só o rosto #2.
            page.keyboard.press("Space")
            page.wait_for_function("() => state.current && state.current.ignored.length === 1")
            status = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
            assert status["ignored_faces"] == [0]
            assert status["status"] == "detected"

            page.keyboard.press("Enter")
            page.wait_for_function("() => document.getElementById('source').textContent === 'b.jpg'")
            status = json.loads(job.manifest_path.read_text(encoding="utf-8"))["status"]["a.jpg"]
            assert status["assigned"] == 1
            assert status["ignored_faces"] == [0]
            assert status["status"] in ("assigned", "ignored")
            assert job.list_assignments()[0]["identity"] == "Maria_Das_Neves_De_Souza_E_Silva"
            browser.close()

    run_with_harness(job, faces, _drive)
    crops = list((tmp_path / "out" / "Maria_Das_Neves_De_Souza_E_Silva").glob("*.jpg"))
    assert len(crops) == 1
    image = cv2.imread(str(crops[0]))
    assert image is not None and image.shape[:2] == (112, 112)


def test_e2e_graph_parent_collapsed_search_and_select_all(tmp_path) -> None:
    job, faces = _setup(tmp_path, with_assignments=True)

    def _drive(url: str) -> None:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(url)
            page.wait_for_selector('.group[data-identity="Ana_Souza"]')

            # Colapsa o pai e seleciona todos os filhos com 1 clique no nome.
            page.click('.group[data-identity="Ana_Souza"] .toggle')
            page.click('.group[data-identity="Ana_Souza"] .parent-name')
            assert page.evaluate("() => [...aggSelected]").count(0) == 1
            assert page.evaluate("() => [...aggSelected]").count(1) == 1

            # Busca + pai colapsado + Selecionar todos preserva seleções anteriores.
            page.fill("#agg-search", "Bruno")
            page.click('.group[data-identity="Bruno_Costa"] .toggle')
            page.click("#select-all-btn")
            assert set(page.evaluate("() => [...aggSelected]")) == {0, 1, 2}

            page.fill("#agg-search", "")
            assert page.locator("#select-all-btn").inner_text() == "Limpar seleção"
            page.click("#edit-selected-btn")
            browser.close()

    run_with_harness(job, faces, _drive)
    records = job.list_assignments(include_unassigned=False)
    assert len(records) == 3
