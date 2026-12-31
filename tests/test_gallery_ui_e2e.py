"""Testes end-to-end da interface Desktop (Tkinter) com eventos reais.

Usa ``GalleryJob`` real (manifesto e arquivos no disco) com detecção YuNet
substituída por rostos determinísticos, sem rede e sem pesos externos. Valida
os fluxos reportados: atalhos 1-9, Espaço/Enter por rosto, stack sem
IndexError, grafo com pai colapsado/busca e normalização longa de identidade.
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import gallery_builder
from src.gallery_builder import DetectedFace, GalleryJob
from src.gallery_ui import GalleryApp


def _write_image(path: Path) -> Path:
    import cv2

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


def _pump(root: tk.Tk, seconds: float = 0.7) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)


def _iter_labels(widget: tk.Misc) -> list[tk.Label]:
    labels: list[tk.Label] = []
    for child in widget.winfo_children():
        if isinstance(child, tk.Label):
            labels.append(child)
        labels.extend(_iter_labels(child))
    return labels


def _collect_labels(widget: tk.Misc) -> list[str]:
    return [str(label.cget("text")) for label in _iter_labels(widget)]


@pytest.fixture(scope="module")
def tk_master():
    """Um único interpretador Tcl para todo o módulo (evita falhas do Tcl no Windows)."""
    master = tk.Tk()
    master.withdraw()
    yield master
    master.destroy()


@pytest.fixture
def app_factory(monkeypatch, tmp_path, tk_master):
    created: list[tuple[tk.Tk, GalleryApp]] = []

    def _fake_detect(self: GalleryJob, path: Path) -> list[DetectedFace]:
        name = Path(path).name
        return [
            _face(Path(path), 0, 0.93, 40 if "a" in name else 70),
            _face(Path(path), 1, 0.71, 160 if "a" in name else 190),
        ]

    monkeypatch.setattr(GalleryJob, "detect_image", _fake_detect)
    monkeypatch.setattr("src.gallery_ui.messagebox.showinfo", lambda *a, **k: None)
    monkeypatch.setattr("src.gallery_ui.messagebox.showwarning", lambda *a, **k: None)
    monkeypatch.setattr("src.gallery_ui.messagebox.showerror", lambda *a, **k: None)
    monkeypatch.setattr("src.gallery_ui.messagebox.askyesno", lambda *a, **k: True)

    def _create(*, with_assignments: bool = False) -> tuple[tk.Tk, GalleryApp, GalleryJob, Path]:
        input_dir = tmp_path / "in"
        output_dir = tmp_path / "out"
        a = _write_image(input_dir / "a.jpg")
        _write_image(input_dir / "b.jpg")
        job = GalleryJob(input_dir, output_dir)
        if with_assignments:
            faces = job.detect_image(a)
            job.record_result(a, faces)
            job.assign_identity("Ana Souza", faces)
            job.assign_identity("Bruno Costa", [_face(a, 1, 0.71, 220)])
        root = tk.Toplevel(tk_master)
        app = GalleryApp(root, job)
        root.deiconify()
        root.update()
        created.append((root, app))
        _pump(root, 0.6)
        return root, app, job, input_dir

    yield _create

    for root, app in created:
        try:
            app._on_close()
        except Exception:
            try:
                root.destroy()
            except tk.TclError:
                pass


def test_rank_keys_ignore_enter_and_stack_expansion(app_factory) -> None:
    root, app, job, _ = app_factory()
    assert len(app.queue_items) == 2
    assert app.selected_indices == {0}, "primeiro rosto por confiança pré-selecionado"

    # Teclas 1/2 no foco da foto trocam o rosto selecionado.
    app._focus_photo()
    root.event_generate("2")
    _pump(root, 0.05)
    assert app.selected_indices == {1}
    root.event_generate("1")
    _pump(root, 0.05)
    assert app.selected_indices == {0}

    # Criar identidade longa devolve o foco para a foto (atalhos continuam ativos).
    app.new_identity_var.set("  maria   das   Neves   de   Souza   e   Silva ")
    app.new_identity_entry.focus_set()
    app.root.event_generate("<Return>")
    _pump(root, 0.05)
    assert "Maria_Das_Neves_De_Souza_E_Silva" in app.identity_list.get(0, "end")
    assert app.root.focus_get() is app.canvas

    # Espaço ignora somente o rosto selecionado; a imagem ainda tem outro rosto pendente.
    root.event_generate("<space>")
    _pump(root, 0.05)
    status = job._manifest["status"]["a.jpg"]
    assert status["ignored_faces"] == [0]
    assert status["status"] == "detected"
    assert job.pending_review_count() >= 1
    assert app.selected_indices == {1}

    # Enter confirma somente o rosto restante selecionado.
    root.event_generate("<Return>")
    _pump(root, 0.15)
    status = job._manifest["status"]["a.jpg"]
    assert status["assigned"] == 1
    assert status["ignored_faces"] == [0]
    assert status["status"] in ("assigned", "ignored")
    assert job.pending_review_count() == 1  # somente b.jpg permanece pendente
    assert job.list_assignments()[0]["identity"] == "Maria_Das_Neves_De_Souza_E_Silva"

    # Estado obsoleto do stack não pode causar IndexError.
    app.confidence_order = [9, 42]
    app._expand_stack()
    _pump(root, 0.05)
    assert app.confidence_order == [0, 1]


def test_graph_parent_collapsed_search_and_selection_persistence(app_factory) -> None:
    root, app, job, _ = app_factory(with_assignments=True)
    ana = [i for i, item in enumerate(app.assigned_records) if item["identity"] == "Ana_Souza"]
    bruno = [i for i, item in enumerate(app.assigned_records) if item["identity"] == "Bruno_Costa"]
    assert len(ana) == 2 and len(bruno) == 1

    # Nenhum texto/botão removido pode permanecer na janela.
    assert "Excluir crop" not in _collect_labels(root)
    assert "pai marca filhos" not in _collect_labels(root)

    # Pai colapsado: 1 clique no nome marca todos os filhos (sem 2º clique).
    app._toggle_graph_group("Ana_Souza")
    _pump(root, 0.05)
    parent_label = next(
        w for w in _iter_labels(root) if str(w.cget("text")).startswith("Ana_Souza (")
    )
    parent_label.event_generate("<Button-1>")
    _pump(root, 0.05)
    assert set(ana).issubset(app.agg_selected)
    assert app.agg_group_vars["Ana_Souza"].get() == 1

    # Expandir/colapsar preserva a seleção.
    app._toggle_graph_group("Ana_Souza")
    assert all(app.agg_child_vars[i].get() == 1 for i in ana)
    app._toggle_graph_group("Ana_Souza")
    app._toggle_graph_group("Ana_Souza")
    assert all(app.agg_child_vars[i].get() == 1 for i in ana)

    # Busca + pai colapsado + "Selecionar todos" marca o grupo filtrado e mantém o anterior.
    app.agg_search_var.set("Bruno")
    app._refresh_assignments()
    app._toggle_graph_group("Bruno_Costa")
    app._select_all_agg()
    assert set(bruno).issubset(app.agg_selected)
    assert set(ana).issubset(app.agg_selected)

    app.agg_search_var.set("")
    app._refresh_assignments()
    app._toggle_graph_group("Bruno_Costa")
    assert all(app.agg_child_vars[i].get() == 1 for i in ana + bruno)
    app._select_all_agg()
    assert app.agg_selected == set()
