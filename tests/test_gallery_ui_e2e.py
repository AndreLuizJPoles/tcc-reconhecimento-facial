"""Testes end-to-end da interface Desktop (Tkinter) com eventos reais.

Usa ``GalleryJob`` real (manifesto e arquivos no disco) com detecção YuNet
substituída por rostos determinísticos, sem rede e sem pesos externos. Valida
os fluxos reportados: associação por identidade via ``1..9`` (QWERTY) e mouse,
badges ``#N``/``+N``, confirmação Enter = botão, ``Del``, menu de contexto,
``Esc`` no fullscreen, ``Ignorar``, edição/desagregação, watcher e layout.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")

from src import gallery_builder
from src.gallery_builder import DetectedFace, GalleryJob
from src.gallery_ui import AGG_SEARCH_PLACEHOLDER, DIR_BUTTON_SUFFIX, GalleryApp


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


def _pump(root: tk.Misc, seconds: float = 0.7) -> None:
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
    popups: list[tuple[tk.Menu, Any]] = []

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
    monkeypatch.setattr(
        tk.Menu,
        "tk_popup",
        lambda self, x, y: popups.append((self, (x, y))),
    )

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
        root.focus_force()
        root.update()
        app._focus_photo()
        created.append((root, app))
        _pump(root, 0.6)
        return root, app, job, input_dir

    _create.popups = popups  # type: ignore[attr-defined]
    yield _create

    for root, app in created:
        try:
            app._on_close()
        except Exception:
            try:
                root.destroy()
            except tk.TclError:
                pass


def _create_identity(app: GalleryApp, name: str) -> None:
    app.new_identity_var.set(name)
    app._create_identity()


def test_number_keys_stage_by_identity_and_enter_confirms(app_factory) -> None:
    (root, app, job, _) = app_factory()
    assert len(app.queue_items) == 2
    assert app.selected_indices == {0}, "primeiro rosto por confiança pré-selecionado"

    # Teclas 1/2 NÃO trocam um crop pelo outro: associam #N à identidade selecionada.
    _create_identity(app, "Thiago Souza")
    app._focus_photo()
    root.event_generate("1")
    _pump(root, 0.05)
    assert app.staged["Thiago_Souza"] == {0}
    assert "+1" in _collect_labels(app.identity_list)

    # Mudar de identidade e apertar '1' associa o MESMO #1 a outra identidade (pendente).
    _create_identity(app, "Andre Lima")
    root.event_generate("2")
    _pump(root, 0.05)
    assert app.staged["Andre_Lima"] == {1}
    assert "+2" in _collect_labels(app.identity_list)

    # Enter tem exatamente o mesmo comportamento do botão "Confirmar identidade".
    assert app.assign_btn.cget("text") == "Confirmar identidade (Enter)"
    root.event_generate("<Return>")
    _pump(root, 0.15)
    active = job.list_assignments(include_unassigned=False)
    assert {item["identity"] for item in active} == {"Thiago_Souza", "Andre_Lima"}
    assert {int(item["face_index"]) for item in active} == {0, 1}
    assert app.staged == {}

    # Teclas numéricas são somente da linha superior QWERTY (não numpad).
    assert not root.bind("<KP_1>")
    # Estado obsoleto do stack não pode causar IndexError.
    app.confidence_order = [9, 42]
    app._render_stack()
    _pump(root, 0.05)
    assert app.confidence_order == [0, 1]


def test_mouse_badge_and_del_association_flows(app_factory) -> None:
    (root, app, job, _) = app_factory()
    _create_identity(app, "Thiago Souza")
    _create_identity(app, "Andre Lima")
    app._select_identity("Thiago_Souza")

    # Clique num crop associa à identidade já selecionada.
    app._on_crop_click(0)
    assert app.staged["Thiago_Souza"] == {0}
    # Clique no badge "+1" da identidade remove o crop associado.
    app._on_badge_click("Thiago_Souza", "staged", 0, -1)
    assert "Thiago_Souza" not in app.staged

    # Selecionar crop e clicar em outra identidade associa o crop nela.
    app._on_crop_click(0)
    assert app._crop_user_selected
    app._on_identity_name_click("Andre_Lima")
    assert app.staged["Andre_Lima"] == {0}
    assert "+1" in _collect_labels(app.identity_list)

    # DEL remove o crop pendente daquela identidade (foco na foto, sem Entry ativo).
    app._select_identity("Andre_Lima")
    app.selected_indices = {0}
    app._focus_photo()
    root.event_generate("<Delete>")
    _pump(root, 0.05)
    assert "Andre_Lima" not in app.staged
    assert not job.list_assignments(include_unassigned=False)

    # Sem nenhum crop associado/atribuído, DEL pergunta se deseja excluir a identidade.
    app._focus_photo()
    root.event_generate("<Delete>")
    _pump(root, 0.05)
    assert "Andre_Lima" not in job.identities()


def test_badge_remove_assigned_and_identity_context_menu(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    popups = app_factory.popups
    assert len(job.list_assignments(include_unassigned=False)) == 3

    # Abre a imagem a.jpg de onde vieram os atribuídos de Ana Souza e Bruno Costa.
    app._view_record(app.assigned_records[0])
    _pump(root, 0.05)
    assert app.current_path.name == "a.jpg"
    # Clicar no "#1" na identidade Ana Souza remove o crop atribuído e apaga o arquivo.
    ana_badges = app._identity_badges("Ana_Souza")
    assert any(text == "#1" and kind == "agg" for text, kind, _, _ in ana_badges)
    removed_record = next(r for r in app.assigned_records
                          if r["identity"] == "Ana_Souza" and r["face_index"] == 0)
    removed_crop = Path(removed_record["saved_path"])
    assert removed_crop.is_file()
    app._on_badge_click("Ana_Souza", "agg", ana_badges[0][2], ana_badges[0][3])
    _pump(root, 0.05)
    assert len(job.list_assignments(include_unassigned=False)) == 2
    assert not removed_crop.exists()
    assert job.pending_review_count() >= 1

    # Menu de botão direito: ações disponíveis conforme a presença de crops.
    app._identity_context_menu("Ana_Souza", type("Event", (), {"x_root": 10, "y_root": 10})())
    menu = popups[-1][0]
    items = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1)]
    states = {menu.entrycget(i, "label"): menu.entrycget(i, "state") for i in range(menu.index("end") + 1)}
    assert "Remover todos associados" in items
    assert "Remover todos crops associados e atribuídos" in items
    assert "Remover identidade" in items
    assert states["Remover identidade"] == "disabled"  # ainda há crop atribuído
    assert states["Remover todos crops associados e atribuídos"] == "normal"

    _create_identity(app, "Sem Crops")
    app._identity_context_menu("Sem Crops", type("Event", (), {"x_root": 10, "y_root": 10})())
    menu = popups[-1][0]
    states = {menu.entrycget(i, "label"): menu.entrycget(i, "state") for i in range(menu.index("end") + 1)}
    assert states["Remover identidade"] == "normal"
    assert states["Remover todos associados"] == "disabled"
    assert states["Remover todos crops associados e atribuídos"] == "disabled"


def test_ignore_edit_enter_and_unassign(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    ana = [i for i, item in enumerate(app.assigned_records) if item["identity"] == "Ana_Souza"]
    bruno = [i for i, item in enumerate(app.assigned_records) if item["identity"] == "Bruno_Costa"]
    assert len(ana) == 2 and len(bruno) == 1

    # Nenhum texto/botão removido pode permanecer na janela.
    labels = _collect_labels(root)
    assert "Excluir crop" not in labels
    assert "pai marca filhos" not in labels
    assert "Abrir pasta" not in labels
    assert "Editar" not in [str(w.cget("text")) for w in root.winfo_children() if hasattr(w, "cget") and "text" in w.keys()]

    # "Editar selecionados" e "Desagregar" lado a lado na mesma linha.
    assert app.edit_assigned_btn.grid_info()["row"] == app.unassign_btn.grid_info()["row"]
    assert app.edit_assigned_btn.grid_info()["column"] == 0
    assert app.unassign_btn.grid_info()["column"] == 1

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

    # Editar selecionados -> Ignorar preserva a agregação; Enter = "Salvar edição".
    app.agg_selected.update(ana[:1])
    app._start_edit_mode()
    assert app.edit_mode
    assert app.assign_btn.cget("text") == "Salvar edição (Enter)"
    before = len(job.list_assignments(include_unassigned=False))
    root.event_generate("<space>")
    _pump(root, 0.05)
    assert len(job.list_assignments(include_unassigned=False)) == before
    assert app.edit_mode
    root.event_generate("<Return>")
    _pump(root, 0.15)
    assert not app.edit_mode

    # Desagregar somente Bruno (após sair do modo edição a seleção já foi limpa):
    # apaga arquivo e devolve a imagem à revisão, mantendo os 2 crops da Ana.
    assert app.agg_selected == set()
    app.agg_selected.update(bruno)
    app._unassign_selected()
    _pump(root, 0.05)
    assert len(job.list_assignments(include_unassigned=False)) == 2  # Ana permanece
    assert job.pending_review_count() == 1
    assert not (job.output_dir / "Bruno_Costa").exists()
    assert (job.output_dir / "Ana_Souza").is_dir()
    assert len(list((job.output_dir / "Ana_Souza").glob("*.jpg"))) == 2


def test_watcher_removed_image_updates_queue_and_counts(app_factory) -> None:
    (root, app, job, input_dir) = app_factory()
    assert len(app.queue_items) == 2
    deadline = time.monotonic() + 2.0
    while len(job._manifest["status"]) < 2 and time.monotonic() < deadline:
        _pump(root, 0.1)
    assert job.stats()["total"] == 2

    (input_dir / "a.jpg").unlink()
    files = job.sync_input_files()
    app.events.put(("sync", files))
    _pump(root, 0.2)
    assert all(path.name != "a.jpg" for path in app.queue_items)
    assert job.stats()["total"] == 1
    assert "a.jpg" not in job._manifest["status"]


def test_directory_button_stack_preview_and_layout(app_factory, monkeypatch) -> None:
    (root, app, job, _) = app_factory()
    labels = _collect_labels(root)
    assert "Alterar" in labels
    assert DIR_BUTTON_SUFFIX in app.photo_dir_btn.label.cget("text")
    assert DIR_BUTTON_SUFFIX in app.agg_dir_btn.label.cget("text")

    # Caminho longo é abreviado com elipses, sem estourar a largura disponível.
    long_path = Path("E:/" + "IMAGENS_DE_TESTE_REC_FACIAL_" + "LONGO" * 30)
    app.photo_dir_btn.path_getter = lambda: long_path
    app.photo_dir_btn.refresh()
    text = app.photo_dir_btn.label.cget("text")
    assert "…" in text and DIR_BUTTON_SUFFIX in text
    assert app.photo_dir_btn.label.winfo_reqwidth() <= app.photo_dir_btn.winfo_width() + 2

    # Photo Stack sempre visível (sem hover) com preview do recorte alinhado à direita.
    assert app.stack_expanded is True
    assert app.stack_frame.winfo_ismapped()
    assert sum(len(row.winfo_children()) for row in app.stack_frame.winfo_children()) >= 2
    assert app.preview_box.winfo_ismapped()
    assert app.preview_box.winfo_rootx() > app.stack_frame.winfo_rootx()
    assert str(app.agg_search_entry.cget("textvariable")) == str(app.agg_search_var)
    assert AGG_SEARCH_PLACEHOLDER == app.agg_search_var.get()

    # Sem scroll vertical no corpo da janela (apenas logs recolhíveis e listas internas).
    body = root.winfo_children()[1]
    assert any("Scrollbar" in str(c.winfo_class()) and c.winfo_ismapped() for c in body.winfo_children()) is False

    # Selecionar Diretório troca a pasta monitorada sem fechar a janela.
    chosen = job.input_dir.parent / "nova_entrada"
    chosen.mkdir(exist_ok=True)
    monkeypatch.setattr("src.gallery_ui.filedialog.askdirectory", lambda **_kw: str(chosen))
    app._change_input_dir()
    _pump(root, 0.1)
    assert app.job.input_dir == chosen
    assert root.winfo_exists()


def test_fullscreen_esc_and_framing_shortcuts(app_factory) -> None:
    (root, app, job, _) = app_factory()
    app._focus_photo()
    _pump(root, 0.05)
    root.event_generate("<F11>")
    _pump(root, 0.05)
    assert app.fullscreen_window is not None
    root.event_generate("<Escape>")
    _pump(root, 0.05)
    assert app.fullscreen_window is None

    # F11 abre e Esc fecha mesmo quando o foco está no canvas do fullscreen.
    app._focus_photo()
    _pump(root, 0.05)
    root.event_generate("<F11>")
    _pump(root, 0.05)
    assert app.fullscreen_window is not None
    app.fullscreen_window.event_generate("<Escape>")
    _pump(root, 0.05)
    assert app.fullscreen_window is None

    # Criar identidade longa devolve o foco para a foto.
    app.new_identity_var.set("  maria   das   Neves   de   Souza   e   Silva ")
    app.new_identity_entry.focus_set()
    app.root.event_generate("<Return>")
    _pump(root, 0.05)
    assert "Maria_Das_Neves_De_Souza_E_Silva" in app.identity_list.get(0, "end")
    assert app.root.focus_get() is app.canvas

    # Espaço ignora somente o rosto selecionado; a imagem ainda tem outro rosto pendente.
    app._focus_photo()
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
    assert job.pending_review_count() == 1
    assert job.list_assignments(include_unassigned=False)[0]["identity"] == "Maria_Das_Neves_De_Souza_E_Silva"


def _assert_no_residue(job: GalleryJob) -> None:
    from src.gallery import FaceGallery

    class _StubExtractor:
        name = "stub"

        def embed_aligned(self, images, *, flip=False, batch_size=32):
            import numpy as np

            if isinstance(images, np.ndarray) and images.ndim == 3:
                images = [images]
            return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(images), 1))

        def extract(self, image):
            raise AssertionError("crops gravados devem vir alinhados 112x112")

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
            assert any(folder.iterdir()), f"pasta vazia: {folder}"
    assert set(job._manifest["sha256_index"]) <= {r["sha256"] for r in active}
    for key, entry in job._manifest["status"].items():
        active_for_key = [r for r in active if r["source_path"] == key]
        assert entry.get("assigned", 0) == len({int(r["face_index"]) for r in active_for_key})
        assert entry.get("identities", []) == sorted({r["identity"] for r in active_for_key})
    if active:
        gallery, _report = FaceGallery.enroll(job.output_dir, _StubExtractor())
        assert {r.image_path for r in gallery.records} == {str(p) for p in active_paths}


def _menu_command(popup: tk.Menu, label: str) -> None:
    for i in range(popup.index("end") + 1):
        if popup.entrycget(i, "label") == label:
            popup.invoke(i)
            return
    raise AssertionError(f"item de menu não encontrado: {label}")


def test_context_menu_remove_all_and_remove_identity_no_residue(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    popups = app_factory.popups
    assert len(job.list_assignments()) == 3
    app._view_record(app.assigned_records[0])
    _pump(root, 0.05)

    # "Remover todos associados" (pendentes) não toca nos atribuídos.
    _create_identity(app, "Carla Souza")
    app.staged["Carla_Souza"] = {0}
    app._identity_context_menu("Carla_Souza", type("Event", (), {"x_root": 10, "y_root": 10})())
    _menu_command(popups[-1][0], "Remover todos associados")
    assert "Carla_Souza" not in app.staged
    assert len(job.list_assignments()) == 3

    # "Remover todos crops associados e atribuídos" da Ana apaga os 2 crops e a pasta.
    ana_crops = [Path(r["saved_path"]) for r in job.list_assignments() if r["identity"] == "Ana_Souza"]
    app._identity_context_menu("Ana_Souza", type("Event", (), {"x_root": 10, "y_root": 10})())
    _menu_command(popups[-1][0], "Remover todos crops associados e atribuídos")
    _pump(root, 0.05)
    assert all(not crop.exists() for crop in ana_crops)
    assert not (job.output_dir / "Ana_Souza").exists()
    assert len(job.list_assignments()) == 1
    _assert_no_residue(job)

    # "Remover identidade" após apagar o último crop (Bruno) via DEL.
    app._select_identity("Bruno_Costa")
    app._focus_photo()
    root.event_generate("<Delete>")
    _pump(root, 0.05)
    assert len(job.list_assignments()) == 0
    assert not (job.output_dir / "Bruno_Costa").exists()
    _assert_no_residue(job)
    app._identity_context_menu("Bruno_Costa", type("Event", (), {"x_root": 10, "y_root": 10})())
    _menu_command(popups[-1][0], "Remover identidade")
    assert "Bruno_Costa" not in job.identities()
    _assert_no_residue(job)


def test_unassign_partial_multiple_and_last_association(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    app._view_record(app.assigned_records[0])
    _pump(root, 0.05)
    ana = [i for i, r in enumerate(app.assigned_records) if r["identity"] == "Ana_Souza"]
    bruno = [i for i, r in enumerate(app.assigned_records) if r["identity"] == "Bruno_Costa"]
    ana_crop = Path(app.assigned_records[ana[0]]["saved_path"])

    # Desagregar 1 item: apaga só o crop daquele registro.
    app.agg_selected = {ana[0]}
    app._unassign_selected()
    _pump(root, 0.05)
    assert not ana_crop.exists()
    assert len(job.list_assignments()) == 2
    _assert_no_residue(job)

    # Desagregar os últimos 2 itens (Ana #2 + Bruno): remove as duas pastas vazias.
    app.agg_selected = {int(ana[1]), int(bruno[0])}
    assert len(app.agg_selected) == 2
    app._unassign_selected()
    _pump(root, 0.05)
    assert not job.list_assignments()
    assert not (job.output_dir / "Ana_Souza").exists()
    assert not (job.output_dir / "Bruno_Costa").exists()
    assert job.pending_review_count() >= 1
    _assert_no_residue(job)


def test_edit_moves_crop_and_same_face_in_two_identities(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    app._view_record(app.assigned_records[0])
    _pump(root, 0.05)
    # Mesmo rosto (face_index=1) em Ana_Souza e Bruno_Costa; mover ambos para Carla.
    ana_rec = next(r for r in app.assigned_records if r["identity"] == "Ana_Souza" and r["face_index"] == 1)
    bruno_rec = next(r for r in app.assigned_records if r["identity"] == "Bruno_Costa")
    old_ana = Path(ana_rec["saved_path"])
    old_bruno = Path(bruno_rec["saved_path"])
    _create_identity(app, "Carla Souza")
    app.agg_selected = {int(ana_rec["index"]), int(bruno_rec["index"])}
    app._start_edit_mode()
    assert app.edit_mode
    app._select_identity("Carla_Souza")
    app.staged["Carla_Souza"] = {1}
    app._focus_photo()
    root.event_generate("<Return>")
    _pump(root, 0.15)
    assert not app.edit_mode
    active = job.list_assignments()
    assert {r["identity"] for r in active} == {"Ana_Souza", "Carla_Souza"}
    assert len(active) == 2  # o mesmo rosto agora é um único crop em Carla_Souza
    assert not old_ana.exists() and not old_bruno.exists()
    assert not (job.output_dir / "Bruno_Costa").exists()
    assert len(list((job.output_dir / "Carla_Souza").glob("*.jpg"))) == 1
    _assert_no_residue(job)


def test_edit_cancel_with_esc_keeps_manifest_and_files(app_factory) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    app._view_record(app.assigned_records[0])
    _pump(root, 0.05)
    ana = [i for i, r in enumerate(app.assigned_records) if r["identity"] == "Ana_Souza"]
    before = {r["saved_path"] for r in job.list_assignments()}
    app.agg_selected = {ana[0]}
    app._start_edit_mode()
    assert app.edit_mode
    root.event_generate("<Escape>")
    _pump(root, 0.05)
    assert not app.edit_mode
    assert {r["saved_path"] for r in job.list_assignments()} == before
    _assert_no_residue(job)


def test_edit_partial_failure_keeps_failed_record_editable(app_factory, monkeypatch) -> None:
    (root, app, job, _) = app_factory(with_assignments=True)
    ana_records = [r for r in app.assigned_records if r["identity"] == "Ana_Souza"]
    by_face = {int(r["face_index"]): r for r in ana_records}
    selected = {int(by_face[0]["index"]), int(by_face[1]["index"])}
    _create_identity(app, "Carla Souza")
    _create_identity(app, "David Silva")
    app.agg_selected = selected
    app._start_edit_mode()
    app.staged["Carla_Souza"] = {0}
    app.staged["David_Silva"] = {1}

    real_reassign = job.reassign

    def fail_one_group(indices, identity, faces):
        if identity == "David_Silva":
            raise ValueError("falha simulada para este grupo")
        return real_reassign(indices, identity, faces)

    monkeypatch.setattr(job, "reassign", fail_one_group)
    app._save_edit()

    assert app.edit_mode
    assert [int(r["index"]) for r in app.edit_items] == [int(by_face[1]["index"])]
    assert app.edit_items[0]["identity"] == "Ana_Souza"
    assert {r["identity"] for r in job.list_assignments()} == {"Ana_Souza", "Bruno_Costa", "Carla_Souza"}
