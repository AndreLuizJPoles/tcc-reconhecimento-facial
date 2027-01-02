"""Interface Desktop do gerador de galerias faciais (100% offline).

Janela escura sem rolagem vertical: foto em destaque à esquerda (enquadramento
ajustável, zoom, pan, tela cheia e menu de contexto), Photo Stack sempre
visível em grade compacta com o preview do recorte alinhado à direita, lista de
identidades com badges ``#N``/``+N`` dos crops da imagem e grafo pesquisável de
atribuídos à direita. Logs recolhíveis por seta no rodapé.

A associação é por identidade: ``1..9`` (linha superior QWERTY) ou clique num
crop associam o recorte ``#N`` à identidade selecionada como pendente (``+N``),
sem gravar nada. A confirmação humana em "Confirmar identidade" / "Salvar
edição" ou ``Enter`` grava os recortes alinhados 112x112 pelo ``GalleryJob`` em
``<output>/<Identidade>/``; os pendentes passam a aparecer como ``#N``
(atribuído/gravado).

A detecção roda em thread separada e conversa com o Tkinter somente por
``queue.Queue`` + ``after``: nenhum widget é tocado fora da thread principal.
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from typing import TYPE_CHECKING, Any, Callable, Iterable

import cv2
import numpy as np

from src.preprocessing import ImageLoadError, load_image

if TYPE_CHECKING:
    from src.gallery_builder import DetectedFace, GalleryJob

POLL_MS = 80
WATCH_POLL_SEC = 1.0
STACK_THUMB = (40, 40)
STACK_PER_ROW = 4
TILE_W = 64
TILE_H = 58
MAX_LOGS = 400
MIN_ZOOM = 0.3
MAX_ZOOM = 5.0

# Paleta escura da referência: tema carvão, azul de destaque, foto clara em destaque.
BG = "#101418"
HEADER = "#181e24"
CARD = "#1b2229"
FIELD = "#28313a"
FIELD_BORDER = "#36414c"
INK = "#e8edf3"
MUTED = "#9aa7b5"
ACCENT = "#2070b0"
ACCENT_HOVER = "#2b85cc"
SUCCESS = "#5fd38a"
SELECTED = "#f0b23c"
EDIT_BG = "#3b3020"
PHOTO_BG = "#f2f2f2"
BORDER = "#2c353f"
# Cores BGR para cv2 (a paleta acima é a mesma em hexadecimal RGB).
BGR_ACCENT = (176, 112, 32)
BGR_SELECTED = (60, 178, 240)
BGR_EDIT = (60, 178, 240)

NEW_IDENTITY_PLACEHOLDER = "Nome Sobrenome [Sobrenome ...]"
SEARCH_PLACEHOLDER = "Buscar identidade..."
AGG_SEARCH_PLACEHOLDER = "Buscar atribuídos..."
DIR_BUTTON_SUFFIX = "   Alterar"


def _bgr_to_photoimage(image: np.ndarray, max_size: tuple[int, int] | None = None) -> tk.PhotoImage:
    """Converte um array BGR (OpenCV) em ``tk.PhotoImage`` via PNG em memória."""
    height, width = image.shape[:2]
    if max_size is not None:
        limit_w, limit_h = max_size
        scale = min(1.0, limit_w / max(width, 1), limit_h / max(height, 1))
        if scale < 1.0:
            image = cv2.resize(
                image,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image[:, :, :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ok, encoded = cv2.imencode(".png", rgb)
    if not ok:
        raise ValueError("Não foi possível converter a imagem para exibição.")
    return tk.PhotoImage(data=encoded.tobytes())


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


class _QueueLogWriter:
    """Encaminha stdout/stderr do enroll para a fila consumida pela UI."""

    def __init__(self, events: queue.Queue, model: str) -> None:
        self.events = events
        self.model = model
        self.buffer = ""

    def write(self, value: str) -> int:
        self.buffer += value
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                self.events.put(("enroll_log", (self.model, line.rstrip())))
        return len(value)

    def flush(self) -> None:
        if self.buffer.strip():
            self.events.put(("enroll_log", (self.model, self.buffer.rstrip())))
        self.buffer = ""


def _crop_jpeg_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return b""
    return encoded.tobytes()


def _open_in_explorer(path: Path) -> None:
    """Abre a pasta no Windows Explorer, selecionando o arquivo quando houver."""
    if not path.exists():
        return
    if os.name == "nt":
        if path.is_file():
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            os.startfile(str(path))  # noqa: S606 - caminho local escolhido pelo operador
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path.parent if path.is_file() else path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)])


def _ellipsize_for_width(
    widget: tk.Misc, text: str, *, padding: int = 12,
) -> str:
    """Abrevia o texto com '…' para caber na largura atual do widget."""
    available = int(widget.winfo_width()) - padding
    if available <= 20:
        # Antes do primeiro Configure, limita a largura pedida para não estourar o layout.
        return text[:58] + "…"
    try:
        font = tkfont.Font(font=widget.cget("font"))
    except (tk.TclError, TypeError):
        return text
    if font.measure(text) <= available:
        return text
    # Preserva o prefixo da unidade (ex.: 'E:\') e o sufixo 'Alterar'.
    head = text[:3] if len(text) >= 3 and text[1:3] == ":\\" else ""
    body = text[len(head):]
    budget = max(4, available - font.measure(head + "…"))
    cut = body
    while cut and font.measure(cut) > budget:
        cut = cut[:-1]
    return f"{head}…{cut.rstrip()}"


class _ScrollFrame:
    """Container com rolagem vertical apenas quando o conteúdo não cabe."""

    def __init__(self, parent: tk.Misc, *, bg: str, height: int | None = None) -> None:
        self.frame = tk.Frame(parent, bg=bg, highlightthickness=0)
        self.canvas = tk.Canvas(self.frame, bg=bg, highlightthickness=0, bd=0, height=height)
        self.vbar = ttk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.vbar.pack_forget()
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, style="TFrame")
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self._bind_wheel(self.canvas)
        self._bind_wheel(self.inner)

    def _on_configure(self, _event: Any = None) -> None:
        try:
            bbox = self.canvas.bbox("all")
        except tk.TclError:
            return
        if bbox is None:
            return
        self.canvas.configure(scrollregion=bbox)
        canvas_h = self.canvas.winfo_height()
        if bbox[3] > canvas_h + 2:
            if not self.vbar.winfo_ismapped():
                self.vbar.pack(side="right", fill="y")
        elif self.vbar.winfo_ismapped():
            self.vbar.pack_forget()

    def _on_canvas_configure(self, event: Any) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)
        self.root_after_idle()

    def root_after_idle(self) -> None:
        try:
            self.canvas.after_idle(self._on_configure)
        except tk.TclError:
            pass

    def _bind_wheel(self, widget: tk.Misc) -> None:
        def on_wheel(event: Any) -> None:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        widget.bind("<MouseWheel>", on_wheel)


class _DirectoryButton(tk.Frame):
    """Botão que mostra a pasta atual com elipses e abre o seletor de diretório."""

    def __init__(self, parent, *, app, path_getter, on_click):
        super().__init__(parent, bg=FIELD, highlightthickness=1, highlightbackground=FIELD_BORDER, cursor="hand2")
        self.app, self.path_getter, self.on_click = app, path_getter, on_click
        icon = tk.Label(self, text="📁", bg=FIELD, fg=SELECTED, font=("Segoe UI Emoji", 10), padx=6)
        icon.pack(side="left")
        action = tk.Label(self, text="Alterar", bg=ACCENT, fg="#ffffff", font=("Segoe UI", 8, "bold"), padx=10, pady=3)
        action.pack(side="right", padx=3, pady=3)
        self.label = tk.Label(self, bg=FIELD, fg=INK, font=("Segoe UI", 9), anchor="w", width=1)
        self.label.pack(side="left", fill="x", expand=True)
        for widget in (self, icon, action, self.label):
            widget.bind("<Button-1>", lambda _e: self.on_click())
            widget.bind("<Enter>", lambda _e: (self.configure(highlightbackground=ACCENT), action.configure(bg=ACCENT_HOVER)))
            widget.bind("<Leave>", lambda _e: (self.configure(highlightbackground=FIELD_BORDER), action.configure(bg=ACCENT)))
        self.label.bind("<Configure>", lambda _e: self.refresh())
        app.dir_buttons.append(self)

    def refresh(self):
        self.label.configure(
            text=_ellipsize_for_width(self.label, str(self.path_getter()), padding=8)
        )


class _IdentityList(ttk.Frame):
    """Lista de identidades com badges #N/+N clicáveis e menu de contexto.

    Expõe a API de ``tk.Listbox`` usada pela aplicação (``get``, ``curselection``,
    ``selection_set``, ``selection_clear``, ``see``, ``activate``, ``size``), mas
    permite clicar em cada badge ``#N``/``+N`` para remover o crop da identidade.
    """

    def __init__(self, parent: tk.Misc, app: GalleryApp) -> None:
        super().__init__(parent, style="TFrame")
        self.app = app
        self.scroll = _ScrollFrame(self, bg=FIELD, height=80)
        self.scroll.frame.pack(fill="both", expand=True)
        self.inner = self.scroll.inner
        self._entries: list[tuple[str, list[tuple[str, str, int, int]]]] = []
        self._selected = -1
        self._selected_identity: str | None = None

    def _render_full(
        self,
        entries: list[tuple[str, list[tuple[str, str, int, int]]]],
        selected: str | None = None,
    ) -> None:
        """Renderiza ``(identidade, [(texto, kind, face_index, record_index), ...])``."""
        self._entries = entries
        self._selected_identity = selected
        names = [item[0] for item in entries]
        if selected in names:
            self._selected = names.index(selected)
        elif self._selected >= len(entries):
            self._selected = len(entries) - 1
        if 0 <= self._selected < len(names):
            self._selected_identity = names[self._selected]
        else:
            self._selected_identity = None

        for widget in self.inner.winfo_children():
            widget.destroy()
        if not entries:
            tk.Label(self.inner, text="Nenhuma identidade.", bg=FIELD, fg=MUTED,
                     font=("Segoe UI", 9), anchor="w", padx=8, pady=5).pack(fill="x")
            self.scroll._on_configure()
            return
        for pos, (identity, badges) in enumerate(entries):
            is_selected = pos == self._selected
            bg = "#354657" if is_selected else FIELD
            row = tk.Frame(self.inner, bg=bg, highlightthickness=0)
            row.pack(fill="x", padx=2, pady=1)
            name = tk.Label(
                row, text=identity, bg=bg, fg=INK if is_selected else MUTED,
                font=("Segoe UI", 9, "bold" if is_selected else "normal"),
                anchor="w", cursor="hand2",
            )
            name.pack(side="left", padx=(6, 4), pady=2)
            for command in (name, row):
                command.bind("<Button-1>", lambda _e, ident=identity: self._on_name(ident))
                command.bind("<Button-3>", lambda e, ident=identity: self.app._identity_context_menu(ident, e))
            for text, kind, face_index, record_index in badges:
                badge = tk.Label(
                    row, text=text, bg="#234b36" if kind == "agg" else EDIT_BG,
                    fg=SUCCESS if kind == "agg" else SELECTED,
                    font=("Segoe UI", 8, "bold"), padx=4, pady=1, cursor="hand2",
                )
                badge.pack(side="left", padx=(0, 3))
                badge.bind(
                    "<Button-1>",
                    lambda _e, ident=identity, k=kind, idx=face_index, rec=record_index:
                    self.app._on_badge_click(ident, k, idx, rec),
                )
                badge.bind("<Button-3>", lambda e, ident=identity: self.app._identity_context_menu(ident, e))
        self.scroll._on_configure()

    def _on_name(self, identity: str) -> None:
        names = [item[0] for item in self._entries]
        if identity in names:
            self._selected = names.index(identity)
            self._selected_identity = identity
            self.event_generate("<<ListboxSelect>>")
            self.app._on_identity_name_click(identity)

    def get(self, first: int | str, last: int | str | None = None) -> str | tuple[str, ...]:
        texts = [identity for identity, _ in self._entries]
        first_i = len(texts) - 1 if first == "end" else int(first)
        if first_i < 0:
            first_i = max(0, len(texts) + first_i)
        if last is None:
            return texts[first_i] if 0 <= first_i < len(texts) else ""
        last_i = len(texts) - 1 if last == "end" else int(last)
        if last_i < 0:
            last_i = max(0, len(texts) + last_i)
        return tuple(texts[max(0, first_i):last_i + 1])

    def size(self) -> int:
        return len(self._entries)

    def curselection(self) -> tuple[int, ...]:
        return (self._selected,) if 0 <= self._selected < len(self._entries) else ()

    def selection_set(self, first: int, last: int | None = None) -> None:
        if 0 <= first < len(self._entries):
            self._selected = first
            self._selected_identity = self._entries[first][0]

    def selection_clear(self, first: int = 0, last: int | None = None) -> None:
        self._selected = -1
        self._selected_identity = None

    def activate(self, index: int) -> None:
        self.selection_set(index)

    def see(self, index):
        rows = self.inner.winfo_children()
        if not 0 <= index < len(rows):
            return
        self.update_idletasks()
        canvas, total = self.scroll.canvas, self.inner.winfo_reqheight()
        row, height = rows[index], canvas.winfo_height()
        if total <= height:
            return
        if row.winfo_y() < canvas.canvasy(0):
            canvas.yview_moveto(row.winfo_y() / total)
        elif row.winfo_y() + row.winfo_height() > canvas.canvasy(0) + height:
            canvas.yview_moveto((row.winfo_y() + row.winfo_height() - height) / total)

    def render(self, entries, selected=None):
        names = [item[0] for item in entries]
        if selected in names:
            self._selected = names.index(selected)
        elif self._selected >= len(entries):
            self._selected = len(entries) - 1
        signature = repr((entries, self._selected))
        if signature == getattr(self, "_signature", None):
            return
        self._signature = signature
        self._render_full(entries, selected)


class GalleryApp:
    """Janela principal: foto em destaque, Photo Stack, identidades e atribuídos."""

    def __init__(self, root: tk.Tk, job: GalleryJob) -> None:
        self.root = root
        self.job = job
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.detection_requests: queue.Queue[Path] = queue.Queue()

        self.stop_event = getattr(job, "stop_requested", None)
        if not isinstance(self.stop_event, threading.Event):
            self.stop_event = threading.Event()
            job.stop_requested = self.stop_event  # type: ignore[attr-defined]
        self.worker: threading.Thread | None = None
        self.enrollment_worker: threading.Thread | None = None
        self.enrollment_active = False
        self.enrollment_rows: dict[str, tuple[ttk.Progressbar, tk.StringVar, ttk.Button]] = {}
        self.enrollment_log_count = 0
        self.enrollment_cancel_events: dict[str, threading.Event] = {}
        self.enrollment_cancel_all = threading.Event()

        self.queue_items: list[Path] = []
        self.current_index = -1
        self.current_path: Path | None = None
        self.current_image: np.ndarray | None = None
        self.current_faces: list[DetectedFace] = []
        self.selected_indices: set[int] = set()
        self.confidence_order: list[int] = []
        self.rank_by_index: dict[int, int] = {}
        self.assigned_face_indices: set[int] = set()
        self.ignored_face_indices: set[int] = set()
        self.faces_by_path: dict[Path, list[DetectedFace]] = {}
        self.face_photos: dict[tuple[Path, int], tk.PhotoImage] = {}
        self.main_photo: tk.PhotoImage | None = None
        self.rects_by_canvas: dict[tk.Canvas, dict[int, tuple[int, int, int, int]]] = {}

        self.view_state: dict[Path, dict[str, float]] = {}
        self.frame_edit_mode = False
        self.fullscreen_window: tk.Toplevel | None = None
        self.fullscreen_canvas: tk.Canvas | None = None
        self._drag_start: tuple[int, int] | None = None
        self._drag_origin: tuple[float, float] = (0.0, 0.0)
        self._drag_canvas: tk.Canvas | None = None

        self.stack_expanded = True  # Photo Stack sempre visível
        self.staged: dict[str, set[int]] = {}  # identidade -> índices de crop associados (não gravados)
        self._crop_user_selected = False
        self._identity_display: list[str] = []
        self._last_identity: str | None = None
        self.dir_buttons: list[_DirectoryButton] = []
        self.pending_identities: set[str] = set()
        self.assigned_records: list[dict[str, Any]] = []
        self.agg_selected: set[int] = set()
        self.agg_child_vars: dict[int, tk.IntVar] = {}
        self.agg_group_vars: dict[str, tk.IntVar] = {}
        self.agg_visible_children: dict[str, list[int]] = {}
        self.agg_expanded: dict[str, bool] = {}
        self.log_count = 0
        self.log_visible = False

        # Estado do modo Edição (reusa a mesma fila e controles das fotos pendentes).
        self.edit_mode = False
        self.edit_items: list[dict[str, Any]] = []
        self.edit_record_face: dict[int, int] = {}
        self.edit_face_by_pair: dict[tuple[str, int], int] = {}
        self.edit_identities: set[str] = set()
        self._normal_queue_items: list[Path] = []
        self._normal_current_index = -1

        self._done_announced = False
        self._finalized = False

        self._build_ui()
        self._bind_shortcuts()
        self._build_extras()
        if hasattr(job, "log_callback"):
            job.log_callback = lambda message: self.events.put(("log", message))
        self._log(f"Entrada: {job.input_dir}")
        self._log(f"Saída: {job.output_dir}")
        self._log("Iniciando detecção offline com YuNet…")
        self.job.sync_input_files()
        self._sync_queue()
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        self._start_worker()
        self.root.after(POLL_MS, self._drain_events)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        self.root.title("Face Gallery Manager")
        self.root.geometry("1360x820")
        self.root.minsize(1180, 770)
        self.root.configure(bg=BG)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Header.TFrame", background=HEADER)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=INK)
        style.configure("Card.TLabel", background=CARD, foreground=INK)
        style.configure("Header.TLabel", background=HEADER, foreground=INK)
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED)
        style.configure("Title.TLabel", background=HEADER, foreground=INK, font=("Segoe UI", 14, "bold"))
        style.configure("Status.TLabel", background=HEADER, foreground=SUCCESS, font=("Segoe UI", 9, "bold"))
        style.configure("Section.TLabel", background=CARD, foreground=INK, font=("Segoe UI", 10, "bold"))
        style.configure("TButton", font=("Segoe UI", 9), background=FIELD, foreground=INK, borderwidth=0, padding=5)
        style.map("TButton", background=[("active", "#3a4652")])
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), background=ACCENT, foreground="#ffffff", borderwidth=0, padding=6)
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
        style.configure("TProgressbar", troughcolor=FIELD, background=ACCENT, borderwidth=0, thickness=6)
        style.configure("TEntry", fieldbackground=FIELD, foreground=INK, borderwidth=1, padding=5)

        header = ttk.Frame(self.root, style="Header.TFrame", padding=(14, 7, 14, 5))
        header.pack(fill="x")
        head_row = ttk.Frame(header, style="Header.TFrame")
        head_row.pack(fill="x")
        ttk.Label(head_row, text="Face Gallery Manager", style="Title.TLabel").pack(side="left")
        self.status_var = tk.StringVar(value="Processando")
        ttk.Label(head_row, textvariable=self.status_var, style="Status.TLabel").pack(side="right")
        self.reload_progress = ttk.Progressbar(head_row, mode="indeterminate", length=110)
        self._reload_path: Path | None = None
        ttk.Label(header, text="Galerie facial - Gerenciamento de identidades", background=HEADER, foreground=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(1, 0))
        self.paths_var = tk.StringVar()
        self.paths_label = ttk.Label(header, background=HEADER, foreground=MUTED, font=("Segoe UI", 8))
        self.paths_label.pack(anchor="w", fill="x", pady=(1, 0))
        self.paths_label.bind("<Configure>", lambda _event: self._refresh_paths_label())
        self.paths_var.trace_add("write", lambda *_: self._refresh_paths_label())
        self._update_paths_var()

        # Corpo sem rolagem vertical: o canvas e as listas se ajustam à janela.
        body = ttk.Frame(self.root, style="TFrame")
        body.pack(fill="both", expand=True)
        self.gallery_body = body

        progress_head = ttk.Frame(body, padding=(14, 4, 14, 0))
        progress_head.pack(fill="x")
        self.progress_title = tk.StringVar(value="Imagem 0 de 0")
        self.progress_pct = tk.StringVar(value="0% concluído")
        ttk.Label(progress_head, textvariable=self.progress_title, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(progress_head, textvariable=self.progress_pct, foreground=MUTED, font=("Segoe UI", 9)).pack(side="right", padx=(0, 8))
        self.finish_btn = ttk.Button(progress_head, text="Finalizar", style="Accent.TButton", command=self._finish)
        self.progress = ttk.Progressbar(body, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=14, pady=(3, 3))

        counters = ttk.Frame(body, padding=(14, 0, 14, 2))
        counters.pack(fill="x")
        self.counter_vars: dict[str, tk.StringVar] = {}
        for label, key in (("Processadas", "processed"), ("Com rosto", "with_face"), ("Sem rosto", "no_face"), ("Rostos ignorados", "ignored_faces"), ("Imagens ignoradas", "ignored_images"), ("Erros", "errors"), ("Atribuídas", "assigned")):
            var = tk.StringVar(value=f"{label}: 0")
            self.counter_vars[key] = var
            ttk.Label(counters, textvariable=var, foreground=MUTED, font=("Segoe UI", 8)).pack(side="left", padx=(0, 10))
        ttk.Label(
            counters,
            text="1-9 associa crop à identidade | Del remove | ←→ imagem | ↑↓ identidade | Espaço ignorar | Enter confirmar | F11 tela cheia",
            foreground=MUTED, font=("Segoe UI", 8),
        ).pack(side="right")

        self.edit_banner = tk.Frame(body, bg=EDIT_BG, highlightthickness=1, highlightbackground=SELECTED)
        self.edit_banner_label = tk.Label(
            self.edit_banner, text="", bg=EDIT_BG, fg=SELECTED,
            font=("Segoe UI", 9, "bold"), anchor="w", padx=10, pady=4,
        )
        self.edit_banner_label.pack(fill="x")

        main = ttk.Frame(body, padding=(14, 0, 14, 4))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2, minsize=400)
        main.rowconfigure(0, weight=1)

        # Esquerda: seletor de diretório, foto em destaque, Photo Stack + preview.
        center = ttk.Frame(main, style="Card.TFrame", padding=8)
        center.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        center.rowconfigure(3, weight=1)
        center.columnconfigure(0, weight=1)

        photo_head = ttk.Frame(center, style="Card.TFrame")
        photo_head.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        ttk.Label(photo_head, text="Imagem detectada", style="Section.TLabel").pack(side="left")
        self.face_count_badge = ttk.Label(photo_head, text="", foreground=SUCCESS, font=("Segoe UI", 9, "bold"))
        self.face_count_badge.pack(side="left", padx=8)
        ttk.Button(photo_head, text="Tela cheia (F11)", command=self._toggle_fullscreen).pack(side="right", padx=(3, 0))
        self.frame_edit_btn = ttk.Button(photo_head, text="Editar enquadramento", command=self._toggle_frame_edit_mode)
        self.frame_edit_btn.pack(side="right", padx=(3, 0))
        ttk.Button(photo_head, text="Ajustar", command=self._reset_framing).pack(side="right", padx=(3, 0))

        self.photo_dir_btn = _DirectoryButton(
            center, app=self, path_getter=lambda: self.job.input_dir, on_click=self._change_input_dir,
        )
        self.photo_dir_btn.grid(row=1, column=0, sticky="ew", pady=(0, 2))

        self.framing_hint = tk.Label(
            center, text="", bg=CARD, fg=SELECTED, font=("Segoe UI", 8), anchor="w",
        )
        self.framing_hint.grid(row=2, column=0, sticky="ew")

        # Altura mínima pequena; o grid expande o canvas ao espaço livre disponível.
        self.canvas = tk.Canvas(
            center, bg=PHOTO_BG, highlightthickness=1, highlightbackground=BORDER,
            height=100, takefocus=1,
        )
        self.canvas.grid(row=3, column=0, sticky="nsew", pady=(0, 2))
        self._bind_photo_canvas(self.canvas)
        self.canvas.bind("<Configure>", lambda _event: self.root.after_idle(self._render_photo))
        self.root.after_idle(self._focus_photo)

        meta = ttk.Frame(center, style="Card.TFrame")
        meta.grid(row=4, column=0, sticky="ew", pady=(1, 2))
        self.photo_dims = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_dims.pack(side="left")
        self.photo_name = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_name.pack(side="right")

        stack_zone = ttk.Frame(center, style="Card.TFrame")
        stack_zone.grid(row=5, column=0, sticky="ew", pady=(2, 0))
        stack_head = ttk.Frame(stack_zone, style="Card.TFrame")
        stack_head.pack(fill="x", pady=(0, 2))
        ttk.Label(stack_head, text="Photo Stack", style="Section.TLabel").pack(side="left")
        ttk.Label(stack_head, text="Sempre visível · 1-9 associa o crop à identidade selecionada", style="Muted.TLabel").pack(side="left", padx=8)
        ttk.Label(stack_head, text="Preview do recorte alinhado", style="Section.TLabel").pack(side="right")

        stack_row = tk.Frame(stack_zone, bg=CARD)
        stack_row.pack(fill="x")
        stack_row.columnconfigure(0, weight=1)
        stack_row.columnconfigure(1, weight=0)
        self.stack_frame = tk.Frame(stack_row, bg=CARD)
        self.stack_frame.grid(row=0, column=0, sticky="nsew")

        preview = tk.Frame(stack_row, bg=CARD, highlightthickness=1, highlightbackground=FIELD_BORDER, width=200)
        preview.grid(row=0, column=1, sticky="ns", padx=(6, 0))
        preview.pack_propagate(False)
        self.preview_box = tk.Frame(preview, bg=CARD)
        self.preview_box.pack(fill="x", pady=(4, 2))
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_info = tk.Label(
            preview, text="Selecione um crop para ver o recorte.", bg=CARD, fg=MUTED,
            font=("Segoe UI", 8), anchor="w", justify="left", wraplength=190,
        )
        self.preview_info.pack(fill="x", pady=(0, 4))
        self._render_stack()
        self._render_preview()

        # Direita: identidades e grafo de atribuídos.
        side = ttk.Frame(main, style="Card.TFrame", padding=10)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(2, weight=1)
        side.rowconfigure(7, weight=2)
        side.columnconfigure(0, weight=1)

        ttk.Label(side, text="Identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(side, textvariable=self.search_var)
        self.search_entry.grid(row=1, column=0, sticky="ew", pady=(3, 3))
        self._set_entry_placeholder(self.search_entry, self.search_var, SEARCH_PLACEHOLDER)

        list_frame = ttk.Frame(side, style="Card.TFrame")
        list_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 4))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.identity_list = _IdentityList(list_frame, self)
        self.identity_list.grid(row=0, column=0, sticky="nsew")
        self.identity_list.bind("<<ListboxSelect>>", self._on_identity_selected)
        self.search_var.trace_add("write", lambda *_: self._refresh_identities())

        form = ttk.Frame(side, style="Card.TFrame")
        form.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        form.columnconfigure(0, weight=1)
        ttk.Label(form, text="Nova identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 3))
        self.new_identity_var = tk.StringVar()
        self.new_identity_entry = ttk.Entry(form, textvariable=self.new_identity_var)
        self.new_identity_entry.grid(row=1, column=0, sticky="ew", pady=(0, 3))
        self._set_entry_placeholder(self.new_identity_entry, self.new_identity_var, NEW_IDENTITY_PLACEHOLDER)
        ttk.Label(form, text="1 campo: 'thiago souza silva' -> Thiago_Souza_Silva (sem limite de sobrenomes)", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=(0, 3))
        ttk.Button(form, text="Criar identidade", style="Accent.TButton", command=self._create_identity).grid(row=3, column=0, sticky="ew")

        # Grafo de atribuídos com busca, seleção em árvore e "Selecionar Diretório".
        agg_head = ttk.Frame(side, style="Card.TFrame")
        agg_head.grid(row=4, column=0, sticky="ew", pady=(3, 1))
        agg_head.columnconfigure(2, weight=1)
        ttk.Label(agg_head, text="Atribuídos", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.assigned_count = ttk.Label(agg_head, text="0", style="Muted.TLabel")
        self.assigned_count.grid(row=0, column=1, sticky="e", padx=(4, 4))
        self.agg_dir_btn = _DirectoryButton(
            agg_head, app=self, path_getter=lambda: self.job.output_dir, on_click=self._change_output_dir,
        )
        self.agg_dir_btn.grid(row=0, column=2, sticky="ew")

        self.agg_search_var = tk.StringVar()
        self.agg_search_entry = ttk.Entry(side, textvariable=self.agg_search_var)
        self.agg_search_entry.grid(row=5, column=0, sticky="ew", pady=(2, 3))
        self._set_entry_placeholder(self.agg_search_entry, self.agg_search_var, AGG_SEARCH_PLACEHOLDER)
        self.agg_search_var.trace_add("write", lambda *_: self._refresh_assignments())

        agg_tools = ttk.Frame(side, style="Card.TFrame")
        agg_tools.grid(row=6, column=0, sticky="ew", pady=(0, 3))
        self.select_all_btn = ttk.Button(agg_tools, text="Selecionar todos", command=self._select_all_agg)
        self.select_all_btn.pack(side="left")

        agg_scroll = _ScrollFrame(side, bg=FIELD, height=100)
        agg_scroll.frame.grid(row=7, column=0, sticky="nsew")
        self.graph_frame = agg_scroll.inner

        abtns = ttk.Frame(side, style="Card.TFrame")
        abtns.grid(row=8, column=0, sticky="ew", pady=(5, 0))
        abtns.columnconfigure(0, weight=1, uniform="agg_actions")
        abtns.columnconfigure(1, weight=1, uniform="agg_actions")
        self.edit_assigned_btn = ttk.Button(abtns, text="Editar selecionados", style="Accent.TButton", command=self._start_edit_mode)
        self.edit_assigned_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.unassign_btn = ttk.Button(abtns, text="Desagregar", command=self._unassign_selected)
        self.unassign_btn.grid(row=0, column=1, sticky="ew")

        # Ações sempre visíveis (fora da área rolável).
        actions = ttk.Frame(self.root, padding=(16, 5, 16, 5))
        self.gallery_footer_actions = actions
        actions.pack(fill="x")
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.ignore_btn = ttk.Button(actions, text="Ignorar (Espaço)", command=self._ignore_current)
        self.ignore_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.assign_btn = ttk.Button(actions, text="Confirmar identidade (Enter)", style="Accent.TButton", command=self._confirm)
        self.assign_btn.grid(row=0, column=1, sticky="ew")
        nav = ttk.Frame(actions)
        nav.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Button(nav, text="◀ Anterior", command=self._prev_photo).pack(side="left")
        ttk.Button(nav, text="Próxima ▶", command=self._next_photo).pack(side="left", padx=6)
        self.nav_label = ttk.Label(nav, text="0 / 0", foreground=MUTED, font=("Segoe UI", 9))
        self.nav_label.pack(side="left", padx=6)
        self.cancel_edit_btn = ttk.Button(nav, text="Cancelar edição", command=self._exit_edit_mode)
        self.cancel_edit_btn.pack(side="right")

        # Logs recolhíveis por seta (começa fechado, sempre visível).
        log_panel = ttk.Frame(self.root, padding=(16, 0, 16, 6))
        self.gallery_footer_logs = log_panel
        log_panel.pack(fill="x")
        self.log_toggle = tk.Button(
            log_panel, text="▸ Logs do processamento (0)", command=self._toggle_logs,
            bg=BG, fg=INK, activebackground=BG, activeforeground=INK,
            font=("Segoe UI", 9, "bold"), relief="flat", anchor="w", highlightthickness=0,
        )
        self.log_toggle.pack(fill="x")
        self.log_frame = tk.Frame(log_panel, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        self.log_text = tk.Text(self.log_frame, height=6, bg=CARD, fg=INK, font=("Consolas", 9), wrap="word", relief="flat", highlightthickness=0)
        log_scroll = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set, state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        log_scroll.pack(side="right", fill="y", pady=6)
        self.log_frame.pack_forget()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ----------------------------------------------------------------- Helpers

    @staticmethod
    def _set_entry_placeholder(entry: ttk.Entry, var: tk.StringVar, placeholder: str) -> None:
        def on_in(_event: Any) -> None:
            if var.get() == placeholder:
                entry.delete(0, "end")
        def on_out(_event: Any) -> None:
            if not var.get().strip():
                var.set(placeholder)
        if not var.get():
            var.set(placeholder)
        entry.bind("<FocusIn>", on_in)
        entry.bind("<FocusOut>", on_out)

    def _search_active(self) -> bool:
        focused = self.root.focus_get()
        return isinstance(focused, (tk.Entry, ttk.Entry, tk.Text)) or focused in (
            self.search_entry, self.new_identity_entry, self.agg_search_entry,
        )

    def _focus_photo(self) -> None:
        """Devolve o foco à foto para que 1-9, Espaço e Enter ajam sobre os rostos."""
        try:
            self.canvas.focus_set()
        except tk.TclError:
            self.root.focus_set()

    def _update_paths_var(self) -> None:
        self.paths_var.set(f"Entrada: {self.job.input_dir}  |  Saida: {self.job.output_dir}")
        for button in self.dir_buttons:
            button.refresh()

    def _refresh_paths_label(self) -> None:
        text = self.paths_var.get()
        self.paths_label.configure(text=_ellipsize_for_width(self.paths_label, text, padding=30))

    def _log(self, message):
        self.log_lines = (self.log_lines + [f"[{_timestamp()}] {message}"])[-MAX_LOGS:]
        self.log_count = len(self.log_lines)
        self._render_logs()

    def _update_log_toggle(self) -> None:
        arrow = "▾" if self.log_visible else "▸"
        self.log_toggle.configure(text=f"{arrow} Logs do processamento ({self.log_count})")

    def _toggle_logs(self) -> None:
        self.log_visible = not self.log_visible
        if self.log_visible:
            self.log_frame.pack(fill="x", pady=(4, 0))
        else:
            self.log_frame.pack_forget()
        self._update_log_toggle()

    def _change_output_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Escolher pasta da galeria (atribuídos)", initialdir=str(self.job.output_dir))
        if not chosen:
            return
        self._switch_job(self.job.input_dir, Path(chosen))

    def _change_input_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Escolher pasta de imagens para detectar", initialdir=str(self.job.input_dir))
        if not chosen:
            return
        self._switch_job(Path(chosen), self.job.output_dir)

    def _switch_job(self, input_dir: Path, output_dir: Path) -> None:
        """Recria o job e reinicia o detector sem fechar a janela."""
        if self.edit_mode:
            self._exit_edit_mode()
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2.0)
        self.stop_event = threading.Event()
        self.detection_requests = queue.Queue()
        from src.gallery_builder import GalleryJob

        self.job = GalleryJob(
            input_dir=input_dir,
            output_dir=output_dir,
            detector_path=self.job.detector_path,
            score_threshold=self.job.score_threshold,
            det_size=self.job.det_size,
            max_side=self.job.max_side,
            retry_errors=self.job.retry_errors,
        )
        self.job.stop_requested = self.stop_event
        self.job.log_callback = lambda message: self.events.put(("log", message))
        self.queue_items.clear()
        self.current_index = -1
        self.current_path = None
        self.current_image = None
        self.current_faces = []
        self.selected_indices.clear()
        self.staged.clear()
        self._crop_user_selected = False
        self.assigned_face_indices.clear()
        self.ignored_face_indices.clear()
        self.agg_selected.clear()
        self.faces_by_path.clear()
        self.face_photos.clear()
        self.view_state.clear()
        self.pending_identities.clear()
        self._done_announced = False
        self.job.sync_input_files()
        self._update_paths_var()
        self._log(f"Diretório alterado. Entrada: {input_dir} | Saída: {output_dir}")
        self._sync_queue()
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        self._start_worker()

    # ------------------------------------------------------------- Shortcuts

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Left>", self._key_prev)
        self.root.bind("<Right>", self._key_next)
        self.root.bind("<Up>", self._key_identity_up)
        self.root.bind("<Down>", self._key_identity_down)
        self.root.bind("<space>", self._key_space)
        self.root.bind("<Return>", self._key_enter)
        self.root.bind("<Escape>", self._key_escape)
        self.root.bind("<Delete>", self._key_delete)
        self.root.bind("<F11>", self._key_fullscreen)
        self.root.bind("<Control-0>", self._key_reset_framing)
        for key in ("<plus>", "<KP_Add>", "<minus>", "<KP_Subtract>"):
            self.root.bind(key, self._key_zoom)
        for n in range(1, 10):
            # Apenas linha superior QWERTY ('1'..'9'); numpad usa 'KP_1'..'KP_9'.
            self.root.bind(str(n), lambda _e, i=n - 1: self._key_number(i))
            self.root.bind(f"<Shift-{n}>", lambda _e, i=n - 1: self._key_select_rank(i, additive=True))
        for entry in (self.search_entry, self.agg_search_entry, self.new_identity_entry):
            entry.bind("<Escape>", lambda _e: self._focus_photo())

    def _key_number(self, rank: int) -> str | None:
        if self._search_active():
            return None
        self._on_rank_key(rank)
        return "break"

    def _key_select_rank(self, event: Any, rank: int, *, additive: bool = False) -> str | None:
        if self._search_active():
            return None
        self._select_face_by_confidence_rank(rank, additive=additive)
        return "break"

    def _key_prev(self, event: Any) -> str | None:
        if self._search_active():
            return None
        self._prev_photo()
        return "break"

    def _key_next(self, event: Any) -> str | None:
        if self._search_active():
            return None
        self._next_photo()
        return "break"

    def _key_identity_up(self, event):
        return self._key_identity(-1)

    def _key_identity_down(self, event):
        return self._key_identity(1)

    def _key_identity(self, delta):
        if isinstance(self.root.focus_get(), tk.Text):
            return None
        self._move_identity_selection(delta)
        return "break"

    def _key_space(self, event: Any) -> str | None:
        if self._search_active() and not self.edit_mode:
            return None
        self._ignore_current()
        return "break"

    def _key_enter(self, event: Any) -> str | None:
        if self.edit_mode:
            focused = self.root.focus_get()
            if isinstance(focused, (tk.Text, tk.Entry, ttk.Entry)):
                return None
            if isinstance(focused, (tk.Button, ttk.Button)) and focused is not self.assign_btn:
                return None
            self._save_edit()
            return "break"
        focused = self.root.focus_get()
        if isinstance(focused, tk.Text):
            return None
        if focused is self.new_identity_entry:
            self._create_identity()
            return "break"
        if isinstance(focused, (tk.Button, ttk.Button)) and focused is not self.assign_btn:
            return None  # Enter aciona o botão com foco; não dispara confirmação extra
        self._confirm()
        if focused in (self.search_entry, self.agg_search_entry):
            self._focus_photo()
        return "break"

    def _key_escape(self, event):
        if self.fullscreen_window is not None:
            self._close_fullscreen()
        elif self.edit_mode:
            self._cancel_edit()
        else:
            self._focus_photo()
        return "break"

    def _key_delete(self, event: Any) -> str | None:
        if self._search_active() and not self.edit_mode:
            return None
        self._delete_selected_crop()
        return "break"

    def _key_fullscreen(self, event: Any) -> str | None:
        if self.fullscreen_window is not None:
            self._close_fullscreen()
        else:
            self._toggle_fullscreen()
        return "break"

    def _key_reset_framing(self, event: Any) -> str | None:
        self._reset_framing()
        return "break"

    def _key_zoom(self, event: Any) -> str | None:
        if not self.frame_edit_mode or self._search_active():
            return None
        factor = 1.15 if "Add" in event.keysym or "plus" in event.keysym else 1.0 / 1.15
        self._adjust_zoom(factor)
        return "break"

    def _ordered_face_indices(self) -> list[int]:
        """Ordem por confiança sempre válida para ``current_faces``."""
        n = len(self.current_faces)
        valid = [i for i in self.confidence_order if 0 <= i < n]
        if len(valid) != n or len(set(valid)) != n:
            valid = sorted(range(n), key=lambda i: self.current_faces[i].det_score, reverse=True)
            self.confidence_order = valid
            self.rank_by_index = {idx: rank + 1 for rank, idx in enumerate(valid)}
        return valid

    def _select_face_by_confidence_rank(self, rank: int, *, additive: bool = False) -> None:
        """Shift+1..9: soma à seleção apenas para inspeção (sem associar)."""
        ordered = self._ordered_face_indices()
        if rank >= len(ordered):
            return
        idx = ordered[rank]
        if additive:
            if idx in self.selected_indices:
                self.selected_indices.remove(idx)
            else:
                self.selected_indices.add(idx)
        else:
            self.selected_indices = {idx}
        self._show_current()

    def _move_identity_selection(self, delta):
        size = self.identity_list.size()
        if not size:
            return
        current = self.identity_list.curselection()
        index = max(0, min(size - 1, (current[0] if current else 0) + delta))
        identity = self.identity_list.get(index)
        if self._typed_identity():
            self._clear_new_identity_field()
        self._last_identity = identity
        self.identity_list.selection_set(index)
        self._refresh_identities()
        self.identity_list.see(index)

    # ------------------------------------------------------------- Identity

    def _identity_options(self) -> list[str]:
        identities = set(self.job.identities()) | self.pending_identities | set(self.staged)
        typed = self._typed_identity()
        if typed:
            identities.add(typed)
        return sorted(identities)

    def _typed_identity(self) -> str | None:
        raw = self.new_identity_var.get().strip()
        if not raw or raw == NEW_IDENTITY_PLACEHOLDER:
            return None
        from src.gallery_builder import normalize_identity

        try:
            return normalize_identity(raw)
        except ValueError:
            return None

    def _chosen_identity(self) -> str | None:
        typed = self._typed_identity()
        if typed:
            return typed
        selection = self.identity_list.curselection()
        if selection:
            return self.identity_list.get(selection[0])
        return None

    def _selected_identity_value(self) -> str | None:
        selection = self.identity_list.curselection()
        return self.identity_list.get(selection[0]) if selection else None

    def _identity_active_records(self, identity: str) -> list[dict[str, Any]]:
        from src.gallery_builder import identity_key

        key = identity_key(identity)
        return [
            record for record in self.job.list_assignments(include_unassigned=False)
            if identity_key(str(record.get("identity", ""))) == key
        ]

    def _identity_badges(self, identity: str) -> list[tuple[str, str, int, int]]:
        """Badges ``#N`` (atribuído/gravado) e ``+N`` (associado/pendente) da foto atual."""
        if self.current_path is None:
            return []
        from src.gallery_builder import identity_key

        key = self.job._relative_key(self.current_path)
        identity_norm = identity_key(identity)
        badges: dict[tuple[int, str], tuple[str, str, int, int]] = {}
        for record in self.job.list_assignments(include_unassigned=False):
            if identity_key(str(record.get("identity", ""))) != identity_norm:
                continue
            if str(record.get("source_path", "")) != key:
                continue
            face_index = int(record.get("face_index", -1))
            if not (0 <= face_index < len(self.current_faces)):
                continue
            rank = self.rank_by_index.get(face_index, face_index + 1)
            badges[(rank, "agg")] = (f"#{rank}", "agg", face_index, int(record["index"]))
        for face_index in sorted(self.staged.get(identity, set())):
            if not (0 <= face_index < len(self.current_faces)):
                continue
            if any(b[2] == face_index and b[1] == "agg" for b in badges.values()):
                continue
            rank = self.rank_by_index.get(face_index, face_index + 1)
            badges[(rank, "staged")] = (f"+{rank}", "staged", face_index, -1)
        return [badges[k] for k in sorted(badges)]

    def _refresh_identities(self) -> None:
        identities = self._identity_options()
        query = self.search_var.get().strip()
        if query == SEARCH_PLACEHOLDER:
            query = ""
        query_norm = query.casefold().replace("_", " ").strip()
        if query_norm:
            qtokens = [t for t in query_norm.split() if t]
            filtered = [i for i in identities if all(t in i.casefold().replace("_", " ") for t in qtokens)]
            identities_to_show = filtered or identities
        else:
            identities_to_show = identities

        keep = self._last_identity or self._chosen_identity()
        self._identity_display = identities_to_show
        self._last_identity = keep if keep in identities_to_show else (identities_to_show[0] if identities_to_show else None)
        self.identity_list.render(
            [(identity, self._identity_badges(identity)) for identity in identities_to_show],
            selected=self._last_identity,
        )

    def _create_identity(self) -> None:
        """Valida e mostra a identidade na lista, sem gravar recortes."""
        raw = self.new_identity_var.get().strip()
        from src.gallery_builder import identity_key, normalize_identity

        try:
            identity = normalize_identity(raw)
        except ValueError as error:
            self._log(f"Identidade inválida: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        existing = self.job.identities()
        if any(name != identity and identity_key(name) == identity_key(identity) for name in existing):
            messagebox.showwarning(
                "Identidade inválida",
                f"Já existe a identidade '{identity}'. Selecione-a na lista para não dividir a pessoa.",
            )
            return
        self.pending_identities.add(identity)
        self._clear_new_identity_field()
        self._last_identity = identity
        self._log(f"Identidade criada nas opções: {identity} (aguardando confirmação de fotos)")
        self._select_identity(identity)
        self._focus_photo()
        self._refresh_counters()

    def _on_identity_selected(self, _event: Any = None) -> None:
        self._last_identity = self._selected_identity_value()

    def _on_identity_name_click(self, identity: str) -> None:
        previous = getattr(self, "_last_identity", None)
        self.root.after_idle(self._clear_new_identity_field)
        if self._crop_user_selected and self.selected_indices and identity != previous:
            for face_index in sorted(self.selected_indices):
                self._stage_crop(identity, face_index, quiet=True)
            self._log(f"Crop(s) {sorted(self.selected_indices)} associado(s) a {identity} (pendente)")
            self._crop_user_selected = False
        self._last_identity = identity
        self._focus_photo()
        self._refresh_identities()

    def _on_rank_key(self, rank: int) -> None:
        """1..9: escolhe/associa o crop ``#N`` à identidade selecionada (sem trocar de um por outro)."""
        ordered = self._ordered_face_indices()
        if rank >= len(ordered):
            return
        face_index = ordered[rank]
        identity = self._chosen_identity()
        if identity:
            self._stage_crop(identity, face_index)
        else:
            self.selected_indices = {face_index}
            self._crop_user_selected = True
            self._show_current()

    def _stage_crop(self, identity: str, face_index: int, *, quiet: bool = False) -> None:
        """Associa (sem gravar) um crop da imagem atual a uma identidade."""
        from src.gallery_builder import normalize_identity

        if not (0 <= face_index < len(self.current_faces)):
            return
        try:
            identity = normalize_identity(identity)
        except ValueError:
            return
        self.pending_identities.add(identity)
        self.staged.setdefault(identity, set()).add(face_index)
        self.selected_indices = {face_index}
        if not quiet:
            rank = self.rank_by_index.get(face_index, face_index + 1)
            self._log(f"Associado (pendente): #{rank} -> {identity} (confirmar com Enter)")
        self._focus_photo()
        self._refresh_identities()
        self._show_current()
        self._refresh_counters()

    def _on_crop_click(self, face_index: int) -> None:
        """Clique num crop: associa à identidade já selecionada (ou guarda para a próxima)."""
        if not (0 <= face_index < len(self.current_faces)):
            return
        if face_index in self.ignored_face_indices:
            self._log("Crop ignorado; não é possível associá-lo.")
            return
        self._crop_user_selected = True
        identity = self._chosen_identity()
        if identity:
            self._stage_crop(identity, face_index)
        else:
            self.selected_indices = {face_index}
            self._show_current()

    def _remove_crop_from_identity(
        self, identity: str, face_index: int, record_index: int = -1, *, quiet: bool = False,
    ) -> bool:
        """Remove um crop associado (pendente) ou atribuído (gravado) da identidade."""
        from src.gallery_builder import identity_key

        removed = False
        staged_set = self.staged.get(identity)
        if staged_set is not None and face_index in staged_set:
            staged_set.discard(face_index)
            removed = True
            if not staged_set:
                self.staged.pop(identity, None)
            if not quiet:
                rank = self.rank_by_index.get(face_index, face_index + 1)
                self._log(f"Associação pendente removida: +{rank} de {identity}")
        if not removed and record_index >= 0:
            records = self.job.list_assignments(include_unassigned=False)
            match = next(
                (item for item in records
                 if int(item["index"]) == record_index
                 and identity_key(str(item.get("identity", ""))) == identity_key(identity)),
                None,
            )
            if match is None:
                match = next(
                    (item for item in records
                     if str(item.get("source_path", "")) == (self.job._relative_key(self.current_path) if self.current_path else "")
                     and int(item.get("face_index", -1)) == face_index
                     and identity_key(str(item.get("identity", ""))) == identity_key(identity)),
                    None,
                )
            if match is not None:
                try:
                    self.job.unassign(int(match["index"]), delete_crop=True)
                except (ValueError, OSError) as error:
                    self._log(f"Falha ao remover crop atribuído: {error}")
                    return False
                self.assigned_face_indices.discard(face_index)
                self._sync_queue(add_paths=[self._source_path_for_record(match)])
                removed = True
                if not quiet:
                    rank = self.rank_by_index.get(face_index, face_index + 1)
                    self._log(f"Crop atribuído removido: #{rank} de {identity}; imagem devolvida à revisão")
        if removed:
            self._refresh_identities()
            self._refresh_assignments()
            self._refresh_counters()
            self._show_current()
        return removed

    def _on_badge_click(self, identity: str, kind: str, face_index: int, record_index: int) -> None:
        """Clicar no badge ``#N``/``+N`` remove o crop daquela identidade."""
        self._remove_crop_from_identity(identity, face_index, record_index)

    def _delete_selected_crop(self):
        identity = self._chosen_identity()
        if not identity:
            self._log("Selecione uma identidade antes de usar Del.")
            return
        pending = self.staged.get(identity)
        if pending:
            for face in list(pending & self.selected_indices) or [max(pending)]:
                self._remove_crop_from_identity(identity, face)
        elif self._identity_active_records(identity):
            if self.edit_mode:
                # Em modo edição o DEL desagrega somente o registro selecionado
                # no grafo, sem apagar toda a identidade.
                selected = self._selected_assignment_indices()
                targets = selected or [int(r["index"]) for r in self._identity_active_records(identity)]
                for idx in targets:
                    if self._edit_record_matches_current(idx):
                        self.job.unassign(idx, delete_crop=True)
                        self.edit_items = [r for r in self.edit_items if int(r["index"]) != idx]
                        self.edit_record_face.pop(idx, None)
                        self.agg_selected.discard(idx)
                self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
                self.job.save_manifest()
                self._refresh_edit_records()
                self._refresh_assignments()
                self._refresh_counters()
                self._show_current()
                return
            total = len(self._identity_active_records(identity))
            if messagebox.askyesno("Apagar atribuídos",
                                   f"Tem certeza que deseja apagar TODOS os {total} atribuídos de '{identity}'?"):
                self._remove_all_crops_from_identity(identity)
        elif messagebox.askyesno("Excluir identidade", f"'{identity}' não tem crops. Excluir a identidade?"):
            self._remove_identity(identity)

    def _remove_all_crops_from_identity(self, identity: str, *, assigned: bool = True) -> None:
        """Remove todos os crops pendentes e (se pedido) atribuídos da identidade."""
        self.staged.pop(identity, None)
        if assigned:
            for record in self._identity_active_records(identity):
                try:
                    self.job.unassign(int(record["index"]), delete_crop=True)
                    self._sync_queue(add_paths=[self._source_path_for_record(record)])
                except (ValueError, OSError) as error:
                    self._log(f"Falha ao desagregar {identity}: {error}")
        self._log(f"Removidos todos os crops {'associados e atribuídos' if assigned else 'associados'} de {identity}")
        if assigned:
            self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
            self.job.save_manifest()
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        self._show_current()

    def _remove_identity(self, identity: str) -> None:
        try:
            self.job.remove_identity(identity)
        except ValueError as error:
            self._log(f"Não foi possível excluir identidade: {error}")
            messagebox.showwarning("Excluir identidade", str(error))
            return
        self.pending_identities.discard(identity)
        self.staged.pop(identity, None)
        self._log(f"Identidade excluída: {identity}")
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()

    def _identity_context_menu(self, identity: str, event: Any) -> None:
        """Menu de botão direito na identidade com ações conforme os crops existentes."""
        self._select_identity(identity)
        staged_set = self.staged.get(identity, set())
        agg_records = self._identity_active_records(identity)
        menu = tk.Menu(
            self.root, tearoff=0, bg=FIELD, fg=INK,
            activebackground=ACCENT, activeforeground="#ffffff",
        )
        menu.add_command(
            label="Remover todos associados",
            state="normal" if staged_set else "disabled",
            command=lambda: self._remove_all_crops_from_identity(identity, assigned=False),
        )
        menu.add_command(
            label="Remover todos crops associados e atribuídos",
            state="normal" if (staged_set or agg_records) else "disabled",
            command=lambda: self._remove_all_crops_from_identity(identity, assigned=True),
        )
        menu.add_command(
            label="Remover identidade",
            state="normal" if not (staged_set or agg_records) else "disabled",
            command=lambda: self._remove_identity(identity),
        )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _select_identity(self, identity: str) -> None:
        self.root.after_idle(self._clear_new_identity_field)
        names = self._identity_display
        if identity in names:
            idx = names.index(identity)
            self.identity_list.selection_clear(0, "end")
            self.identity_list.selection_set(idx)
            self.identity_list.see(idx)
        self._last_identity = identity
        self._refresh_identities()

    def _refresh_counters(self):
        _files, lists = self._lists()
        active = "editing" if self.edit_mode else self.list_mode
        titles = {"processed": "Processadas", "with_face": "Com rosto", "editing": "Editando",
                  "no_face": "Sem rosto", "ignored_faces": "Rostos ignorados", "ignored_images": "Imagens ignoradas",
                  "errors": "Erros", "assigned": "Atribuídas"}
        for key, title in titles.items():
            count = len(self.job.list_ignored()["faces"]) if key == "ignored_faces" else len(lists[key])
            self.counter_vars[key].set(f"{title}: {count}")
            self.tabs[key].configure(
                background=ACCENT if key == active else BG,
                foreground="#ffffff" if key == active else MUTED,
                font=("Segoe UI", 9, "bold" if key == active else "normal"))
        if self.edit_mode:
            done, total, label = len(self.edit_done), self.edit_total, "Resolvidos"
        else:
            done, total, label = len(lists["assigned"]), len(_files), "Atribuídas"
        pct = 100 * done / total if total else 0
        self.progress["value"] = pct
        self.progress_title.set(f"{label}: {done} de {total}  |  Lista: {titles[active]}")
        self.progress_pct.set(f"{int(pct)}% concluído")
        finished = bool(_files) and len(lists["processed"]) == len(_files) and not self.job.pending_review_count()
        if self._reload_path is None:
            self.status_var.set("EDITANDO" if self.edit_mode else "Concluído" if finished else "Processando")
        if finished and not self.edit_mode and not self._finalized:
            self.finish_btn.pack(side="right", padx=(0, 8))
        else:
            self.finish_btn.pack_forget()

    # ----------------------------------------------------- Grafo de atribuídos

    def _refresh_assignments(self) -> None:
        self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
        items = self.job.list_assignments(include_unassigned=False) if hasattr(self.job, "list_assignments") else []
        self.assigned_records = items
        query = self.agg_search_var.get().strip()
        if query == AGG_SEARCH_PLACEHOLDER:
            query = ""
        qtokens = [t for t in query.casefold().replace("_", " ").replace("-", " ").split() if t]

        groups: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            identity = str(item.get("identity", ""))
            source = str(item.get("source_path", ""))
            crop = str(item.get("saved_path", ""))
            haystack = " ".join((identity, source, crop)).casefold().replace("_", " ").replace("-", " ")
            if qtokens and not all(t in haystack for t in qtokens):
                continue
            groups.setdefault(identity, []).append(item)
        self.assigned_count.configure(text=str(len(items)))
        self._render_graph(groups)

    def _render_graph_full(self, groups: dict[str, list[dict[str, Any]]]) -> None:
        for widget in self.graph_frame.winfo_children():
            widget.destroy()
        self.agg_child_vars.clear()
        self.agg_group_vars.clear()
        self.agg_visible_children.clear()
        valid_indices = {int(item["index"]) for item in self.assigned_records}
        self.agg_selected.intersection_update(valid_indices)
        self.edit_banner.pack_forget()

        if self.edit_mode:
            identities = ", ".join(sorted(self.edit_identities)) or "selecionados"
            self.edit_banner_label.configure(
                text=(
                    f"EDITANDO {identities}: {len(self.edit_items)} item(ns) do grafo no fluxo de revisao. "
                    "Escolha a identidade e pressione Enter para salvar, ou Cancelar edição."
                )
            )
            self.edit_banner.pack(fill="x", padx=16, pady=(5, 0))
            self.assign_btn.configure(text="Salvar edição (Enter)")
            self.cancel_edit_btn.pack(side="right")
            self.edit_assigned_btn.configure(text="Editar selecionados", state="disabled")
        else:
            self.assign_btn.configure(text="Confirmar identidade (Enter)")
            self.cancel_edit_btn.pack_forget()
            self.edit_assigned_btn.configure(text="Editar selecionados", state="normal")
        self.ignore_btn.configure(state="normal")

        if not groups:
            tk.Label(self.graph_frame, text="Nenhum atribuído para mostrar.", bg=FIELD, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=8, pady=6)
            self._update_select_all_label()
            return

        for identity in sorted(groups):
            children = groups[identity]
            expanded = self.agg_expanded.get(identity, True)
            indices = [int(item["index"]) for item in children]
            self.agg_visible_children[identity] = indices
            group_var = tk.IntVar(value=0)
            self.agg_group_vars[identity] = group_var

            row = tk.Frame(self.graph_frame, bg=FIELD)
            row.pack(fill="x", padx=4, pady=(3, 0))
            toggle = tk.Label(row, text="▾" if expanded else "▸", bg=FIELD, fg=MUTED, font=("Segoe UI", 8), cursor="hand2", width=2)
            toggle.pack(side="left")
            toggle.bind("<Button-1>", lambda _e, ident=identity: self._toggle_graph_group(ident))
            cb = tk.Checkbutton(
                row, variable=group_var, tristatevalue=2, bg=FIELD, activebackground=FIELD,
                selectcolor=FIELD_BORDER, fg=INK, highlightthickness=0, bd=0,
                command=lambda ident=identity: self._on_agg_group_toggle(ident),
            )
            cb.pack(side="left", padx=(0, 4))
            tag = "  [EM EDIÇÃO]" if self.edit_mode and identity in self.edit_identities else ""
            staged_badges = "  " + " ".join(
                f"+{self.rank_by_index.get(i, i + 1)}" for i in sorted(self.staged.get(identity, set()))
            ) if self.staged.get(identity) else ""
            name_label = tk.Label(
                row, text=f"{identity} ({len(children)}){staged_badges}{tag}", bg=FIELD,
                fg=SELECTED if tag or staged_badges else INK, font=("Segoe UI", 9, "bold"),
                anchor="w", cursor="hand2",
            )
            name_label.pack(side="left", fill="x", expand=True)
            name_label.bind("<Button-1>", lambda _e, ident=identity: self._toggle_graph_group_selection(ident))
            name_label.bind("<Button-3>", lambda e, ident=identity: self._identity_context_menu(ident, e))

            if expanded:
                for pos, item in enumerate(children):
                    idx = int(item["index"])
                    child_var = tk.IntVar(value=1 if idx in self.agg_selected else 0)
                    self.agg_child_vars[idx] = child_var
                    child = tk.Frame(self.graph_frame, bg=FIELD)
                    child.pack(fill="x", padx=4)
                    connector = "└──" if pos == len(children) - 1 else "├──"
                    tk.Label(child, text=f"    {connector}", bg=FIELD, fg=FIELD_BORDER, font=("Consolas", 9)).pack(side="left")
                    tk.Checkbutton(
                        child, variable=child_var, bg=FIELD, activebackground=FIELD,
                        selectcolor=FIELD_BORDER, fg=INK, highlightthickness=0, bd=0,
                        command=self._on_agg_child_toggle,
                    ).pack(side="left", padx=(0, 4))
                    name = Path(str(item.get("source_path", ""))).name
                    status = "crop" if item.get("crop_exists") else "sem-crop"
                    edit_tag = "  [EM EDIÇÃO]" if self.edit_mode and idx in self.edit_record_face else ""
                    tk.Label(child, text=f"{name} [{status}]{edit_tag}", bg=FIELD,
                             fg=SELECTED if edit_tag else MUTED, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)
            self._sync_group_var(identity)
        self._update_select_all_label()

    def _toggle_graph_group(self, identity: str) -> None:
        self.agg_expanded[identity] = not self.agg_expanded.get(identity, True)
        self._refresh_assignments()

    def _sync_group_var(self, identity: str) -> None:
        var = self.agg_group_vars.get(identity)
        indices = self.agg_visible_children.get(identity, [])
        if var is None or not indices:
            return
        selected = sum(1 for idx in indices if idx in self.agg_selected)
        var.set(1 if selected == len(indices) else (0 if selected == 0 else 2))

    def _sync_all_graph_vars(self):
        for index, var in self.agg_child_vars.items():
            var.set(1 if index in self.agg_selected else 0)
        for identity in self.agg_group_vars:
            self._sync_group_var(identity)
        self._update_select_all_label()
        self._sync_queue()
        self._update_action_button()
        self._refresh_counters()

    def _on_agg_child_toggle(self) -> None:
        for idx, var in self.agg_child_vars.items():
            if var.get() == 1:
                self.agg_selected.add(idx)
            else:
                self.agg_selected.discard(idx)
        self._sync_all_graph_vars()

    def _on_agg_group_toggle(self, identity: str) -> None:
        state = self.agg_group_vars[identity].get()
        self._set_graph_group(identity, state != 0)

    def _toggle_graph_group_selection(self, identity: str) -> None:
        indices = self.agg_visible_children.get(identity, [])
        selected = all(idx in self.agg_selected for idx in indices) if indices else False
        self._set_graph_group(identity, not selected)

    def _set_graph_group(self, identity: str, selected: bool) -> None:
        for idx in self.agg_visible_children.get(identity, []):
            if selected:
                self.agg_selected.add(idx)
            else:
                self.agg_selected.discard(idx)
        self._sync_all_graph_vars()

    def _visible_child_indices(self) -> list[int]:
        return [idx for indices in self.agg_visible_children.values() for idx in indices]

    def _selected_assignment_indices(self) -> list[int]:
        return sorted(self.agg_selected)

    def _update_select_all_label(self) -> None:
        visible = self._visible_child_indices()
        all_selected = bool(visible) and all(idx in self.agg_selected for idx in visible)
        self.select_all_btn.configure(text="Limpar seleção" if all_selected else "Selecionar todos")

    def _select_all_agg(self) -> None:
        visible = self._visible_child_indices()
        select = not all(idx in self.agg_selected for idx in visible)
        for idx in visible:
            if select:
                self.agg_selected.add(idx)
            else:
                self.agg_selected.discard(idx)
        self._sync_all_graph_vars()

    # ------------------------------------------------------------- Thread

    def _start_worker(self) -> None:
        self.worker = threading.Thread(target=self._worker_loop, name="gallery-detector", daemon=True)
        self.worker.start()

    def _worker_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                files = self.job.sync_input_files()
                self.events.put(("sync", files))
                found_any = False
                try:
                    forced_path = self.detection_requests.get_nowait()
                except queue.Empty:
                    forced_path = None
                if forced_path is not None:
                    found_any = True
                    self.events.put(("processing", forced_path))
                    try:
                        faces = self.job.detect_image(forced_path)
                    except (ImageLoadError, ValueError, cv2.error, OSError) as error:
                        self.job.record_result(forced_path, [], error=error)
                        self.events.put(("detected", (forced_path, [], str(error))))
                    else:
                        self.job.record_result(forced_path, faces, error=None)
                        self.events.put(("detected", (forced_path, faces, None)))
                    continue
                for path in self.job.iter_new_images():
                    if self.stop_event.is_set():
                        break
                    found_any = True
                    self.events.put(("processing", path))
                    try:
                        faces = self.job.detect_image(path)
                    except FileNotFoundError as error:
                        self.job.record_result(path, [], error=error)
                        self.events.put(("fatal", str(error)))
                        return
                    except (ImageLoadError, ValueError, cv2.error, OSError) as error:
                        self.job.record_result(path, [], error=error)
                        self.events.put(("detected", (path, [], str(error))))
                        continue
                    self.job.record_result(path, faces, error=None)
                    self.events.put(("detected", (path, faces, None)))
                if not found_any:
                    self.events.put(("idle", None))
                    deadline = time.time() + WATCH_POLL_SEC
                    while time.time() < deadline:
                        if self.stop_event.is_set():
                            return
                        time.sleep(0.1)
                    continue
        except Exception as error:  # noqa: BLE001 - a thread não pode derrubar a UI
            self.events.put(("fatal", f"Falha inesperada na detecção: {error}"))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "processing":
                    self._done_announced = False
                    self._log(f"Carregando {Path(payload).name}")
                elif kind == "log":
                    self._log(str(payload))
                elif kind == "sync":
                    self._sync_queue()
                    self._refresh_identities()
                    self._refresh_assignments()
                    self._refresh_counters()
                elif kind == "detected":
                    path, faces, error = payload
                    if path == self._reload_path:
                        self._stop_reload_loading()
                    self._on_detection(path, faces, error)
                elif kind == "enroll_progress":
                    model, processed, total, image_path = payload
                    row = self.enrollment_rows.get(model)
                    if row:
                        progress_bar, status_var, _cancel_btn = row
                        progress_bar.configure(maximum=max(total, 1), value=processed)
                        status_var.set(f"{processed}/{total} imagens")
                elif kind == "enroll_model_start":
                    model = str(payload)
                    row = self.enrollment_rows.get(model)
                    if row:
                        row[1].set("Inicializando modelo...")
                    self._append_enrollment_log(f"[{model}] Iniciando cadastro")
                elif kind == "enroll_log":
                    model, line = payload
                    self._append_enrollment_log(f"[{model}] {line}")
                elif kind == "enroll_model_done":
                    model, result, error = payload
                    row = self.enrollment_rows.get(model)
                    if row:
                        if error and "cancelad" in error.lower():
                            row[1].set("Cancelado")
                        elif error:
                            row[1].set("Falhou")
                        else:
                            row[0].configure(value=row[0].cget("maximum"))
                            row[1].set("Concluído")
                        row[2].configure(state="disabled")
                    self._append_enrollment_log(
                        f"[{model}] ERRO: {error}" if error else f"[{model}] Galeria salva: {result['output']}"
                    )
                elif kind == "enroll_done":
                    successes, failures = payload
                    self.enrollment_active = False
                    self.enroll_status_var.set(
                        f"Finalizado: {len(successes)} concluído(s), {len(failures)} falha(s)."
                    )
                    self.enroll_close_btn.configure(state="normal", text="Fechar", command=self._close_after_enrollment)
                    self.enroll_back_btn.configure(state="normal", text="Voltar")
                    self.enroll_cancel_all_btn.configure(state="disabled", text="Cancelar todos")
                    self._finalized = True
                    self._append_enrollment_log("Processo de geração das galerias finalizado.")
                elif kind == "idle":
                    self._refresh_counters()
                    self._refresh_identities()
                    stats = self.job.stats()
                    total = int(stats.get("total", 0))
                    processed = int(stats.get("processed", 0))
                    pending = int(self.job.pending_review_count()) if hasattr(self.job, "pending_review_count") else 0
                    if not self._done_announced and total > 0 and processed >= total and pending == 0:
                        self._log("Tudo revisado. Observando a pasta por novas imagens…")
                        self._done_announced = True
                elif kind == "fatal":
                    self._stop_reload_loading()
                    self._log(f"Erro: {payload}")
                    messagebox.showerror("Face Gallery Manager", str(payload))
                    self._refresh_counters()
        except queue.Empty:
            pass
        if not self.stop_event.is_set() or self.enrollment_active:
            self.root.after(POLL_MS, self._drain_events)

    def _sync_queue(self, add_paths=()):
        self.job._update_stats()
        files, lists = self._lists()
        for path in [p for p in self.faces_by_path if p not in files]:
            self.faces_by_path.pop(path)
        new = lists["editing" if self.edit_mode else self.list_mode]
        old_path = self.current_path
        self.queue_items = new
        if old_path in new:
            self.current_index = new.index(old_path)
            self.nav_label.configure(text=f"{self.current_index + 1} / {len(new)}")
            return
        self.current_index = max(0, min(self.current_index, len(new) - 1)) if new else -1
        self.current_path = None
        if old_path is not None or new:
            self.staged.clear()
            self._show_current()

    def _on_detection(self, path, faces, error):
        self.faces_by_path[path] = faces
        self._log(f"Erro em {path.name}: {error}" if error else f"{path.name}: {len(faces)} rosto(s)")
        self._sync_queue()
        if path == self.current_path:
            self._show_current()
        self._refresh_counters()

    def _current_manifest_entry(self) -> dict[str, Any]:
        if self.current_path is None:
            return {}
        key = self.job._relative_key(self.current_path)
        entry = self.job._manifest.setdefault("status", {}).get(key, {})
        return entry if isinstance(entry, dict) else {}

    def _sync_resolved_face_indices(self) -> None:
        """Atualiza os índices de rostos já atribuídos/ignorados da foto atual."""
        if self.current_path is None:
            self.assigned_face_indices.clear()
            self.ignored_face_indices.clear()
            return
        entry = self._current_manifest_entry()
        key = self.job._relative_key(self.current_path)
        assigned = self.job._assigned_face_indices(key) if hasattr(self.job, "_assigned_face_indices") else set()
        self.assigned_face_indices = {i for i in assigned if 0 <= i < len(self.current_faces)}
        self.ignored_face_indices = {
            int(i) for i in entry.get("ignored_faces", []) if 0 <= int(i) < len(self.current_faces)
        }
        self.ignored_face_indices.difference_update(self.assigned_face_indices)

    def _current_is_reviewed(self) -> bool:
        if self.current_path is None:
            return True
        entry = self._current_manifest_entry()
        n_faces = int(entry.get("n_faces", 0))
        if entry.get("status") in ("ignored", "no_face", "error"):
            return True
        return n_faces > 0 and (
            int(entry.get("assigned", 0)) + len(self.ignored_face_indices)
        ) >= n_faces

    # ------------------------------------------------------------- Fotos

    def _load_current(self) -> bool:
        if not (0 <= self.current_index < len(self.queue_items)):
            self.current_path = None
            self.current_image = None
            self.current_faces = []
            self.selected_indices.clear()
            self.staged.clear()
            self.confidence_order = []
            self.rank_by_index = {}
            self.assigned_face_indices.clear()
            self.ignored_face_indices.clear()
            return False
        path = self.queue_items[self.current_index]
        if self.current_path == path:
            self.current_faces = list(self.faces_by_path.get(path, []))
            if not self.selected_indices:
                self._sync_resolved_face_indices()
                available = self._pending_valid_indices(self._ordered_face_indices())
                if available:
                    self.selected_indices = {available[0]}
            return self.current_image is not None
        if self.staged:
            self._log("Associações pendentes descartadas ao trocar de imagem")
        self.staged.clear()
        self._crop_user_selected = False
        try:
            image = load_image(path)
        except (ImageLoadError, OSError) as error:
            self._log(f"Não foi possível abrir {path.name}: {error}")
            self.current_path = path
            self.current_image = None
            self.current_faces = []
            self.selected_indices.clear()
            self.confidence_order = []
            self.rank_by_index = {}
            self.assigned_face_indices.clear()
            self.ignored_face_indices.clear()
            return False
        self.current_path = path
        self.current_image = image
        faces = self.faces_by_path.get(path)
        if faces is None:
            # Sessão retomada: reconstrói os rostos da imagem já detectada no manifesto.
            key = self.job._relative_key(path)
            entry = self.job._manifest.get("status", {}).get(key, {})
            if isinstance(entry, dict) and int(entry.get("n_faces", 0)) > 0:
                try:
                    faces = self.job.detect_image(path)
                except (ImageLoadError, ValueError, cv2.error, OSError) as error:
                    self._log(f"Não foi possível recuperar detecções de {path.name}: {error}")
                    faces = []
            else:
                faces = []
            self.faces_by_path[path] = faces
        self.current_faces = list(faces)
        self.selected_indices.clear()
        self.confidence_order = sorted(
            range(len(self.current_faces)), key=lambda i: self.current_faces[i].det_score, reverse=True
        )
        self.rank_by_index = {idx: rank + 1 for rank, idx in enumerate(self.confidence_order)}
        self._sync_resolved_face_indices()
        available = [
            i for i in self.confidence_order
            if i not in self.assigned_face_indices and i not in self.ignored_face_indices
        ]
        if available:
            self.selected_indices.add(available[0])
        return True

    def _show_current_full(self) -> None:
        self.stack_expanded = True  # Photo Stack sempre visível
        if not self._load_current():
            self.canvas.delete("all")
            self.canvas.create_text(
                max(120, self.canvas.winfo_width() // 2), max(80, self.canvas.winfo_height() // 2),
                text="Nenhuma foto pendente" if self.current_path is None else "Imagem ilegível",
                fill="#606a76", font=("Segoe UI", 11),
            )
            self.rects_by_canvas[self.canvas] = {}
            self.face_count_badge.configure(text="")
            self.photo_dims.configure(text="")
            self.photo_name.configure(text="")
            self.nav_label.configure(text="0 / 0")
            self.assign_btn.configure(state="disabled")
            self._refresh_identities()
            self._render_stack()
            self._render_preview()
            self._update_framing_hint()
            return

        assert self.current_image is not None and self.current_path is not None
        if self.edit_mode:
            matched = {
                self.edit_record_face.get(int(item["index"]), self.edit_face_by_pair.get(self._source_key(item)))
                for item in self.edit_items
                if self._source_path_for_record(item) == self.current_path
            }
            matched.discard(None)
            if matched:
                self.selected_indices = set(matched)
        self._render_photo()
        height, width = self.current_image.shape[:2]
        self.photo_dims.configure(text=f"{width} × {height}")
        self.photo_name.configure(text=self.current_path.name)
        n_faces = len(self.current_faces)
        self.face_count_badge.configure(text=f"{n_faces} rosto" if n_faces == 1 else f"{n_faces} rostos")
        self.nav_label.configure(text=f"{self.current_index + 1} / {len(self.queue_items)}")
        self.assign_btn.configure(
            state="normal" if (self.selected_indices or self.staged or self.edit_mode) else "disabled"
        )
        self._refresh_identities()
        self._render_stack()
        self._render_preview()
        self._update_framing_hint()

    def _update_framing_hint(self) -> None:
        if self.frame_edit_mode:
            state = self.view_state.get(self.current_path) if self.current_path else None
            pct = int(round(float(state["zoom"]) * 100)) if state else 100
            self.framing_hint.configure(
                text=f"Editando enquadramento ({pct}%): arraste para mover, role o mouse para zoom; duplo clique fora de um rosto para sair."
            )
            self.frame_edit_btn.configure(text="Sair do enquadramento")
        else:
            self.framing_hint.configure(text="Botão direito na imagem: ver no diretório, trocar diretório ou tela cheia.")
            self.frame_edit_btn.configure(text="Editar enquadramento")

    def _render_photo(self, canvas: tk.Canvas | None = None, size: tuple[int, int] | None = None) -> None:
        """Desenha a foto preenchendo o quadrado branco, respeitando zoom e pan."""
        canvas = canvas or self.canvas
        w, h = size or (canvas.winfo_width(), canvas.winfo_height())
        if w < 40 or h < 40:
            return
        if self.current_image is None or self.current_path is None:
            canvas.delete("all")
            self.rects_by_canvas[canvas] = {}
            return
        image = self.current_image
        img_h, img_w = image.shape[:2]
        state = self.view_state.setdefault(self.current_path, {"zoom": 1.0, "dx": 0.0, "dy": 0.0})
        base_scale = min(w / max(img_w, 1), h / max(img_h, 1))
        scale = base_scale * float(state["zoom"])
        new_w = max(1, int(round(img_w * scale)))
        new_h = max(1, int(round(img_h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

        center_x = w / 2.0 + float(state["dx"])
        center_y = h / 2.0 + float(state["dy"])
        ox = int(round(center_x - new_w / 2.0))
        oy = int(round(center_y - new_h / 2.0))

        board = np.full((h, w, 3), 242, dtype=np.uint8)
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(w, ox + new_w), min(h, oy + new_h)
        if x1 > x0 and y1 > y0:
            board[y0:y1, x0:x1] = resized[y0 - oy : y1 - oy, x0 - ox : x1 - ox]

        rects: dict[int, tuple[int, int, int, int]] = {}
        for index, face in enumerate(self.current_faces):
            rx1, ry1, rx2, ry2 = face.bbox
            p1 = (int(round(rx1 * scale + ox)), int(round(ry1 * scale + oy)))
            p2 = (int(round(rx2 * scale + ox)), int(round(ry2 * scale + oy)))
            rects[index] = (p1[0], p1[1], p2[0], p2[1])
            staged_here = any(index in indices for indices in self.staged.values())
            if index in self.ignored_face_indices:
                color = (110, 110, 110)
                label = "ignorado"
            elif index in self.assigned_face_indices:
                color = (90, 200, 120)
                label = f"#{self.rank_by_index.get(index, index + 1)} atribuído"
            elif index in self.selected_indices or staged_here:
                color = BGR_SELECTED
                label = f"#{self.rank_by_index.get(index, index + 1)} ({face.det_score:.2f})"
            elif self.edit_mode and index in self.edit_record_face.values():
                color = BGR_EDIT
                label = f"#{self.rank_by_index.get(index, index + 1)} ({face.det_score:.2f})"
            else:
                color = BGR_ACCENT
                label = f"#{self.rank_by_index.get(index, index + 1)} ({face.det_score:.2f})"
            cv2.rectangle(board, p1, p2, color, 2)
            cv2.putText(board, label, (p1[0], max(16, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        self.rects_by_canvas[canvas] = rects

        canvas.delete("all")
        self.main_photo = _bgr_to_photoimage(board)
        canvas.create_image(w // 2, h // 2, image=self.main_photo, anchor="center")

    def _hit_face(self, canvas: tk.Canvas, x: int, y: int) -> int | None:
        for index, (x1, y1, x2, y2) in self.rects_by_canvas.get(canvas, {}).items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return index
        return None

    def _bind_photo_canvas(self, canvas: tk.Canvas) -> None:
        canvas.bind("<Button-1>", lambda e: self._on_canvas_click(e, canvas))
        canvas.bind("<Double-Button-1>", lambda e: self._on_canvas_double_click(e, canvas))
        canvas.bind("<B1-Motion>", lambda e: self._on_canvas_drag(e, canvas))
        canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        canvas.bind("<MouseWheel>", lambda e: self._on_canvas_wheel(e, canvas))
        canvas.bind("<Button-3>", lambda e: self._on_canvas_right_click(e, canvas))
        canvas.bind("<Escape>", lambda _e: self._key_escape(_e))

    def _on_canvas_click(self, event: Any, canvas: tk.Canvas) -> None:
        canvas.focus_set()
        if self.frame_edit_mode:
            state = self.view_state.get(self.current_path) if self.current_path else None
            self._drag_start = (event.x, event.y)
            self._drag_origin = (float(state["dx"]), float(state["dy"])) if state else (0.0, 0.0)
            self._drag_canvas = canvas
            return
        index = self._hit_face(canvas, event.x, event.y)
        if index is not None:
            self._on_crop_click(index)

    def _on_canvas_double_click(self, event: Any, canvas: tk.Canvas) -> None:
        if self._hit_face(canvas, event.x, event.y) is None:
            self._toggle_frame_edit_mode()

    def _on_canvas_drag(self, event: Any, canvas: tk.Canvas) -> None:
        if not self.frame_edit_mode or self._drag_start is None or self.current_path is None:
            return
        state = self.view_state.setdefault(self.current_path, {"zoom": 1.0, "dx": 0.0, "dy": 0.0})
        dx0, dy0 = self._drag_origin
        state["dx"] = dx0 + (event.x - self._drag_start[0])
        state["dy"] = dy0 + (event.y - self._drag_start[1])
        self._render_photo(canvas, (canvas.winfo_width(), canvas.winfo_height()) if canvas is not self.canvas else None)

    def _on_canvas_release(self, _event: Any) -> None:
        self._drag_start = None
        self._drag_canvas = None

    def _on_canvas_wheel(self, event: Any, canvas: tk.Canvas) -> str | None:
        if not self.frame_edit_mode:
            return None
        step = 1.1 if event.delta > 0 else 1.0 / 1.1
        self._adjust_zoom(step, canvas)
        return "break"

    def _on_canvas_right_click(self, event: Any, canvas: tk.Canvas) -> None:
        menu = tk.Menu(self.root, tearoff=0, bg=FIELD, fg=INK, activebackground=ACCENT, activeforeground="#ffffff")
        if self.current_path is not None:
            menu.add_command(label="Ver no diretório", command=self._show_current_in_directory)
            source_key = self.job._relative_key(self.current_path)
            if not self.job._assigned_face_indices(source_key):
                menu.add_command(
                    label="Recarregar detecção facial",
                    command=self._reload_current_detection,
                )
        menu.add_command(label="Trocar diretório de imagens...", command=self._change_input_dir)
        menu.add_separator()
        menu.add_command(label="Mostrar em tela cheia (F11)", command=self._toggle_fullscreen)
        menu.add_command(label="Editar enquadramento (duplo clique)", command=self._toggle_frame_edit_mode)
        menu.add_command(label="Ajustar imagem (Ctrl+0)", command=self._reset_framing)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _show_current_in_directory(self) -> None:
        if self.current_path is not None:
            _open_in_explorer(self.current_path)
            self._log(f"Abrindo diretório de {self.current_path.name}")

    def _toggle_frame_edit_mode(self) -> None:
        self.frame_edit_mode = not self.frame_edit_mode
        self._update_framing_hint()
        self._render_photo()
        if self.fullscreen_canvas is not None:
            self._render_photo(self.fullscreen_canvas)

    def _adjust_zoom(self, factor: float, canvas: tk.Canvas | None = None) -> None:
        if self.current_path is None:
            return
        state = self.view_state.setdefault(self.current_path, {"zoom": 1.0, "dx": 0.0, "dy": 0.0})
        state["zoom"] = max(MIN_ZOOM, min(MAX_ZOOM, float(state["zoom"]) * factor))
        self._render_photo(canvas, (canvas.winfo_width(), canvas.winfo_height()) if canvas and canvas is not self.canvas else None)
        if self.fullscreen_canvas and canvas is not self.fullscreen_canvas:
            self._render_photo(self.fullscreen_canvas)
        self._update_framing_hint()

    def _reset_framing(self) -> None:
        if self.current_path is not None:
            self.view_state[self.current_path] = {"zoom": 1.0, "dx": 0.0, "dy": 0.0}
        self._render_photo()
        if self.fullscreen_canvas is not None:
            self._render_photo(self.fullscreen_canvas)
        self._update_framing_hint()

    def _toggle_fullscreen(self) -> None:
        if self.fullscreen_window is not None:
            self._close_fullscreen()
            return
        top = tk.Toplevel(self.root)
        top.configure(bg=BG)
        top.title("Imagem detectada - tela cheia")
        top.attributes("-fullscreen", True)
        top.bind("<Escape>", lambda _e: self._close_fullscreen())
        top.bind("<F11>", lambda _e: self._close_fullscreen())
        canvas = tk.Canvas(top, bg=PHOTO_BG, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        self._bind_photo_canvas(canvas)
        canvas.bind("<Configure>", lambda _e: top.after_idle(lambda: self._render_photo(canvas)))
        close_btn = tk.Button(
            top, text="Sair (Esc)", command=self._close_fullscreen, bg=HEADER, fg=INK,
            activebackground=ACCENT, activeforeground="#ffffff", font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=6,
        )
        close_btn.place(relx=1.0, rely=0.0, anchor="ne", x=-12, y=12)
        self.fullscreen_window = top
        self.fullscreen_canvas = canvas
        top.after_idle(lambda: self._render_photo(canvas))
        top.after_idle(canvas.focus_set)
        self._log("Visualização em tela cheia aberta")

    def _close_fullscreen(self) -> None:
        if self.fullscreen_window is not None:
            try:
                self.fullscreen_window.destroy()
            except tk.TclError:
                pass
        self.fullscreen_window = None
        self.fullscreen_canvas = None
        self._render_photo()
        try:
            self.root.after_idle(self.root.focus_force)
            self.root.after_idle(self._focus_photo)
        except tk.TclError:
            pass

    def _prev_photo(self) -> None:
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current()

    def _next_photo(self) -> None:
        if self.current_index < len(self.queue_items) - 1:
            self.current_index += 1
            self._show_current()

    # -------------------------------------------------------- Photo Stack

    def _face_thumb(self, face: DetectedFace) -> tk.PhotoImage | None:
        key = (face.source_path, face.face_index)
        if key not in self.face_photos:
            try:
                self.face_photos[key] = _bgr_to_photoimage(face.aligned, STACK_THUMB)
            except ValueError:
                return None
        return self.face_photos[key]

    def _add_tile(
        self, parent: tk.Frame, photo: tk.PhotoImage | None, text: str,
        selected: bool = False, command: Any = None,
    ) -> tk.Frame:
        bg = "#354657" if selected else FIELD
        tile = tk.Frame(
            parent, bg=bg, highlightthickness=2 if selected else 1,
            highlightbackground=SELECTED if selected else FIELD_BORDER,
            cursor="hand2" if command else "", width=TILE_W, height=TILE_H,
        )
        tile.pack_propagate(False)
        if photo is not None:
            tk.Label(tile, image=photo, bg=bg).pack(pady=(2, 1))
        else:
            tk.Label(tile, text="+", bg=bg, fg=INK, font=("Segoe UI", 16)).pack(expand=True)
        tk.Label(tile, text=text, bg=bg, fg=MUTED if not selected else INK, font=("Segoe UI", 8, "bold")).pack(pady=(0, 2))
        if command:
            tile.bind("<Button-1>", lambda _event: command())
            for child in tile.winfo_children():
                child.bind("<Button-1>", lambda _event: command())
        return tile

    def _render_stack(self) -> None:
        """Grade compacta sempre visível, com até STACK_PER_ROW tiles por linha."""
        for widget in self.stack_frame.winfo_children():
            widget.destroy()
        ordered = self._ordered_face_indices()
        row: tk.Frame | None = None
        for rank, index in enumerate(ordered, start=1):
            if row is None or (rank - 1) % STACK_PER_ROW == 0:
                row = tk.Frame(self.stack_frame, bg=CARD)
                row.pack(anchor="w", pady=(2, 2))
            face = self.current_faces[index]
            photo = self._face_thumb(face)
            marks = ""
            if index in self.assigned_face_indices:
                marks += "✓"
            if index in self.ignored_face_indices:
                marks += "⊘"
            if any(index in indices for indices in self.staged.values()):
                marks += "+"
            label = f"#{rank} {marks}".strip()
            command = (
                (lambda i=index: self._restore_ignored_face(i))
                if self.list_mode == "ignored_faces" and index in self.ignored_face_indices
                else (lambda i=index: self._on_crop_click(i))
            )
            self._add_tile(
                row, photo, label, selected=index in self.selected_indices,
                command=command,
            ).pack(side="left", padx=(0, 5))
        if row is None or len(ordered) % STACK_PER_ROW == 0:
            row = tk.Frame(self.stack_frame, bg=CARD)
            row.pack(anchor="w", pady=(2, 2))

    def _render_preview(self) -> None:
        """Mostra o recorte alinhado, bbox e det_score antes da confirmação."""
        for widget in self.preview_box.winfo_children():
            widget.destroy()
        selected = [i for i in sorted(self.selected_indices) if i < len(self.current_faces)]
        if not selected or not self.current_faces:
            self.preview_info.configure(text="Selecione um crop para ver o recorte antes de confirmar.")
            return
        last = selected[-1]
        face = self.current_faces[last]
        try:
            self.preview_photo = _bgr_to_photoimage(face.aligned, (112, 112))
            tk.Label(self.preview_box, image=self.preview_photo, bg=CARD).pack(side="left", padx=(0, 8))
        except ValueError as error:
            self._log(f"Preview indisponível: {error}")
        x1, y1, x2, y2 = face.bbox
        rank = self.rank_by_index.get(last, last + 1)
        owners = [ident for ident, indices in self.staged.items() if last in indices]
        status = "pendente: " + ", ".join(sorted(owners)) if owners else (
            "atribuído" if last in self.assigned_face_indices else (
                "ignorado" if last in self.ignored_face_indices else "não associado"
            )
        )
        self.preview_info.configure(
            text=(
                f"#{rank} de {len(self.current_faces)} por confiança | "
                f"det_score={face.det_score:.3f} | bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) | "
                f"112x112 | {status}"
            )
        )

    # ------------------------------------------------------ Ações de galeria

    def _clear_new_identity_field(self) -> None:
        self.new_identity_var.set(NEW_IDENTITY_PLACEHOLDER)
        self.new_identity_entry.delete(0, "end")

    def _confirm(self):
        if self.edit_mode:
            self._save_edit()
        elif self._toggles_selection():
            ids = self._current_record_ids()
            if ids <= self.agg_selected:
                self.agg_selected -= ids
            else:
                self.agg_selected |= ids
            self._sync_all_graph_vars()
            self._refresh_assignments()
        else:
            self._assign_selected()

    def _assign_selected(self) -> None:
        """Grava as associações pendentes (staged) após confirmação humana explícita."""
        if self.current_path is None:
            return
        plan: list[tuple[str, list[int]]] = []
        for identity, indices in self.staged.items():
            valid = self._pending_valid_indices(indices)
            if valid:
                plan.append((identity, valid))
        if not plan:
            identity = self._chosen_identity()
            if not identity:
                if self.current_faces and not self.selected_indices:
                    self._log("Selecione ao menos um rosto (clique ou tecla 1-9).")
                messagebox.showinfo("Face Gallery Manager", "Escolha uma identidade existente ou crie uma nova.")
                return
            valid = self._pending_valid_indices(self.selected_indices)
            if valid:
                plan.append((identity, valid))
        if not plan:
            return

        blocked: list[str] = []
        confirmed = 0
        for identity, indices in plan:
            faces = [self.current_faces[i] for i in indices]
            try:
                saved = self.job.assign_identity(identity, faces)
            except ValueError as error:
                self._log(f"Identidade inválida/bloqueada: {error}")
                blocked.append(str(error))
                continue
            except (OSError, cv2.error) as error:
                self._log(f"Erro ao associar ou gravar recortes: {error}")
                messagebox.showerror("Erro ao gravar", str(error))
                continue
            self.pending_identities.discard(identity)
            self.assigned_face_indices.update(indices)
            confirmed += len(saved)
            self._log(f"{identity}: {len(saved)} recorte(s) gravado(s) de {len(faces)} selecionado(s)")
        self.staged.clear()
        self._crop_user_selected = False
        self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
        if blocked:
            messagebox.showwarning("Associação bloqueada", "\n".join(blocked))
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        previous_path = self.current_path
        self._advance_after_action()
        if self.current_path == previous_path and not self._current_is_reviewed():
            self._sync_resolved_face_indices()
            remaining = [
                i for i in self._ordered_face_indices()
                if i not in self.assigned_face_indices and i not in self.ignored_face_indices
            ]
            if remaining:
                self.selected_indices = {remaining[0]}
                self._show_current()

    def _pending_valid_indices(self, indices: Iterable[int]) -> list[int]:
        return sorted({
            i for i in indices
            if 0 <= i < len(self.current_faces)
            and i not in self.assigned_face_indices
            and i not in self.ignored_face_indices
        })

    def _ignore_current_full(self) -> None:
        if self.current_path is None:
            return
        # Ignora somente o(s) rosto(s) selecionado(s); mantém a agregação como estava,
        # inclusive no modo edição.
        candidates = [i for i in sorted(self.selected_indices) if 0 <= i < len(self.current_faces)]
        if not self.edit_mode:
            candidates = self._pending_valid_indices(candidates)
            if not candidates:
                remaining = self._pending_valid_indices(self._ordered_face_indices())
                candidates = remaining[:1]
        if not candidates:
            return
        faces = [self.current_faces[i] for i in candidates]
        self.job.ignore_faces(faces)
        self._log(f"Ignorado(s) {len(faces)} rosto(s) de {self.current_path.name} (agregação preservada)")
        self.ignored_face_indices.update(candidates)
        self.selected_indices.difference_update(candidates)
        for indices in self.staged.values():
            indices.difference_update(candidates)
        self.staged = {ident: idxs for ident, idxs in self.staged.items() if idxs}
        if self.edit_mode:
            # No modo edição o ignorar não altera a agregação nem remove itens do lote:
            # apenas marca o rosto como ignorado nesta imagem e mantém o fluxo de edição.
            self._show_current()
            self._refresh_identities()
            self._refresh_assignments()
            self._refresh_counters()
            return
        self._refresh_identities()
        self._refresh_counters()
        self._advance_after_action()
        if self.current_path is not None and not self._current_is_reviewed() and not self.selected_indices:
            remaining = self._pending_valid_indices(self._ordered_face_indices())
            if remaining:
                self.selected_indices = {remaining[0]}
                self._show_current()

    def _advance_after_action(self):
        self._sync_resolved_face_indices()
        self._sync_queue()
        self._sync_resolved_face_indices()
        self._show_current()
        self._refresh_counters()

    # ------------------------------------------------------ Modo de edição

    def _source_path_for_record(self, record: dict[str, Any]) -> Path:
        raw = Path(str(record.get("source_path", "")))
        return raw if raw.is_absolute() else self.job.input_dir / raw

    def _find_face_for_record(self, record: dict[str, Any], faces: list[DetectedFace]) -> int | None:
        expected = str(record.get("sha256", ""))
        for index, face in enumerate(faces):
            digest = hashlib.sha256(_crop_jpeg_bytes(face.aligned)).hexdigest()
            if digest == expected:
                return index
        bbox = record.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            for index, face in enumerate(faces):
                if all(abs(float(a) - float(b)) <= 2.0 for a, b in zip(bbox, face.bbox)):
                    return index
        return None

    def _edit_record_matches_current(self, record_index: int) -> bool:
        record = next((item for item in self.edit_items if int(item["index"]) == record_index), None)
        return record is not None and self._source_path_for_record(record) == self.current_path

    def _start_edit_mode_full(self) -> None:
        """Carrega os itens marcados no grafo no mesmo fluxo das fotos pendentes."""
        if self.edit_mode:
            return
        indices = self._selected_assignment_indices()
        if not indices:
            messagebox.showinfo("Editar atribuídos", "Marque um ou mais itens no grafo de atribuídos para editar.")
            return
        by_index = {int(item["index"]): item for item in self.assigned_records}
        items = [by_index[i] for i in indices if i in by_index]
        if not items:
            return

        edit_queue: list[Path] = []
        self.edit_record_face.clear()
        self.edit_face_by_pair.clear()
        for item in items:
            source = self._source_path_for_record(item)
            faces = self.faces_by_path.get(source)
            if faces is None:
                try:
                    faces = self.job.detect_image(source)
                except (ImageLoadError, ValueError, cv2.error, OSError) as error:
                    self._log(f"Não foi possível reabrir {source.name} para edição: {error}")
                    faces = []
                self.faces_by_path[source] = faces
            face_idx = self._find_face_for_record(item, faces)
            if face_idx is None:
                messagebox.showwarning(
                    "Editar atribuídos",
                    f"Não foi possível localizar o rosto de {source.name} na imagem. "
                    "Desagregue e reagrague manualmente.",
                )
                return
            # Um mesmo registro pode aparecer em mais de uma identidade
            # (mesmo source_path + face_index); anatomy_chave é (source_path, face_index).
            self.edit_record_face[int(item["index"])] = face_idx
            self.edit_face_by_pair[(str(item.get("source_path", "")), int(item.get("face_index", -1)))] = face_idx
            if source not in edit_queue:
                edit_queue.append(source)

        self._normal_queue_items = list(self.queue_items)
        self._normal_current_index = self.current_index
        self.edit_mode = True
        self.edit_items = items
        self.edit_identities = {str(item.get("identity", "")) for item in items}
        self.queue_items = edit_queue
        self.current_index = 0
        self.current_path = None  # força recarregamento com a nova fila
        self.staged.clear()
        self._crop_user_selected = False
        self.frame_edit_mode = False
        self._refresh_identities()
        self._show_current()
        self._refresh_assignments()
        self._refresh_counters()
        self._log(f"Modo edição aberto para {len(items)} item(ns): {', '.join(sorted(self.edit_identities))}")

    def _save_edit(self):
        """Grava cada registro selecionado 1:1 com seu rosto e identidade-alvo.

        Pares ``(record_index, face)`` são montados por identidade-alvo, sem
        coletar índices de outros rostos ou de outras identidades do mesmo
        ``source_path``. Um mesmo rosto em duas identidades gera dois planos
        independentes, um por registro ativo.
        """
        from src.gallery_builder import normalize_identity

        here = [r for r in self.edit_items if self._source_path_for_record(r) == self.current_path]
        by_key: dict[int, dict[str, Any]] = {int(r["index"]): r for r in self.job.list_assignments(include_unassigned=False)}
        plan: dict[str, list[tuple[int, int]]] = {}
        missing: list[int] = []
        for record in here:
            record_index = int(record["index"])
            face = self.edit_face_by_pair.get(
                (str(record.get("source_path", "")), int(record.get("face_index", -1))),
                self.edit_record_face.get(record_index),
            )
            if face is None or not (0 <= face < len(self.current_faces)):
                missing.append(record_index)
                continue
            staged = next((name for name, faces in self.staged.items() if face in faces), None)
            name = staged or self._chosen_identity() or str(record.get("identity", ""))
            # Confere que o registro ainda está ativo e corresponde ao mesmo par.
            current = by_key.get(record_index)
            if current is None or int(current.get("face_index", -1)) != int(record.get("face_index", -1)):
                missing.append(record_index)
                continue
            plan.setdefault(name, []).append((record_index, face))

        if missing:
            self._log(f"Erro ao salvar edição: {len(missing)} registro(s) não localizados no manifesto ativo")
            messagebox.showerror(
                "Erro ao salvar edição",
                "Não foi possível localizar os registros e os rostos correspondentes. "
                "Reabra a edição antes de salvar.",
            )
            return

        completed_by_source: dict[str, set[int]] = {}
        for record in here:
            completed_by_source.setdefault(str(record.get("source_path", "")), set()).add(int(record["index"]))
        resolved_indices: set[int] = set()
        for name, pairs in plan.items():
            identity = normalize_identity(name)
            ids = [record_index for record_index, _face in pairs]
            faces = [self.current_faces[face] for _record_index, face in pairs]
            try:
                self.job.reassign(ids, identity, faces)
            except (ValueError, OSError, cv2.error) as error:
                self._log(f"Erro ao salvar edição: {error}")
                messagebox.showerror("Erro ao salvar edição", str(error))
                continue
            resolved_indices.update(ids)
            self.pending_identities.discard(identity)
            self._log(f"Resolvido: {len(ids)} item(ns) -> {identity}")
        self.staged.clear()
        if not plan:
            self._log("Nenhuma alteração pendente para salvar")
            return
        self.edit_done |= {
            source for source, indices in completed_by_source.items()
            if indices <= resolved_indices
        }
        self.edit_resolved_indices.update(resolved_indices)
        self._refresh_edit_records()
        if not self.edit_items:
            self._log("Todos os selecionados foram resolvidos")
            self._exit_edit_mode()
            return
        self._sync_queue()
        self._refresh_assignments()
        self._refresh_identities()
        self._refresh_counters()
        self._show_current()

    def _exit_edit_mode(self):
        if not self.edit_mode:
            return
        self.edit_mode = False
        self.edit_items, self.edit_record_face = [], {}
        self.edit_resolved_indices.clear()
        self.edit_face_by_pair.clear()
        self.edit_identities.clear()
        self.agg_selected.clear()
        self.staged.clear()
        self.list_mode, self.viewing = self.prev_list, None
        self.current_path, self.current_index = None, 0
        self.edit_banner.pack_forget()
        self._sync_queue()
        self._show_current()
        self._refresh_counters()
        self._log("Modo edição encerrado")

    def _unassign_selected(self) -> None:
        indices = self._selected_assignment_indices()
        if not indices:
            messagebox.showinfo("Atribuídos", "Marque um ou mais itens no grafo para desagregar.")
            return
        by_index = {int(item["index"]): item for item in self.assigned_records}
        labels = [f"{by_index[i].get('identity', '')} <- {Path(str(by_index[i].get('source_path', ''))).name}"
                  for i in indices if i in by_index]
        if not messagebox.askyesno("Desagregar", f"Desagregar {len(labels)} item(ns)?\n" + "\n".join(labels)):
            return
        done = 0
        returned: list[Path] = []
        for idx in indices:
            try:
                record = self.job.unassign(idx, delete_crop=True)
                returned.append(self._source_path_for_record(record))
                done += 1
            except (ValueError, OSError) as error:
                self._log(f"Falha ao desagregar item {idx}: {error}")
        self._log(f"Desatribuídos: {done} item(ns); imagem(ns) devolvida(s) à fila de revisão")
        self.agg_selected.clear()
        if self.edit_mode:
            self._exit_edit_mode()
        self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
        self.job.save_manifest()
        self._sync_queue(add_paths=returned)
        self._refresh_edit_records()
        self._refresh_assignments()
        self._refresh_counters()
        self._refresh_identities()
        self._show_current()

    def _finish(self) -> None:
        if self.enrollment_active:
            return
        stats = self.job.stats()
        total = int(stats.get("total", 0))
        processed = int(stats.get("processed", 0))
        pending = int(self.job.pending_review_count()) if hasattr(self.job, "pending_review_count") else 0
        if total == 0 or processed < total or pending > 0:
            if not messagebox.askyesno("Finalizar", "Ainda há imagens pendentes. Deseja finalizar mesmo assim?"):
                return
        self._open_enrollment_dialog()

    def _show_enrollment_page(self) -> ttk.Frame:
        self.gallery_body.pack_forget()
        self.gallery_footer_actions.pack_forget()
        self.gallery_footer_logs.pack_forget()
        if hasattr(self, "enrollment_page") and self.enrollment_page.winfo_exists():
            self.enrollment_page.pack(fill="both", expand=True)
            return self.enrollment_page

        page = ttk.Frame(self.root, style="TFrame", padding=(28, 22))
        page.pack(fill="both", expand=True)
        self.enrollment_page = page
        return page

    def _open_enrollment_dialog(self) -> None:
        page = self._show_enrollment_page()
        for child in page.winfo_children():
            child.destroy()

        header = ttk.Frame(page, style="TFrame")
        header.pack(fill="x", pady=(0, 18))
        ttk.Label(header, text="Gerar galerias de reconhecimento", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(header, text="Configure os modelos e o destino dos índices faciais.", foreground=MUTED).pack(anchor="w", pady=(3, 0))

        card = ttk.Frame(page, style="Card.TFrame", padding=18)
        card.pack(fill="x", anchor="n")
        ttk.Label(card, text="Modelos de reconhecimento facial", style="Section.TLabel").pack(anchor="w")
        ttk.Label(card, text="Selecione um ou mais modelos para gerar os índices .npz.", foreground=MUTED).pack(anchor="w", pady=(3, 10))

        model_vars = {
            "auraface": tk.BooleanVar(value=True),
            "arcface": tk.BooleanVar(value=False),
        }
        model_cards: dict[str, tuple[tk.Frame, list[tk.Widget]]] = {}
        model_row = ttk.Frame(card, style="Card.TFrame")
        model_row.pack(fill="x")

        def refresh_model_cards() -> None:
            for model, (option, widgets) in model_cards.items():
                selected = model_vars[model].get()
                bg = "#20364a" if selected else FIELD
                border = "#55aaff" if selected else FIELD_BORDER
                option.configure(
                    bg=bg,
                    highlightbackground=border,
                    highlightcolor=border,
                    highlightthickness=3 if selected else 1,
                )
                for widget in widgets:
                    widget.configure(bg=bg)
                widgets[0].configure(fg="#ffffff" if selected else INK)
                widgets[1].configure(fg="#b9d7ef" if selected else MUTED)

        for model, label, description in (
            ("auraface", "AuraFace", "Reconhecimento facial com AuraFace"),
            ("arcface", "ArcFace", "Reconhecimento facial com ArcFace"),
        ):
            option = tk.Frame(model_row, bg=FIELD, highlightthickness=1, highlightbackground=FIELD_BORDER,
                              padx=16, pady=15, cursor="hand2")
            option.pack(side="left", fill="both", expand=True, padx=(0, 10))
            title = tk.Label(option, text=label, bg=FIELD, fg=INK, font=("Segoe UI", 12, "bold"), anchor="w")
            title.pack(anchor="w")
            detail = tk.Label(option, text=description, bg=FIELD, fg=MUTED, font=("Segoe UI", 8), anchor="w")
            detail.pack(anchor="w", pady=(5, 10))
            model_cards[model] = (option, [title, detail])

            def toggle(_event=None, name=model):
                model_vars[name].set(not model_vars[name].get())
                refresh_model_cards()

            for widget in (option, title, detail):
                widget.bind("<Button-1>", toggle)

        refresh_model_cards()

        ttk.Label(card, text="Arquivo de saída (.npz)", style="Section.TLabel").pack(anchor="w", pady=(18, 5))
        output_var = tk.StringVar(value="results/gallery-auraface.npz")
        output_row = ttk.Frame(card, style="Card.TFrame")
        output_row.pack(fill="x")
        ttk.Entry(output_row, textvariable=output_var).pack(side="left", fill="x", expand=True)

        def browse_output() -> None:
            selected = filedialog.asksaveasfilename(
                parent=self.root,
                title="Salvar índice da galeria",
                initialfile=Path(output_var.get()).name,
                initialdir=str(Path(output_var.get()).parent),
                defaultextension=".npz",
                filetypes=(("Índice NumPy", "*.npz"), ("Todos os arquivos", "*.*")),
            )
            if selected:
                output_var.set(selected)

        ttk.Button(output_row, text="Procurar...", command=browse_output).pack(side="left", padx=(7, 0))

        ttk.Label(card, text="Dispositivo de processamento", style="Section.TLabel").pack(anchor="w", pady=(18, 5))
        device_var = tk.StringVar(value="cpu")
        device_row = tk.Frame(card, bg=FIELD, highlightthickness=1, highlightbackground=FIELD_BORDER, padx=4, pady=4)
        device_row.pack(anchor="w")
        cpu_switch = tk.Radiobutton(device_row, text="CPU", value="cpu", variable=device_var, indicatoron=False,
                                    bg=FIELD, fg=INK, selectcolor=ACCENT, activebackground=ACCENT_HOVER,
                                    activeforeground="#ffffff", relief="flat", bd=0, padx=20, pady=7,
                                    font=("Segoe UI", 9, "bold"), cursor="hand2")
        gpu_switch = tk.Radiobutton(device_row, text="GPU · CUDA", value="cuda", variable=device_var, indicatoron=False,
                                    bg=FIELD, fg=INK, selectcolor=ACCENT, activebackground=ACCENT_HOVER,
                                    activeforeground="#ffffff", relief="flat", bd=0, padx=20, pady=7,
                                    font=("Segoe UI", 9, "bold"), cursor="hand2")
        cpu_switch.pack(side="left")
        gpu_switch.pack(side="left")

        actions = ttk.Frame(page, style="TFrame")
        actions.pack(fill="x", pady=(16, 0))
        ttk.Button(actions, text="Voltar", command=self._return_to_gallery).pack(side="left")

        def start() -> None:
            models = [model for model, variable in model_vars.items() if variable.get()]
            output_path = output_var.get().strip()
            if not models:
                messagebox.showwarning("Modelos", "Selecione pelo menos um modelo.", parent=self.root)
                return
            if not output_path:
                messagebox.showwarning("Saída", "Informe o arquivo .npz de saída.", parent=self.root)
                return
            if Path(output_path).suffix.lower() != ".npz":
                output_path += ".npz"
            self._start_enrollment(models, Path(output_path), device_var.get())

        ttk.Button(actions, text="Gerar galeria", style="Accent.TButton", command=start).pack(side="right")

    def _return_to_gallery(self) -> None:
        if self.enrollment_active:
            return
        if hasattr(self, "enrollment_page") and self.enrollment_page.winfo_exists():
            self.enrollment_page.pack_forget()
        self.gallery_body.pack(fill="both", expand=True)
        self.gallery_footer_actions.pack(fill="x")
        self.gallery_footer_logs.pack(fill="x")

    def _start_enrollment(self, models: list[str], output_path: Path, device: str) -> None:
        self.enrollment_active = True
        self.finish_btn.configure(state="disabled")
        self.stop_event.set()
        # A fila de eventos pode ter parado após a geração anterior.
        # Reinicia o polling antes de iniciar outra execução.
        self.root.after(POLL_MS, self._drain_events)

        panel = self._show_enrollment_page()
        for child in panel.winfo_children():
            child.destroy()

        header = ttk.Frame(panel, style="TFrame")
        header.pack(fill="x", pady=(0, 18))
        ttk.Label(header, text="Gerando galerias", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        self.enroll_status_var = tk.StringVar(value="Preparando processamento...")
        ttk.Label(header, textvariable=self.enroll_status_var, foreground=MUTED).pack(anchor="w", pady=(3, 0))

        card = ttk.Frame(panel, style="Card.TFrame", padding=18)
        card.pack(fill="x", anchor="n")
        ttk.Label(card, text="Progresso por modelo", style="Section.TLabel").pack(anchor="w", pady=(0, 10))
        self.enrollment_rows = {}
        self.enrollment_cancel_events = {model: threading.Event() for model in models}
        self.enrollment_cancel_all = threading.Event()
        for model in models:
            row = ttk.Frame(card, style="Card.TFrame")
            row.pack(fill="x", pady=7)
            ttk.Label(row, text=model.upper(), width=12, style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(side="left")
            progress_bar = ttk.Progressbar(row, mode="determinate", maximum=1)
            progress_bar.pack(side="left", fill="x", expand=True, padx=10)
            status_var = tk.StringVar(value="Na fila")
            cancel_btn = ttk.Button(row, text="Cancelar", command=lambda name=model: self._cancel_enrollment_model(name))
            cancel_btn.pack(side="right", padx=(8, 0))
            ttk.Label(row, textvariable=status_var, width=16, style="Card.TLabel").pack(side="right")
            self.enrollment_rows[model] = (progress_bar, status_var, cancel_btn)

        self.enrollment_log_count = 0
        self.enroll_log_toggle = ttk.Button(card, text="▸ Logs (0)", command=self._toggle_enrollment_logs)
        self.enroll_log_toggle.pack(fill="x", pady=(12, 0))
        self.enroll_log_frame = tk.Frame(card, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        self.enroll_log_text = tk.Text(self.enroll_log_frame, height=9, bg=CARD, fg=INK, font=("Consolas", 8), wrap="word", relief="flat")
        self.enroll_log_text.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        log_scroll = ttk.Scrollbar(self.enroll_log_frame, orient="vertical", command=self.enroll_log_text.yview)
        log_scroll.pack(side="right", fill="y", pady=6)
        self.enroll_log_text.configure(yscrollcommand=log_scroll.set, state="disabled")
        self.enroll_log_frame.pack_forget()

        actions = ttk.Frame(panel, style="TFrame")
        actions.pack(fill="x", pady=(16, 0))
        self.enroll_back_btn = ttk.Button(actions, text="Voltar", state="disabled", command=self._back_to_enrollment_config)
        self.enroll_back_btn.pack(side="left", padx=(0, 8))
        self.enroll_cancel_all_btn = ttk.Button(actions, text="Cancelar todos", command=self._cancel_all_enrollment)
        self.enroll_cancel_all_btn.pack(side="left")
        self.enroll_close_btn = ttk.Button(actions, text="Aguarde...", state="disabled", command=self._close_after_enrollment)
        self.enroll_close_btn.pack(side="right")

        self.enrollment_worker = threading.Thread(
            target=self._run_enrollment,
            args=(models, output_path, device),
            name="gallery-enrollment",
            daemon=True,
        )
        self.enrollment_worker.start()

    def _run_enrollment(self, models: list[str], output_path: Path, device: str) -> None:
        import contextlib

        successes: list[dict[str, Any]] = []
        failures: list[tuple[str, str]] = []
        # A thread de detecção já recebeu stop_event. Não fazer join aqui:
        # ela pode estar terminando uma inferência e não é dependência do enroll.
        for model in models:
            if self.enrollment_cancel_all.is_set():
                self.enrollment_cancel_events[model].set()
            model_output = output_path
            if len(models) > 1:
                stem = output_path.stem
                if stem == "gallery-auraface":
                    stem = "gallery"
                model_output = output_path.with_name(f"{stem}-{model}{output_path.suffix}")
            elif model == "arcface" and output_path.name == "gallery-auraface.npz":
                model_output = output_path.with_name("gallery-arcface.npz")

            self.events.put(("enroll_model_start", model))
            writer = _QueueLogWriter(self.events, model)
            try:
                if self.enrollment_cancel_events[model].is_set():
                    raise RuntimeError("Geração cancelada pelo usuário.")
                from src.main import run_enroll

                argv = [
                    "enroll",
                    "--gallery", str(self.job.output_dir),
                    "--output", str(model_output),
                    "--model", model,
                    "--device", device,
                ]
                with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                    result = run_enroll(
                        argv,
                        progress_callback=lambda processed, total, path, name=model: self.events.put(
                            ("enroll_progress", (name, processed, total, path))
                        ),
                        cancel_event=self.enrollment_cancel_events[model],
                    )
                successes.append(result)
                self.events.put(("enroll_model_done", (model, result, None)))
            except Exception as error:  # noqa: BLE001 - cada modelo falha independentemente
                failures.append((model, str(error)))
                self.events.put(("enroll_model_done", (model, None, str(error))))
            finally:
                writer.flush()

        self.events.put(("enroll_done", (successes, failures)))

    def _append_enrollment_log(self, line: str) -> None:
        if not hasattr(self, "enroll_log_text"):
            return
        self.enrollment_log_count += 1
        self.enroll_log_toggle.configure(text=f"▸ Logs ({self.enrollment_log_count})" if not self.enroll_log_frame.winfo_ismapped() else f"▾ Logs ({self.enrollment_log_count})")
        self.enroll_log_text.configure(state="normal")
        self.enroll_log_text.insert("end", line + "\n")
        self.enroll_log_text.see("end")
        self.enroll_log_text.configure(state="disabled")

    def _toggle_enrollment_logs(self) -> None:
        if self.enroll_log_frame.winfo_ismapped():
            self.enroll_log_frame.pack_forget()
            self.enroll_log_toggle.configure(text=f"▸ Logs ({self.enrollment_log_count})")
        else:
            self.enroll_log_frame.pack(fill="both", expand=True, pady=(4, 0))
            self.enroll_log_toggle.configure(text=f"▾ Logs ({self.enrollment_log_count})")

    def _cancel_enrollment_model(self, model: str) -> None:
        event = self.enrollment_cancel_events.get(model)
        if not event or event.is_set():
            return
        event.set()
        row = self.enrollment_rows.get(model)
        if row:
            row[2].configure(state="disabled")
            row[1].set("Cancelando...")
        self._append_enrollment_log(f"[{model}] Cancelamento solicitado.")

    def _cancel_all_enrollment(self) -> None:
        if not self.enrollment_active:
            return
        self.enrollment_cancel_all.set()
        for model, event in self.enrollment_cancel_events.items():
            event.set()
            row = self.enrollment_rows.get(model)
            if row:
                row[2].configure(state="disabled")
                if row[1].get() not in ("Concluído", "Falhou", "Cancelado"):
                    row[1].set("Cancelando...")
        self.enroll_cancel_all_btn.configure(state="disabled")
        self._append_enrollment_log("Cancelamento geral solicitado para todos os modelos.")

    def _close_after_enrollment(self) -> None:
        if self.enrollment_active:
            return
        self._on_close()

    def _back_to_enrollment_config(self) -> None:
        if self.enrollment_active:
            return
        self._open_enrollment_dialog()

    def _on_close(self) -> None:
        if self.enrollment_active:
            messagebox.showinfo("Geração em andamento", "Aguarde a geração das galerias terminar.")
            return
        self._close_fullscreen()
        try:
            self.root.unbind_all("<F11>")
            self.root.unbind_all("<Escape>")
            self.root.unbind_all("<Delete>")
        except tk.TclError:
            pass
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2.0)
        try:
            self.root.destroy()
        except Exception:
            pass

    def _build_extras(self):
        self.list_mode, self.viewing = "with_face", None
        self.edit_done, self.edit_total, self.prev_list = set(), 0, "with_face"
        self.edit_resolved_indices: set[int] = set()
        self._graph_sig = self._edit_shown = None
        self.log_lines = []
        self.cancel_edit_btn.configure(command=self._cancel_edit)
        self.root.report_callback_exception = self._report_error
        # contadores viram abas clicáveis
        self.tabs = {}
        names = {str(v): k for k, v in self.counter_vars.items()}
        def walk(w):
            for c in w.winfo_children():
                if isinstance(c, ttk.Label) and str(c.cget("textvariable")) in names:
                    self.tabs[names[str(c.cget("textvariable"))]] = c
                walk(c)
        walk(self.root)
        first = self.tabs["processed"]
        self.counter_vars["editing"] = tk.StringVar()
        self.tabs["editing"] = ttk.Label(first.master, textvariable=self.counter_vars["editing"])
        self.tabs["editing"].pack(side="left", after=self.tabs["with_face"], padx=(0, 10))
        for key, label in self.tabs.items():
            label.configure(cursor="hand2", padding=(8, 3))
            label.bind("<Button-1>", lambda _e, k=key: self._set_list(k))
        # barra dos logs
        bar = tk.Frame(self.log_frame, bg=CARD)
        bar.pack(side="top", fill="x", padx=6, pady=(6, 0), before=self.log_text)
        ttk.Button(bar, text="Limpar logs", command=self._clear_logs).pack(side="right")
        tk.Label(bar, text="Pesquisar:", bg=CARD, fg=MUTED).pack(side="left")
        self.log_query = tk.StringVar()
        log_entry = ttk.Entry(bar, textvariable=self.log_query)
        log_entry.pack(side="left", fill="x", expand=True, padx=6)
        self.log_query.trace_add("write", lambda *_: self._render_logs())
        log_entry.bind("<Return>", lambda _e: "break")
        for entry in (self.search_entry, self.new_identity_entry, self.agg_search_entry, log_entry):
            entry.bind("<Control-BackSpace>", self._delete_word)
            entry.bind("<Escape>", self._entry_escape)

    def _entry_escape(self, event):
        if self.edit_mode:
            self._cancel_edit()
        else:
            self._focus_photo()
        return "break"

    def _delete_word(self, event):
        entry = event.widget
        if entry.selection_present():
            entry.delete("sel.first", "sel.last")
        else:
            end = entry.index("insert")
            text = entry.get()[:end].rstrip(" _-")
            start = max(text.rfind(c) for c in " _-") + 1
            entry.delete(start, end)
        return "break"

    def _render_logs(self):
        query = self.log_query.get().casefold()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.insert("end", "\n".join(l for l in self.log_lines if query in l.casefold()))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        self._update_log_toggle()

    def _clear_logs(self):
        self.log_lines, self.log_count = [], 0
        self._render_logs()

    def _report_error(self, kind, error, trace):
        import traceback
        traceback.print_exception(kind, error, trace)
        self._log(f"ERRO {kind.__name__}: {error}")

    def _source_key(self, record):
        return (str(record.get("source_path", "")), int(record.get("face_index", -1)))

    def _lists(self):
        files = self.job.list_input_images() if self.job.input_dir.is_dir() else []
        records = self.job.list_assignments(include_unassigned=False)
        assigned = {self._source_path_for_record(r) for r in records}
        if self.edit_mode:
            editing = {self._source_path_for_record(r) for r in self.edit_items}
        else:
            editing = {self._source_path_for_record(r) for r in records if int(r["index"]) in self.agg_selected}
        ignored = self.job.list_ignored()
        ignored_face_paths = {self.job.input_dir / Path(item["source_path"]) for item in ignored["faces"]}
        ignored_image_paths = {self.job.input_dir / Path(item["source_path"]) for item in ignored["images"]}
        lists = {k: [] for k in ("processed", "with_face", "editing", "no_face", "errors", "assigned", "ignored_faces", "ignored_images")}
        for path in files:
            key = self.job._relative_key(path)
            entry = self.job._manifest.get("status", {}).get(key)
            if path in assigned:
                lists["assigned"].append(path)
            if path in editing:
                lists["editing"].append(path)
            if not isinstance(entry, dict):
                continue
            lists["processed"].append(path)
            status = entry.get("status")
            n_faces = int(entry.get("n_faces", 0))
            if status == "no_face":
                lists["no_face"].append(path)
            elif status == "error":
                lists["errors"].append(path)
            if path in ignored_image_paths:
                lists["ignored_images"].append(path)
            if path in ignored_face_paths:
                lists["ignored_faces"].append(path)
            if status not in ("ignored", "no_face", "error") and n_faces > self.job._resolved_face_count(entry, key):
                lists["with_face"].append(path)
        return files, lists

    def _set_list(self, mode):
        if self.edit_mode:
            self._log("Em edição só os selecionados são exibidos. Resolva ou cancele (Esc).")
            return
        self.list_mode, self.viewing = mode, None
        self.current_path, self.current_index = None, 0
        self.staged.clear()
        self._sync_queue()
        self._show_current()
        self._refresh_counters()

    def _show_current(self):
        self._show_current_full()
        if self.current_path is not None and self.list_mode == "ignored_faces" and not self.edit_mode:
            self.selected_indices = set(self.ignored_face_indices)
            self._render_photo()
            self._render_stack()
            self._render_preview()
        if self.current_path is None:
            self.canvas.delete("all")
            self.canvas.create_text(max(120, self.canvas.winfo_width() // 2), max(80, self.canvas.winfo_height() // 2),
                                    text="Nenhuma imagem nesta lista", fill="#606a76")
        elif self.edit_mode and self.current_path != self._edit_shown:
            self._edit_shown = self.current_path
            for record in self.edit_items:
                if self._source_path_for_record(record) == self.current_path:
                    self._last_identity = str(record.get("identity", ""))
                    self._refresh_identities()
                    break
        self._refresh_assignments()

    def _view_record(self, record):
        path = self._source_path_for_record(record)
        if self.edit_mode and path not in self.queue_items:
            return
        if not self.edit_mode:
            self.list_mode = "assigned"
        self.viewing = self._source_key(record)
        self._sync_queue()
        if path not in self.queue_items:
            return
        self.current_index = self.queue_items.index(path)
        self._sync_resolved_face_indices()
        self._show_current()
        face = int(record.get("face_index", -1))
        if 0 <= face < len(self.current_faces):
            self.selected_indices = {face}
            self._show_current()
        self._refresh_counters()

    def _render_graph(self, groups):
        if self.edit_mode:
            keep = {int(r["index"]) for r in self.edit_items}
            groups = {name: [r for r in rows if int(r["index"]) in keep or self._source_key(r) in self.edit_done]
                      for name, rows in groups.items()}
            groups = {name: rows for name, rows in groups.items() if rows}
        highlight = self.current_path if self.edit_mode or self.list_mode in ("assigned", "editing") else None
        signature = repr((groups, self.agg_expanded, self.staged, self.edit_mode, self.edit_done,
                          self.edit_record_face, self.edit_face_by_pair, highlight, self.viewing))
        if signature == self._graph_sig:
            self._update_action_button()
            return
        self._graph_sig = signature
        self._render_graph_full(groups)
        rows = iter(self.graph_frame.winfo_children())
        for name in sorted(groups):
            next(rows, None)
            if not self.agg_expanded.get(name, True):
                continue
            for record in groups[name]:
                row = next(rows, None)
                if row is None:
                    break
                label = row.winfo_children()[-1]
                label.configure(cursor="hand2")
                label.bind("<Button-1>", lambda _e, r=record: self._view_record(r))
                if self.edit_mode and self._source_key(record) in self.edit_done:
                    label.configure(text=f"{label.cget('text')}  ✓ resolvido", fg=SUCCESS)
                path = self._source_path_for_record(record)
                if path == highlight and (not self.viewing or self.viewing[0] != str(record.get("source_path"))
                                          or self.viewing == self._source_key(record)):
                    for widget in (row, *row.winfo_children()):
                        widget.configure(bg="#354657")
        self._update_action_button()

    def _current_record_ids(self):
        records = [r for r in self.assigned_records if self._source_path_for_record(r) == self.current_path]
        viewed = [r for r in records if self._source_key(r) == self.viewing]
        return {int(r["index"]) for r in (viewed or records)}

    def _toggles_selection(self):
        return not self.edit_mode and self.list_mode in ("assigned", "editing") and not self.staged

    def _update_action_button(self):
        state = "normal" if self.current_path else "disabled"
        if not self.edit_mode and self.list_mode == "ignored_images":
            text = "Tentar detecção novamente"
            self.assign_btn.configure(command=self._reload_current_detection, text=text, state=state)
            self.ignore_btn.configure(text="Retornar à revisão", command=self._restore_current_ignored_image, state=state)
            return
        if not self.edit_mode and self.list_mode == "ignored_faces":
            self.assign_btn.configure(text="Selecione um rosto ignorado", state="disabled", command=self._confirm)
            self.ignore_btn.configure(text="Retornar à revisão", command=self._restore_current_ignored_faces, state=state)
            return
        self.ignore_btn.configure(text="Ignorar (Espaço)", command=self._ignore_current, state=state)
        self.assign_btn.configure(command=self._confirm)
        if self.edit_mode:
            text = "Salvar edição (Enter)"
            state = "normal" if self.current_path else "disabled"
        elif self._toggles_selection():
            ids = self._current_record_ids()
            marked = bool(ids) and ids <= self.agg_selected
            text = ("Deselecionar" if marked else "Selecionar") + " para editar (Enter)"
            state = "normal" if ids else "disabled"
        elif self.list_mode == "ignored_faces":
            text = "Confirmar identidade (Enter)"
            state = "normal" if self.current_path and self.selected_indices else "disabled"
        else:
            text = "Confirmar identidade (Enter)"
            state = "normal" if self.current_path and (self.selected_indices or self.staged) else "disabled"
        self.assign_btn.configure(text=text, state=state)

    def _start_edit_mode(self):
        if self.edit_mode:
            return
        self.edit_done, self.edit_total = set(), len(self.agg_selected)
        self.edit_resolved_indices.clear()
        self.prev_list, self._edit_shown, self.viewing = self.list_mode, None, None
        self._start_edit_mode_full()
        if self.edit_mode:
            self.edit_total = len(self.edit_items)
            self._sync_queue()
            self._show_current()
            self._refresh_counters()

    def _refresh_edit_records(self):
        # Os índices originais permanecem estáveis no manifesto append-only;
        # apenas os registros ainda ativos pertencem à fila de edição.
        old = {
            int(r["index"]): self.edit_record_face.get(int(r["index"]))
            for r in self.edit_items
        }
        self.job._sync_source_statuses(set(self.job._manifest.get("status", {})))
        self.assigned_records = self.job.list_assignments(include_unassigned=False)
        self.edit_items = [
            r for r in self.assigned_records
            if int(r["index"]) in old and int(r["index"]) not in self.edit_resolved_indices
        ]
        self.edit_record_face = {int(r["index"]): old[int(r["index"])] for r in self.edit_items}
        self.edit_face_by_pair = {self._source_key(r): old[int(r["index"])] for r in self.edit_items}
        self.agg_selected = set(self.edit_record_face)

    def _cancel_edit(self):
        if self.edit_mode and messagebox.askyesno(
                "Cancelar edição", "Deseja realmente cancelar a edição?\nItens já resolvidos continuam salvos."):
            self._exit_edit_mode()

    def _restore_ignored_face(self, face_index: int) -> None:
        if self.current_path is None or face_index not in self.ignored_face_indices:
            return
        path = self.current_path
        self.job.restore_ignored_face(path, face_index)
        self.list_mode = "with_face"
        self.viewing = None
        self._sync_resolved_face_indices()
        self._sync_queue()
        self._show_current()
        self._refresh_counters()
        self._log(f"Rosto #{face_index + 1} de {path.name} devolvido à revisão")

    def _restore_current_ignored_faces(self) -> None:
        if self.current_path is None:
            return
        indices = sorted(self.ignored_face_indices)
        if not indices:
            return
        path = self.current_path
        for index in indices:
            self.job.restore_ignored_face(path, index)
        self.list_mode = "with_face"
        self.viewing = None
        self._sync_resolved_face_indices()
        self._sync_queue()
        self._show_current()
        self._refresh_counters()
        self._log(f"{len(indices)} rosto(s) de {path.name} devolvido(s) à revisão")

    def _restore_current_ignored_image(self) -> None:
        if self.current_path is None:
            return
        path = self.current_path
        self.job.restore_ignored_image(path)
        self.list_mode = "with_face"
        self.viewing = None
        self._sync_queue()
        self._refresh_counters()
        self.detection_requests.put(path)
        self._log(f"Imagem {path.name} devolvida à revisão; detecção facial solicitada")

    def _start_reload_loading(self, path: Path) -> None:
        self._reload_path = path
        self.status_var.set("Recarregando detecção...")
        self.reload_progress.pack(side="right", padx=(0, 8))
        self.reload_progress.start(12)

    def _stop_reload_loading(self) -> None:
        self.reload_progress.stop()
        self.reload_progress.pack_forget()
        self._reload_path = None
        self.status_var.set("Processando")

    def _reload_current_detection(self) -> None:
        if self.current_path is None or self._reload_path is not None:
            return
        path = self.current_path
        key = self.job._relative_key(path)
        if self.job._assigned_face_indices(key):
            messagebox.showwarning(
                "Detecção não recarregada",
                "Esta imagem possui rostos já atribuídos. Remova as associações gravadas antes de recarregar a detecção.",
            )
            return

        current_face_indices = set(range(len(self.current_faces)))
        staged_here = any(
            indices & current_face_indices
            for indices in self.staged.values()
        )
        if staged_here:
            messagebox.showwarning(
                "Detecção não recarregada",
                "Esta imagem possui rostos com badges de associação pendente. Remova as badges antes de recarregar a detecção.",
            )
            return
        if not path.is_file():
            messagebox.showerror("Detecção facial", "O arquivo da imagem não foi encontrado.")
            return
        self._start_reload_loading(path)
        self.detection_requests.put(path)
        self._log(f"Nova detecção facial solicitada para {path.name}")

    def _ignore_current(self):
        if self.current_path is None:
            return
        if self.current_faces:
            self._ignore_current_full()
            return
        self.job.ignore_image(self.current_path)
        self._advance_after_action()


def launch_gallery(job: GalleryJob) -> None:
    """Abre a janela do gerador e bloqueia até o usuário fechar."""
    root = tk.Tk()
    GalleryApp(root, job)
    root.mainloop()
