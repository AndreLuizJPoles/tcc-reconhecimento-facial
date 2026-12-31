"""Interface Desktop do gerador de galerias faciais (100% offline).

Janela escura sem rolagem vertical: foto em destaque à esquerda (enquadramento
ajustável, zoom, pan, tela cheia e menu de contexto), Photo Stack sempre
visível com o preview do recorte alinhado à direita, painel de identidades com
badges ``#N``/``+N`` dos crops da imagem e grafo pesquisável de agregados à
direita. Logs recolhíveis por seta no rodapé.

Os recortes alinhados 112x112 são gravados pelo ``GalleryJob`` em
``<output>/<Identidade>/`` somente após confirmação humana (botão "Confirmar
identidade" ou Enter), nunca automaticamente na detecção.

A detecção roda em thread separada e conversa com o Tkinter somente por
``queue.Queue`` + ``after``: nenhum widget é tocado fora da thread principal.
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.preprocessing import ImageLoadError, load_image

if TYPE_CHECKING:
    from src.gallery_builder import DetectedFace, GalleryJob

POLL_MS = 80
WATCH_POLL_SEC = 2.0
STACK_THUMB = (52, 52)
STACK_PER_ROW = 4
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
AGG_SEARCH_PLACEHOLDER = "Buscar agregados..."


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
    elif sys_platform() == "darwin":
        subprocess.Popen(["open", str(path.parent if path.is_file() else path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)])


def sys_platform() -> str:
    import sys

    return sys.platform


def _ellipsize_for_width(widget: tk.Misc, text: str, *, padding: int = 16) -> str:
    """Abrevia o texto com '…' para caber na largura atual do widget."""
    available = int(widget.winfo_width()) - padding
    if available <= 20:
        return text
    try:
        font = tkfont.Font(font=widget.cget("font"))
    except (tk.TclError, TypeError):
        return text
    if font.measure(text) <= available:
        return text
    # Preserva o prefixo da unidade (ex.: 'E:\') e o sufixo '(Selecionar Diretório)'.
    suffix = "   (Selecionar Diretório)"
    head = ""
    if len(text) >= 3 and text[1:3] == ":\\":
        head = text[:3]
    body = text[len(head):]
    suffix_fit = suffix if font.measure(head + "…" + suffix) <= available else ""
    budget = max(4, available - font.measure(head + "…" + suffix_fit))
    cut = body
    while cut and font.measure(cut) > budget:
        cut = cut[:-1]
    return f"{head}…{cut.rstrip()}{suffix_fit}"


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
        bbox = self.canvas.bbox("all")
        if bbox is None:
            return
        self.canvas.configure(scrollregion=bbox)
        if bbox[3] > self.canvas.winfo_height() + 2:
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
    """Botão que mostra a pasta monitorada com elipses e abre o seletor."""

    def __init__(self, parent: tk.Misc, app: GalleryApp) -> None:
        super().__init__(parent, bg=CARD, highlightthickness=1, highlightbackground=FIELD_BORDER)
        self.app = app
        self.label = tk.Label(
            self, bg=FIELD, fg=INK, font=("Segoe UI", 9), anchor="w", padx=8, pady=3, cursor="hand2",
        )
        self.label.pack(fill="x")
        for widget in (self, self.label):
            widget.bind("<Button-1>", lambda _event: self.app._change_input_dir())
            widget.bind("<Configure>", lambda _event: self.refresh())
        app.dir_buttons.append(self)

    def refresh(self) -> None:
        text = f"{self.app.job.input_dir}   (Selecionar Diretório)"
        self.label.configure(text=_ellipsize_for_width(self.label, text))


class _IdentityList(ttk.Frame):
    """Lista de identidades com badges #N/+N clicáveis e menu de contexto.

    Expõe a API de ``tk.Listbox`` usada pela aplicação (``get``, ``curselection``,
    ``selection_set``, ``selection_clear``, ``see``, ``activate``, ``size``), mas
    permite clicar em cada badge ``#N`` para remover o crop da identidade.
    """

    def __init__(self, parent: tk.Misc, app: GalleryApp) -> None:
        super().__init__(parent, style="TFrame")
        self.app = app
        self.scroll = _ScrollFrame(self, bg=FIELD, height=120)
        self.scroll.frame.pack(fill="both", expand=True)
        self.inner = self.scroll.inner
        self._entries: list[tuple[str, list[tuple[str, str, int]]]] = []
        self._selected = -1

    def render(self, entries: list[tuple[str, list[tuple[str, str, int]]]]) -> None:
        """Renderiza ``(identidade, [(texto, kind, face_index), ...])``."""
        self._entries = entries
        if self._selected >= len(entries):
            self._selected = len(entries) - 1
        for widget in self.inner.winfo_children():
            widget.destroy()
        if not entries:
            tk.Label(self.inner, text="Nenhuma identidade.", bg=FIELD, fg=MUTED,
                     font=("Segoe UI", 9), anchor="w", padx=8, pady=6).pack(fill="x")
            self.scroll._on_configure()
            return
        for pos, (identity, badges) in enumerate(entries):
            selected = pos == self._selected
            bg = "#354657" if selected else FIELD
            row = tk.Frame(self.inner, bg=bg, highlightthickness=0)
            row.pack(fill="x", padx=2, pady=1)
            name = tk.Label(
                row, text=identity, bg=bg, fg=INK if selected else MUTED,
                font=("Segoe UI", 9, "bold" if selected else "normal"),
                anchor="w", cursor="hand2",
            )
            name.pack(side="left", padx=(6, 4), pady=3)
            for command in (name, row):
                command.bind("<Button-1>", lambda _e, ident=identity: self._on_name(ident))
                command.bind("<Button-3>", lambda e, ident=identity: self.app._identity_context_menu(ident, e))
            for text, kind, face_index in badges:
                badge = tk.Label(
                    row, text=text, bg="#234b36" if kind == "agg" else EDIT_BG,
                    fg=SUCCESS if kind == "agg" else SELECTED,
                    font=("Segoe UI", 8, "bold"), padx=4, pady=1, cursor="hand2",
                )
                badge.pack(side="left", padx=(0, 3))
                badge.bind("<Button-1>", lambda _e, ident=identity, k=kind, idx=face_index:
                           self.app._on_badge_click(ident, k, idx))
                badge.bind("<Button-3>", lambda e, ident=identity: self.app._identity_context_menu(ident, e))
        self.scroll._on_configure()

    def _on_name(self, identity: str) -> None:
        if identity in [item[0] for item in self._entries]:
            self._selected = [item[0] for item in self._entries].index(identity)
            self.event_generate("<<ListboxSelect>>")
            self.app._on_identity_name_click(identity)

    def get(self, first: int, last: int | None = None) -> str | tuple[str, ...]:
        texts = [identity + "   " + " ".join(b[0] for b in badges) for identity, badges in self._entries]
        if first < 0:
            first = max(0, len(texts) + first)
        if last is None:
            return texts[first] if 0 <= first < len(texts) else ""
        if last < 0:
            last = max(0, len(texts) + last)
        return tuple(texts[first:last + 1])

    def size(self) -> int:
        return len(self._entries)

    def curselection(self) -> tuple[int, ...]:
        return (self._selected,) if 0 <= self._selected < len(self._entries) else ()

    def selection_set(self, first: int, last: int | None = None) -> None:
        if 0 <= first < len(self._entries):
            self._selected = first

    def selection_clear(self, first: int = 0, last: int | None = None) -> None:
        self._selected = -1

    def activate(self, index: int) -> None:
        self.selection_set(index)

    def see(self, index: int) -> None:
        if 0 <= index < len(self._entries):
            self._selected = index


class GalleryApp:
    """Janela principal: foto em destaque, Photo Stack, identidades e agregados."""

    def __init__(self, root: tk.Tk, job: GalleryJob) -> None:
        self.root = root
        self.job = job
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()

        self.stop_event = getattr(job, "stop_requested", None)
        if not isinstance(self.stop_event, threading.Event):
            self.stop_event = threading.Event()
            job.stop_requested = self.stop_event  # type: ignore[attr-defined]
        self.worker: threading.Thread | None = None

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
        self.staged: dict[str, set[int]] = {}  # identidade -> índices de rosto associados (não gravados)
        self._crop_user_selected = False
        self._identity_display: list[str] = []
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
        self.edit_identities: set[str] = set()
        self._normal_queue_items: list[Path] = []
        self._normal_current_index = -1

        self._done_announced = False
        self._finalized = False

        self._build_ui()
        self._bind_shortcuts()
        if hasattr(job, "log_callback"):
            job.log_callback = lambda message: self.events.put(("log", message))
        self._log(f"Entrada: {job.input_dir}")
        self._log(f"Saída: {job.output_dir}")
        self._log("Iniciando detecção offline com YuNet…")
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        self._start_worker()
        self.root.after(POLL_MS, self._drain_events)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        self.root.title("Face Gallery Manager")
        self.root.geometry("1360x820")
        self.root.minsize(1020, 680)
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
        ttk.Label(header, text="Galerie facial - Gerenciamento de identidades", background=HEADER, foreground=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(1, 0))
        self.paths_var = tk.StringVar()
        self._update_paths_var()
        ttk.Label(header, textvariable=self.paths_var, background=HEADER, foreground=MUTED, font=("Segoe UI", 8)).pack(anchor="w", pady=(1, 0))

        # Corpo sem rolagem vertical: o canvas e as listas se ajustam à janela.
        body = ttk.Frame(self.root, style="TFrame")
        body.pack(fill="both", expand=True)

        progress_head = ttk.Frame(body, padding=(14, 5, 14, 0))
        progress_head.pack(fill="x")
        self.progress_title = tk.StringVar(value="Imagem 0 de 0")
        self.progress_pct = tk.StringVar(value="0% concluído")
        ttk.Label(progress_head, textvariable=self.progress_title, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(progress_head, textvariable=self.progress_pct, foreground=MUTED, font=("Segoe UI", 9)).pack(side="right", padx=(0, 8))
        self.finish_btn = ttk.Button(progress_head, text="Finalizar", style="Accent.TButton", command=self._finish)
        self.progress = ttk.Progressbar(body, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=14, pady=(4, 4))

        counters = ttk.Frame(body, padding=(14, 0, 14, 3))
        counters.pack(fill="x")
        self.counter_vars: dict[str, tk.StringVar] = {}
        for label, key in (("Processadas", "processed"), ("Com rosto", "with_face"), ("Sem rosto", "no_face"), ("Erros", "errors"), ("Atribuídas", "assigned")):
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
            font=("Segoe UI", 9, "bold"), anchor="w", padx=10, pady=5,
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

        self.photo_dir_btn = _DirectoryButton(center, self)
        self.photo_dir_btn.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        # Altura mínima pequena; o grid expande o canvas ao espaço livre disponível.
        self.canvas = tk.Canvas(center, bg=PHOTO_BG, highlightthickness=1, highlightbackground=BORDER, height=140, takefocus=1)
        self.canvas.grid(row=3, column=0, sticky="nsew", pady=(0, 2))
        self._bind_photo_canvas(self.canvas)
        self.canvas.bind("<Configure>", lambda _event: self.root.after_idle(self._render_photo))

        self.framing_hint = tk.Label(
            center, text="", bg=CARD, fg=SELECTED, font=("Segoe UI", 8), anchor="w",
        )
        self.framing_hint.grid(row=2, column=0, sticky="ew")

        meta = ttk.Frame(center, style="Card.TFrame")
        meta.grid(row=4, column=0, sticky="ew", pady=(1, 3))
        self.photo_dims = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_dims.pack(side="left")
        self.photo_name = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_name.pack(side="right")

        stack_zone = ttk.Frame(center, style="Card.TFrame")
        stack_zone.grid(row=5, column=0, sticky="ew", pady=(2, 0))
        stack_head = ttk.Frame(stack_zone, style="Card.TFrame")
        stack_head.pack(fill="x", pady=(0, 2))
        ttk.Label(stack_head, text="Photo Stack", style="Section.TLabel").pack(side="left")
        ttk.Label(stack_head, text="Sempre visível · 1-9 associa o crop à identidade selecionada", style="Muted.TLabel").pack(side="left", padx=10)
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
        self.preview_info = tk.Label(preview, text="Selecione um crop para ver o recorte.", bg=CARD, fg=MUTED,
                                     font=("Segoe UI", 8), anchor="w", justify="left", wraplength=190)
        self.preview_info.pack(fill="x", pady=(0, 4))
        self._render_stack()
        self._render_preview()

        # Direita: identidades e grafo de agregados.
        side = ttk.Frame(main, style="Card.TFrame", padding=10)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(2, weight=1)
        side.rowconfigure(4, weight=2)
        side.columnconfigure(0, weight=1)

        ttk.Label(side, text="Identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(side, textvariable=self.search_var)
        self.search_entry.grid(row=1, column=0, sticky="ew", pady=(4, 4))
        self._set_entry_placeholder(self.search_entry, self.search_var, SEARCH_PLACEHOLDER)

        list_frame = ttk.Frame(side, style="Card.TFrame")
        list_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 6))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.identity_list = tk.Listbox(
            list_frame, selectmode="browse", activestyle="none", font=("Segoe UI", 9),
            bg=FIELD, fg=INK, selectbackground=ACCENT, selectforeground="#ffffff",
            highlightthickness=1, highlightbackground=FIELD_BORDER, relief="flat", exportselection=False,
        )
        self.identity_list.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.identity_list.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.identity_list.configure(yscrollcommand=scroll.set)
        self.identity_list.bind("<<ListboxSelect>>", self._on_identity_selected)
        self.identity_list.bind("<Button-1>", self._on_identity_click)
        self.search_var.trace_add("write", lambda *_: self._refresh_identities())

        form = ttk.Frame(side, style="Card.TFrame")
        form.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        form.columnconfigure(0, weight=1)
        ttk.Label(form, text="Nova identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.new_identity_var = tk.StringVar()
        self.new_identity_entry = ttk.Entry(form, textvariable=self.new_identity_var)
        self.new_identity_entry.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        self._set_entry_placeholder(self.new_identity_entry, self.new_identity_var, NEW_IDENTITY_PLACEHOLDER)
        ttk.Label(form, text="1 campo: 'thiago souza silva' -> Thiago_Souza_Silva (sem limite de sobrenomes)", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=(0, 6))
        ttk.Button(form, text="Criar identidade", style="Accent.TButton", command=self._create_identity).grid(row=3, column=0, sticky="ew")

        # Grafo de agregados com busca, seleção em árvore e ações de diretório.
        agg_head = ttk.Frame(side, style="Card.TFrame")
        agg_head.grid(row=4, column=0, sticky="ew", pady=(0, 4))
        agg_head.columnconfigure(0, weight=1)
        ttk.Label(agg_head, text="Agregados", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.assigned_count = ttk.Label(agg_head, text="0", style="Muted.TLabel")
        self.assigned_count.grid(row=0, column=1, sticky="e", padx=(0, 6))
        ttk.Button(agg_head, text="Abrir pasta", command=self._open_output_dir).grid(row=0, column=2, padx=(0, 4))
        ttk.Button(agg_head, text="Editar", command=self._change_output_dir).grid(row=0, column=3)

        self.agg_search_var = tk.StringVar()
        self.agg_search_entry = ttk.Entry(side, textvariable=self.agg_search_var)
        self.agg_search_entry.grid(row=5, column=0, sticky="ew", pady=(2, 4))
        self._set_entry_placeholder(self.agg_search_entry, self.agg_search_var, AGG_SEARCH_PLACEHOLDER)
        self.agg_search_var.trace_add("write", lambda *_: self._refresh_assignments())

        agg_tools = ttk.Frame(side, style="Card.TFrame")
        agg_tools.grid(row=6, column=0, sticky="ew", pady=(0, 4))
        self.select_all_btn = ttk.Button(agg_tools, text="Selecionar todos", command=self._select_all_agg)
        self.select_all_btn.pack(side="left")

        agg_scroll = self._make_scrollable(side, bg=FIELD, height=200)
        agg_scroll.frame.grid(row=7, column=0, sticky="nsew")
        self.graph_frame = agg_scroll.inner

        abtns = ttk.Frame(side, style="Card.TFrame")
        abtns.grid(row=8, column=0, sticky="ew", pady=(6, 0))
        abtns.columnconfigure(0, weight=1)
        self.edit_assigned_btn = ttk.Button(abtns, text="Editar selecionados", style="Accent.TButton", command=self._start_edit_mode)
        self.edit_assigned_btn.grid(row=0, column=0, sticky="ew")
        ttk.Button(abtns, text="Desagregar", command=self._unassign_selected).grid(row=1, column=0, sticky="ew", pady=(4, 0))

        # Ações sempre visíveis (fora da área rolável).
        actions = ttk.Frame(self.root, padding=(16, 6, 16, 6))
        actions.pack(fill="x")
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.ignore_btn = ttk.Button(actions, text="Ignorar (Espaço)", command=self._ignore_current)
        self.ignore_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.assign_btn = ttk.Button(actions, text="Confirmar identidade (Enter)", style="Accent.TButton", command=self._assign_selected)
        self.assign_btn.grid(row=0, column=1, sticky="ew")
        nav = ttk.Frame(actions)
        nav.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(nav, text="◀ Anterior", command=self._prev_photo).pack(side="left")
        ttk.Button(nav, text="Próxima ▶", command=self._next_photo).pack(side="left", padx=6)
        self.nav_label = ttk.Label(nav, text="0 / 0", foreground=MUTED, font=("Segoe UI", 9))
        self.nav_label.pack(side="left", padx=6)
        self.cancel_edit_btn = ttk.Button(nav, text="Cancelar edição", command=self._exit_edit_mode)
        self.cancel_edit_btn.pack(side="right")

        # Logs recolhíveis por seta (começa fechado, sempre visível).
        log_panel = ttk.Frame(self.root, padding=(16, 0, 16, 8))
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

    class _ScrollFrame:
        """Container com rolagem vertical para manter todos os widgets acessíveis."""

        def __init__(self, parent: tk.Misc, *, bg: str, height: int | None = None) -> None:
            self.frame = tk.Frame(parent, bg=bg, highlightthickness=0)
            self.canvas = tk.Canvas(self.frame, bg=bg, highlightthickness=0, bd=0, height=height)
            self.vbar = ttk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=self.vbar.set)
            self.vbar.pack(side="right", fill="y")
            self.canvas.pack(side="left", fill="both", expand=True)
            self.inner = ttk.Frame(self.canvas, style="TFrame")
            self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
            self.inner.bind("<Configure>", self._on_configure)
            self.canvas.bind("<Configure>", self._on_canvas_configure)
            self._bind_wheel(self.canvas)
            self._bind_wheel(self.inner)

        def _on_configure(self, _event: Any = None) -> None:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))

        def _on_canvas_configure(self, event: Any) -> None:
            self.canvas.itemconfigure(self.window_id, width=event.width)

        def _bind_wheel(self, widget: tk.Misc) -> None:
            def on_wheel(event: Any) -> None:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            widget.bind("<MouseWheel>", on_wheel)

    def _make_scrollable(self, parent: tk.Misc, *, bg: str, height: int | None = None) -> _ScrollFrame:
        return self._ScrollFrame(parent, bg=bg, height=height)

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
        return self.root.focus_get() in (self.search_entry, self.new_identity_entry, self.agg_search_entry)

    def _focus_photo(self) -> None:
        """Devolve o foco à foto para que 1-9, Espaço e Enter ajam sobre os rostos."""
        try:
            self.canvas.focus_set()
        except tk.TclError:
            self.root.focus_set()

    def _update_paths_var(self) -> None:
        self.paths_var.set(f"Entrada: {self.job.input_dir}  |  Saida: {self.job.output_dir}")

    def _log(self, message: str) -> None:
        line = f"[{_timestamp()}] {message}\n"
        self.log_count += 1
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > MAX_LOGS:
            self.log_text.delete("1.0", f"{lines - MAX_LOGS}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        self._update_log_toggle()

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

    def _open_output_dir(self) -> None:
        self.job.output_dir.mkdir(parents=True, exist_ok=True)
        _open_in_explorer(self.job.output_dir)
        self._log(f"Pasta dos agregados aberta: {self.job.output_dir}")

    def _change_output_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Escolher pasta da galeria (agregados)", initialdir=str(self.job.output_dir))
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
        self.assigned_face_indices.clear()
        self.ignored_face_indices.clear()
        self.agg_selected.clear()
        self.faces_by_path.clear()
        self.face_photos.clear()
        self.view_state.clear()
        self._done_announced = False
        self._update_paths_var()
        self._log(f"Diretório alterado. Entrada: {input_dir} | Saída: {output_dir}")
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
        self.root.bind("<F11>", self._key_fullscreen)
        self.root.bind("<Control-0>", self._key_reset_framing)
        for key in ("<plus>", "<KP_Add>", "<minus>", "<KP_Subtract>"):
            self.root.bind(key, self._key_zoom)
        for n in range(1, 10):
            self.root.bind(str(n), lambda e, i=n - 1: self._key_select_rank(e, i))
            self.root.bind(f"<Shift-{n}>", lambda e, i=n - 1: self._key_select_rank(e, i, additive=True))
        for entry in (self.search_entry, self.agg_search_entry, self.new_identity_entry):
            entry.bind("<Escape>", lambda _e: self._focus_photo())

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

    def _key_identity_up(self, event: Any) -> str | None:
        if self.root.focus_get() is self.new_identity_entry:
            return None
        self._move_identity_selection(-1)
        return "break"

    def _key_identity_down(self, event: Any) -> str | None:
        if self.root.focus_get() is self.new_identity_entry:
            return None
        self._move_identity_selection(1)
        return "break"

    def _key_space(self, event: Any) -> str | None:
        if self._search_active() or self.edit_mode:
            return None
        self._ignore_current()
        return "break"

    def _key_enter(self, event: Any) -> str | None:
        focused = self.root.focus_get()
        if isinstance(focused, tk.Text):
            return None
        if focused is self.new_identity_entry:
            self._create_identity()
            return "break"
        if isinstance(focused, (tk.Button, ttk.Button)) and focused is not self.assign_btn:
            return None  # Enter aciona o botão com foco; não dispara confirmação extra
        if self.edit_mode:
            self._save_edit()
            return "break"
        self._assign_selected()
        if focused in (self.search_entry, self.agg_search_entry):
            self._focus_photo()
        return "break"

    def _key_fullscreen(self, event: Any) -> str | None:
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

    def _key_select_rank(self, event: Any, rank: int, *, additive: bool = False) -> str | None:
        if self._search_active():
            return None
        self._select_face_by_confidence_rank(rank, additive=additive)
        return "break"

    def _ordered_face_indices(self) -> list[int]:
        """Ordem por confiança sempre válida para ``current_faces`` (evita índice obsoleto)."""
        n = len(self.current_faces)
        valid = [i for i in self.confidence_order if 0 <= i < n]
        if len(valid) != n or len(set(valid)) != n:
            valid = sorted(range(n), key=lambda i: self.current_faces[i].det_score, reverse=True)
            self.confidence_order = valid
            self.rank_by_index = {idx: rank + 1 for rank, idx in enumerate(valid)}
        return valid

    def _select_face_by_confidence_rank(self, rank: int, *, additive: bool = False) -> None:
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

    def _move_identity_selection(self, delta: int) -> None:
        size = self.identity_list.size()
        if size <= 0:
            return
        cur = self.identity_list.curselection()
        idx = cur[0] if cur else 0
        idx = max(0, min(size - 1, idx + delta))
        self.identity_list.selection_clear(0, "end")
        self.identity_list.selection_set(idx)
        self.identity_list.see(idx)
        self.identity_list.activate(idx)

    # ------------------------------------------------------------- Identity

    def _refresh_identities(self) -> None:
        from src.gallery_builder import normalize_identity

        identities = sorted(set(self.job.identities()) | self.pending_identities)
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

        current = self.identity_list.curselection()
        selected = self.identity_list.get(current[0]) if current else None
        typed = self._typed_identity()
        self.identity_list.delete(0, "end")
        for identity in identities_to_show:
            self.identity_list.insert("end", identity)
        target = typed or selected
        if target in identities_to_show:
            i = identities_to_show.index(target)
            self.identity_list.selection_set(i)
            self.identity_list.see(i)
        elif identities_to_show:
            self.identity_list.selection_set(0)

    def _typed_identity(self) -> str | None:
        raw = self.new_identity_var.get().strip()
        if not raw or raw == NEW_IDENTITY_PLACEHOLDER:
            return None
        from src.gallery_builder import normalize_identity

        try:
            return normalize_identity(raw)
        except ValueError:
            return None

    def _create_identity(self) -> None:
        """Valida e mostra a identidade na lista, sem gravar recortes."""
        raw = self.new_identity_var.get().strip()
        from src.gallery_builder import normalize_identity

        try:
            identity = normalize_identity(raw)
        except ValueError as error:
            self._log(f"Identidade inválida: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        existing = self.job.identities()
        from src.gallery_builder import identity_key

        if any(name != identity and identity_key(name) == identity_key(identity) for name in existing):
            messagebox.showwarning(
                "Identidade inválida",
                f"Já existe a identidade '{identity}'. Selecione-a na lista para não dividir a pessoa.",
            )
            return
        # A identidade aparece imediatamente nas opções, sem criar pasta nem crop.
        self.pending_identities.add(identity)
        self._clear_new_identity_field()
        self._log(f"Identidade criada nas opções: {identity} (aguardando confirmação de fotos)")
        self._refresh_identities()
        self._focus_photo()
        for i in range(self.identity_list.size()):
            if self.identity_list.get(i) == identity:
                self.identity_list.selection_clear(0, "end")
                self.identity_list.selection_set(i)
                self.identity_list.see(i)
                break
        self._refresh_counters()

    def _chosen_identity(self) -> str | None:
        typed = self._typed_identity()
        if typed:
            return typed
        selection = self.identity_list.curselection()
        if selection:
            return self.identity_list.get(selection[0])
        return None

    def _refresh_counters(self) -> None:
        stats = self.job.stats()
        total = int(stats.get("total", 0))
        processed = int(stats.get("processed", 0))
        pending = int(self.job.pending_review_count()) if hasattr(self.job, "pending_review_count") else 0
        reviewed = max(0, total - pending)
        pct = 100.0 if total > 0 and processed >= total and pending == 0 else min(99.0, 100.0 * reviewed / max(1, total))
        self.progress["value"] = pct
        self.progress_title.set(f"Imagem {min(processed + 1, total) if total else 0} de {total}")
        self.progress_pct.set(f"{int(pct)}% concluído")
        for key, label in (("processed", "Processadas"), ("with_face", "Com rosto"), ("no_face", "Sem rosto"), ("errors", "Erros"), ("assigned", "Atribuídas")):
            self.counter_vars[key].set(f"{label}: {stats.get(key, 0)}")
        done = total > 0 and processed >= total and pending == 0
        self.status_var.set("EDITANDO" if self.edit_mode else ("Concluído" if done else "Processando"))
        if done and not self._finalized and not self.finish_btn.winfo_ismapped():
            self.finish_btn.pack(side="right", padx=(0, 8))
        elif (not done or self._finalized) and self.finish_btn.winfo_ismapped():
            self.finish_btn.pack_forget()

    # ----------------------------------------------------- Grafo de agregados

    def _refresh_assignments(self) -> None:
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

    def _render_graph(self, groups: dict[str, list[dict[str, Any]]]) -> None:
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
            self.edit_banner.pack(fill="x", padx=16, pady=(6, 0))
            self.assign_btn.configure(text="Salvar edição (Enter)")
            self.ignore_btn.configure(state="disabled")
            self.cancel_edit_btn.pack(side="right")
            self.edit_assigned_btn.configure(text="Editar selecionados", state="disabled")
        else:
            self.assign_btn.configure(text="Confirmar identidade (Enter)")
            self.ignore_btn.configure(state="normal")
            self.cancel_edit_btn.pack_forget()
            self.edit_assigned_btn.configure(text="Editar selecionados", state="normal")

        if not groups:
            tk.Label(self.graph_frame, text="Nenhum agregado para mostrar.", bg=FIELD, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", padx=8, pady=8)
            self._update_select_all_label()
            return

        for identity in sorted(groups):
            children = groups[identity]
            expanded = self.agg_expanded.get(identity, True)
            indices = [int(item["index"]) for item in children]
            # Mesmo colapsado ou filtrado pela busca, os filhos pertencem ao grupo
            # e são incluídos na seleção do pai / "Selecionar todos".
            self.agg_visible_children[identity] = indices
            group_var = tk.IntVar(value=0)
            self.agg_group_vars[identity] = group_var

            row = tk.Frame(self.graph_frame, bg=FIELD)
            row.pack(fill="x", padx=4, pady=(4, 0))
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
            name_label = tk.Label(row, text=f"{identity} ({len(children)}){tag}", bg=FIELD,
                                  fg=SELECTED if tag else INK, font=("Segoe UI", 9, "bold"),
                                  anchor="w", cursor="hand2")
            name_label.pack(side="left", fill="x", expand=True)
            name_label.bind("<Button-1>", lambda _e, ident=identity: self._toggle_graph_group_selection(ident))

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

    def _sync_all_graph_vars(self) -> None:
        for idx, var in self.agg_child_vars.items():
            var.set(1 if idx in self.agg_selected else 0)
        for identity in self.agg_group_vars:
            self._sync_group_var(identity)
        self._update_select_all_label()

    def _on_agg_child_toggle(self) -> None:
        """Sincroniza ``agg_selected`` a partir das checkboxes visíveis."""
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
        """Um clique no nome do pai seleciona (ou limpa) todos os seus filhos."""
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
        """Seleciona/limpa todos os itens do grafo filtrado, inclusive pais colapsados."""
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
                found_any = False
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
                    self._log(f"Carregando {payload.name}")
                elif kind == "log":
                    self._log(str(payload))
                elif kind == "detected":
                    path, faces, error = payload
                    self._on_detection(path, faces, error)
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
                    self._log(f"Erro: {payload}")
                    messagebox.showerror("Face Gallery Manager", str(payload))
                    self._refresh_counters()
        except queue.Empty:
            pass
        if not self.stop_event.is_set():
            self.root.after(POLL_MS, self._drain_events)

    def _on_detection(self, path: Path, faces: list[DetectedFace], error: str | None) -> None:
        if error:
            self._log(f"Erro em {path.name}: {error}")
        elif not faces:
            self._log(f"Sem rosto: {path.name}")
        else:
            self._log(f"YuNet: {len(faces)} rosto(s) detectado(s) em {path.name}")
            self._log("Alinhamento facial concluído")
        self.faces_by_path[path] = faces
        if path not in self.queue_items:
            self.queue_items.append(path)
        if self.current_index == -1:
            self.current_index = 0
            self._show_current()
        elif not self.edit_mode and self._current_is_reviewed() and self.current_index == len(self.queue_items) - 2:
            self.current_index = len(self.queue_items) - 1
            self._show_current()
        else:
            self._refresh_counters()
        self._refresh_counters()
        self._render_stack()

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
            self.confidence_order = []
            self.rank_by_index = {}
            self.assigned_face_indices.clear()
            self.ignored_face_indices.clear()
            return False
        path = self.queue_items[self.current_index]
        if self.current_path == path:
            return self.current_image is not None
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
        self.current_faces = list(self.faces_by_path.get(path, []))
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

    def _show_current(self) -> None:
        self.stack_expanded = False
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
            self._render_stack()
            self._render_preview()
            self._update_framing_hint()
            return

        assert self.current_image is not None and self.current_path is not None
        if self.edit_mode:
            matched = {
                self.edit_record_face[int(item["index"])]
                for item in self.edit_items
                if int(item["index"]) in self.edit_record_face
                and self._source_path_for_record(item) == self.current_path
            }
            if matched:
                self.selected_indices = set(matched)
        self._render_photo()
        height, width = self.current_image.shape[:2]
        self.photo_dims.configure(text=f"{width} × {height}")
        self.photo_name.configure(text=self.current_path.name)
        n_faces = len(self.current_faces)
        self.face_count_badge.configure(text=f"{n_faces} rosto" if n_faces == 1 else f"{n_faces} rostos")
        self.nav_label.configure(text=f"{self.current_index + 1} / {len(self.queue_items)}")
        self.assign_btn.configure(state="normal" if self.selected_indices or self.edit_mode else "disabled")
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
            if index in self.ignored_face_indices:
                color = (110, 110, 110)
                label = "ignorado"
            elif index in self.assigned_face_indices:
                color = (90, 200, 120)
                label = "atribuído"
            elif index in self.selected_indices:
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
            self._toggle_face(index)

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
            return None  # deixa a rolagem da janela funcionar sobre a foto
        step = 1.1 if event.delta > 0 else 1.0 / 1.1
        self._adjust_zoom(step, canvas)
        return "break"

    def _on_canvas_right_click(self, event: Any, canvas: tk.Canvas) -> None:
        menu = tk.Menu(self.root, tearoff=0, bg=FIELD, fg=INK, activebackground=ACCENT, activeforeground="#ffffff")
        if self.current_path is not None:
            menu.add_command(label="Ver no diretório", command=self._show_current_in_directory)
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

    def _add_tile(self, parent: tk.Frame, photo: tk.PhotoImage | None, text: str, selected: bool = False, command: Any = None) -> tk.Frame:
        bg = "#354657" if selected else FIELD
        tile = tk.Frame(parent, bg=bg, highlightthickness=2 if selected else 1,
                        highlightbackground=SELECTED if selected else FIELD_BORDER,
                        cursor="hand2" if command else "", width=100, height=104)
        tile.pack_propagate(False)
        if photo is not None:
            tk.Label(tile, image=photo, bg=bg).pack(pady=(4, 2))
        else:
            tk.Label(tile, text="+", bg=bg, fg=INK, font=("Segoe UI", 18)).pack(expand=True)
        tk.Label(tile, text=text, bg=bg, fg=MUTED, font=("Segoe UI", 8)).pack(pady=(0, 4))
        if command:
            tile.bind("<Button-1>", lambda _event: command())
            for child in tile.winfo_children():
                child.bind("<Button-1>", lambda _event: command())
        return tile

    def _render_stack(self) -> None:
        for widget in self.stack_frame.winfo_children():
            widget.destroy()

        if self.stack_expanded:
            row = tk.Frame(self.stack_frame, bg=CARD)
            row.pack(anchor="w", pady=6)
            for rank, index in enumerate(self._ordered_face_indices(), start=1):
                face = self.current_faces[index]
                photo = self._face_thumb(face)
                mark = " ✓" if index in self.assigned_face_indices else (" ⊘" if index in self.ignored_face_indices else "")
                label = f"#{rank} ({face.det_score:.2f}){mark}"
                self._add_tile(row, photo, label, selected=index in self.selected_indices,
                               command=lambda i=index: self._toggle_face(i)).pack(side="left", padx=(0, 8))
            self._add_tile(row, None, "+", command=self._add_more_clicked).pack(side="left")
            return

        selected = [i for i in sorted(self.selected_indices) if i < len(self.current_faces)]
        holder = tk.Frame(self.stack_frame, bg=CARD)
        holder.pack(anchor="w", pady=4)
        for slot, index in enumerate(selected[:STACK_SLOTS]):
            photo = self._face_thumb(self.current_faces[index])
            if photo is None:
                continue
            tile = tk.Frame(holder, bg=CARD, highlightthickness=1, highlightbackground=SELECTED)
            tk.Label(tile, image=photo, bg=CARD).pack(padx=2, pady=2)
            tile.place(x=slot * 22, y=(slot % 2) * 4)
            tile.bind("<Button-1>", lambda _event, i=index: self._toggle_face(i))
        offset = len(selected[:STACK_SLOTS]) * 22 + 8
        self._add_tile(holder, None, "+", command=self._add_more_clicked).place(x=offset, y=0)
        if len(selected) > STACK_SLOTS:
            tk.Label(holder, text=f"+{len(selected) - STACK_SLOTS}", bg=SELECTED, fg=INK,
                     font=("Segoe UI", 8, "bold")).place(x=offset + 100, y=0)
        if not selected:
            tk.Label(holder, text="Selecione rostos (clique ou 1-9; Shift+soma). Passe o mouse para abrir a grade.",
                     bg=CARD, fg=MUTED, font=("Segoe UI", 9)).place(x=0, y=40)

    def _expand_stack(self, _event: Any = None) -> None:
        if not self.stack_expanded:
            self.stack_expanded = True
            self._render_stack()

    def _collapse_stack(self, _event: Any = None) -> None:
        if self.stack_expanded:
            self.stack_expanded = False
            self._render_stack()

    def _toggle_face(self, index: int) -> None:
        if not (0 <= index < len(self.current_faces)):
            return
        if index in self.selected_indices:
            self.selected_indices.remove(index)
        else:
            self.selected_indices.add(index)
        self._focus_photo()
        self._show_current()

    def _render_preview(self) -> None:
        """Mostra o recorte alinhado, bbox e det_score antes da confirmação."""
        for widget in self.preview_box.winfo_children():
            widget.destroy()
        selected = [i for i in sorted(self.selected_indices) if i < len(self.current_faces)]
        if not selected or not self.current_faces:
            self.preview_info.configure(text="Selecione um rosto para ver o recorte antes de confirmar.")
            return
        last = selected[-1]
        face = self.current_faces[last]
        try:
            self.preview_photo = _bgr_to_photoimage(face.aligned, (112, 112))
            tk.Label(self.preview_box, image=self.preview_photo, bg=CARD).pack(side="left", padx=(0, 10))
        except ValueError as error:
            self._log(f"Preview indisponível: {error}")
        x1, y1, x2, y2 = face.bbox
        rank = self.rank_by_index.get(last, last + 1)
        self.preview_info.configure(
            text=(
                f"#{rank} de {len(self.current_faces)} por confiança | "
                f"det_score={face.det_score:.3f} | bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) | 112x112 | "
                f"{len(selected)} selecionado(s); confirmar com Enter"
            )
        )

    def _add_more_clicked(self) -> None:
        self.stack_expanded = True
        self._render_stack()
        if self.current_faces:
            self._log("Grade aberta: clique nos rostos para selecionar.")
        else:
            self._next_photo()

    # ------------------------------------------------------ Ações de galeria

    def _clear_new_identity_field(self) -> None:
        self.new_identity_var.set(NEW_IDENTITY_PLACEHOLDER)
        self.new_identity_entry.delete(0, "end")

    def _on_identity_click(self, _event: Any = None) -> None:
        # Clicar numa identidade da lista usa ela, limpando texto pendente no campo.
        self.root.after_idle(self._clear_new_identity_field)

    def _on_identity_selected(self, _event: Any = None) -> None:
        pass

    def _assign_selected(self) -> None:
        if not self.selected_indices or self.current_path is None:
            if self.current_path is not None and not self.selected_indices and self.current_faces:
                self._log("Selecione ao menos um rosto (clique ou tecla 1-9).")
            return
        try:
            identity = self._chosen_identity()
            if not identity:
                messagebox.showinfo("Face Gallery Manager", "Escolha uma identidade existente ou crie uma nova.")
                return
            faces = [self.current_faces[i] for i in sorted(self.selected_indices)]
            saved = self.job.assign_identity(identity, faces)
        except ValueError as error:
            self._log(f"Identidade inválida/bloqueada: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        except (OSError, cv2.error) as error:
            self._log(f"Erro ao associar ou gravar recortes: {error}")
            messagebox.showerror("Erro ao gravar", str(error))
            return

        self.pending_identities.discard(identity)
        self._log(f"{identity}: {len(saved)} recorte(s) gravado(s) de {len(faces)} selecionado(s)")
        self.assigned_face_indices.update(self.selected_indices)
        self.selected_indices.clear()
        self._refresh_identities()
        self._refresh_assignments()
        self._refresh_counters()
        self._render_preview()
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

    def _ignore_current(self) -> None:
        if self.current_path is None or self.edit_mode:
            return
        # Ignora somente o(s) rosto(s) selecionado(s); se nada estiver marcado,
        # usa o primeiro rosto ainda não resolvido — nunca a imagem inteira.
        candidates = [i for i in sorted(self.selected_indices) if 0 <= i < len(self.current_faces)]
        if not candidates:
            remaining = [
                i for i in self._ordered_face_indices()
                if i not in self.assigned_face_indices and i not in self.ignored_face_indices
            ]
            candidates = remaining[:1]
        if not candidates:
            return
        faces = [self.current_faces[i] for i in candidates]
        self.job.ignore_faces(faces)
        self._log(f"Ignorado(s) {len(faces)} rosto(s) de {self.current_path.name}")
        self.ignored_face_indices.update(candidates)
        self.selected_indices.difference_update(candidates)
        self._refresh_counters()
        self._advance_after_action()
        if self.current_path is not None and not self._current_is_reviewed() and not self.selected_indices:
            remaining = [
                i for i in self._ordered_face_indices()
                if i not in self.assigned_face_indices and i not in self.ignored_face_indices
            ]
            if remaining:
                self.selected_indices = {remaining[0]}
                self._show_current()

    def _advance_after_action(self) -> None:
        """Avança quando todos os rostos da imagem atual foram revisados."""
        key = self.job._relative_key(self.current_path) if self.current_path is not None else None
        status = self.job._manifest.setdefault("status", {}).get(key, {}) if key else {}
        n_faces = int(status.get("n_faces", 0))
        assigned = int(status.get("assigned", 0))
        ignored = status.get("status") == "ignored"
        resolved = assigned + len(self.ignored_face_indices)
        if ignored or (n_faces > 0 and resolved >= n_faces) or not self.current_faces:
            if self.current_index < len(self.queue_items) - 1:
                self.current_index += 1
        self._show_current()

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

    def _start_edit_mode(self) -> None:
        """Carrega os itens marcados no grafo no mesmo fluxo das fotos pendentes."""
        if self.edit_mode:
            return
        indices = self._selected_assignment_indices()
        if not indices:
            messagebox.showinfo("Editar agregados", "Marque um ou mais itens no grafo de agregados para editar.")
            return
        by_index = {int(item["index"]): item for item in self.assigned_records}
        items = [by_index[i] for i in indices if i in by_index]
        if not items:
            return

        edit_queue: list[Path] = []
        self.edit_record_face.clear()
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
                    "Editar agregados",
                    f"Não foi possível localizar o rosto de {source.name} na imagem. "
                    "Desagregue e reagrague manualmente.",
                )
                return
            self.edit_record_face[int(item["index"])] = face_idx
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
        self.frame_edit_mode = False
        self._refresh_identities()
        self._show_current()
        self._refresh_assignments()
        self._refresh_counters()
        self._log(f"Modo edição aberto para {len(items)} item(ns): {', '.join(sorted(self.edit_identities))}")

    def _save_edit(self) -> None:
        if not self.edit_mode or not self.edit_items:
            return
        try:
            identity = self._chosen_identity() or next(iter(self.edit_identities))
            from src.gallery_builder import normalize_identity

            identity = normalize_identity(identity)
        except ValueError as error:
            self._log(f"Identidade inválida: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        indices = [int(item["index"]) for item in self.edit_items]
        faces: list[DetectedFace] = []
        for item in self.edit_items:
            source = self._source_path_for_record(item)
            face_idx = self.edit_record_face[int(item["index"])]
            faces.append(self.faces_by_path[source][face_idx])
        try:
            saved = self.job.reassign(indices, identity, faces)
        except ValueError as error:
            self._log(f"Edição bloqueada: {error}")
            messagebox.showwarning("Editar agregados", str(error))
            return
        except (OSError, cv2.error) as error:
            self._log(f"Erro ao salvar edição: {error}")
            messagebox.showerror("Erro ao salvar edição", str(error))
            return
        self._log(f"Edição salva: {len(indices)} item(ns) -> {identity} ({len(saved)} novo(s) crop(s))")
        self.pending_identities.discard(identity)
        self._exit_edit_mode()

    def _exit_edit_mode(self) -> None:
        if not self.edit_mode:
            return
        self.edit_mode = False
        self.edit_items = []
        self.edit_record_face.clear()
        self.edit_identities.clear()
        self.queue_items = self._normal_queue_items
        self.current_index = self._normal_current_index
        self.current_path = None
        self.edit_banner.pack_forget()
        self._refresh_assignments()
        self._refresh_identities()
        self._show_current()
        self._refresh_counters()
        self._log("Modo edição encerrado")

    def _unassign_selected(self) -> None:
        indices = self._selected_assignment_indices()
        if not indices:
            messagebox.showinfo("Agregados", "Marque um ou mais itens no grafo para desagregar.")
            return
        by_index = {int(item["index"]): item for item in self.assigned_records}
        labels = [f"{by_index[i].get('identity', '')} <- {Path(str(by_index[i].get('source_path', ''))).name}"
                  for i in indices if i in by_index]
        if not messagebox.askyesno("Desagregar", f"Desagregar {len(labels)} item(ns)?\n" + "\n".join(labels)):
            return
        done = 0
        for idx in indices:
            try:
                self.job.unassign(idx, delete_crop=False)
                done += 1
            except (ValueError, OSError) as error:
                self._log(f"Falha ao desagregar item {idx}: {error}")
        self._log(f"Desagregados: {done} item(ns) (crops preservados no disco)")
        self.agg_selected.clear()
        if self.edit_mode:
            self._exit_edit_mode()
        else:
            self._refresh_assignments()
            self._refresh_counters()
            self._refresh_identities()

    def _finish(self) -> None:
        stats = self.job.stats()
        total = int(stats.get("total", 0))
        processed = int(stats.get("processed", 0))
        pending = int(self.job.pending_review_count()) if hasattr(self.job, "pending_review_count") else 0
        if total == 0 or processed < total or pending > 0:
            if not messagebox.askyesno("Finalizar", "Ainda há imagens pendentes. Deseja finalizar mesmo assim?"):
                return
        self._finalized = True
        self._on_close()

    def _on_close(self) -> None:
        self._close_fullscreen()
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=2.0)
        try:
            self.root.destroy()
        except Exception:
            pass


def launch_gallery(job: GalleryJob) -> None:
    """Abre a janela do gerador e bloqueia até o usuário fechar."""
    root = tk.Tk()
    GalleryApp(root, job)
    root.mainloop()
