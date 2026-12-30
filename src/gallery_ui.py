"""Interface Desktop do gerador de galerias faciais (100% offline).

Janela escura com a foto em destaque à esquerda, Photo Stack dos rostos
selecionados (expande em grade ao passar o mouse), painel de identidades à
direita e logs expansíveis no rodapé. Os recortes alinhados 112x112 são gravados
pelo ``GalleryJob`` em ``<output>/<Identidade>/`` somente após confirmação
humana (botão "Confirmar identidade"), nunca automaticamente na detecção.

Ferramenta local de organização: NÃO conforme à ISO/IEC 19795-6:2012 nem
ISO/IEC 19795-10:2024, NÃO é relatório público de impacto. Sem campos
demográficos; 100% offline com pesos locais.

A detecção roda em thread separada e conversa com o Tkinter somente por
``queue.Queue`` + ``after``: nenhum widget é tocado fora da thread principal.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.preprocessing import ImageLoadError, load_image

if TYPE_CHECKING:
    from src.gallery_builder import DetectedFace, GalleryJob

POLL_MS = 80
CANVAS_SIZE = (620, 460)
STACK_THUMB = (72, 72)
STACK_SLOTS = 8
MAX_LOGS = 400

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
PHOTO_BG = "#f2f2f2"
BORDER = "#2c353f"
# Cores BGR para cv2 (a paleta acima é a mesma em hexadecimal RGB).
BGR_ACCENT = (176, 112, 32)
BGR_SELECTED = (60, 178, 240)


def _bgr_to_photoimage(image: np.ndarray, max_size: tuple[int, int]) -> tk.PhotoImage:
    """Converte um array BGR (OpenCV) em ``tk.PhotoImage`` via PNG em memória."""
    height, width = image.shape[:2]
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


class GalleryApp:
    """Janela principal: foto em destaque, Photo Stack e painel de identidades."""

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
        self.faces_by_path: dict[Path, list[DetectedFace]] = {}
        self.face_photos: dict[tuple[Path, int], tk.PhotoImage] = {}
        self.main_photo: tk.PhotoImage | None = None
        self.rects: dict[int, tuple[int, int, int, int]] = {}
        self.stack_expanded = False

        self._build_ui()
        if hasattr(job, "log_callback"):
            job.log_callback = lambda message: self.events.put(("log", message))
        self._log(f"Entrada: {job.input_dir}")
        self._log(f"Saída: {job.output_dir}")
        self._log("Iniciando detecção offline com YuNet…")
        self._refresh_identities()
        self._refresh_counters()
        self._start_worker()
        self.root.after(POLL_MS, self._drain_events)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        self.root.title("Face Gallery Manager")
        self.root.geometry("940x800")
        self.root.minsize(820, 680)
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
        style.configure("TButton", font=("Segoe UI", 9), background=FIELD, foreground=INK, borderwidth=0)
        style.map("TButton", background=[("active", "#3a4652")])
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), background=ACCENT, foreground="#ffffff", borderwidth=0)
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
        style.configure("TProgressbar", troughcolor=FIELD, background=ACCENT, borderwidth=0, thickness=5)
        style.configure("TEntry", fieldbackground=FIELD, foreground=INK, borderwidth=1, padding=6)
        style.map("TEntry", bordercolor=[("focus", ACCENT)])

        header = ttk.Frame(self.root, style="Header.TFrame", padding=(18, 12, 18, 4))
        header.pack(fill="x")
        head_row = ttk.Frame(header, style="Header.TFrame")
        head_row.pack(fill="x")
        ttk.Label(head_row, text="Face Gallery Manager", style="Title.TLabel").pack(side="left")
        self.status_var = tk.StringVar(value="Processando")
        ttk.Label(head_row, textvariable=self.status_var, style="Status.TLabel").pack(side="right")
        ttk.Label(
            header,
            text="Galerie facial - Gerenciamento de identidades",
            background=HEADER,
            foreground=MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(
            header,
            text="Ferramenta local de organizacao - NAO conforme ISO/IEC 19795-6:2012 nem 19795-10:2024 - NAO e relatorio publico de impacto - 100% offline",
            background=HEADER,
            foreground=MUTED,
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(2, 0))
        self.input_note = ttk.Label(
            header,
            text=f"Entrada: {self.job.input_dir}  |  Saida: {self.job.output_dir}",
            background=HEADER,
            foreground=MUTED,
            font=("Segoe UI", 8),
        )
        self.input_note.pack(anchor="w", pady=(2, 6))

        progress_head = ttk.Frame(self.root, padding=(18, 10, 18, 0))
        progress_head.pack(fill="x")
        self.progress_title = tk.StringVar(value="Imagem 0 de 0")
        self.progress_pct = tk.StringVar(value="0% concluído")
        ttk.Label(progress_head, textvariable=self.progress_title, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(progress_head, textvariable=self.progress_pct, foreground=MUTED, font=("Segoe UI", 9)).pack(side="right")
        self.progress = ttk.Progressbar(self.root, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=18, pady=(6, 10))

        counters = ttk.Frame(self.root, padding=(18, 0, 18, 8))
        counters.pack(fill="x")
        self.counter_vars: dict[str, tk.StringVar] = {}
        for label, key in (
            ("Processadas", "processed"),
            ("Com rosto", "with_face"),
            ("Sem rosto", "no_face"),
            ("Erros", "errors"),
            ("Atribuídas", "assigned"),
        ):
            var = tk.StringVar(value=f"{label}: 0")
            self.counter_vars[key] = var
            ttk.Label(counters, textvariable=var, foreground=MUTED, font=("Segoe UI", 8)).pack(side="left", padx=(0, 14))

        body = ttk.Frame(self.root, padding=(18, 0, 18, 8))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=1, minsize=250)
        body.rowconfigure(0, weight=1)

        # Esquerda: foto em destaque, navegação e Photo Stack.
        center = ttk.Frame(body, style="Card.TFrame", padding=12)
        center.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        center.rowconfigure(2, weight=1)
        center.columnconfigure(0, weight=1)

        photo_head = ttk.Frame(center, style="Card.TFrame")
        photo_head.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(photo_head, text="Imagem detectada", style="Section.TLabel").pack(side="left")
        self.face_count_badge = ttk.Label(photo_head, text="", foreground=SUCCESS, font=("Segoe UI", 9, "bold"))
        self.face_count_badge.pack(side="right")

        self.canvas = tk.Canvas(
            center,
            width=CANVAS_SIZE[0],
            height=CANVAS_SIZE[1],
            bg=PHOTO_BG,
            highlightthickness=0,
        )
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas_text = self.canvas.create_text(
            CANVAS_SIZE[0] // 2,
            CANVAS_SIZE[1] // 2,
            text="Aguardando detecção das primeiras imagens…",
            fill="#606a76",
            font=("Segoe UI", 11),
        )
        meta = ttk.Frame(center, style="Card.TFrame")
        meta.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        self.photo_dims = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_dims.pack(side="left")
        self.photo_name = ttk.Label(meta, text="", style="Muted.TLabel")
        self.photo_name.pack(side="right")

        stack_zone = ttk.Frame(center, style="Card.TFrame")
        stack_zone.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(stack_zone, text="Photo Stack", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            stack_zone,
            text="Clique no rosto para selecionar; passe o mouse na pilha para abrir a grade.",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(2, 6))
        self.stack_frame = tk.Frame(stack_zone, bg=CARD, height=116)
        self.stack_frame.pack(fill="x")
        self.stack_frame.pack_propagate(False)
        self.stack_frame.bind("<Enter>", self._expand_stack)
        self.stack_frame.bind("<Leave>", self._collapse_stack)
        self._render_stack()

        preview = ttk.Frame(center, style="Card.TFrame")
        preview.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(preview, text="Preview do recorte alinhado", style="Section.TLabel").pack(anchor="w")
        self.preview_box = tk.Frame(preview, bg=CARD)
        self.preview_box.pack(fill="x", pady=(6, 0))
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_info = ttk.Label(preview, text="Selecione um rosto para ver o recorte antes de confirmar.", style="Muted.TLabel")
        self.preview_info.pack(anchor="w", pady=(4, 0))
        self._render_preview()

        # Direita: identidades existentes + nova identidade.
        side = ttk.Frame(body, style="Card.TFrame", padding=12)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(1, weight=1)
        side.columnconfigure(0, weight=1)

        ttk.Label(side, text="Identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        list_frame = ttk.Frame(side, style="Card.TFrame")
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(6, 8))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.identity_list = tk.Listbox(
            list_frame,
            selectmode="browse",
            activestyle="none",
            font=("Segoe UI", 9),
            bg=FIELD,
            fg=INK,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            highlightthickness=1,
            highlightbackground=FIELD_BORDER,
            relief="flat",
        )
        self.identity_list.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.identity_list.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.identity_list.configure(yscrollcommand=scroll.set)
        self.identity_list.bind("<<ListboxSelect>>", self._on_identity_selected)

        form = ttk.Frame(side, style="Card.TFrame")
        form.grid(row=2, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        ttk.Label(form, text="Nova identidade", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.name_vars = [tk.StringVar(), tk.StringVar(), tk.StringVar()]
        for row, placeholder in enumerate(("Nome", "Sobrenome", "Sobrenome (opc.)"), start=1):
            entry = ttk.Entry(form, textvariable=self.name_vars[row - 1])
            entry.grid(row=row, column=0, sticky="ew", pady=(0, 6))
            entry.insert(0, placeholder)
            entry.bind("<FocusIn>", self._make_placeholder_blank(entry, placeholder))
            entry.bind("<FocusOut>", self._restore_placeholder(entry, placeholder))
        self.identity_note = ttk.Label(form, text="Ex.: Thiago_Souza", style="Muted.TLabel")
        self.identity_note.grid(row=4, column=0, sticky="w", pady=(0, 8))
        ttk.Button(form, text="Criar identidade", style="Accent.TButton", command=self._create_identity).grid(
            row=5, column=0, sticky="ew"
        )

        actions = ttk.Frame(self.root, padding=(18, 0, 18, 8))
        actions.pack(fill="x")
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        ttk.Button(actions, text="Ignorar", command=self._ignore_current).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.assign_btn = ttk.Button(
            actions, text="Confirmar identidade", style="Accent.TButton", command=self._assign_selected
        )
        self.assign_btn.grid(row=0, column=1, sticky="ew")
        nav = ttk.Frame(actions)
        nav.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(nav, text="Anterior", command=self._prev_photo).pack(side="left")
        ttk.Button(nav, text="Próxima", command=self._next_photo).pack(side="left", padx=6)
        self.nav_label = ttk.Label(nav, text="0 / 0", foreground=MUTED, font=("Segoe UI", 9))
        self.nav_label.pack(side="left", padx=6)

        # Rodapé: logs expansíveis.
        log_panel = ttk.Frame(self.root)
        log_panel.pack(fill="x", padx=18, pady=(0, 10))
        log_head = ttk.Frame(log_panel)
        log_head.pack(fill="x")
        self.log_visible = tk.BooleanVar(value=True)
        self.log_toggle = tk.Checkbutton(
            log_head,
            text="Logs do processamento",
            variable=self.log_visible,
            command=self._toggle_logs,
            bg=BG,
            fg=INK,
            selectcolor=BG,
            activebackground=BG,
            activeforeground=INK,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            highlightthickness=0,
        )
        self.log_toggle.pack(side="left")
        self.log_badge = tk.StringVar(value="0 processadas")
        tk.Label(log_head, textvariable=self.log_badge, bg=BG, fg=SUCCESS, font=("Segoe UI", 9, "bold")).pack(side="right")
        self.log_frame = tk.Frame(log_panel, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        self.log_text = tk.Text(
            self.log_frame,
            height=6,
            bg=CARD,
            fg=INK,
            font=("Consolas", 9),
            wrap="word",
            relief="flat",
            highlightthickness=0,
        )
        log_scroll = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set, state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        log_scroll.pack(side="right", fill="y", pady=6)
        self.log_frame.pack(fill="x", pady=(6, 0))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _make_placeholder_blank(entry: ttk.Entry, placeholder: str):
        def handler(_event: Any) -> None:
            if entry.get() == placeholder:
                entry.delete(0, "end")
        return handler

    @staticmethod
    def _restore_placeholder(entry: ttk.Entry, placeholder: str):
        def handler(_event: Any) -> None:
            if not entry.get().strip():
                entry.insert(0, placeholder)
        return handler

    def _log(self, message: str) -> None:
        line = f"[{_timestamp()}] {message}\n"
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > MAX_LOGS:
            self.log_text.delete("1.0", f"{lines - MAX_LOGS}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _toggle_logs(self) -> None:
        if self.log_visible.get():
            self.log_frame.pack(fill="x", pady=(6, 0))
        else:
            self.log_frame.pack_forget()

    def _refresh_identities(self) -> None:
        from src.gallery_builder import normalize_identity

        identities = self.job.identities()
        current = self.identity_list.curselection()
        selected = identities[current[0]] if current else None
        typed = self._typed_identity()
        self.identity_list.delete(0, "end")
        for identity in identities:
            self.identity_list.insert("end", identity)
        target = typed or selected
        if target in identities:
            self.identity_list.selection_set(identities.index(target))
        elif identities:
            self.identity_list.selection_set(0)

    def _typed_identity(self) -> str | None:
        """Identidade digitada no formulário, se válida."""
        parts = [var.get().strip() for var in self.name_vars if var.get().strip() not in ("", "Sobrenome (opc.)")]
        if not parts:
            return None
        from src.gallery_builder import normalize_identity

        try:
            return normalize_identity(" ".join(parts))
        except ValueError:
            return None

    def _refresh_counters(self) -> None:
        stats = self.job.stats()
        total = int(stats.get("total", 0))
        processed = int(stats.get("processed", 0))
        self.progress["value"] = min(100.0, 100.0 * processed / max(1, total))
        self.progress_title.set(f"Imagem {min(processed + 1, total) if total else 0} de {total}")
        self.progress_pct.set(f"{int(self.progress['value'])}% concluído")
        self.log_badge.set(f"{processed} processadas")
        self.status_var.set("Concluído" if total and processed >= total else "Processando")
        for key, label in (
            ("processed", "Processadas"),
            ("with_face", "Com rosto"),
            ("no_face", "Sem rosto"),
            ("errors", "Erros"),
            ("assigned", "Atribuídas"),
        ):
            self.counter_vars[key].set(f"{label}: {stats.get(key, 0)}")

    # ------------------------------------------------------------- Thread

    def _start_worker(self) -> None:
        self.worker = threading.Thread(target=self._worker_loop, name="gallery-detector", daemon=True)
        self.worker.start()

    def _worker_loop(self) -> None:
        try:
            for path in self.job.iter_new_images():
                if self.stop_event.is_set():
                    break
                self.events.put(("processing", path))
                try:
                    faces = self.job.detect_image(path)
                except FileNotFoundError as error:
                    self.job.record_result(path, [], error=error)
                    self.events.put(("fatal", str(error)))
                    break
                except (ImageLoadError, ValueError, cv2.error, OSError) as error:
                    self.job.record_result(path, [], error=error)
                    self.events.put(("detected", (path, [], str(error))))
                    continue
                self.job.record_result(path, faces, error=None)
                self.events.put(("detected", (path, faces, None)))
            self.events.put(("done", None))
        except Exception as error:  # noqa: BLE001 - a thread não pode derrubar a UI
            self.events.put(("fatal", f"Falha inesperada na detecção: {error}"))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "processing":
                    self._log(f"Carregando {payload.name}")
                elif kind == "log":
                    self._log(str(payload))
                elif kind == "detected":
                    path, faces, error = payload
                    self._on_detection(path, faces, error)
                elif kind == "done":
                    self._log("Detecção concluída. Aguardando identificação…")
                    self._refresh_counters()
                    self._refresh_identities()
                elif kind == "fatal":
                    self._log(f"Erro: {payload}")
                    messagebox.showerror("Face Gallery Manager", str(payload))
                    self._refresh_counters()
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self._drain_events)

    def _on_detection(
        self,
        path: Path,
        faces: list[DetectedFace],
        error: str | None,
    ) -> None:
        if error:
            self._log(f"Erro em {path.name}: {error}")
        elif not faces:
            self._log(f"Sem rosto: {path.name}")
        else:
            self._log(f"YuNet: {len(faces)} rosto(s) detectado(s) em {path.name}")
            self._log("Alinhamento facial concluído")
        self.faces_by_path[path] = faces
        self.queue_items.append(path)
        if self.current_index == -1:
            self.current_index = 0
            self._show_current()
        else:
            self._refresh_counters()
        self._render_stack()

    # ------------------------------------------------------------- Fotos

    def _load_current(self) -> bool:
        if not (0 <= self.current_index < len(self.queue_items)):
            self.current_path = None
            self.current_image = None
            self.current_faces = []
            self.selected_indices.clear()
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
            return False
        self.current_path = path
        self.current_image = image
        # As detecções já vieram do worker via evento; não reexecute o detector aqui.
        self.current_faces = list(self.faces_by_path.get(path, []))
        self.selected_indices.clear()
        return True

    def _show_current(self) -> None:
        self.stack_expanded = False
        if not self._load_current():
            self.canvas.delete("all")
            self.canvas.create_text(
                CANVAS_SIZE[0] // 2,
                CANVAS_SIZE[1] // 2,
                text="Nenhuma foto pendente" if self.current_path is None else "Imagem ilegível",
                fill="#606a76",
                font=("Segoe UI", 11),
            )
            self.photo_title = None
            self.face_count_badge.configure(text="")
            self.photo_dims.configure(text="")
            self.photo_name.configure(text="")
            self.nav_label.configure(text="0 / 0")
            self.assign_btn.configure(state="disabled")
            self._render_stack()
            self._render_preview()
            return

        assert self.current_image is not None and self.current_path is not None
        display, transform = self._fit_image(self.current_image)
        annotated = display.copy()
        self.rects = {}
        for index, face in enumerate(self.current_faces):
            x1, y1, x2, y2 = self._scaled_bbox(face.bbox, transform)
            self.rects[index] = (x1, y1, x2, y2)
            color = BGR_SELECTED if index in self.selected_indices else BGR_ACCENT
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{index + 1} ({face.det_score:.2f})"
            cv2.putText(
                annotated,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        self.canvas.delete("all")
        self.main_photo = _bgr_to_photoimage(annotated, CANVAS_SIZE)
        self.canvas.create_image(
            CANVAS_SIZE[0] // 2,
            CANVAS_SIZE[1] // 2,
            image=self.main_photo,
            anchor="center",
        )

        height, width = self.current_image.shape[:2]
        self.photo_dims.configure(text=f"{width} × {height}")
        self.photo_name.configure(text=self.current_path.name)
        n_faces = len(self.current_faces)
        self.face_count_badge.configure(text=f"{n_faces} rosto" if n_faces == 1 else f"{n_faces} rostos")
        self.nav_label.configure(text=f"{self.current_index + 1} / {len(self.queue_items)}")
        self.assign_btn.configure(state="normal" if self.selected_indices else "disabled")
        self._render_stack()
        self._render_preview()

    @staticmethod
    def _fit_image(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """Ajusta a foto ao canvas mantendo proporção e devolve a transformação."""
        height, width = image.shape[:2]
        scale = min(CANVAS_SIZE[0] / max(width, 1), CANVAS_SIZE[1] / max(height, 1), 1.0)
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        offset_x = (CANVAS_SIZE[0] - new_w) // 2
        offset_y = (CANVAS_SIZE[1] - new_h) // 2
        canvas = np.full((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), 242, dtype=np.uint8)
        canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
        return canvas, (scale, float(offset_x), float(offset_y), 0.0)

    @staticmethod
    def _scaled_bbox(
        bbox: tuple[float, float, float, float],
        transform: tuple[float, float, float, float],
    ) -> tuple[int, int, int, int]:
        scale, offset_x, offset_y, _ = transform
        x1, y1, x2, y2 = bbox
        return (
            int(round(x1 * scale + offset_x)),
            int(round(y1 * scale + offset_y)),
            int(round(x2 * scale + offset_x)),
            int(round(y2 * scale + offset_y)),
        )

    def _on_canvas_click(self, event: Any) -> None:
        if not self.current_faces:
            return
        for index, (x1, y1, x2, y2) in self.rects.items():
            if x1 <= event.x <= x2 and y1 <= event.y <= y2:
                self._toggle_face(index)
                return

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
        self,
        parent: tk.Frame,
        photo: tk.PhotoImage | None,
        text: str,
        selected: bool = False,
        command: Any = None,
    ) -> tk.Frame:
        bg = "#354657" if selected else FIELD
        tile = tk.Frame(
            parent,
            bg=bg,
            highlightthickness=2 if selected else 1,
            highlightbackground=SELECTED if selected else FIELD_BORDER,
            cursor="hand2" if command else "",
            width=100,
            height=104,
        )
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
            for index, face in enumerate(self.current_faces):
                if index not in self.selected_indices:
                    continue
                photo = self._face_thumb(face)
                self._add_tile(
                    row,
                    photo,
                    f"Rosto {index + 1}",
                    selected=index in self.selected_indices,
                    command=lambda i=index: self._toggle_face(i),
                ).pack(side="left", padx=(0, 8))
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
            # Deslocamento e alternância vertical dão o efeito de pilha sem depender de PIL.
            try:
                angle = -6 + (slot % 3) * 6
                if hasattr(photo, "rotate"):
                    tile.winfo_children()[0].configure(image=photo.rotate(angle))
            except (AttributeError, tk.TclError):
                pass
            tile.bind("<Button-1>", lambda _event, i=index: self._toggle_face(i))
        offset = len(selected[:STACK_SLOTS]) * 22 + 8
        self._add_tile(holder, None, "+", command=self._add_more_clicked).place(x=offset, y=0)
        if len(selected) > STACK_SLOTS:
            tk.Label(
                holder,
                text=f"+{len(selected) - STACK_SLOTS}",
                bg=SELECTED,
                fg=INK,
                font=("Segoe UI", 8, "bold"),
            ).place(x=offset + 100, y=0)
        if not selected:
            tk.Label(
                holder,
                text="Selecione rostos na foto ou passe o mouse para abrir a grade",
                bg=CARD,
                fg=MUTED,
                font=("Segoe UI", 9),
            ).pack(side="left", padx=(0, 8))

    def _expand_stack(self, _event: Any = None) -> None:
        if not self.stack_expanded:
            self.stack_expanded = True
            self._render_stack()

    def _collapse_stack(self, _event: Any = None) -> None:
        if self.stack_expanded:
            self.stack_expanded = False
            self._render_stack()

    def _toggle_face(self, index: int) -> None:
        if index in self.selected_indices:
            self.selected_indices.remove(index)
        else:
            self.selected_indices.add(index)
        self._show_current()

    def _render_preview(self) -> None:
        """Mostra o recorte alinhado, bbox e det_score antes da confirmação."""
        for widget in self.preview_box.winfo_children():
            widget.destroy()
        selected = [i for i in sorted(self.selected_indices) if i < len(self.current_faces)]
        if not selected or not self.current_faces:
            self.preview_info.configure(text="Selecione um rosto para ver o recorte antes de confirmar.")
            return
        face = self.current_faces[selected[-1]]
        try:
            self.preview_photo = _bgr_to_photoimage(face.aligned, (112, 112))
            tk.Label(self.preview_box, image=self.preview_photo, bg=CARD).pack(side="left", padx=(0, 10))
        except ValueError as error:
            self._log(f"Preview indisponível: {error}")
        x1, y1, x2, y2 = face.bbox
        bbox_text = f"bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})"
        self.preview_info.configure(
            text=(
                f"Rosto {selected[-1] + 1} de {len(self.current_faces)} | "
                f"det_score={face.det_score:.3f} | {bbox_text} | 112x112 | "
                f"confirmado apenas ao clicar em 'Confirmar identidade'"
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

    def _on_identity_selected(self, _event: Any = None) -> None:
        selection = self.identity_list.curselection()
        if selection:
            for var in self.name_vars:
                var.set("")

    def _create_identity(self) -> None:
        """Valida e registra a identidade digitada, sem gravar recortes."""
        from src.gallery_builder import normalize_identity

        parts = [var.get().strip() for var in self.name_vars]
        if not any(parts):
            messagebox.showinfo("Face Gallery Manager", "Preencha Nome e Sobrenome.")
            return
        try:
            identity = normalize_identity(" ".join(parts))
        except ValueError as error:
            self._log(f"Identidade inválida: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        self._log(f"Identidade pronta: {identity}")
        self._refresh_identities()
        self._refresh_counters()

    def _chosen_identity(self) -> str | None:
        from src.gallery_builder import normalize_identity

        parts = [var.get().strip() for var in self.name_vars]
        if any(parts):
            return normalize_identity(" ".join(parts))
        selection = self.identity_list.curselection()
        if selection:
            return self.identity_list.get(selection[0])
        return None

    def _assign_selected(self) -> None:
        if not self.selected_indices or self.current_path is None:
            return
        try:
            identity = self._chosen_identity()
            if not identity:
                messagebox.showinfo(
                    "Face Gallery Manager",
                    "Escolha uma identidade existente ou preencha Nome e Sobrenome.",
                )
                return
            faces = [self.current_faces[i] for i in sorted(self.selected_indices)]
            saved = self.job.assign_identity(identity, faces)
        except ValueError as error:
            self._log(f"Identidade inválida: {error}")
            messagebox.showwarning("Identidade inválida", str(error))
            return
        except (OSError, cv2.error) as error:
            self._log(f"Erro ao associar ou gravar recortes: {error}")
            messagebox.showerror("Erro ao gravar", str(error))
            return

        self._log(f"{identity}: {len(saved)} recorte(s) gravado(s)")
        for var in self.name_vars:
            var.set("")
        self.selected_indices.clear()
        self._refresh_identities()
        self._refresh_counters()
        self._render_preview()
        self._advance_after_action()

    def _ignore_current(self) -> None:
        if self.current_path is None:
            return
        self.job.ignore_faces(self.current_faces)
        self._log(f"Ignorada: {self.current_path.name}")
        self._refresh_counters()
        self._advance_after_action()

    def _advance_after_action(self) -> None:
        if self.current_index < len(self.queue_items) - 1:
            self.current_index += 1
        else:
            self.current_index = -1
        self._show_current()

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.worker.join(timeout=2.0)
        self.root.destroy()


def launch_gallery(job: GalleryJob) -> None:
    """Abre a janela do gerador e bloqueia até o usuário fechar."""
    root = tk.Tk()
    GalleryApp(root, job)
    root.mainloop()
