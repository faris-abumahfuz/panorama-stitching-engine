"""Interactive Panorama Stitching Studio (v1.4 — strictly classical engine).

Uses the unified classical pipeline in ``src/pipeline.py`` (zero ML/AI,
zero ``cv2.Stitcher``, zero ``cv2.findHomography``) with a two-stage cache:
1. ``prepare_geometry`` (match graph, distractor rejection, self-calibration,
   MST rotations, sparse rotational bundle adjustment).
2. ``render_from_geometry`` (inverse spherical/cylindrical/planar/stereographic/
   mercator warp, global gain compensation, seam finding, multi-band/feather
   blending, boundary handling, and objective classical metrics).
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np

from src.pipeline import (
    SUPPORTED_BLEND_MODES,
    SUPPORTED_BOUNDARY_MODES,
    SUPPORTED_FEATURE_METHODS,
    SUPPORTED_PROJECTIONS,
    SUPPORTED_SEAM_METHODS,
    PreparedGeometry,
    StitchConfig,
    StitchResult,
    prepare_geometry,
    render_from_geometry,
)
from src.utils import load_images

# Preview / Export tuning
PREVIEW_MAX_WIDTH = 1200
PREVIEW_WORK_MAX_DIM = 900
PREVIEW_MAX_CANVAS_DIM = 2200

HD_WORK_MAX_DIM = 1200
HD_MAX_CANVAS_DIM = 8000

# Theme palette (dark studio)
BG_ROOT = "#18191f"
BG_SIDEBAR = "#202128"
BG_CARD = "#17181e"
BG_INPUT = "#101116"
BG_VIEWPORT = "#121317"
BG_GALLERY = "#171820"
BG_ZOOMBAR = "#1e2029"
FG_TEXT = "#ecf0f1"
FG_MUTED = "#95a5a6"
FG_DIM = "#7f8c8d"
ACCENT_PURPLE = "#9b59b6"
ACCENT_TEAL = "#1abc9c"
ACCENT_BLUE = "#3498db"
ACCENT_ORANGE = "#e67e22"
ACCENT_GREEN = "#27ae60"
ACCENT_RED = "#c0392b"
ACCENT_WARN = "#f39c12"
ACCENT_ERR = "#e74c3c"


def resize_max_width(img: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale an image proportionally if its width exceeds ``max_width``."""
    h, w = img.shape[:2]
    if w <= max_width or w <= 0 or h <= 0:
        return img
    new_h = max(1, int(round(h * (max_width / float(w)))))
    return cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)


def crop_to_photoimage(bgr_crop: np.ndarray, out_w: int, out_h: int) -> tk.PhotoImage:
    """Convert a BGR (or grayscale) numpy crop into a Tk PhotoImage via PPM."""
    target_w = max(1, int(out_w))
    target_h = max(1, int(out_h))
    interp = cv2.INTER_NEAREST if target_w > bgr_crop.shape[1] * 2 else cv2.INTER_AREA
    resized = cv2.resize(bgr_crop, (target_w, target_h), interpolation=interp)
    if resized.ndim == 2:
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(resized[:, :, :3], cv2.COLOR_BGR2RGB)
    ppm_header = f"P6 {rgb.shape[1]} {rgb.shape[0]} 255\n".encode("ascii")
    return tk.PhotoImage(data=ppm_header + rgb.tobytes(), format="PPM")


def save_image_unicode_safe(path: Path, image: np.ndarray) -> None:
    """Encode and write an image safely even when the path contains Unicode characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), 95]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        params = []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise IOError(f"Failed to encode image as '{ext}'.")
    path.write_bytes(encoded.tobytes())


def _focal_override_px(
    images: list[np.ndarray], auto_focal: bool, focal_mult: float
) -> float | None:
    """Compute focal override in pixels relative to median image width."""
    if auto_focal or not images:
        return None
    ref_w = float(np.median([im.shape[1] for im in images]))
    return max(1.0, float(focal_mult) * ref_w)


def _fmt_num(value: Any, precision: int = 2, suffix: str = "") -> str:
    """Format a numeric metric safely, handling None / inf / nan."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(v):
        return "nan"
    if np.isinf(v):
        return f"∞{suffix}" if v > 0 else f"-∞{suffix}"
    return f"{v:.{precision}f}{suffix}"


def _short_stem(path: Path, max_len: int = 10) -> str:
    stem = path.stem
    if len(stem) <= max_len:
        return stem
    return stem[: max_len - 1] + "…"


class PanoramaStudioApp:
    """Tkinter desktop studio wrapping the unified v1.4 classical stitching engine."""

    def __init__(self, root: tk.Tk, auto_stitch: bool = True):
        self.root = root
        self.root.title("Panorama Stitching Studio — v1.4 Classical")
        self.root.geometry("1480x880")
        self.root.minsize(1024, 640)
        self.root.configure(bg=BG_ROOT)

        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Dataset state
        self.current_folder: Path | None = None
        self.image_paths: list[Path] = []
        self.full_images: list[np.ndarray] = []
        self.preview_images: list[np.ndarray] = []
        self.selected_indices: list[int] = []
        self.thumb_widgets: list[tuple[tk.Frame, tk.Label]] = []
        self.thumb_photo_refs: list[tk.PhotoImage] = []

        # Cached two-stage pipeline state
        self.prepared_geom: PreparedGeometry | None = None
        self.prepared_geom_key: tuple[Any, ...] | None = None
        self.hd_geom: PreparedGeometry | None = None
        self.hd_geom_key: tuple[Any, ...] | None = None
        self.last_result: StitchResult | None = None

        # UI / execution state
        self.is_busy = False
        self.applied_params: dict[str, Any] | None = None
        self._last_status_msg = "Ready"
        self._last_status_color = "#2ecc71"
        self.last_error: str | None = None
        self.current_bgr: np.ndarray | None = None
        self.tk_img_ref: tk.PhotoImage | None = None

        # Viewport zoom / pan
        self.zoom_factor = 1.0
        self.pan_cx = 0.5
        self.pan_cy = 0.5
        self._drag_start: tuple[int, int, float, float] | None = None

        # Startup folder load (data/raw if present and >= 2 images)
        startup_loaded = False
        startup_msg = "Open a folder with >= 2 overlapping images to begin."
        default_dir = Path("data/raw")
        if default_dir.exists() and default_dir.is_dir():
            try:
                self._load_folder_into_state(default_dir)
                startup_loaded = True
                startup_msg = f"Loaded {len(self.preview_images)} images from {default_dir}"
            except Exception as e:
                startup_msg = f"No valid default set in data/raw ({e}) — click Open Folder..."

        self._configure_ttk_styles()
        self._build_layout()
        self._rebuild_gallery_thumbnails()
        self._refresh_gallery_ui()
        self._update_metrics_panel(None)
        self.update_ui_state(preserve_status=True)

        if startup_loaded:
            self._set_status(startup_msg, "#2ecc71")
            if auto_stitch:
                self.root.after(50, self.trigger_stitch)
        else:
            self.lbl_image.config(
                image="",
                text="No images loaded.\n\nClick 'Open Folder...' to choose a directory\nof overlapping photos (unordered, multi-row, or 360°).",
                fg=FG_MUTED,
            )
            self._set_status(startup_msg, ACCENT_WARN)

    # ------------------------------------------------------------------
    # Thread safety & lifecycle
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        self._closing = True
        try:
            self.progress.stop()
        except Exception:
            pass
        self.root.destroy()

    def _schedule_ui(self, fn) -> None:
        """Safely marshal a callback onto the Tk main thread if not closing."""
        if self._closing:
            return

        def runner():
            if self._closing:
                return
            try:
                if not self.root.winfo_exists():
                    return
            except tk.TclError:
                return
            fn()

        try:
            self.root.after(0, runner)
        except (RuntimeError, tk.TclError):
            pass

    # ------------------------------------------------------------------
    # Styling & Layout
    # ------------------------------------------------------------------

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background="#2c2e38",
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
            bordercolor="#383b47",
            lightcolor="#2c2e38",
            darkcolor="#17181e",
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT), ("disabled", "#1b1c22")],
            foreground=[("readonly", FG_TEXT), ("disabled", FG_DIM)],
            selectbackground=[("readonly", "#2c3e50")],
            selectforeground=[("readonly", FG_TEXT)],
        )
        style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor=BG_INPUT,
            background=ACCENT_TEAL,
            bordercolor=BG_CARD,
            lightcolor=ACCENT_TEAL,
            darkcolor=ACCENT_TEAL,
        )
        style.configure(
            "Dark.Vertical.TScrollbar",
            troughcolor=BG_SIDEBAR,
            background="#383b47",
            bordercolor=BG_SIDEBAR,
            arrowcolor=FG_MUTED,
        )
        style.configure(
            "Dark.Horizontal.TScrollbar",
            troughcolor=BG_GALLERY,
            background="#383b47",
            bordercolor=BG_GALLERY,
            arrowcolor=FG_MUTED,
        )

    def _build_layout(self) -> None:
        # ---- Left scrollable sidebar ----
        sidebar_outer = tk.Frame(self.root, width=415, bg=BG_SIDEBAR)
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y)
        sidebar_outer.pack_propagate(False)

        self.sidebar_canvas = tk.Canvas(
            sidebar_outer, bg=BG_SIDEBAR, highlightthickness=0, bd=0
        )
        self.sidebar_vscroll = ttk.Scrollbar(
            sidebar_outer,
            orient=tk.VERTICAL,
            command=self.sidebar_canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_vscroll.set)
        self.sidebar_vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sidebar = tk.Frame(self.sidebar_canvas, bg=BG_SIDEBAR, padx=14, pady=12)
        self._sidebar_window_id = self.sidebar_canvas.create_window(
            (0, 0), window=sidebar, anchor="nw"
        )

        def _on_sidebar_configure(_event=None):
            self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

        def _on_canvas_configure(event):
            self.sidebar_canvas.itemconfigure(self._sidebar_window_id, width=event.width)

        sidebar.bind("<Configure>", _on_sidebar_configure)
        self.sidebar_canvas.bind("<Configure>", _on_canvas_configure)

        # Scope sidebar mouse-wheel scrolling only when pointer is inside sidebar
        def _bind_sidebar_wheel(_event):
            self.sidebar_canvas.bind_all("<MouseWheel>", self._on_sidebar_wheel)
            self.sidebar_canvas.bind_all("<Button-4>", self._on_sidebar_wheel)
            self.sidebar_canvas.bind_all("<Button-5>", self._on_sidebar_wheel)

        def _unbind_sidebar_wheel(_event):
            self.sidebar_canvas.unbind_all("<MouseWheel>")
            self.sidebar_canvas.unbind_all("<Button-4>")
            self.sidebar_canvas.unbind_all("<Button-5>")

        sidebar_outer.bind("<Enter>", _bind_sidebar_wheel)
        sidebar_outer.bind("<Leave>", _unbind_sidebar_wheel)

        # Header
        hdr = tk.Frame(sidebar, bg=BG_SIDEBAR)
        hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            hdr,
            text="PANORAMA STUDIO",
            font=("Segoe UI", 13, "bold"),
            fg="#ffffff",
            bg=BG_SIDEBAR,
        ).pack(side=tk.LEFT)
        tk.Label(
            hdr,
            text="v1.4 CLASSICAL",
            font=("Segoe UI", 7, "bold"),
            fg="#121317",
            bg=ACCENT_TEAL,
            padx=6,
            pady=2,
        ).pack(side=tk.RIGHT, pady=2)

        # Folder loader row
        folder_card = self._make_card(sidebar, "#48c9b0")
        f_top = tk.Frame(folder_card, bg=BG_CARD)
        f_top.pack(fill=tk.X)
        self.btn_open = tk.Button(
            f_top,
            text="Open Folder...",
            font=("Segoe UI", 9, "bold"),
            bg="#2c3e50",
            fg="white",
            activebackground="#34495e",
            activeforeground="white",
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
            command=self.trigger_open_folder,
        )
        self.btn_open.pack(side=tk.LEFT)
        self.lbl_folder = tk.Label(
            f_top,
            text="No folder loaded",
            font=("Segoe UI", 8),
            fg=FG_MUTED,
            bg=BG_CARD,
            anchor="w",
            padx=8,
        )
        self.lbl_folder.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Tk control variables
        self.var_projection = tk.StringVar(value="cylindrical")
        self.var_feature = tk.StringVar(value="sift")
        self.var_blend = tk.StringVar(value="multiband")
        self.var_seam = tk.StringVar(value="dp")
        self.var_boundary = tk.StringVar(value="crop")

        self.var_use_ba = tk.BooleanVar(value=True)
        self.var_wave_correct = tk.BooleanVar(value=True)
        self.var_gain_comp = tk.BooleanVar(value=True)
        self.var_per_channel_wb = tk.BooleanVar(value=False)

        self.var_auto_focal = tk.BooleanVar(value=True)
        self.var_focal_mult = tk.DoubleVar(value=1.00)

        # ---- Card: Geometry & Features ----
        geom_card = self._make_card(sidebar, ACCENT_PURPLE)
        self._card_title(geom_card, "GEOMETRY (REBUILDS MATCH GRAPH / BA)", "#bb8fce")

        row_feat = tk.Frame(geom_card, bg=BG_CARD)
        row_feat.pack(fill=tk.X, pady=(4, 4))
        tk.Label(
            row_feat, text="Feature Detector", font=("Segoe UI", 9, "bold"),
            fg="#bdc3c7", bg=BG_CARD, width=16, anchor="w"
        ).pack(side=tk.LEFT)
        self.cb_feature = ttk.Combobox(
            row_feat,
            textvariable=self.var_feature,
            values=list(SUPPORTED_FEATURE_METHODS),
            state="readonly",
            style="Dark.TCombobox",
            width=16,
        )
        self.cb_feature.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        self.cb_feature.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())

        self.chk_ba = tk.Checkbutton(
            geom_card,
            text="Bundle Adjustment (Sparse Global Rays)",
            variable=self.var_use_ba,
            font=("Segoe UI", 9, "bold"),
            fg=FG_TEXT, bg=BG_CARD, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground="#ffffff",
            command=self.update_ui_state,
        )
        self.chk_ba.pack(anchor="w", pady=(2, 2))

        focal_hdr = tk.Frame(geom_card, bg=BG_CARD)
        focal_hdr.pack(fill=tk.X, pady=(4, 0))
        self.chk_auto_focal = tk.Checkbutton(
            focal_hdr,
            text="Focal: Auto (Self-Calib)",
            variable=self.var_auto_focal,
            font=("Segoe UI", 9, "bold"),
            fg="#48c9b0", bg=BG_CARD, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground="#ffffff",
            command=self.update_ui_state,
        )
        self.chk_auto_focal.pack(side=tk.LEFT)
        self.lbl_focal_val = tk.Label(
            focal_hdr, text="Auto", font=("Segoe UI", 9, "bold"),
            fg=ACCENT_TEAL, bg=BG_CARD
        )
        self.lbl_focal_val.pack(side=tk.RIGHT)

        self.scale_focal = tk.Scale(
            geom_card,
            variable=self.var_focal_mult,
            from_=0.40,
            to=2.50,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            showvalue=False,
            width=14,
            sliderlength=22,
            bg=BG_CARD,
            troughcolor=BG_INPUT,
            activebackground=ACCENT_TEAL,
            highlightthickness=0,
            command=lambda _v: self.update_ui_state(),
        )
        self.scale_focal.pack(fill=tk.X, pady=(1, 1))
        self.lbl_focal_hint = tk.Label(
            geom_card,
            text="Self-calibrated from homographies & refined by BA.",
            font=("Segoe UI", 8),
            fg=FG_MUTED, bg=BG_CARD, anchor="w"
        )
        self.lbl_focal_hint.pack(fill=tk.X)

        # ---- Card: Rendering (reuses PreparedGeometry) ----
        rend_card = self._make_card(sidebar, ACCENT_BLUE)
        self._card_title(rend_card, "RENDERING (INSTANT — CACHED GEOMETRY)", "#5dade2")

        row_proj = tk.Frame(rend_card, bg=BG_CARD)
        row_proj.pack(fill=tk.X, pady=(4, 3))
        tk.Label(
            row_proj, text="Projection", font=("Segoe UI", 9, "bold"),
            fg="#bdc3c7", bg=BG_CARD, width=14, anchor="w"
        ).pack(side=tk.LEFT)
        self.cb_projection = ttk.Combobox(
            row_proj,
            textvariable=self.var_projection,
            values=list(SUPPORTED_PROJECTIONS),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.cb_projection.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        self.cb_projection.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())

        row_bs = tk.Frame(rend_card, bg=BG_CARD)
        row_bs.pack(fill=tk.X, pady=3)
        left_bs = tk.Frame(row_bs, bg=BG_CARD)
        left_bs.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Label(
            left_bs, text="Blend Mode", font=("Segoe UI", 8, "bold"),
            fg="#bdc3c7", bg=BG_CARD, anchor="w"
        ).pack(fill=tk.X)
        self.cb_blend = ttk.Combobox(
            left_bs,
            textvariable=self.var_blend,
            values=list(SUPPORTED_BLEND_MODES),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.cb_blend.pack(fill=tk.X)
        self.cb_blend.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())

        right_bs = tk.Frame(row_bs, bg=BG_CARD)
        right_bs.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        tk.Label(
            right_bs, text="Seam Finder", font=("Segoe UI", 8, "bold"),
            fg="#bdc3c7", bg=BG_CARD, anchor="w"
        ).pack(fill=tk.X)
        self.cb_seam = ttk.Combobox(
            right_bs,
            textvariable=self.var_seam,
            values=list(SUPPORTED_SEAM_METHODS),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.cb_seam.pack(fill=tk.X)
        self.cb_seam.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())

        row_bnd = tk.Frame(rend_card, bg=BG_CARD)
        row_bnd.pack(fill=tk.X, pady=(4, 4))
        tk.Label(
            row_bnd, text="Boundary Mode", font=("Segoe UI", 9, "bold"),
            fg="#bdc3c7", bg=BG_CARD, width=14, anchor="w"
        ).pack(side=tk.LEFT)
        self.cb_boundary = ttk.Combobox(
            row_bnd,
            textvariable=self.var_boundary,
            values=list(SUPPORTED_BOUNDARY_MODES),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.cb_boundary.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        self.cb_boundary.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())

        self.chk_wave = tk.Checkbutton(
            rend_card,
            text="3D Wave Leveling (Horizon Straightening)",
            variable=self.var_wave_correct,
            font=("Segoe UI", 9, "bold"),
            fg=FG_TEXT, bg=BG_CARD, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground="#ffffff",
            command=self.update_ui_state,
        )
        self.chk_wave.pack(anchor="w", pady=(1, 1))

        wb_row = tk.Frame(rend_card, bg=BG_CARD)
        wb_row.pack(fill=tk.X, pady=(1, 0))
        self.chk_gain = tk.Checkbutton(
            wb_row,
            text="Global Gain Comp",
            variable=self.var_gain_comp,
            font=("Segoe UI", 9, "bold"),
            fg=FG_TEXT, bg=BG_CARD, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground="#ffffff",
            command=self.update_ui_state,
        )
        self.chk_gain.pack(side=tk.LEFT)
        self.chk_wb = tk.Checkbutton(
            wb_row,
            text="Per-Channel WB",
            variable=self.var_per_channel_wb,
            font=("Segoe UI", 9, "bold"),
            fg=FG_TEXT, bg=BG_CARD, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground="#ffffff",
            command=self.update_ui_state,
        )
        self.chk_wb.pack(side=tk.RIGHT)

        # ---- Action buttons ----
        btn_frame = tk.Frame(sidebar, bg=BG_SIDEBAR)
        btn_frame.pack(fill=tk.X, pady=(6, 4))

        self.btn_apply = tk.Button(
            btn_frame,
            text="AUTO-STITCH / APPLY",
            font=("Segoe UI", 11, "bold"),
            bg=ACCENT_ORANGE,
            fg="white",
            activebackground="#d35400",
            activeforeground="white",
            relief=tk.FLAT,
            pady=8,
            cursor="hand2",
            command=self.trigger_stitch,
        )
        self.btn_apply.pack(fill=tk.X, pady=(0, 6))

        sub_btns = tk.Frame(btn_frame, bg=BG_SIDEBAR)
        sub_btns.pack(fill=tk.X)

        self.btn_export = tk.Button(
            sub_btns,
            text="EXPORT HD",
            font=("Segoe UI", 10, "bold"),
            bg="#2980b9",
            fg="white",
            activebackground="#2471a3",
            activeforeground="white",
            relief=tk.FLAT,
            pady=6,
            cursor="hand2",
            command=self.trigger_export_hd,
        )
        self.btn_export.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        self.btn_quit = tk.Button(
            sub_btns,
            text="QUIT",
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT_RED,
            fg="white",
            activebackground="#a93226",
            activeforeground="white",
            relief=tk.FLAT,
            pady=6,
            cursor="hand2",
            command=self._on_close,
        )
        self.btn_quit.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        self.progress = ttk.Progressbar(
            sidebar, mode="indeterminate", style="Dark.Horizontal.TProgressbar"
        )
        self.progress.pack(fill=tk.X, pady=(4, 4))

        self.lbl_status = tk.Label(
            sidebar,
            text="Ready",
            font=("Segoe UI", 9, "bold"),
            fg="#2ecc71",
            bg=BG_SIDEBAR,
            anchor="w",
            justify=tk.LEFT,
            wraplength=365,
        )
        self.lbl_status.pack(fill=tk.X, pady=(0, 6))

        # ---- Live Classical Metrics Panel ----
        metrics_card = self._make_card(sidebar, ACCENT_TEAL)
        m_hdr = tk.Frame(metrics_card, bg=BG_CARD)
        m_hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            m_hdr,
            text="CLASSICAL METRICS",
            font=("Segoe UI", 9, "bold"),
            fg="#48c9b0",
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        self.lbl_badge_360 = tk.Label(
            m_hdr,
            text="360°",
            font=("Segoe UI", 7, "bold"),
            fg="#121317",
            bg=ACCENT_WARN,
            padx=6,
            pady=1,
        )
        # Packed dynamically when is_360 is True

        self.metric_labels: dict[str, tk.Label] = {}
        metric_rows = [
            ("canvas", "Canvas / Valid"),
            ("runtime", "Runtime"),
            ("component", "Component"),
            ("focal", "Focal (init → opt)"),
            ("ba_err", "BA Ray / Px Err"),
            ("overlap_psnr", "Overlap PSNR"),
            ("overlap_ssim", "Overlap SSIM"),
            ("overlap_de", "Overlap CIE ΔE76"),
            ("seam_ratio", "Seam Grad Ratio"),
        ]
        for key, label_text in metric_rows:
            row = tk.Frame(metrics_card, bg=BG_CARD)
            row.pack(fill=tk.X, pady=1)
            tk.Label(
                row,
                text=label_text,
                font=("Segoe UI", 8),
                fg=FG_MUTED,
                bg=BG_CARD,
                anchor="w",
            ).pack(side=tk.LEFT)
            val_lbl = tk.Label(
                row,
                text="—",
                font=("Consolas", 8, "bold"),
                fg=FG_TEXT,
                bg=BG_CARD,
                anchor="e",
            )
            val_lbl.pack(side=tk.RIGHT)
            self.metric_labels[key] = val_lbl

        # ---- Right panel: Gallery + Zoom bar + Viewport ----
        right_panel = tk.Frame(self.root, bg=BG_VIEWPORT)
        right_panel.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

        gallery_container = tk.Frame(right_panel, bg=BG_GALLERY, padx=12, pady=8)
        gallery_container.pack(side=tk.TOP, fill=tk.X)

        gal_header = tk.Frame(gallery_container, bg=BG_GALLERY)
        gal_header.pack(fill=tk.X, pady=(0, 6))

        self.lbl_gallery = tk.Label(
            gal_header,
            text="PHOTO GALLERY (0/0 Selected)",
            font=("Segoe UI", 9, "bold"),
            fg=FG_TEXT,
            bg=BG_GALLERY,
        )
        self.lbl_gallery.pack(side=tk.LEFT)

        self.btn_preset_all = tk.Button(
            gal_header,
            text="Select All (0)",
            font=("Segoe UI", 8, "bold"),
            bg=ACCENT_GREEN,
            fg="white",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
            command=lambda: self._set_selection_preset("all"),
        )
        self.btn_preset_all.pack(side=tk.RIGHT, padx=2)
        self.btn_preset_mid3 = tk.Button(
            gal_header,
            text="Middle 3",
            font=("Segoe UI", 8, "bold"),
            bg="#34495e",
            fg="white",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
            command=lambda: self._set_selection_preset("mid3"),
        )
        self.btn_preset_mid3.pack(side=tk.RIGHT, padx=2)
        self.btn_preset_first2 = tk.Button(
            gal_header,
            text="First 2",
            font=("Segoe UI", 8, "bold"),
            bg="#34495e",
            fg="white",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
            command=lambda: self._set_selection_preset("first2"),
        )
        self.btn_preset_first2.pack(side=tk.RIGHT, padx=2)

        strip_scroll_wrap = tk.Frame(gallery_container, bg=BG_GALLERY)
        strip_scroll_wrap.pack(fill=tk.X)

        self.gallery_canvas = tk.Canvas(
            strip_scroll_wrap, bg=BG_GALLERY, highlightthickness=0, bd=0, height=96
        )
        self.gallery_hscroll = ttk.Scrollbar(
            strip_scroll_wrap,
            orient=tk.HORIZONTAL,
            command=self.gallery_canvas.xview,
            style="Dark.Horizontal.TScrollbar",
        )
        self.gallery_canvas.configure(xscrollcommand=self.gallery_hscroll.set)
        self.gallery_canvas.pack(side=tk.TOP, fill=tk.X)
        self.gallery_hscroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.strip_frame = tk.Frame(self.gallery_canvas, bg=BG_GALLERY)
        self._strip_window_id = self.gallery_canvas.create_window(
            (0, 0), window=self.strip_frame, anchor="nw"
        )
        self.strip_frame.bind(
            "<Configure>",
            lambda e: self.gallery_canvas.configure(
                scrollregion=self.gallery_canvas.bbox("all"),
                height=max(90, e.height),
            ),
        )

        zoom_bar = tk.Frame(right_panel, bg=BG_ZOOMBAR, height=34, padx=12)
        zoom_bar.pack(side=tk.TOP, fill=tk.X)

        self.lbl_zoom = tk.Label(
            zoom_bar,
            text="Zoom: Fit (1.0x)  |  Scroll wheel to zoom • Drag to pan • Double-click to reset",
            font=("Segoe UI", 9, "bold"),
            fg="#bdc3c7",
            bg=BG_ZOOMBAR,
        )
        self.lbl_zoom.pack(side=tk.LEFT, pady=5)

        tk.Button(
            zoom_bar, text="Fit", font=("Segoe UI", 8, "bold"),
            bg="#34495e", fg="white", relief=tk.FLAT, padx=8,
            command=self.reset_zoom,
        ).pack(side=tk.RIGHT, padx=3, pady=4)
        tk.Button(
            zoom_bar, text="100% Detail", font=("Segoe UI", 8, "bold"),
            bg="#34495e", fg="white", relief=tk.FLAT, padx=8,
            command=lambda: self.set_zoom(2.5),
        ).pack(side=tk.RIGHT, padx=3, pady=4)
        tk.Button(
            zoom_bar, text="+", font=("Segoe UI", 9, "bold"),
            bg="#2c3e50", fg="white", relief=tk.FLAT, padx=8,
            command=lambda: self.set_zoom(self.zoom_factor * 1.35),
        ).pack(side=tk.RIGHT, padx=2, pady=4)
        tk.Button(
            zoom_bar, text="-", font=("Segoe UI", 9, "bold"),
            bg="#2c3e50", fg="white", relief=tk.FLAT, padx=8,
            command=lambda: self.set_zoom(self.zoom_factor / 1.35),
        ).pack(side=tk.RIGHT, padx=2, pady=4)

        self.viewport = tk.Frame(right_panel, bg=BG_VIEWPORT)
        self.viewport.pack(side=tk.BOTTOM, expand=True, fill=tk.BOTH)
        self.viewport.bind("<Configure>", lambda _e: self._refresh_viewport())

        self.lbl_image = tk.Label(
            self.viewport,
            bg=BG_VIEWPORT,
            text="Ready to stitch.",
            fg="#bdc3c7",
            font=("Segoe UI", 13),
            cursor="fleur",
        )
        self.lbl_image.pack(expand=True)

        for widget in (self.viewport, self.lbl_image):
            widget.bind("<MouseWheel>", self._on_mouse_wheel)
            widget.bind("<Button-4>", self._on_mouse_wheel)
            widget.bind("<Button-5>", self._on_mouse_wheel)
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_move)
            widget.bind("<Double-Button-1>", lambda _e: self.reset_zoom())

        # Keyboard shortcuts
        self.root.bind("<space>", self._on_key_stitch)
        self.root.bind("<Return>", self._on_key_stitch)
        self.root.bind("<Control-o>", lambda _e: self.trigger_open_folder())

    def _make_card(self, parent: tk.Widget, accent: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=BG_CARD, pady=1)
        outer.pack(fill=tk.X, pady=4)
        tk.Frame(outer, width=4, bg=accent).pack(side=tk.LEFT, fill=tk.Y)
        body = tk.Frame(outer, bg=BG_CARD, padx=10, pady=7)
        body.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return body

    def _card_title(self, parent: tk.Widget, text: str, fg: str) -> None:
        tk.Label(
            parent, text=text, font=("Segoe UI", 8, "bold"),
            fg=fg, bg=BG_CARD, anchor="w"
        ).pack(fill=tk.X, pady=(0, 2))

    def _on_sidebar_wheel(self, event) -> None:
        if getattr(event, "num", None) == 4:
            self.sidebar_canvas.yview_scroll(-2, "units")
        elif getattr(event, "num", None) == 5:
            self.sidebar_canvas.yview_scroll(2, "units")
        else:
            delta = getattr(event, "delta", 0)
            if delta != 0:
                step = -1 if delta > 0 else 1
                self.sidebar_canvas.yview_scroll(step * 2, "units")

    def _on_key_stitch(self, event) -> None:
        # Avoid firing while navigating a combobox dropdown or button with Enter/Space
        cls = event.widget.winfo_class() if event.widget is not None else ""
        if cls in ("TCombobox", "Entry", "Text", "Spinbox"):
            return
        self.trigger_stitch()

    # ------------------------------------------------------------------
    # Folder & Gallery Management
    # ------------------------------------------------------------------

    def _load_folder_into_state(self, folder: str | Path) -> None:
        folder_path = Path(folder)
        imgs, paths = load_images(folder_path, return_paths=True)
        previews = [resize_max_width(im, PREVIEW_MAX_WIDTH) for im in imgs]

        self.current_folder = folder_path
        self.image_paths = paths
        self.full_images = imgs
        self.preview_images = previews
        self.selected_indices = list(range(len(previews)))

        # Invalidate caches
        self.prepared_geom = None
        self.prepared_geom_key = None
        self.hd_geom = None
        self.hd_geom_key = None
        self.last_result = None
        self.applied_params = None
        self.current_bgr = None
        self.tk_img_ref = None
        self.last_error = None

    def _rebuild_gallery_thumbnails(self) -> None:
        for child in self.strip_frame.winfo_children():
            child.destroy()
        self.thumb_widgets.clear()
        self.thumb_photo_refs.clear()

        if self.current_folder is not None:
            folder_txt = str(self.current_folder.name or self.current_folder)
            if len(folder_txt) > 32:
                folder_txt = "…" + folder_txt[-31:]
            self.lbl_folder.config(text=f"{folder_txt} ({len(self.preview_images)} imgs)", fg=FG_TEXT)
        else:
            self.lbl_folder.config(text="No folder loaded", fg=FG_MUTED)

        n = len(self.preview_images)
        self.btn_preset_all.config(text=f"Select All ({n})")

        for idx, (img, path) in enumerate(zip(self.preview_images, self.image_paths)):
            thumb_img = crop_to_photoimage(img, 96, 60)
            self.thumb_photo_refs.append(thumb_img)

            card = tk.Frame(self.strip_frame, bg="#2ecc71", padx=2, pady=2, cursor="hand2")
            card.pack(side=tk.LEFT, padx=4)

            lbl_pic = tk.Label(card, image=thumb_img, bg=BG_VIEWPORT, cursor="hand2")
            lbl_pic.pack()

            short_name = _short_stem(path, max_len=9)
            lbl_cap = tk.Label(
                card,
                text=f"#{idx + 1} {short_name} ON",
                font=("Segoe UI", 7, "bold"),
                fg="#ffffff",
                bg="#1e8449",
                cursor="hand2",
                padx=2,
            )
            lbl_cap.pack(fill=tk.X)

            for w in (card, lbl_pic, lbl_cap):
                w.bind("<Button-1>", lambda _e, i=idx: self._toggle_photo(i))

            self.thumb_widgets.append((card, lbl_cap))

        self.gallery_canvas.xview_moveto(0.0)

    def _toggle_photo(self, idx: int) -> None:
        if self.is_busy:
            return
        if idx in self.selected_indices:
            if len(self.selected_indices) <= 2:
                self._set_status("At least 2 photos must remain selected!", ACCENT_ERR)
                return
            self.selected_indices.remove(idx)
        else:
            self.selected_indices.append(idx)
            self.selected_indices.sort()
        self._refresh_gallery_ui()
        self.update_ui_state()

    def _set_selection_preset(self, preset: str) -> None:
        if self.is_busy or not self.preview_images:
            return
        n = len(self.preview_images)
        if preset == "all":
            self.selected_indices = list(range(n))
        elif preset == "mid3":
            if n < 3:
                self.selected_indices = list(range(n))
            else:
                mid = n // 2
                self.selected_indices = [mid - 1, mid, mid + 1]
        elif preset == "first2":
            self.selected_indices = list(range(min(2, n)))
        self._refresh_gallery_ui()
        self.update_ui_state()

    def _refresh_gallery_ui(self) -> None:
        n = len(self.preview_images)
        sel_count = len(self.selected_indices)
        if n == 0:
            self.lbl_gallery.config(text="PHOTO GALLERY (0/0 Selected — Click 'Open Folder...')")
            return
        sel_display = [i + 1 for i in self.selected_indices]
        if len(sel_display) > 10:
            sel_str = f"{sel_display[:5]}…{sel_display[-2:]}"
        else:
            sel_str = str(sel_display)
        self.lbl_gallery.config(
            text=f"PHOTO GALLERY ({sel_count}/{n} Selected: {sel_str} — Click to toggle)"
        )
        for idx, (card, lbl_cap) in enumerate(self.thumb_widgets):
            short_name = _short_stem(self.image_paths[idx], max_len=9)
            if idx in self.selected_indices:
                card.config(bg="#2ecc71")
                lbl_cap.config(text=f"#{idx + 1} {short_name} ON", bg="#1e8449", fg="#ffffff")
            else:
                card.config(bg="#3b3e4a")
                lbl_cap.config(text=f"#{idx + 1} {short_name} OFF", bg="#262830", fg=FG_DIM)

    def trigger_open_folder(self) -> None:
        if self.is_busy:
            return
        init_dir = str(self.current_folder) if self.current_folder and self.current_folder.exists() else str(Path.cwd())
        chosen = filedialog.askdirectory(
            title="Select Folder of Overlapping Images",
            initialdir=init_dir,
        )
        if not chosen:
            return
        try:
            self._load_folder_into_state(chosen)
        except Exception as e:
            err_msg = str(e)
            self.last_error = err_msg
            self._set_status(f"Failed to load folder: {err_msg}", ACCENT_ERR)
            if not self._closing:
                messagebox.showerror("Open Folder Failed", f"Could not load images from:\n{chosen}\n\n{err_msg}")
            return

        self._rebuild_gallery_thumbnails()
        self._refresh_gallery_ui()
        self._update_metrics_panel(None)
        self.reset_zoom()
        self.lbl_image.config(image="", text="Stitching newly loaded folder...", fg="#bdc3c7")
        self.update_ui_state(preserve_status=True)
        self.trigger_stitch()

    # ------------------------------------------------------------------
    # Parameter & State Helpers
    # ------------------------------------------------------------------

    def _current_params(self) -> dict[str, Any]:
        return {
            "selection": tuple(self.selected_indices),
            "feature_method": self.var_feature.get().lower(),
            "use_ba": bool(self.var_use_ba.get()),
            "auto_focal": bool(self.var_auto_focal.get()),
            "focal_mult": round(float(self.var_focal_mult.get()), 2),
            "projection": self.var_projection.get().lower(),
            "blend_mode": self.var_blend.get().lower(),
            "seam_method": self.var_seam.get().lower(),
            "boundary_mode": self.var_boundary.get().lower(),
            "wave_correct": bool(self.var_wave_correct.get()),
            "gain_comp": bool(self.var_gain_comp.get()),
            "per_channel_wb": bool(self.var_per_channel_wb.get()),
        }

    def _geometry_key_from_params(self, params: dict[str, Any], work_max_dim: int) -> tuple[Any, ...]:
        focal_key = None if params["auto_focal"] else round(float(params["focal_mult"]), 2)
        return (
            params["selection"],
            params["feature_method"],
            params["use_ba"],
            focal_key,
            int(work_max_dim),
        )

    def _build_config(
        self,
        params: dict[str, Any],
        images_for_focal: list[np.ndarray],
        work_max_dim: int,
        max_canvas_dim: int,
        compute_metrics: bool,
    ) -> StitchConfig:
        focal_override = _focal_override_px(
            images_for_focal, params["auto_focal"], params["focal_mult"]
        )
        return StitchConfig(
            feature_method=params["feature_method"],
            work_max_dim=int(work_max_dim),
            projection=params["projection"],
            focal_override=focal_override,
            use_bundle_adjustment=params["use_ba"],
            refine_focal=params["auto_focal"],
            wave_correct=params["wave_correct"],
            wave_mode="horiz",
            max_canvas_dim=int(max_canvas_dim),
            gain_compensation=params["gain_comp"],
            gain_per_channel=params["per_channel_wb"],
            gain_linearize=True,
            seam_method=params["seam_method"],
            blend_mode=params["blend_mode"],
            boundary_mode=params["boundary_mode"],
            compute_metrics=bool(compute_metrics),
        )

    def _set_status(self, msg: str, color: str = "#2ecc71") -> None:
        self._last_status_msg = msg
        self._last_status_color = color
        self.lbl_status.config(text=msg, fg=color)

    def update_ui_state(self, preserve_status: bool = False) -> None:
        params = self._current_params()

        # Focal slider enabled only in manual mode
        if params["auto_focal"]:
            self.scale_focal.config(state=tk.DISABLED, troughcolor="#16171d")
            self.lbl_focal_val.config(text="Auto", fg=ACCENT_TEAL)
            self.lbl_focal_hint.config(
                text="Self-calibrated from homographies & refined by BA.",
                fg=FG_MUTED,
            )
        else:
            self.scale_focal.config(state=tk.NORMAL, troughcolor=BG_INPUT)
            fm = params["focal_mult"]
            self.lbl_focal_val.config(text=f"{fm:.2f} × W", fg=ACCENT_WARN)
            self.lbl_focal_hint.config(
                text=f"Manual focal override ({fm:.2f} × median image width).",
                fg=FG_TEXT,
            )

        # Per-channel WB only meaningful when global gain comp is enabled
        self.chk_wb.config(state=tk.NORMAL if params["gain_comp"] else tk.DISABLED)

        # Seam finder only affects multi-band blending (metrics still report seam stats)
        if params["blend_mode"] == "feather":
            self.cb_seam.config(state="disabled")
        else:
            self.cb_seam.config(state="readonly")

        if self.is_busy:
            return

        has_images = len(self.preview_images) >= 2 and len(params["selection"]) >= 2
        self.btn_apply.config(state=tk.NORMAL if has_images else tk.DISABLED)
        self.btn_export.config(state=tk.NORMAL if has_images else tk.DISABLED)

        if not has_images:
            self.btn_apply.config(bg="#5d6d7e", text="AUTO-STITCH / APPLY")
            return

        geom_key = self._geometry_key_from_params(params, PREVIEW_WORK_MAX_DIM)
        geom_cached = self.prepared_geom is not None and self.prepared_geom_key == geom_key

        if self.applied_params is not None and params == self.applied_params:
            self.btn_apply.config(bg=ACCENT_GREEN, text="APPLIED ✓")
            if not preserve_status:
                self.lbl_status.config(text=self._last_status_msg, fg=self._last_status_color)
            return

        if geom_cached:
            self.btn_apply.config(bg=ACCENT_BLUE, text="RE-RENDER (INSTANT)")
            if not preserve_status:
                diff = self._diff_param_labels(self.applied_params, params)
                self.lbl_status.config(
                    text=f"Render change ({diff}) — instant re-render using cached geometry",
                    fg="#5dade2",
                )
        else:
            sel_n = len(params["selection"])
            self.btn_apply.config(bg=ACCENT_ORANGE, text=f"AUTO-STITCH / APPLY ({sel_n})")
            if not preserve_status and self.applied_params is not None:
                diff = self._diff_param_labels(self.applied_params, params)
                self.lbl_status.config(
                    text=f"Geometry change ({diff}) — will rebuild match graph & BA",
                    fg=ACCENT_WARN,
                )

    def _diff_param_labels(
        self, old: dict[str, Any] | None, new: dict[str, Any]
    ) -> str:
        if old is None:
            return "initial"
        name_map = {
            "selection": "Selection",
            "feature_method": "Features",
            "use_ba": "BA",
            "auto_focal": "Focal Mode",
            "focal_mult": "Focal",
            "projection": "Projection",
            "blend_mode": "Blend",
            "seam_method": "Seam",
            "boundary_mode": "Boundary",
            "wave_correct": "Wave",
            "gain_comp": "Gain Comp",
            "per_channel_wb": "WB",
        }
        changed = [label for key, label in name_map.items() if old.get(key) != new.get(key)]
        return ", ".join(changed) if changed else "parameters"

    def _set_busy(self, busy: bool, msg: str, color: str | None = None) -> None:
        self.is_busy = busy
        resolved_color = color if color is not None else ("#f1c40f" if busy else "#2ecc71")
        self._set_status(msg, resolved_color)

        state = tk.DISABLED if busy else tk.NORMAL
        for btn in (
            self.btn_apply,
            self.btn_export,
            self.btn_open,
            self.btn_preset_all,
            self.btn_preset_mid3,
            self.btn_preset_first2,
        ):
            btn.config(state=state)

        if busy:
            self.btn_apply.config(bg="#7f8c8d", text="WORKING...")
            self.progress.start(12)
        else:
            self.progress.stop()
            self.update_ui_state(preserve_status=True)

    # ------------------------------------------------------------------
    # Metrics Readout
    # ------------------------------------------------------------------

    def _update_metrics_panel(self, result: StitchResult | None) -> None:
        if result is None:
            for lbl in self.metric_labels.values():
                lbl.config(text="—", fg=FG_TEXT)
            self.lbl_badge_360.pack_forget()
            return

        if result.is_360:
            self.lbl_badge_360.pack(side=tk.RIGHT)
        else:
            self.lbl_badge_360.pack_forget()

        m = result.metrics or {}
        ph, pw = result.panorama.shape[:2]
        valid_pct = m.get("valid_area_pct")
        self.metric_labels["canvas"].config(
            text=f"{pw}×{ph}  ({_fmt_num(valid_pct, 1, '%')})",
            fg=FG_TEXT,
        )

        total_s = result.timings_s.get("total", m.get("runtime_s"))
        geom_s = sum(
            result.timings_s.get(k, 0.0)
            for k in ("match_graph", "focal_init", "mst_init", "bundle_adjustment")
        )
        rend_s = max(0.0, float(total_s or 0.0) - geom_s)
        self.metric_labels["runtime"].config(
            text=f"{_fmt_num(total_s, 2, 's')} (g:{geom_s:.2f} / r:{rend_s:.2f})",
            fg="#48c9b0",
        )

        used = len(result.component)
        dropped = len(result.dropped_indices)
        total_sel = used + dropped
        if dropped > 0:
            comp_txt = f"{used}/{total_sel} used, {dropped} dropped"
            comp_col = ACCENT_WARN
        else:
            comp_txt = f"{used}/{total_sel} used"
            comp_col = "#2ecc71"
        self.metric_labels["component"].config(text=comp_txt, fg=comp_col)

        f_init = result.focal_init
        f_fin = result.focal_final
        self.metric_labels["focal"].config(
            text=f"{f_init:.0f} → {f_fin:.0f} px", fg=FG_TEXT
        )

        ba = result.ba_stats
        if ba is not None:
            deg = ba.get("after_ray_deg")
            px = ba.get("after_px")
            ba_col = "#2ecc71" if (px is not None and float(px) < 2.0) else ACCENT_WARN
            self.metric_labels["ba_err"].config(
                text=f"{_fmt_num(deg, 3, '°')} / {_fmt_num(px, 2, 'px')}",
                fg=ba_col,
            )
        else:
            self.metric_labels["ba_err"].config(text="OFF (MST only)", fg=FG_DIM)

        ov = result.overlap_metrics_after or m.get("overlaps")
        if ov and ov.get("n_pairs", 0) > 0:
            psnr = ov.get("mean_psnr")
            ssim = ov.get("mean_ssim")
            de = ov.get("mean_delta_e")
            self.metric_labels["overlap_psnr"].config(
                text=_fmt_num(psnr, 2, " dB"), fg="#5dade2"
            )
            self.metric_labels["overlap_ssim"].config(
                text=_fmt_num(ssim, 4), fg="#5dade2"
            )
            self.metric_labels["overlap_de"].config(
                text=_fmt_num(de, 2), fg="#2ecc71" if (de is not None and de < 5.0) else ACCENT_WARN
            )
        else:
            self.metric_labels["overlap_psnr"].config(text="—", fg=FG_DIM)
            self.metric_labels["overlap_ssim"].config(text="—", fg=FG_DIM)
            self.metric_labels["overlap_de"].config(text="—", fg=FG_DIM)

        seam = m.get("seam")
        if seam and seam.get("seam_px", 0) > 0:
            sr = seam.get("seam_grad_ratio")
            sr_col = "#2ecc71" if (sr is not None and float(sr) < 1.5) else ACCENT_WARN
            self.metric_labels["seam_ratio"].config(
                text=f"{_fmt_num(sr, 3)} (ideal ~1.0)", fg=sr_col
            )
        else:
            self.metric_labels["seam_ratio"].config(text="—", fg=FG_DIM)

    # ------------------------------------------------------------------
    # Viewport Zoom / Pan
    # ------------------------------------------------------------------

    def set_zoom(self, new_zoom: float) -> None:
        self.zoom_factor = float(np.clip(new_zoom, 1.0, 8.0))
        if self.zoom_factor == 1.0:
            self.pan_cx, self.pan_cy = 0.5, 0.5
        self._refresh_viewport()

    def reset_zoom(self) -> None:
        self.zoom_factor = 1.0
        self.pan_cx, self.pan_cy = 0.5, 0.5
        self._refresh_viewport()

    def _on_mouse_wheel(self, event) -> None:
        if self.current_bgr is None:
            return
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            factor = 1.25
        elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
            factor = 1.0 / 1.25
        else:
            return
        self.set_zoom(self.zoom_factor * factor)

    def _on_drag_start(self, event) -> None:
        self._drag_start = (event.x, event.y, self.pan_cx, self.pan_cy)

    def _on_drag_move(self, event) -> None:
        if self._drag_start is None or self.zoom_factor <= 1.0 or self.current_bgr is None:
            return
        sx, sy, start_cx, start_cy = self._drag_start
        vw = max(1, self.viewport.winfo_width())
        vh = max(1, self.viewport.winfo_height())
        dx = (event.x - sx) / (vw * self.zoom_factor)
        dy = (event.y - sy) / (vh * self.zoom_factor)
        self.pan_cx = float(np.clip(start_cx - dx, 0.0, 1.0))
        self.pan_cy = float(np.clip(start_cy - dy, 0.0, 1.0))
        self._refresh_viewport()

    def _refresh_viewport(self) -> None:
        if self.current_bgr is None:
            return
        vw = max(200, self.viewport.winfo_width() - 20)
        vh = max(200, self.viewport.winfo_height() - 20)
        ih, iw = self.current_bgr.shape[:2]

        base_scale = min(vw / max(iw, 1), vh / max(ih, 1))
        eff_scale = base_scale * self.zoom_factor

        vis_src_w = min(iw, max(10, int(vw / eff_scale)))
        vis_src_h = min(ih, max(10, int(vh / eff_scale)))

        cx_px = int(self.pan_cx * iw)
        cy_px = int(self.pan_cy * ih)

        x1 = int(np.clip(cx_px - vis_src_w // 2, 0, max(0, iw - vis_src_w)))
        y1 = int(np.clip(cy_px - vis_src_h // 2, 0, max(0, ih - vis_src_h)))
        x2 = min(iw, x1 + vis_src_w)
        y2 = min(ih, y1 + vis_src_h)

        crop = self.current_bgr[y1:y2, x1:x2]
        disp_w = min(vw, max(1, int((x2 - x1) * eff_scale)))
        disp_h = min(vh, max(1, int((y2 - y1) * eff_scale)))

        self.tk_img_ref = crop_to_photoimage(crop, disp_w, disp_h)
        self.lbl_image.config(image=self.tk_img_ref, text="")
        self.lbl_zoom.config(
            text=f"Zoom: {self.zoom_factor:.1f}x ({iw}×{ih}px)  |  Scroll wheel to zoom • Drag to pan • Double-click to reset"
        )

    # ------------------------------------------------------------------
    # Stitching & Export Workers
    # ------------------------------------------------------------------

    def trigger_stitch(self) -> None:
        if self.is_busy or len(self.preview_images) < 2:
            return
        params = self._current_params()
        sel = list(params["selection"])
        if len(sel) < 2:
            self._set_status("Select at least 2 photos to stitch.", ACCENT_ERR)
            return

        # Capture all inputs on the main thread
        sub_imgs = [self.preview_images[i] for i in sel]
        geom_key = self._geometry_key_from_params(params, PREVIEW_WORK_MAX_DIM)
        cached_geom = self.prepared_geom if self.prepared_geom_key == geom_key else None
        cfg = self._build_config(
            params,
            sub_imgs,
            work_max_dim=PREVIEW_WORK_MAX_DIM,
            max_canvas_dim=PREVIEW_MAX_CANVAS_DIM,
            compute_metrics=True,
        )

        if cached_geom is not None:
            self._set_busy(True, f"Re-rendering {params['projection']} (cached geometry)...")
        else:
            self._set_busy(
                True,
                f"Preparing geometry ({params['feature_method'].upper()}, "
                f"BA={'ON' if params['use_ba'] else 'OFF'}) for {len(sel)} photos...",
            )

        def worker():
            t0 = time.perf_counter()
            try:
                if cached_geom is not None:
                    geom = cached_geom
                    reused = True
                else:
                    geom = prepare_geometry(sub_imgs, config=cfg)
                    reused = False

                result = render_from_geometry(sub_imgs, geom, config=cfg)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                def on_done():
                    self.prepared_geom = geom
                    self.prepared_geom_key = geom_key
                    self.last_result = result
                    self.current_bgr = result.panorama
                    self.applied_params = params
                    self.last_error = None
                    self._update_metrics_panel(result)
                    self._refresh_viewport()

                    mode_tag = "re-rendered" if reused else "stitched"
                    ph, pw = result.panorama.shape[:2]
                    drop_note = ""
                    if result.dropped_indices:
                        drop_note = f", {len(result.dropped_indices)} dropped"
                    tag_360 = " [360°]" if result.is_360 else ""
                    self._set_busy(
                        False,
                        f"{mode_tag.capitalize()} {len(result.component)}/{len(sel)}{drop_note}"
                        f"{tag_360} in {elapsed_ms:.0f} ms ({pw}×{ph})",
                        "#2ecc71",
                    )

                self._schedule_ui(on_done)
            except Exception as e:
                err_msg = str(e)

                def on_err(msg=err_msg):
                    self.last_error = msg
                    self.lbl_image.config(
                        image="",
                        text=f"Stitch failed:\n{msg}",
                        fg=ACCENT_ERR,
                    )
                    self._set_busy(False, f"Error: {msg}", ACCENT_ERR)
                    if not self._closing:
                        messagebox.showerror("Stitching Error", msg)

                self._schedule_ui(on_err)

        threading.Thread(target=worker, daemon=True).start()

    def trigger_export_hd(self) -> None:
        if self.is_busy or len(self.full_images) < 2:
            return
        params = self._current_params()
        sel = list(params["selection"])
        if len(sel) < 2:
            self._set_status("Select at least 2 photos to export.", ACCENT_ERR)
            return

        default_out_dir = Path("data/output")
        default_out_dir.mkdir(parents=True, exist_ok=True)
        proj_tag = params["projection"]
        bnd_tag = params["boundary_mode"]
        default_name = f"pano_{len(sel)}imgs_{proj_tag}_{bnd_tag}.jpg"

        chosen = filedialog.asksaveasfilename(
            title="Export HD Panorama",
            initialdir=str(default_out_dir),
            initialfile=default_name,
            defaultextension=".jpg",
            filetypes=[
                ("JPEG Image", "*.jpg;*.jpeg"),
                ("PNG Image", "*.png"),
                ("TIFF Image", "*.tif;*.tiff"),
                ("WebP Image", "*.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not chosen:
            return

        out_path = Path(chosen)
        sub_full = [self.full_images[i] for i in sel]
        hd_geom_key = self._geometry_key_from_params(params, HD_WORK_MAX_DIM)
        cached_hd_geom = self.hd_geom if self.hd_geom_key == hd_geom_key else None
        cfg = self._build_config(
            params,
            sub_full,
            work_max_dim=HD_WORK_MAX_DIM,
            max_canvas_dim=HD_MAX_CANVAS_DIM,
            compute_metrics=False,
        )

        self._set_busy(True, f"Exporting HD panorama ({len(sel)} photos) → {out_path.name}...")

        def worker():
            t0 = time.perf_counter()
            try:
                if cached_hd_geom is not None:
                    geom = cached_hd_geom
                else:
                    geom = prepare_geometry(sub_full, config=cfg)

                result = render_from_geometry(sub_full, geom, config=cfg)
                save_image_unicode_safe(out_path, result.panorama)
                elapsed_s = time.perf_counter() - t0
                ph, pw = result.panorama.shape[:2]

                def on_done():
                    self.hd_geom = geom
                    self.hd_geom_key = hd_geom_key
                    self.last_error = None
                    self._set_busy(
                        False,
                        f"Exported {out_path.name} ({pw}×{ph}) in {elapsed_s:.2f}s",
                        "#2ecc71",
                    )

                self._schedule_ui(on_done)
            except Exception as e:
                err_msg = str(e)

                def on_err(msg=err_msg):
                    self.last_error = msg
                    self._set_busy(False, f"Export failed: {msg}", ACCENT_ERR)
                    if not self._closing:
                        messagebox.showerror("HD Export Failed", msg)

                self._schedule_ui(on_err)

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    root = tk.Tk()
    app = PanoramaStudioApp(root)
    root.mainloop()
