"""Interactive Panorama Stitching Studio (v1.5 — strictly classical engine).

Uses the unified classical pipeline in ``src/pipeline.py`` (zero ML/AI,
zero ``cv2.Stitcher``, zero ``cv2.findHomography``) with a two-stage cache:
1. ``prepare_geometry`` (match graph, distractor rejection, self-calibration,
   MST rotations, sparse rotational bundle adjustment).
2. ``render_from_geometry`` (inverse projection, global gain compensation,
   seam finding, multi-band/feather blending, boundary handling, and metrics).
"""

from __future__ import annotations

import ctypes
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

# Modern dark slate studio palette
BG_APP = "#0d1117"
BG_PANEL = "#131722"
BG_CARD = "#1a1f2e"
BG_CARD_ALT = "#161b28"
BG_INPUT = "#0f131c"
BG_HOVER = "#232a3d"
BORDER = "#272e40"
BORDER_STRONG = "#39425b"

FG_PRIMARY = "#e6edf3"
FG_SECONDARY = "#9aa6b8"
FG_MUTED = "#6d788b"

ACCENT_INDIGO = "#6366f1"
ACCENT_INDIGO_HOV = "#4f46e5"
ACCENT_TEAL = "#14b8a6"
ACCENT_TEAL_DARK = "#0f766e"
ACCENT_AMBER = "#f59e0b"
ACCENT_AMBER_HOV = "#d97706"
ACCENT_BLUE = "#0ea5e9"
ACCENT_BLUE_HOV = "#0284c7"
ACCENT_RED = "#ef4444"
ACCENT_RED_DARK = "#7f1d1d"

FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"

# Brief, plain-English explanations shown dynamically under controls & in tooltips
FEATURE_INFO: dict[str, str] = {
    "sift": "Scale/rotation-invariant DoG + 128-D descriptors. Best accuracy.",
    "orb": "Fast binary corners + rotated BRIEF. Quicker, slightly less robust.",
}

PROJECTION_INFO: dict[str, str] = {
    "cylindrical": "Best for horizontal sweeps; keeps vertical lines straight.",
    "spherical": "Best for multi-row or full 360°×180° panoramas.",
    "planar": "Flat perspective; preserves straight lines on narrow FOV (<90°).",
    "stereographic": "Wide-angle conformal look; less edge stretch than planar.",
    "mercator": "Conformal cylinder; stretches tall latitudes for wide architecture.",
}

BLEND_INFO: dict[str, str] = {
    "multiband": "Laplacian pyramid: smooth sky transitions, crisp edge detail.",
    "feather": "Distance-weighted linear blend. Faster, softer on overlaps.",
}

SEAM_INFO: dict[str, str] = {
    "dp": "Dynamic programming cut hides moving objects (ripples, clouds, cars).",
    "voronoi": "Fast center-line cut by mask distance. Good for static scenes.",
}

BOUNDARY_INFO: dict[str, str] = {
    "crop": "Tight bounding box around valid pixels (keeps curved edges).",
    "max_rect": "Largest distortion-free rectangle with zero black corners.",
    "straighten": "Bounded 1D vertical edge stretch to flatten curved borders.",
    "inpaint": "Telea fills only small corner slivers (<8% missing area).",
    "none": "Shows the raw uncropped warped panorama and empty margins.",
}

QUICK_PRESETS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "Balanced",
        "Best all-around: SIFT, BA, cylindrical, DP seam, multi-band, tight crop.",
        {
            "feature_method": "sift",
            "use_ba": True,
            "auto_focal": True,
            "projection": "cylindrical",
            "blend_mode": "multiband",
            "seam_method": "dp",
            "boundary_mode": "crop",
            "wave_correct": True,
            "gain_comp": True,
            "per_channel_wb": False,
        },
    ),
    (
        "Clean Rect",
        "Zero black corners using exact largest inscribed rectangle crop.",
        {
            "feature_method": "sift",
            "use_ba": True,
            "auto_focal": True,
            "projection": "cylindrical",
            "blend_mode": "multiband",
            "seam_method": "dp",
            "boundary_mode": "max_rect",
            "wave_correct": True,
            "gain_comp": True,
            "per_channel_wb": False,
        },
    ),
    (
        "Fast ORB",
        "Faster matching & preview using ORB descriptors, Voronoi seam, feathering.",
        {
            "feature_method": "orb",
            "use_ba": True,
            "auto_focal": True,
            "projection": "cylindrical",
            "blend_mode": "feather",
            "seam_method": "voronoi",
            "boundary_mode": "crop",
            "wave_correct": True,
            "gain_comp": True,
            "per_channel_wb": False,
        },
    ),
    (
        "360° / Grid",
        "Spherical projection tuned for multi-row sweeps or full 360° loops.",
        {
            "feature_method": "sift",
            "use_ba": True,
            "auto_focal": True,
            "projection": "spherical",
            "blend_mode": "multiband",
            "seam_method": "dp",
            "boundary_mode": "crop",
            "wave_correct": True,
            "gain_comp": True,
            "per_channel_wb": False,
        },
    ),
]

GUIDE_SECTIONS: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        "Input & Photo Selection",
        ACCENT_TEAL,
        [
            ("Open Folder...", "Load any folder of overlapping photos (unordered, multi-row, 360°, or mixed with distractors)."),
            ("Photo Thumbnails", "Click any thumbnail to toggle it ON/OFF. After stitching, badges show USED or DROP (isolated distractor)."),
            ("First 2 / Mid 3 / All", "Quickly choose a subset of photos to compare small vs. large panoramas."),
        ],
    ),
    (
        "Geometry Controls (Rebuild Match Graph & BA)",
        ACCENT_AMBER,
        [
            ("Feature Detector", "SIFT finds scale/rotation-invariant keypoints (most accurate). ORB uses fast binary corners (quicker)."),
            ("Bundle Adjustment", "Jointly optimizes all camera rotations (and auto focal length) via Levenberg–Marquardt to remove drift and close 360° loops."),
            ("Focal: Auto / Slider", "Auto estimates focal length from homographies and refines it in BA. Turn off to force a manual focal length (× median width)."),
        ],
    ),
    (
        "Rendering Controls (Instant — Cached Geometry)",
        ACCENT_INDIGO,
        [
            ("Projection", "Maps all cameras onto one surface: Cylindrical (horizontal sweeps), Spherical (multi-row / 360°), Planar (narrow flat scenes), Stereographic (wide conformal), Mercator (tall wide views)."),
            ("Blend Mode", "Multiband blends low frequencies widely (smooth sky) and high frequencies narrowly (sharp edges). Feather uses fast linear distance weights."),
            ("Seam Finder", "DP finds a minimum-error cut that routes around moving objects (water, clouds, cars). Voronoi cuts along the center of overlap. Used by Multiband."),
            ("3D Wave Leveling", "Finds the global up-vector from camera X-axes to straighten tilted or wavy horizons (works L→R, R→L, and 360°)."),
            ("Global Gain Comp", "Solves Brown & Lowe's linear exposure system in linearized RGB so overlapping frames match in brightness."),
            ("Per-Channel WB", "Balances R, G, and B gains separately for subtle white-balance differences (requires Global Gain Comp)."),
            ("Boundary Mode", "Controls empty warped margins: Crop (tight box), Max Rect (zero black corners, no stretch), Straighten (bounded 1D edge stretch), Inpaint (fills small slivers only), None (raw canvas)."),
        ],
    ),
    (
        "Viewport, Actions & Shortcuts",
        ACCENT_BLUE,
        [
            ("Apply / Re-Render", "Runs the stitch. Turns indigo (RE-RENDER INSTANT) when only rendering settings changed, reusing cached geometry."),
            ("Export HD  (Ctrl+E)", "Re-stitches selected full-resolution images (up to 8000 px wide) and saves as JPEG/PNG/TIFF/WebP."),
            ("Zoom & Pan", "Scroll wheel zooms (1×–8×), drag pans, double-click resets to Fit. Shortcuts: Space/Enter Apply, Ctrl+O Open."),
        ],
    ),
    (
        "Strictly Classical IP Guarantee",
        ACCENT_TEAL,
        [
            ("Zero ML / AI", "Pure classical image processing & projective geometry: SIFT/ORB, FLANN, Hartley DLT, RANSAC, Kabsch/LM BA, Burt–Adelson pyramids, DP seams, PSNR/SSIM/ΔE76."),
        ],
    ),
]


def _enable_windows_dpi_awareness() -> None:
    """Enable crisp HiDPI text rendering on Windows without failing elsewhere."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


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


class Tooltip:
    """Lightweight floating dark tooltip attached to any Tk widget."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 420) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip_win: tk.Toplevel | None = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def set_text(self, text: str) -> None:
        self.text = text

    def _schedule(self, _event=None) -> None:
        self._cancel()
        if not self.text:
            return
        try:
            self._after_id = self.widget.after(self.delay_ms, self._show)
        except tk.TclError:
            pass

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip_win is not None or not self.text:
            return
        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_rootx() + 14
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except tk.TclError:
            return

        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        try:
            win.wm_attributes("-topmost", True)
        except tk.TclError:
            pass
        win.configure(bg=BORDER_STRONG)

        frame = tk.Frame(win, bg="#202636", padx=9, pady=6)
        frame.pack(padx=1, pady=1)
        tk.Label(
            frame,
            text=self.text,
            font=(FONT_FAMILY, 8),
            fg=FG_PRIMARY,
            bg="#202636",
            justify=tk.LEFT,
            wraplength=280,
        ).pack()

        win.update_idletasks()
        # Keep tooltip inside screen bounds
        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        tw = win.winfo_reqwidth()
        th = win.winfo_reqheight()
        if x + tw > sw - 12:
            x = max(8, sw - tw - 12)
        if y + th > sh - 24:
            try:
                y = max(8, self.widget.winfo_rooty() - th - 6)
            except tk.TclError:
                y = max(8, sh - th - 24)
        win.wm_geometry(f"+{x}+{y}")
        self._tip_win = win

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None


class _FlatButton(tk.Button):
    """Flat modern button with subtle hover highlight and disabled handling."""

    def __init__(
        self,
        master: tk.Widget,
        bg_normal: str,
        bg_hover: str,
        fg_normal: str = FG_PRIMARY,
        **kwargs: Any,
    ) -> None:
        self._bg_normal = bg_normal
        self._bg_hover = bg_hover
        self._fg_normal = fg_normal
        kwargs.setdefault("relief", tk.FLAT)
        kwargs.setdefault("bd", 0)
        kwargs.setdefault("highlightthickness", 0)
        kwargs.setdefault("cursor", "hand2")
        kwargs.setdefault("bg", bg_normal)
        kwargs.setdefault("fg", fg_normal)
        kwargs.setdefault("activebackground", bg_hover)
        kwargs.setdefault("activeforeground", "#ffffff")
        kwargs.setdefault("disabledforeground", FG_MUTED)
        super().__init__(master, **kwargs)
        self.bind("<Enter>", self._on_enter, add="+")
        self.bind("<Leave>", self._on_leave, add="+")

    def set_palette(self, bg_normal: str, bg_hover: str, fg_normal: str | None = None) -> None:
        self._bg_normal = bg_normal
        self._bg_hover = bg_hover
        if fg_normal is not None:
            self._fg_normal = fg_normal
        self.configure(bg=bg_normal, activebackground=bg_hover, fg=self._fg_normal)

    def _on_enter(self, _event=None) -> None:
        if str(self.cget("state")) != tk.DISABLED:
            self.configure(bg=self._bg_hover)

    def _on_leave(self, _event=None) -> None:
        if str(self.cget("state")) != tk.DISABLED:
            self.configure(bg=self._bg_normal)


class _ScrollableFrame(tk.Frame):
    """Vertically scrollable container with pointer-scoped mouse wheel support."""

    def __init__(self, master: tk.Widget, bg: str) -> None:
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vscroll = ttk.Scrollbar(
            self,
            orient=tk.VERTICAL,
            command=self.canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.canvas.configure(yscrollcommand=self.vscroll.set)
        self.vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._win_id, width=e.width),
        )

        self.bind("<Enter>", self._bind_wheel, add="+")
        self.bind("<Leave>", self._unbind_wheel, add="+")

    def _bind_wheel(self, _event=None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _event=None) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event) -> None:
        if getattr(event, "num", None) == 4:
            self.canvas.yview_scroll(-2, "units")
        elif getattr(event, "num", None) == 5:
            self.canvas.yview_scroll(2, "units")
        else:
            delta = getattr(event, "delta", 0)
            if delta != 0:
                self.canvas.yview_scroll((-1 if delta > 0 else 1) * 2, "units")


class PanoramaStudioApp:
    """Tkinter desktop studio wrapping the unified classical stitching engine."""

    def __init__(self, root: tk.Tk, auto_stitch: bool = True):
        self.root = root
        self.root.title("Panorama Stitching Studio — v1.5 Classical IP")
        self.root.geometry("1500x900")
        self.root.minsize(1060, 660)
        self.root.configure(bg=BG_APP)

        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Dataset state
        self.current_folder: Path | None = None
        self.image_paths: list[Path] = []
        self.full_images: list[np.ndarray] = []
        self.preview_images: list[np.ndarray] = []
        self.selected_indices: list[int] = []
        self.thumb_widgets: list[tuple[tk.Frame, tk.Label, tk.Label, Tooltip]] = []
        self.thumb_photo_refs: list[tk.PhotoImage] = []

        # Cached two-stage pipeline state
        self.prepared_geom: PreparedGeometry | None = None
        self.prepared_geom_key: tuple[Any, ...] | None = None
        self.hd_geom: PreparedGeometry | None = None
        self.hd_geom_key: tuple[Any, ...] | None = None
        self.last_result: StitchResult | None = None
        self.last_selection_map: list[int] = []

        # UI / execution state
        self.is_busy = False
        self.active_tab = "controls"
        self.applied_params: dict[str, Any] | None = None
        self._last_status_msg = "Ready"
        self._last_status_color = ACCENT_TEAL
        self.last_error: str | None = None
        self.current_bgr: np.ndarray | None = None
        self.tk_img_ref: tk.PhotoImage | None = None
        self._tooltips: list[Tooltip] = []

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
        self._init_variables()
        self._build_layout()
        self._rebuild_gallery_thumbnails()
        self._refresh_gallery_ui()
        self._update_metrics_panel(None)
        self._switch_tab("controls")
        self.update_ui_state(preserve_status=True)

        if startup_loaded:
            self._set_status(startup_msg, ACCENT_TEAL)
            if auto_stitch:
                self.root.after(60, self.trigger_stitch)
        else:
            self._show_empty_viewport(
                "No images loaded yet.\nClick Open Folder to choose overlapping photos\n(unordered, multi-row, or 360°)."
            )
            self._set_status(startup_msg, ACCENT_AMBER)

    # ------------------------------------------------------------------
    # Lifecycle & Thread Safety
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        self._closing = True
        try:
            self.progress.stop()
        except Exception:
            pass
        self.root.destroy()

    def _schedule_ui(self, fn) -> None:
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

    def _add_tip(self, widget: tk.Widget, text: str) -> Tooltip:
        tip = Tooltip(widget, text)
        self._tooltips.append(tip)
        return tip

    # ------------------------------------------------------------------
    # Styling & Variables
    # ------------------------------------------------------------------

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Studio.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD_ALT,
            foreground=FG_PRIMARY,
            arrowcolor=FG_SECONDARY,
            bordercolor=BORDER_STRONG,
            lightcolor=BG_CARD_ALT,
            darkcolor=BG_INPUT,
            padding=(6, 4),
        )
        style.map(
            "Studio.TCombobox",
            fieldbackground=[("readonly", BG_INPUT), ("disabled", "#141821")],
            foreground=[("readonly", FG_PRIMARY), ("disabled", FG_MUTED)],
            bordercolor=[("focus", ACCENT_INDIGO), ("readonly", BORDER_STRONG)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_PRIMARY)],
            arrowcolor=[("disabled", FG_MUTED)],
        )
        style.configure(
            "Studio.Horizontal.TProgressbar",
            troughcolor=BG_INPUT,
            background=ACCENT_INDIGO,
            bordercolor=BG_PANEL,
            lightcolor=ACCENT_INDIGO,
            darkcolor=ACCENT_INDIGO,
            thickness=5,
        )
        style.configure(
            "Dark.Vertical.TScrollbar",
            troughcolor=BG_PANEL,
            background="#2c3449",
            bordercolor=BG_PANEL,
            arrowcolor=FG_MUTED,
            width=10,
        )
        style.map("Dark.Vertical.TScrollbar", background=[("active", "#3e4a67")])
        style.configure(
            "Dark.Horizontal.TScrollbar",
            troughcolor=BG_PANEL,
            background="#2c3449",
            bordercolor=BG_PANEL,
            arrowcolor=FG_MUTED,
            width=10,
        )
        style.map("Dark.Horizontal.TScrollbar", background=[("active", "#3e4a67")])

        # Style dropdown popup list nicely
        self.root.option_add("*TCombobox*Listbox.background", "#181d2a")
        self.root.option_add("*TCombobox*Listbox.foreground", FG_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_INDIGO)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", (FONT_FAMILY, 9))

    def _init_variables(self) -> None:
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

    # ------------------------------------------------------------------
    # Main Layout Construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        self._build_topbar()
        self._build_statusbar()

        body = tk.Frame(self.root, bg=BG_APP)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._build_sidebar(body)
        tk.Frame(body, width=1, bg=BORDER).pack(side=tk.LEFT, fill=tk.Y)
        self._build_workspace(body)

        # Keyboard shortcuts
        self.root.bind("<space>", self._on_key_stitch)
        self.root.bind("<Return>", self._on_key_stitch)
        self.root.bind("<Control-o>", lambda _e: self.trigger_open_folder())
        self.root.bind("<Control-e>", lambda _e: self.trigger_export_hd())

    def _build_topbar(self) -> None:
        topbar = tk.Frame(self.root, bg=BG_PANEL, height=54, padx=16)
        topbar.pack(side=tk.TOP, fill=tk.X)
        topbar.pack_propagate(False)

        # Left branding + folder summary
        left = tk.Frame(topbar, bg=BG_PANEL)
        left.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            left,
            text="◈",
            font=(FONT_FAMILY, 15, "bold"),
            fg=ACCENT_TEAL,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, padx=(0, 7))
        tk.Label(
            left,
            text="Panorama Studio",
            font=(FONT_FAMILY, 13, "bold"),
            fg=FG_PRIMARY,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT)
        tk.Label(
            left,
            text="v1.5 • CLASSICAL IP",
            font=(FONT_FAMILY, 7, "bold"),
            fg="#07221f",
            bg=ACCENT_TEAL,
            padx=7,
            pady=2,
        ).pack(side=tk.LEFT, padx=(10, 14))

        tk.Frame(left, width=1, height=22, bg=BORDER_STRONG).pack(side=tk.LEFT, padx=(0, 12))

        self.lbl_folder = tk.Label(
            left,
            text="No folder loaded",
            font=(FONT_FAMILY, 9),
            fg=FG_SECONDARY,
            bg=BG_PANEL,
        )
        self.lbl_folder.pack(side=tk.LEFT)

        # Right primary header actions
        right = tk.Frame(topbar, bg=BG_PANEL)
        right.pack(side=tk.RIGHT, fill=tk.Y, pady=10)

        self.btn_open = _FlatButton(
            right,
            bg_normal=BG_CARD,
            bg_hover=BG_HOVER,
            fg_normal=FG_PRIMARY,
            text="📂  Open Folder...",
            font=(FONT_FAMILY, 9, "bold"),
            padx=12,
            pady=5,
            command=self.trigger_open_folder,
        )
        self.btn_open.configure(highlightbackground=BORDER_STRONG, highlightthickness=1)
        self.btn_open.pack(side=tk.LEFT, padx=(0, 8))
        self._add_tip(
            self.btn_open,
            "Choose any folder of overlapping photos (Ctrl+O). Works with unordered files, multi-row sweeps, 360° loops, and distractor photos.",
        )

        self.btn_guide_toggle = _FlatButton(
            right,
            bg_normal=BG_CARD,
            bg_hover=BG_HOVER,
            fg_normal=FG_SECONDARY,
            text="?  Guide",
            font=(FONT_FAMILY, 9, "bold"),
            padx=11,
            pady=5,
            command=lambda: self._switch_tab("guide" if self.active_tab != "guide" else "controls"),
        )
        self.btn_guide_toggle.configure(highlightbackground=BORDER, highlightthickness=1)
        self.btn_guide_toggle.pack(side=tk.LEFT, padx=(0, 8))
        self._add_tip(self.btn_guide_toggle, "Show/hide the quick guide explaining every setting in the studio.")

        self.btn_export = _FlatButton(
            right,
            bg_normal=ACCENT_BLUE,
            bg_hover=ACCENT_BLUE_HOV,
            fg_normal="#ffffff",
            text="⭳  Export HD",
            font=(FONT_FAMILY, 9, "bold"),
            padx=13,
            pady=5,
            command=self.trigger_export_hd,
        )
        self.btn_export.pack(side=tk.LEFT)
        self._add_tip(
            self.btn_export,
            "Re-stitch the selected images at full resolution (up to 8000 px wide) and save as JPEG, PNG, TIFF, or WebP (Ctrl+E).",
        )

        tk.Frame(self.root, height=1, bg=BORDER).pack(side=tk.TOP, fill=tk.X)

    def _build_statusbar(self) -> None:
        tk.Frame(self.root, height=1, bg=BORDER).pack(side=tk.BOTTOM, fill=tk.X)
        bar = tk.Frame(self.root, bg=BG_PANEL, height=30, padx=14)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        bar.pack_propagate(False)

        self.lbl_status_dot = tk.Label(
            bar, text="●", font=(FONT_FAMILY, 9), fg=ACCENT_TEAL, bg=BG_PANEL
        )
        self.lbl_status_dot.pack(side=tk.LEFT, padx=(0, 6))

        self.lbl_status = tk.Label(
            bar,
            text="Ready",
            font=(FONT_FAMILY, 8, "bold"),
            fg=FG_SECONDARY,
            bg=BG_PANEL,
            anchor="w",
        )
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.progress = ttk.Progressbar(
            bar,
            mode="indeterminate",
            style="Studio.Horizontal.TProgressbar",
            length=160,
        )
        self.progress.pack(side=tk.RIGHT, padx=(10, 0), pady=12)

        tk.Label(
            bar,
            text="Space / Enter: Apply   •   Ctrl+O: Open   •   Ctrl+E: Export HD",
            font=(FONT_FAMILY, 8),
            fg=FG_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.RIGHT, padx=(12, 6))

    def _build_sidebar(self, parent: tk.Widget) -> None:
        sidebar = tk.Frame(parent, width=410, bg=BG_PANEL)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        # Custom pill tab bar
        tab_bar = tk.Frame(sidebar, bg=BG_PANEL, padx=12, pady=10)
        tab_bar.pack(side=tk.TOP, fill=tk.X)

        tab_wrap = tk.Frame(tab_bar, bg=BG_INPUT, padx=3, pady=3)
        tab_wrap.pack(fill=tk.X)

        self.tab_buttons: dict[str, _FlatButton] = {}
        for key, title in (("controls", "Controls"), ("metrics", "Metrics"), ("guide", "Guide")):
            btn = _FlatButton(
                tab_wrap,
                bg_normal=BG_INPUT,
                bg_hover=BG_HOVER,
                fg_normal=FG_SECONDARY,
                text=title,
                font=(FONT_FAMILY, 9, "bold"),
                pady=5,
                command=lambda k=key: self._switch_tab(k),
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
            self.tab_buttons[key] = btn

        self._add_tip(self.tab_buttons["controls"], "Adjust geometry, projection, blending, and boundary settings.")
        self._add_tip(self.tab_buttons["metrics"], "Inspect quantitative classical IP metrics and per-image exposure gains.")
        self._add_tip(self.tab_buttons["guide"], "Brief plain-English guide explaining what every control does.")

        # Sticky bottom action bar inside sidebar
        action_bar = tk.Frame(sidebar, bg=BG_PANEL, padx=12, pady=10)
        action_bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Frame(sidebar, height=1, bg=BORDER).pack(side=tk.BOTTOM, fill=tk.X)

        self.btn_apply = _FlatButton(
            action_bar,
            bg_normal=ACCENT_AMBER,
            bg_hover=ACCENT_AMBER_HOV,
            fg_normal="#111827",
            text="AUTO-STITCH / APPLY",
            font=(FONT_FAMILY, 10, "bold"),
            pady=9,
            command=self.trigger_stitch,
        )
        self.btn_apply.pack(fill=tk.X)
        self._add_tip(
            self.btn_apply,
            "Run stitching with current settings. Shows 'RE-RENDER (INSTANT)' when only rendering options changed so cached geometry is reused.",
        )

        self.lbl_apply_hint = tk.Label(
            action_bar,
            text="Geometry changes rebuild match graph & BA; rendering changes are instant.",
            font=(FONT_FAMILY, 8),
            fg=FG_MUTED,
            bg=BG_PANEL,
            anchor="center",
        )
        self.lbl_apply_hint.pack(fill=tk.X, pady=(5, 0))

        # Tab content container
        self.tab_container = tk.Frame(sidebar, bg=BG_PANEL)
        self.tab_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.tab_controls = _ScrollableFrame(self.tab_container, bg=BG_PANEL)
        self.tab_metrics = _ScrollableFrame(self.tab_container, bg=BG_PANEL)
        self.tab_guide = _ScrollableFrame(self.tab_container, bg=BG_PANEL)

        self._populate_controls_tab(self.tab_controls.inner)
        self._populate_metrics_tab(self.tab_metrics.inner)
        self._populate_guide_tab(self.tab_guide.inner)

    def _switch_tab(self, tab_key: str) -> None:
        self.active_tab = tab_key
        for key, frame in (
            ("controls", self.tab_controls),
            ("metrics", self.tab_metrics),
            ("guide", self.tab_guide),
        ):
            frame.pack_forget()
            btn = self.tab_buttons[key]
            if key == tab_key:
                btn.set_palette(ACCENT_INDIGO, ACCENT_INDIGO_HOV, "#ffffff")
            else:
                btn.set_palette(BG_INPUT, BG_HOVER, FG_SECONDARY)

        target = {
            "controls": self.tab_controls,
            "metrics": self.tab_metrics,
            "guide": self.tab_guide,
        }[tab_key]
        target.pack(fill=tk.BOTH, expand=True)

    def _make_card(
        self, parent: tk.Widget, title: str, badge_text: str = "", badge_fg: str = FG_MUTED
    ) -> tk.Frame:
        outer = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        outer.pack(fill=tk.X, padx=12, pady=(0, 9))

        hdr = tk.Frame(outer, bg=BG_CARD)
        hdr.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            hdr,
            text=title,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        if badge_text:
            tk.Label(
                hdr,
                text=badge_text,
                font=(FONT_FAMILY, 7, "bold"),
                fg=badge_fg,
                bg=BG_CARD_ALT,
                padx=6,
                pady=2,
            ).pack(side=tk.RIGHT)
        return outer

    def _desc_label(self, parent: tk.Widget, text: str = "") -> tk.Label:
        lbl = tk.Label(
            parent,
            text=text,
            font=(FONT_FAMILY, 8),
            fg=FG_MUTED,
            bg=BG_CARD,
            anchor="w",
            justify=tk.LEFT,
            wraplength=336,
        )
        lbl.pack(fill=tk.X, pady=(1, 4))
        return lbl

    def _populate_controls_tab(self, inner: tk.Widget) -> None:
        # Top spacer + quick presets
        preset_card = self._make_card(inner, "Quick Presets", "1-CLICK", ACCENT_TEAL)
        preset_row = tk.Frame(preset_card, bg=BG_CARD)
        preset_row.pack(fill=tk.X, pady=(0, 2))
        for i, (label, tip_text, cfg_dict) in enumerate(QUICK_PRESETS):
            btn = _FlatButton(
                preset_row,
                bg_normal=BG_INPUT,
                bg_hover=BG_HOVER,
                fg_normal=FG_PRIMARY,
                text=label,
                font=(FONT_FAMILY, 8, "bold"),
                pady=5,
                command=lambda d=cfg_dict, nm=label: self._apply_quick_preset(nm, d),
            )
            btn.configure(highlightbackground=BORDER_STRONG, highlightthickness=1)
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if i == 0 else 4, 0))
            self._add_tip(btn, tip_text)
        self._desc_label(
            preset_card,
            "Applies curated classical settings right away. Hover any control for help.",
        )

        # ---- Card 1: Alignment & Geometry ----
        c_geom = self._make_card(inner, "1. Alignment & Geometry", "● REBUILDS", ACCENT_AMBER)

        row_f = tk.Frame(c_geom, bg=BG_CARD)
        row_f.pack(fill=tk.X)
        tk.Label(
            row_f,
            text="Feature Detector",
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_SECONDARY,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        self.cb_feature = ttk.Combobox(
            row_f,
            textvariable=self.var_feature,
            values=list(SUPPORTED_FEATURE_METHODS),
            state="readonly",
            style="Studio.TCombobox",
            width=15,
        )
        self.cb_feature.pack(side=tk.RIGHT)
        self.cb_feature.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())
        self._add_tip(
            self.cb_feature,
            "Keypoint detector & descriptor used to match overlapping photos:\n• sift — Best accuracy & scale/rotation invariance\n• orb — Faster binary descriptors",
        )
        self.lbl_desc_feature = self._desc_label(c_geom, FEATURE_INFO["sift"])

        self.chk_ba = tk.Checkbutton(
            c_geom,
            text="Bundle Adjustment (global alignment)",
            variable=self.var_use_ba,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            command=self.update_ui_state,
        )
        self.chk_ba.pack(anchor="w", pady=(2, 0))
        self._add_tip(
            self.chk_ba,
            "Jointly refines all camera angles (and auto focal length) with sparse Levenberg–Marquardt to remove chain drift and close 360° loops.",
        )
        self._desc_label(c_geom, "Jointly aligns all cameras to eliminate drift & close 360° loops.")

        # Focal override
        focal_hdr = tk.Frame(c_geom, bg=BG_CARD)
        focal_hdr.pack(fill=tk.X, pady=(4, 0))
        self.chk_auto_focal = tk.Checkbutton(
            focal_hdr,
            text="Auto Focal Length (Self-Calib)",
            variable=self.var_auto_focal,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            command=self.update_ui_state,
        )
        self.chk_auto_focal.pack(side=tk.LEFT)
        self._add_tip(
            self.chk_auto_focal,
            "ON: Estimates camera focal length from homographies and refines it in BA.\nOFF: Lets you override focal length manually using the slider below.",
        )
        self.lbl_focal_val = tk.Label(
            focal_hdr,
            text="Auto",
            font=(MONO_FAMILY, 8, "bold"),
            fg=ACCENT_TEAL,
            bg=BG_CARD_ALT,
            padx=6,
            pady=1,
        )
        self.lbl_focal_val.pack(side=tk.RIGHT)

        self.scale_focal = tk.Scale(
            c_geom,
            variable=self.var_focal_mult,
            from_=0.40,
            to=2.50,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            showvalue=False,
            width=12,
            sliderlength=18,
            bg=BG_CARD,
            troughcolor=BG_INPUT,
            activebackground=ACCENT_TEAL,
            highlightthickness=0,
            bd=0,
            command=lambda _v: self.update_ui_state(),
        )
        self.scale_focal.pack(fill=tk.X, pady=(2, 0))
        self._add_tip(
            self.scale_focal,
            "Manual focal length multiplier relative to median image width (active only when Auto Focal is unchecked). Larger values flatten curvature.",
        )
        self.lbl_focal_hint = self._desc_label(
            c_geom, "Self-calibrated from homographies & refined by BA."
        )

        # ---- Card 2: Projection & Blending ----
        c_rend = self._make_card(inner, "2. Projection & Blending", "● INSTANT", ACCENT_TEAL)

        row_p = tk.Frame(c_rend, bg=BG_CARD)
        row_p.pack(fill=tk.X)
        tk.Label(
            row_p,
            text="Projection",
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_SECONDARY,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        self.cb_projection = ttk.Combobox(
            row_p,
            textvariable=self.var_projection,
            values=list(SUPPORTED_PROJECTIONS),
            state="readonly",
            style="Studio.TCombobox",
            width=15,
        )
        self.cb_projection.pack(side=tk.RIGHT)
        self.cb_projection.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())
        self._add_tip(
            self.cb_projection,
            "Surface onto which all cameras are warped:\n"
            + "\n".join(f"• {k} — {v}" for k, v in PROJECTION_INFO.items()),
        )
        self.lbl_desc_proj = self._desc_label(c_rend, PROJECTION_INFO["cylindrical"])

        # Blend & Seam row
        bs_row = tk.Frame(c_rend, bg=BG_CARD)
        bs_row.pack(fill=tk.X, pady=(2, 0))

        b_col = tk.Frame(bs_row, bg=BG_CARD)
        b_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        tk.Label(
            b_col, text="Blend Mode", font=(FONT_FAMILY, 8, "bold"),
            fg=FG_SECONDARY, bg=BG_CARD, anchor="w"
        ).pack(fill=tk.X, pady=(0, 2))
        self.cb_blend = ttk.Combobox(
            b_col,
            textvariable=self.var_blend,
            values=list(SUPPORTED_BLEND_MODES),
            state="readonly",
            style="Studio.TCombobox",
        )
        self.cb_blend.pack(fill=tk.X)
        self.cb_blend.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())
        self._add_tip(
            self.cb_blend,
            "How overlapping pixels are combined:\n• multiband — Laplacian pyramid (best quality)\n• feather — Fast distance-weighted linear blend",
        )

        s_col = tk.Frame(bs_row, bg=BG_CARD)
        s_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        tk.Label(
            s_col, text="Seam Finder", font=(FONT_FAMILY, 8, "bold"),
            fg=FG_SECONDARY, bg=BG_CARD, anchor="w"
        ).pack(fill=tk.X, pady=(0, 2))
        self.cb_seam = ttk.Combobox(
            s_col,
            textvariable=self.var_seam,
            values=list(SUPPORTED_SEAM_METHODS),
            state="readonly",
            style="Studio.TCombobox",
        )
        self.cb_seam.pack(fill=tk.X)
        self.cb_seam.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())
        self._add_tip(
            self.cb_seam,
            "Where Multiband places transitions:\n• dp — Minimum-error cut avoids moving objects\n• voronoi — Fast center-of-overlap cut",
        )

        self.lbl_desc_bs = self._desc_label(c_rend, "")

        # Leveling + Photometry toggles
        self.chk_wave = tk.Checkbutton(
            c_rend,
            text="3D Wave Leveling (level horizon)",
            variable=self.var_wave_correct,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            command=self.update_ui_state,
        )
        self.chk_wave.pack(anchor="w", pady=(2, 0))
        self._add_tip(
            self.chk_wave,
            "Automatically levels a tilted or wavy horizon using the camera X-axis covariance (Brown & Lowe 2007). Works L→R, R→L, and 360°.",
        )
        self._desc_label(c_rend, "Straightens wavy/tilted horizons across wide sweeps.")

        gain_row = tk.Frame(c_rend, bg=BG_CARD)
        gain_row.pack(fill=tk.X, pady=(2, 0))
        self.chk_gain = tk.Checkbutton(
            gain_row,
            text="Global Gain Comp",
            variable=self.var_gain_comp,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            command=self.update_ui_state,
        )
        self.chk_gain.pack(side=tk.LEFT)
        self._add_tip(
            self.chk_gain,
            "Balances brightness across all overlapping frames simultaneously in linearized sRGB (Brown & Lowe 2007).",
        )

        self.chk_wb = tk.Checkbutton(
            gain_row,
            text="Per-Channel WB",
            variable=self.var_per_channel_wb,
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            command=self.update_ui_state,
        )
        self.chk_wb.pack(side=tk.RIGHT)
        self._add_tip(
            self.chk_wb,
            "Adjusts Red, Green, and Blue gains separately to reduce white-balance drift (requires Global Gain Comp).",
        )
        self._desc_label(c_rend, "Matches exposure/brightness (and optional WB) across overlaps.")

        # ---- Card 3: Output Boundary ----
        c_bnd = self._make_card(inner, "3. Output Boundary", "● INSTANT", ACCENT_TEAL)

        row_b = tk.Frame(c_bnd, bg=BG_CARD)
        row_b.pack(fill=tk.X)
        tk.Label(
            row_b,
            text="Boundary Mode",
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_SECONDARY,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        self.cb_boundary = ttk.Combobox(
            row_b,
            textvariable=self.var_boundary,
            values=list(SUPPORTED_BOUNDARY_MODES),
            state="readonly",
            style="Studio.TCombobox",
            width=15,
        )
        self.cb_boundary.pack(side=tk.RIGHT)
        self.cb_boundary.bind("<<ComboboxSelected>>", lambda _e: self.update_ui_state())
        self._add_tip(
            self.cb_boundary,
            "How empty warped borders are handled:\n"
            + "\n".join(f"• {k} — {v}" for k, v in BOUNDARY_INFO.items()),
        )
        self.lbl_desc_bnd = self._desc_label(c_bnd, BOUNDARY_INFO["crop"])

    def _populate_metrics_tab(self, inner: tk.Widget) -> None:
        self.metric_cards: dict[str, tuple[tk.Label, tk.Label]] = {}

        c_sum = self._make_card(inner, "Stitch Summary")
        self.lbl_badge_360 = tk.Label(
            c_sum,
            text="360° LOOP DETECTED",
            font=(FONT_FAMILY, 7, "bold"),
            fg="#111827",
            bg=ACCENT_AMBER,
            padx=7,
            pady=2,
        )
        for key, label, meaning in (
            ("canvas", "Canvas & Valid Area", "Output resolution and % of non-empty pixels."),
            ("runtime", "Runtime", "Total time split into geometry (g) and rendering (r)."),
            ("component", "Images Used", "Matched panorama group vs. dropped distractors."),
            ("focal", "Focal Length", "Self-calibrated initial → bundle-adjusted focal (px)."),
        ):
            self._add_metric_row(c_sum, key, label, meaning)

        c_geom = self._make_card(inner, "Alignment & Photometry")
        for key, label, meaning in (
            ("ba_err", "BA Ray / Pixel Err", "Residual alignment error (lower is tighter)."),
            ("overlap_psnr", "Overlap PSNR", "Pixel similarity in overlaps (higher dB is better)."),
            ("overlap_ssim", "Overlap SSIM", "Structural similarity (1.0 = identical structure)."),
            ("overlap_de", "Overlap CIE ΔE76", "Perceptual color difference (lower is closer)."),
        ):
            self._add_metric_row(c_geom, key, label, meaning)

        c_qual = self._make_card(inner, "Seam & Sharpness")
        for key, label, meaning in (
            ("seam_ratio", "Seam Grad Ratio", "Edge jump at seams vs. interior (ideal ~1.0)."),
            ("sharpness", "Laplacian Variance", "Focus/crispness score (higher = sharper)."),
            ("entropy", "Shannon Entropy", "Tonal detail in bits (0–8; higher = richer)."),
        ):
            self._add_metric_row(c_qual, key, label, meaning)

        c_gains = self._make_card(inner, "Exposure Gains", "PER IMAGE")
        self.gains_canvas = tk.Canvas(
            c_gains, bg=BG_CARD, height=64, highlightthickness=0, bd=0
        )
        self.gains_canvas.pack(fill=tk.X, pady=(2, 2))
        self._desc_label(c_gains, "Multiplier applied to each frame around 1.00× (white tick).")

        self.lbl_dropped_list = tk.Label(
            inner,
            text="",
            font=(FONT_FAMILY, 8),
            fg=ACCENT_AMBER,
            bg=BG_PANEL,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self.lbl_dropped_list.pack(fill=tk.X, padx=14, pady=(0, 8))

    def _add_metric_row(
        self, parent: tk.Widget, key: str, title: str, meaning: str
    ) -> None:
        box = tk.Frame(parent, bg=BG_CARD)
        box.pack(fill=tk.X, pady=3)
        top = tk.Frame(box, bg=BG_CARD)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text=title,
            font=(FONT_FAMILY, 8, "bold"),
            fg=FG_SECONDARY,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        val = tk.Label(
            top,
            text="—",
            font=(MONO_FAMILY, 8, "bold"),
            fg=FG_PRIMARY,
            bg=BG_CARD,
        )
        val.pack(side=tk.RIGHT)
        sub = tk.Label(
            box,
            text=meaning,
            font=(FONT_FAMILY, 7),
            fg=FG_MUTED,
            bg=BG_CARD,
            anchor="w",
        )
        sub.pack(fill=tk.X)
        self.metric_cards[key] = (val, sub)

    def _populate_guide_tab(self, inner: tk.Widget) -> None:
        for title, color, items in GUIDE_SECTIONS:
            card = self._make_card(inner, title, "GUIDE", color)
            for name, desc in items:
                row = tk.Frame(card, bg=BG_CARD)
                row.pack(fill=tk.X, pady=2)
                tk.Label(
                    row,
                    text=name,
                    font=(FONT_FAMILY, 8, "bold"),
                    fg=FG_PRIMARY,
                    bg=BG_CARD,
                    anchor="w",
                ).pack(fill=tk.X)
                tk.Label(
                    row,
                    text=desc,
                    font=(FONT_FAMILY, 8),
                    fg=FG_MUTED,
                    bg=BG_CARD,
                    anchor="w",
                    justify=tk.LEFT,
                    wraplength=336,
                ).pack(fill=tk.X, pady=(0, 3))

    def _build_workspace(self, parent: tk.Widget) -> None:
        right = tk.Frame(parent, bg=BG_APP)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---- Top Photo Filmstrip ----
        gal_wrap = tk.Frame(right, bg=BG_PANEL, padx=14, pady=8)
        gal_wrap.pack(side=tk.TOP, fill=tk.X)

        gal_hdr = tk.Frame(gal_wrap, bg=BG_PANEL)
        gal_hdr.pack(fill=tk.X, pady=(0, 6))

        self.lbl_gallery = tk.Label(
            gal_hdr,
            text="PHOTO GALLERY (0/0 selected)",
            font=(FONT_FAMILY, 9, "bold"),
            fg=FG_PRIMARY,
            bg=BG_PANEL,
        )
        self.lbl_gallery.pack(side=tk.LEFT)
        tk.Label(
            gal_hdr,
            text="•  Click a thumbnail to include / exclude",
            font=(FONT_FAMILY, 8),
            fg=FG_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.btn_preset_all = _FlatButton(
            gal_hdr,
            bg_normal=ACCENT_TEAL_DARK,
            bg_hover=ACCENT_TEAL,
            fg_normal="#ffffff",
            text="All (0)",
            font=(FONT_FAMILY, 8, "bold"),
            padx=9,
            pady=3,
            command=lambda: self._set_selection_preset("all"),
        )
        self.btn_preset_all.pack(side=tk.RIGHT, padx=(4, 0))
        self._add_tip(self.btn_preset_all, "Select every photo in the loaded folder.")

        self.btn_preset_mid3 = _FlatButton(
            gal_hdr,
            bg_normal=BG_CARD,
            bg_hover=BG_HOVER,
            fg_normal=FG_PRIMARY,
            text="Middle 3",
            font=(FONT_FAMILY, 8, "bold"),
            padx=9,
            pady=3,
            command=lambda: self._set_selection_preset("mid3"),
        )
        self.btn_preset_mid3.configure(highlightbackground=BORDER, highlightthickness=1)
        self.btn_preset_mid3.pack(side=tk.RIGHT, padx=(4, 0))
        self._add_tip(self.btn_preset_mid3, "Select only the middle 3 images for quick testing.")

        self.btn_preset_first2 = _FlatButton(
            gal_hdr,
            bg_normal=BG_CARD,
            bg_hover=BG_HOVER,
            fg_normal=FG_PRIMARY,
            text="First 2",
            font=(FONT_FAMILY, 8, "bold"),
            padx=9,
            pady=3,
            command=lambda: self._set_selection_preset("first2"),
        )
        self.btn_preset_first2.configure(highlightbackground=BORDER, highlightthickness=1)
        self.btn_preset_first2.pack(side=tk.RIGHT)
        self._add_tip(self.btn_preset_first2, "Select only the first 2 images for a simple pair stitch.")

        strip_box = tk.Frame(gal_wrap, bg=BG_PANEL)
        strip_box.pack(fill=tk.X)

        self.gallery_canvas = tk.Canvas(
            strip_box, bg=BG_PANEL, highlightthickness=0, bd=0, height=92
        )
        self.gallery_hscroll = ttk.Scrollbar(
            strip_box,
            orient=tk.HORIZONTAL,
            command=self.gallery_canvas.xview,
            style="Dark.Horizontal.TScrollbar",
        )
        self.gallery_canvas.configure(xscrollcommand=self.gallery_hscroll.set)
        self.gallery_canvas.pack(side=tk.TOP, fill=tk.X)
        self.gallery_hscroll.pack(side=tk.BOTTOM, fill=tk.X)

        self.strip_frame = tk.Frame(self.gallery_canvas, bg=BG_PANEL)
        self.gallery_canvas.create_window((0, 0), window=self.strip_frame, anchor="nw")
        self.strip_frame.bind(
            "<Configure>",
            lambda e: self.gallery_canvas.configure(
                scrollregion=self.gallery_canvas.bbox("all"),
                height=max(88, e.height),
            ),
        )

        tk.Frame(right, height=1, bg=BORDER).pack(side=tk.TOP, fill=tk.X)

        # ---- Viewport Zoom Toolbar ----
        zoom_bar = tk.Frame(right, bg=BG_CARD_ALT, height=38, padx=14)
        zoom_bar.pack(side=tk.TOP, fill=tk.X)
        zoom_bar.pack_propagate(False)

        self.lbl_zoom = tk.Label(
            zoom_bar,
            text="Fit (1.0×)  •  Scroll: Zoom  •  Drag: Pan  •  Double-click: Fit",
            font=(FONT_FAMILY, 8, "bold"),
            fg=FG_SECONDARY,
            bg=BG_CARD_ALT,
        )
        self.lbl_zoom.pack(side=tk.LEFT)

        btn_fit = _FlatButton(
            zoom_bar, bg_normal=BG_CARD, bg_hover=BG_HOVER, fg_normal=FG_PRIMARY,
            text="Fit", font=(FONT_FAMILY, 8, "bold"), padx=10, pady=3,
            command=self.reset_zoom,
        )
        btn_fit.pack(side=tk.RIGHT, padx=(4, 0), pady=6)
        self._add_tip(btn_fit, "Reset view to fit the full panorama (or double-click image).")

        btn_detail = _FlatButton(
            zoom_bar, bg_normal=BG_CARD, bg_hover=BG_HOVER, fg_normal=FG_PRIMARY,
            text="2.5× Detail", font=(FONT_FAMILY, 8, "bold"), padx=10, pady=3,
            command=lambda: self.set_zoom(2.5),
        )
        btn_detail.pack(side=tk.RIGHT, padx=(4, 0), pady=6)
        self._add_tip(btn_detail, "Zoom in 2.5× to inspect seams, edges, and sharpness.")

        btn_zin = _FlatButton(
            zoom_bar, bg_normal=BG_CARD, bg_hover=BG_HOVER, fg_normal=FG_PRIMARY,
            text="+", font=(FONT_FAMILY, 9, "bold"), padx=9, pady=2,
            command=lambda: self.set_zoom(self.zoom_factor * 1.35),
        )
        btn_zin.pack(side=tk.RIGHT, padx=(4, 0), pady=6)
        self._add_tip(btn_zin, "Zoom in (up to 8×).")

        btn_zout = _FlatButton(
            zoom_bar, bg_normal=BG_CARD, bg_hover=BG_HOVER, fg_normal=FG_PRIMARY,
            text="−", font=(FONT_FAMILY, 9, "bold"), padx=9, pady=2,
            command=lambda: self.set_zoom(self.zoom_factor / 1.35),
        )
        btn_zout.pack(side=tk.RIGHT, pady=6)
        self._add_tip(btn_zout, "Zoom out.")

        tk.Frame(right, height=1, bg=BORDER).pack(side=tk.TOP, fill=tk.X)

        # ---- Main Panorama Viewport ----
        self.viewport = tk.Frame(right, bg=BG_APP)
        self.viewport.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.viewport.bind("<Configure>", lambda _e: self._refresh_viewport())

        self.lbl_image = tk.Label(
            self.viewport,
            bg=BG_APP,
            text="Ready to stitch.",
            fg=FG_SECONDARY,
            font=(FONT_FAMILY, 12),
            cursor="fleur",
            justify=tk.CENTER,
        )
        self.lbl_image.pack(expand=True)

        self.empty_open_btn = _FlatButton(
            self.viewport,
            bg_normal=ACCENT_INDIGO,
            bg_hover=ACCENT_INDIGO_HOV,
            fg_normal="#ffffff",
            text="📂  Open Image Folder",
            font=(FONT_FAMILY, 10, "bold"),
            padx=18,
            pady=9,
            command=self.trigger_open_folder,
        )

        for widget in (self.viewport, self.lbl_image):
            widget.bind("<MouseWheel>", self._on_mouse_wheel)
            widget.bind("<Button-4>", self._on_mouse_wheel)
            widget.bind("<Button-5>", self._on_mouse_wheel)
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_move)
            widget.bind("<Double-Button-1>", lambda _e: self.reset_zoom())

    def _show_empty_viewport(self, message: str) -> None:
        self.lbl_image.config(image="", text=message, fg=FG_SECONDARY)
        self.empty_open_btn.place(relx=0.5, rely=0.64, anchor="center")

    def _hide_empty_cta(self) -> None:
        self.empty_open_btn.place_forget()

    def _on_key_stitch(self, event) -> None:
        cls = event.widget.winfo_class() if event.widget is not None else ""
        if cls in ("TCombobox", "Entry", "Text", "Spinbox"):
            return
        self.trigger_stitch()

    # ------------------------------------------------------------------
    # Presets & Folder / Gallery Management
    # ------------------------------------------------------------------

    def _apply_quick_preset(self, name: str, cfg: dict[str, Any]) -> None:
        if self.is_busy:
            return
        self.var_feature.set(cfg["feature_method"])
        self.var_use_ba.set(cfg["use_ba"])
        self.var_auto_focal.set(cfg["auto_focal"])
        self.var_projection.set(cfg["projection"])
        self.var_blend.set(cfg["blend_mode"])
        self.var_seam.set(cfg["seam_method"])
        self.var_boundary.set(cfg["boundary_mode"])
        self.var_wave_correct.set(cfg["wave_correct"])
        self.var_gain_comp.set(cfg["gain_comp"])
        self.var_per_channel_wb.set(cfg["per_channel_wb"])
        self.update_ui_state()
        self._set_status(f"Applied preset '{name}' — click Apply or press Space", ACCENT_INDIGO)

    def _load_folder_into_state(self, folder: str | Path) -> None:
        folder_path = Path(folder)
        imgs, paths = load_images(folder_path, return_paths=True)
        previews = [resize_max_width(im, PREVIEW_MAX_WIDTH) for im in imgs]

        self.current_folder = folder_path
        self.image_paths = paths
        self.full_images = imgs
        self.preview_images = previews
        self.selected_indices = list(range(len(previews)))

        self.prepared_geom = None
        self.prepared_geom_key = None
        self.hd_geom = None
        self.hd_geom_key = None
        self.last_result = None
        self.last_selection_map = []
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
            if len(folder_txt) > 34:
                folder_txt = "…" + folder_txt[-33:]
            self.lbl_folder.config(
                text=f"{folder_txt}  •  {len(self.preview_images)} images",
                fg=FG_SECONDARY,
            )
        else:
            self.lbl_folder.config(text="No folder loaded", fg=FG_MUTED)

        n = len(self.preview_images)
        self.btn_preset_all.config(text=f"All ({n})")

        for idx, (img, path) in enumerate(zip(self.preview_images, self.image_paths)):
            thumb_img = crop_to_photoimage(img, 100, 58)
            self.thumb_photo_refs.append(thumb_img)

            card = tk.Frame(self.strip_frame, bg=ACCENT_TEAL, padx=2, pady=2, cursor="hand2")
            card.pack(side=tk.LEFT, padx=(0, 7))

            pic_wrap = tk.Frame(card, bg=BG_APP, cursor="hand2")
            pic_wrap.pack()
            lbl_pic = tk.Label(pic_wrap, image=thumb_img, bg=BG_APP, cursor="hand2")
            lbl_pic.pack()

            lbl_badge = tk.Label(
                pic_wrap,
                text="ON",
                font=(FONT_FAMILY, 6, "bold"),
                fg="#07221f",
                bg=ACCENT_TEAL,
                padx=4,
                pady=0,
            )
            lbl_badge.place(relx=1.0, rely=0.0, anchor="ne", x=-2, y=2)

            lbl_cap = tk.Label(
                card,
                text=f"#{idx + 1} {_short_stem(path, 9)}",
                font=(FONT_FAMILY, 7, "bold"),
                fg=FG_PRIMARY,
                bg=BG_CARD,
                cursor="hand2",
                padx=3,
                pady=1,
            )
            lbl_cap.pack(fill=tk.X)

            h_full, w_full = self.full_images[idx].shape[:2]
            tip = Tooltip(
                card,
                f"{path.name}\nResolution: {w_full} × {h_full} px\nClick to include/exclude from stitching.",
            )
            for w in (card, pic_wrap, lbl_pic, lbl_cap, lbl_badge):
                w.bind("<Button-1>", lambda _e, i=idx: self._toggle_photo(i))
            self.thumb_widgets.append((card, lbl_cap, lbl_badge, tip))

        self.gallery_canvas.xview_moveto(0.0)

    def _toggle_photo(self, idx: int) -> None:
        if self.is_busy:
            return
        if idx in self.selected_indices:
            if len(self.selected_indices) <= 2:
                self._set_status("At least 2 photos must remain selected.", ACCENT_RED)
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
            self.lbl_gallery.config(text="PHOTO GALLERY (0/0 selected)")
            return

        self.lbl_gallery.config(text=f"PHOTO GALLERY ({sel_count}/{n} selected)")

        used_global: set[int] = set()
        dropped_global: set[int] = set()
        if self.last_result is not None and self.last_selection_map:
            for local_i in self.last_result.component:
                if 0 <= local_i < len(self.last_selection_map):
                    used_global.add(self.last_selection_map[local_i])
            for local_i in self.last_result.dropped_indices:
                if 0 <= local_i < len(self.last_selection_map):
                    dropped_global.add(self.last_selection_map[local_i])

        for idx, (card, lbl_cap, lbl_badge, _tip) in enumerate(self.thumb_widgets):
            short = _short_stem(self.image_paths[idx], 9)
            lbl_cap.config(text=f"#{idx + 1} {short}")
            if idx not in self.selected_indices:
                card.config(bg=BORDER)
                lbl_cap.config(bg=BG_INPUT, fg=FG_MUTED)
                lbl_badge.config(text="OFF", bg=BORDER_STRONG, fg=FG_SECONDARY)
            elif idx in dropped_global:
                card.config(bg=ACCENT_RED)
                lbl_cap.config(bg="#2b171b", fg="#fca5a5")
                lbl_badge.config(text="DROP", bg=ACCENT_RED, fg="#ffffff")
            elif idx in used_global:
                card.config(bg=ACCENT_TEAL)
                lbl_cap.config(bg=BG_CARD, fg=FG_PRIMARY)
                lbl_badge.config(text="USED", bg=ACCENT_TEAL, fg="#07221f")
            else:
                card.config(bg=ACCENT_INDIGO)
                lbl_cap.config(bg=BG_CARD, fg=FG_PRIMARY)
                lbl_badge.config(text="ON", bg=ACCENT_INDIGO, fg="#ffffff")

    def trigger_open_folder(self) -> None:
        if self.is_busy:
            return
        init_dir = (
            str(self.current_folder)
            if self.current_folder and self.current_folder.exists()
            else str(Path.cwd())
        )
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
            self._set_status(f"Failed to load folder: {err_msg}", ACCENT_RED)
            if not self._closing:
                messagebox.showerror(
                    "Open Folder Failed",
                    f"Could not load images from:\n{chosen}\n\n{err_msg}",
                )
            return

        self._hide_empty_cta()
        self._rebuild_gallery_thumbnails()
        self._refresh_gallery_ui()
        self._update_metrics_panel(None)
        self.reset_zoom()
        self.lbl_image.config(image="", text="Stitching newly loaded folder...", fg=FG_SECONDARY)
        self.update_ui_state(preserve_status=True)
        self.trigger_stitch()

    # ------------------------------------------------------------------
    # Parameter & State Management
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

    def _geometry_key_from_params(
        self, params: dict[str, Any], work_max_dim: int
    ) -> tuple[Any, ...]:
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

    def _set_status(self, msg: str, color: str = ACCENT_TEAL) -> None:
        self._last_status_msg = msg
        self._last_status_color = color
        self.lbl_status_dot.config(fg=color)
        self.lbl_status.config(text=msg, fg=FG_PRIMARY if color != ACCENT_RED else "#fca5a5")

    def update_ui_state(self, preserve_status: bool = False) -> None:
        params = self._current_params()

        # Dynamic live explanations directly beneath each changeable control
        self.lbl_desc_feature.config(text=FEATURE_INFO.get(params["feature_method"], ""))
        self.lbl_desc_proj.config(text=PROJECTION_INFO.get(params["projection"], ""))
        self.lbl_desc_bnd.config(text=BOUNDARY_INFO.get(params["boundary_mode"], ""))

        blend_desc = BLEND_INFO.get(params["blend_mode"], "")
        if params["blend_mode"] == "feather":
            self.cb_seam.config(state="disabled")
            self.lbl_desc_bs.config(text=f"{blend_desc} (Seam finder disabled for feather.)")
        else:
            self.cb_seam.config(state="readonly")
            seam_desc = SEAM_INFO.get(params["seam_method"], "")
            self.lbl_desc_bs.config(text=f"{blend_desc}  {seam_desc}")

        # Focal slider enabled only in manual mode
        if params["auto_focal"]:
            self.scale_focal.config(state=tk.DISABLED, troughcolor="#11151f")
            self.lbl_focal_val.config(text="Auto", fg=ACCENT_TEAL)
            self.lbl_focal_hint.config(
                text="Self-calibrated from homographies & refined by BA.", fg=FG_MUTED
            )
        else:
            self.scale_focal.config(state=tk.NORMAL, troughcolor=BG_INPUT)
            fm = params["focal_mult"]
            self.lbl_focal_val.config(text=f"{fm:.2f} × W", fg=ACCENT_AMBER)
            self.lbl_focal_hint.config(
                text=f"Manual focal override ({fm:.2f} × median image width).", fg=FG_SECONDARY
            )

        self.chk_wb.config(state=tk.NORMAL if params["gain_comp"] else tk.DISABLED)

        if self.is_busy:
            return

        has_images = len(self.preview_images) >= 2 and len(params["selection"]) >= 2
        self.btn_apply.config(state=tk.NORMAL if has_images else tk.DISABLED)
        self.btn_export.config(state=tk.NORMAL if has_images else tk.DISABLED)

        if not has_images:
            self.btn_apply.set_palette(BORDER, BORDER, FG_MUTED)
            self.btn_apply.config(text="OPEN A FOLDER TO START")
            self.lbl_apply_hint.config(text="Need at least 2 selected overlapping photos.")
            return

        geom_key = self._geometry_key_from_params(params, PREVIEW_WORK_MAX_DIM)
        geom_cached = self.prepared_geom is not None and self.prepared_geom_key == geom_key

        if self.applied_params is not None and params == self.applied_params:
            self.btn_apply.set_palette(ACCENT_TEAL_DARK, ACCENT_TEAL, "#ffffff")
            self.btn_apply.config(text="APPLIED  ✓")
            self.lbl_apply_hint.config(text="Preview matches current settings.")
            if not preserve_status:
                self._set_status(self._last_status_msg, self._last_status_color)
            return

        diff = self._diff_param_labels(self.applied_params, params)
        if geom_cached:
            self.btn_apply.set_palette(ACCENT_INDIGO, ACCENT_INDIGO_HOV, "#ffffff")
            self.btn_apply.config(text="RE-RENDER (INSTANT)")
            self.lbl_apply_hint.config(
                text=f"Changed: {diff}  •  cached geometry reused."
            )
            if not preserve_status:
                self._set_status(
                    f"Render change ({diff}) — press Apply for instant re-render",
                    ACCENT_INDIGO,
                )
        else:
            sel_n = len(params["selection"])
            self.btn_apply.set_palette(ACCENT_AMBER, ACCENT_AMBER_HOV, "#111827")
            self.btn_apply.config(text=f"AUTO-STITCH / APPLY ({sel_n})")
            self.lbl_apply_hint.config(
                text=f"Changed: {diff}  •  rebuilds match graph & BA."
            )
            if not preserve_status and self.applied_params is not None:
                self._set_status(
                    f"Geometry change ({diff}) — press Apply to rebuild",
                    ACCENT_AMBER,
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
            "gain_comp": "Gain",
            "per_channel_wb": "WB",
        }
        changed = [label for key, label in name_map.items() if old.get(key) != new.get(key)]
        return ", ".join(changed) if changed else "settings"

    def _set_busy(self, busy: bool, msg: str, color: str | None = None) -> None:
        self.is_busy = busy
        resolved = color if color is not None else (ACCENT_AMBER if busy else ACCENT_TEAL)
        self._set_status(msg, resolved)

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
            self.btn_apply.set_palette("#2d3548", "#2d3548", FG_SECONDARY)
            self.btn_apply.config(text="PROCESSING...")
            self.progress.start(10)
        else:
            self.progress.stop()
            self.update_ui_state(preserve_status=True)

    # ------------------------------------------------------------------
    # Metrics Panel & Exposure Gain Chart
    # ------------------------------------------------------------------

    def _draw_gains_chart(self, result: StitchResult | None) -> None:
        cv = self.gains_canvas
        cv.delete("all")
        if result is None or not result.gains:
            cv.configure(height=36)
            cv.create_text(
                8, 18, anchor="w", text="No exposure gains computed.",
                fill=FG_MUTED, font=(FONT_FAMILY, 8)
            )
            return

        items = sorted(result.gains.items(), key=lambda kv: kv[0])
        row_h = 20
        pad_top = 4
        height = max(40, pad_top * 2 + row_h * len(items))
        cv.configure(height=height)
        cv.update_idletasks()
        w = max(260, cv.winfo_width() or 320)

        label_w = 54
        val_w = 48
        bar_x0 = label_w + 4
        bar_x1 = w - val_w - 6
        bar_w = max(80, bar_x1 - bar_x0)
        lo_g, hi_g = 0.5, 1.5
        mid_x = bar_x0 + int(bar_w * (1.0 - lo_g) / (hi_g - lo_g))

        # Reference 1.0x tick line
        cv.create_line(mid_x, pad_top, mid_x, height - pad_top, fill=FG_SECONDARY, dash=(2, 2))

        for r, (local_idx, g_val) in enumerate(items):
            y0 = pad_top + r * row_h
            ym = y0 + row_h // 2
            if isinstance(g_val, (list, tuple, np.ndarray)):
                g_num = float(np.mean(g_val))
            else:
                g_num = float(g_val)

            glob_i = (
                self.last_selection_map[local_idx]
                if 0 <= local_idx < len(self.last_selection_map)
                else local_idx
            )
            lbl = f"#{glob_i + 1}"
            cv.create_text(
                6, ym, anchor="w", text=lbl, fill=FG_SECONDARY, font=(MONO_FAMILY, 8, "bold")
            )

            # Background track
            cv.create_rectangle(bar_x0, ym - 4, bar_x1, ym + 4, fill=BG_INPUT, outline="")
            gx = bar_x0 + int(bar_w * np.clip((g_num - lo_g) / (hi_g - lo_g), 0.0, 1.0))
            col = ACCENT_TEAL if abs(g_num - 1.0) <= 0.12 else ACCENT_AMBER
            x_left, x_right = (mid_x, gx) if gx >= mid_x else (gx, mid_x)
            if x_right == x_left:
                x_right += 2
            cv.create_rectangle(x_left, ym - 4, x_right, ym + 4, fill=col, outline="")
            cv.create_text(
                w - 4, ym, anchor="e", text=f"{g_num:.3f}×", fill=FG_PRIMARY, font=(MONO_FAMILY, 8)
            )

    def _update_metrics_panel(self, result: StitchResult | None) -> None:
        if result is None:
            for val_lbl, _sub in self.metric_cards.values():
                val_lbl.config(text="—", fg=FG_PRIMARY)
            self.lbl_badge_360.pack_forget()
            self.lbl_dropped_list.config(text="")
            self._draw_gains_chart(None)
            return

        if result.is_360:
            self.lbl_badge_360.pack(anchor="w", pady=(0, 6))
        else:
            self.lbl_badge_360.pack_forget()

        m = result.metrics or {}
        ph, pw = result.panorama.shape[:2]
        valid_pct = m.get("valid_area_pct")
        self.metric_cards["canvas"][0].config(
            text=f"{pw}×{ph}  ({_fmt_num(valid_pct, 1, '%')})",
            fg=FG_PRIMARY,
        )

        total_s = result.timings_s.get("total", m.get("runtime_s"))
        geom_s = sum(
            result.timings_s.get(k, 0.0)
            for k in ("match_graph", "focal_init", "mst_init", "bundle_adjustment")
        )
        rend_s = max(0.0, float(total_s or 0.0) - geom_s)
        self.metric_cards["runtime"][0].config(
            text=f"{_fmt_num(total_s, 2, 's')} (g:{geom_s:.2f} / r:{rend_s:.2f})",
            fg=ACCENT_TEAL,
        )

        used = len(result.component)
        dropped = len(result.dropped_indices)
        total_sel = used + dropped
        if dropped > 0:
            self.metric_cards["component"][0].config(
                text=f"{used}/{total_sel} used, {dropped} dropped", fg=ACCENT_AMBER
            )
            names = [
                self.image_paths[self.last_selection_map[i]].name
                for i in result.dropped_indices
                if 0 <= i < len(self.last_selection_map)
            ]
            self.lbl_dropped_list.config(
                text="Dropped distractors: " + ", ".join(names)
            )
        else:
            self.metric_cards["component"][0].config(
                text=f"{used}/{total_sel} used", fg=ACCENT_TEAL
            )
            self.lbl_dropped_list.config(text="")

        self.metric_cards["focal"][0].config(
            text=f"{result.focal_init:.0f} → {result.focal_final:.0f} px", fg=FG_PRIMARY
        )

        ba = result.ba_stats
        if ba is not None:
            deg = ba.get("after_ray_deg")
            px = ba.get("after_px")
            ba_col = ACCENT_TEAL if (px is not None and float(px) < 4.0) else ACCENT_AMBER
            self.metric_cards["ba_err"][0].config(
                text=f"{_fmt_num(deg, 3, '°')} / {_fmt_num(px, 2, ' px')}", fg=ba_col
            )
        else:
            self.metric_cards["ba_err"][0].config(text="OFF (MST only)", fg=FG_MUTED)

        ov_before = result.overlap_metrics_before
        ov = result.overlap_metrics_after or m.get("overlaps")
        if ov and ov.get("n_pairs", 0) > 0:
            psnr = ov.get("mean_psnr")
            ssim = ov.get("mean_ssim")
            de = ov.get("mean_delta_e")
            if ov_before and ov_before.get("n_pairs", 0) > 0 and result.gains:
                self.metric_cards["overlap_psnr"][0].config(
                    text=f"{_fmt_num(ov_before.get('mean_psnr'), 1)} → {_fmt_num(psnr, 2, ' dB')}",
                    fg=ACCENT_BLUE,
                )
                self.metric_cards["overlap_de"][0].config(
                    text=f"{_fmt_num(ov_before.get('mean_delta_e'), 2)} → {_fmt_num(de, 2)}",
                    fg=ACCENT_TEAL if (de is not None and de < 6.0) else ACCENT_AMBER,
                )
            else:
                self.metric_cards["overlap_psnr"][0].config(
                    text=_fmt_num(psnr, 2, " dB"), fg=ACCENT_BLUE
                )
                self.metric_cards["overlap_de"][0].config(
                    text=_fmt_num(de, 2),
                    fg=ACCENT_TEAL if (de is not None and de < 6.0) else ACCENT_AMBER,
                )
            self.metric_cards["overlap_ssim"][0].config(
                text=_fmt_num(ssim, 4), fg=ACCENT_BLUE
            )
        else:
            for k in ("overlap_psnr", "overlap_ssim", "overlap_de"):
                self.metric_cards[k][0].config(text="—", fg=FG_MUTED)

        seam = m.get("seam")
        if seam and seam.get("seam_px", 0) > 0:
            sr = seam.get("seam_grad_ratio")
            sr_col = ACCENT_TEAL if (sr is not None and float(sr) < 2.2) else ACCENT_AMBER
            self.metric_cards["seam_ratio"][0].config(
                text=_fmt_num(sr, 3), fg=sr_col
            )
        else:
            self.metric_cards["seam_ratio"][0].config(text="—", fg=FG_MUTED)

        sharp = m.get("sharpness") or {}
        lap = sharp.get("laplacian_var")
        self.metric_cards["sharpness"][0].config(
            text=_fmt_num(lap, 1), fg=FG_PRIMARY if lap is not None else FG_MUTED
        )
        ent = m.get("entropy")
        self.metric_cards["entropy"][0].config(
            text=_fmt_num(ent, 3, " bits"), fg=FG_PRIMARY if ent is not None else FG_MUTED
        )

        self._draw_gains_chart(result)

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
        self._hide_empty_cta()
        vw = max(200, self.viewport.winfo_width() - 24)
        vh = max(200, self.viewport.winfo_height() - 24)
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
            text=f"{self.zoom_factor:.1f}×  •  {iw} × {ih} px  •  Scroll: Zoom  •  Drag: Pan  •  Double-click: Fit"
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
            self._set_status("Select at least 2 photos to stitch.", ACCENT_RED)
            return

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
            self._set_busy(
                True,
                f"Re-rendering {params['projection']} ({params['blend_mode']}, {params['boundary_mode']})...",
                ACCENT_INDIGO,
            )
        else:
            self._set_busy(
                True,
                f"Matching & aligning {len(sel)} photos ({params['feature_method'].upper()}, "
                f"BA={'ON' if params['use_ba'] else 'OFF'})...",
                ACCENT_AMBER,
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
                    self.last_selection_map = sel
                    self.current_bgr = result.panorama
                    self.applied_params = params
                    self.last_error = None
                    self._update_metrics_panel(result)
                    self._refresh_gallery_ui()
                    self._refresh_viewport()

                    mode_tag = "Re-rendered" if reused else "Stitched"
                    ph, pw = result.panorama.shape[:2]
                    drop_note = (
                        f", {len(result.dropped_indices)} dropped"
                        if result.dropped_indices
                        else ""
                    )
                    tag_360 = " [360°]" if result.is_360 else ""
                    self._set_busy(
                        False,
                        f"{mode_tag} {len(result.component)}/{len(sel)}{drop_note}"
                        f"{tag_360} in {elapsed_ms:.0f} ms  ({pw}×{ph})",
                        ACCENT_TEAL,
                    )

                self._schedule_ui(on_done)
            except Exception as e:
                err_msg = str(e)

                def on_err(msg=err_msg):
                    self.last_error = msg
                    self.lbl_image.config(
                        image="", text=f"Stitch failed:\n{msg}", fg=ACCENT_RED
                    )
                    self._set_busy(False, f"Error: {msg}", ACCENT_RED)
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
            self._set_status("Select at least 2 photos to export.", ACCENT_RED)
            return

        default_out_dir = Path("data/output")
        default_out_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"pano_{len(sel)}imgs_{params['projection']}_{params['boundary_mode']}.jpg"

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

        self._set_busy(
            True,
            f"Exporting HD ({len(sel)} photos) → {out_path.name}...",
            ACCENT_BLUE,
        )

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
                        ACCENT_TEAL,
                    )

                self._schedule_ui(on_done)
            except Exception as e:
                err_msg = str(e)

                def on_err(msg=err_msg):
                    self.last_error = msg
                    self._set_busy(False, f"Export failed: {msg}", ACCENT_RED)
                    if not self._closing:
                        messagebox.showerror("HD Export Failed", msg)

                self._schedule_ui(on_err)

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    app = PanoramaStudioApp(root)
    root.mainloop()
