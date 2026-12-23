"""Unified v1.4 strictly classical panorama stitching pipeline.

Orchestrates the full Brown & Lowe (2007) multi-image stitching workflow with
zero ML/AI and zero ``cv2.Stitcher`` / ``cv2.findHomography`` / ``cv2.detail.*``:

1. Match graph & distractor rejection (``src.graph``)
2. Self-calibration & MST rotation initialization (``src.graph``)
3. Sparse global rotational bundle adjustment & wave correction
   (``src.bundle_adjustment``)
4. Sparse ROI-local inverse projection warping (``src.bundle_adjustment``)
5. Global gain compensation, optimal seam finding & N-way blending
   (``src.blending``)
6. Boundary handling: none / crop / max_rect / straighten / inpaint
   (``src.rectangling``, ``src.utils``)
7. Classical objective quality metrics (``src.metrics``)

Designed to be shared cleanly by both ``main.py`` (CLI) and ``interactive.py``
(GUI): call :func:`prepare_geometry` once, then call
:func:`render_from_geometry` repeatedly as projection/seam/blend/gain/boundary
settings change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from src.blending import (
    apply_gains,
    compute_global_gains,
    compute_seam_masks,
    feather_blend_layers,
    multiband_blend_layers,
)
from src.bundle_adjustment import (
    SUPPORTED_PROJECTIONS,
    SparseLayer,
    bundle_adjust_rotations,
    warp_component_sparse,
    wave_correct_rotations,
)
from src.graph import (
    FeatureEntry,
    MatchEdge,
    build_match_graph,
    estimate_focal_from_homographies,
    find_connected_components,
    initialize_rotations_from_mst,
)
from src.metrics import (
    evaluate_overlaps,
    evaluate_panorama,
    evaluate_seam_discontinuity,
)
from src.rectangling import (
    crop_largest_rectangle,
    inpaint_small_borders,
    rectify_panorama_edges,
)
from src.utils import crop_to_mask, load_images

SUPPORTED_FEATURE_METHODS = ("sift", "orb")
SUPPORTED_SEAM_METHODS = ("dp", "voronoi")
SUPPORTED_BLEND_MODES = ("multiband", "feather")
SUPPORTED_BOUNDARY_MODES = ("none", "crop", "max_rect", "straighten", "inpaint")
SUPPORTED_WAVE_MODES = ("horiz", "vert", "auto", "none")

GraphData = tuple[list[MatchEdge], list[FeatureEntry], dict[str, Any]]


@dataclass
class StitchConfig:
    """Configuration for the unified v1.4 classical stitching pipeline."""

    # Feature matching & graph construction
    feature_method: str = "sift"
    max_features: int = 3000
    ratio_thresh: float = 0.75
    ransac_thresh: float = 4.0
    min_inliers: int = 10
    conf_thresh: float = 1.0
    top_k: int | None = None
    work_max_dim: int | None = 1200

    # Camera geometry & projection
    projection: str = "cylindrical"
    focal_override: float | None = None
    use_bundle_adjustment: bool = True
    refine_focal: bool = True
    ba_max_nfev: int = 80
    wave_correct: bool = True
    wave_mode: str = "horiz"
    max_canvas_dim: int | None = 6000

    # Photometry, seam cutting & blending
    gain_compensation: bool = True
    gain_per_channel: bool = False
    gain_linearize: bool = True
    seam_method: str = "dp"
    seam_scale: float = 0.5
    grad_weight: float = 1.0
    blend_mode: str = "multiband"
    multiband_levels: int = 6

    # Post-processing & evaluation
    boundary_mode: str = "crop"
    max_stretch: float = 1.22
    compute_metrics: bool = True
    stitch_all_components: bool = False


@dataclass
class PreparedGeometry:
    """Reusable geometric state produced by :func:`prepare_geometry`."""

    component: list[int]
    dropped_indices: list[int]
    components: list[list[int]]
    edges: list[MatchEdge]
    mst_edges: list[MatchEdge]
    root: int
    init_rotations: dict[int, np.ndarray]
    ba_rotations: dict[int, np.ndarray]
    rotations: dict[int, np.ndarray]
    focal_init: float
    focal_final: float
    ba_stats: dict[str, Any] | None
    feature_cache: list[FeatureEntry]
    graph_info: dict[str, Any]
    timings_s: dict[str, float] = field(default_factory=dict)
    wave_correct: bool = True
    wave_mode: str = "horiz"


@dataclass
class StitchResult:
    """Output bundle produced by :func:`render_from_geometry` / :func:`stitch_images`."""

    panorama: np.ndarray
    mask: np.ndarray
    component: list[int]
    dropped_indices: list[int]
    components: list[list[int]]
    focal_init: float
    focal_final: float
    is_360: bool
    ba_stats: dict[str, Any] | None
    gains: dict[int, float | np.ndarray] | None
    gain_info: dict[str, Any] | None
    overlap_metrics_before: dict[str, Any] | None
    overlap_metrics_after: dict[str, Any] | None
    metrics: dict[str, Any] | None
    timings_s: dict[str, float]
    canvas_size: tuple[int, int]
    meta: dict[str, Any]


def _validate_config(config: StitchConfig) -> None:
    """Validate string enum fields in ``StitchConfig``."""
    if config.feature_method.lower() not in SUPPORTED_FEATURE_METHODS:
        raise ValueError(
            f"Unsupported feature_method={config.feature_method!r}; "
            f"expected one of {SUPPORTED_FEATURE_METHODS}."
        )
    if config.projection.lower() not in SUPPORTED_PROJECTIONS:
        raise ValueError(
            f"Unsupported projection={config.projection!r}; "
            f"expected one of {SUPPORTED_PROJECTIONS}."
        )
    if config.seam_method.lower() not in SUPPORTED_SEAM_METHODS:
        raise ValueError(
            f"Unsupported seam_method={config.seam_method!r}; "
            f"expected one of {SUPPORTED_SEAM_METHODS}."
        )
    if config.blend_mode.lower() not in SUPPORTED_BLEND_MODES:
        raise ValueError(
            f"Unsupported blend_mode={config.blend_mode!r}; "
            f"expected one of {SUPPORTED_BLEND_MODES}."
        )
    if config.boundary_mode.lower() not in SUPPORTED_BOUNDARY_MODES:
        raise ValueError(
            f"Unsupported boundary_mode={config.boundary_mode!r}; "
            f"expected one of {SUPPORTED_BOUNDARY_MODES}."
        )
    if config.wave_mode.lower() not in SUPPORTED_WAVE_MODES:
        raise ValueError(
            f"Unsupported wave_mode={config.wave_mode!r}; "
            f"expected one of {SUPPORTED_WAVE_MODES}."
        )


def _apply_wave_correction(
    rotations: dict[int, np.ndarray],
    enabled: bool,
    mode: str,
) -> dict[int, np.ndarray]:
    """Return wave-corrected rotations or a deep copy when disabled."""
    if not enabled or mode.lower() == "none":
        return {int(k): np.array(r, dtype=np.float64, copy=True) for k, r in rotations.items()}
    return wave_correct_rotations(rotations, mode=mode.lower())


def prepare_geometry(
    images: Sequence[np.ndarray],
    config: StitchConfig | None = None,
    graph_data: GraphData | None = None,
    component: Sequence[int] | None = None,
) -> PreparedGeometry:
    """Estimate match graph, focal length, MST rotations, BA refinement, and horizon leveling.

    Pass ``graph_data`` from a previous run (or :func:`build_match_graph`) to
    reuse extracted features and verified edges without recomputing them.
    """
    cfg = config if config is not None else StitchConfig()
    _validate_config(cfg)

    num_images = len(images)
    if num_images < 2:
        raise ValueError(f"Expected at least 2 images to stitch, got {num_images}.")

    timings: dict[str, float] = {}
    shapes = [img.shape[:2] if (img is not None and img.size > 0) else (0, 0) for img in images]

    # 1. Match graph (or reuse cached graph_data)
    if graph_data is not None:
        edges, feature_cache, graph_info = graph_data
        timings["match_graph"] = 0.0
    else:
        t0 = time.perf_counter()
        edges, feature_cache, graph_info = build_match_graph(
            images,
            method=cfg.feature_method.lower(),
            max_features=int(cfg.max_features),
            ratio_thresh=float(cfg.ratio_thresh),
            ransac_thresh=float(cfg.ransac_thresh),
            min_inliers=int(cfg.min_inliers),
            conf_thresh=float(cfg.conf_thresh),
            top_k=cfg.top_k,
            work_max_dim=cfg.work_max_dim,
        )
        timings["match_graph"] = time.perf_counter() - t0

    # 2. Connected components & target component selection
    components = find_connected_components(num_images, edges)
    if component is not None:
        comp = sorted(set(int(idx) for idx in component))
        if len(comp) < 2:
            raise ValueError(
                f"Specified component {comp} has fewer than 2 images."
            )
    else:
        if not components or len(components[0]) < 2:
            raise ValueError(
                "No overlapping image pairs found (largest connected component has "
                "fewer than 2 images)."
            )
        comp = list(components[0])

    comp_set = set(comp)
    dropped_indices = [idx for idx in range(num_images) if idx not in comp_set]
    comp_edges = [e for e in edges if e.i in comp_set and e.j in comp_set]

    # 3. Initial focal length (manual override or closed-form self-calibration)
    t0 = time.perf_counter()
    if cfg.focal_override is not None:
        focal_init = float(cfg.focal_override)
        if not np.isfinite(focal_init) or focal_init <= 0.0:
            raise ValueError(
                f"focal_override must be positive and finite, got {cfg.focal_override!r}."
            )
    else:
        focal_init = estimate_focal_from_homographies(comp_edges, shapes)
    timings["focal_init"] = time.perf_counter() - t0

    # 4. MST rotation initialization
    t0 = time.perf_counter()
    root, init_rotations, mst_edges = initialize_rotations_from_mst(
        comp,
        comp_edges,
        focal=focal_init,
        shapes=shapes,
    )
    timings["mst_init"] = time.perf_counter() - t0

    # 5. Global rotational bundle adjustment
    if cfg.use_bundle_adjustment:
        t0 = time.perf_counter()
        ba_rotations, focal_final, ba_stats = bundle_adjust_rotations(
            component=comp,
            edges=comp_edges,
            shapes=shapes,
            init_rotations=init_rotations,
            init_focal=focal_init,
            root=root,
            refine_focal=bool(cfg.refine_focal),
            max_nfev=int(cfg.ba_max_nfev),
        )
        timings["bundle_adjustment"] = time.perf_counter() - t0
    else:
        ba_rotations = {int(k): np.array(r, dtype=np.float64, copy=True) for k, r in init_rotations.items()}
        focal_final = float(focal_init)
        ba_stats = None
        timings["bundle_adjustment"] = 0.0

    # 6. Horizon leveling (Brown & Lowe 2007 wave correction)
    wave_mode = cfg.wave_mode.lower()
    t0 = time.perf_counter()
    rotations = _apply_wave_correction(ba_rotations, bool(cfg.wave_correct), wave_mode)
    timings["wave_correction"] = time.perf_counter() - t0

    return PreparedGeometry(
        component=comp,
        dropped_indices=dropped_indices,
        components=components,
        edges=edges,
        mst_edges=mst_edges,
        root=root,
        init_rotations=init_rotations,
        ba_rotations=ba_rotations,
        rotations=rotations,
        focal_init=float(focal_init),
        focal_final=float(focal_final),
        ba_stats=ba_stats,
        feature_cache=feature_cache,
        graph_info=graph_info,
        timings_s=timings,
        wave_correct=bool(cfg.wave_correct),
        wave_mode=wave_mode,
    )


def _apply_boundary_mode(
    canvas: np.ndarray,
    mask: np.ndarray,
    boundary_mode: str,
    max_stretch: float,
    is_360: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the selected panorama boundary treatment."""
    mode = boundary_mode.lower()
    info: dict[str, Any] = {"boundary_mode": mode}

    if mode == "none":
        return canvas.copy(), mask.copy(), info

    if mode == "crop":
        cropped_img, cropped_mask = crop_to_mask(canvas, mask)
        return cropped_img.copy(), cropped_mask.copy(), info

    if mode == "max_rect":
        cropped_img, cropped_mask, rect = crop_largest_rectangle(canvas, mask)
        info["crop_rect"] = rect
        return cropped_img, cropped_mask, info

    if mode == "straighten":
        rect_img, rect_mask = rectify_panorama_edges(
            canvas,
            max_stretch=float(max_stretch),
            mask=mask,
            is_360=is_360,
            return_mask=True,
        )
        return rect_img, rect_mask, info

    if mode == "inpaint":
        cropped_img, cropped_mask = crop_to_mask(canvas, mask)
        cropped_img = cropped_img.copy()
        cropped_mask = cropped_mask.copy()
        total_px = max(1, cropped_mask.size)
        missing_frac = float(np.count_nonzero(cropped_mask == 0)) / float(total_px)
        info["missing_frac_before_inpaint"] = missing_frac
        if 0.0 < missing_frac <= 0.08:
            inpainted = inpaint_small_borders(cropped_img, cropped_mask, max_border_frac=0.08)
            info["inpainted"] = True
            return inpainted, np.full(inpainted.shape[:2], 255, dtype=np.uint8), info
        info["inpainted"] = False
        return cropped_img, cropped_mask, info

    raise ValueError(
        f"Unsupported boundary_mode={boundary_mode!r}; expected one of {SUPPORTED_BOUNDARY_MODES}."
    )


def render_from_geometry(
    images: Sequence[np.ndarray],
    geom: PreparedGeometry,
    config: StitchConfig | None = None,
) -> StitchResult:
    """Warp, gain-compensate, seam-cut, blend, post-process, and evaluate a panorama."""
    cfg = config if config is not None else StitchConfig()
    _validate_config(cfg)

    timings: dict[str, float] = dict(geom.timings_s)
    wave_mode = cfg.wave_mode.lower()

    # Re-apply wave correction only if toggled since prepare_geometry (sub-millisecond).
    if bool(cfg.wave_correct) == geom.wave_correct and wave_mode == geom.wave_mode:
        rotations = geom.rotations
    else:
        t0 = time.perf_counter()
        rotations = _apply_wave_correction(geom.ba_rotations, bool(cfg.wave_correct), wave_mode)
        timings["wave_correction"] = time.perf_counter() - t0

    # 1. Sparse ROI-local inverse projection warping
    projection = cfg.projection.lower()
    t0 = time.perf_counter()
    raw_layers: list[SparseLayer]
    raw_layers, canvas_size, warp_meta = warp_component_sparse(
        images=images,
        component=geom.component,
        rotations=rotations,
        focal=geom.focal_final,
        projection=projection,
        max_canvas_dim=cfg.max_canvas_dim,
    )
    timings["warp"] = time.perf_counter() - t0
    is_360 = bool(warp_meta.get("is_360", False))

    # 2. Optional global gain compensation
    gains: dict[int, float | np.ndarray] | None = None
    gain_info: dict[str, Any] | None = None
    if cfg.gain_compensation:
        t0 = time.perf_counter()
        gains, gain_info = compute_global_gains(
            raw_layers,
            canvas_size=canvas_size,
            linearize=bool(cfg.gain_linearize),
            per_channel=bool(cfg.gain_per_channel),
        )
        active_layers = apply_gains(raw_layers, gains, linearize=bool(cfg.gain_linearize))
        timings["gain_compensation"] = time.perf_counter() - t0
    else:
        active_layers = raw_layers
        timings["gain_compensation"] = 0.0

    # 3. Blending (N-way multiband or feather)
    blend_mode = cfg.blend_mode.lower()
    seam_method = cfg.seam_method.lower()
    t0 = time.perf_counter()
    if blend_mode == "multiband":
        blended_canvas, blended_mask = multiband_blend_layers(
            active_layers,
            canvas_size=canvas_size,
            levels=int(cfg.multiband_levels),
            seam_method=seam_method,
            is_360=is_360,
            seam_scale=float(cfg.seam_scale),
            grad_weight=float(cfg.grad_weight),
        )
    else:
        blended_canvas, blended_mask = feather_blend_layers(
            active_layers,
            canvas_size=canvas_size,
            is_360=is_360,
        )
    timings["blend"] = time.perf_counter() - t0

    # 4. Boundary handling (crop / max_rect / straighten / inpaint / none)
    t0 = time.perf_counter()
    final_pano, final_mask, boundary_info = _apply_boundary_mode(
        blended_canvas,
        blended_mask,
        boundary_mode=cfg.boundary_mode,
        max_stretch=float(cfg.max_stretch),
        is_360=is_360,
    )
    timings["boundary"] = time.perf_counter() - t0

    # 5. Classical quality evaluation (optional)
    overlap_before: dict[str, Any] | None = None
    overlap_after: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None

    if cfg.compute_metrics:
        t0 = time.perf_counter()
        overlap_before = evaluate_overlaps(raw_layers)
        if cfg.gain_compensation:
            overlap_after = evaluate_overlaps(active_layers)
        else:
            overlap_after = overlap_before

        # multiband_blend_layers computes seam masks internally; only run
        # compute_seam_masks here when metrics are requested (fast Voronoi for feather).
        eval_seam_method = seam_method if blend_mode == "multiband" else "voronoi"
        seam_masks = compute_seam_masks(
            active_layers,
            canvas_size=canvas_size,
            method=eval_seam_method,
            grad_weight=float(cfg.grad_weight),
            seam_scale=float(cfg.seam_scale),
            is_360=is_360,
        )
        seam_metrics = evaluate_seam_discontinuity(active_layers, seam_masks, blended_canvas)
        timings["metrics"] = time.perf_counter() - t0

        total_runtime_s = float(sum(timings.values()))
        metrics = evaluate_panorama(
            canvas=final_pano,
            mask=final_mask,
            ba_stats=geom.ba_stats,
            runtime_s=total_runtime_s,
        )
        metrics["overlaps"] = overlap_after
        metrics["seam"] = seam_metrics
    else:
        timings["metrics"] = 0.0
        total_runtime_s = float(sum(timings.values()))

    timings["total"] = total_runtime_s

    meta: dict[str, Any] = {
        "projection": projection,
        "blend_mode": blend_mode,
        "seam_method": seam_method,
        "boundary": boundary_info,
        "warp": warp_meta,
        "root": geom.root,
        "num_layers": len(active_layers),
        "num_edges_total": len(geom.edges),
        "num_mst_edges": len(geom.mst_edges),
        "graph_info": geom.graph_info,
        "wave_correct": bool(cfg.wave_correct),
        "wave_mode": wave_mode,
        "gain_compensation": bool(cfg.gain_compensation),
        "focal_override": cfg.focal_override,
    }

    return StitchResult(
        panorama=final_pano,
        mask=final_mask,
        component=list(geom.component),
        dropped_indices=list(geom.dropped_indices),
        components=[list(c) for c in geom.components],
        focal_init=float(geom.focal_init),
        focal_final=float(geom.focal_final),
        is_360=is_360,
        ba_stats=geom.ba_stats,
        gains=gains,
        gain_info=gain_info,
        overlap_metrics_before=overlap_before,
        overlap_metrics_after=overlap_after,
        metrics=metrics,
        timings_s=timings,
        canvas_size=(int(canvas_size[0]), int(canvas_size[1])),
        meta=meta,
    )


def stitch_images(
    images: Sequence[np.ndarray],
    config: StitchConfig | None = None,
) -> StitchResult:
    """Stitch the largest connected panorama component from an unordered list of images."""
    cfg = config if config is not None else StitchConfig()
    geom = prepare_geometry(images, config=cfg)
    return render_from_geometry(images, geom, config=cfg)


def stitch_directory(
    input_dir: str | Path,
    config: StitchConfig | None = None,
) -> tuple[StitchResult, list[Path]]:
    """Load images from ``input_dir`` and stitch the largest panorama component."""
    images, paths = load_images(input_dir, return_paths=True)
    result = stitch_images(images, config=config)
    return result, paths


def stitch_all_panoramas(
    images: Sequence[np.ndarray],
    config: StitchConfig | None = None,
) -> list[StitchResult]:
    """Build the match graph once and stitch every connected component with >= 2 images."""
    cfg = config if config is not None else StitchConfig()
    _validate_config(cfg)

    if len(images) < 2:
        return []

    t0 = time.perf_counter()
    graph_data = build_match_graph(
        images,
        method=cfg.feature_method.lower(),
        max_features=int(cfg.max_features),
        ratio_thresh=float(cfg.ratio_thresh),
        ransac_thresh=float(cfg.ransac_thresh),
        min_inliers=int(cfg.min_inliers),
        conf_thresh=float(cfg.conf_thresh),
        top_k=cfg.top_k,
        work_max_dim=cfg.work_max_dim,
    )
    graph_time = time.perf_counter() - t0
    edges, _, _ = graph_data
    components = find_connected_components(len(images), edges)

    results: list[StitchResult] = []
    for comp in components:
        if len(comp) < 2:
            continue
        geom = prepare_geometry(images, config=cfg, graph_data=graph_data, component=comp)
        if not results:
            geom.timings_s["match_graph"] = graph_time
        result = render_from_geometry(images, geom, config=cfg)
        results.append(result)

    return results
