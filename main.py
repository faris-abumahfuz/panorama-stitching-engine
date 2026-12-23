"""CLI entry point for the v1.4 strictly classical panorama stitching pipeline.

Wraps ``src.pipeline`` (zero ML/AI, zero ``cv2.Stitcher`` / ``cv2.findHomography``)
while preserving backward-compatible module re-exports and CLI flags.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np

from src.metrics import format_metrics_report
from src.pipeline import (
    SUPPORTED_BOUNDARY_MODES,
    SUPPORTED_FEATURE_METHODS,
    SUPPORTED_SEAM_METHODS,
    StitchConfig,
    StitchResult,
    prepare_geometry,
    render_from_geometry,
    stitch_all_panoramas,
    stitch_images,
)
from src.bundle_adjustment import SUPPORTED_PROJECTIONS
from src.utils import load_images

__all__ = [
    "load_images",
    "stitch_sequence",
    "build_parser",
    "main",
]


def _normalize_blend_mode(blend_mode: str) -> str:
    """Map legacy blend mode alias ``alpha`` to ``feather``."""
    mode = blend_mode.lower()
    return "feather" if mode == "alpha" else mode


def stitch_sequence(
    images: Sequence[np.ndarray],
    blend_mode: str = "multiband",
    use_cylindrical: bool = True,
) -> np.ndarray:
    """Backward-compatible wrapper delegating to :func:`src.pipeline.stitch_images`."""
    cfg = StitchConfig(
        blend_mode=_normalize_blend_mode(blend_mode),
        projection="cylindrical" if use_cylindrical else "planar",
        compute_metrics=False,
    )
    result = stitch_images(images, config=cfg)
    return result.panorama


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert dicts (including tuple keys), NumPy types, and paths to JSON-safe values."""
    if isinstance(obj, dict):
        safe_dict: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, tuple):
                key = ",".join(str(x) for x in k)
            elif isinstance(k, (str, int, float, bool)) or k is None:
                key = str(k)
            else:
                key = str(k)
            safe_dict[key] = _to_json_safe(v)
        return safe_dict
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if np.isnan(val) else val
    return obj


def _write_image(path: Path, image: np.ndarray) -> None:
    """Create parent directory and write image, raising on ``cv2.imwrite`` failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed to save image to '{path}'.")


def _write_json(path: Path, payload: Any) -> None:
    """Create parent directory and write JSON payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_json_safe(payload), fh, indent=2)


def _fmt_float(value: Any, precision: int = 3) -> str:
    if value is None:
        return "n/a"
    val = float(value)
    if np.isinf(val):
        return "inf" if val > 0 else "-inf"
    if np.isnan(val):
        return "nan"
    return f"{val:.{precision}f}"


def _dropped_filenames(dropped_indices: Sequence[int], paths: Sequence[Path]) -> list[str]:
    return [paths[i].name for i in dropped_indices if 0 <= i < len(paths)]


def _component_filenames(indices: Sequence[int], paths: Sequence[Path]) -> list[str]:
    return [paths[i].name for i in indices if 0 <= i < len(paths)]


def _result_to_dict(result: StitchResult, paths: Sequence[Path], label: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "component": list(result.component),
        "component_files": _component_filenames(result.component, paths),
        "dropped_indices": list(result.dropped_indices),
        "dropped_files": _dropped_filenames(result.dropped_indices, paths),
        "focal_init": result.focal_init,
        "focal_final": result.focal_final,
        "is_360": result.is_360,
        "canvas_size": list(result.canvas_size),
        "output_size": [int(result.panorama.shape[1]), int(result.panorama.shape[0])],
        "gains": (
            {str(k): v for k, v in result.gains.items()}
            if result.gains is not None
            else None
        ),
        "gain_info": result.gain_info,
        "overlap_metrics_before": result.overlap_metrics_before,
        "overlap_metrics_after": result.overlap_metrics_after,
        "metrics": result.metrics,
        "timings_s": result.timings_s,
        "meta": {
            "projection": result.meta.get("projection"),
            "blend_mode": result.meta.get("blend_mode"),
            "seam_method": result.meta.get("seam_method"),
            "boundary": result.meta.get("boundary"),
            "wave_correct": result.meta.get("wave_correct"),
            "gain_compensation": result.meta.get("gain_compensation"),
            "focal_override": result.meta.get("focal_override"),
            "num_layers": result.meta.get("num_layers"),
            "num_edges_total": result.meta.get("num_edges_total"),
            "num_mst_edges": result.meta.get("num_mst_edges"),
        },
    }
    if label is not None:
        payload["variant"] = label
    return payload


def _print_eval_details(result: StitchResult, paths: Sequence[Path], title: str | None = None) -> None:
    if title:
        print(f"\n=== {title} ===")
    if result.metrics is not None:
        print(format_metrics_report(result.metrics))

    before = result.overlap_metrics_before
    after = result.overlap_metrics_after
    print("[Overlap Consistency: Before vs After Gain Compensation]")
    if before and after and before.get("n_pairs", 0) > 0:
        n_pairs = before["n_pairs"]
        if result.meta.get("gain_compensation", False):
            print(
                f"  Pairs: {n_pairs} | "
                f"RMSE: {_fmt_float(before['mean_rmse'], 3)} -> {_fmt_float(after['mean_rmse'], 3)} | "
                f"PSNR: {_fmt_float(before['mean_psnr'], 2)} -> {_fmt_float(after['mean_psnr'], 2)} dB | "
                f"SSIM: {_fmt_float(before['mean_ssim'], 4)} -> {_fmt_float(after['mean_ssim'], 4)} | "
                f"dE76: {_fmt_float(before['mean_delta_e'], 3)} -> {_fmt_float(after['mean_delta_e'], 3)}"
            )
        else:
            print(
                f"  Pairs: {n_pairs} (gain comp disabled) | "
                f"RMSE: {_fmt_float(before['mean_rmse'], 3)} | "
                f"PSNR: {_fmt_float(before['mean_psnr'], 2)} dB | "
                f"SSIM: {_fmt_float(before['mean_ssim'], 4)} | "
                f"dE76: {_fmt_float(before['mean_delta_e'], 3)}"
            )
    else:
        print("  No overlapping pairs evaluated.")

    if result.gains:
        gain_parts = []
        for idx in sorted(result.gains):
            name = paths[idx].name if 0 <= idx < len(paths) else f"#{idx}"
            val = result.gains[idx]
            if isinstance(val, np.ndarray) or isinstance(val, (list, tuple)):
                arr = np.asarray(val, dtype=np.float64).ravel()
                gain_parts.append(f"{name}=[{','.join(f'{x:.3f}' for x in arr)}]")
            else:
                gain_parts.append(f"{name}={float(val):.3f}")
        print(f"  Gains: {', '.join(gain_parts)}")

    dropped = _dropped_filenames(result.dropped_indices, paths)
    print(f"[Isolated / Dropped Distractors] ({len(dropped)})")
    if dropped:
        print(f"  {', '.join(dropped)}")
    else:
        print("  None")


def _print_run_summary(result: StitchResult, paths: Sequence[Path], prefix: str = "") -> None:
    total_imgs = len(paths)
    kept_imgs = len(result.component)
    dropped = _dropped_filenames(result.dropped_indices, paths)
    total_s = result.timings_s.get("total", 0.0)
    header = f"{prefix}" if prefix else ""
    print(
        f"{header}Component: {kept_imgs}/{total_imgs} images | "
        f"Focal: {result.focal_init:.1f} -> {result.focal_final:.1f} px | "
        f"360: {'yes' if result.is_360 else 'no'} | "
        f"Canvas: {result.canvas_size[0]}x{result.canvas_size[1]} | "
        f"Time: {total_s:.2f}s"
    )
    if dropped:
        print(f"{header}Dropped distractors ({len(dropped)}): {', '.join(dropped)}")


def _print_comparison_table(rows: Sequence[tuple[str, StitchResult]]) -> None:
    header = (
        f"{'Variant':<22} {'Size':>11} {'Valid%':>7} {'RMSE':>7} "
        f"{'PSNR':>7} {'dE76':>7} {'SeamR':>7} {'LapVar':>9} {'Render(s)':>9}"
    )
    rule = "-" * len(header)
    print("\n" + rule)
    print("Ablation Comparison (shared geometry pass)")
    print(rule)
    print(header)
    print(rule)
    for label, res in rows:
        metrics = res.metrics or {}
        overlaps = res.overlap_metrics_after or metrics.get("overlaps") or {}
        seam = metrics.get("seam") or {}
        sharp = metrics.get("sharpness") or {}
        size_str = f"{res.panorama.shape[1]}x{res.panorama.shape[0]}"
        render_s = sum(
            res.timings_s.get(k, 0.0)
            for k in ("warp", "gain_compensation", "blend", "boundary")
        )
        print(
            f"{label:<22} "
            f"{size_str:>11} "
            f"{_fmt_float(metrics.get('valid_area_pct'), 1):>7} "
            f"{_fmt_float(overlaps.get('mean_rmse'), 2):>7} "
            f"{_fmt_float(overlaps.get('mean_psnr'), 2):>7} "
            f"{_fmt_float(overlaps.get('mean_delta_e'), 2):>7} "
            f"{_fmt_float(seam.get('seam_grad_ratio'), 3):>7} "
            f"{_fmt_float(sharp.get('laplacian_var'), 1):>9} "
            f"{_fmt_float(render_s, 2):>9}"
        )
    print(rule)


def _component_output_path(base_output: Path, index_1based: int) -> Path:
    suffix = base_output.suffix if base_output.suffix else ".jpg"
    return base_output.parent / f"{base_output.stem}_comp{index_1based}{suffix}"


def _build_config(args: argparse.Namespace) -> StitchConfig:
    projection = "planar" if args.no_cylindrical else args.projection
    blend_mode = _normalize_blend_mode(args.blend)
    max_canvas_dim = None if args.max_canvas <= 0 else int(args.max_canvas)
    work_max_dim = None if args.work_dim <= 0 else int(args.work_dim)
    compute_metrics = bool(args.evaluate or args.json is not None or args.compare)

    return StitchConfig(
        feature_method=args.feature,
        max_features=int(args.max_features),
        work_max_dim=work_max_dim,
        projection=projection,
        focal_override=args.focal,
        use_bundle_adjustment=not args.no_ba,
        wave_correct=not args.no_wave,
        max_canvas_dim=max_canvas_dim,
        gain_compensation=not args.no_gain_comp,
        gain_per_channel=bool(args.gain_per_channel),
        seam_method=args.seam,
        blend_mode=blend_mode,
        boundary_mode=args.boundary,
        compute_metrics=compute_metrics,
        stitch_all_components=bool(args.all_components),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v1.4 Classical Panorama Stitching Pipeline (no ML/AI, no cv2.Stitcher)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Legacy-compatible flags
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/raw"),
        help="Input directory containing source images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/panorama.jpg"),
        help="Output panorama image path.",
    )
    parser.add_argument(
        "--blend",
        choices=["multiband", "feather", "alpha"],
        default="multiband",
        help="Blending mode ('alpha' is a legacy alias for 'feather').",
    )
    parser.add_argument(
        "--no-cylindrical",
        action="store_true",
        help="Legacy alias setting --projection planar.",
    )

    # v1.4 geometry, matching, photometry & post-processing flags
    parser.add_argument(
        "--projection",
        choices=list(SUPPORTED_PROJECTIONS),
        default="cylindrical",
        help="Target panorama projection surface.",
    )
    parser.add_argument(
        "--feature",
        choices=list(SUPPORTED_FEATURE_METHODS),
        default="sift",
        help="Local feature detector/descriptor.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=3000,
        help="Maximum keypoints extracted per image.",
    )
    parser.add_argument(
        "--seam",
        choices=list(SUPPORTED_SEAM_METHODS),
        default="dp",
        help="Seam-finding method for multi-band blending.",
    )
    parser.add_argument(
        "--boundary",
        choices=list(SUPPORTED_BOUNDARY_MODES),
        default="crop",
        help="Boundary post-processing mode.",
    )
    parser.add_argument(
        "--no-gain-comp",
        action="store_true",
        help="Disable global exposure gain compensation.",
    )
    parser.add_argument(
        "--gain-per-channel",
        action="store_true",
        help="Enable per-channel BGR white-balance gain compensation.",
    )
    parser.add_argument(
        "--no-ba",
        action="store_true",
        help="Disable global rotational bundle adjustment.",
    )
    parser.add_argument(
        "--no-wave",
        action="store_true",
        help="Disable 3D wave horizon correction.",
    )
    parser.add_argument(
        "--focal",
        type=float,
        default=None,
        help="Optional manual focal length override in pixels.",
    )
    parser.add_argument(
        "--max-canvas",
        type=int,
        default=6000,
        help="Maximum output canvas dimension in pixels (0 = uncapped).",
    )
    parser.add_argument(
        "--work-dim",
        type=int,
        default=1200,
        help="Max image dimension for feature matching (0 = full resolution).",
    )
    parser.add_argument(
        "--all-components",
        action="store_true",
        help="Stitch every connected component with >= 2 images (<stem>_comp1, _comp2, ...).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Print classical quality metrics, overlap before/after gain, and distractors.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write JSON metrics report.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run ablation comparison using one shared prepare_geometry pass.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _build_config(args)

    try:
        images, paths = load_images(args.input_dir, return_paths=True)
        if not images:
            print(f"Error: no images loaded from '{args.input_dir}'.", file=sys.stderr)
            return 1

        if args.compare:
            geom = prepare_geometry(images, config=cfg)
            variants: list[tuple[str, StitchConfig]] = [
                (
                    "feather+voronoi",
                    replace(
                        cfg,
                        blend_mode="feather",
                        seam_method="voronoi",
                        gain_compensation=True,
                        compute_metrics=True,
                    ),
                ),
                (
                    "multiband+voronoi",
                    replace(
                        cfg,
                        blend_mode="multiband",
                        seam_method="voronoi",
                        gain_compensation=True,
                        compute_metrics=True,
                    ),
                ),
                (
                    "multiband+dp",
                    replace(
                        cfg,
                        blend_mode="multiband",
                        seam_method="dp",
                        gain_compensation=True,
                        compute_metrics=True,
                    ),
                ),
                (
                    "multiband+dp+nogain",
                    replace(
                        cfg,
                        blend_mode="multiband",
                        seam_method="dp",
                        gain_compensation=False,
                        compute_metrics=True,
                    ),
                ),
            ]
            rows: list[tuple[str, StitchResult]] = []
            for label, vcfg in variants:
                res = render_from_geometry(images, geom, config=vcfg)
                rows.append((label, res))

            primary_label, primary_res = rows[2]  # multiband+dp
            _write_image(args.output, primary_res.panorama)
            _print_run_summary(primary_res, paths)
            _print_comparison_table(rows)
            geom_total_s = sum(geom.timings_s.values())
            print(
                f"Shared geometry time: {geom_total_s:.2f}s | "
                f"Saved '{primary_label}' ({primary_res.panorama.shape[1]}x{primary_res.panorama.shape[0]}) "
                f"-> {args.output}"
            )
            if args.evaluate:
                _print_eval_details(primary_res, paths, title=f"Detailed Report ({primary_label})")
            if args.json is not None:
                payload = {
                    "mode": "compare",
                    "input_dir": str(args.input_dir),
                    "output": str(args.output),
                    "shared_geometry_timings_s": geom.timings_s,
                    "variants": [
                        _result_to_dict(res, paths, label=label) for label, res in rows
                    ],
                }
                _write_json(args.json, payload)
                print(f"Saved JSON metrics -> {args.json}")
            return 0

        if args.all_components:
            results = stitch_all_panoramas(images, config=cfg)
            if not results:
                print(
                    f"Error: no connected components with >= 2 images found in '{args.input_dir}'.",
                    file=sys.stderr,
                )
                return 1

            saved_paths: list[Path] = []
            for idx, res in enumerate(results, start=1):
                out_path = _component_output_path(args.output, idx)
                _write_image(out_path, res.panorama)
                saved_paths.append(out_path)
                _print_run_summary(res, paths, prefix=f"[Comp {idx}] ")
                print(
                    f"[Comp {idx}] Saved panorama ({res.panorama.shape[1]}x{res.panorama.shape[0]}) "
                    f"-> {out_path}"
                )
                if args.evaluate:
                    _print_eval_details(res, paths, title=f"Component {idx}")

            if args.json is not None:
                payload = {
                    "mode": "all_components",
                    "input_dir": str(args.input_dir),
                    "components": [
                        {
                            **_result_to_dict(res, paths),
                            "output": str(out_path),
                        }
                        for res, out_path in zip(results, saved_paths)
                    ],
                }
                _write_json(args.json, payload)
                print(f"Saved JSON metrics -> {args.json}")
            return 0

        # Default single-component stitch
        result = stitch_images(images, config=cfg)
        _write_image(args.output, result.panorama)
        _print_run_summary(result, paths)
        print(
            f"Saved panorama ({result.panorama.shape[1]}x{result.panorama.shape[0]}) -> {args.output}"
        )
        if args.evaluate:
            _print_eval_details(result, paths)
        if args.json is not None:
            payload = {
                "mode": "single",
                "input_dir": str(args.input_dir),
                "output": str(args.output),
                **_result_to_dict(result, paths),
            }
            _write_json(args.json, payload)
            print(f"Saved JSON metrics -> {args.json}")
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
