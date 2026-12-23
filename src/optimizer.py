import numpy as np

from src.homography import ransac_homography
from src.warping import project_points
from src.utils import compute_canvas_bounds


def level_homographies(shapes: list[tuple[int, int]], homographies: list[np.ndarray]) -> list[np.ndarray]:
    """
    Removes vertical camera pitch/roll drift by aligning the panorama's horizontal
    sweep axis without flipping right-to-left pans upside down or rotating closed loops.
    """
    if len(homographies) < 2 or len(shapes) != len(homographies):
        return homographies

    centers = []
    for shape, H in zip(shapes, homographies):
        h, w = float(shape[0]), float(shape[1])
        c = np.array([w / 2.0, h / 2.0, 1.0], dtype=np.float64)
        p = np.asarray(H, dtype=np.float64) @ c
        if not np.all(np.isfinite(p)) or abs(p[2]) <= 1e-6:
            continue
        xy = p[:2] / p[2]
        if np.all(np.isfinite(xy)):
            centers.append(xy)

    if len(centers) < 2:
        return homographies

    centers_arr = np.asarray(centers, dtype=np.float64)
    dx = float(centers_arr[-1, 0] - centers_arr[0, 0])
    dy = float(centers_arr[-1, 1] - centers_arr[0, 1])

    span = float(np.hypot(dx, dy))
    total_path = float(np.sum(np.linalg.norm(np.diff(centers_arr, axis=0), axis=1)))
    min_span = max(1e-3, 0.15 * total_path)
    if span < min_span or abs(dx) < 1e-5:
        return homographies

    # Sign-normalize so R->L sweeps map into [-pi/2, +pi/2] instead of +/-pi.
    if dx < 0.0:
        dx, dy = -dx, -dy

    angle = -float(np.arctan2(dy, dx))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array(
        [
            [cos_a, -sin_a, 0.0],
            [sin_a, cos_a, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return [R @ H for H in homographies]


def _pair_angular_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    H: np.ndarray,
    inliers: np.ndarray,
    focal: float,
) -> tuple[float, float, float] | None:
    """Computes (mean_err_px, mean_err_deg, inlier_ratio) with chirality guards."""
    inlier_count = int(np.sum(inliers))
    if inlier_count < 4:
        return None

    src_in = src_pts[inliers]
    dst_in = dst_pts[inliers]
    src_h = np.hstack([src_in, np.ones((inlier_count, 1), dtype=np.float64)])
    proj_h = src_h @ H.T
    denom = proj_h[:, 2]
    valid = np.isfinite(denom) & (denom > 1e-6) & np.isfinite(proj_h[:, 0]) & np.isfinite(proj_h[:, 1])
    if int(np.sum(valid)) < 4:
        return None

    proj = proj_h[valid, :2] / denom[valid, None]
    err_px = np.linalg.norm(proj - dst_in[valid], axis=1)
    if not np.all(np.isfinite(err_px)):
        return None

    ang_rad = np.arctan(err_px / max(focal, 1e-6))
    mean_err_px = float(np.mean(err_px))
    mean_err_deg = float(np.degrees(np.mean(ang_rad)))
    inlier_ratio = float(np.mean(inliers))
    return mean_err_px, mean_err_deg, inlier_ratio


def find_optimal_parameters(images: list[np.ndarray], cached_matches: list) -> dict:
    """
    Finds the (Shape, Focal, RANSAC) settings that minimize scale-invariant angular
    reprojection error and maximize SIFT inlier consensus while keeping all frames intact.
    """
    best_cfg = {
        "shape": 1,
        "focal_val": 95,
        "blend": True,
        "ransac": 4.0,
        "error_px": 0.0,
        "error_deg": 0.0,
        "inlier_pct": 0.0,
        "success": False,
    }

    n_imgs = len(images)
    if n_imgs < 2:
        print("[WARN] Auto-fit requires at least 2 images.")
        return best_cfg
    if len(cached_matches) != n_imgs - 1:
        print(
            f"[WARN] Auto-fit match count mismatch: expected {n_imgs - 1} pairs for {n_imgs} images, "
            f"got {len(cached_matches)}."
        )
        return best_cfg

    # Candidates: Planar (0), Cyl Outward (1), Spherical (3), Stereographic (4).
    # Physically invalid Mode 2 (Cyl Inward) is intentionally excluded.
    candidates = [
        (0, 100, 4.0),
        (1, 65, 4.0), (1, 85, 4.0), (1, 105, 4.0), (1, 130, 4.0), (1, 155, 4.0),
        (3, 75, 4.0), (3, 95, 4.0), (3, 120, 4.0), (3, 145, 4.0),
        (4, 75, 4.0), (4, 100, 4.0), (4, 125, 4.0),
    ]

    mid = n_imgs // 2
    img_w = float(images[0].shape[1])
    shapes = [im.shape[:2] for im in images]
    max_canvas_w = max(12000, 3500 * n_imgs)
    max_canvas_h = max(8000, 2500 * n_imgs)

    best_score = -1e12
    failed_count = 0
    bounds_rejected = 0

    pair_order = [(i, i + 1) for i in range(mid - 1, -1, -1)] + [
        (i, i - 1) for i in range(mid + 1, n_imgs)
    ]

    for s_mode, f_val, r_px in candidates:
        focal = (f_val / 100.0) * img_w
        try:
            homographies = [np.eye(3, dtype=np.float64) for _ in range(n_imgs)]
            total_err_px = 0.0
            total_err_deg = 0.0
            total_inlier_ratio = 0.0
            pair_count = 0
            valid_candidate = True

            for match_idx, (src_idx, dst_idx) in enumerate(pair_order):
                raw_src, raw_dst = cached_matches[match_idx]
                if len(raw_src) < 4 or len(raw_dst) < 4 or len(raw_src) != len(raw_dst):
                    valid_candidate = False
                    break

                src_pts = project_points(raw_src, shapes[src_idx], focal, s_mode)
                dst_pts = project_points(raw_dst, shapes[dst_idx], focal, s_mode)
                H, inliers = ransac_homography(src_pts, dst_pts, iterations=250, threshold=r_px)
                metrics = _pair_angular_error(src_pts, dst_pts, H, inliers, focal)
                if metrics is None:
                    valid_candidate = False
                    break

                homographies[src_idx] = homographies[dst_idx] @ H
                err_px, err_deg, inlier_ratio = metrics
                total_err_px += err_px
                total_err_deg += err_deg
                total_inlier_ratio += inlier_ratio
                pair_count += 1

            if not valid_candidate or pair_count != n_imgs - 1:
                failed_count += 1
                continue

            homographies = level_homographies(shapes, homographies)
            _, (cw, ch) = compute_canvas_bounds(shapes, homographies)

            if cw <= 0 or ch <= 0 or cw > max_canvas_w or ch > max_canvas_h:
                bounds_rejected += 1
                continue

            mean_err_px = total_err_px / pair_count
            mean_err_deg = total_err_deg / pair_count
            mean_inliers = total_inlier_ratio / pair_count

            # Scale-invariant angular error scoring (prevents bias toward coordinate-shrinking modes).
            score = (mean_inliers * 100.0) - (mean_err_deg * 200.0)

            if score > best_score:
                best_score = score
                best_cfg = {
                    "shape": s_mode,
                    "focal_val": f_val,
                    "blend": True,
                    "ransac": r_px,
                    "error_px": mean_err_px,
                    "error_deg": mean_err_deg,
                    "inlier_pct": mean_inliers * 100.0,
                    "success": True,
                }
        except Exception:
            failed_count += 1
            continue

    if not best_cfg["success"]:
        print(
            f"[WARN] Auto-fit found no valid candidate "
            f"(failed={failed_count}, bounds_rejected={bounds_rejected}). "
            f"Falling back to Mode 1 (Cyl Outward, f={best_cfg['focal_val']})."
        )

    return best_cfg
