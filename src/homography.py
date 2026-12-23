import math
import random
import numpy as np


def _normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hartley isotropic normalization with closed-form similarity inverse."""
    pts64 = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(pts64, axis=0)
    shifted = pts64 - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))

    if not np.isfinite(mean_dist) or mean_dist < 1e-8:
        scale = 1.0
        inv_scale = 1.0
    else:
        scale = math.sqrt(2.0) / mean_dist
        inv_scale = 1.0 / scale

    cx, cy = float(centroid[0]), float(centroid[1])
    T = np.array(
        [
            [scale, 0.0, -scale * cx],
            [0.0, scale, -scale * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_inv = np.array(
        [
            [inv_scale, 0.0, cx],
            [0.0, inv_scale, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    norm_pts = shifted * scale
    return norm_pts, T, T_inv


def _is_collinear_quad(pts: np.ndarray, sin_tol: float = 1e-3) -> bool:
    """Returns True if any 3 of the 4 points are degenerate or nearly collinear."""
    p = pts
    triples = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for i, j, k in triples:
        v1x, v1y = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
        v2x, v2y = p[k, 0] - p[i, 0], p[k, 1] - p[i, 1]
        d1 = math.hypot(v1x, v1y)
        d2 = math.hypot(v2x, v2y)
        if d1 < 1e-6 or d2 < 1e-6:
            return True
        cross = abs(v1x * v2y - v1y * v2x)
        if cross < sin_tol * d1 * d2:
            return True
    return False


def _is_valid_homography(H: np.ndarray) -> bool:
    """Checks finiteness and non-degeneracy of a candidate 3x3 homography."""
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    frob = float(np.linalg.norm(H))
    if frob < 1e-12:
        return False
    H_unit = H / frob
    det = abs(float(np.linalg.det(H_unit)))
    if det < 1e-12:
        return False
    return True


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Vectorized Normalized Direct Linear Transform (DLT) in float64."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need at least 4 matched point pairs with equal length for DLT.")

    norm_src, T_src, _ = _normalize_points(src)
    norm_dst, _, T_dst_inv = _normalize_points(dst)

    n = len(norm_src)
    x, y = norm_src[:, 0], norm_src[:, 1]
    u, v = norm_dst[:, 0], norm_dst[:, 1]
    zeros = np.zeros(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    A = np.empty((2 * n, 9), dtype=np.float64)
    A[0::2] = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u])
    A[1::2] = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v])

    # For n == 4, A is (8, 9) so full_matrices=True is required to get the 9th nullspace row.
    _, _, Vt = np.linalg.svd(A, full_matrices=(n == 4))
    H_norm = Vt[-1].reshape(3, 3)

    H = T_dst_inv @ H_norm @ T_src
    if abs(H[2, 2]) < 1e-8:
        frob = float(np.linalg.norm(H))
        return H / frob if frob > 1e-12 else H
    return H / H[2, 2]


def _reprojection_errors_sq(
    H: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    src_h: np.ndarray,
    dst_h: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Computes squared forward or symmetric transfer error with chirality guard."""
    proj_fwd = src_h @ H.T
    w_fwd = proj_fwd[:, 2]
    valid_fwd = w_fwd > 1e-8
    safe_w_fwd = np.where(valid_fwd, w_fwd, 1.0)
    dx_f = proj_fwd[:, 0] / safe_w_fwd - dst_pts[:, 0]
    dy_f = proj_fwd[:, 1] / safe_w_fwd - dst_pts[:, 1]
    err_fwd_sq = np.where(valid_fwd, dx_f * dx_f + dy_f * dy_f, np.inf)

    if not symmetric:
        return err_fwd_sq

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return err_fwd_sq

    if not np.all(np.isfinite(H_inv)):
        return err_fwd_sq

    proj_bwd = dst_h @ H_inv.T
    w_bwd = proj_bwd[:, 2]
    valid_bwd = w_bwd > 1e-8
    safe_w_bwd = np.where(valid_bwd, w_bwd, 1.0)
    dx_b = proj_bwd[:, 0] / safe_w_bwd - src_pts[:, 0]
    dy_b = proj_bwd[:, 1] / safe_w_bwd - src_pts[:, 1]
    err_bwd_sq = np.where(valid_bwd, dx_b * dx_b + dy_b * dy_b, np.inf)

    valid_both = valid_fwd & valid_bwd
    return np.where(valid_both, 0.5 * (err_fwd_sq + err_bwd_sq), np.inf)


def reprojection_errors(
    H: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    symmetric: bool = True,
) -> np.ndarray:
    """Computes per-correspondence pixel transfer error (Euclidean norm).

    Invalid chirality points (w <= 1e-8) return np.inf.
    """
    H64 = np.asarray(H, dtype=np.float64)
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    n = len(src)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    ones = np.ones((n, 1), dtype=np.float64)
    src_h = np.hstack([src, ones])
    dst_h = np.hstack([dst, ones])
    err_sq = _reprojection_errors_sq(H64, src, dst, src_h, dst_h, symmetric=symmetric)
    return np.sqrt(err_sq)


def ransac_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    iterations: int = 1000,
    threshold: float = 4.0,
    seed: int = 42,
    symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive RANSAC with degeneracy rejection and symmetric transfer error."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    num_pts = len(src)
    if num_pts < 4 or len(dst) != num_pts:
        raise ValueError("Need at least 4 matched keypoints for homography.")

    best_H: np.ndarray | None = None
    best_inliers = np.zeros(num_pts, dtype=bool)
    max_inliers = 0
    rng = random.Random(seed)
    indices = list(range(num_pts))

    ones = np.ones((num_pts, 1), dtype=np.float64)
    src_h = np.hstack([src, ones])
    dst_h = np.hstack([dst, ones])
    thresh_sq = float(threshold) ** 2

    log_fail = math.log(1.0 - 0.995)
    min_iters = min(50, iterations)
    max_iters = int(iterations)
    it = 0

    while it < max_iters:
        it += 1
        idx = rng.sample(indices, 4)
        s_sub = src[idx]
        d_sub = dst[idx]
        if _is_collinear_quad(s_sub) or _is_collinear_quad(d_sub):
            continue

        H_cand = compute_homography_dlt(s_sub, d_sub)
        if not _is_valid_homography(H_cand):
            continue

        err_sq = _reprojection_errors_sq(H_cand, src, dst, src_h, dst_h, symmetric=symmetric)
        inliers = err_sq < thresh_sq
        count = int(np.sum(inliers))

        if count > max_inliers:
            max_inliers = count
            best_inliers = inliers
            best_H = H_cand

            w = max_inliers / num_pts
            w4 = w ** 4
            if w4 >= 1.0 - 1e-12:
                max_iters = min(max_iters, max(min_iters, it))
            elif w4 > 1e-12:
                needed = math.ceil(log_fail / math.log(1.0 - w4))
                max_iters = min(max_iters, max(min_iters, needed))

    if best_H is None:
        raise ValueError("RANSAC failed to find a valid non-degenerate homography.")

    if int(np.sum(best_inliers)) >= 4:
        refit_H = compute_homography_dlt(src[best_inliers], dst[best_inliers])
        if _is_valid_homography(refit_H):
            refit_err_sq = _reprojection_errors_sq(refit_H, src, dst, src_h, dst_h, symmetric=symmetric)
            refit_inliers = refit_err_sq < thresh_sq
            if int(np.sum(refit_inliers)) >= max(4, int(0.8 * max_inliers)):
                best_H = refit_H
                best_inliers = refit_inliers

    return best_H, best_inliers