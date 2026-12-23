"""Classical Brown & Lowe (2007, IJCV) AutoStitch match graph module.

Strictly classical computer vision (no ML/AI, no ``cv2.Stitcher``,
no ``cv2.findHomography``). Reuses local feature extraction/matching from
``src.features`` and DLT/RANSAC homography estimation from ``src.homography``.

EDGE & CAMERA CONVENTION (read carefully!):
    Every ``MatchEdge(i, j, H, ...)`` represents a directed projective mapping
    from image ``j`` to image ``i``:

        x_i  ~  H @ x_j

    where ``src_pts`` lie in image ``j`` and ``dst_pts`` lie in image ``i``.
    Undirected graph edges returned by ``build_match_graph`` are stored in
    canonical order with ``i < j``.

    For global rotations ``R_k`` in ``SO(3)`` mapping camera-``k`` rays to
    world rays (``X_world = R_k @ x_cam_k``), the projection model is:

        x_k  ~  K_k @ R_k.T @ X_world

    Therefore, for an edge mapping ``j -> i``:

        x_i  ~  K_i @ (R_i.T @ R_j) @ K_j^{-1} @ x_j
        H_ij ~  K_i @ R_ij @ K_j^{-1},   with   R_ij = R_i.T @ R_j

    Propagating rotations across the maximum spanning tree follows:

        R_j = R_i @ R_ij
        R_i = R_j @ R_ij.T
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from src.features import extract_features, match_features
from src.homography import ransac_homography, reprojection_errors

FeatureEntry = tuple[list[cv2.KeyPoint], np.ndarray | None]


@dataclass
class MatchEdge:
    """Verified geometric edge mapping points in image ``j`` to image ``i``.

    Convention: ``x_i ~ H @ x_j`` where ``src_pts`` are inlier coordinates in
    image ``j`` and ``dst_pts`` are the corresponding inlier coordinates in
    image ``i``.
    """

    i: int
    j: int
    H: np.ndarray  # (3, 3) float64, maps image j -> image i (x_i ~ H @ x_j)
    src_pts: np.ndarray  # (M, 2) float64 inlier points in image j
    dst_pts: np.ndarray  # (M, 2) float64 inlier points in image i
    num_matches: int  # putative matches n_f in the projected overlap region
    num_inliers: int  # geometrically verified inliers n_i
    confidence: float  # n_i / (alpha + beta * n_f) per Brown & Lowe (2007)
    error_px: float  # median symmetric reprojection error (px) over inliers


def _build_intrinsics(focal: float, shape: Sequence[int]) -> np.ndarray:
    """Builds a centered pinhole intrinsic matrix K = diag(f, f, 1) + pp."""
    h, w = float(shape[0]), float(shape[1])
    return np.array(
        [
            [focal, 0.0, w / 2.0],
            [0.0, focal, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _center_shift_matrix(shape: Sequence[int], inverse: bool = False) -> np.ndarray:
    """Translation matrix shifting principal point (w/2, h/2) to (0, 0) (or back)."""
    h, w = float(shape[0]), float(shape[1])
    sign = 1.0 if inverse else -1.0
    return np.array(
        [
            [1.0, 0.0, sign * w / 2.0],
            [0.0, 1.0, sign * h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _rescale_keypoints(
    kp: list[cv2.KeyPoint],
    sx: float,
    sy: float,
) -> list[cv2.KeyPoint]:
    """Returns a copy of keypoints scaled from working resolution to full res."""
    size_scale = 0.5 * (sx + sy)
    scaled: list[cv2.KeyPoint] = []
    for k in kp:
        scaled.append(
            cv2.KeyPoint(
                x=float(k.pt[0] * sx),
                y=float(k.pt[1] * sy),
                size=float(k.size * size_scale),
                angle=float(k.angle),
                response=float(k.response),
                octave=int(k.octave),
                class_id=int(k.class_id),
            )
        )
    return scaled


def _extract_feature_cache_with_scale(
    images: Sequence[np.ndarray],
    method: str = "sift",
    max_features: int = 3000,
    work_max_dim: int | None = None,
) -> tuple[list[FeatureEntry], list[float]]:
    """Extracts features once per image, optionally at a bounded working resolution.

    When ``work_max_dim`` is provided, keypoints are extracted on a downscaled
    copy and rescaled back to each image's original pixel coordinates.
    """
    cache: list[FeatureEntry] = []
    scales: list[float] = []

    use_downscale = work_max_dim is not None and work_max_dim > 0
    for img in images:
        if img is None or img.size == 0:
            cache.append(([], None))
            scales.append(1.0)
            continue

        h, w = img.shape[:2]
        max_dim = max(h, w)
        if use_downscale and max_dim > int(work_max_dim):
            target_scale = float(work_max_dim) / float(max_dim)
            work_w = max(1, int(round(w * target_scale)))
            work_h = max(1, int(round(h * target_scale)))
            work_img = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
            kp, des = extract_features(work_img, method=method, max_features=max_features)
            sx = float(w) / float(work_w)
            sy = float(h) / float(work_h)
            kp = _rescale_keypoints(kp, sx, sy)
            cache.append((kp, des))
            scales.append(min(float(work_w) / float(w), float(work_h) / float(h)))
        else:
            kp, des = extract_features(img, method=method, max_features=max_features)
            cache.append((kp, des))
            scales.append(1.0)

    return cache, scales


def build_feature_cache(
    images: Sequence[np.ndarray],
    method: str = "sift",
    max_features: int = 3000,
) -> list[FeatureEntry]:
    """Extracts ``(keypoints, descriptors)`` once per image."""
    cache, _ = _extract_feature_cache_with_scale(
        images,
        method=method,
        max_features=max_features,
        work_max_dim=None,
    )
    return cache


def _count_overlap_matches(
    H: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    shape_i: Sequence[int],
    shape_j: Sequence[int],
) -> int:
    """Counts putative matches whose endpoints project mutually into both images.

    ``H`` maps ``src_pts`` (image ``j``) -> image ``i``.
    """
    n = len(src_pts)
    if n == 0:
        return 0

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return 0

    if not np.all(np.isfinite(H_inv)):
        return 0

    h_i, w_i = float(shape_i[0]), float(shape_i[1])
    h_j, w_j = float(shape_j[0]), float(shape_j[1])

    ones = np.ones((n, 1), dtype=np.float64)
    src_h = np.hstack([np.asarray(src_pts, dtype=np.float64), ones])
    dst_h = np.hstack([np.asarray(dst_pts, dtype=np.float64), ones])

    proj_i = src_h @ H.T
    wi = proj_i[:, 2]
    valid_i = wi > 1e-8
    safe_wi = np.where(valid_i, wi, 1.0)
    ui = proj_i[:, 0] / safe_wi
    vi = proj_i[:, 1] / safe_wi
    in_i = valid_i & (ui >= 0.0) & (ui < w_i) & (vi >= 0.0) & (vi < h_i)

    proj_j = dst_h @ H_inv.T
    wj = proj_j[:, 2]
    valid_j = wj > 1e-8
    safe_wj = np.where(valid_j, wj, 1.0)
    uj = proj_j[:, 0] / safe_wj
    vj = proj_j[:, 1] / safe_wj
    in_j = valid_j & (uj >= 0.0) & (uj < w_j) & (vj >= 0.0) & (vj < h_j)

    return int(np.sum(in_i & in_j))


def _project_to_so3(M: np.ndarray) -> np.ndarray:
    """Projects a 3x3 matrix onto the nearest proper rotation matrix in SO(3)."""
    M64 = np.asarray(M, dtype=np.float64)
    if M64.shape != (3, 3) or not np.all(np.isfinite(M64)):
        raise ValueError("Input matrix must be a finite 3x3 array.")

    det = float(np.linalg.det(M64))
    if not np.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("Matrix is singular or near-singular; cannot project onto SO(3).")

    # For H_ij = s * K_i @ R @ K_j^-1, det(M) = s^3 * det(R) = s^3, so det < 0
    # unambiguously identifies the negated projective representative (-s).
    if det < 0.0:
        M64 = -M64

    # Scale to unit-order entries before SVD for numerical hygiene.
    frob = float(np.linalg.norm(M64))
    if frob < 1e-12:
        raise ValueError("Matrix norm is too small to project onto SO(3).")
    M64 = M64 * (math.sqrt(3.0) / frob)

    U, _, Vt = np.linalg.svd(M64)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        D = np.diag([1.0, 1.0, -1.0])
        R = U @ D @ Vt
    return R


def homography_to_rotation(
    H_ij: np.ndarray,
    K_i: np.ndarray,
    K_j: np.ndarray,
) -> np.ndarray:
    """Extracts proper rotation ``R_ij = R_i.T @ R_j`` from ``x_i ~ H_ij @ x_j``."""
    H64 = np.asarray(H_ij, dtype=np.float64)
    Ki64 = np.asarray(K_i, dtype=np.float64)
    Kj64 = np.asarray(K_j, dtype=np.float64)
    if H64.shape != (3, 3) or Ki64.shape != (3, 3) or Kj64.shape != (3, 3):
        raise ValueError("H_ij, K_i, and K_j must all be 3x3 matrices.")

    M = np.linalg.inv(Ki64) @ H64 @ Kj64
    return _project_to_so3(M)


def estimate_focal_from_homographies(
    edges: Sequence[MatchEdge],
    shapes: Sequence[Sequence[int]],
    fallback_mult: float = 0.9,
) -> float:
    """Estimates a shared focal length from pure-rotation homographies.

    Uses Shum & Szeliski / Brown & Lowe (2007) closed-form self-calibration on
    centered homographies ``H_c = T_i @ H @ T_j^{-1} ~ K R K^{-1}``. Enforcing
    orthogonality and equal norm on the first two columns of ``K^{-1} H_c K``:

        f_1^2 = -(h0*h1 + h3*h4) / (h6*h7)
        f_2^2 = (h1^2 + h4^2 - h0^2 - h3^2) / (h6^2 - h7^2)

    Valid estimates in ``[0.3 * max(w, h), 5.0 * max(w, h)]`` are aggregated by
    median, falling back to ``fallback_mult * median(max(w, h))`` if none are
    valid.
    """
    if not shapes:
        raise ValueError("shapes must contain at least one image shape.")

    max_dims = [max(float(s[0]), float(s[1])) for s in shapes]
    fallback = float(fallback_mult * float(np.median(max_dims)))

    candidates: list[float] = []
    for edge in edges:
        if not (0 <= edge.i < len(shapes) and 0 <= edge.j < len(shapes)):
            continue
        shape_i = shapes[edge.i]
        shape_j = shapes[edge.j]

        T_i = _center_shift_matrix(shape_i, inverse=False)
        T_j_inv = _center_shift_matrix(shape_j, inverse=True)
        H_c = T_i @ np.asarray(edge.H, dtype=np.float64) @ T_j_inv
        if not np.all(np.isfinite(H_c)):
            continue

        # Normalize so the top-left 2x2 block has Frobenius norm sqrt(2), keeping
        # h0, h1, h3, h4 at O(1) and h6, h7 at O(1/f) regardless of focal scale.
        tl_norm = float(np.linalg.norm(H_c[:2, :2]))
        if not np.isfinite(tl_norm) or tl_norm < 1e-12:
            continue
        H_c = H_c * (math.sqrt(2.0) / tl_norm)

        h = H_c.ravel()
        ref_dim = max(float(shape_i[0]), float(shape_i[1]), float(shape_j[0]), float(shape_j[1]))
        f_min = 0.3 * ref_dim
        f_max = 5.0 * ref_dim
        f_min_sq = f_min * f_min
        f_max_sq = f_max * f_max

        d1 = float(h[6] * h[7])
        d2 = float(h[6] * h[6] - h[7] * h[7])
        d_max = max(abs(d1), abs(d2))
        if d_max <= 1e-12:
            continue

        # Require each denominator to be well-conditioned relative to the pair's
        # dominant projective denominator to suppress noise on pure-axis pans.
        rel_floor = 1e-2 * d_max

        if abs(d1) > 1e-12 and abs(d1) >= rel_floor:
            f1_sq = -(float(h[0] * h[1] + h[3] * h[4])) / d1
            if np.isfinite(f1_sq) and f_min_sq <= f1_sq <= f_max_sq:
                candidates.append(math.sqrt(f1_sq))

        if abs(d2) > 1e-12 and abs(d2) >= rel_floor:
            f2_sq = (
                float(h[1] * h[1] + h[4] * h[4] - h[0] * h[0] - h[3] * h[3]) / d2
            )
            if np.isfinite(f2_sq) and f_min_sq <= f2_sq <= f_max_sq:
                candidates.append(math.sqrt(f2_sq))

    if not candidates:
        return fallback
    return float(np.median(candidates))


def build_match_graph(
    images: Sequence[np.ndarray],
    method: str = "sift",
    max_features: int = 3000,
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 4.0,
    min_inliers: int = 10,
    conf_thresh: float = 1.0,
    alpha: float = 8.0,
    beta: float = 0.3,
    top_k: int | None = None,
    work_max_dim: int | None = None,
) -> tuple[list[MatchEdge], list[FeatureEntry], dict[str, Any]]:
    """Builds a verified Brown & Lowe (2007) match graph over unordered images.

    Supports arbitrary image ordering, multi-row grids, 360-degree loops, and
    non-panoramic distractor images. Edges are stored canonically with ``i < j``
    and homography ``H`` mapping points in image ``j`` to image ``i``
    (``x_i ~ H @ x_j``).

    Returns:
        ``(edges, feature_cache, info_dict)`` where ``feature_cache`` holds
        ``(kp, des)`` in each image's original pixel coordinates.
    """
    num_images = len(images)
    shapes = [img.shape[:2] if (img is not None and img.size > 0) else (0, 0) for img in images]

    feature_cache, scales = _extract_feature_cache_with_scale(
        images,
        method=method,
        max_features=max_features,
        work_max_dim=work_max_dim,
    )

    min_putative = max(4, int(min_inliers))
    putative_pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    num_pairs_total = num_images * (num_images - 1) // 2

    for i in range(num_images):
        kp_i, des_i = feature_cache[i]
        if des_i is None or len(kp_i) < min_putative:
            continue
        for j in range(i + 1, num_images):
            kp_j, des_j = feature_cache[j]
            if des_j is None or len(kp_j) < min_putative:
                continue

            # src = image j, dst = image i => H maps j -> i (x_i ~ H @ x_j)
            src_pts, dst_pts = match_features(
                kp_j,
                des_j,
                kp_i,
                des_i,
                ratio_thresh=ratio_thresh,
                cross_check=True,
                use_flann=True,
                method=method,
            )
            if len(src_pts) >= min_putative:
                putative_pairs[(i, j)] = (src_pts, dst_pts)

    if top_k is not None and top_k > 0 and putative_pairs:
        neighbors: list[list[tuple[int, int, int]]] = [[] for _ in range(num_images)]
        for (i, j), (src_pts, _) in putative_pairs.items():
            cnt = len(src_pts)
            neighbors[i].append((cnt, j, i))
            neighbors[j].append((cnt, i, j))

        candidate_keys: set[tuple[int, int]] = set()
        for k in range(num_images):
            neighbors[k].sort(key=lambda item: (-item[0], item[1]))
            for _, nbr, _ in neighbors[k][: int(top_k)]:
                a, b = (k, nbr) if k < nbr else (nbr, k)
                candidate_keys.add((a, b))
        ordered_candidates = sorted(candidate_keys)
    else:
        ordered_candidates = sorted(putative_pairs.keys())

    edges: list[MatchEdge] = []
    rejected_inliers = 0
    rejected_geom = 0
    rejected_conf = 0

    for i, j in ordered_candidates:
        src_pts, dst_pts = putative_pairs[(i, j)]
        pair_scale = min(scales[i], scales[j])
        eff_thresh = float(ransac_thresh) / max(pair_scale, 1e-6)

        try:
            H, inliers = ransac_homography(
                src_pts,
                dst_pts,
                threshold=eff_thresh,
                seed=42 + i * 1000 + j,
                symmetric=True,
            )
        except ValueError:
            rejected_geom += 1
            continue

        num_inliers = int(np.sum(inliers))
        if num_inliers < min_inliers:
            rejected_inliers += 1
            continue

        # Reject orientation-reversing (mirrored) homographies. With positive
        # chirality enforced on inliers, valid camera homographies satisfy det(H) > 0.
        H64 = np.asarray(H, dtype=np.float64)
        det_H = float(np.linalg.det(H64))
        if not np.isfinite(det_H) or det_H <= 0.0:
            rejected_geom += 1
            continue

        n_overlap = _count_overlap_matches(H64, src_pts, dst_pts, shapes[i], shapes[j])
        n_f = max(n_overlap, num_inliers)
        confidence = float(num_inliers) / float(alpha + beta * n_f)
        if confidence <= conf_thresh:
            rejected_conf += 1
            continue

        inlier_src = np.asarray(src_pts[inliers], dtype=np.float64)
        inlier_dst = np.asarray(dst_pts[inliers], dtype=np.float64)
        errs = reprojection_errors(H64, inlier_src, inlier_dst, symmetric=True)
        finite_errs = errs[np.isfinite(errs)]
        if finite_errs.size == 0:
            rejected_geom += 1
            continue

        edges.append(
            MatchEdge(
                i=i,
                j=j,
                H=H64,
                src_pts=inlier_src,
                dst_pts=inlier_dst,
                num_matches=int(n_f),
                num_inliers=num_inliers,
                confidence=confidence,
                error_px=float(np.median(finite_errs)),
            )
        )

    info_dict: dict[str, Any] = {
        "num_images": num_images,
        "num_pairs_total": num_pairs_total,
        "num_pairs_matched": len(putative_pairs),
        "num_pairs_tested": len(ordered_candidates),
        "num_edges": len(edges),
        "num_pairs_rejected_inliers": rejected_inliers,
        "num_pairs_rejected_geom": rejected_geom,
        "num_pairs_rejected_conf": rejected_conf,
        "method": method,
        "max_features": max_features,
        "work_max_dim": work_max_dim,
        "scales": scales,
        "num_keypoints": [len(kp) for kp, _ in feature_cache],
    }
    return edges, feature_cache, info_dict


def find_connected_components(
    num_images: int,
    edges: Sequence[MatchEdge],
) -> list[list[int]]:
    """Finds connected components using Union-Find.

    Returns all components (including singletons so callers can easily report
    dropped distractor images), sorted largest-first with each component's image
    indices sorted ascending.
    """
    if num_images <= 0:
        return []

    parent = list(range(num_images))
    rank = [0] * num_images

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    for edge in edges:
        if 0 <= edge.i < num_images and 0 <= edge.j < num_images:
            union(edge.i, edge.j)

    groups: dict[int, list[int]] = {}
    for idx in range(num_images):
        r = find(idx)
        groups.setdefault(r, []).append(idx)

    components = [sorted(nodes) for nodes in groups.values()]
    components.sort(key=lambda comp: (-len(comp), comp[0]))
    return components


def build_max_spanning_tree(
    component: Sequence[int],
    edges: Sequence[MatchEdge],
) -> tuple[int, list[MatchEdge], dict[int, list[tuple[int, MatchEdge]]]]:
    """Builds a maximum-confidence spanning tree over a connected component.

    Uses Kruskal's algorithm maximizing ``confidence`` (tie-broken by
    ``num_inliers``, then lower ``error_px``). Selects the root minimizing tree
    eccentricity (max hop depth), breaking ties by highest total incident MST
    confidence, highest degree, and lowest image index.

    Returns:
        ``(root, mst_edges, adjacency)`` where ``adjacency[u]`` is a list of
        ``(neighbor, edge)`` pairs in the MST.
    """
    comp_nodes = sorted(set(int(idx) for idx in component))
    if not comp_nodes:
        raise ValueError("component must be non-empty.")

    comp_set = set(comp_nodes)
    adjacency: dict[int, list[tuple[int, MatchEdge]]] = {u: [] for u in comp_nodes}
    if len(comp_nodes) == 1:
        return comp_nodes[0], [], adjacency

    comp_edges = [e for e in edges if e.i in comp_set and e.j in comp_set and e.i != e.j]
    comp_edges.sort(key=lambda e: (-e.confidence, -e.num_inliers, e.error_px, e.i, e.j))

    parent = {u: u for u in comp_nodes}
    rank = {u: 0 for u in comp_nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    mst_edges: list[MatchEdge] = []
    for edge in comp_edges:
        if union(edge.i, edge.j):
            mst_edges.append(edge)
            adjacency[edge.i].append((edge.j, edge))
            adjacency[edge.j].append((edge.i, edge))
            if len(mst_edges) == len(comp_nodes) - 1:
                break

    if len(mst_edges) != len(comp_nodes) - 1:
        raise ValueError("Component is not fully connected by the provided edges.")

    def _eccentricity(start: int) -> int:
        dist: dict[int, int] = {start: 0}
        q: deque[int] = deque([start])
        max_d = 0
        while q:
            u = q.popleft()
            du = dist[u]
            for v, _ in adjacency[u]:
                if v not in dist:
                    dv = du + 1
                    dist[v] = dv
                    if dv > max_d:
                        max_d = dv
                    q.append(v)
        return max_d

    # Choose the graph-center root to minimize maximum hop depth (drift).
    root = min(
        comp_nodes,
        key=lambda u: (
            _eccentricity(u),
            -sum(e.confidence for _, e in adjacency[u]),
            -len(adjacency[u]),
            u,
        ),
    )
    return root, mst_edges, adjacency


def _kabsch_rotation_from_matches(
    dst_pts: np.ndarray,
    src_pts: np.ndarray,
    K_i: np.ndarray,
    K_j: np.ndarray,
) -> np.ndarray | None:
    """Finds the globally optimal SO(3) rotation R_ij mapping camera-j rays to camera-i rays.

    Solves Wahba's / Kabsch's problem: ``min_R sum_m ||r_i,m - R r_j,m||^2`` via SVD
    of the 3x3 cross-covariance matrix ``sum r_i r_j^T``. Far more accurate than
    blindly projecting ``K_i^-1 H_ij K_j`` when ``H_ij`` contains slight perspective
    or focal mismatch.
    """
    if dst_pts is None or src_pts is None:
        return None
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    n = min(len(dst), len(src))
    if n < 3:
        return None

    dst = dst[:n]
    src = src[:n]
    valid = np.all(np.isfinite(dst), axis=1) & np.all(np.isfinite(src), axis=1)
    dst = dst[valid]
    src = src[valid]
    if len(dst) < 3:
        return None

    xi = np.column_stack([dst, np.ones(len(dst), dtype=np.float64)])
    xj = np.column_stack([src, np.ones(len(src), dtype=np.float64)])
    ri = (np.linalg.inv(K_i) @ xi.T).T
    rj = (np.linalg.inv(K_j) @ xj.T).T
    ni = np.linalg.norm(ri, axis=1, keepdims=True)
    nj = np.linalg.norm(rj, axis=1, keepdims=True)
    ok = (ni[:, 0] > 1e-12) & (nj[:, 0] > 1e-12)
    if np.count_nonzero(ok) < 3:
        return None
    ri = ri[ok] / ni[ok]
    rj = rj[ok] / nj[ok]

    U, _, Vt = np.linalg.svd(ri.T @ rj)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    if not np.all(np.isfinite(R)):
        return None
    return R


def initialize_rotations_from_mst(
    component: Sequence[int],
    edges: Sequence[MatchEdge],
    focal: float,
    shapes: Sequence[Sequence[int]],
) -> tuple[int, dict[int, np.ndarray], list[MatchEdge]]:
    """Initializes global SO(3) camera rotations by BFS propagation on the MST.

    Convention:
        ``R[k]`` maps camera-``k`` rays to world rays (``X_world = R[k] @ x_cam_k``),
        with ``R[root] = I``. Uses Kabsch/Wahba SVD directly on inlier unit rays
        (falling back to ``homography_to_rotation`` if fewer than 3 valid matches)
        to obtain ``R_ij = R_i.T @ R_j`` and propagates:

            R[j] = R[i] @ R_ij
            R[i] = R[j] @ R_ij.T

    Returns:
        ``(root, rotations_dict, mst_edges)``.
    """
    focal_val = float(focal)
    if not np.isfinite(focal_val) or focal_val <= 0.0:
        raise ValueError(f"focal must be positive and finite, got {focal!r}.")

    root, mst_edges, adjacency = build_max_spanning_tree(component, edges)
    rotations: dict[int, np.ndarray] = {root: np.eye(3, dtype=np.float64)}

    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        R_u = rotations[u]
        for v, edge in adjacency[u]:
            if v in rotations:
                continue
            K_i = _build_intrinsics(focal_val, shapes[edge.i])
            K_j = _build_intrinsics(focal_val, shapes[edge.j])
            R_ij = _kabsch_rotation_from_matches(edge.dst_pts, edge.src_pts, K_i, K_j)
            if R_ij is None:
                R_ij = homography_to_rotation(edge.H, K_i, K_j)

            if u == edge.i and v == edge.j:
                R_v = R_u @ R_ij
            elif u == edge.j and v == edge.i:
                R_v = R_u @ R_ij.T
            else:
                raise RuntimeError(f"Adjacency mismatch for edge ({edge.i}, {edge.j}) from {u} to {v}.")

            rotations[v] = _project_to_so3(R_v)
            q.append(v)

    return root, rotations, mst_edges
