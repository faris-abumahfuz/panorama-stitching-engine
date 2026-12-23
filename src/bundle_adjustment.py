"""Classical rotational bundle adjustment, wave correction, and sparse ROI-local warping.

Implements:
- SO(3) Rodrigues conversions from scratch (NumPy, safe at theta -> 0 and theta -> pi).
- Shum & Szeliski (2000) / Brown & Lowe (2007) global rotational bundle adjustment
  using 3D unit-ray residuals scaled by initial focal length, tangent-space SO(3)
  updates (singularity-free at 180 deg for 360 deg loops), Huber robust loss, and
  sparse Jacobian structure for scaling to large N.
- Brown & Lowe (2007, Sec. 5) 3D wave correction (auto-straightening) via covariance
  of camera local X-axes with sign alignment against the mean camera Y-axis.
- Sparse ROI-local inverse projection warping for planar, cylindrical, spherical,
  stereographic, and Mercator projections with seamless 360 deg wrap handling.

Camera convention (matching src/graph.py):
- Intrinsics for image k of shape (h_k, w_k):
      K_k = [[f, 0, w_k / 2], [0, f, h_k / 2], [0, 0, 1]]
- World ray:  X_world = R_k @ K_k^-1 @ [u, v, 1]^T
- Camera ray: x_cam   = R_k^T @ X_world
- Match edge (i, j): dst_pts in image i, src_pts in image j (x_i ~ H_ij x_j).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

SUPPORTED_PROJECTIONS = ("planar", "cylindrical", "spherical", "stereographic", "mercator")
_WRAPPING_PROJECTIONS = ("cylindrical", "spherical", "mercator")
_MERCATOR_LAT_LIMIT = 1.4
_PLANAR_Z_MIN = 0.05
_CAM_Z_MIN = 1e-4
_WRAP_360_COVERAGE_RAD = 2.0 * np.pi * 0.92


@dataclass
class SparseLayer:
    """Tightly cropped warped image layer placed on the global panorama canvas."""

    img_idx: int
    x: int
    y: int
    image: np.ndarray  # (rh, rw, 3) uint8
    mask: np.ndarray  # (rh, rw) uint8, strict {0, 255}


# ---------------------------------------------------------------------------
# SO(3) Rodrigues conversions (pure NumPy)
# ---------------------------------------------------------------------------


def rodrigues_to_mat(rvec: np.ndarray) -> np.ndarray:
    """Convert a 3-vector rotation (axis * angle in radians) to a 3x3 SO(3) matrix.

    Uses Taylor series coefficients near theta = 0 to avoid 0/0 cancellation and
    is numerically accurate across the entire [0, pi] (and beyond) domain.
    """
    r = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(r, r))
    theta = float(np.sqrt(theta2))

    rx, ry, rz = r
    k_mat = np.array(
        [
            [0.0, -rz, ry],
            [rz, 0.0, -rx],
            [-ry, rx, 0.0],
        ],
        dtype=np.float64,
    )

    if theta < 1e-6:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        a = float(np.sin(theta)) / theta
        b = (1.0 - float(np.cos(theta))) / theta2

    return np.eye(3, dtype=np.float64) + a * k_mat + b * (k_mat @ k_mat)


def mat_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 SO(3) rotation matrix to a 3-vector (axis * angle in radians).

    Handles both theta -> 0 and theta -> pi singularities cleanly without loss of
    precision or sign flips.
    """
    rot = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    cos_theta = float(np.clip(0.5 * (trace - 1.0), -1.0, 1.0))

    skew = 0.5 * (rot - rot.T)
    s = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
    sin_theta = float(np.linalg.norm(s))
    theta = float(np.arctan2(sin_theta, cos_theta))

    if theta < 1e-7:
        # s = (sin(theta) / theta) * rvec  =>  rvec = s / (1 - theta^2 / 6)
        return s / (1.0 - (theta * theta) / 6.0)

    if cos_theta < -0.999:
        # Near pi: sin(theta) approaches 0, so extract axis from symmetric part:
        # 0.5 * (R + R^T) - cos(theta) * I = (1 - cos(theta)) * u u^T
        m_sym = 0.5 * (rot + rot.T) - cos_theta * np.eye(3, dtype=np.float64)
        idx = int(np.argmax(np.diag(m_sym)))
        axis = m_sym[:, idx].copy()
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-12:
            eigvals, eigvecs = np.linalg.eigh(0.5 * (rot + rot.T))
            axis = eigvecs[:, int(np.argmax(eigvals))].copy()
            axis_norm = float(np.linalg.norm(axis))
        axis /= max(axis_norm, 1e-15)
        if sin_theta > 1e-12 and float(np.dot(axis, s)) < 0.0:
            axis = -axis
        return theta * axis

    return (theta / sin_theta) * s


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _yaw_rotation_y(angle: float) -> np.ndarray:
    """Rotation matrix about the +Y axis (shifts longitude by +angle)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-15, norms, 1.0)
    return vecs / safe


def _compute_ray_metrics(
    edge_data: list[dict[str, Any]],
    rotations: Mapping[int, np.ndarray],
    shapes: Mapping[int, tuple[int, ...]] | Sequence[tuple[int, ...]],
    focal: float,
) -> tuple[float, float]:
    """Compute mean ray angle error (deg) and mean symmetric reprojection error (px)."""
    if not edge_data:
        return 0.0, 0.0

    ang_errs: list[np.ndarray] = []
    px_errs: list[np.ndarray] = []

    for ed in edge_data:
        r_i = rotations[ed["i"]]
        r_j = rotations[ed["j"]]
        n = ed["n"]

        cam_i = np.empty((n, 3), dtype=np.float64)
        cam_i[:, :2] = ed["dxdy_i"]
        cam_i[:, 2] = focal
        ray_w_i = _normalize_rows(cam_i) @ r_i.T

        cam_j = np.empty((n, 3), dtype=np.float64)
        cam_j[:, :2] = ed["dxdy_j"]
        cam_j[:, 2] = focal
        ray_w_j = _normalize_rows(cam_j) @ r_j.T

        chord = np.linalg.norm(ray_w_i - ray_w_j, axis=1)
        ang_rad = 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))
        ang_errs.append(np.degrees(ang_rad))

        # Symmetric pixel reprojection error (i <- j and j <- i)
        proj_into_i = ray_w_j @ r_i
        zi = proj_into_i[:, 2]
        valid_i = zi > _CAM_Z_MIN
        if np.any(valid_i):
            ui = focal * proj_into_i[valid_i, 0] / zi[valid_i]
            vi = focal * proj_into_i[valid_i, 1] / zi[valid_i]
            px_errs.append(np.hypot(ui - ed["dxdy_i"][valid_i, 0], vi - ed["dxdy_i"][valid_i, 1]))

        proj_into_j = ray_w_i @ r_j
        zj = proj_into_j[:, 2]
        valid_j = zj > _CAM_Z_MIN
        if np.any(valid_j):
            uj = focal * proj_into_j[valid_j, 0] / zj[valid_j]
            vj = focal * proj_into_j[valid_j, 1] / zj[valid_j]
            px_errs.append(np.hypot(uj - ed["dxdy_j"][valid_j, 0], vj - ed["dxdy_j"][valid_j, 1]))

    mean_deg = float(np.mean(np.concatenate(ang_errs))) if ang_errs else 0.0
    mean_px = float(np.mean(np.concatenate(px_errs))) if px_errs else 0.0
    return mean_deg, mean_px


# ---------------------------------------------------------------------------
# Global rotational bundle adjustment
# ---------------------------------------------------------------------------


def bundle_adjust_rotations(
    component: Sequence[int],
    edges: Sequence[Any],
    shapes: Mapping[int, tuple[int, ...]] | Sequence[tuple[int, ...]],
    init_rotations: Mapping[int, np.ndarray],
    init_focal: float,
    root: int,
    refine_focal: bool = True,
    max_nfev: int = 80,
    max_pts_per_edge: int = 150,
    loss: str = "huber",
    f_scale: float = 2.0,
) -> tuple[dict[int, np.ndarray], float, dict[str, Any]]:
    """Refine camera rotations (and optionally shared focal length) jointly.

    Minimizes 3D unit-ray residuals scaled by constant ``init_focal``:
        r_m = init_focal * (normalize(R_i K_i^-1 x_i) - normalize(R_j K_j^-1 x_j))

    Scaling by fixed ``init_focal`` (rather than the optimized ``f``) preserves
    pixel-equivalent ``f_scale`` semantics while eliminating downward focal bias.
    Rotations are parameterized as tangent-space right perturbations
    ``R_k(delta_k) = R_k0 @ exp([delta_k]_x)`` so cameras at 180 deg have no
    Rodrigues singularity.

    Returns ``(opt_rotations, opt_focal, stats)``.
    """
    comp_list = list(dict.fromkeys(int(k) for k in component))
    comp_set = set(comp_list)
    root = int(root)
    if root not in comp_set:
        raise ValueError(f"root camera {root} is not in component {comp_list}.")

    f0 = float(init_focal)
    if not np.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"init_focal must be positive and finite, got {init_focal}.")

    r0_map: dict[int, np.ndarray] = {
        k: np.array(init_rotations[k], dtype=np.float64, copy=True).reshape(3, 3)
        for k in comp_list
    }

    # Collect and deterministically subsample inlier correspondences per edge.
    edge_data: list[dict[str, Any]] = []
    max_pts = max(1, int(max_pts_per_edge))
    for edge in edges:
        i = int(edge.i)
        j = int(edge.j)
        if i == j or i not in comp_set or j not in comp_set:
            continue

        dst_pts = np.asarray(edge.dst_pts, dtype=np.float64).reshape(-1, 2)
        src_pts = np.asarray(edge.src_pts, dtype=np.float64).reshape(-1, 2)
        n_raw = min(len(dst_pts), len(src_pts))
        if n_raw == 0:
            continue
        dst_pts = dst_pts[:n_raw]
        src_pts = src_pts[:n_raw]

        finite_mask = np.all(np.isfinite(dst_pts), axis=1) & np.all(np.isfinite(src_pts), axis=1)
        if not np.all(finite_mask):
            dst_pts = dst_pts[finite_mask]
            src_pts = src_pts[finite_mask]
        if len(dst_pts) == 0:
            continue

        if len(dst_pts) > max_pts:
            pick = np.linspace(0, len(dst_pts) - 1, num=max_pts, dtype=int)
            dst_pts = dst_pts[pick]
            src_pts = src_pts[pick]

        hi, wi = shapes[i][:2]
        hj, wj = shapes[j][:2]

        dxdy_i = np.empty_like(dst_pts)
        dxdy_i[:, 0] = dst_pts[:, 0] - 0.5 * wi
        dxdy_i[:, 1] = dst_pts[:, 1] - 0.5 * hi

        dxdy_j = np.empty_like(src_pts)
        dxdy_j[:, 0] = src_pts[:, 0] - 0.5 * wj
        dxdy_j[:, 1] = src_pts[:, 1] - 0.5 * hj

        edge_data.append(
            {
                "i": i,
                "j": j,
                "n": len(dst_pts),
                "dxdy_i": dxdy_i,
                "dxdy_j": dxdy_j,
            }
        )

    n_edges = len(edge_data)
    n_points = sum(ed["n"] for ed in edge_data)
    before_deg, before_px = _compute_ray_metrics(edge_data, r0_map, shapes, f0)

    opt_cams = [k for k in comp_list if k != root]
    if not opt_cams or n_points == 0:
        stats = {
            "before_ray_deg": before_deg,
            "after_ray_deg": before_deg,
            "before_px": before_px,
            "after_px": before_px,
            "init_focal": f0,
            "opt_focal": f0,
            "n_edges": n_edges,
            "n_points": n_points,
            "nfev": 0,
            "success": True,
        }
        return r0_map, f0, stats

    cam_param_idx = {k: idx for idx, k in enumerate(opt_cams)}
    n_rot_params = 3 * len(opt_cams)
    n_params = n_rot_params + (1 if refine_focal else 0)

    max_dim = float(max(max(shapes[k][0], shapes[k][1]) for k in comp_list))
    log_f_min = float(np.log(0.25 * max_dim))
    log_f_max = float(np.log(6.0 * max_dim))

    x0 = np.zeros(n_params, dtype=np.float64)
    lb = np.full(n_params, -np.inf, dtype=np.float64)
    ub = np.full(n_params, np.inf, dtype=np.float64)
    if refine_focal:
        x0[n_rot_params] = float(np.clip(np.log(f0), log_f_min, log_f_max))
        lb[n_rot_params] = log_f_min
        ub[n_rot_params] = log_f_max

    # Pre-assign output slices and build sparse Jacobian structure.
    jac_sparsity = lil_matrix((3 * n_points, n_params), dtype=int)
    row_offset = 0
    for ed in edge_data:
        n = ed["n"]
        r_start = 3 * row_offset
        r_end = r_start + 3 * n
        ed["r_start"] = r_start
        ed["r_end"] = r_end
        row_offset += n

        pi = cam_param_idx.get(ed["i"])
        if pi is not None:
            jac_sparsity[r_start:r_end, 3 * pi : 3 * pi + 3] = 1
        pj = cam_param_idx.get(ed["j"])
        if pj is not None:
            jac_sparsity[r_start:r_end, 3 * pj : 3 * pj + 3] = 1
        if refine_focal:
            jac_sparsity[r_start:r_end, n_rot_params] = 1

    # Fixed scale prevents shrinking focal to artificially lower residual magnitude.
    res_scale = f0

    def _unpack_rotations(params: np.ndarray) -> dict[int, np.ndarray]:
        rots: dict[int, np.ndarray] = {root: r0_map[root]}
        for k, idx in cam_param_idx.items():
            delta = params[3 * idx : 3 * idx + 3]
            rots[k] = r0_map[k] @ rodrigues_to_mat(delta)
        return rots

    def _residuals(params: np.ndarray) -> np.ndarray:
        rots = _unpack_rotations(params)
        f = float(np.exp(params[n_rot_params])) if refine_focal else f0

        out = np.empty(3 * n_points, dtype=np.float64)
        for ed in edge_data:
            n = ed["n"]
            r_i = rots[ed["i"]]
            r_j = rots[ed["j"]]

            cam_i = np.empty((n, 3), dtype=np.float64)
            cam_i[:, :2] = ed["dxdy_i"]
            cam_i[:, 2] = f
            ray_w_i = _normalize_rows(cam_i) @ r_i.T

            cam_j = np.empty((n, 3), dtype=np.float64)
            cam_j[:, :2] = ed["dxdy_j"]
            cam_j[:, 2] = f
            ray_w_j = _normalize_rows(cam_j) @ r_j.T

            out[ed["r_start"] : ed["r_end"]] = (res_scale * (ray_w_i - ray_w_j)).ravel()
        return out

    result = least_squares(
        _residuals,
        x0,
        bounds=(lb, ub),
        jac_sparsity=jac_sparsity,
        x_scale="jac",
        method="trf",
        loss=loss,
        f_scale=float(f_scale),
        max_nfev=int(max_nfev),
    )

    opt_rotations = _unpack_rotations(result.x)
    opt_focal = float(np.exp(result.x[n_rot_params])) if refine_focal else f0
    after_deg, after_px = _compute_ray_metrics(edge_data, opt_rotations, shapes, opt_focal)

    stats = {
        "before_ray_deg": before_deg,
        "after_ray_deg": after_deg,
        "before_px": before_px,
        "after_px": after_px,
        "init_focal": f0,
        "opt_focal": opt_focal,
        "n_edges": n_edges,
        "n_points": n_points,
        "nfev": int(result.nfev),
        "success": bool(result.success),
    }
    return opt_rotations, opt_focal, stats


# ---------------------------------------------------------------------------
# Brown & Lowe (2007, Sec. 5) wave correction (auto-straightening)
# ---------------------------------------------------------------------------


def wave_correct_rotations(
    rotations: Mapping[int, np.ndarray],
    mode: str = "horiz",
) -> dict[int, np.ndarray]:
    """Straighten a set of camera rotations so the horizon is level and upright.

    Implements Brown & Lowe (2007, Sec. 5):
    - For ``mode="horiz"`` (default): forms the 3x3 covariance of camera local
      X-axes ``C = sum_k x_k x_k^T``; the eigenvector for the smallest eigenvalue
      is the global vertical axis (up/down). Its sign is oriented so that
      ``dot(mean_y, u) > 0``, keeping cameras right-side up for both L->R and
      R->L sweeps.
    - For ``mode="vert"``: uses the covariance of camera local Y-axes to align
      the global horizontal right-axis.
    - For ``mode="auto"``: chooses ``"horiz"`` unless vertical sweep spread
      clearly exceeds horizontal spread.
    - For ``mode="none"`` or ``None``: returns copied rotations unchanged.
    """
    if not rotations:
        return {}

    copied = {
        int(k): np.array(r, dtype=np.float64, copy=True).reshape(3, 3)
        for k, r in rotations.items()
    }
    if mode is None or mode == "none":
        return copied
    if mode not in ("horiz", "vert", "auto"):
        raise ValueError(f"Unsupported wave correction mode: {mode!r}.")

    keys = list(copied.keys())
    r_list = [copied[k] for k in keys]
    if len(r_list) == 1:
        return copied

    x_axes = np.array([r[:, 0] for r in r_list], dtype=np.float64)
    y_axes = np.array([r[:, 1] for r in r_list], dtype=np.float64)
    z_axes = np.array([r[:, 2] for r in r_list], dtype=np.float64)

    eff_mode = mode
    if eff_mode == "auto":
        # Measure spread of viewing axes projected along mean X vs mean Y.
        mean_x = _normalize_rows(np.sum(x_axes, axis=0, keepdims=True))[0]
        mean_y = _normalize_rows(np.sum(y_axes, axis=0, keepdims=True))[0]
        spread_x = float(np.std(z_axes @ mean_x))
        spread_y = float(np.std(z_axes @ mean_y))
        eff_mode = "vert" if spread_y > 1.5 * spread_x else "horiz"

    def _pick_reference_forward(perp_axis: np.ndarray) -> np.ndarray:
        """Project mean viewing direction (or fallback camera Z) orthogonal to perp_axis."""
        mean_z = np.sum(z_axes, axis=0)
        z_proj = mean_z - float(np.dot(mean_z, perp_axis)) * perp_axis
        if float(np.linalg.norm(z_proj)) > 1e-4:
            return z_proj / float(np.linalg.norm(z_proj))

        # Full 360 deg rings have mean_z ~ 0: fall back to a camera viewing axis.
        for zk in z_axes:
            zp = zk - float(np.dot(zk, perp_axis)) * perp_axis
            n_zp = float(np.linalg.norm(zp))
            if n_zp > 1e-4:
                return zp / n_zp

        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(fallback, perp_axis))) > 0.9:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        zp = fallback - float(np.dot(fallback, perp_axis)) * perp_axis
        return zp / float(np.linalg.norm(zp))

    if eff_mode == "horiz":
        cov = x_axes.T @ x_axes
        eigvals, eigvecs = np.linalg.eigh(cov)
        mean_y = np.sum(y_axes, axis=0)

        if float(eigvals[1]) < 1e-6:
            # Degenerate (all cameras share the same X-axis); fall back to mean_y.
            norm_my = float(np.linalg.norm(mean_y))
            u_hat = mean_y / norm_my if norm_my > 1e-9 else np.array([0.0, 1.0, 0.0])
        else:
            u_hat = eigvecs[:, 0].copy()
            u_hat /= max(float(np.linalg.norm(u_hat)), 1e-15)
            # Keep image +Y (down) aligned with world +Y so pano is right-side up.
            if float(np.dot(mean_y, u_hat)) < 0.0:
                u_hat = -u_hat

        f_hat = _pick_reference_forward(u_hat)
        r_hat = np.cross(u_hat, f_hat)
        r_hat /= max(float(np.linalg.norm(r_hat)), 1e-15)
        u_hat = np.cross(f_hat, r_hat)
        # Rows map: r_hat -> [1,0,0], u_hat -> [0,1,0], f_hat -> [0,0,1] (det = +1).
        r_wave = np.vstack([r_hat, u_hat, f_hat])
    else:
        cov = y_axes.T @ y_axes
        eigvals, eigvecs = np.linalg.eigh(cov)
        mean_x = np.sum(x_axes, axis=0)

        if float(eigvals[1]) < 1e-6:
            norm_mx = float(np.linalg.norm(mean_x))
            r_hat = mean_x / norm_mx if norm_mx > 1e-9 else np.array([1.0, 0.0, 0.0])
        else:
            r_hat = eigvecs[:, 0].copy()
            r_hat /= max(float(np.linalg.norm(r_hat)), 1e-15)
            if float(np.dot(mean_x, r_hat)) < 0.0:
                r_hat = -r_hat

        f_hat = _pick_reference_forward(r_hat)
        u_hat = np.cross(f_hat, r_hat)
        u_hat /= max(float(np.linalg.norm(u_hat)), 1e-15)
        r_hat = np.cross(u_hat, f_hat)
        r_wave = np.vstack([r_hat, u_hat, f_hat])

    return {k: r_wave @ copied[k] for k in keys}


# ---------------------------------------------------------------------------
# Projection forward / inverse maps (unit-scale normalized coordinates)
# ---------------------------------------------------------------------------


def _forward_project_rays(
    rays_world: np.ndarray,
    projection: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map world rays (..., 3) to normalized canvas coords (ux, uy) and valid mask."""
    x = rays_world[..., 0]
    y = rays_world[..., 1]
    z = rays_world[..., 2]

    if projection == "planar":
        valid = z > _PLANAR_Z_MIN
        z_safe = np.where(valid, z, 1.0)
        return x / z_safe, y / z_safe, valid

    if projection == "cylindrical":
        horiz = np.hypot(x, z)
        valid = horiz > 1e-6
        h_safe = np.where(valid, horiz, 1.0)
        return np.arctan2(x, z), y / h_safe, valid

    if projection == "spherical":
        horiz = np.hypot(x, z)
        return np.arctan2(x, z), np.arctan2(y, horiz), np.ones(x.shape, dtype=bool)

    if projection == "stereographic":
        r = np.sqrt(x * x + y * y + z * z)
        denom = r + z
        valid = denom > 1e-4
        d_safe = np.where(valid, denom, 1.0)
        return 2.0 * x / d_safe, 2.0 * y / d_safe, valid

    if projection == "mercator":
        r = np.sqrt(x * x + y * y + z * z)
        r_safe = np.where(r > 1e-12, r, 1.0)
        sin_lat = np.clip(y / r_safe, -1.0, 1.0)
        lat = np.clip(np.arcsin(sin_lat), -_MERCATOR_LAT_LIMIT, _MERCATOR_LAT_LIMIT)
        return np.arctan2(x, z), np.log(np.tan(0.25 * np.pi + 0.5 * lat)), r > 1e-12

    raise ValueError(
        f"Unsupported projection: {projection!r}. Expected one of {SUPPORTED_PROJECTIONS}."
    )


def _inverse_project_grid(
    ux: np.ndarray,
    uy: np.ndarray,
    projection: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map normalized canvas coords (ux, uy) back to unit world rays (X, Y, Z) and mask."""
    if projection == "planar":
        inv_norm = 1.0 / np.sqrt(ux * ux + uy * uy + 1.0)
        valid = np.isfinite(ux) & np.isfinite(uy)
        return ux * inv_norm, uy * inv_norm, inv_norm, valid

    if projection == "cylindrical":
        valid = np.abs(ux) <= np.pi + 1e-6
        inv_norm = 1.0 / np.sqrt(1.0 + uy * uy)
        x = np.sin(ux) * inv_norm
        y = uy * inv_norm
        z = np.cos(ux) * inv_norm
        return x, y, z, valid

    if projection == "spherical":
        valid = (np.abs(ux) <= np.pi + 1e-6) & (np.abs(uy) <= 0.5 * np.pi + 1e-6)
        cos_phi = np.cos(uy)
        x = cos_phi * np.sin(ux)
        y = np.sin(uy)
        z = cos_phi * np.cos(ux)
        return x, y, z, valid

    if projection == "stereographic":
        px = 0.5 * ux
        py = 0.5 * uy
        p2 = px * px + py * py
        denom = 1.0 + p2
        x = 2.0 * px / denom
        y = 2.0 * py / denom
        z = (1.0 - p2) / denom
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        return x, y, z, valid

    if projection == "mercator":
        my_safe = np.clip(uy, -50.0, 50.0)
        lat = 2.0 * np.arctan(np.exp(my_safe)) - 0.5 * np.pi
        valid = (np.abs(ux) <= np.pi + 1e-6) & (np.abs(lat) <= _MERCATOR_LAT_LIMIT + 1e-6)
        cos_lat = np.cos(lat)
        x = cos_lat * np.sin(ux)
        y = np.sin(lat)
        z = cos_lat * np.cos(ux)
        return x, y, z, valid

    raise ValueError(
        f"Unsupported projection: {projection!r}. Expected one of {SUPPORTED_PROJECTIONS}."
    )


def _sample_image_grid(h: int, w: int, samples_per_edge: int) -> np.ndarray:
    """Return border + coarse interior sample pixel coordinates of shape (M, 2)."""
    n = max(4, int(samples_per_edge))
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w_max = max(0.0, float(w - 1))
    h_max = max(0.0, float(h - 1))

    top = np.column_stack([t * w_max, np.zeros(n)])
    bottom = np.column_stack([t * w_max, np.full(n, h_max)])
    left = np.column_stack([np.zeros(n), t * h_max])
    right = np.column_stack([np.full(n, w_max), t * h_max])

    ti = np.linspace(0.2, 0.8, 4, dtype=np.float64)
    gx, gy = np.meshgrid(ti * w_max, ti * h_max)
    interior = np.column_stack([gx.ravel(), gy.ravel()])

    return np.vstack([top, bottom, left, right, interior])


def _image_covers_pole(
    rot_world_from_cam: np.ndarray,
    h: int,
    w: int,
    focal: float,
    pole_world: np.ndarray,
) -> bool:
    """Return True if a world pole ray projects strictly inside image bounds."""
    cam = rot_world_from_cam.T @ pole_world
    if cam[2] <= _CAM_Z_MIN:
        return False
    u = focal * cam[0] / cam[2] + 0.5 * w
    v = focal * cam[1] / cam[2] + 0.5 * h
    return -1.0 <= u <= w and -1.0 <= v <= h


def _merged_interval_coverage(intervals: list[tuple[float, float]]) -> float:
    """Return total length of the union of closed 1D intervals."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals, key=lambda pair: pair[0])
    total = 0.0
    cur_a, cur_b = sorted_iv[0]
    for a, b in sorted_iv[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def _compute_image_norm_boxes(
    rot_centered: np.ndarray,
    h: int,
    w: int,
    focal: float,
    projection: str,
    samples_per_edge: int,
) -> list[tuple[float, float, float, float]]:
    """Compute 0, 1, or 2 normalized bounding boxes (ux0, uy0, ux1, uy1) for one image."""
    pts = _sample_image_grid(h, w, samples_per_edge)
    cam_rays = np.empty((len(pts), 3), dtype=np.float64)
    cam_rays[:, 0] = (pts[:, 0] - 0.5 * w) / focal
    cam_rays[:, 1] = (pts[:, 1] - 0.5 * h) / focal
    cam_rays[:, 2] = 1.0
    world_rays = _normalize_rows(cam_rays) @ rot_centered.T

    ux, uy, valid = _forward_project_rays(world_rays, projection)
    if not np.any(valid):
        return []
    ux = ux[valid]
    uy = uy[valid]

    if projection not in _WRAPPING_PROJECTIONS:
        return [(float(np.min(ux)), float(np.min(uy)), float(np.max(ux)), float(np.max(uy)))]

    uy_min = float(np.min(uy))
    uy_max = float(np.max(uy))

    covers_north = _image_covers_pole(
        rot_centered, h, w, focal, np.array([0.0, -1.0, 0.0], dtype=np.float64)
    )
    covers_south = _image_covers_pole(
        rot_centered, h, w, focal, np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )

    if covers_north or covers_south:
        if projection == "spherical":
            if covers_north:
                uy_min = -0.5 * np.pi
            if covers_south:
                uy_max = 0.5 * np.pi
        elif projection == "mercator":
            y_lim = float(np.log(np.tan(0.25 * np.pi + 0.5 * _MERCATOR_LAT_LIMIT)))
            if covers_north:
                uy_min = -y_lim
            if covers_south:
                uy_max = y_lim
        elif projection == "cylindrical":
            y_lim = 5.0
            if covers_north:
                uy_min = max(uy_min, -y_lim)
            if covers_south:
                uy_max = min(uy_max, y_lim)
        return [(-np.pi, uy_min, np.pi, uy_max)]

    # Unwrap sample longitudes around the camera viewing direction to detect +-pi seam wraps.
    fwd = rot_centered[:, 2]
    lon_center = float(np.arctan2(fwd[0], fwd[2]))
    delta = (ux - lon_center + np.pi) % (2.0 * np.pi) - np.pi
    lon_unwrapped = lon_center + delta

    lon_min = float(np.min(lon_unwrapped))
    lon_max = float(np.max(lon_unwrapped))

    if lon_max - lon_min >= 2.0 * np.pi - 1e-6:
        return [(-np.pi, uy_min, np.pi, uy_max)]

    if lon_min < -np.pi:
        return [
            (-np.pi, uy_min, lon_max, uy_max),
            (lon_min + 2.0 * np.pi, uy_min, np.pi, uy_max),
        ]
    if lon_max > np.pi:
        return [
            (lon_min, uy_min, np.pi, uy_max),
            (-np.pi, uy_min, lon_max - 2.0 * np.pi, uy_max),
        ]
    return [(lon_min, uy_min, lon_max, uy_max)]


# ---------------------------------------------------------------------------
# Canvas layout estimation & sparse ROI-local warping
# ---------------------------------------------------------------------------


def estimate_canvas_layout(
    component: Sequence[int],
    rotations: Mapping[int, np.ndarray],
    shapes: Mapping[int, tuple[int, ...]] | Sequence[tuple[int, ...]],
    focal: float,
    projection: str = "cylindrical",
    max_canvas_dim: int | None = None,
    samples_per_edge: int = 16,
) -> dict[str, Any]:
    """Estimate global canvas dimensions, downscale factor, origin, and per-image ROIs.

    For wrapping projections (``"cylindrical"``, ``"spherical"``, ``"mercator"``),
    the horizontal mean viewing direction is centered at ``lon = 0`` so the ``+-pi``
    seam stays behind the camera for partial sweeps; images that straddle ``+-pi``
    on 360 deg sweeps are split into two clean ROI boxes.
    """
    if projection not in SUPPORTED_PROJECTIONS:
        raise ValueError(
            f"Unsupported projection: {projection!r}. Expected one of {SUPPORTED_PROJECTIONS}."
        )
    f = float(focal)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"focal must be positive and finite, got {focal}.")

    comp_list = list(dict.fromkeys(int(k) for k in component))
    if not comp_list:
        return {
            "canvas_size": (1, 1),
            "scale": 1.0,
            "effective_focal": f,
            "origin": (0.0, 0.0),
            "projection": projection,
            "is_360": False,
            "center_yaw": 0.0,
            "r_center": np.eye(3, dtype=np.float64),
            "image_boxes": {},
        }

    # Center horizontal mean viewing direction at lon = 0 for wrapping projections.
    center_yaw = 0.0
    if projection in _WRAPPING_PROJECTIONS:
        sum_x = 0.0
        sum_z = 0.0
        for k in comp_list:
            z_dir = rotations[k][:, 2]
            sum_x += float(z_dir[0])
            sum_z += float(z_dir[2])
        if float(np.hypot(sum_x, sum_z)) > 1e-2:
            center_yaw = float(np.arctan2(sum_x, sum_z))
    r_center = _yaw_rotation_y(-center_yaw)

    norm_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    all_boxes: list[tuple[float, float, float, float]] = []
    for k in comp_list:
        hk, wk = shapes[k][:2]
        rot_c = r_center @ np.asarray(rotations[k], dtype=np.float64).reshape(3, 3)
        boxes = _compute_image_norm_boxes(rot_c, hk, wk, f, projection, samples_per_edge)
        norm_boxes[k] = boxes
        all_boxes.extend(boxes)

    if not all_boxes:
        return {
            "canvas_size": (1, 1),
            "scale": 1.0,
            "effective_focal": f,
            "origin": (0.0, 0.0),
            "projection": projection,
            "is_360": False,
            "center_yaw": center_yaw,
            "r_center": r_center,
            "image_boxes": {k: [] for k in comp_list},
        }

    ux_min = min(b[0] for b in all_boxes)
    uy_min = min(b[1] for b in all_boxes)
    ux_max = max(b[2] for b in all_boxes)
    uy_max = max(b[3] for b in all_boxes)

    is_360 = False
    if projection in _WRAPPING_PROJECTIONS:
        coverage = _merged_interval_coverage([(b[0], b[2]) for b in all_boxes])
        if coverage >= _WRAP_360_COVERAGE_RAD:
            is_360 = True
            ux_min = -np.pi
            ux_max = np.pi

    raw_w = max(1, int(np.ceil(f * (ux_max - ux_min))))
    raw_h = max(1, int(np.ceil(f * (uy_max - uy_min))))

    scale = 1.0
    if max_canvas_dim is not None and max_canvas_dim > 0:
        max_raw = max(raw_w, raw_h)
        if max_raw > max_canvas_dim:
            scale = float(max_canvas_dim) / float(max_raw)

    eff_focal = f * scale
    canvas_w = max(1, int(np.ceil(eff_focal * (ux_max - ux_min))))
    canvas_h = max(1, int(np.ceil(eff_focal * (uy_max - uy_min))))
    ox = float(ux_min * eff_focal)
    oy = float(uy_min * eff_focal)

    image_boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for k, boxes in norm_boxes.items():
        roi_list: list[tuple[int, int, int, int]] = []
        for bx0, by0, bx1, by1 in boxes:
            x0 = max(0, int(np.floor(bx0 * eff_focal - ox)) - 1)
            y0 = max(0, int(np.floor(by0 * eff_focal - oy)) - 1)
            x1 = min(canvas_w, int(np.ceil(bx1 * eff_focal - ox)) + 1)
            y1 = min(canvas_h, int(np.ceil(by1 * eff_focal - oy)) + 1)
            rw = x1 - x0
            rh = y1 - y0
            if rw > 0 and rh > 0:
                roi_list.append((x0, y0, rw, rh))
        image_boxes[k] = roi_list

    return {
        "canvas_size": (canvas_w, canvas_h),
        "scale": scale,
        "effective_focal": eff_focal,
        "origin": (ox, oy),
        "projection": projection,
        "is_360": is_360,
        "center_yaw": center_yaw,
        "r_center": r_center,
        "image_boxes": image_boxes,
    }


def warp_component_sparse(
    images: Sequence[np.ndarray] | Mapping[int, np.ndarray],
    component: Sequence[int],
    rotations: Mapping[int, np.ndarray],
    focal: float,
    projection: str = "spherical",
    max_canvas_dim: int | None = None,
    interpolation: int = cv2.INTER_LINEAR,
    erode_mask_px: int = 1,
) -> tuple[list[SparseLayer], tuple[int, int], dict[str, Any]]:
    """Warp component images into tight ROI-local SparseLayers via inverse projection.

    Never allocates a full-canvas buffer per image; memory is strictly
    O(sum of ROI areas). Output masks are strict uint8 ``{0, 255}``.
    """
    comp_list = list(dict.fromkeys(int(k) for k in component))
    shapes = {k: images[k].shape[:2] for k in comp_list}
    layout = estimate_canvas_layout(
        comp_list,
        rotations,
        shapes,
        focal,
        projection=projection,
        max_canvas_dim=max_canvas_dim,
    )

    canvas_w, canvas_h = layout["canvas_size"]
    eff_focal = float(layout["effective_focal"])
    ox, oy = layout["origin"]
    r_center = layout["r_center"]
    src_focal = float(focal)

    erode_px = max(0, int(erode_mask_px))
    erode_kernel = (
        np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8) if erode_px > 0 else None
    )

    layers: list[SparseLayer] = []
    for k in comp_list:
        img = images[k]
        hk, wk = img.shape[:2]
        rot_c = r_center @ np.asarray(rotations[k], dtype=np.float64).reshape(3, 3)
        rot_c_t = rot_c.T

        for x0, y0, rw, rh in layout["image_boxes"].get(k, ()):
            xs = (np.arange(x0, x0 + rw, dtype=np.float64) + ox) / eff_focal
            ys = (np.arange(y0, y0 + rh, dtype=np.float64) + oy) / eff_focal
            ux_grid, uy_grid = np.meshgrid(xs, ys)

            wx, wy, wz, domain_valid = _inverse_project_grid(ux_grid, uy_grid, projection)

            # Camera ray: x_cam = R^T @ X_world
            cx_ray = rot_c_t[0, 0] * wx + rot_c_t[0, 1] * wy + rot_c_t[0, 2] * wz
            cy_ray = rot_c_t[1, 0] * wx + rot_c_t[1, 1] * wy + rot_c_t[1, 2] * wz
            cz_ray = rot_c_t[2, 0] * wx + rot_c_t[2, 1] * wy + rot_c_t[2, 2] * wz

            front = domain_valid & (cz_ray > _CAM_Z_MIN)
            cz_safe = np.where(front, cz_ray, 1.0)

            map_x = np.where(front, src_focal * (cx_ray / cz_safe) + 0.5 * wk, -1.0)
            map_y = np.where(front, src_focal * (cy_ray / cz_safe) + 0.5 * hk, -1.0)

            in_bounds = (
                front
                & (map_x >= 0.0)
                & (map_x <= float(wk - 1))
                & (map_y >= 0.0)
                & (map_y <= float(hk - 1))
            )
            if not np.any(in_bounds):
                continue

            mask = np.where(in_bounds, np.uint8(255), np.uint8(0))
            if erode_kernel is not None:
                # borderValue=255 avoids shaving valid pixels along +-pi seam splits.
                mask = cv2.erode(
                    mask,
                    erode_kernel,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=255,
                )
            mask = np.where(mask > 0, np.uint8(255), np.uint8(0))

            nz_y, nz_x = np.nonzero(mask)
            if nz_y.size == 0:
                continue

            ty0 = int(nz_y.min())
            ty1 = int(nz_y.max()) + 1
            tx0 = int(nz_x.min())
            tx1 = int(nz_x.max()) + 1

            map_x_f32 = np.ascontiguousarray(map_x[ty0:ty1, tx0:tx1], dtype=np.float32)
            map_y_f32 = np.ascontiguousarray(map_y[ty0:ty1, tx0:tx1], dtype=np.float32)
            mask_trim = np.ascontiguousarray(mask[ty0:ty1, tx0:tx1])

            warped = cv2.remap(
                img,
                map_x_f32,
                map_y_f32,
                interpolation=interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped[mask_trim == 0] = 0

            layers.append(
                SparseLayer(
                    img_idx=k,
                    x=x0 + tx0,
                    y=y0 + ty0,
                    image=warped,
                    mask=mask_trim,
                )
            )

    meta = {
        "scale": float(layout["scale"]),
        "effective_focal": eff_focal,
        "origin": (float(ox), float(oy)),
        "projection": projection,
        "is_360": bool(layout["is_360"]),
        "center_yaw": float(layout["center_yaw"]),
    }
    return layers, (canvas_w, canvas_h), meta
