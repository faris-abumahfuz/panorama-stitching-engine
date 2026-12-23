import cv2
import numpy as np

_ANGLE_LIMIT = np.pi / 2.0 - 1e-3
_STEREO_LIMIT = 2.0 - 1e-3


def _validate_projection_params(focal_length: float, mode: int) -> None:
    if mode not in (0, 1, 2, 3, 4):
        raise ValueError(f"Unsupported projection mode: {mode}. Expected one of 0, 1, 2, 3, 4.")
    if not np.isfinite(focal_length) or focal_length <= 0:
        raise ValueError(f"focal_length must be positive and finite, got {focal_length}.")


def _inverse_project_coords(
    x_p: np.ndarray,
    y_p: np.ndarray,
    cx: float,
    cy: float,
    focal_length: float,
    mode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maps projected coordinates back into source pixel coordinates with domain guards."""
    if mode == 0:
        return x_p.astype(np.float32), y_p.astype(np.float32), np.ones(x_p.shape, dtype=bool)

    u = (x_p - cx) / focal_length
    v = (y_p - cy) / focal_length

    if mode == 1:  # Cylindrical Outward (Convex / Barrel)
        domain_valid = np.abs(u) < _ANGLE_LIMIT
        u_safe = np.where(domain_valid, u, 0.0)
        map_x = focal_length * np.tan(u_safe) + cx
        map_y = focal_length * (v / np.cos(u_safe)) + cy
    elif mode == 2:  # Cylindrical Inward (Concave Ribbon)
        domain_valid = np.abs(u) < _ANGLE_LIMIT
        u_safe = np.where(domain_valid, u, 0.0)
        map_x = focal_length * np.tan(u_safe) + cx
        map_y = focal_length * (v * np.cos(u_safe)) + cy
    elif mode == 3:  # Spherical
        domain_valid = (np.abs(u) < _ANGLE_LIMIT) & (np.abs(v) < _ANGLE_LIMIT)
        u_safe = np.where(domain_valid, u, 0.0)
        v_safe = np.where(domain_valid, v, 0.0)
        map_x = focal_length * np.tan(u_safe) + cx
        map_y = focal_length * (np.tan(v_safe) / np.cos(u_safe)) + cy
    else:  # mode == 4: Stereographic (Circular)
        r_p = np.hypot(u, v)
        domain_valid = r_p < _STEREO_LIMIT
        r_safe = np.where(domain_valid, r_p, 0.0)
        theta = 2.0 * np.arctan(0.5 * r_safe)
        tan_theta = np.tan(theta)
        scale = np.ones_like(r_safe)
        np.divide(tan_theta, r_safe, out=scale, where=domain_valid & (r_safe > 1e-6))
        map_x = focal_length * u * scale + cx
        map_y = focal_length * v * scale + cy

    return map_x.astype(np.float32), map_y.astype(np.float32), domain_valid


def project_points(pts: np.ndarray, img_shape: tuple[int, int], focal_length: float, mode: int) -> np.ndarray:
    """Analytically maps 2D keypoint coordinates into the target projection."""
    _validate_projection_params(focal_length, mode)
    if mode == 0 or len(pts) == 0:
        return np.asarray(pts, dtype=np.float32).copy()

    pts_arr = np.asarray(pts, dtype=np.float64)
    h, w = img_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    x = pts_arr[:, 0] - cx
    y = pts_arr[:, 1] - cy

    if mode == 1:  # Cylindrical Outward (Convex / Barrel)
        x_p = focal_length * np.arctan2(x, focal_length) + cx
        y_p = focal_length * (y / np.hypot(x, focal_length)) + cy
    elif mode == 2:  # Cylindrical Inward (Concave Ribbon)
        x_p = focal_length * np.arctan2(x, focal_length) + cx
        y_p = y * (np.hypot(x, focal_length) / focal_length) + cy
    elif mode == 3:  # Spherical
        x_p = focal_length * np.arctan2(x, focal_length) + cx
        y_p = focal_length * np.arctan2(y, np.hypot(x, focal_length)) + cy
    else:  # mode == 4: Stereographic (Circular)
        u, v = x / focal_length, y / focal_length
        r = np.hypot(u, v)
        theta = np.arctan(r)
        r_p = 2.0 * np.tan(0.5 * theta)
        scale = np.ones_like(r)
        np.divide(r_p, r, out=scale, where=r > 1e-6)
        x_p = focal_length * u * scale + cx
        y_p = focal_length * v * scale + cy

    return np.column_stack([x_p, y_p]).astype(np.float32)


def project_image(img: np.ndarray, focal_length: float, mode: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """C++-accelerated inverse projection via cv2.remap."""
    _validate_projection_params(focal_length, mode)
    h, w = img.shape[:2]
    if mode == 0:
        return img.copy(), np.full((h, w), 255, dtype=np.uint8)

    cx, cy = w / 2.0, h / 2.0
    y_i, x_i = np.indices((h, w), dtype=np.float32)
    map_x, map_y, domain_valid = _inverse_project_coords(x_i, y_i, cx, cy, focal_length, mode)

    valid = (
        domain_valid
        & np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= w - 1)
        & (map_y >= 0.0)
        & (map_y <= h - 1)
    )
    map_x = np.where(valid, map_x, -1.0).astype(np.float32, copy=False)
    map_y = np.where(valid, map_y, -1.0).astype(np.float32, copy=False)

    warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = np.where(valid, 255, 0).astype(np.uint8)
    return warped, mask


def project_image_roi_with_homography(
    img: np.ndarray,
    H: np.ndarray,
    dst_origin: tuple[int, int],
    dst_size: tuple[int, int],
    focal_length: float,
    mode: int = 1,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass inverse warp from a destination canvas ROI through H^-1 and inverse projection.

    Eliminates double resampling blur and returns a strict binary 0/255 uint8 mask.
    """
    _validate_projection_params(focal_length, mode)
    h, w = img.shape[:2]
    x0, y0 = dst_origin
    rw, rh = int(dst_size[0]), int(dst_size[1])
    if rw <= 0 or rh <= 0:
        empty_shape = (max(rh, 0), max(rw, 0)) + img.shape[2:]
        return np.empty(empty_shape, dtype=img.dtype), np.empty((max(rh, 0), max(rw, 0)), dtype=np.uint8)

    H64 = np.asarray(H, dtype=np.float64)
    if H64.shape != (3, 3) or not np.all(np.isfinite(H64)):
        raise ValueError("Homography H must be a finite 3x3 matrix.")
    frob = float(np.linalg.norm(H64))
    if frob < 1e-12 or abs(float(np.linalg.det(H64 / frob))) < 1e-12:
        raise ValueError("Homography H is singular or degenerate.")

    cx, cy = w / 2.0, h / 2.0
    # Ensure H_inv shares positive chirality with the image center under H.
    w_center = H64[2, 0] * cx + H64[2, 1] * cy + H64[2, 2]
    H_inv = np.linalg.inv(H64)
    if w_center < 0.0:
        H_inv = -H_inv

    xs = np.arange(rw, dtype=np.float64) + float(x0)
    ys = np.arange(rh, dtype=np.float64) + float(y0)

    X_num = H_inv[0, 0] * xs[None, :] + H_inv[0, 1] * ys[:, None] + H_inv[0, 2]
    Y_num = H_inv[1, 0] * xs[None, :] + H_inv[1, 1] * ys[:, None] + H_inv[1, 2]
    W_den = H_inv[2, 0] * xs[None, :] + H_inv[2, 1] * ys[:, None] + H_inv[2, 2]

    denom_valid = W_den > 1e-8
    safe_W = np.where(denom_valid, W_den, 1.0)
    x_p = X_num / safe_W
    y_p = Y_num / safe_W

    map_x, map_y, domain_valid = _inverse_project_coords(x_p, y_p, cx, cy, focal_length, mode)
    valid = (
        denom_valid
        & domain_valid
        & np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= w - 1)
        & (map_y >= 0.0)
        & (map_y <= h - 1)
    )
    map_x = np.where(valid, map_x, -1.0).astype(np.float32, copy=False)
    map_y = np.where(valid, map_y, -1.0).astype(np.float32, copy=False)

    warped_roi = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
    )
    mask = np.where(valid, 255, 0).astype(np.uint8)
    return warped_roi, mask


def cylindrical_warp(img: np.ndarray, focal_length: float) -> tuple[np.ndarray, np.ndarray]:
    return project_image(img, focal_length, mode=1)