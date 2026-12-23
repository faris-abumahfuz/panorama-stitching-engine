"""Classical (non-ML) objective image processing quality evaluation metrics.

Designed for quantitative panorama stitching evaluation, ablation studies, and
course reports (e.g., Chained vs. Bundle Adjustment, Feather vs. Multi-Band,
Voronoi vs. DP Seam, Raw vs. Gain-Compensated, Crop vs. Rectangling).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np


def _to_gray_float64(img: np.ndarray) -> np.ndarray:
    """Converts a grayscale, BGR, or BGRA image to float64 luminance."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64, copy=False)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        bgr = arr[:, :, :3].astype(np.float64, copy=False)
        return 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
    raise ValueError(f"Expected 2D grayscale or 3D color image, got shape {arr.shape}.")


def _to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Converts a grayscale, BGR, or BGRA image to uint8 luminance in [0, 255]."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = _to_gray_float64(arr)
    return np.clip(np.rint(gray), 0.0, 255.0).astype(np.uint8)


def _to_bgr_float32_unit(img: np.ndarray) -> np.ndarray:
    """Converts an image to 3-channel BGR float32 scaled to [0.0, 1.0]."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        bgr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        bgr = arr[:, :, :3]
    else:
        raise ValueError(f"Expected 2D grayscale or 3D color image, got shape {arr.shape}.")
    return np.clip(bgr.astype(np.float32, copy=False) / 255.0, 0.0, 1.0)


def _resolve_mask(shape: tuple[int, int], mask: np.ndarray | None) -> np.ndarray:
    """Returns a validated boolean (H, W) mask."""
    h, w = shape
    if mask is None:
        return np.ones((h, w), dtype=bool)
    m = np.asarray(mask)
    if m.ndim != 2 or m.shape != (h, w):
        raise ValueError(f"Mask shape {m.shape} does not match image shape {(h, w)}.")
    return m > 0


def _erode_bool_mask(mask_bool: np.ndarray, kernel_size: int) -> np.ndarray:
    """Erodes a boolean mask with zero-padded borders so windows stay strictly valid."""
    if kernel_size <= 1:
        return mask_bool
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    eroded = cv2.erode(
        mask_bool.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return eroded > 0


def _to_json_safe(value: Any) -> Any:
    """Recursively converts NumPy scalars and arrays to JSON-serializable Python types."""
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _lookup_gain(gains: Any, img_idx: int) -> Any:
    """Retrieves the optional gain for a given image index."""
    if gains is None:
        return None
    if isinstance(gains, Mapping):
        return gains.get(img_idx)
    if isinstance(gains, (Sequence, np.ndarray)):
        idx = int(img_idx)
        if 0 <= idx < len(gains):
            return gains[idx]
    return None


def _apply_gain(img: np.ndarray, gain: Any) -> np.ndarray:
    """Applies a scalar or per-channel gain factor to an image in [0, 255] float32."""
    arr = np.asarray(img, dtype=np.float32)
    if gain is None:
        return arr
    g = np.asarray(gain, dtype=np.float32)
    if g.ndim == 0:
        scaled = arr * float(g)
    elif g.ndim == 1 and arr.ndim == 3 and g.size == arr.shape[2]:
        scaled = arr * g.reshape(1, 1, -1)
    else:
        raise ValueError(f"Incompatible gain shape {g.shape} for image shape {arr.shape}.")
    return np.clip(scaled, 0.0, 255.0)


def compute_psnr(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: np.ndarray | None = None,
    data_range: float = 255.0,
) -> float:
    """Computes Peak Signal-to-Noise Ratio (dB) over valid mask pixels.

    Returns ``float('inf')`` when MSE is zero and ``0.0`` when the mask is empty.
    """
    a = np.asarray(img1, dtype=np.float64)
    b = np.asarray(img2, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} and {b.shape}.")
    if a.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D images, got shape {a.shape}.")

    valid = _resolve_mask(a.shape[:2], mask)
    if not np.any(valid):
        return 0.0

    diff = a[valid] - b[valid]
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((float(data_range) ** 2) / mse))


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: np.ndarray | None = None,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Computes exact Wang et al. (2004, IEEE TIP) SSIM on grayscale luminance.

    Uses a Gaussian window with ``C1 = (0.01 * 255)^2`` and ``C2 = (0.03 * 255)^2``.
    Averages over the eroded ``mask > 0`` region so boundary/masked pixels do not
    contaminate the Gaussian window response.
    """
    if win_size < 3 or win_size % 2 == 0:
        raise ValueError(f"win_size must be an odd integer >= 3, got {win_size}.")

    g1 = _to_gray_float64(img1)
    g2 = _to_gray_float64(img2)
    if g1.shape != g2.shape:
        raise ValueError(f"Image shapes must match, got {g1.shape} and {g2.shape}.")

    valid = _resolve_mask(g1.shape, mask)
    if not np.any(valid):
        return 0.0

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ksize = (win_size, win_size)
    border = cv2.BORDER_REFLECT_101

    mu1 = cv2.GaussianBlur(g1, ksize, sigmaX=sigma, sigmaY=sigma, borderType=border)
    mu2 = cv2.GaussianBlur(g2, ksize, sigmaX=sigma, sigmaY=sigma, borderType=border)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(
        0.0,
        cv2.GaussianBlur(g1 * g1, ksize, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu1_sq,
    )
    sigma2_sq = np.maximum(
        0.0,
        cv2.GaussianBlur(g2 * g2, ksize, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu2_sq,
    )
    sigma12 = cv2.GaussianBlur(g1 * g2, ksize, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den

    eroded = _erode_bool_mask(valid, win_size)
    eval_mask = eroded if np.any(eroded) else valid
    return float(np.mean(ssim_map[eval_mask]))


def compute_delta_e_cie76(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Computes mean CIE 1976 color difference (ΔE76) in float CIE L*a*b* space.

    Converts BGR inputs to float32 ``[0, 1]`` prior to ``cv2.COLOR_BGR2Lab`` so
    that ``L*`` spans ``[0, 100]`` and ``a*, b*`` span ``[-127, 127]``.
    """
    a_bgr = _to_bgr_float32_unit(img1)
    b_bgr = _to_bgr_float32_unit(img2)
    if a_bgr.shape != b_bgr.shape:
        raise ValueError(f"Image shapes must match, got {a_bgr.shape} and {b_bgr.shape}.")

    valid = _resolve_mask(a_bgr.shape[:2], mask)
    if not np.any(valid):
        return 0.0

    lab1 = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2Lab)
    lab2 = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2Lab)

    diff = lab1[valid].astype(np.float64) - lab2[valid].astype(np.float64)
    delta_e = np.sqrt(np.sum(diff * diff, axis=1))
    return float(np.mean(delta_e))


def compute_sharpness(
    img: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Computes classical focus/blur/ghosting sharpness indicators inside an eroded mask.

    Returns a dictionary containing:
    - ``laplacian_var``: variance of the 3x3 Laplacian response.
    - ``tenengrad``: mean squared 3x3 Sobel gradient magnitude (Gx^2 + Gy^2).
    """
    gray = _to_gray_float64(img)
    valid = _resolve_mask(gray.shape, mask)
    if not np.any(valid):
        return {"laplacian_var": 0.0, "tenengrad": 0.0}

    eroded = _erode_bool_mask(valid, 3)
    eval_mask = eroded if np.any(eroded) else valid

    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    lap_var = float(np.var(lap[eval_mask]))
    tenengrad = float(np.mean(gx[eval_mask] ** 2 + gy[eval_mask] ** 2))
    return {"laplacian_var": lap_var, "tenengrad": tenengrad}


def compute_entropy(
    img: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Computes Shannon entropy H = -sum(p * log2(p)) of the grayscale histogram."""
    gray_u8 = _to_gray_uint8(img)
    valid = _resolve_mask(gray_u8.shape, mask)
    if not np.any(valid):
        return 0.0

    hist = np.bincount(gray_u8[valid], minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0

    probs = hist[hist > 0.0] / total
    return float(-np.sum(probs * np.log2(probs)))


def evaluate_overlaps(
    layers: Sequence[Any],
    gains: Any = None,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Evaluates photometric and structural consistency across overlapping layer pairs.

    Expects ``SparseLayer``-like objects exposing ``.img_idx``, ``.x``, ``.y``,
    ``.image``, and ``.mask``. Both masks are eroded by 2 px and overlaps smaller
    than 100 pixels are skipped.
    """
    layer_list = list(layers)
    n_layers = len(layer_list)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    candidates: list[tuple[int, int, int, int, int, int, int]] = []
    for i in range(n_layers):
        la = layer_list[i]
        ax1, ay1 = int(la.x), int(la.y)
        ah, aw = la.image.shape[:2]
        ax2, ay2 = ax1 + aw, ay1 + ah

        for j in range(i + 1, n_layers):
            lb = layer_list[j]
            if la.img_idx == lb.img_idx:
                continue

            bx1, by1 = int(lb.x), int(lb.y)
            bh, bw = lb.image.shape[:2]
            bx2, by2 = bx1 + bw, by1 + bh

            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            ma = (la.mask[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1] > 0).astype(np.uint8)
            mb = (lb.mask[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1] > 0).astype(np.uint8)
            ma_e = cv2.erode(ma, erode_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            mb_e = cv2.erode(mb, erode_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            overlap_px = int(np.count_nonzero((ma_e > 0) & (mb_e > 0)))
            if overlap_px < 100:
                continue

            candidates.append((overlap_px, i, j, ix1, iy1, ix2, iy2))

    if max_pairs is not None:
        limit = max(0, int(max_pairs))
        candidates.sort(key=lambda item: item[0], reverse=True)
        candidates = candidates[:limit]

    pairs: list[dict[str, Any]] = []
    for _overlap_px, i, j, ix1, iy1, ix2, iy2 in candidates:
        la = layer_list[i]
        lb = layer_list[j]
        ax1, ay1 = int(la.x), int(la.y)
        bx1, by1 = int(lb.x), int(lb.y)

        ma = (la.mask[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1] > 0).astype(np.uint8)
        mb = (lb.mask[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1] > 0).astype(np.uint8)
        ma_e = cv2.erode(ma, erode_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        mb_e = cv2.erode(mb, erode_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        overlap = (ma_e > 0) & (mb_e > 0)
        overlap_px = int(np.count_nonzero(overlap))

        sub_a = _apply_gain(
            la.image[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1],
            _lookup_gain(gains, la.img_idx),
        )
        sub_b = _apply_gain(
            lb.image[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1],
            _lookup_gain(gains, lb.img_idx),
        )

        diff = sub_a[overlap].astype(np.float64) - sub_b[overlap].astype(np.float64)
        rmse = float(np.sqrt(np.mean(diff * diff)))
        psnr = compute_psnr(sub_a, sub_b, overlap)
        ssim = compute_ssim(sub_a, sub_b, overlap)
        delta_e76 = compute_delta_e_cie76(sub_a, sub_b, overlap)

        pairs.append(
            {
                "img_a": int(la.img_idx),
                "img_b": int(lb.img_idx),
                "overlap_px": overlap_px,
                "psnr": psnr,
                "rmse": rmse,
                "ssim": ssim,
                "delta_e76": delta_e76,
            }
        )

    if not pairs:
        return {
            "mean_psnr": 0.0,
            "mean_rmse": 0.0,
            "mean_ssim": 0.0,
            "mean_delta_e": 0.0,
            "n_pairs": 0,
            "pairs": [],
        }

    return {
        "mean_psnr": float(np.mean([p["psnr"] for p in pairs])),
        "mean_rmse": float(np.mean([p["rmse"] for p in pairs])),
        "mean_ssim": float(np.mean([p["ssim"] for p in pairs])),
        "mean_delta_e": float(np.mean([p["delta_e76"] for p in pairs])),
        "n_pairs": len(pairs),
        "pairs": pairs,
    }


def seam_masks_to_label_map(
    layers: Sequence[Any] | None,
    seam_masks: np.ndarray | Mapping[int, Any] | Sequence[Any],
    canvas_shape: tuple[int, int],
) -> np.ndarray:
    """Normalizes a label map or per-layer seam masks into an ``(H, W)`` int32 label map.

    Void pixels are assigned ``-1`` and owned pixels receive their layer index.
    """
    h, w = int(canvas_shape[0]), int(canvas_shape[1])

    if isinstance(seam_masks, np.ndarray) and seam_masks.ndim == 2:
        if seam_masks.shape != (h, w):
            raise ValueError(
                f"Label map shape {seam_masks.shape} does not match canvas shape {(h, w)}."
            )
        return seam_masks.astype(np.int32, copy=False)

    label_map = np.full((h, w), -1, dtype=np.int32)
    layer_list = list(layers) if layers is not None else []

    if isinstance(seam_masks, Mapping):
        items = seam_masks.items()
    else:
        items = enumerate(seam_masks)

    for raw_idx, entry in items:
        layer_idx = int(raw_idx)
        if isinstance(entry, tuple) and len(entry) == 3:
            ox, oy, mask = int(entry[0]), int(entry[1]), np.asarray(entry[2])
        else:
            mask = np.asarray(entry)
            if mask.shape == (h, w):
                ox, oy = 0, 0
            elif 0 <= layer_idx < len(layer_list):
                ox, oy = int(layer_list[layer_idx].x), int(layer_list[layer_idx].y)
            else:
                raise ValueError(
                    f"Cannot determine offset for seam mask {layer_idx} with shape {mask.shape}."
                )

        if mask.ndim != 2:
            raise ValueError(f"Expected 2D seam mask for layer {layer_idx}, got shape {mask.shape}.")

        mh, mw = mask.shape
        x1 = max(0, ox)
        y1 = max(0, oy)
        x2 = min(w, ox + mw)
        y2 = min(h, oy + mh)
        if x2 <= x1 or y2 <= y1:
            continue

        sub_mask = mask[y1 - oy : y2 - oy, x1 - ox : x2 - ox] > 0
        roi = label_map[y1:y2, x1:x2]
        roi[sub_mask] = layer_idx

    return label_map


def _sample_layer_gray(
    layer_grays: list[np.ndarray],
    layer_origins: list[tuple[int, int]],
    label: int,
    ys: np.ndarray,
    xs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Samples grayscale intensities for a single layer at canvas coordinates (ys, xs)."""
    if not (0 <= label < len(layer_grays)):
        return np.zeros(len(ys), dtype=bool), np.zeros(len(ys), dtype=np.float64)

    gray = layer_grays[label]
    ox, oy = layer_origins[label]
    ly = ys - oy
    lx = xs - ox
    lh, lw = gray.shape
    in_bounds = (ly >= 0) & (ly < lh) & (lx >= 0) & (lx < lw)

    vals = np.zeros(len(ys), dtype=np.float64)
    if np.any(in_bounds):
        vals[in_bounds] = gray[ly[in_bounds], lx[in_bounds]]
    return in_bounds, vals


def evaluate_seam_discontinuity(
    layers: Sequence[Any] | None,
    seam_masks: np.ndarray | Mapping[int, Any] | Sequence[Any],
    canvas: np.ndarray,
) -> dict[str, Any]:
    """Evaluates visibility of seam transitions between adjacent owned layers.

    Compares the mean canvas gradient magnitude across seam pixels against the
    median gradient magnitude of interior non-seam pixels (``seam_grad_ratio``;
    ideal is ``~1.0``, higher values indicate visible cut lines), and reports
    the mean/max absolute intensity jump ``|I_a - I_b|`` across transitions.
    """
    h, w = canvas.shape[:2]
    label_map = seam_masks_to_label_map(layers, seam_masks, (h, w))

    a_h = label_map[:, :-1]
    b_h = label_map[:, 1:]
    h_seam = (a_h >= 0) & (b_h >= 0) & (a_h != b_h)

    a_v = label_map[:-1, :]
    b_v = label_map[1:, :]
    v_seam = (a_v >= 0) & (b_v >= 0) & (a_v != b_v)

    seam_px_mask = np.zeros((h, w), dtype=bool)
    seam_px_mask[:, :-1] |= h_seam
    seam_px_mask[:, 1:] |= h_seam
    seam_px_mask[:-1, :] |= v_seam
    seam_px_mask[1:, :] |= v_seam

    seam_px = int(np.count_nonzero(seam_px_mask))
    n_transitions = int(np.count_nonzero(h_seam) + np.count_nonzero(v_seam))

    if seam_px == 0 or n_transitions == 0:
        return {
            "seam_px": 0,
            "n_transitions": 0,
            "mean_intensity_jump": 0.0,
            "max_intensity_jump": 0.0,
            "seam_grad_mean": 0.0,
            "interior_grad_median": 0.0,
            "seam_grad_ratio": 1.0,
        }

    gray_canvas = _to_gray_float64(canvas)
    gx = cv2.Sobel(gray_canvas, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_canvas, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    valid = label_map >= 0
    eroded_valid = _erode_bool_mask(valid, 3)
    interior = eroded_valid & (~seam_px_mask)

    seam_grad_mean = float(np.mean(grad_mag[seam_px_mask]))
    if np.any(interior):
        interior_grad_median = float(np.median(grad_mag[interior]))
    else:
        interior_grad_median = float(np.median(grad_mag[valid]))

    if interior_grad_median > 1e-6:
        seam_grad_ratio = seam_grad_mean / interior_grad_median
    else:
        seam_grad_ratio = 1.0 if seam_grad_mean <= 1e-6 else seam_grad_mean

    hy, hx = np.nonzero(h_seam)
    vy, vx = np.nonzero(v_seam)
    y1 = np.concatenate([hy, vy])
    x1 = np.concatenate([hx, vx])
    y2 = np.concatenate([hy, vy + 1])
    x2 = np.concatenate([hx + 1, vx])
    l1 = np.concatenate([a_h[hy, hx], a_v[vy, vx]])
    l2 = np.concatenate([b_h[hy, hx], b_v[vy, vx]])

    jumps_list: list[np.ndarray] = []
    if layers is not None and len(layers) > 0:
        layer_list = list(layers)
        layer_grays = [_to_gray_float64(layer.image) for layer in layer_list]
        layer_origins = [(int(layer.x), int(layer.y)) for layer in layer_list]

        unique_labels = np.unique(np.concatenate([l1, l2]))
        for la_id in unique_labels:
            mask_a = l1 == la_id
            if not np.any(mask_a):
                continue
            ok_a, val_a = _sample_layer_gray(
                layer_grays, layer_origins, int(la_id), y1[mask_a], x1[mask_a]
            )
            sub_l2 = l2[mask_a]
            sub_y2 = y2[mask_a]
            sub_x2 = x2[mask_a]
            for lb_id in np.unique(sub_l2):
                mask_b = sub_l2 == lb_id
                ok_b, val_b = _sample_layer_gray(
                    layer_grays, layer_origins, int(lb_id), sub_y2[mask_b], sub_x2[mask_b]
                )
                both_ok = ok_a[mask_b] & ok_b
                if np.any(both_ok):
                    jumps_list.append(np.abs(val_a[mask_b][both_ok] - val_b[both_ok]))

    if jumps_list:
        all_jumps = np.concatenate(jumps_list)
        mean_jump = float(np.mean(all_jumps))
        max_jump = float(np.max(all_jumps))
    else:
        canvas_jumps = np.abs(gray_canvas[y1, x1] - gray_canvas[y2, x2])
        mean_jump = float(np.mean(canvas_jumps))
        max_jump = float(np.max(canvas_jumps))

    return {
        "seam_px": seam_px,
        "n_transitions": n_transitions,
        "mean_intensity_jump": mean_jump,
        "max_intensity_jump": max_jump,
        "seam_grad_mean": seam_grad_mean,
        "interior_grad_median": interior_grad_median,
        "seam_grad_ratio": float(seam_grad_ratio),
    }


def evaluate_panorama(
    canvas: np.ndarray,
    mask: np.ndarray | None = None,
    layers: Sequence[Any] | None = None,
    label_map: np.ndarray | Mapping[int, Any] | Sequence[Any] | None = None,
    ba_stats: Mapping[str, Any] | None = None,
    runtime_s: float | None = None,
) -> dict[str, Any]:
    """Computes a comprehensive, JSON-serializable classical quality report."""
    arr = np.asarray(canvas)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D canvas image, got shape {arr.shape}.")

    h, w = arr.shape[:2]
    total_px = h * w

    report: dict[str, Any] = {
        "width": int(w),
        "height": int(h),
    }

    if mask is not None:
        valid = _resolve_mask((h, w), mask)
        valid_px = int(np.count_nonzero(valid))
        report["valid_area_pct"] = float(100.0 * valid_px / total_px) if total_px > 0 else 0.0
    else:
        valid = None
        report["valid_area_pct"] = 100.0 if total_px > 0 else 0.0

    report["sharpness"] = compute_sharpness(arr, mask=mask)
    report["entropy"] = compute_entropy(arr, mask=mask)

    if valid is not None:
        nonzero = np.any(arr > 0, axis=2) if arr.ndim == 3 else (arr > 0)
        leaked_px = int(np.count_nonzero((~valid) & nonzero))
        report["background_leakage_pct"] = (
            float(100.0 * leaked_px / total_px) if total_px > 0 else 0.0
        )

    if layers is not None:
        report["overlaps"] = evaluate_overlaps(layers)

    if layers is not None and label_map is not None:
        report["seam"] = evaluate_seam_discontinuity(layers, label_map, arr)

    if ba_stats is not None:
        report["geometry"] = _to_json_safe(ba_stats)

    if runtime_s is not None:
        report["runtime_s"] = float(runtime_s)

    return _to_json_safe(report)


def _fmt_float(value: Any, precision: int = 3, suffix: str = "") -> str:
    val = float(value)
    if np.isinf(val):
        return f"inf{suffix}" if val > 0 else f"-inf{suffix}"
    if np.isnan(val):
        return "nan"
    return f"{val:.{precision}f}{suffix}"


def format_metrics_report(report: Mapping[str, Any]) -> str:
    """Formats a metrics report dictionary into a crisp human-readable table."""
    lines: list[str] = []
    width = 62
    rule = "=" * width
    sep = "-" * width

    def add_row(label: str, value: str) -> None:
        lines.append(f"  {label:<30} {value:>27}")

    lines.append(rule)
    lines.append(f"{'Panorama Quality Metrics Report (Classical)':^{width}}")
    lines.append(rule)

    lines.append("[Canvas]")
    if "width" in report and "height" in report:
        add_row("Dimensions", f"{report['width']} x {report['height']} px")
    if "valid_area_pct" in report:
        add_row("Valid Area", _fmt_float(report["valid_area_pct"], 2, " %"))
    if "background_leakage_pct" in report:
        add_row("Background Leakage", _fmt_float(report["background_leakage_pct"], 4, " %"))
    if "runtime_s" in report:
        add_row("Runtime", _fmt_float(report["runtime_s"], 3, " s"))

    lines.append(sep)
    lines.append("[Intrinsic Quality]")
    sharp = report.get("sharpness")
    if isinstance(sharp, Mapping):
        if "laplacian_var" in sharp:
            add_row("Sharpness (Laplacian Var)", _fmt_float(sharp["laplacian_var"], 2))
        if "tenengrad" in sharp:
            add_row("Sharpness (Tenengrad)", _fmt_float(sharp["tenengrad"], 2))
    if "entropy" in report:
        add_row("Entropy (Shannon)", _fmt_float(report["entropy"], 3, " bits"))

    overlaps = report.get("overlaps")
    if isinstance(overlaps, Mapping):
        lines.append(sep)
        lines.append("[Pairwise Overlaps]")
        add_row("Pairs Evaluated", str(overlaps.get("n_pairs", 0)))
        if overlaps.get("n_pairs", 0) > 0:
            add_row("Mean PSNR", _fmt_float(overlaps["mean_psnr"], 2, " dB"))
            add_row("Mean RMSE", _fmt_float(overlaps["mean_rmse"], 3))
            add_row("Mean SSIM", _fmt_float(overlaps["mean_ssim"], 4))
            add_row("Mean CIE ΔE76", _fmt_float(overlaps["mean_delta_e"], 3))

    seam = report.get("seam")
    if isinstance(seam, Mapping):
        lines.append(sep)
        lines.append("[Seam Discontinuity]")
        add_row("Seam Pixels", str(seam.get("seam_px", 0)))
        add_row("Transitions", str(seam.get("n_transitions", 0)))
        add_row("Mean Intensity Jump", _fmt_float(seam.get("mean_intensity_jump", 0.0), 3))
        add_row("Max Intensity Jump", _fmt_float(seam.get("max_intensity_jump", 0.0), 3))
        add_row("Seam Grad Mean", _fmt_float(seam.get("seam_grad_mean", 0.0), 3))
        add_row("Interior Grad Median", _fmt_float(seam.get("interior_grad_median", 0.0), 3))
        add_row("Seam Grad Ratio (ideal ~1.0)", _fmt_float(seam.get("seam_grad_ratio", 1.0), 3))

    geometry = report.get("geometry")
    if isinstance(geometry, Mapping) and geometry:
        lines.append(sep)
        lines.append("[Geometry / Bundle Adjustment]")
        for key, val in geometry.items():
            label = str(key).replace("_", " ").title()
            if isinstance(val, bool):
                val_str = str(val)
            elif isinstance(val, float):
                val_str = _fmt_float(val, 4)
            else:
                val_str = str(val)
            add_row(label[:30], val_str)

    lines.append(rule)
    return "\n".join(lines)
