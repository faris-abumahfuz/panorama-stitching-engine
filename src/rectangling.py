from __future__ import annotations

import cv2
import numpy as np


def _to_valid_bool_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D mask array into a 2D boolean validity mask."""
    if mask.ndim == 3:
        return np.any(mask > 0, axis=2)
    if mask.ndim == 2:
        return mask > 0
    raise ValueError(f"Expected 2D or 3D mask array, got shape {mask.shape}")


def _smooth_1d(arr: np.ndarray, sigma: float, is_360: bool = False) -> np.ndarray:
    """1D Gaussian smooth with optional periodic horizontal wrapping for 360 panoramas."""
    if sigma <= 0.0 or arr.size <= 1:
        return arr.astype(np.float32, copy=True)

    ksize = max(5, int(round(sigma * 4.0)) | 1)
    if is_360:
        pad = ksize // 2
        padded = np.pad(arr.astype(np.float32), pad_width=pad, mode="wrap").reshape(1, -1)
        smoothed = cv2.GaussianBlur(
            padded, (ksize, 1), sigma, borderType=cv2.BORDER_REPLICATE
        ).ravel()
        return smoothed[pad : pad + arr.size].astype(np.float32, copy=False)

    return cv2.GaussianBlur(
        arr.astype(np.float32).reshape(1, -1),
        (ksize, 1),
        sigma,
        borderType=cv2.BORDER_REPLICATE,
    ).ravel()


def largest_inscribed_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """
    Exact O(W * H) largest axis-aligned rectangle of 100% valid pixels (`mask > 0`).

    Uses the classic monotonic increasing stack largest-rectangle-in-histogram
    algorithm per row over the active bounding box of the binary mask.

    Returns:
        `(x, y, w, h)` tuple in the coordinate frame of `mask`, or `(0, 0, 0, 0)`
        if the mask is empty or contains no valid pixels.
    """
    if mask is None or mask.size == 0:
        return (0, 0, 0, 0)

    valid = _to_valid_bool_mask(mask)
    valid_rows = np.any(valid, axis=1)
    if not valid_rows.any():
        return (0, 0, 0, 0)

    valid_cols = np.any(valid, axis=0)
    y0 = int(np.argmax(valid_rows))
    y1 = valid.shape[0] - int(np.argmax(valid_rows[::-1]))
    x0 = int(np.argmax(valid_cols))
    x1 = valid.shape[1] - int(np.argmax(valid_cols[::-1]))

    sub = valid[y0:y1, x0:x1]
    h, w = sub.shape

    row_h = np.zeros(w, dtype=np.int32)
    best_area = 0
    best_rect = (0, 0, 0, 0)

    for y in range(h):
        row = sub[y]
        row_h[row] += 1
        row_h[~row] = 0

        # Exact upper-bound prune: no rectangle ending at row y can exceed row_max * w
        row_max = int(row_h.max())
        if row_max == 0 or row_max * w <= best_area:
            continue

        heights = row_h.tolist()
        heights.append(0)  # Sentinel flushes remaining bars at x == w

        stack_pos: list[int] = []
        stack_h: list[int] = []

        for x, cur_h in enumerate(heights):
            start = x
            while stack_h and stack_h[-1] > cur_h:
                sh = stack_h.pop()
                sx = stack_pos.pop()
                width = x - sx
                area = sh * width
                if area > best_area:
                    best_area = area
                    best_rect = (sx, y - sh + 1, width, sh)
                start = sx
            if cur_h and (not stack_h or cur_h > stack_h[-1]):
                stack_pos.append(start)
                stack_h.append(cur_h)

    if best_area == 0:
        return (0, 0, 0, 0)

    bx, by, bw, bh = best_rect
    return (x0 + bx, y0 + by, bw, bh)


def crop_largest_rectangle(
    img: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """
    Zero-distortion crop to the largest axis-aligned rectangle of 100% valid pixels.

    If `mask` is None, derives a non-black mask safely (`np.any(img > 0, axis=2)`
    for multi-channel images, else `img > 0`).

    Returns:
        `(cropped_img, cropped_mask, (x, y, w, h))`.
    """
    if mask is None:
        valid = np.any(img > 0, axis=2) if img.ndim == 3 else (img > 0)
        full_mask = valid.astype(np.uint8) * 255
    else:
        if mask.shape[:2] != img.shape[:2]:
            raise ValueError(
                f"mask shape {mask.shape[:2]} does not match image shape {img.shape[:2]}"
            )
        full_mask = mask

    x, y, w, h = largest_inscribed_rectangle(full_mask)
    if w == 0 or h == 0:
        return img[0:0, 0:0].copy(), full_mask[0:0, 0:0].copy(), (0, 0, 0, 0)

    return (
        img[y : y + h, x : x + w].copy(),
        full_mask[y : y + h, x : x + w].copy(),
        (x, y, w, h),
    )


def rectify_panorama_edges(
    img: np.ndarray,
    smooth_sigma: float | None = None,
    max_stretch: float = 1.22,
    mask: np.ndarray | None = None,
    is_360: bool = False,
    return_mask: bool = False,
    auto_trim: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Gently levels wavy top/bottom panorama boundaries using strictly classical
    1D contour smoothing and inward-clamped vertical resampling, guaranteeing:
      - Zero black void pixels are pulled inward (contour is inward-clamped and
        inset inside valid column spans so even 4-tap INTER_CUBIC stays valid).
      - Valid dark pixels (e.g. night sky RGB=(1,1,1)) are preserved when `mask`
        is provided (luminance heuristic `gray > 2` is used only when `mask is None`).
      - Vertical stretch is honestly bounded by `max_stretch` without expanding
        sampling windows outside the valid mask.

    How `max_stretch` is enforced mathematically:
        Every column `x` is mapped strictly inside its safe valid span
        `[y_top_in[x], y_bot_in[x]]` of height `col_h[x]`. To keep local vertical
        stretch `out_h / col_h[x] <= max_stretch` without ever sampling outside
        the valid mask:
          - Nominal target height uses the 75th percentile of actual column heights
            (robust to tilted/sloped horizons).
          - When `auto_trim=True` and `is_360=False`, extreme tapered outer left/right
            tip columns shorter than `nominal_h / max_stretch` are trimmed.
          - `out_h` is then floored to `min(nominal_h, max_stretch * min_kept_h)`
            (for `auto_trim=True` or `is_360=True`, guaranteeing strict `<= max_stretch`
            across every column) or `min(nominal_h, max_stretch * p05_h)` when
            `auto_trim=False`.

    Args:
        img: Input panorama image (BGR, grayscale, or multi-channel).
        smooth_sigma: Gaussian smoothing sigma in pixels. If `None`, scales
            proportionally to bounding-box width: `max(4.0, 0.015 * bw)`.
        max_stretch: Maximum allowed vertical stretch factor (`>= 1.0`).
        mask: Optional explicit validity mask (`mask > 0` indicates valid pixels).
        is_360: If `True`, smooths contours with periodic horizontal wrapping and
            keeps full 360-degree width (no edge trimming).
        return_mask: If `True`, returns `(rectified_img, rectified_mask)`.
        auto_trim: If `True` (and not `is_360`), trims extreme tapered left/right
            tip columns whose height cannot meet `max_stretch`.

    Returns:
        Rectified image, or `(rectified_img, rectified_mask)` if `return_mask=True`.
    """
    max_stretch = max(1.0, float(max_stretch))

    if mask is not None:
        if mask.shape[:2] != img.shape[:2]:
            raise ValueError(
                f"mask shape {mask.shape[:2]} does not match image shape {img.shape[:2]}"
            )
        valid_full = _to_valid_bool_mask(mask)
        work_mask = valid_full.astype(np.uint8)
    else:
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            work_mask = (gray > 2).astype(np.uint8)
        else:
            work_mask = (img > 2).astype(np.uint8)
        valid_full = work_mask > 0

    valid_rows = np.any(valid_full, axis=1)
    if not valid_rows.any():
        return (img.copy(), (work_mask * 255)) if return_mask else img.copy()

    valid_cols = np.any(valid_full, axis=0)
    by = int(np.argmax(valid_rows))
    by_end = valid_full.shape[0] - int(np.argmax(valid_rows[::-1]))
    bx = int(np.argmax(valid_cols))
    bx_end = valid_full.shape[1] - int(np.argmax(valid_cols[::-1]))
    bw = bx_end - bx
    bh = by_end - by

    if bw < 20 or bh < 20:
        return (img.copy(), (work_mask * 255)) if return_mask else img.copy()

    sub_img = img[by:by_end, bx:bx_end]
    sub_mask = work_mask[by:by_end, bx:bx_end]
    sub_valid = sub_mask > 0

    # 1. Vectorized top y_top(x) and bottom y_bot(x) contour extraction
    col_has_valid = np.any(sub_valid, axis=0)
    y_top_raw = np.argmax(sub_valid, axis=0).astype(np.float32)
    y_bot_raw = (bh - 1 - np.argmax(sub_valid[::-1, :], axis=0)).astype(np.float32)

    if not np.all(col_has_valid):
        idx = np.arange(bw)
        prev_valid = np.maximum.accumulate(np.where(col_has_valid, idx, -1))
        next_valid = np.minimum.accumulate(np.where(col_has_valid, idx, bw)[::-1])[::-1]
        fill_idx = np.where(prev_valid >= 0, prev_valid, next_valid)
        y_top_raw = y_top_raw[fill_idx]
        y_bot_raw = y_bot_raw[fill_idx]

    # 2. Width-proportional contour smoothing (with periodic wrap for 360 panoramas)
    sigma = max(4.0, 0.015 * bw) if smooth_sigma is None else max(0.0, float(smooth_sigma))
    y_top_smooth = _smooth_1d(y_top_raw, sigma, is_360=is_360)
    y_bot_smooth = _smooth_1d(y_bot_raw, sigma, is_360=is_360)

    # 3. Safe inward clamp so concave bays and INTER_CUBIC taps never pull void pixels.
    #    For an integer coordinate y with INTER_CUBIC (4-tap support [floor(y)-1 .. floor(y)+2]),
    #    an inset of 1px at top and 2px at bottom guarantees all vertical taps lie inside
    #    [y_top_raw, y_bot_raw] whenever the boundary is interior to the bounding box.
    raw_h = y_bot_raw - y_top_raw
    top_pad = np.where((y_top_raw > 0) & (raw_h >= 6.0), 1.0, 0.0).astype(np.float32)
    bot_pad = np.where((y_bot_raw < bh - 1) & (raw_h >= 6.0), 2.0, 0.0).astype(np.float32)
    y_top_safe = y_top_raw + top_pad
    y_bot_safe = y_bot_raw - bot_pad

    y_top_in = np.clip(np.maximum(y_top_smooth, y_top_safe), y_top_safe, y_bot_safe)
    y_bot_in = np.clip(np.minimum(y_bot_smooth, y_bot_safe), y_top_in, y_bot_safe)
    col_h = y_bot_in - y_top_in

    # 4. Honestly enforce max_stretch without expanding outside valid bounds
    nominal_h = max(1.0, float(np.percentile(col_h, 75)))
    min_required_h = nominal_h / max_stretch

    x_start = 0
    x_end = bw
    if auto_trim and not is_360:
        while x_start < x_end and col_h[x_start] < min_required_h:
            x_start += 1
        while x_end > x_start and col_h[x_end - 1] < min_required_h:
            x_end -= 1
        if x_end - x_start < 1:
            x_start, x_end = 0, bw

    col_h_crop = col_h[x_start:x_end]
    y_top_crop = y_top_in[x_start:x_end]
    out_w = x_end - x_start

    if auto_trim or is_360:
        min_ref_h = float(np.min(col_h_crop))
    else:
        min_ref_h = float(np.percentile(col_h_crop, 5))

    target_h = min(nominal_h, max_stretch * min_ref_h)
    out_h = max(1, int(np.floor(target_h)))

    # Exact integer grid_x keeps Keys/Catmull-Rom cubic horizontal weights at [0, 1, 0, 0],
    # preventing horizontal neighbor taps from reading void pixels across steep curves.
    grid_x = np.broadcast_to(
        np.arange(out_w, dtype=np.float32)[None, :], (out_h, out_w)
    ).copy()
    v_norm = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    map_y = (y_top_crop[None, :] + v_norm * col_h_crop[None, :]).astype(np.float32)

    sub_img_crop = sub_img[:, x_start:x_end]
    rectified = cv2.remap(
        sub_img_crop,
        grid_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if return_mask:
        sub_mask_crop = sub_mask[:, x_start:x_end]
        rect_mask = cv2.remap(
            sub_mask_crop,
            grid_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rect_mask = (rect_mask > 0).astype(np.uint8) * 255
        return rectified, rect_mask

    return rectified


def inpaint_small_borders(
    img: np.ndarray,
    mask: np.ndarray,
    radius: int = 5,
    method: str = "telea",
    max_border_frac: float = 0.08,
) -> np.ndarray:
    """
    Classical OpenCV inpainting helper for small remaining corner slivers.

    Inpaints missing pixels (`mask == 0`) inside the active valid bounding box
    **only** when their area fraction is at most `max_border_frac`, avoiding
    blurry smudges on large empty bays.
    """
    if mask.shape[:2] != img.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape[:2]} does not match image shape {img.shape[:2]}"
        )

    method_key = method.lower()
    if method_key == "telea":
        flag = cv2.INPAINT_TELEA
    elif method_key == "ns":
        flag = cv2.INPAINT_NS
    else:
        raise ValueError(f"Unknown inpainting method {method!r}; expected 'telea' or 'ns'")

    valid = _to_valid_bool_mask(mask)
    valid_rows = np.any(valid, axis=1)
    if not valid_rows.any():
        return img.copy()

    valid_cols = np.any(valid, axis=0)
    by = int(np.argmax(valid_rows))
    by_end = valid.shape[0] - int(np.argmax(valid_rows[::-1]))
    bx = int(np.argmax(valid_cols))
    bx_end = valid.shape[1] - int(np.argmax(valid_cols[::-1]))

    sub_valid = valid[by:by_end, bx:bx_end]
    missing = ~sub_valid
    missing_count = int(missing.sum())
    if missing_count == 0:
        return img.copy()

    bbox_area = sub_valid.shape[0] * sub_valid.shape[1]
    if missing_count / bbox_area > max_border_frac:
        return img.copy()

    out = img.copy()
    inpaint_mask = missing.astype(np.uint8) * 255
    inpaint_radius = max(1, int(radius))
    out[by:by_end, bx:bx_end] = cv2.inpaint(
        out[by:by_end, bx:bx_end], inpaint_mask, inpaint_radius, flag
    )
    return out
