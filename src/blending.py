"""Classical (non-ML) photometry, seam finding, and multi-band blending.

Implements:
- Pairwise legacy API: ``match_exposure``, ``alpha_blend``, ``multiband_blend``
- Global gain compensation: ``compute_global_gains``, ``apply_gains``
  (Brown & Lowe 2007, Sec. 4, solved in linearized sRGB across all overlaps)
- Optimal seam finding: ``compute_seam_masks``
  (Voronoi distance transform or Davis 1998 / Efros & Freeman 2001 DP cut)
- N-way sparse-layer blending: ``feather_blend_layers``, ``multiband_blend_layers``
  (single global mask-normalized Laplacian pyramid accumulator, Burt & Adelson 1983)

No ``cv2.Stitcher`` or ``cv2.detail.*`` blenders/seam-finders/compensators are used.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import cv2
import numpy as np

# Burt & Adelson (1983) 5-tap separable binomial kernel: [1, 4, 6, 4, 1] / 16
_PYR_KERNEL_DOWN = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
_PYR_KERNEL_UP = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) * (2.0 / 16.0)
_PYR_EPS = 1e-6

# Exact IEC 61966-2-1 sRGB -> linear LUT for uint8 values [0..255]
_u = np.arange(256, dtype=np.float64) / 255.0
_SRGB_TO_LINEAR_LUT = np.where(
    _u <= 0.04045,
    _u / 12.92,
    np.power((_u + 0.055) / 1.055, 2.4),
).astype(np.float32)
del _u

_ERODE_K3 = np.ones((3, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _linear_to_srgb_uint8(linear: np.ndarray) -> np.ndarray:
    """Encode linear RGB in [0, 1] (clipped) back to uint8 sRGB."""
    y = np.clip(linear, 0.0, 1.0)
    srgb = np.where(
        y <= 0.0031308,
        y * 12.92,
        1.055 * np.power(np.maximum(y, 0.0), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _layer_bbox_intersect(
    layer: Any, canvas_w: int, canvas_h: int
) -> tuple[int, int, int, int, int, int, int, int] | None:
    """Clip a sparse layer's footprint against [0, canvas_w) x [0, canvas_h).

    Returns (cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1) or None if disjoint.
    """
    rh, rw = layer.mask.shape[:2]
    lx_start = int(layer.x)
    ly_start = int(layer.y)
    cx0 = max(0, lx_start)
    cy0 = max(0, ly_start)
    cx1 = min(canvas_w, lx_start + rw)
    cy1 = min(canvas_h, ly_start + rh)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return cx0, cy0, cx1, cy1, cx0 - lx_start, cy0 - ly_start, cx1 - lx_start, cy1 - ly_start


def _clone_layer_with_image(layer: Any, new_image: np.ndarray) -> Any:
    """Return a shallow copy of ``layer`` with its ``image`` replaced."""
    if dataclasses.is_dataclass(layer) and not isinstance(layer, type):
        return dataclasses.replace(layer, image=new_image)
    cloned = copy.copy(layer)
    cloned.image = new_image
    return cloned


def _erode_binary(mask_bool: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Erode a boolean mask using a 3x3 structuring element."""
    if iterations <= 0:
        return mask_bool
    return cv2.erode(mask_bool.astype(np.uint8), _ERODE_K3, iterations=iterations) > 0


def _pyr_down(arr: np.ndarray, wrap_x: bool = False) -> np.ndarray:
    """Gaussian pyramid downsample with optional horizontal BORDER_WRAP."""
    if not wrap_x:
        return cv2.pyrDown(arr)
    h, w = arr.shape[:2]
    if w < 2:
        return cv2.pyrDown(arr)
    pad_x = 2
    padded = cv2.copyMakeBorder(arr, 0, 0, pad_x, pad_x, cv2.BORDER_WRAP)
    blurred = cv2.sepFilter2D(
        padded, cv2.CV_32F, _PYR_KERNEL_DOWN, _PYR_KERNEL_DOWN, borderType=cv2.BORDER_REFLECT_101
    )
    out_h = (h + 1) // 2
    out_w = (w + 1) // 2
    return blurred[::2, pad_x : pad_x + w : 2][:out_h, :out_w]


def _pyr_up(arr: np.ndarray, dstsize: tuple[int, int], wrap_x: bool = False) -> np.ndarray:
    """Gaussian pyramid upsample with optional horizontal BORDER_WRAP."""
    if not wrap_x:
        return cv2.pyrUp(arr, dstsize=dstsize)
    dw, dh = dstsize
    if dw < 2:
        return cv2.pyrUp(arr, dstsize=dstsize)
    if arr.ndim == 3:
        up = np.zeros((dh, dw, arr.shape[2]), dtype=np.float32)
        up[::2, ::2, :] = arr[: (dh + 1) // 2, : (dw + 1) // 2, :]
    else:
        up = np.zeros((dh, dw), dtype=np.float32)
        up[::2, ::2] = arr[: (dh + 1) // 2, : (dw + 1) // 2]
    pad_x = 2
    padded = cv2.copyMakeBorder(up, 0, 0, pad_x, pad_x, cv2.BORDER_WRAP)
    blurred = cv2.sepFilter2D(
        padded, cv2.CV_32F, _PYR_KERNEL_UP, _PYR_KERNEL_UP, borderType=cv2.BORDER_REFLECT_101
    )
    return blurred[:, pad_x : pad_x + dw]


def _build_gaussian_pyramid(arr: np.ndarray, levels: int, wrap_x: bool = False) -> list[np.ndarray]:
    """Build a Gaussian pyramid (index 0 = finest, index ``levels`` = coarsest)."""
    gp = [arr.astype(np.float32, copy=False)]
    for _ in range(levels):
        gp.append(_pyr_down(gp[-1], wrap_x=wrap_x))
    return gp


def _build_masked_laplacian_pyramid(
    img: np.ndarray,
    mask_bool: np.ndarray,
    levels: int,
    wrap_x: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build a mask-normalized Laplacian pyramid (finest -> coarsest).

    At every downsampling step we compute ``pyrDown(I * M) / max(pyrDown(M), eps)``,
    and at every upsampling residual step we normalize ``pyrUp(G_{l+1} * V) / pyrUp(V)``.
    Black ``(0, 0, 0)`` void pixels outside ``mask_bool`` therefore never bleed inward
    at any scale.
    """
    m0 = mask_bool.astype(np.float32)
    g0 = img.astype(np.float32) * m0[..., None]
    gp_img = [g0]
    gp_m = [m0]

    for _ in range(levels):
        num = _pyr_down(gp_img[-1] * gp_m[-1][..., None], wrap_x=wrap_x)
        den = _pyr_down(gp_m[-1], wrap_x=wrap_x)
        valid = den > _PYR_EPS
        g_next = np.where(valid[..., None], num / np.maximum(den[..., None], _PYR_EPS), 0.0)
        gp_img.append(g_next.astype(np.float32))
        gp_m.append(np.where(valid, den, 0.0).astype(np.float32))

    lp_img: list[np.ndarray] = []
    for l in range(levels):
        h_l, w_l = gp_img[l].shape[:2]
        v_next = (gp_m[l + 1] > 0.0).astype(np.float32)
        up_num = _pyr_up(gp_img[l + 1] * v_next[..., None], (w_l, h_l), wrap_x=wrap_x)
        up_den = _pyr_up(v_next, (w_l, h_l), wrap_x=wrap_x)
        up = np.where(up_den[..., None] > _PYR_EPS, up_num / np.maximum(up_den[..., None], _PYR_EPS), 0.0)
        valid_l = (gp_m[l] > 0.0)[..., None]
        lp_img.append(np.where(valid_l, gp_img[l] - up, 0.0).astype(np.float32))

    lp_img.append(gp_img[levels])
    return lp_img, gp_m


def _distance_transform_layer(
    mask_bool: np.ndarray,
    wrap_left: np.ndarray | None = None,
    wrap_right: np.ndarray | None = None,
) -> np.ndarray:
    """Euclidean distance transform with 1-px zero borders on non-wrapped edges.

    Padding non-wrapped edges ensures a solid all-255 sparse layer measures exact
    distance to its true image boundary rather than returning an unbounded sentinel.
    """
    m_u8 = mask_bool.astype(np.uint8)
    h, w = m_u8.shape
    pl = wrap_left.shape[1] if wrap_left is not None else 1
    pr = wrap_right.shape[1] if wrap_right is not None else 1
    pt, pb = 1, 1
    padded = np.zeros((h + pt + pb, pl + w + pr), dtype=np.uint8)
    if wrap_left is not None:
        padded[pt : pt + h, :pl] = wrap_left.astype(np.uint8)
    padded[pt : pt + h, pl : pl + w] = m_u8
    if wrap_right is not None:
        padded[pt : pt + h, pl + w :] = wrap_right.astype(np.uint8)
    dist_pad = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    return dist_pad[pt : pt + h, pl : pl + w]


def _get_360_wrap_strips(
    layers: list[Any], canvas_w: int, canvas_h: int
) -> dict[int, tuple[np.ndarray | None, np.ndarray | None]]:
    """For 360° seam-split images, build wrapped mask strips for distance transforms."""
    by_img: dict[int, list[tuple[int, tuple[int, int, int, int, int, int, int, int]]]] = {}
    for idx, layer in enumerate(layers):
        box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
        if box is None:
            continue
        by_img.setdefault(int(layer.img_idx), []).append((idx, box))

    strips: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
    for img_idx, items in by_img.items():
        touches_left = any(b[0] == 0 for _, b in items)
        touches_right = any(b[2] == canvas_w for _, b in items)
        if not (touches_left and touches_right):
            continue

        # Composite this image's mask near the two canvas borders
        max_strip = max(1, min(canvas_w // 4, 256))
        left_edge = np.zeros((canvas_h, max_strip), dtype=bool)
        right_edge = np.zeros((canvas_h, max_strip), dtype=bool)
        for idx, (cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1) in items:
            m_sub = layers[idx].mask[ly0:ly1, lx0:lx1] > 0
            if cx0 < max_strip:
                ex = min(cx1, max_strip)
                left_edge[cy0:cy1, cx0:ex] |= m_sub[:, : ex - cx0]
            if cx1 > canvas_w - max_strip:
                sx = max(cx0, canvas_w - max_strip)
                right_edge[cy0:cy1, sx - (canvas_w - max_strip) : cx1 - (canvas_w - max_strip)] |= m_sub[
                    :, sx - cx0 :
                ]

        for idx, (cx0, cy0, cx1, cy1, _, _, _, _) in items:
            wl = right_edge[cy0:cy1, :] if cx0 == 0 else None
            wr = left_edge[cy0:cy1, :] if cx1 == canvas_w else None
            if wl is not None or wr is not None:
                strips[idx] = (wl, wr)
    return strips


def _apply_gain_lut(
    img: np.ndarray, mask: np.ndarray, gain: float | np.ndarray, linearize: bool
) -> np.ndarray:
    """Apply scalar or 3-channel BGR gain via a 256-entry LUT; zero outside mask."""
    g_arr = np.broadcast_to(np.asarray(gain, dtype=np.float32).reshape(-1), (3,))
    if np.all(np.abs(g_arr - 1.0) < 1e-4):
        out = img.copy()
        out[mask == 0] = 0
        return out

    out = np.zeros_like(img)
    valid = mask > 0
    if not np.any(valid):
        return out

    for c in range(3):
        gc = float(g_arr[c])
        if linearize:
            lut = _linear_to_srgb_uint8(_SRGB_TO_LINEAR_LUT * gc)
        else:
            lut = np.clip(np.arange(256, dtype=np.float32) * gc, 0.0, 255.0).astype(np.uint8)
        ch = cv2.LUT(img[:, :, c], lut)
        out[:, :, c] = np.where(valid, ch, 0)
    return out


# ---------------------------------------------------------------------------
# 1. Legacy pairwise API (backward-compatible signatures)
# ---------------------------------------------------------------------------


def match_exposure(
    src_img: np.ndarray, ref_img: np.ndarray, src_mask: np.ndarray, ref_mask: np.ndarray
) -> np.ndarray:
    """Adjust per-channel gain of ``src_img`` to match ``ref_img`` in eroded overlap.

    Excludes border fringes (eroded masks), saturated pixels (>= 248), and deep shadows
    (<= 8), and computes channel means solely over overlap pixels without full-canvas
    float32 allocations.
    """
    s_bool = src_mask > 0
    r_bool = ref_mask > 0
    raw_overlap = s_bool & r_bool
    if np.count_nonzero(raw_overlap) < 50:
        return src_img

    # Erode overlap boundaries to drop bilinear border fringes; gracefully step down on thin strips
    overlap = _erode_binary(s_bool, 2) & _erode_binary(r_bool, 2)
    if np.count_nonzero(overlap) < 50:
        overlap = _erode_binary(raw_overlap, 1)
    if np.count_nonzero(overlap) < 50:
        overlap = raw_overlap

    ys, xs = np.nonzero(overlap)
    s_px = src_img[ys, xs]
    r_px = ref_img[ys, xs]

    # Exclude saturated highlights (>= 248) and deep shadows (<= 8)
    well_exposed = (
        np.all(s_px > 8, axis=1)
        & np.all(s_px < 248, axis=1)
        & np.all(r_px > 8, axis=1)
        & np.all(r_px < 248, axis=1)
    )
    if np.count_nonzero(well_exposed) < 50:
        return src_img

    s_valid = s_px[well_exposed].astype(np.float32)
    r_valid = r_px[well_exposed].astype(np.float32)

    gains = np.ones(3, dtype=np.float32)
    for c in range(3):
        src_mean = float(np.mean(s_valid[:, c]))
        ref_mean = float(np.mean(r_valid[:, c]))
        if src_mean > 5.0:
            gains[c] = float(np.clip(ref_mean / src_mean, 0.72, 1.38))

    if np.all(np.abs(gains - 1.0) < 1e-4):
        return src_img

    # Apply via LUT to avoid full-canvas float32 buffers while leaving mask==0 untouched
    out = src_img.copy()
    for c in range(3):
        lut = np.clip(np.arange(256, dtype=np.float32) * gains[c], 0.0, 255.0).astype(np.uint8)
        ch = cv2.LUT(src_img[:, :, c], lut)
        out[:, :, c] = np.where(s_bool, ch, out[:, :, c])
    return out


def alpha_blend(
    img1: np.ndarray, img2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray
) -> np.ndarray:
    """Mask-safe distance-transform feather blending strictly zero outside union."""
    img2_adj = match_exposure(img2, img1, mask2, mask1)
    m1 = mask1 > 0
    m2 = mask2 > 0
    union = m1 | m2

    out = np.zeros_like(img1)
    if not np.any(union):
        return out

    d1 = cv2.distanceTransform(m1.astype(np.uint8), cv2.DIST_L2, 5)
    d2 = cv2.distanceTransform(m2.astype(np.uint8), cv2.DIST_L2, 5)

    w1 = np.where(m1, np.maximum(d1, 1e-4), 0.0).astype(np.float32)
    w2 = np.where(m2, np.maximum(d2, 1e-4), 0.0).astype(np.float32)
    wsum = np.maximum(w1 + w2, 1e-8)

    blended = (
        img1[union].astype(np.float32) * (w1[union] / wsum[union])[:, None]
        + img2_adj[union].astype(np.float32) * (w2[union] / wsum[union])[:, None]
    )
    out[union] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    return out


def multiband_blend(
    img1: np.ndarray, img2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray, levels: int = 6
) -> np.ndarray:
    """Mask-normalized Burt & Adelson (1983) Laplacian pyramid blending on active ROI.

    Uses a sharp binary Voronoi seam mask at level 0, mask-normalized Gaussian/Laplacian
    pyramids so black void never bleeds dark halos inward, and strict union masking so
    zero ringing leaks into the background.
    """
    img2_adj = match_exposure(img2, img1, mask2, mask1)

    m1_full = mask1 > 0
    m2_full = mask2 > 0
    union_full = m1_full | m2_full
    result = np.zeros_like(img1)

    coords = cv2.findNonZero(union_full.astype(np.uint8))
    if coords is None:
        return result

    x, y, w, h = cv2.boundingRect(coords)
    max_levels = max(0, min(int(levels), int(np.log2(max(min(h, w), 8))) - 1))
    step = 1 << max_levels if max_levels > 0 else 1
    pad = step

    # Expand and snap ROI to multiples of 2^max_levels so pyrDown/pyrUp stay phase-aligned
    x1 = max(0, ((x - pad) // step) * step)
    y1 = max(0, ((y - pad) // step) * step)
    x2 = min(img1.shape[1], ((x + w + pad + step - 1) // step) * step)
    y2 = min(img1.shape[0], ((y + h + pad + step - 1) // step) * step)

    sub1 = img1[y1:y2, x1:x2]
    sub2 = img2_adj[y1:y2, x1:x2]
    m1 = m1_full[y1:y2, x1:x2]
    m2 = m2_full[y1:y2, x1:x2]
    u_sub = m1 | m2

    d1 = cv2.distanceTransform(m1.astype(np.uint8), cv2.DIST_L2, 5)
    d2 = cv2.distanceTransform(m2.astype(np.uint8), cv2.DIST_L2, 5)

    # Sharp binary Voronoi seam mask at level 0 (strictly disjoint, full union coverage)
    seam1 = (m1 & ((~m2) | (d1 >= d2))).astype(np.float32)
    seam2 = (m2 & (seam1 == 0.0)).astype(np.float32)

    if max_levels < 1:
        out_sub = sub1.astype(np.float32) * seam1[..., None] + sub2.astype(np.float32) * seam2[..., None]
    else:
        lp1, gm1 = _build_masked_laplacian_pyramid(sub1, m1, max_levels, wrap_x=False)
        lp2, gm2 = _build_masked_laplacian_pyramid(sub2, m2, max_levels, wrap_x=False)
        gp_s1 = _build_gaussian_pyramid(seam1, max_levels, wrap_x=False)
        gp_s2 = _build_gaussian_pyramid(seam2, max_levels, wrap_x=False)

        blended_pyr: list[np.ndarray] = []
        valid_pyr: list[np.ndarray] = []
        for l in range(max_levels + 1):
            w1 = gp_s1[l] * gm1[l]
            w2 = gp_s2[l] * gm2[l]
            wsum = w1 + w2
            v_l = wsum > _PYR_EPS
            num = lp1[l] * w1[..., None] + lp2[l] * w2[..., None]
            blended_pyr.append(
                np.where(v_l[..., None], num / np.maximum(wsum[..., None], _PYR_EPS), 0.0).astype(np.float32)
            )
            valid_pyr.append(v_l.astype(np.float32))

        cur = blended_pyr[max_levels]
        cur_v = valid_pyr[max_levels]
        for l in range(max_levels - 1, -1, -1):
            dstsize = (blended_pyr[l].shape[1], blended_pyr[l].shape[0])
            up_num = _pyr_up(cur * cur_v[..., None], dstsize, wrap_x=False)
            up_den = _pyr_up(cur_v, dstsize, wrap_x=False)
            up = np.where(up_den[..., None] > _PYR_EPS, up_num / np.maximum(up_den[..., None], _PYR_EPS), 0.0)
            cur = up + blended_pyr[l]
            cur_v = valid_pyr[l]
        out_sub = cur

    roi_out = result[y1:y2, x1:x2]
    roi_out[u_sub] = np.clip(np.rint(out_sub[u_sub]), 0.0, 255.0).astype(np.uint8)
    return result


# ---------------------------------------------------------------------------
# 2. Global gain / exposure compensation (Brown & Lowe 2007, Sec. 4)
# ---------------------------------------------------------------------------


def compute_global_gains(
    layers: list[Any],
    canvas_size: tuple[int, int],
    sigma_n: float = 10.0,
    sigma_g: float = 0.1,
    linearize: bool = True,
    min_overlap: int = 80,
    max_gain: float = 2.5,
    per_channel: bool = False,
) -> tuple[dict[int, float | np.ndarray], dict[str, Any]]:
    """Solve Brown & Lowe (2007) global gain compensation across all sparse layers.

    Layers sharing the same ``img_idx`` (e.g. a 360° seam-split image) share one gain
    variable ``g[img_idx]``. Intensity means are computed in linearized RGB scaled to
    ``[0, 255]`` (when ``linearize=True``) after eroding each mask by 2 px and excluding
    saturated (``> 245``) and near-black (``< 10``) pixels.
    """
    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    img_indices = sorted({int(layer.img_idx) for layer in layers})
    n_imgs = len(img_indices)
    idx_to_var = {img_idx: k for k, img_idx in enumerate(img_indices)}
    n_ch = 3 if per_channel else 1

    info: dict[str, Any] = {
        "num_images": n_imgs,
        "num_pairs": 0,
        "pair_overlaps": {},
        "residual_before": 0.0,
        "residual_after": 0.0,
        "per_channel": bool(per_channel),
        "linearize": bool(linearize),
        "clipped_images": [],
        "used_lstsq": False,
        "image_indices": img_indices,
    }

    if n_imgs == 0:
        return {}, info

    if n_imgs == 1:
        val: float | np.ndarray = np.ones(3, dtype=np.float32) if per_channel else 1.0
        return {img_indices[0]: val}, info

    # Precompute clipped bboxes and 2px-eroded valid masks once per layer
    layer_meta: list[tuple[int, int, int, int, int, int, int, int, np.ndarray] | None] = []
    for layer in layers:
        box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
        if box is None:
            layer_meta.append(None)
            continue
        cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
        eroded = _erode_binary(layer.mask[ly0:ly1, lx0:lx1] > 0, iterations=2)
        layer_meta.append((cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1, eroded))

    # Accumulate overlap sums grouped by unique image pair (var_i < var_j)
    pair_count: dict[tuple[int, int], int] = {}
    pair_sum_i: dict[tuple[int, int], np.ndarray] = {}
    pair_sum_j: dict[tuple[int, int], np.ndarray] = {}

    n_layers = len(layers)
    for a in range(n_layers):
        ma = layer_meta[a]
        if ma is None:
            continue
        img_a = int(layers[a].img_idx)
        va = idx_to_var[img_a]
        ax0, ay0, ax1, ay1, alx0, aly0, _, _, a_er = ma

        for b in range(a + 1, n_layers):
            mb = layer_meta[b]
            if mb is None:
                continue
            img_b = int(layers[b].img_idx)
            if img_a == img_b:
                continue
            vb = idx_to_var[img_b]
            bx0, by0, bx1, by1, blx0, bly0, _, _, b_er = mb

            ox0 = max(ax0, bx0)
            oy0 = max(ay0, by0)
            ox1 = min(ax1, bx1)
            oy1 = min(ay1, by1)
            if ox1 <= ox0 or oy1 <= oy0:
                continue

            sub_a_er = a_er[oy0 - ay0 : oy1 - ay0, ox0 - ax0 : ox1 - ax0]
            sub_b_er = b_er[oy0 - by0 : oy1 - by0, ox0 - bx0 : ox1 - bx0]
            ov = sub_a_er & sub_b_er
            if not np.any(ov):
                continue

            ys, xs = np.nonzero(ov)
            px_a = layers[a].image[aly0 + (oy0 - ay0) + ys, alx0 + (ox0 - ax0) + xs]
            px_b = layers[b].image[bly0 + (oy0 - by0) + ys, blx0 + (ox0 - bx0) + xs]

            # Exclude saturated (> 245) and near-black (< 10) pixels in source sRGB uint8
            good = (
                np.all(px_a > 10, axis=1)
                & np.all(px_a < 245, axis=1)
                & np.all(px_b > 10, axis=1)
                & np.all(px_b < 245, axis=1)
            )
            cnt = int(np.count_nonzero(good))
            if cnt == 0:
                continue

            if linearize:
                va_f = _SRGB_TO_LINEAR_LUT[px_a[good]].astype(np.float64) * 255.0
                vb_f = _SRGB_TO_LINEAR_LUT[px_b[good]].astype(np.float64) * 255.0
            else:
                va_f = px_a[good].astype(np.float64)
                vb_f = px_b[good].astype(np.float64)

            if per_channel:
                sa = np.sum(va_f, axis=0)
                sb = np.sum(vb_f, axis=0)
            else:
                # Luma-weighted scalar irradiance or channel-average irradiance
                sa = np.array([float(np.sum(np.mean(va_f, axis=1)))], dtype=np.float64)
                sb = np.array([float(np.sum(np.mean(vb_f, axis=1)))], dtype=np.float64)

            if va < vb:
                key = (va, vb)
                si_add, sj_add = sa, sb
            else:
                key = (vb, va)
                si_add, sj_add = sb, sa

            pair_count[key] = pair_count.get(key, 0) + cnt
            if key in pair_sum_i:
                pair_sum_i[key] += si_add
                pair_sum_j[key] += sj_add
            else:
                pair_sum_i[key] = si_add
                pair_sum_j[key] = sj_add

    # Filter pairs meeting min_overlap
    active_pairs = [(k, c) for k, c in pair_count.items() if c >= int(min_overlap)]
    info["num_pairs"] = len(active_pairs)
    info["pair_overlaps"] = {(img_indices[i], img_indices[j]): c for (i, j), c in active_pairs}

    if not active_pairs:
        if per_channel:
            return {img_idx: np.ones(3, dtype=np.float32) for img_idx in img_indices}, info
        return {img_idx: 1.0 for img_idx in img_indices}, info

    inv_sn2 = 1.0 / max(float(sigma_n) ** 2, 1e-12)
    inv_sg2 = 1.0 / max(float(sigma_g) ** 2, 1e-12)
    lo_g = 1.0 / max(float(max_gain), 1.0)
    hi_g = max(float(max_gain), 1.0)

    solved = np.ones((n_imgs, n_ch), dtype=np.float64)
    used_lstsq = False

    res_before_sq = 0.0
    res_after_sq = 0.0
    total_w = 0.0

    for c in range(n_ch):
        A = np.zeros((n_imgs, n_imgs), dtype=np.float64)
        b_vec = np.zeros(n_imgs, dtype=np.float64)

        # Brown & Lowe (2007, Eq. 11) per-pair weighted prior pulls gains toward 1.0
        # proportional to overlap count N_ij, matching the N_ij-weighted data term so
        # the global gain vector never collapses toward zero.
        for (i, j), cnt in active_pairs:
            p = float(cnt) * inv_sg2
            A[i, i] += p
            b_vec[i] += p
            A[j, j] += p
            b_vec[j] += p

        # Tiny safety ridge in case an image has zero active pairs
        for i in range(n_imgs):
            if A[i, i] == 0.0:
                A[i, i] += inv_sg2
                b_vec[i] += inv_sg2

        for (i, j), cnt in active_pairs:
            mean_i = pair_sum_i[(i, j)][c] / float(cnt)
            mean_j = pair_sum_j[(i, j)][c] / float(cnt)
            w = float(cnt) * inv_sn2
            A[i, i] += w * mean_i * mean_i
            A[j, j] += w * mean_j * mean_j
            A[i, j] -= w * mean_i * mean_j
            A[j, i] -= w * mean_i * mean_j

        try:
            g_c = np.linalg.solve(A, b_vec)
        except np.linalg.LinAlgError:
            used_lstsq = True
            g_c, *_ = np.linalg.lstsq(A, b_vec, rcond=None)

        solved[:, c] = np.clip(g_c, lo_g, hi_g)

        for (i, j), cnt in active_pairs:
            mean_i = pair_sum_i[(i, j)][c] / float(cnt)
            mean_j = pair_sum_j[(i, j)][c] / float(cnt)
            res_before_sq += float(cnt) * (mean_i - mean_j) ** 2
            res_after_sq += float(cnt) * (solved[i, c] * mean_i - solved[j, c] * mean_j) ** 2
            total_w += float(cnt)

    info["used_lstsq"] = used_lstsq
    if total_w > 0.0:
        info["residual_before"] = float(np.sqrt(res_before_sq / total_w))
        info["residual_after"] = float(np.sqrt(res_after_sq / total_w))

    clipped: list[int] = []
    gains: dict[int, float | np.ndarray] = {}
    for k, img_idx in enumerate(img_indices):
        if np.any(solved[k] <= lo_g + 1e-9) or np.any(solved[k] >= hi_g - 1e-9):
            clipped.append(img_idx)
        if per_channel:
            gains[img_idx] = solved[k].astype(np.float32)
        else:
            gains[img_idx] = float(solved[k, 0])
    info["clipped_images"] = clipped
    return gains, info


def apply_gains(
    layers: list[Any], gains: dict[int, float | np.ndarray], linearize: bool = True
) -> list[Any]:
    """Return new sparse layers with per-image gains applied (no in-place mutation)."""
    out_layers: list[Any] = []
    for layer in layers:
        g = gains.get(int(layer.img_idx), 1.0)
        new_img = _apply_gain_lut(layer.image, layer.mask, g, linearize=linearize)
        out_layers.append(_clone_layer_with_image(layer, new_img))
    return out_layers


# ---------------------------------------------------------------------------
# 3. Optimal seam finding (Voronoi & DP Minimum-Error Boundary Cut)
# ---------------------------------------------------------------------------


def _dp_vertical_cut(energy: np.ndarray) -> np.ndarray:
    """Compute minimum-energy top-to-bottom path across a 2D cost matrix."""
    h, w = energy.shape
    if w <= 1:
        return np.zeros(h, dtype=np.int32)

    cost = np.empty((h, w), dtype=np.float32)
    back = np.empty((h, w), dtype=np.int8)
    cost[0] = energy[0]
    back[0] = 0

    prev_pad = np.empty(w + 2, dtype=np.float32)
    prev_pad[0] = np.float32(1e20)
    prev_pad[-1] = np.float32(1e20)

    for r in range(1, h):
        prev_pad[1:-1] = cost[r - 1]
        left = prev_pad[:-2]
        mid = prev_pad[1:-1]
        right = prev_pad[2:]

        best = mid.copy()
        step = np.zeros(w, dtype=np.int8)

        m_left = left < best
        best[m_left] = left[m_left]
        step[m_left] = -1

        m_right = right < best
        best[m_right] = right[m_right]
        step[m_right] = 1

        cost[r] = energy[r] + best
        back[r] = step

    path = np.empty(h, dtype=np.int32)
    c = int(np.argmin(cost[-1]))
    path[-1] = c
    for r in range(h - 1, 0, -1):
        c += int(back[r, c])
        path[r - 1] = c
    return path


def _compute_dp_overlap_mask(
    old_img: np.ndarray,
    new_img: np.ndarray,
    ov_bool: np.ndarray,
    old_only_side: float,
    grad_weight: float,
    seam_scale: float,
    vertical: bool,
) -> np.ndarray:
    """Return boolean mask (same shape as ``ov_bool``) selecting pixels assigned to new_img.

    ``old_only_side`` is ``mean(coord_old_only) - mean(coord_new_only)`` along the
    axis perpendicular to the seam (x for vertical cut, y for horizontal cut).
    """
    oh, ow = ov_bool.shape
    scale = float(np.clip(seam_scale, 0.05, 1.0))

    if scale < 0.999 and min(oh, ow) >= 16:
        sw = max(4, int(round(ow * scale)))
        sh = max(4, int(round(oh * scale)))
        a_s = cv2.resize(old_img, (sw, sh), interpolation=cv2.INTER_AREA)
        b_s = cv2.resize(new_img, (sw, sh), interpolation=cv2.INTER_AREA)
        ov_s = cv2.resize(ov_bool.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        a_s, b_s, ov_s = old_img, new_img, ov_bool

    af = a_s.astype(np.float32)
    bf = b_s.astype(np.float32)
    diff = af - bf
    energy = np.sqrt(np.sum(diff * diff, axis=2))

    if grad_weight > 0.0:
        ga = cv2.cvtColor(a_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(b_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gax = cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)
        gay = cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3)
        gbx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
        gby = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
        energy = energy + float(grad_weight) * np.hypot(gax - gbx, gay - gby)

    # Penalize stepping outside the valid overlap while staying finite
    sh, sw = energy.shape
    penalty = np.float32(1e6)
    energy = np.where(ov_s, energy, penalty).astype(np.float32)

    # Tiny center tie-breaker so seams in flat regions stay centered rather than hugging x=0
    if vertical:
        if sw > 1:
            center_bias = np.abs(np.linspace(-1.0, 1.0, sw, dtype=np.float32)) * 0.05
            energy = energy + center_bias[None, :]
        path = _dp_vertical_cut(energy)
        cols = np.arange(sw, dtype=np.int32)[None, :]
        # old_only_side < 0 => old is on the left, new is on the right
        assign_s = (cols >= path[:, None]) if old_only_side <= 0.0 else (cols < path[:, None])
    else:
        if sh > 1:
            center_bias = np.abs(np.linspace(-1.0, 1.0, sh, dtype=np.float32)) * 0.05
            energy = energy + center_bias[:, None]
        path = _dp_vertical_cut(energy.T)
        rows = np.arange(sh, dtype=np.int32)[:, None]
        # old_only_side < 0 => old is above, new is below
        assign_s = (rows >= path[None, :]) if old_only_side <= 0.0 else (rows < path[None, :])

    if (sh, sw) != (oh, ow):
        assign = cv2.resize(assign_s.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        assign = assign_s
    return assign & ov_bool


def compute_seam_masks(
    layers: list[Any],
    canvas_size: tuple[int, int],
    method: str = "voronoi",
    grad_weight: float = 1.0,
    seam_scale: float = 1.0,
    is_360: bool = False,
) -> list[np.ndarray]:
    """Compute strictly disjoint, full-coverage binary seam masks ``{0, 255}`` per layer.

    Returns a list of uint8 masks with the same shape as each corresponding ``layer.mask``.
    Methods:
    - ``"voronoi"``: assigns every pixel to the layer with maximum distance to its border.
    - ``"dp"``: Davis (1998) / Efros & Freeman (2001) dynamic-programming minimum-error
      boundary cut on ``||I1 - I2||_2 + grad_weight * ||grad(I1) - grad(I2)||_2``.
    """
    method_norm = method.lower()
    if method_norm not in ("voronoi", "dp"):
        raise ValueError(f"Unsupported seam method {method!r}; expected 'voronoi' or 'dp'.")

    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    n_layers = len(layers)
    if n_layers == 0 or canvas_w <= 0 or canvas_h <= 0:
        return [np.zeros(layer.mask.shape, dtype=np.uint8) for layer in layers]

    owner = np.full((canvas_h, canvas_w), -1, dtype=np.int32)
    wrap_strips = _get_360_wrap_strips(layers, canvas_w, canvas_h) if is_360 else {}

    if method_norm == "voronoi":
        best_dist = np.full((canvas_h, canvas_w), -1.0, dtype=np.float32)
        for idx, layer in enumerate(layers):
            box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
            if box is None:
                continue
            cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
            m_sub = layer.mask[ly0:ly1, lx0:lx1] > 0
            if not np.any(m_sub):
                continue
            wl, wr = wrap_strips.get(idx, (None, None))
            d_sub = _distance_transform_layer(m_sub, wrap_left=wl, wrap_right=wr)
            bd = best_dist[cy0:cy1, cx0:cx1]
            take = m_sub & (d_sub > bd)
            bd[take] = d_sub[take]
            owner[cy0:cy1, cx0:cx1][take] = idx
    else:
        # DP minimum-error cut ordered greedily by largest overlap with already-placed layers
        boxes = [_layer_bbox_intersect(layer, canvas_w, canvas_h) for layer in layers]
        areas = []
        for idx, box in enumerate(boxes):
            if box is None:
                areas.append(0)
            else:
                _, _, _, _, lx0, ly0, lx1, ly1 = box
                areas.append(int(np.count_nonzero(layers[idx].mask[ly0:ly1, lx0:lx1] > 0)))

        remaining = {idx for idx in range(n_layers) if areas[idx] > 0}
        mosaic_img = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        first = True
        while remaining:
            if first:
                chosen = max(remaining, key=lambda i: areas[i])
                first = False
            else:
                best_i = -1
                best_ov = -1
                for i in remaining:
                    box = boxes[i]
                    assert box is not None
                    cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
                    m_sub = layers[i].mask[ly0:ly1, lx0:lx1] > 0
                    ov_cnt = int(np.count_nonzero(m_sub & (owner[cy0:cy1, cx0:cx1] >= 0)))
                    if ov_cnt > best_ov or (ov_cnt == best_ov and areas[i] > areas[best_i]):
                        best_ov = ov_cnt
                        best_i = i
                chosen = best_i

            remaining.remove(chosen)
            box = boxes[chosen]
            assert box is not None
            cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box

            new_img_sub = layers[chosen].image[ly0:ly1, lx0:lx1]
            new_valid = layers[chosen].mask[ly0:ly1, lx0:lx1] > 0
            own_sub = owner[cy0:cy1, cx0:cx1]
            mos_sub = mosaic_img[cy0:cy1, cx0:cx1]

            old_valid = own_sub >= 0
            overlap = new_valid & old_valid
            only_new = new_valid & (~old_valid)

            # Immediately claim non-overlapping pixels
            if np.any(only_new):
                own_sub[only_new] = chosen
                mos_sub[only_new] = new_img_sub[only_new]

            if np.count_nonzero(overlap) < 4:
                continue

            ox, oy, ow, oh = cv2.boundingRect(overlap.astype(np.uint8))
            ov_crop = overlap[oy : oy + oh, ox : ox + ow]
            old_crop = mos_sub[oy : oy + oh, ox : ox + ow]
            new_crop = new_img_sub[oy : oy + oh, ox : ox + ow]

            vertical = oh >= ow
            only_old = old_valid & (~new_valid)

            # Determine which side of the overlap belongs to already-placed vs new pixels
            if vertical:
                xs_old = np.nonzero(only_old)[1] if np.any(only_old) else np.nonzero(old_valid)[1]
                xs_new = np.nonzero(only_new)[1] if np.any(only_new) else np.nonzero(new_valid)[1]
                old_side = float(np.mean(xs_old)) - float(np.mean(xs_new)) if xs_old.size and xs_new.size else -1.0
            else:
                ys_old = np.nonzero(only_old)[0] if np.any(only_old) else np.nonzero(old_valid)[0]
                ys_new = np.nonzero(only_new)[0] if np.any(only_new) else np.nonzero(new_valid)[0]
                old_side = float(np.mean(ys_old)) - float(np.mean(ys_new)) if ys_old.size and ys_new.size else -1.0

            assign_new = _compute_dp_overlap_mask(
                old_crop,
                new_crop,
                ov_crop,
                old_only_side=old_side,
                grad_weight=grad_weight,
                seam_scale=seam_scale,
                vertical=vertical,
            )

            if np.any(assign_new):
                own_crop = own_sub[oy : oy + oh, ox : ox + ow]
                mos_crop = mos_sub[oy : oy + oh, ox : ox + ow]
                own_crop[assign_new] = chosen
                mos_crop[assign_new] = new_crop[assign_new]

    seam_masks: list[np.ndarray] = []
    for idx, layer in enumerate(layers):
        m_out = np.zeros(layer.mask.shape, dtype=np.uint8)
        box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
        if box is not None:
            cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
            m_out[ly0:ly1, lx0:lx1] = np.where(owner[cy0:cy1, cx0:cx1] == idx, 255, 0).astype(np.uint8)
        seam_masks.append(m_out)
    return seam_masks


# ---------------------------------------------------------------------------
# 4. N-way sparse feather blending
# ---------------------------------------------------------------------------


def feather_blend_layers(
    layers: list[Any],
    canvas_size: tuple[int, int],
    power: float = 1.0,
    is_360: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Global distance-weighted feather blend accumulated directly over sparse bboxes."""
    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    out = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    union = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    if not layers or canvas_w <= 0 or canvas_h <= 0:
        return out, union

    acc_img = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    acc_w = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    wrap_strips = _get_360_wrap_strips(layers, canvas_w, canvas_h) if is_360 else {}
    p = float(power)

    for idx, layer in enumerate(layers):
        box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
        if box is None:
            continue
        cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
        m_sub = layer.mask[ly0:ly1, lx0:lx1] > 0
        if not np.any(m_sub):
            continue

        wl, wr = wrap_strips.get(idx, (None, None))
        d_sub = _distance_transform_layer(m_sub, wrap_left=wl, wrap_right=wr)
        w_sub = np.where(m_sub, np.power(np.maximum(d_sub, 1e-3), p), 0.0).astype(np.float32)
        img_sub = layer.image[ly0:ly1, lx0:lx1].astype(np.float32)

        acc_img[cy0:cy1, cx0:cx1] += img_sub * w_sub[..., None]
        acc_w[cy0:cy1, cx0:cx1] += w_sub
        union[cy0:cy1, cx0:cx1] |= np.where(m_sub, 255, 0).astype(np.uint8)

    u_bool = union > 0
    if np.any(u_bool):
        out[u_bool] = np.clip(
            np.rint(acc_img[u_bool] / np.maximum(acc_w[u_bool, None], _PYR_EPS)), 0.0, 255.0
        ).astype(np.uint8)
    return out, union


# ---------------------------------------------------------------------------
# 5. True N-way mask-normalized multi-band Laplacian pyramid blending
# ---------------------------------------------------------------------------


def multiband_blend_layers(
    layers: list[Any],
    canvas_size: tuple[int, int],
    levels: int = 6,
    seam_method: str = "dp",
    is_360: bool = False,
    seam_scale: float = 0.5,
    grad_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-accumulator N-way mask-normalized Laplacian pyramid blending.

    Builds strictly disjoint sharp binary seam masks once across all N layers,
    accumulates each layer's masked Laplacian pyramid weighted by its seam Gaussian
    pyramid into ONE global pyramid stack (``O(W_c * H_c)`` memory), normalizes each
    level once, collapses once, and strictly masks output to ``union_mask``.
    """
    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    out = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    union = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    if not layers or canvas_w <= 0 or canvas_h <= 0:
        return out, union

    max_levels = max(0, min(int(levels), int(np.log2(max(min(canvas_h, canvas_w), 8))) - 1))
    seam_masks = compute_seam_masks(
        layers,
        canvas_size,
        method=seam_method,
        grad_weight=grad_weight,
        seam_scale=seam_scale,
        is_360=is_360,
    )

    # Precompute union mask and clipped bboxes
    boxes: list[tuple[int, int, int, int, int, int, int, int] | None] = []
    for layer in layers:
        box = _layer_bbox_intersect(layer, canvas_w, canvas_h)
        boxes.append(box)
        if box is None:
            continue
        cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
        m_sub = layer.mask[ly0:ly1, lx0:lx1] > 0
        if np.any(m_sub):
            union[cy0:cy1, cx0:cx1] |= np.where(m_sub, 255, 0).astype(np.uint8)

    u_bool = union > 0
    if not np.any(u_bool):
        return out, union

    if max_levels < 1:
        for idx, layer in enumerate(layers):
            box = boxes[idx]
            if box is None:
                continue
            cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
            s_sub = seam_masks[idx][ly0:ly1, lx0:lx1] > 0
            if np.any(s_sub):
                out[cy0:cy1, cx0:cx1][s_sub] = layer.image[ly0:ly1, lx0:lx1][s_sub]
        out[~u_bool] = 0
        return out, union

    # Global pyramid shapes matching cv2.pyrDown: (h + 1) // 2, (w + 1) // 2
    pyr_shapes: list[tuple[int, int]] = [(canvas_h, canvas_w)]
    for _ in range(max_levels):
        ph, pw = pyr_shapes[-1]
        pyr_shapes.append(((ph + 1) // 2, (pw + 1) // 2))

    accum_lap = [np.zeros((ph, pw, 3), dtype=np.float32) for ph, pw in pyr_shapes]
    accum_w = [np.zeros((ph, pw), dtype=np.float32) for ph, pw in pyr_shapes]

    step = 1 << max_levels
    halo = step

    # Group layers by img_idx only when is_360=True so wrap-split images filter seamlessly
    handled: set[int] = set()
    if is_360:
        by_img: dict[int, list[int]] = {}
        for idx, layer in enumerate(layers):
            if boxes[idx] is not None and np.any(seam_masks[idx] > 0):
                by_img.setdefault(int(layer.img_idx), []).append(idx)

        for img_idx, idxs in by_img.items():
            touches_left = any(boxes[i][0] == 0 for i in idxs if boxes[i] is not None)
            touches_right = any(boxes[i][2] == canvas_w for i in idxs if boxes[i] is not None)
            if not (touches_left and touches_right):
                continue

            min_y = min(boxes[i][1] for i in idxs if boxes[i] is not None)
            max_y = max(boxes[i][3] for i in idxs if boxes[i] is not None)
            ry0 = max(0, ((min_y - halo) // step) * step)
            ry1 = min(canvas_h, ((max_y + halo + step - 1) // step) * step)
            rh_roi = ry1 - ry0

            sub_img = np.zeros((rh_roi, canvas_w, 3), dtype=np.uint8)
            sub_mask = np.zeros((rh_roi, canvas_w), dtype=bool)
            sub_seam = np.zeros((rh_roi, canvas_w), dtype=np.float32)

            for i in idxs:
                cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = boxes[i]  # type: ignore[misc]
                m_sub = layers[i].mask[ly0:ly1, lx0:lx1] > 0
                s_sub = seam_masks[i][ly0:ly1, lx0:lx1] > 0
                dy0, dy1 = cy0 - ry0, cy1 - ry0
                sub_img[dy0:dy1, cx0:cx1][m_sub] = layers[i].image[ly0:ly1, lx0:lx1][m_sub]
                sub_mask[dy0:dy1, cx0:cx1] |= m_sub
                sub_seam[dy0:dy1, cx0:cx1][s_sub] = 1.0
                handled.add(i)

            lp_img, gm = _build_masked_laplacian_pyramid(sub_img, sub_mask, max_levels, wrap_x=True)
            gp_seam = _build_gaussian_pyramid(sub_seam, max_levels, wrap_x=True)
            for l in range(max_levels + 1):
                ly0 = ry0 >> l
                lh = lp_img[l].shape[0]
                w_l = gp_seam[l] * gm[l]
                accum_lap[l][ly0 : ly0 + lh, :] += lp_img[l] * w_l[..., None]
                accum_w[l][ly0 : ly0 + lh, :] += w_l

    # Standard tight phase-aligned ROI accumulation for all remaining sparse layers
    for idx, layer in enumerate(layers):
        if idx in handled:
            continue
        box = boxes[idx]
        if box is None:
            continue
        cx0, cy0, cx1, cy1, lx0, ly0, lx1, ly1 = box
        s_crop = seam_masks[idx][ly0:ly1, lx0:lx1] > 0
        if not np.any(s_crop):
            continue

        rx0 = max(0, ((cx0 - halo) // step) * step)
        ry0 = max(0, ((cy0 - halo) // step) * step)
        rx1 = min(canvas_w, ((cx1 + halo + step - 1) // step) * step)
        ry1 = min(canvas_h, ((cy1 + halo + step - 1) // step) * step)

        rw_roi = rx1 - rx0
        rh_roi = ry1 - ry0
        sub_img = np.zeros((rh_roi, rw_roi, 3), dtype=np.uint8)
        sub_mask = np.zeros((rh_roi, rw_roi), dtype=bool)
        sub_seam = np.zeros((rh_roi, rw_roi), dtype=np.float32)

        dx0, dy0 = cx0 - rx0, cy0 - ry0
        dx1, dy1 = cx1 - rx0, cy1 - ry0
        sub_img[dy0:dy1, dx0:dx1] = layer.image[ly0:ly1, lx0:lx1]
        sub_mask[dy0:dy1, dx0:dx1] = layer.mask[ly0:ly1, lx0:lx1] > 0
        sub_seam[dy0:dy1, dx0:dx1] = s_crop.astype(np.float32)

        lp_img, gm = _build_masked_laplacian_pyramid(sub_img, sub_mask, max_levels, wrap_x=False)
        gp_seam = _build_gaussian_pyramid(sub_seam, max_levels, wrap_x=False)

        for l in range(max_levels + 1):
            gx0 = rx0 >> l
            gy0 = ry0 >> l
            lh, lw = lp_img[l].shape[:2]
            w_l = gp_seam[l] * gm[l]
            accum_lap[l][gy0 : gy0 + lh, gx0 : gx0 + lw] += lp_img[l] * w_l[..., None]
            accum_w[l][gy0 : gy0 + lh, gx0 : gx0 + lw] += w_l

    # Normalize each pyramid level ONCE
    blended_pyr: list[np.ndarray] = []
    valid_pyr: list[np.ndarray] = []
    for l in range(max_levels + 1):
        w_l = accum_w[l]
        v_l = w_l > _PYR_EPS
        norm_l = np.where(
            v_l[..., None],
            accum_lap[l] / np.maximum(w_l[..., None], _PYR_EPS),
            0.0,
        )
        blended_pyr.append(norm_l.astype(np.float32))
        valid_pyr.append(v_l.astype(np.float32))

    # Collapse ONCE with mask-normalized upsampling so void never bleeds inward
    cur = blended_pyr[max_levels]
    cur_v = valid_pyr[max_levels]
    for l in range(max_levels - 1, -1, -1):
        dstsize = (pyr_shapes[l][1], pyr_shapes[l][0])
        up_num = _pyr_up(cur * cur_v[..., None], dstsize, wrap_x=is_360)
        up_den = _pyr_up(cur_v, dstsize, wrap_x=is_360)
        up = np.where(up_den[..., None] > _PYR_EPS, up_num / np.maximum(up_den[..., None], _PYR_EPS), 0.0)
        cur = up + blended_pyr[l]
        cur_v = valid_pyr[l]

    out[u_bool] = np.clip(np.rint(cur[u_bool]), 0.0, 255.0).astype(np.uint8)
    return out, union
