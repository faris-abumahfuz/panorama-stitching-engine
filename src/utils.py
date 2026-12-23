from pathlib import Path
import re
import cv2
import numpy as np

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def natural_sort_key(path: str | Path) -> list[int | str]:
    """Sort key that orders embedded numbers numerically (e.g., boat2 before boat10)."""
    name = path.name if isinstance(path, Path) else Path(str(path)).name
    parts = re.split(r"(\d+)", name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def load_images(
    input_dir: str | Path,
    return_paths: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[Path]]:
    """Loads naturally sorted images from a directory with Unicode-safe fallback."""
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {folder}")

    paths = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS],
        key=natural_sort_key,
    )

    images: list[np.ndarray] = []
    valid_paths: list[Path] = []

    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            try:
                raw = np.fromfile(str(p), dtype=np.uint8)
                if raw.size > 0:
                    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            except OSError:
                img = None

        if img is None:
            print(f"[WARN] Skipping unreadable image: {p}")
            continue

        images.append(img)
        valid_paths.append(p)

    if len(images) < 2:
        raise ValueError(
            f"Found {len(images)} readable images in {folder}. Add at least 2 overlapping photos."
        )

    if return_paths:
        return images, valid_paths
    return images


def compute_canvas_bounds(
    shapes: list[tuple[int, int]],
    homographies: list[np.ndarray],
    samples_per_edge: int = 10,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Computes unified bounding box and translation offset matrix for warped images."""
    if len(shapes) == 0:
        raise ValueError("shapes must contain at least one image shape.")
    if len(shapes) != len(homographies):
        raise ValueError(
            f"Length mismatch: got {len(shapes)} shapes and {len(homographies)} homographies."
        )

    n_edge = max(2, int(samples_per_edge))
    all_pts = []

    for shape, H in zip(shapes, homographies):
        h, w = int(shape[0]), int(shape[1])
        if h <= 0 or w <= 0:
            continue

        xs_h = np.linspace(0.0, float(w), n_edge, dtype=np.float64)
        ys_v = np.linspace(0.0, float(h), n_edge, dtype=np.float64)

        top = np.column_stack([xs_h, np.zeros(n_edge, dtype=np.float64)])
        right = np.column_stack([np.full(n_edge, float(w), dtype=np.float64), ys_v])
        bottom = np.column_stack([xs_h[::-1], np.full(n_edge, float(h), dtype=np.float64)])
        left = np.column_stack([np.zeros(n_edge, dtype=np.float64), ys_v[::-1]])
        border = np.vstack([top, right, bottom, left])

        border_h = np.hstack([border, np.ones((len(border), 1), dtype=np.float64)]).T
        warped = np.asarray(H, dtype=np.float64) @ border_h

        denom = warped[2, :]
        valid = (
            np.isfinite(denom)
            & (denom > 1e-6)
            & np.isfinite(warped[0, :])
            & np.isfinite(warped[1, :])
        )
        if not np.any(valid):
            continue

        xy = (warped[:2, valid] / denom[valid]).T
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if len(xy) > 0:
            all_pts.append(xy)

    if not all_pts:
        raise ValueError("No valid projected border points found (invalid chirality or non-finite homography).")

    pts = np.vstack(all_pts)
    if np.any(np.abs(pts) > 1e7):
        raise ValueError("Projected canvas bounds overflow safe limit (|coord| > 1e7).")

    min_x, min_y = np.floor(pts.min(axis=0)).astype(np.int64)
    max_x, max_y = np.ceil(pts.max(axis=0)).astype(np.int64)

    cw = int(max_x - min_x)
    ch = int(max_y - min_y)
    if cw <= 0 or ch <= 0 or cw > 1e7 or ch > 1e7:
        raise ValueError(f"Invalid projected canvas dimensions: {cw}x{ch}.")

    T_offset = np.array(
        [[1.0, 0.0, float(-min_x)], [0.0, 1.0, float(-min_y)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return T_offset, (cw, ch)


def crop_to_mask(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crops both image and mask tightly to the bounding box of valid (mask > 0) pixels."""
    if img.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image/mask spatial mismatch: image {img.shape[:2]} vs mask {mask.shape[:2]}."
        )

    if mask.ndim == 3:
        mask_2d = np.any(mask > 0, axis=2).astype(np.uint8)
    else:
        mask_2d = (mask > 0).astype(np.uint8)

    coords = cv2.findNonZero(mask_2d)
    if coords is None:
        return img, mask

    x, y, w, h = cv2.boundingRect(coords)
    return img[y : y + h, x : x + w], mask[y : y + h, x : x + w]


def crop_black_borders(img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Trims outer invalid/zero-padded regions around the stitched panorama."""
    if mask is not None:
        cropped_img, _ = crop_to_mask(img, mask)
        return cropped_img

    if img.ndim == 2:
        non_black = (img > 0).astype(np.uint8)
    elif img.ndim == 3 and img.shape[2] == 1:
        non_black = (img[:, :, 0] > 0).astype(np.uint8)
    elif img.ndim == 3 and img.shape[2] == 4:
        non_black = ((img[:, :, 3] > 0) & np.any(img[:, :, :3] > 0, axis=2)).astype(np.uint8)
    else:
        non_black = np.any(img > 0, axis=2).astype(np.uint8)

    coords = cv2.findNonZero(non_black)
    if coords is None:
        return img

    x, y, w, h = cv2.boundingRect(coords)
    return img[y : y + h, x : x + w]
