import cv2
import numpy as np


def _to_gray(img: np.ndarray) -> np.ndarray:
    """Converts a BGR/BGRA/grayscale image to single-channel uint8 grayscale."""
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _spatial_bucket_features(
    kp: list[cv2.KeyPoint],
    des: np.ndarray,
    img_shape: tuple[int, int],
    max_features: int,
    grid_size: tuple[int, int] = (4, 4),
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    """Limits keypoints to max_features while spreading them across a spatial grid."""
    if len(kp) <= max_features:
        return kp, des

    h, w = img_shape[:2]
    rows, cols = grid_size
    num_cells = rows * cols
    cell_h = max(h / rows, 1.0)
    cell_w = max(w / cols, 1.0)

    buckets: list[list[int]] = [[] for _ in range(num_cells)]
    for idx, k in enumerate(kp):
        r = min(max(int(k.pt[1] / cell_h), 0), rows - 1)
        c = min(max(int(k.pt[0] / cell_w), 0), cols - 1)
        buckets[r * cols + c].append(idx)

    for bucket in buckets:
        bucket.sort(key=lambda i: kp[i].response, reverse=True)

    per_cell = max_features // num_cells
    selected: list[int] = []
    leftover: list[int] = []
    for bucket in buckets:
        selected.extend(bucket[:per_cell])
        leftover.extend(bucket[per_cell:])

    remaining = max_features - len(selected)
    if remaining > 0 and leftover:
        leftover.sort(key=lambda i: kp[i].response, reverse=True)
        selected.extend(leftover[:remaining])

    selected_kp = [kp[i] for i in selected]
    selected_des = des[selected]
    return selected_kp, selected_des


def extract_features(
    img: np.ndarray,
    method: str = "sift",
    max_features: int = 4000,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Extracts classical local features using SIFT, ORB, or AKAZE."""
    if img is None or img.size == 0:
        return [], None

    algo = method.lower()
    if algo not in ("sift", "orb", "akaze"):
        raise ValueError(f"Unsupported feature method '{method}'. Expected 'sift', 'orb', or 'akaze'.")

    try:
        gray = _to_gray(img)
        if gray.size == 0:
            return [], None

        if algo == "sift":
            detector = cv2.SIFT_create(nfeatures=max(int(max_features), 0))
        elif algo == "orb":
            detector = cv2.ORB_create(nfeatures=max(int(max_features), 0))
        else:
            if not hasattr(cv2, "AKAZE_create"):
                return [], None
            detector = cv2.AKAZE_create()

        kp, des = detector.detectAndCompute(gray, None)
    except cv2.error:
        return [], None

    if not kp or des is None or len(des) == 0:
        return [], None

    kp_list = list(kp)
    if max_features > 0 and len(kp_list) > max_features:
        kp_list, des = _spatial_bucket_features(kp_list, des, gray.shape[:2], max_features)

    return kp_list, des


def match_features(
    kp1: list[cv2.KeyPoint],
    des1: np.ndarray | None,
    kp2: list[cv2.KeyPoint],
    des2: np.ndarray | None,
    ratio_thresh: float = 0.75,
    cross_check: bool = True,
    use_flann: bool = True,
    method: str = "sift",
) -> tuple[np.ndarray, np.ndarray]:
    """Matches descriptors with Lowe's ratio test and optional mutual cross-check."""
    empty_pts = np.empty((0, 2), dtype=np.float32)
    if (
        des1 is None
        or des2 is None
        or not kp1
        or not kp2
        or len(des1) < 2
        or len(des2) < 2
        or des1.ndim != 2
        or des2.ndim != 2
        or des1.shape[1] != des2.shape[1]
    ):
        return empty_pts.copy(), empty_pts.copy()

    algo = method.lower()
    is_binary = algo in ("orb", "akaze") or des1.dtype == np.uint8

    if use_flann and not is_binary and len(des1) >= 5 and len(des2) >= 5:
        d1 = np.asarray(des1, dtype=np.float32)
        d2 = np.asarray(des2, dtype=np.float32)
        index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
        search_params = dict(checks=50)
        matcher: cv2.DescriptorMatcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
        d1, d2 = des1, des2
        matcher = cv2.BFMatcher(norm_type)

    fwd_raw = matcher.knnMatch(d1, d2, k=2)
    fwd_matches: dict[int, int] = {}
    for pair in fwd_raw:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                fwd_matches[m.queryIdx] = m.trainIdx

    if not fwd_matches:
        return empty_pts.copy(), empty_pts.copy()

    if cross_check:
        rev_raw = matcher.knnMatch(d2, d1, k=2)
        rev_matches: dict[int, int] = {}
        for pair in rev_raw:
            if len(pair) == 2:
                m, n = pair
                if m.distance < ratio_thresh * n.distance:
                    rev_matches[m.queryIdx] = m.trainIdx

        good_pairs = [(i, j) for i, j in fwd_matches.items() if rev_matches.get(j) == i]
    else:
        good_pairs = list(fwd_matches.items())

    if not good_pairs:
        return empty_pts.copy(), empty_pts.copy()

    good_src = np.array([kp1[i].pt for i, _ in good_pairs], dtype=np.float32)
    good_dst = np.array([kp2[j].pt for _, j in good_pairs], dtype=np.float32)
    return good_src, good_dst


def extract_and_match_features(
    img1: np.ndarray,
    img2: np.ndarray,
    ratio_thresh: float = 0.75,
    method: str = "sift",
    max_features: int = 4000,
    cross_check: bool = True,
    use_flann: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Detects keypoints and filters matches using Lowe's ratio test and optional cross-check."""
    kp1, des1 = extract_features(img1, method=method, max_features=max_features)
    kp2, des2 = extract_features(img2, method=method, max_features=max_features)
    return match_features(
        kp1,
        des1,
        kp2,
        des2,
        ratio_thresh=ratio_thresh,
        cross_check=cross_check,
        use_flann=use_flann,
        method=method,
    )