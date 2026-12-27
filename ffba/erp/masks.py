"""Person exclusion for matching only. White pixels are valid."""

import cv2
import numpy as np


def load_feature_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Cannot read mask: {path}")
    if mask.ndim != 2 or mask.dtype != np.uint8 or tuple(mask.shape) != tuple(shape):
        raise ValueError(f"Mask must be single-channel uint8 with shape {tuple(shape)}: {path}")
    if not np.isin(mask, (0, 255)).all():
        raise ValueError(f"Mask must contain only binary values 0 and 255: {path}")
    return mask > 0


def points_valid(points, mask):
    """Select finite COLMAP image coordinates by floor pixel index and validity."""
    points, mask = np.asarray(points, dtype=float), np.asarray(mask)
    if points.ndim != 2 or points.shape[1] != 2 or mask.ndim != 2:
        raise ValueError("points_valid requires Nx2 coordinates and a 2D mask")
    height, width = mask.shape
    accepted = np.isfinite(points).all(axis=1)
    accepted &= (
        (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    )
    selected = np.flatnonzero(accepted)
    xy = np.floor(points[selected]).astype(np.int64)
    accepted[selected] = mask[xy[:, 1], xy[:, 0]] > 0
    return accepted


def _person_mask(model, image, device):
    result = model.predict(image, classes=[0], conf=0.25, imgsz=640, device=device, verbose=False)[
        0
    ]
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    if result.masks is not None:
        for polygon in result.masks.xy:
            if len(polygon) >= 3:
                cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 255)
    # Tiny detections may have no usable segmentation polygon.
    if result.boxes is not None:
        for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
            if min(x2 - x1, y2 - y1) < 32:
                mask[max(0, int(y1)) : int(np.ceil(y2)), max(0, int(x1)) : int(np.ceil(x2))] = 255
    if mask.any():
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    return mask


def prepare_masks(paths, directory, model_path, device, low_hw):
    if model_path:
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        directory.mkdir()
    masks = []
    for path in paths:
        target = directory / (path.name + ".png")
        if model_path:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                raise ValueError(f"Unreadable image: {path}")
            valid = 255 - _person_mask(model, bgr, device)
            if not cv2.imwrite(str(target), valid):
                raise OSError(f"Could not write mask: {target}")
        else:
            valid = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
            if valid is None:
                raise FileNotFoundError(target)
        masks.append(cv2.resize(valid, low_hw[::-1], interpolation=cv2.INTER_NEAREST) > 0)
    return np.stack(masks)
