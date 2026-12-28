"""Optional, masked LoMa-B matching for pairs already chosen by the rig scheduler."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pycolmap as pc
import torch
from PIL import Image

from ffba.erp.masks import load_feature_mask, points_valid


def _batches(items, key, size):
    """Only batch images with the same budget or pairs with the same feature counts."""
    buckets = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    for items in buckets.values():
        for start in range(0, len(items), size):
            yield items[start : start + size]


def _prepare(path, mask_path, size, offset, detector_size):
    with Image.open(path) as source:
        if source.size != size or source.mode == "I;16":
            raise ValueError(f"Expected 8-bit LoMa image of size {size}: {path}")
        rgb = source.convert("RGB")
    valid = load_feature_mask(mask_path, size[::-1])
    mask = Image.fromarray(valid)
    if size[0] != size[1]:
        # Preserve rays when LoMa's square detector and descriptor resize the image.
        canvas = Image.new("RGB", (max(size), max(size)))
        canvas.paste(rgb, offset)
        rgb = canvas
        padded_mask = Image.new("1", rgb.size)
        padded_mask.paste(mask, offset)
        mask = padded_mask
    detector = np.asarray(rgb.resize(detector_size), dtype=np.float32) / 255
    descriptor = np.asarray(rgb.resize((784, 784)), dtype=np.float32) / 255
    resized = mask.resize(detector_size, Image.Resampling.NEAREST)
    return detector, descriptor, np.asarray(resized, dtype=bool), valid


def _images(batch, device):
    # Keep the detector and descriptor inputs in the native channels-last layout.
    tensor = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=True)


def _extract(model, paths, masks, image_size, limits, device):
    detector = model._detector
    size = (detector.resize, detector.resize)
    side = max(image_size)
    offset = tuple((side - dim) // 2 for dim in image_size)
    features = {}
    points = [np.empty((0, 2), np.float32) for _ in paths]
    batches = _batches(range(len(paths)), limits.__getitem__, 4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        while True:
            # Prefetch only the next batch, even on long sequences.
            while len(pending) < 2:
                batch = next(batches, None)
                if batch is None:
                    break
                pending.append(
                    [
                        (i, pool.submit(_prepare, paths[i], masks[i], image_size, offset, size))
                        for i in batch
                    ]
                )
            if not pending:
                break
            active = [(i, job.result()) for i, job in pending.popleft()]
            active = [(i, data) for i, data in active if data[3].any()]
            if not active:
                continue
            ids, data = zip(*active, strict=True)
            rgb, desc, mask, valid = zip(*data, strict=True)
            # Exclude people before top-K selection and again after subpixel refinement.
            xy = detector.detect(
                {"image": _images(rgb, device)},
                num_keypoints=limits[ids[0]],
                valid_mask=torch.from_numpy(np.stack(mask)).to(device),
            )["keypoints"]
            descriptors = model._descriptor.describe_keypoints(_images(desc, device), xy)[
                "descriptions"
            ]
            pixels = (xy.cpu().numpy().astype(np.float32) + 1) * side / 2
            pixels -= offset
            for k, i in enumerate(ids):
                good = np.flatnonzero(points_valid(pixels[k], valid[k]))
                if len(good):
                    points[i] = pixels[k, good]
                    idx = torch.as_tensor(good, device=device)
                    features[i] = xy[k, idx], descriptors[k, idx]
    return points, features


def _verify(pair, points, matches, image_size, K):
    i, j = pair
    camera = pc.Camera(
        camera_id=1,
        model="SIMPLE_PINHOLE",
        width=image_size[0],
        height=image_size[1],
        params=[(K[0, 0] + K[1, 1]) / 2, K[0, 2], K[1, 2]],
    )
    options = pc.TwoViewGeometryOptions()
    options.ransac.num_threads = 1
    max_error = 4 * max(image_size) / 1024
    scale = max_error / options.ransac.max_error
    options.ransac.max_error = max_error
    options.watermark_detection_max_error *= scale
    options.stationary_matches_max_error *= scale
    return pc.estimate_two_view_geometry(camera, points[i], camera, points[j], matches, options)


def _match(model, pairs, points, features, image_size, K):
    from third_party.LoMa.src.loma.loma import filter_matches

    geometries = {}
    pending = deque()

    def collect():
        pair, job = pending.popleft()
        geometry = job.result()
        if len(geometry.inlier_matches):
            geometries[pair] = geometry

    active = ((i, j) for i, j in pairs if i in features and j in features)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in _batches(active, lambda p: (len(points[p[0]]), len(points[p[1]])), 2):
            # The matcher expects xy0, xy1, descriptor0, descriptor1.
            inputs = [
                torch.stack([features[p[end]][field] for p in batch])
                for field in (0, 1)
                for end in (0, 1)
            ]
            scores = model(*inputs)["scores"]
            indices, _, _, _ = filter_matches(scores, model.cfg.filter_threshold)
            for pair, ids in zip(batch, indices.cpu().numpy(), strict=True):
                keep = ids >= 0
                if not keep.any():
                    continue
                matches = np.column_stack((np.flatnonzero(keep), ids[keep])).astype(np.uint32)
                if len(pending) == 4:
                    collect()
                pending.append((pair, pool.submit(_verify, pair, points, matches, image_size, K)))
        while pending:
            collect()
    return geometries


def run_loma_prior(image_paths, side, K, pairs, *, device, feature_masks, keypoint_limits):
    """Return work-pixel keypoints and verified matches indexed in the supplied path list."""
    image_size = (side, side) if np.isscalar(side) else side
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    from third_party.LoMa.src.loma import LoMa, LoMaB
    from third_party.LoMa.src.loma.device import device as runtime

    if runtime.type != device.type:
        raise RuntimeError(f"LoMa selected {runtime}, but {device} was requested")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        model = LoMa(LoMaB()).eval().to(device)
        with torch.inference_mode():
            points, features = _extract(
                model, image_paths, feature_masks, image_size, keypoint_limits, device
            )
            return points, _match(model, pairs, points, features, image_size, K)
    finally:
        torch.set_num_threads(previous)
