"""Optional person segmentation and separate white-is-valid feature masks."""

import gc
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEFAULT_PERSON_MODEL = "yolo26n-seg.pt"
PERSON_CLASS = 0
SMALL_PERSON_BOX = 32


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _names(values):
    names = [Path(str(value).replace("\\", "/")) for value in values]
    if not names or any(name.is_absolute() or not name.parts or ".." in name.parts for name in names):
        raise ValueError("Mask image names must be nonempty relative paths without traversal")
    if len(set(names)) != len(names):
        raise ValueError("Mask image names must be unique")
    return names


def _separate_outputs(destinations, inputs):
    resolved = [path.resolve() for path in destinations]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Derived mask output paths must not collide")
    if set(resolved) & {path.resolve() for path in inputs if path is not None}:
        raise ValueError("Derived masks must not overwrite source images or input masks")


def _manifest_files(path):
    return [path, path.with_suffix(path.suffix + ".tmp"), path.with_suffix(".jsonl")]


def _read_binary_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Cannot read mask: {path}")
    if mask.ndim != 2 or mask.dtype != np.uint8 or tuple(mask.shape) != tuple(shape):
        raise ValueError(f"Mask must be single-channel uint8 with shape {tuple(shape)}: {path}")
    if not np.isin(mask, (0, 255)).all():
        raise ValueError(f"Mask must contain only binary values 0 and 255: {path}")
    return mask


def load_feature_mask(path, shape):
    """Read a strict binary work-resolution mask; return bool, True=valid."""
    return _read_binary_mask(path, shape) > 0


def points_valid(points, mask):
    """Select finite COLMAP image coordinates by floor pixel index and validity."""
    points, mask = np.asarray(points, dtype=float), np.asarray(mask)
    if points.ndim != 2 or points.shape[1] != 2 or mask.ndim != 2:
        raise ValueError("points_valid requires Nx2 coordinates and a 2D mask")
    height, width = mask.shape
    accepted = np.isfinite(points).all(axis=1)
    accepted &= (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    selected = np.flatnonzero(accepted)
    xy = np.floor(points[selected]).astype(np.int64)
    accepted[selected] = mask[xy[:, 1], xy[:, 0]] > 0
    return accepted


def _person_model_path(model):
    path = Path(str(model)).expanduser()
    if not path.is_file():
        cached = Path.home() / ".cache" / "ffba" / path.name
        if cached.is_file():
            path = cached
    if not path.is_file():
        raise ValueError(f"person.model must name an existing YOLO26 segmentation weight: {path}")
    return path.resolve()


class PersonSegmenter:
    """Segment every COCO person on one pinhole image.

    Ultralytics is imported only when a mask is actually requested. Masks are
    255 on people. Boxes smaller than 32 pixels are filled directly.
    """

    def __init__(self, model=DEFAULT_PERSON_MODEL, device="cuda", threshold=0.25, dilation=10):
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Person confidence must be between 0 and 1")
        if type(dilation) is not int or dilation < 0:
            raise ValueError("Person dilation must be a nonnegative integer")
        if not isinstance(device, str) or not device.startswith(("cpu", "cuda")):
            raise ValueError("Person device must be cpu or cuda")
        self.model_arg = str(model)
        self.device = str(device)
        self.threshold = float(threshold)
        self.dilation = dilation
        self._model = None
        self._resolved = None
        self._closed = False

    def _path(self):
        if self._resolved is None:
            self._resolved = _person_model_path(self.model_arg)
        return self._resolved

    @property
    def configuration(self):
        path = self._path()
        return {
            "backend": "yolo26_person_seg_v1", "implementation_sha256": _sha256(Path(__file__)),
            "model_path": str(path), "model_sha256": _sha256(path),
            "device": self.device, "confidence": self.threshold, "dilation": self.dilation,
            "class_id": PERSON_CLASS, "mask_convention": "255 person; 0 non-person",
        }

    def validate_runtime(self):
        return {"model": str(self._path()), "device": self.device}

    def _load(self):
        if self._closed:
            raise RuntimeError("Person segmenter is closed")
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self._path()))

    def segment(self, image):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
            raise ValueError("Person input must be a nonempty uint8 BGR HxWx3 image")
        self._load()
        result = self._model.predict(
            image, classes=[PERSON_CLASS], conf=self.threshold, imgsz=640,
            device=self.device, verbose=False,
        )[0]
        height, width = image.shape[:2]
        mask = np.zeros((height, width), np.uint8)
        if result.masks is not None:
            for polygon in result.masks.xy:
                if len(polygon) >= 3:
                    cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 255)
        boxes = None if result.boxes is None else result.boxes.xyxy
        if boxes is not None:
            if hasattr(boxes, "detach"):
                boxes = boxes.detach().cpu().numpy()
            boxes = np.asarray(boxes, dtype=float)
        if boxes is not None and len(boxes):
            for x1, y1, x2, y2 in boxes:
                if min(x2 - x1, y2 - y1) >= SMALL_PERSON_BOX:
                    continue
                xa, xb = np.clip(np.floor([x1, x2]).astype(int), 0, width)
                ya, yb = np.clip(np.floor([y1, y2]).astype(int), 0, height)
                if xb > xa and yb > ya:
                    mask[ya:yb, xa:xb] = 255
        if self.dilation > 0 and np.any(mask):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilation + 1,) * 2)
            mask = cv2.dilate(mask, kernel)
        return mask

    def close(self):
        self._model = None
        self._closed = True
        gc.collect()


def _fingerprint(configuration, inputs):
    payload = json.dumps({"configuration": configuration, "inputs": inputs}, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _previous_report(path, fingerprint):
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    if report.get("fingerprint") != fingerprint:
        raise ValueError(f"Mask cache identity changed; use a separate output directory: {path.parent}")
    journal = path.with_suffix(".jsonl")
    if report.get("status") == "running" and journal.is_file():
        records = {record["image_name"]: record for record in report.get("images", [])}
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            records[record["image_name"]] = record
        report["images"] = list(records.values())
    return report


def _start_progress(path, report):
    _write_json(path, report)
    path.with_suffix(".jsonl").write_text("")


def _append_progress(path, record):
    # Append small per-image records instead of rewriting the full input list
    # for every image. This also permits reuse after an interrupted inference.
    with path.with_suffix(".jsonl").open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")


def _read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read source image: {path}")
    return image


def _image_shape(path):
    try:
        with Image.open(path) as image:
            width, height = image.size
            # Match cv2.IMREAD_COLOR's orientation for ordinary EXIF JPEGs.
            if image.getexif().get(274, 1) in (5, 6, 7, 8):
                width, height = height, width
            return height, width
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read source image: {path}") from error


def _write_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask):
        raise OSError(f"Cannot write mask: {path}")


def _cached_mask(path, record, shape):
    if record is None:
        if path.exists():
            raise ValueError(f"Existing mask has no matching cache record: {path}")
        return False
    if not path.is_file():
        return False
    if record.get("mask_sha256") != _sha256(path):
        raise ValueError(f"Cached mask content changed: {path}")
    _read_binary_mask(path, shape)
    return True


def generate_person_masks(
    images_dir,
    image_names,
    output_dir,
    *,
    model=DEFAULT_PERSON_MODEL,
    device="cuda",
    threshold=0.25,
    dilation=10,
):
    """Generate white-person masks without changing images or training masks.

    Complete or interrupted caches are reused only for identical input bytes and
    backend configuration. Use a new output directory after changing either.
    """
    started = time.perf_counter()
    images_dir, output_dir = Path(images_dir).resolve(), Path(output_dir).resolve()
    names = _names(image_names)
    sources = [images_dir / name for name in names]
    destinations = [output_dir / name.with_suffix(".png") for name in names]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Person mask filenames collide after replacing image extensions")
    manifest_path = output_dir / "person_manifest.json"
    _separate_outputs([*destinations, *_manifest_files(manifest_path)], sources)
    inputs = [{"image_name": name.as_posix(), "image_sha256": _sha256(source)}
              for name, source in zip(names, sources, strict=True)]
    segmenter = PersonSegmenter(model, device, threshold, dilation)
    try:
        configuration = segmenter.configuration
        fingerprint = _fingerprint(configuration, inputs)
        previous = _previous_report(manifest_path, fingerprint)
        previous_records = {record["image_name"]: record for record in (previous or {}).get("images", [])}
        records, generated, cached, progress_started = [], 0, 0, False
        output_dir.mkdir(parents=True, exist_ok=True)
        for identity, source, destination in zip(inputs, sources, destinations, strict=True):
            shape = _image_shape(source)
            if _sha256(source) != identity["image_sha256"]:
                raise ValueError(f"Source image changed during mask generation: {source}")
            old = previous_records.get(identity["image_name"])
            if _cached_mask(destination, old, shape):
                record = old
                cached += 1
            else:
                image = _read_image(source)
                mask = segmenter.segment(image)
                if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape != shape or not np.isin(mask, (0, 255)).all():
                    raise ValueError("Person backend must return a binary uint8 mask at the input image size")
                if not progress_started:
                    _start_progress(manifest_path, {"status": "running", "fingerprint": fingerprint,
                                    "configuration": configuration, "inputs": inputs,
                                    "images": list(previous_records.values())})
                    progress_started = True
                _write_mask(destination, mask)
                record = {**identity, "mask_path": str(destination), "mask_sha256": _sha256(destination),
                          "shape": list(shape), "person_pixel_count": int(np.count_nonzero(mask))}
                generated += 1
            records.append(record)
            if progress_started:
                _append_progress(manifest_path, record)
        report = {"status": "complete", "fingerprint": fingerprint, "configuration": configuration,
                  "inputs": inputs, "images": records, "mask_dir": str(output_dir),
                  "mask_paths": [item["mask_path"] for item in records],
                  "generated": generated, "cached": cached,
                  "person_pixel_counts": [record["person_pixel_count"] for record in records],
                  "seconds": time.perf_counter() - started}
        _write_json(manifest_path, report)
        manifest_path.with_suffix(".jsonl").unlink(missing_ok=True)
        return report
    finally:
        segmenter.close()


def _mask_paths(values, length, label):
    if values is None:
        return [None] * length
    paths = [Path(path).resolve() if path is not None else None for path in values]
    if len(paths) != length:
        raise ValueError(f"{label} must have one mask path per image, in image_names order")
    return paths


def combine_feature_masks(
    images_dir,
    image_names,
    output_dir,
    *,
    base_masks=None,
    person_masks=None,
    sky_masks=None,
    source_fingerprints=None,
):
    """Write separate white-valid COLMAP masks: base AND NOT person AND NOT sky.

    Lists follow image_names order; None entries impose no restriction. Output
    names append '.png' to the full image name, matching COLMAP ImageReader.
    Existing source/training masks are never overwritten. All-empty outputs are
    retained so callers can keep their image indexing unchanged.
    """
    started = time.perf_counter()
    images_dir, output_dir = Path(images_dir).resolve(), Path(output_dir).resolve()
    names = _names(image_names)
    sources = [images_dir / name for name in names]
    destinations = [output_dir / (name.as_posix() + ".png") for name in names]
    groups = {"base": _mask_paths(base_masks, len(names), "base_masks"),
              "person": _mask_paths(person_masks, len(names), "person_masks"),
              "sky": _mask_paths(sky_masks, len(names), "sky_masks")}
    manifest_path = output_dir / "feature_mask_manifest.json"
    _separate_outputs([*destinations, *_manifest_files(manifest_path)],
                      [*sources, *(path for paths in groups.values() for path in paths)])
    inputs = []
    for index, (name, source) in enumerate(zip(names, sources, strict=True)):
        entry = {"image_name": name.as_posix(), "image_sha256": _sha256(source)}
        for label, paths in groups.items():
            path = paths[index]
            entry[label] = None if path is None else {"path": str(path), "sha256": _sha256(path)}
        inputs.append(entry)
    configuration = {"backend": "base_and_not_person_and_not_sky_v1",
                     "implementation_sha256": _sha256(Path(__file__)),
                     "source_fingerprints": source_fingerprints,
                     "mask_convention": "255 valid; 0 excluded"}
    fingerprint = _fingerprint(configuration, inputs)
    previous = _previous_report(manifest_path, fingerprint)
    previous_records = {record["image_name"]: record for record in (previous or {}).get("images", [])}
    records, generated, cached, progress_started = [], 0, 0, False
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (identity, source, destination) in enumerate(zip(inputs, sources, destinations, strict=True)):
        shape = _image_shape(source)
        if _sha256(source) != identity["image_sha256"]:
            raise ValueError(f"Source image changed during mask generation: {source}")
        old = previous_records.get(identity["image_name"])
        # Validate the source masks even when an output is already cached.
        valid = np.ones(shape, dtype=bool)
        for label, paths in groups.items():
            path = paths[index]
            if path is not None:
                selected = load_feature_mask(path, shape)
                if _sha256(path) != identity[label]["sha256"]:
                    raise ValueError(f"Input mask changed during feature-mask generation: {path}")
                valid &= selected if label == "base" else ~selected
        if _cached_mask(destination, old, shape):
            record = old
            cached += 1
        else:
            if not progress_started:
                _start_progress(manifest_path, {"status": "running", "fingerprint": fingerprint,
                                "configuration": configuration, "inputs": inputs,
                                "images": list(previous_records.values())})
                progress_started = True
            _write_mask(destination, valid.astype(np.uint8) * 255)
            record = {"image_name": identity["image_name"], "mask_path": str(destination),
                      "mask_sha256": _sha256(destination), "shape": list(shape),
                      "valid_pixel_count": int(np.count_nonzero(valid))}
            generated += 1
        records.append(record)
        if progress_started:
            _append_progress(manifest_path, record)
    counts = [record["valid_pixel_count"] for record in records]
    report = {"status": "complete", "fingerprint": fingerprint, "configuration": configuration,
              "inputs": inputs, "images": records, "mask_dir": str(output_dir),
              "mask_paths": [item["mask_path"] for item in records],
              "generated": generated, "cached": cached, "valid_pixel_counts": counts,
              "empty_indices": [index for index, count in enumerate(counts) if count == 0],
              "seconds": time.perf_counter() - started}
    _write_json(manifest_path, report)
    manifest_path.with_suffix(".jsonl").unlink(missing_ok=True)
    return report
