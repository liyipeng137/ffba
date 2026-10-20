"""Optional person segmentation and separate white-is-valid feature masks."""

import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PORTRAIT_REVISION = "b6561965a70070d9143fd9e558f6ca3c481510db"
DEFAULT_PORTRAIT_MODEL = "ZhengPeng7/BiRefNet-portrait"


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


class PortraitMasker:
    def __init__(
        self,
        device="cuda",
        detector="yolov8n.pt",
        threshold=0.25,
        dilation=10,
        model=DEFAULT_PORTRAIT_MODEL,
    ):
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Person detector threshold must be between 0 and 1")
        if type(dilation) is not int or dilation < 0:
            raise ValueError("Person dilation must be a nonnegative integer")
        self.device = str(device)
        self.threshold = float(threshold)
        self.dilation = dilation
        self.detector_name, self.model_name = str(detector), str(model)
        detector_path = Path(detector).expanduser()
        if detector_path.parent == Path(".") and not detector_path.is_file():
            detector_path = Path.home() / ".cache" / "ffba" / detector_path.name
        self.detector_path = detector_path.resolve()
        self.detector, self.model, self.dtype, self._torch, self._closed = None, None, None, None, False

    @property
    def configuration(self):
        versions = {}
        for name in ("ultralytics", "transformers"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        return {
            "backend": "all_person_yolo_birefnet_v1", "implementation_sha256": _sha256(Path(__file__)),
            "device": self.device, "detector": self.detector_name,
            "detector_path": str(self.detector_path),
            "detector_sha256": _sha256(self.detector_path) if self.detector_path.is_file() else None,
            "detector_confidence": self.threshold, "dilation_work_pixels": self.dilation,
            "model": self.model_name,
            "revision": PORTRAIT_REVISION if self.model_name == DEFAULT_PORTRAIT_MODEL else None,
            "runtime_versions": versions, "mask_convention": "255 person; 0 non-person",
        }

    def _load(self):
        if self._closed:
            raise RuntimeError("Person masker is closed")
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageSegmentation
        from transformers.utils import logging
        from ultralytics import YOLO

        self._torch = torch
        self.detector_path.parent.mkdir(parents=True, exist_ok=True)
        self.detector = YOLO(str(self.detector_path))
        kwargs = {"trust_remote_code": True}
        if self.model_name == DEFAULT_PORTRAIT_MODEL:
            kwargs["revision"] = PORTRAIT_REVISION
        logging.disable_progress_bar()
        self.model = (
            AutoModelForImageSegmentation.from_pretrained(self.model_name, **kwargs)
            .eval()
            .to(self.device)
        )
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model.to(dtype=self.dtype)

    def _refine(self, image, box):
        import torch

        h, w = image.shape[:2]
        x1, y1, x2, y2 = np.asarray(box, dtype=float)
        dx, dy = (x2 - x1) * 0.08, (y2 - y1) * 0.08
        x1, y1 = np.floor([x1 - dx, y1 - dy]).astype(int)
        x2, y2 = np.ceil([x2 + dx, y2 + dy]).astype(int)
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        mask = np.zeros((h, w), np.uint8)
        if x2 <= x1 or y2 <= y1:
            return mask
        # A conservative bbox is adequate for distant people with very few pixels.
        if min(x2 - x1, y2 - y1) < 32:
            mask[y1:y2, x1:x2] = 255
            return mask
        rgb = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        tensor = (
            tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        with torch.inference_mode():
            probability = (
                self.model(tensor[None].to(self.device, dtype=self.dtype))[-1]
                .sigmoid()[0, 0]
                .float()
                .cpu()
                .numpy()
            )
        probability = cv2.resize(
            probability, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
        )
        mask[y1:y2, x1:x2] = (probability >= 0.5).astype(np.uint8) * 255
        return mask

    def mask_views(self, images):
        images = list(images)
        if not images:
            return []
        if any(image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 for image in images):
            raise ValueError("Person masker inputs must be uint8 BGR HxWx3 images")
        self._load()
        results = self.detector.predict(
            images,
            classes=[0],
            conf=self.threshold,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        output = []
        for image, result in zip(images, results, strict=True):
            mask = np.zeros(image.shape[:2], np.uint8)
            for box in result.boxes.xyxy.cpu().numpy():
                mask |= self._refine(image, box)
            if self.dilation > 0:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * self.dilation + 1, 2 * self.dilation + 1)
                )
                mask = cv2.dilate(mask, kernel)
            output.append(mask)
        return output

    def close(self):
        torch = self._torch
        self.detector, self.model, self.dtype, self._torch, self._closed = None, None, None, None, True
        gc.collect()
        if torch is not None and self.device.startswith("cuda") and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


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
    device="cuda",
    detector="yolov8n.pt",
    threshold=0.25,
    dilation=10,
    model=DEFAULT_PORTRAIT_MODEL,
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
    masker = PortraitMasker(device=device, detector=detector, threshold=threshold, dilation=dilation, model=model)
    try:
        configuration = masker.configuration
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
                mask = masker.mask_views([image])[0]
                if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape != shape or not np.isin(mask, (0, 255)).all():
                    raise ValueError("Person backend must return a binary uint8 mask at the input image size")
                # YOLO can download its weights on the first inference. Bind the
                # actual downloaded file before persisting the first cache record.
                actual_configuration = masker.configuration
                if actual_configuration != configuration:
                    if previous is not None or records:
                        raise ValueError("Person backend identity changed during mask generation")
                    configuration = actual_configuration
                    fingerprint = _fingerprint(configuration, inputs)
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
        masker.close()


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
