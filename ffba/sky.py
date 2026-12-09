"""Shared skyseg masks for pinhole work images.

onnxruntime is imported only when sky segmentation is actually used.
Semantic masks use 255 for sky and stay separate from white-is-valid feature masks.
"""

import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

INPUT_SIZE = 320
# Published skyseg cutoff: after per-image min-max, values below 32/255 are non-sky.
DEFAULT_THRESHOLD = 32 / 255
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _model_path(model_dir):
    path = Path(model_dir).expanduser()
    if not str(path).strip() or not path.is_file():
        raise ValueError(f"sky.model_dir must name an existing skyseg ONNX file: {path}")
    return path.resolve()


def _providers(device):
    import onnxruntime

    if device.startswith("cuda"):
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError(
                "Sky segmentation requires CUDAExecutionProvider. "
                "Install onnxruntime-gpu from requirements-sky.txt."
            )
        device_id = int(device.split(":", 1)[1]) if ":" in device else 0
        return [("CUDAExecutionProvider", {"device_id": device_id})]
    return ["CPUExecutionProvider"]


def _inference_session(model_path, device):
    import onnxruntime

    providers = _providers(device)
    session = onnxruntime.InferenceSession(str(model_path), providers=providers)
    return session, session.get_providers()[0]


class SkySegmenter:
    """Load one local skyseg ONNX file and return original-size binary masks."""

    def __init__(self, model_dir, device="cuda", threshold=DEFAULT_THRESHOLD):
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Sky threshold must be finite and between 0 and 1")
        if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::\d+)?", device) is None:
            raise ValueError("Sky device must be cpu, cuda, or cuda:<index>")
        self.model_path = _model_path(model_dir)
        self.device = device
        self.threshold = float(threshold)
        self._session = None
        self._provider = None
        self._closed = False

    @property
    def configuration(self):
        return {
            "backend": "skyseg_onnx_v1",
            "model_path": str(self.model_path),
            "model_sha256": _sha256(self.model_path),
            "implementation_sha256": _sha256(Path(__file__)),
            "device": self.device,
            "input_size": INPUT_SIZE,
            "threshold": self.threshold,
            "processing": "320 square resize; ImageNet norm; first ONNX output min-max; "
                          "sky where normalized score >= threshold; linear resize",
        }

    def validate_runtime(self):
        _model_path(self.model_path)
        return {"model": str(self.model_path), "device": self.device, "providers": _providers(self.device)}

    def _session_or_load(self):
        if self._closed:
            raise RuntimeError("Sky segmenter is closed")
        if self._session is None:
            self._session, self._provider = _inference_session(self.model_path, self.device)
        return self._session

    def __call__(self, image_rgb):
        image_rgb = np.asarray(image_rgb)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or min(image_rgb.shape[:2]) < 1:
            raise ValueError("Sky input must be a nonempty uint8 RGB HxWx3 image")
        session = self._session_or_load()
        resized = cv2.resize(image_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        blob = ((resized.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)
        blob = np.ascontiguousarray(blob[None])
        output = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: blob})
        score = np.asarray(output[0], np.float32).squeeze()
        if score.ndim != 2 or not np.isfinite(score).all():
            raise ValueError(f"skyseg must return one finite score map, got shape {np.shape(output[0])}")
        span = float(score.max() - score.min())
        if span <= 1e-8:
            normalized = np.clip(score, 0, 1)
        else:
            normalized = (score - float(score.min())) / span
        resized_score = cv2.resize(normalized, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.where(resized_score >= self.threshold, 255, 0).astype(np.uint8)

    def close(self):
        self._session = None
        self._provider = None
        self._closed = True


def validate_sky_runtime(model_dir, device="cuda"):
    """Fail early for an enabled sky model without running inference."""
    return SkySegmenter(model_dir, device=device).validate_runtime()


def _relative_name(value):
    name = Path(str(value).replace("\\", "/"))
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"Sky image name must be a relative path without traversal: {value}")
    return name


def generate_image_sky_masks(images_dir, image_names, output_dir, *, model_dir,
                             device="cuda", threshold=DEFAULT_THRESHOLD):
    """Write sky PNGs under output_dir, preserving relative stems and subfolders.

    Ordinary images and dual-fisheye pinhole views use this same path. It does
    not rotate images or change their pixel grid. Cache reuse checks source
    bytes, mask bytes and model identity.
    """
    images_root, output = Path(images_dir).resolve(), Path(output_dir).resolve()
    if output == images_root or output in images_root.parents:
        raise ValueError("Sky output must be separate from the source image directory")
    names = [_relative_name(name) for name in image_names]
    mask_names = [name.with_suffix(".png") for name in names]
    if not names or len(set(names)) != len(names) or len(set(mask_names)) != len(mask_names):
        raise ValueError("Sky images must be nonempty with unique image names and PNG mask names")
    segmenter = SkySegmenter(model_dir, device, threshold)
    try:
        configuration = segmenter.configuration
        fingerprint = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "sky_manifest.json"
        previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        cached = {record["image_name"]: record for record in previous.get("images", [])} if previous.get("fingerprint") == fingerprint else {}
        records, generated = [], 0
        started = time.time()
        for name, mask_name in zip(names, mask_names, strict=True):
            source, destination = images_root / name, output / mask_name
            source_hash = _sha256(source)
            prior = cached.get(name.as_posix())
            reusable = prior is not None and prior.get("source_sha256") == source_hash and destination.is_file()
            if reusable:
                reusable = prior.get("mask_sha256") == _sha256(destination)
            if reusable:
                mask = cv2.imread(str(destination), cv2.IMREAD_GRAYSCALE)
                reusable = mask is not None and list(mask.shape) == prior["shape"] and np.isin(mask, (0, 255)).all()
            if reusable:
                records.append(prior)
                continue
            bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot read sky source image: {source}")
            mask = segmenter(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if mask.shape != bgr.shape[:2] or mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
                raise ValueError(f"Sky segmenter returned invalid mask for {source}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), mask):
                raise ValueError(f"Cannot write sky mask: {destination}")
            records.append({"image_name": name.as_posix(), "mask_name": mask_name.as_posix(),
                            "source_sha256": source_hash, "mask_sha256": _sha256(destination),
                            "shape": list(mask.shape), "sky_fraction": float((mask > 127).mean())})
            generated += 1
            _write_json(manifest_path, {"status": "running", "fingerprint": fingerprint,
                                        "configuration": configuration, "images": records})
        report = {"status": "complete", "fingerprint": fingerprint, "configuration": configuration,
                  "images_dir": str(images_root), "mask_dir": str(output),
                  "mask_convention": "255 sky; 0 non-sky; separate from white-is-valid masks",
                  "num_images": len(records), "num_generated": generated, "num_cached": len(records) - generated,
                  "mean_sky_fraction": float(np.mean([record["sky_fraction"] for record in records])),
                  "seconds": time.time() - started, "images": records}
        _write_json(manifest_path, report)
        return report
    finally:
        segmenter.close()
