"""Optional native DA3 sky segmentation and semantic image masks.

DA3 and torch are imported only when explicitly validating or using the backend.
Semantic masks use 255 for sky; they never replace white-is-valid feature masks.
"""

import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import re
import struct
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SKY_MODEL = Path("/data/models/depth-anything/DA3NESTED-GIANT-LARGE-1.1")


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


def _sdk_root(source_dir):
    if source_dir:
        source = Path(source_dir).expanduser().resolve()
        if not (source / "depth_anything_3").is_dir() and (source / "src" / "depth_anything_3").is_dir():
            source /= "src"
        package = source / "depth_anything_3"
    else:
        spec = importlib.util.find_spec("depth_anything_3")
        if spec is None:
            raise ModuleNotFoundError(
                "Optional DA3 sky segmentation requires depth-anything-3. "
                "Install requirements-sky.txt with pip --no-deps in the configured runtime, "
                "or provide sky.source_dir pointing to its SDK source."
            )
        if spec.origin is not None:
            package = Path(spec.origin).resolve().parent
        else:
            # The upstream SDK is a namespace package (no __init__.py).
            roots = [Path(value).resolve() for value in spec.submodule_search_locations or ()]
            package = next((value for value in roots if (value / "api.py").is_file()), None)
            if package is None:
                raise ValueError("Installed DA3 namespace package has no api.py")
    if not (package / "api.py").is_file():
        raise ValueError(f"DA3 SDK source does not contain depth_anything_3/api.py: {package}")
    return package


def _validate_model_files(model_dir):
    configuration, weights = model_dir / "config.json", model_dir / "model.safetensors"
    if not configuration.is_file() or not weights.is_file():
        raise ValueError(f"DA3 sky model needs local config.json and model.safetensors: {model_dir}")
    config = json.loads(configuration.read_text())
    if not isinstance(config, dict) or not config.get("model_name"):
        raise ValueError(f"DA3 model config must contain model_name: {configuration}")
    with weights.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Invalid DA3 safetensors header: {weights}")
        length = struct.unpack("<Q", length_bytes)[0]
        if not 2 <= length <= min(64 * 1024 * 1024, weights.stat().st_size - 8):
            raise ValueError(f"Invalid DA3 safetensors header length: {weights}")
        try:
            header = json.loads(handle.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid DA3 safetensors header JSON: {weights}") from error
    if not isinstance(header, dict):
        raise TypeError(f"Invalid DA3 safetensors header mapping: {weights}")
    return config


class DA3SkySegmenter:
    """Lazily load one local DA3 model, then return original-size binary masks.

    The nested checkpoint's metric branch exposes ``sky`` directly. Scores use
    the checkpoint's native head activation (currently ReLU), not a probability
    conversion. Keep FP32 weights and use CUDA autocast as in the DA3 API.
    """

    def __init__(self, model_dir, source_dir="", device="cuda", process_res=960, threshold=.5):
        if type(process_res) is not int or process_res <= 0:
            raise ValueError("Sky process_res must be a positive integer")
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Sky threshold must be finite and between 0 and 1")
        if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::\d+)?", device) is None:
            raise ValueError("DA3 sky device must be cpu, cuda, or cuda:<index>")
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.source_dir = str(Path(source_dir).expanduser().resolve()) if source_dir else ""
        self.device, self.process_res, self.threshold = device, process_res, float(threshold)
        self._model_config = _validate_model_files(self.model_dir)
        self._model, self._torch, self._identity, self._closed = None, None, None, False

    def model_identity(self):
        """Return a JSON identity without importing DA3 or allocating a model."""
        if self._identity is None:
            package = _sdk_root(self.source_dir)
            try:
                version = importlib.metadata.version("depth-anything-3")
            except importlib.metadata.PackageNotFoundError:
                version = None
            source_files = ("api.py", "model/da3.py", "model/dpt.py", "utils/io/input_processor.py")
            self._identity = {
                "model_dir": str(self.model_dir), "model_name": self._model_config["model_name"],
                "config_sha256": _sha256(self.model_dir / "config.json"),
                "weights_sha256": _sha256(self.model_dir / "model.safetensors"),
                "sdk_package": str(package), "sdk_version": version,
                "sdk_sources_sha256": {name: _sha256(package / name) for name in source_files if (package / name).is_file()},
            }
        return deepcopy(self._identity)

    @property
    def configuration(self):
        return {
            "backend": "native_da3_metric_sky_v1", "model_identity": self.model_identity(),
            "implementation_sha256": _sha256(Path(__file__)),
            "device": self.device, "process_res": self.process_res, "threshold": self.threshold,
            "processing": "DA3 upper_bound_resize; native sky scores >= threshold; nearest binary resize",
        }

    def validate_runtime(self):
        """Check optional runtime/model files/device without loading network weights."""
        _validate_model_files(self.model_dir)
        package = _sdk_root(self.source_dir)
        if self.device.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("DA3 sky segmentation requested CUDA but no CUDA device is available")
            if ":" in self.device and int(self.device.split(":", 1)[1]) >= torch.cuda.device_count():
                raise ValueError(f"DA3 sky CUDA device is unavailable: {self.device}")
        return {"model_dir": str(self.model_dir), "sdk_package": str(package), "device": self.device}

    def _import_da3(self):
        package = _sdk_root(self.source_dir)
        if self.source_dir and str(package.parent) not in sys.path:
            sys.path.insert(0, str(package.parent))
        try:
            api = importlib.import_module("depth_anything_3.api")
        except (ImportError, ModuleNotFoundError) as error:
            raise ImportError(f"Cannot import the optional DA3 runtime: {error}") from error
        if Path(api.__file__).resolve() != (package / "api.py").resolve():
            raise RuntimeError("A different DA3 SDK is already imported; use one SDK source per process")
        return api.DepthAnything3

    def _load(self):
        if self._closed:
            raise RuntimeError("DA3 sky segmenter is closed")
        if self._model is not None:
            return
        self.validate_runtime()
        import torch

        self._torch = torch
        da3 = self._import_da3()
        model = da3.from_pretrained(str(self.model_dir), local_files_only=True)
        self._model = model.to(self.device).eval()

    def __call__(self, image_rgb):
        image_rgb = np.asarray(image_rgb)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or min(image_rgb.shape[:2]) < 1:
            raise ValueError("DA3 sky input must be a nonempty uint8 RGB HxWx3 image")
        self._load()
        torch, model = self._torch, self._model
        images_cpu, _, _ = model._preprocess_inputs(
            [image_rgb], process_res=self.process_res, process_res_method="upper_bound_resize",
        )
        images, _, _ = model._prepare_model_inputs(images_cpu, None, None)
        metric = getattr(model.model, "da3_metric", model.model)
        cuda = self.device.startswith("cuda")
        device_context = torch.cuda.device(self.device) if cuda else nullcontext()
        with device_context, torch.inference_mode():
            autocast = (torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
                        if cuda else nullcontext())
            with autocast:
                output = metric(images)
        if "sky" not in output:
            raise ValueError("Selected DA3 model does not expose a sky head; choose a metric/mono sky model")
        scores = output["sky"].detach().float().cpu().numpy()
        if scores.ndim < 2 or any(size != 1 for size in scores.shape[:-2]):
            raise ValueError(f"DA3 sky head must return one score map, got shape {scores.shape}")
        scores = scores.reshape(scores.shape[-2:])
        if not np.isfinite(scores).all():
            raise ValueError("DA3 sky head returned non-finite scores")
        binary = (scores >= self.threshold).astype(np.uint8) * 255
        return cv2.resize(binary, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    def close(self):
        """Release all backend model references, including on a failed inference."""
        torch = self._torch
        self._model, self._torch, self._closed = None, None, True
        gc.collect()
        if torch is not None and self.device.startswith("cuda") and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


def validate_sky_runtime(model_dir, source_dir="", device="cuda"):
    """Fail early for explicitly enabled sky processing; never instantiate DA3."""
    return DA3SkySegmenter(model_dir, source_dir=source_dir, device=device).validate_runtime()


def _relative_name(value):
    name = Path(str(value).replace("\\", "/"))
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"Sky image name must be a relative path without traversal: {value}")
    return name


def generate_image_sky_masks(images_dir, image_names, output_dir, *, model_dir, source_dir="",
                             device="cuda", process_res=960, threshold=.5):
    """Write sky PNGs under output_dir, preserving relative stems and subfolders.

    This ordinary-image path does not rotate images or alter their pixel domain.
    Cache reuse verifies actual source bytes, binary mask bytes and model identity.
    """
    images_root, output = Path(images_dir).resolve(), Path(output_dir).resolve()
    if output == images_root or output in images_root.parents:
        raise ValueError("Sky output must be separate from the source image directory")
    names = [_relative_name(name) for name in image_names]
    mask_names = [name.with_suffix(".png") for name in names]
    if not names or len(set(names)) != len(names) or len(set(mask_names)) != len(mask_names):
        raise ValueError("Sky images must be nonempty with unique image names and PNG mask names")
    segmenter = DA3SkySegmenter(model_dir, source_dir, device, process_res, threshold)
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
