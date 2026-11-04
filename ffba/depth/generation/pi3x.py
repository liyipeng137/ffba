"""Generate pose-conditioned Pi3X camera-Z depth on a caller-owned RGB grid.

Only the repository's vendored Pi3X is loaded. Weights must already exist at a
local path or in the Hugging Face cache; this module never downloads weights.
Optional GPU dependencies remain lazy so configuration and geometry tools work
without torch installed.
"""

from __future__ import annotations

from contextlib import nullcontext
import gc
import importlib
from pathlib import Path
import sys

import numpy as np


def _resolve_checkpoint(checkpoint):
    """Resolve a local file or the existing official Hub snapshot, offline."""
    value = str(checkpoint or "yyfz233/Pi3X")
    revision = None
    if value == "yyfz233/Pi3X":
        try:
            from huggingface_hub import snapshot_download

            snapshot = Path(snapshot_download(repo_id=value, local_files_only=True))
        except (ImportError, OSError) as exc:
            raise FileNotFoundError(
                "Pi3X weights are not available in the local Hugging Face cache. "
                "Set global_depth.checkpoint to an existing local directory or weight file; "
                "global depth generation never downloads weights."
            ) from exc
        revision = snapshot.name
        path = snapshot
    else:
        path = Path(value).expanduser()
    if path.is_dir():
        candidates = [path / name for name in (
            "model.safetensors", "model.pt", "model.pth", "pytorch_model.bin"
        )]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(f"Pi3X checkpoint does not exist: {path}")
    if revision is None and path.parent.parent.name == "snapshots":
        revision = path.parent.name
    # Hub snapshots use model.safetensors -> blobs/<hash> symlinks. Keep the
    # snapshot filename so format dispatch does not mistake a blob for pickle.
    return path.absolute(), revision


def _validate_inputs(rgb_list, intrinsics, w2c):
    if len(rgb_list) < 2:
        raise ValueError("Pose-conditioned blocks require at least two images")
    images = np.stack([np.asarray(image) for image in rgb_list])
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("RGB images must have a common (H,W,3) grid")
    n, h, w, _ = images.shape
    if h % 14 or w % 14:
        raise ValueError(f"Input grid {(h, w)} must have both sides divisible by 14")
    integer_images = np.issubdtype(images.dtype, np.integer)
    images = images.astype(np.float32)
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 255:
        raise ValueError("RGB values must be finite and in [0,1] or [0,255]")
    if integer_images or images.max() > 1:
        images /= 255.0
    k = np.array(intrinsics, dtype=np.float32, copy=True)
    poses = np.array(w2c, dtype=np.float32, copy=True)
    if k.shape != (n, 3, 3) or not np.isfinite(k).all():
        raise ValueError("Intrinsics must be finite (N,3,3) matrices")
    if np.any(k[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("Camera focal lengths must be positive")
    if poses.shape == (n, 3, 4):
        bottom = np.broadcast_to([0, 0, 0, 1], (n, 1, 4))
        poses = np.concatenate([poses, bottom], axis=1).astype(np.float32)
    if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("w2c must be finite (N,4,4) matrices")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("w2c must have homogeneous last rows [0,0,0,1]")
    return np.ascontiguousarray(images), k, poses


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _pixel_maps(value, n, h, w, label):
    values = _numpy(value)
    expected = {(n, h, w), (n, h, w, 1), (1, n, h, w),
                (1, n, h, w, 1), (1, n, 1, h, w), (n, 1, h, w)}
    if values.shape not in expected:
        raise ValueError(f"{label} changed the input grid: {values.shape}, expected {(n, h, w)}")
    return np.ascontiguousarray(values.reshape(n, h, w), dtype=np.float32)


def _recover_intrinsics(local_points, h, w, native_offset, stride):
    """Fit diagnostic pinhole intrinsics to predicted rays; never change depth."""
    points = _numpy(local_points)
    yy, xx = np.meshgrid(np.arange(0, h, stride) + native_offset,
                         np.arange(0, w, stride) + native_offset, indexing="ij")
    result = []
    for frame in points:
        z = frame[..., 2]
        valid = np.isfinite(frame).all(axis=-1) & (z > 0)
        matrix = np.eye(3, dtype=np.float32)
        if valid.sum() < 16:
            matrix[:] = np.nan
        else:
            for axis, pixels in ((0, xx), (1, yy)):
                ray = frame[..., axis][valid] / z[valid]
                coeff, _, rank, _ = np.linalg.lstsq(
                    np.column_stack([ray, np.ones_like(ray)]), pixels[valid], rcond=None
                )
                if rank < 2:
                    matrix[axis, (axis, 2)] = np.nan
                else:
                    matrix[axis, axis], matrix[axis, 2] = coeff
        result.append(matrix)
    return np.stack(result)


def _load_pi3x_model(checkpoint, torch):
    source = Path(__file__).resolve().parents[3] / "feedforward"
    if not (source / "pi3x_model").is_dir():
        raise FileNotFoundError(f"Vendored Pi3X source directory is missing: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = importlib.import_module("pi3x_model.models.pi3x")
    geometry = importlib.import_module("pi3x_model.utils.geometry")
    if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError("A different pi3x_model package is already imported")
    model = module.Pi3X(use_multimodal=True)
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(checkpoint), device="cpu")
    else:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            state = state.get("model", state.get("state_dict", state))
    model.load_state_dict(state, strict=True)
    return model, float(geometry.get_pixel(1, 1)[0, 0]), str(Path(module.__file__).resolve())


class Pi3XDepthPredictor:
    """Reuse one loaded Pi3X for multiple blocks; call ``close`` when finished."""

    def __init__(self, options_dict=None, device="cuda"):
        self.options = dict(options_dict or {})
        self.checkpoint, self.checkpoint_revision = _resolve_checkpoint(self.options.get("checkpoint"))
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.seed = int(self.options.get("seed", 42))
        self.model, self.native_offset, self.source_file = _load_pi3x_model(self.checkpoint, torch)
        self.model = self.model.to(self.device).eval()
        self.last_cuda_stats = {}

    def _tensor(self, value):
        return self.torch.as_tensor(value, dtype=self.torch.float32, device=self.device)

    def _autocast(self):
        if self.device.type != "cuda":
            return nullcontext()
        if not self.torch.cuda.is_bf16_supported():
            raise RuntimeError("Pi3X global depth requires a CUDA device with bfloat16 support")
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16)

    def predict(self, rgb_numpy_list, intrinsics_np, w2c_np):
        if self.model is None:
            raise RuntimeError("Pi3X predictor is closed")
        images, k, w2c = _validate_inputs(rgb_numpy_list, intrinsics_np, w2c_np)
        n, h, w, _ = images.shape
        self.torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(self.device)
        # COLMAP's first pixel is at 0.5. Inspect the vendored helper rather
        # than assume that every Pi3X revision uses the same ray convention.
        shift = self.native_offset - 0.5
        model_k = k.copy()
        model_k[..., :2, 2] += shift
        with self.torch.inference_mode(), self._autocast():
            out = self.model(
                imgs=self._tensor(images).permute(0, 3, 1, 2)[None],
                intrinsics=self._tensor(model_k)[None],
                poses=self._tensor(np.linalg.inv(w2c))[None], with_prior=True,
                mask_add_ray=self.torch.ones((1, n), dtype=self.torch.bool, device=self.device),
                mask_add_pose=self.torch.ones((1, n), dtype=self.torch.bool, device=self.device),
            )
        depth = _pixel_maps(out["local_points"][..., 2], n, h, w, "Pi3X depth")
        confidence = _pixel_maps(out["conf"], n, h, w, "Pi3X confidence")
        c2w = _numpy(out["camera_poses"])[0]
        if c2w.shape != (n, 4, 4):
            raise ValueError(f"Unexpected predicted camera shape: {c2w.shape}")
        predicted_w2c = np.linalg.inv(c2w).astype(np.float32)
        stride = max(1, min(h, w) // 48)
        predicted_k = _recover_intrinsics(out["local_points"][0, :, ::stride, ::stride],
                                         h, w, self.native_offset, stride)
        predicted_k[..., :2, 2] -= shift
        self.last_cuda_stats = {}
        if self.device.type == "cuda":
            self.last_cuda_stats = {
                "cuda_peak_allocated_bytes": int(self.torch.cuda.max_memory_allocated(self.device)),
                "cuda_peak_reserved_bytes": int(self.torch.cuda.max_memory_reserved(self.device)),
            }
        metadata = {
            "model": "pi3x", "checkpoint": str(self.checkpoint),
            "checkpoint_revision": self.checkpoint_revision,
            "checkpoint_load_strict": True, "checkpoint_download": False,
            "source_file": self.source_file, "seed": self.seed,
            "input_size_hw": [h, w], "output_size_hw": [h, w],
            "internal_resize_or_crop": False, "depth_type": "camera_z",
            "intrinsics_convention": "colmap", "native_pixel_center_offset": self.native_offset,
            "intrinsics_principal_point_shift": shift,
            "pose_conditioning": "soft_all_frames", "output_pose_is_ba": False,
            "confidence_kind": "raw_logits", "confidence_filter_applied": False,
            "edge_filter_applied": False, "depth_scale": "raw_model_scale",
            "compute_dtype": "bfloat16" if self.device.type == "cuda" else "float32",
            "metric": _numpy(out["metric"]).tolist() if "metric" in out else None,
            "predicted_intrinsics_method": "least_squares_output_rays",
            **self.last_cuda_stats,
        }
        del out
        return {"depth": depth, "confidence": confidence,
                "predicted_w2c": predicted_w2c, "predicted_intrinsics": predicted_k,
                "metadata": metadata}

    def close(self):
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()


def load_pi3x(options_dict=None, device="cuda"):
    """Load the local/cached official weights into the repository's Pi3X model."""
    return Pi3XDepthPredictor(options_dict, device=device)
