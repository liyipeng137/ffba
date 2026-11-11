"""Whole-collection SOLV3R initialization; dense outputs are diagnostics only."""

import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from ffba.initialization.images import (
    build_two_resolution_image_tensors,
    load_image_tensors_from_dir,
)
from ffba.initialization.retrieval import get_sim_matrix
from ffba.types import Merg3rCoarseState


SOLV3R_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "feedforward" / "solv3r"
SOLV3R_VENDOR_REVISION = "be27d290dce2b51826b26d9a7c50b14e43108d22"


def resolve_solv3r_checkpoint(checkpoint):
    """Resolve a local file/directory or an already cached HF model, without network access."""
    checkpoint = str(checkpoint).strip()
    if not checkpoint:
        raise ValueError("SOLV3R checkpoint must name a local file or an offline cached model")
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        path = path / "solv3r.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"SOLV3R checkpoint directory has no solv3r.safetensors: {path.parent}")
    if path.is_file():
        return path.resolve()
    if path.is_absolute() or checkpoint.startswith((".", "~")) or path.suffix == ".safetensors":
        raise FileNotFoundError(f"SOLV3R checkpoint does not exist: {path}")
    from huggingface_hub import hf_hub_download

    try:
        cached = hf_hub_download(checkpoint, "solv3r.safetensors", local_files_only=True)
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(
            f"SOLV3R weights are not cached offline for {checkpoint!r}; provide a local checkpoint"
        ) from exc
    path = Path(cached).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SOLV3R cached checkpoint does not exist: {path}")
    return path


def _checkpoint_identity(path):
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
            if not checkpoint.keys():
                raise ValueError("checkpoint contains no tensors")
    except Exception as exc:
        raise ValueError(f"Invalid SOLV3R safetensors checkpoint: {path}: {exc}") from exc
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _load_solv3r_api():
    package_root = SOLV3R_PACKAGE_ROOT.resolve()
    if not (package_root / "__init__.py").is_file():
        raise FileNotFoundError(f"Vendored SOLV3R package is missing: {package_root}")
    loaded = sys.modules.get("solv3r")
    if loaded is not None and Path(loaded.__file__).resolve().parent != package_root:
        raise ImportError("A different solv3r package is already imported; start FFBA in a fresh process")
    parent = str(package_root.parent)
    if parent in sys.path:
        sys.path.remove(parent)
    sys.path.insert(0, parent)
    module = importlib.import_module("solv3r")
    if Path(module.__file__).resolve().parent != package_root:
        raise ImportError(f"Expected vendored SOLV3R at {package_root}, got {module.__file__}")
    return module.Solv3R, module.cameras_from_prediction


def _implementation_identity():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__).resolve(), root / "ffba/initialization/images.py",
             root / "ffba/initialization/retrieval.py", *SOLV3R_PACKAGE_ROOT.rglob("*.py")]
    digest = hashlib.sha256()
    relative_names = []
    for path in sorted(files):
        relative = path.relative_to(root).as_posix()
        relative_names.append(relative)
        digest.update(relative.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return {"vendor_revision": SOLV3R_VENDOR_REVISION, "sha256": digest.hexdigest(),
            "files": relative_names}


def load_solv3r_images(image_names, long_side):
    """Use the FFBA-selected order and SOLV3R's full-image resize/pixel convention."""
    tensors, source_sizes = [], []
    size = None
    for name in image_names:
        with Image.open(name) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            width, height = image.size
            scale = long_side / max(width, height)
            current = (max(14, round(height * scale / 14) * 14),
                       max(14, round(width * scale / 14) * 14))
            if size is None:
                size = current
            elif current != size:
                raise ValueError(f"SOLV3R images must have a common resized shape: {size} versus {current} ({name})")
            tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        tensors.append(F.interpolate(tensor[None], size=size, mode="bilinear",
                                     align_corners=False, antialias=True).clamp(0, 1))
        source_sizes.append((width, height))
    if not tensors:
        raise ValueError("No images selected for SOLV3R initialization")
    return torch.cat(tensors), source_sizes


def map_solv3r_intrinsics_to_work(intrinsics, model_size_hw, source_sizes_wh, records=None):
    """Map continuous pixel-center K through full-source resize and the existing work-image crop."""
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if intrinsics.shape != (len(source_sizes_wh), 3, 3):
        raise ValueError("SOLV3R intrinsics must have shape (N,3,3) matching the selected images")
    if not np.isfinite(intrinsics).all() or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("SOLV3R intrinsics must be finite with positive focal lengths")
    if records is not None and len(records) != len(source_sizes_wh):
        raise ValueError("Work-image records must match the selected SOLV3R images")
    height, width = model_size_hw
    result, mapping = [], []
    for index, (source_width, source_height) in enumerate(source_sizes_wh):
        model_to_source = np.diag([source_width / width, source_height / height, 1.0])
        source_to_work = np.eye(3)
        if records is not None:
            record = records[index]
            if tuple(record.source_size_wh) != (source_width, source_height):
                raise ValueError(f"Source image size changed while preparing {record.relative_path}")
            work_base_width, work_base_height = record.high_base_size_wh
            left, top, _, _ = record.high_crop_box
            source_to_work = np.array([[work_base_width / source_width, 0, -left],
                                       [0, work_base_height / source_height, -top], [0, 0, 1]])
        source_K = model_to_source @ intrinsics[index]
        work_K = source_to_work @ source_K
        result.append(work_K)
        mapping.append({"source_size_wh": [source_width, source_height],
                        "model_to_source": model_to_source.tolist(),
                        "source_to_work": source_to_work.tolist(),
                        "intrinsic_source": source_K.tolist(), "intrinsic_work": work_K.tolist()})
    return np.asarray(result, dtype=np.float32), mapping


def _write_dense_diagnostics(folder, prediction, image_names):
    frames = []
    for index, name in enumerate(image_names):
        # Keep the image extension, so a/frame.jpg and a/frame.png never collide.
        relative = Path(name + ".npy")
        depth_path = folder / "depth_npy" / relative
        confidence_path = folder / "confidence_npy" / relative
        depth_path.parent.mkdir(parents=True, exist_ok=True)
        confidence_path.parent.mkdir(parents=True, exist_ok=True)
        depth = prediction["depth"][index, ..., 0].detach().float().cpu().numpy()
        confidence = prediction["depth_conf"][index].detach().float().cpu().numpy()
        np.save(depth_path, depth)
        np.save(confidence_path, confidence)
        frames.append({"input_index": index, "image_name": name,
                       "depth_npy": str(depth_path.relative_to(folder)),
                       "confidence_npy": str(confidence_path.relative_to(folder)),
                       "finite_positive_depth_pixels": int((np.isfinite(depth) & (depth > 0)).sum())})
    return frames


def run_solv3r_initial_stage(args, output_dir):
    from ffba.initialization.stage import build_pose_pairs, summarize_pair_graph

    started = time.time()
    checkpoint = resolve_solv3r_checkpoint(args.solv3r_checkpoint)
    checkpoint_info = _checkpoint_identity(checkpoint)
    model_class, recover_cameras = _load_solv3r_api()
    implementation = _implementation_identity()
    folder = Path(output_dir) / "solv3r_initialization"
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "model": "solv3r", "checkpoint": checkpoint_info,
                "implementation": implementation,
                "source_root": str(SOLV3R_PACKAGE_ROOT.resolve()), "calls": args.solv3r_calls,
                "long_side": args.solv3r_long_side, "mode": "offline_all_views",
                "diagnostic_only": True, "downstream_depth_enabled": False,
                "depth_grid": "full_image_model_grid", "depth_modified": False,
                "confidence_semantics": "raw SOLV3R exp(logit)+1; not a probability",
                "pose_convention": "OpenCV camera-to-world; FFBA extrinsic is its inverse",
                "pixel_convention": "continuous pixel centers; resize scales then work crop subtracts offsets"}
    model = context = state_tokens = prediction = inference_images = None
    try:
        if args.image_pyramid:
            pyramid = build_two_resolution_image_tensors(
                args.dataset, Path(output_dir) / "image_pyramid",
                stage1_downscale_n=args.stage1_downscale_n, multiple=args.stage1_multiple,
                stage2_scale_factor=None if args.stage2_scale_factor == 0 else args.stage2_scale_factor,
                recursive=args.multi_dirs, num_workers=args.image_pyramid_workers,
                subsample=args.subsample, num_images=args.num_images,
            )
            retrieval_images, high_images = pyramid.low_images, pyramid.high_images
            image_names, records = list(pyramid.image_names), pyramid.records
            image_metadata = {"enabled": True, "manifest_path": str(pyramid.manifest_path),
                              "materialization": "memory", "low_grid_role": "dino_retrieval_only"}
        else:
            high_images, image_names = load_image_tensors_from_dir(
                args.dataset, device="cpu", subsample=args.subsample, num_images=args.num_images,
                recursive=args.multi_dirs,
            )
            retrieval_images, records = high_images, None
            image_metadata = {"enabled": False, "reason": "original_resolution_work_images"}
        image_metadata["retrieval_size_hw"] = list(retrieval_images.shape[-2:])
        retrieval = get_sim_matrix(retrieval_images, alpha=args.alpha, device=args.device)
        retrieval = retrieval.detach().cpu().numpy().astype(np.float32, copy=False)
        if args.image_pyramid:
            pyramid.low_images = None
        del retrieval_images
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        inference_images, source_sizes = load_solv3r_images(image_names, args.solv3r_long_side)
        model_size_hw = tuple(int(v) for v in inference_images.shape[-2:])
        high_size_hw = tuple(int(v) for v in high_images.shape[-2:])
        relative_names = [Path(name).relative_to(Path(args.dataset)).as_posix() for name in image_names]
        manifest.update(image_names=relative_names, model_size_hw=list(model_size_hw), work_size_hw=list(high_size_hw))
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[SOLV3R] Offline initialization: {len(image_names)} views, {model_size_hw}, {args.solv3r_calls} calls", flush=True)
        model = model_class.from_pretrained(str(checkpoint), device=args.device)
        context = model.encode(inference_images)
        state_tokens = model.solve(context, calls=args.solv3r_calls)
        prediction = model.decode(state_tokens, context)
        c2w, model_intrinsics, camera_info = recover_cameras(prediction, shared_intrinsics=True)
        c2w = c2w.detach().float().cpu().numpy().astype(np.float32)
        model_intrinsics = model_intrinsics.detach().float().cpu().numpy().astype(np.float32)
        if c2w.shape != (len(image_names), 4, 4) or not np.isfinite(c2w).all():
            raise ValueError("SOLV3R must return one finite camera-to-world transform per selected image")
        intrinsic_high, geometry_mapping = map_solv3r_intrinsics_to_work(
            model_intrinsics, model_size_hw, source_sizes, records,
        )
        extrinsic = np.linalg.inv(c2w.astype(np.float64))[:, :3].astype(np.float32)
        frame_mapping = _write_dense_diagnostics(folder, prediction, relative_names)
        for item, name, mapping in zip(frame_mapping, image_names, geometry_mapping):
            item.update(source_path=name, **mapping)
        np.savez(folder / "cameras.npz", names=np.asarray(relative_names), c2w=c2w,
                 intrinsic_model=model_intrinsics, intrinsic_work=intrinsic_high)
        manifest.update(status="complete", camera_metadata=camera_info, frames=frame_mapping,
                        cameras="cameras.npz", num_images=len(image_names), seconds=time.time() - started)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
        raise
    finally:
        model = context = state_tokens = prediction = inference_images = None
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    pairs = build_pose_pairs(len(image_names), extrinsic, args.pair_k_pose, args.pair_pose_rotation_threshold)
    graph_stats = summarize_pair_graph(pairs, len(image_names))
    ids = np.arange(len(image_names), dtype=np.int64)
    image_metadata.update(feedforward_grid_independent=True, feedforward_size_hw=list(model_size_hw))
    state = Merg3rCoarseState(
        high_images=high_images, low_image_names=image_names, high_image_names=list(image_names),
        low_image_size_hw=model_size_hw, high_image_size_hw=high_size_hw,
        final_predictions={"extrinsic": extrinsic, "intrinsic": model_intrinsics, "image_ids": ids},
        extrinsic=extrinsic, intrinsic_low=model_intrinsics, intrinsic_high=intrinsic_high,
        image_ids=ids, pairs=pairs, pair_graph_stats=graph_stats, raw_depth=None, raw_depth_conf=None,
        retrieval_sim_matrix=retrieval, image_pyramid=image_metadata, initial_geometry_source="feedforward",
        source_metadata={"model": "solv3r", "mode": "offline_all_views", "calls": args.solv3r_calls,
                         "checkpoint": checkpoint_info, "source_root": str(SOLV3R_PACKAGE_ROOT.resolve()),
                         "implementation": implementation,
                         "diagnostic_manifest": str(folder / "manifest.json"), "diagnostic_only_depth": True,
                         "downstream_depth_enabled": False,
                         "model_size_hw": list(model_size_hw), "camera_metadata": camera_info},
    )
    return state, {"seconds": time.time() - started}
