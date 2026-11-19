"""Correct and repair exported feedforward depth using a final pinhole reconstruction."""

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _local_checkpoint(model_name):
    path = Path(model_name).expanduser()
    if path.is_dir():
        checkpoint = path / "model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"LingBot model directory must contain model.pt: {path}")
        return checkpoint
    if path.is_file():
        return path
    if path.is_absolute() or str(model_name).startswith(("./", "../", "~")):
        raise FileNotFoundError(f"LingBot checkpoint does not exist: {path}")
    return None


def _external_implementation(model_name):
    """Identify the locally resolved model without downloading weights."""
    from importlib.metadata import PackageNotFoundError, version

    checkout = Path(__file__).resolve().parents[2] / "third_party" / "lingbot-depth" / "mdm"
    source = {str(p.relative_to(checkout)): _sha(p) for p in sorted(checkout.rglob("*.py"))}
    checkpoint = _local_checkpoint(model_name)
    if checkpoint is None:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "model.pt")
        checkpoint = Path(cached) if isinstance(cached, str) else None
    try:
        open3d_version = version("open3d")
    except PackageNotFoundError:
        open3d_version = None
    return {"lingbot_python_sha256": source, "model_name": model_name,
            "resolved_model_file": str(checkpoint.resolve()) if checkpoint else None,
            "resolved_model_sha256": _sha(checkpoint) if checkpoint else None,
            "open3d_version": open3d_version}


def validate_depth_postprocess_runtime(args):
    """Check the runtime for the standalone correction and repair workflow."""
    if not args.depth_postprocess_lingbot_model.strip():
        raise ValueError("depth_postprocess.lingbot.model must name a model or local directory")
    if importlib.util.find_spec("open3d") is None:
        raise RuntimeError("Depth postprocessing requires Open3D; install the optional dependency")
    checkout = Path(__file__).resolve().parents[2] / "third_party" / "lingbot-depth"
    if not (checkout / "mdm" / "model" / "v2.py").is_file():
        raise RuntimeError("Depth postprocessing requires the third_party/lingbot-depth checkout")
    _local_checkpoint(args.depth_postprocess_lingbot_model)


def align_depth_to_work_image(depth, low_intrinsic, high_intrinsic, shape):
    """Map the original low-resolution crop onto its corresponding RGB grid.

    The two *initial* intrinsics encode resize/crop offsets. Final optimized
    intrinsics are used later to unproject depths, not to move RGB pixels.
    Nearest sampling preserves invalid pixels and depth discontinuities.
    """
    import cv2

    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    low = np.asarray(low_intrinsic, dtype=np.float64)
    high = np.asarray(high_intrinsic, dtype=np.float64)
    if depth.ndim != 2 or low.shape != (3, 3) or high.shape != (3, 3):
        raise ValueError("Depth must be HxW and both source intrinsics must be 3x3")
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Depth grid mapping requires finite initial intrinsics")
    if min(low[0, 0], low[1, 1], high[0, 0], high[1, 1]) <= 0:
        raise ValueError("Depth grid mapping requires positive focal lengths")
    height, width = map(int, shape)
    if min(height, width) < 1:
        raise ValueError("Depth output shape must be positive")
    transform = low @ np.linalg.inv(high)
    # Intrinsics use continuous image coordinates; array indices identify pixel
    # centres. This also matches the pyramid's align_corners=False resize.
    yy, xx = np.mgrid[:height, :width].astype(np.float32) + 0.5
    denominator = transform[2, 0] * xx + transform[2, 1] * yy + transform[2, 2]
    if not np.isfinite(denominator).all() or np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Invalid depth crop mapping")
    map_x = (((transform[0, 0] * xx + transform[0, 1] * yy + transform[0, 2]) / denominator) - 0.5).astype(np.float32)
    map_y = (((transform[1, 0] * xx + transform[1, 1] * yy + transform[1, 2]) / denominator) - 0.5).astype(np.float32)
    clean = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    return cv2.remap(clean, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _source_depth_path(depth_dir, key):
    root = Path(depth_dir)
    for path in (root / "depth_npy" / (key + ".npy"), root / (key + ".npy"),
                 root / "depth_u16" / (key + ".png"), root / (key + ".png")):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing feedforward depth for {key} in {depth_dir}")


def _feature_mask(path, shape):
    if path is None:
        return None
    from PIL import Image

    mask = np.asarray(Image.open(path).convert("L")) > 0
    if mask.shape != tuple(shape):
        raise ValueError(f"Feature mask shape differs from the working camera: {path}")
    return mask


def run_depth_postprocess(args, refined_colmap, depth_dir, image_dir, output_dir,
                          *, coarse_colmap=None, source_geometry=None,
                          feature_masks=None):
    """Correct, detect, fuse trusted frames, repair bad frames, merge all depths.

    ``source_geometry`` maps each COLMAP image name to its initial low/high K.
    Without it, input depths must already match the working image dimensions.
    Incomplete or changed cached runs are refused rather than silently mixed.
    """
    from .colmap import depth_key, load_ff_depth, read_colmap_model
    from .correct import run_correction
    from .correction import save_depth_three_formats

    started = time.time()
    output = Path(output_dir).resolve()
    refined_colmap, depth_dir, image_dir = map(Path, (refined_colmap, depth_dir, image_dir))
    cameras, images, points = read_colmap_model(refined_colmap)
    if not images or not points:
        raise ValueError("Depth correction requires a nonempty final sparse model with anchors")
    frames = sorted(images.values(), key=lambda im: im["name"])
    names = [im["name"] for im in frames]
    keys = [depth_key(name) for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError("Depth image names have duplicate output keys")
    source_geometry = source_geometry or {}
    feature_masks = feature_masks or {}
    options = {key: value for key, value in vars(args).items() if key.startswith("depth_postprocess_")}
    options["device"] = args.device
    inputs = {}
    for folder in (refined_colmap, Path(coarse_colmap) if coarse_colmap else None):
        if folder is not None:
            for path in sorted(folder.iterdir()):
                if path.suffix in (".bin", ".txt") and path.is_file():
                    inputs[str(path.resolve())] = _sha(path)
    for name, key in zip(names, keys, strict=True):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"COLMAP image name must be relative: {name}")
        for path in (_source_depth_path(depth_dir, key), image_dir / name,
                     Path(feature_masks[name]) if name in feature_masks else None):
            if path is not None:
                inputs[str(path.resolve())] = _sha(path)
    # Hash the code as well: results from a different implementation are stale.
    code = {p.name: _sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    identity = {"version": 1, "inputs_sha256": inputs, "options": options,
                "source_geometry": source_geometry, "code_sha256": code,
                "external": _external_implementation(args.depth_postprocess_lingbot_model)}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("Depth-postprocess inputs/configuration changed; use a new output directory")
        if previous["status"] != "completed":
            raise ValueError("Incomplete depth postprocess; use a new output directory")
        if any(not (output / p).is_file() or _sha(output / p) != digest
               for p, digest in previous["outputs_sha256"].items()):
            raise ValueError("Depth-postprocess output cache is incomplete or changed; use a new output directory")
        report = json.loads((output / "summary.json").read_text())
        report["cached"] = True
        return report
    if output.exists() and any(output.iterdir()):
        raise ValueError("Depth-postprocess output is not empty; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"fingerprint": fingerprint, "identity": identity, "status": "running"}
    _write_json(manifest_path, manifest)
    try:
        aligned_dir = output / "input_depth"
        _write_json(output / "source_geometry.json", source_geometry)
        alignment = []
        for image, key in zip(frames, keys, strict=True):
            name = image["name"]
            camera = cameras[image["camera_id"]]
            shape = (int(camera["height"]), int(camera["width"]))
            depth = load_ff_depth(depth_dir, key)
            if depth is None:
                raise FileNotFoundError(f"Missing depth for {name}")
            if name in source_geometry:
                geometry = source_geometry[name]
                depth = align_depth_to_work_image(depth, geometry["low_intrinsic"],
                                                  geometry["high_intrinsic"], shape)
            elif tuple(depth.shape) != shape:
                raise ValueError(f"Depth/RGB grid mismatch for {name}; supply initial low/high intrinsics")
            mask = _feature_mask(feature_masks.get(name), shape)
            if mask is not None:
                depth = np.where(mask, depth, 0)
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
            path = aligned_dir / "depth_npy" / (key + ".npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, depth)
            alignment.append({"image_name": name, "depth_key": key, "camera_id": image["camera_id"],
                              "shape": list(shape), "valid_pixels": int(np.count_nonzero(depth))})
        _write_json(output / "frame_mapping.json", alignment)
        detector_keys = ("min_obs", "outlier_rel", "sep_ratio", "min_observed", "k_sigma",
                         "abs_floor", "max_frac", "per_round_cap", "max_rounds")
        correction = run_correction(
            refined_colmap, aligned_dir, output / "correction", coarse=coarse_colmap,
            mode=args.depth_postprocess_mode, min_anchors=args.depth_postprocess_min_anchors,
            ratio_clip=args.depth_postprocess_ratio_clip, clamp=args.depth_postprocess_clamp,
            min_depth_span=args.depth_postprocess_min_depth_span,
            depth_min=args.depth_postprocess_depth_min, depth_max=args.depth_postprocess_depth_max,
            **{key: getattr(args, f"depth_postprocess_detector_{key}") for key in detector_keys})
        corrected_dir = output / "correction" / "depth_scaled"
        bad = list(correction["untrusted_frames"])
        if len(set(bad)) != len(bad) or not set(bad) <= set(keys):
            raise ValueError("Layering detector returned invalid or repeated frames")
        admission = {"enabled": False}
        repair_list = output / "correction" / "layering_frames.txt"
        if args.depth_postprocess_fusion_admission_enabled:
            from .admission import ADMISSION_DEFAULTS, run_fusion_admission

            admission = run_fusion_admission(
                refined_colmap, corrected_dir, output / "admission", excluded_frames=bad,
                depth_min=args.depth_postprocess_depth_min, depth_max=args.depth_postprocess_depth_max,
                **{key: getattr(args, f"depth_postprocess_fusion_admission_{key}")
                   for key in ADMISSION_DEFAULTS})
            admission['enabled'] = True
            bad = admission['excluded_frames']
            repair_list = output / 'admission' / 'exclude_frames.txt'
            if not admission['trusted_frames']:
                raise RuntimeError("No trusted frames passed coarse-mesh fusion admission; inspect admission/summary.json")
        fusion = projection = lingbot = {"skipped": True, "reason": "no_bad_frames"}
        if bad:
            from .fusion import fuse_depths
            from .projection import project_depths
            from .lingbot import refine_projected_depths

            mesh = output / "geometry" / "mesh.ply"
            fusion = fuse_depths(
                refined_colmap, corrected_dir, image_dir, mesh,
                excluded_frames=bad, voxel_length=args.depth_postprocess_tsdf_voxel_length,
                sdf_trunc=args.depth_postprocess_tsdf_sdf_trunc,
                depth_min=args.depth_postprocess_depth_min, depth_max=args.depth_postprocess_depth_max,
                num_points=0)
            projected_dir = output / "projected_depth"
            projection = project_depths(
                refined_colmap, image_dir, projected_dir, mesh_path=mesh,
                frame_stems=bad, source="mesh", depth_min=args.depth_postprocess_depth_min,
                depth_max=args.depth_postprocess_depth_max,
                sparsify_stride=args.depth_postprocess_projection_sparsify_stride)
            for key in bad:
                projected = np.load(projected_dir / "depth_npy" / (key + ".npy"))
                if not np.any(np.isfinite(projected) & (projected > 0)):
                    raise ValueError(f"Trusted mesh has no depth support for bad frame {key}")
            lingbot = refine_projected_depths(
                refined_colmap, image_dir, projected_dir / "depth_npy", output / "lingbot_depth",
                frame_stems=bad, model_name=args.depth_postprocess_lingbot_model,
                device=args.device, use_fp16=args.depth_postprocess_lingbot_use_fp16,
                enable_depth_mask=args.depth_postprocess_lingbot_enable_depth_mask)
        provenance = []
        for image, key in zip(frames, keys, strict=True):
            repaired = key in bad
            folder = output / "lingbot_depth" if repaired else corrected_dir
            path = folder / "depth_npy" / (key + ".npy")
            if not path.is_file():
                raise RuntimeError(f"Depth postprocess produced no {'repaired' if repaired else 'corrected'} depth for {key}")
            depth = np.load(path).astype(np.float32)
            camera = cameras[image["camera_id"]]
            shape = (int(camera["height"]), int(camera["width"]))
            if depth.shape != shape:
                raise ValueError(f"Final depth shape mismatch for {key}")
            valid = np.isfinite(depth) & (depth > 0)
            mask = _feature_mask(feature_masks.get(image["name"]), shape)
            if mask is not None:
                valid &= mask
            depth = np.where(valid, depth, 0).astype(np.float32)
            if not np.any(valid):
                raise RuntimeError(f"Final depth has no valid pixels for {key}")
            save_depth_three_formats(depth, key, output / "final_depth")
            provenance.append({"image_name": image["name"], "depth_key": key,
                               "source": "lingbot" if repaired else "corrected",
                               "valid_pixels": int(valid.sum())})
        _write_json(output / "provenance.json", provenance)
        report = {"enabled": True, "cached": False, "num_frames": len(frames),
                  "num_repaired_frames": len(bad), "untrusted_frames": bad,
                  "depth_convention": "camera_z_in_refined_scene_units",
                  "refined_colmap": str(refined_colmap.resolve()),
                  "outputs": {"final_depth": str(output / "final_depth"),
                              "layering_frames": str(output / "correction" / "layering_frames.txt"),
                              "fusion_exclude_frames": str(repair_list),
                              "provenance": str(output / "provenance.json")},
                  "correction": correction, "admission": admission,
                  "fusion": fusion, "projection": projection,
                  "lingbot": lingbot, "seconds": time.time() - started}
        _write_json(output / "summary.json", report)
        # A first inference may have populated the HF cache. Record the actual
        # resolved snapshot so the next offline cache check compares like with like.
        identity["external"] = _external_implementation(args.depth_postprocess_lingbot_model)
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        manifest.update(status="completed", fingerprint=fingerprint, identity=identity, outputs_sha256={
            str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p != manifest_path})
        _write_json(manifest_path, manifest)
        return report
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        _write_json(manifest_path, manifest)
        raise


def ffba_depth_inputs(root):
    """Resolve the exported pinhole depth, initial intrinsics and masks by COLMAP name."""
    root = Path(root)
    report = root / "refine_stats.json"
    if not report.is_file():
        raise ValueError(f"Expected a completed pinhole FFBA reconstruction with {report}")
    stats = json.loads(report.read_text())
    if not stats["depth_export"]["enabled"]:
        raise ValueError("This reconstruction has no exported feedforward depth; use the global workflow")
    with np.load(root / "intrinsics_refine_inputs.npz", allow_pickle=False) as archive:
        names = archive["image_names"].tolist()
        high = archive["initial_intrinsics"]
        if "initial_intrinsics_low" in archive:
            low = archive["initial_intrinsics_low"]
        else:
            # Older runs stored only the initial high K and the common pyramid scale.
            work = stats["work_images"]
            pyramid = work["image_pyramid"]
            scale = pyramid["stage2_scale_factor"] if pyramid and pyramid["enabled"] else 1
            if scale <= 0 or [n * scale for n in work["low_image_size_hw"]] != work["high_image_size_hw"]:
                raise ValueError("Recovering this depth grid requires explicit inputs and --source_geometry")
            low = high.copy()
            low[:, 0, [0, 2]] /= scale
            low[:, 1, [1, 2]] /= scale
    geometry = {name: {"low_intrinsic": k_low.tolist(), "high_intrinsic": k_high.tolist()}
                for name, k_low, k_high in zip(names, low, high, strict=True)}
    masks = ({name: root / "feature_masks" / (name + ".png") for name in names}
             if stats.get("feature_masks") else None)
    return dict(refined_colmap=root / "refined_gluemap_aba", coarse_colmap=root / "coarse",
                depth_dir=root / "pred_depth", image_dir=root / "images",
                source_geometry=geometry, feature_masks=masks)


def main(argv=None, *, prog=None):
    import argparse
    from types import SimpleNamespace

    import yaml

    from .config import flatten, load_config

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--ffba_output", type=Path, help="Completed FFBA pinhole reconstruction with exported depth")
    parser.add_argument("--refined", type=Path, help="Final filtered COLMAP model")
    parser.add_argument("--depth", type=Path, help="Directory containing camera-Z depth maps")
    parser.add_argument("--image", type=Path, help="Working RGB directory used by COLMAP")
    parser.add_argument("--coarse", type=Path, help="Optional pre-BA COLMAP model for explicit inputs")
    parser.add_argument("--source_geometry", type=Path, help="Initial low/high intrinsics by image name for explicit inputs")
    parser.add_argument("--output", required=True, type=Path, help="Depth-postprocess output directory")
    parser.add_argument("--config", type=Path, help="Partial override of configs/depth.yaml")
    cli = parser.parse_args(argv)
    try:
        args = SimpleNamespace(**flatten(load_config(cli.config)))
        if cli.ffba_output:
            if any((cli.refined, cli.depth, cli.image, cli.coarse, cli.source_geometry)):
                parser.error("Choose --ffba_output or explicit model/depth/image inputs")
            inputs = ffba_depth_inputs(cli.ffba_output)
        else:
            if not all((cli.refined, cli.depth, cli.image)):
                parser.error("Provide --ffba_output or all of --refined, --depth and --image")
            inputs = dict(refined_colmap=cli.refined, depth_dir=cli.depth, image_dir=cli.image,
                          coarse_colmap=cli.coarse, source_geometry=(
                              json.loads(cli.source_geometry.read_text()) if cli.source_geometry else None))
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    validate_depth_postprocess_runtime(args)
    report = run_depth_postprocess(args, output_dir=cli.output, **inputs)
    print(json.dumps(report["outputs"], indent=2))
    return report
