"""Generate monocular depth and align it to a completed COLMAP reconstruction."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .colmap import depth_key, read_colmap_model
from .depth_pro2 import (
    DEFAULT_DEPTH_PRO2_MODEL,
    DEPTH_PRO2_OVERLAP,
    DEPTH_PRO2_SOURCE,
    DEPTH_PRO2_WINDOW,
    predict_depth_sequence,
)
from .projection import camera_matrix


LAYERING_FRAMES_FILE = "layering_frames.txt"


def _predict_raw_depth(cameras, images, image, raw, model_name, device):
    image = Path(image).expanduser().resolve()
    names = [row["name"] for row in images.values()]
    paths = [image / name for name in names]
    work_grids = set()
    for camera_id in {row["camera_id"] for row in images.values()}:
        camera = cameras[camera_id]
        k = camera_matrix(camera)
        work_grids.add((camera["width"], camera["height"], float(k[0, 0])))
    if len(work_grids) != 1:
        raise ValueError("Depth Pro 2 requires a constant work-image size and horizontal focal length")
    width, height, focal = work_grids.pop()
    for path in paths:
        with Image.open(path) as rgb:
            if rgb.size != (width, height):
                raise ValueError(f"Work image {path} has size {rgb.size}; expected {(width, height)}")

    print(f"[DEPTH] Predicting {len(paths)} frames with {model_name} at {width}x{height}, "
          f"fx={focal:.3f}px", flush=True)
    predictions = predict_depth_sequence(paths, focal, model_name=model_name, device=device)
    for index, (name, prediction) in enumerate(zip(names, predictions, strict=True), 1):
        path = raw / (depth_key(name) + ".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, prediction, allow_pickle=False)
        if index % 25 == 0 or index == len(names):
            print(f"[DEPTH] Predicted {index}/{len(names)} frames", flush=True)

    return {
        "work_images": str(image),
        "depth_source": "depth_pro_2",
        "model": model_name,
        "model_source": str(DEPTH_PRO2_SOURCE),
        "device": device,
        "window": DEPTH_PRO2_WINDOW,
        "overlap": DEPTH_PRO2_OVERLAP,
        "focal_length_px": focal,
        "image_size_wh": [width, height],
        "raw_depth_units": "model meters",
    }


def _cached_prediction_metadata(output):
    metadata = {"depth_source": "existing_raw_depth", "raw_depth_units": "input units"}
    try:
        previous = json.loads((output / "summary.json").read_text())
    except (FileNotFoundError, IsADirectoryError, ValueError):
        return metadata
    if isinstance(previous, dict):
        metadata.update({key: previous[key] for key in (
            "work_images", "depth_source", "model", "model_source", "device", "window",
            "overlap", "focal_length_px", "image_size_wh", "raw_depth_units",
        ) if key in previous})
    return metadata


def _publish_alignment(stage, output):
    """Replace the derived outputs while leaving the raw predictions in place."""
    derived_paths = ("final_depth", LAYERING_FRAMES_FILE)
    new_summary = stage / "summary.json"
    for name in (*derived_paths, new_summary.name):
        (stage / name).stat()
    backup = stage / "previous_alignment"
    backup.mkdir()
    directory_fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        try:
            for name in derived_paths:
                destination = output / name
                if destination.exists() or destination.is_symlink():
                    destination.rename(backup / name)
                (stage / name).rename(destination)
            new_summary.replace(output / "summary.json")
        except BaseException:
            if new_summary.exists():
                for name in reversed(derived_paths):
                    destination = output / name
                    if not (stage / name).exists():
                        destination.rename(stage / name)
                    previous = backup / name
                    if previous.exists() or previous.is_symlink():
                        previous.rename(destination)
            raise
    finally:
        os.close(directory_fd)


def run_monocular_depth(refined, image, output, *, model_name=DEFAULT_DEPTH_PRO2_MODEL,
                        device="cuda", align_only=False, per_frame_align=False):
    """Align cached or newly predicted camera-Z to the final sparse model."""
    from .correction import run_scene_scale_correction
    from .layering import detect_layering

    refined, output = (Path(path).expanduser().resolve() for path in (refined, output))
    cached_raw = output / "raw_depth" / "depth_npy"
    if align_only:
        if not cached_raw.is_dir():
            raise FileNotFoundError(f"Align-only requires existing raw depths in {cached_raw}")
    else:
        if image is None:
            raise ValueError("Depth prediction requires work RGB images")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f"Depth output must be a new or empty directory: {output}")

    cameras, images, points = read_colmap_model(refined)
    if not points:
        raise ValueError("Depth alignment requires final COLMAP sparse points and tracks")
    images = dict(sorted(images.items(), key=lambda item: item[1]["name"]))

    stage_parent = output if align_only else output.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=stage_parent) as staging:
        stage = Path(staging)
        if align_only:
            raw = cached_raw
            prediction = _cached_prediction_metadata(output)
            print(f"[DEPTH] Reusing raw depths from {raw}", flush=True)
        else:
            raw = stage / "raw_depth" / "depth_npy"
            prediction = _predict_raw_depth(cameras, images, image, raw, model_name, device)

        print("[DEPTH] Aligning to the final COLMAP tracks", flush=True)
        final_depth = stage / "final_depth"
        report = run_scene_scale_correction(
            cameras, images, points, raw, final_depth, per_frame_align=per_frame_align
        )
        layering = detect_layering(cameras, images, points, final_depth / "depth_npy")
        flagged_frames = layering["flagged_frames"]
        (stage / LAYERING_FRAMES_FILE).write_text(
            "".join(f"{key}\n" for key in flagged_frames), encoding="utf-8"
        )
        report.update(
            prediction,
            layering=layering,
            alignment_mode="align_only" if align_only else "predict_and_align",
            refined_model=str(refined),
            final_depth_units="COLMAP scene units",
            depth_convention="camera_Z",
        )
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if align_only:
            _publish_alignment(stage, output)
        else:
            stage.rename(output)

    print(f"[DEPTH] Saved aligned depth to {output}. LayerV2 flagged {len(flagged_frames)} frames in "
          f"{output / LAYERING_FRAMES_FILE}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ffba_output", type=Path, help="FFBA output containing refined_gluemap_aba/ and images/")
    inputs.add_argument("--refined", type=Path, help="Final COLMAP model directory")
    parser.add_argument("--image", type=Path, help="Work RGB directory matching the final COLMAP model")
    parser.add_argument("--output", type=Path, required=True, help="Depth output directory")
    parser.add_argument("--align-only", action="store_true",
                        help="Reuse raw_depth/depth_npy/ under --output and regenerate aligned depth")
    parser.add_argument("--per-frame-align", action="store_true",
                        help="After fitting the global scale, apply a per-frame scale where anchors suffice")
    parser.add_argument("--model", default=DEFAULT_DEPTH_PRO2_MODEL, help="Depth Pro 2 model preset")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device")
    args = parser.parse_args(argv)
    if args.ffba_output is not None and args.image is not None:
        parser.error("--image can only be used with --refined")
    if args.refined is not None and args.image is None and not args.align_only:
        parser.error("--refined requires --image for prediction")
    refined, image = (
        (args.ffba_output / "refined_gluemap_aba", args.ffba_output / "images")
        if args.ffba_output is not None
        else (args.refined, args.image)
    )
    return run_monocular_depth(refined, image, args.output, model_name=args.model, device=args.device,
                                align_only=args.align_only, per_frame_align=args.per_frame_align)
