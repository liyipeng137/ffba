"""Generate monocular depth and align it to a completed COLMAP reconstruction."""

import argparse
import json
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


def run_monocular_depth(refined, image, output, *, model_name=DEFAULT_DEPTH_PRO2_MODEL,
                        device="cuda"):
    """Estimate camera-Z on the work images and apply one scene-wide scale."""
    from .correction import run_scene_scale_correction

    refined, image, output = (Path(path).expanduser().resolve() for path in (refined, image, output))
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Depth output must be a new or empty directory: {output}")

    cameras, images, points = read_colmap_model(refined)
    if not points:
        raise ValueError("Depth alignment requires final COLMAP sparse points and tracks")

    images = dict(sorted(images.items(), key=lambda item: item[1]["name"]))
    names = [row["name"] for row in images.values()]
    paths = [image / name for name in names]
    camera_ids = {row["camera_id"] for row in images.values()}
    work_grids = set()
    for camera_id in camera_ids:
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

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        stage = Path(staging)
        raw = stage / "raw_depth" / "depth_npy"
        print(f"[DEPTH] Predicting {len(paths)} frames with {model_name} at {width}x{height}, "
              f"fx={focal:.3f}px", flush=True)
        predictions = predict_depth_sequence(paths, focal, model_name=model_name, device=device)
        for index, (name, prediction) in enumerate(zip(names, predictions, strict=True), 1):
            path = raw / (depth_key(name) + ".npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, prediction, allow_pickle=False)
            if index % 25 == 0 or index == len(names):
                print(f"[DEPTH] Predicted {index}/{len(names)} frames", flush=True)

        print("[DEPTH] Aligning to the final COLMAP tracks", flush=True)
        report = run_scene_scale_correction(cameras, images, points, raw, stage / "final_depth")
        report.update(
            refined_model=str(refined),
            work_images=str(image),
            depth_source="depth_pro_2",
            model=model_name,
            model_source=str(DEPTH_PRO2_SOURCE),
            device=device,
            window=DEPTH_PRO2_WINDOW,
            overlap=DEPTH_PRO2_OVERLAP,
            focal_length_px=focal,
            image_size_wh=[width, height],
            raw_depth_units="model meters",
            final_depth_units="COLMAP scene units",
            depth_convention="camera_Z",
        )
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(output)

    print(f"[DEPTH] Global scale {report['global_scale']:.8g} from "
          f"{report['scale_fit_frames']}/{len(names)} frames. Saved to {output}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ffba_output", type=Path, help="FFBA output containing refined_gluemap_aba/ and images/")
    inputs.add_argument("--refined", type=Path, help="Final COLMAP model directory; requires --image")
    parser.add_argument("--image", type=Path, help="Work RGB directory matching the final COLMAP model")
    parser.add_argument("--output", type=Path, required=True, help="New or empty depth output directory")
    parser.add_argument("--model", default=DEFAULT_DEPTH_PRO2_MODEL, help="Depth Pro 2 model preset")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device")
    args = parser.parse_args(argv)
    if (args.refined is None) != (args.image is None):
        parser.error("use --ffba_output alone or provide both --refined and --image")
    refined, image = (
        (args.ffba_output / "refined_gluemap_aba", args.ffba_output / "images")
        if args.ffba_output is not None
        else (args.refined, args.image)
    )
    return run_monocular_depth(refined, image, args.output, model_name=args.model, device=args.device)
