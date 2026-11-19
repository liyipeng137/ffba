"""Correct camera-Z depth from sparse anchors, then flag residual layering."""

import argparse
import json
from pathlib import Path
import shutil

from .correction import run_scale_correction
from .layering import add_detector_args, detector_options, run_layer_detection


def run_correction(refined, depth_dir, output, *, coarse=None, mode="scalar",
                   min_anchors=8, ratio_clip=4., clamp=1.5,
                   min_depth_span=.30, **detector_settings):
    """Original scalar/affine correction followed by adaptive outlier flagging.

    Dense maps are written and reloaded one frame at a time; only sparse anchor
    unprojections remain resident during detector rounds. No frame-ID arithmetic
    or flattening of relative image names is used.
    """
    options = detector_options(detector_settings)
    output = Path(output)
    if output.resolve() == Path(depth_dir).resolve() or (output / 'depth_scaled').resolve() == Path(depth_dir).resolve():
        raise ValueError("Corrected output must differ from input depth")
    scaled = output / "depth_scaled"
    correction = run_scale_correction(
        refined, depth_dir, scaled, coarse=coarse, mode=mode,
        min_anchors=min_anchors, ratio_clip=ratio_clip, clamp=clamp,
        min_depth_span=min_depth_span, depth_min=options['depth_min'],
        depth_max=options['depth_max'], require_scale=True)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(scaled / "per_frame_scale.csv", output / "per_frame_scale.csv")
    detection = run_layer_detection(refined, scaled, output, **options)
    summary = {
        "inputs": {"refined": str(refined), "coarse": str(coarse) if coarse else None,
                   "depth": str(depth_dir), "output": str(output)},
        "correction": {
            "mode": mode, "global_scale": correction['global_scale_median_per_frame'],
            "scale_source": correction['scale_source'],
            "sim3_scale_coarse_to_refined": correction['sim3_scale_coarse_to_refined'],
            "clamp_range": correction['clamp_range'], "counts": correction['counts'],
            "affine_vs_scalar_residual": correction['affine_vs_scalar_residual']},
        "detection": detection,
        "untrusted_frames": detection['untrusted_frames'],
        "frame_names": correction['frame_names'], "frames": correction['frames'],
        "outputs": {"depth_scaled": str(scaled),
                    "layering_frames": str(output / "layering_frames.txt"),
                    "per_frame_scale": str(output / "per_frame_scale.csv"),
                    "per_frame_outliers": str(output / "per_frame_outliers.csv")},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refined', required=True)
    parser.add_argument('--depth', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--coarse', default=None)
    parser.add_argument('--mode', choices=['scalar', 'affine', 'inv_affine'], default='scalar')
    parser.add_argument('--min_anchors', type=int, default=8)
    parser.add_argument('--ratio_clip', type=float, default=4.)
    parser.add_argument('--clamp', type=float, default=1.5)
    parser.add_argument('--min_depth_span', type=float, default=.30)
    add_detector_args(parser)
    args = vars(parser.parse_args(argv))
    depth_dir = args.pop('depth')
    summary = run_correction(depth_dir=depth_dir, **args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
