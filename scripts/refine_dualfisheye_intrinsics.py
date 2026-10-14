"""CPU source-intrinsic outer step; writes a candidate, never edits a rig model."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import calibration_from_dict
from ffba.dualfisheye.source_refinement import refine_source_intrinsics


def main():
    import pycolmap

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", required=True, help="Existing registered rig geometry"
    )
    parser.add_argument(
        "--prepared-dir", required=True, help="Manifest defining initial source models"
    )
    track_inputs = parser.add_mutually_exclusive_group(required=True)
    track_inputs.add_argument(
        "--tracks", help="Frozen source_uv pool to partition by entire track"
    )
    track_inputs.add_argument(
        "--train-tracks", help="Explicit training tracks; no additional split"
    )
    parser.add_argument(
        "--heldout-tracks", help="Explicit tracks excluded from training"
    )
    parser.add_argument(
        "--heldout-independent-of-bae",
        action="store_true",
        help="Declare that heldout tracks never entered the input model's BAE",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--focal-ratio-min", type=float, default=0.7)
    parser.add_argument("--focal-ratio-max", type=float, default=1.3)
    parser.add_argument(
        "--huber-delta", type=float, default=3.0, help="Robust scale in source pixels"
    )
    parser.add_argument("--max-iterations", type=int, default=100)
    args = parser.parse_args()
    if bool(args.train_tracks) != bool(args.heldout_tracks):
        parser.error(
            "Explicit holdout requires both --train-tracks and --heldout-tracks"
        )
    manifest_path = Path(args.prepared_dir) / "prepared_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    calibrations = [calibration_from_dict(c) for c in manifest["source_calibrations"]]
    tracks = json.loads(Path(args.tracks).read_text()) if args.tracks else None
    training = (
        json.loads(Path(args.train_tracks).read_text()) if args.train_tracks else None
    )
    heldout = (
        json.loads(Path(args.heldout_tracks).read_text())
        if args.heldout_tracks
        else None
    )
    reconstruction = pycolmap.Reconstruction(args.model_dir)
    candidates, report = refine_source_intrinsics(
        reconstruction,
        tracks,
        calibrations,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        focal_ratio_bounds=(args.focal_ratio_min, args.focal_ratio_max),
        huber_delta=args.huber_delta,
        max_iterations=args.max_iterations,
        training_tracks=training,
        heldout_tracks=heldout,
        heldout_independent_of_bae=args.heldout_independent_of_bae,
    )
    report["inputs"] = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "prepared_manifest": str(manifest_path.resolve()),
        "frozen_tracks": str(Path(args.tracks).resolve()) if args.tracks else None,
        "training_tracks": str(Path(args.train_tracks).resolve())
        if args.train_tracks
        else None,
        "heldout_tracks": str(Path(args.heldout_tracks).resolve())
        if args.heldout_tracks
        else None,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidate_calibration.json").write_text(
        json.dumps(
            {f"camera{lens + 1}": c.to_dict() for lens, c in enumerate(candidates)},
            indent=2,
            allow_nan=False,
        )
    )
    (output / "source_refinement_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(
        json.dumps(
            {
                "training_before": report["training_before"],
                "training_after": report["training_after"],
                "heldout_cross_view_before": report["heldout_cross_view_before"][
                    "source_pixels"
                ],
                "heldout_cross_view_after": report["heldout_cross_view_after"][
                    "source_pixels"
                ],
                "focal_ratios": [
                    lens["candidate_over_initial_ratio"] for lens in report["lenses"]
                ],
                "requires_reprojection_and_pinhole_bae": True,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
