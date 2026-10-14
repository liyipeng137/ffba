"""Evaluate projection variants using fixed source-pixel observations."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.evaluation import (
    build_fixed_graph_scene,
    evaluate_source_cross_view,
    evaluate_source_observations,
    observation_coverage,
    partition_tracks,
    reference_source_tracks,
    restrict_common_source_domain,
    trajectory_diagnostics,
)
from ffba.dualfisheye.geometry import calibration_from_dict
from ffba.dualfisheye.scene import audit_rig


def calibrations(prepared):
    manifest = json.loads((Path(prepared) / "prepared_manifest.json").read_text())
    return [calibration_from_dict(item) for item in manifest["source_calibrations"]]


def main():
    import pycolmap

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-model", required=True,
                        help="Pre-BA reference model defining feature/track identities")
    parser.add_argument("--reference-prepared", required=True)
    parser.add_argument("--candidate", action="append", required=True,
                        help="label:model_directory:prepared_directory")
    parser.add_argument("--canonical-prepared",
                        help="Factory calibration for conditional auxiliary angular errors")
    parser.add_argument("--tracks", help="Existing frozen source tracks JSON")
    parser.add_argument("--max-points", type=int, default=20000)
    parser.add_argument("--independent-holdout", action="store_true",
                        help="Run BAE on 80%% frozen tracks; seeds must never have fitted heldout tracks")
    parser.add_argument("--bae-iterations", type=int, default=20)
    parser.add_argument("--reuse-seed-points", action="store_true",
                        help="Continuation: preserve existing seed XYZ for each frozen training track")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.tracks:
        tracks = json.loads(Path(args.tracks).read_text())
    else:
        reference = pycolmap.Reconstruction(args.reference_model)
        tracks = reference_source_tracks(
            reference, calibrations(args.reference_prepared), args.max_points
        )
        (output / "reference_source_tracks.json").write_text(json.dumps(tracks))
    canonical = calibrations(args.canonical_prepared) if args.canonical_prepared else None
    report = {
        "reference_model": args.reference_model,
        "reference_prepared": args.reference_prepared,
        "num_reference_tracks": len(tracks),
        "reuse_seed_points": args.reuse_seed_points,
        "evaluation": "Fixed source pixel identities; no residual filtering; missing observations counted as failures",
        "cross_view_limit": (
            "Heldout tracks excluded from this BAE run; assumes candidate seed poses have never been optimized against these tracks"
            if args.independent_holdout else
            "Models may have trained on these tracks; cross-view consistency is not independent holdout"
        ),
        "canonical_angular_limit": "Auxiliary angular errors assume factory calibration is correct",
        "candidates": {},
    }
    train, heldout = partition_tracks(tracks, .2, 42)
    candidates, models = [], {}
    for candidate in args.candidate:
        label, model, prepared = candidate.split(":", 2)
        if model not in models:
            models[model] = pycolmap.Reconstruction(model)
        candidates.append({"label": label, "model": model, "prepared_dir": prepared,
                           "reconstruction": models[model], "calibrations": calibrations(prepared)})
    if args.independent_holdout:
        train, train_common = restrict_common_source_domain(train, candidates)
        heldout, heldout_common = restrict_common_source_domain(heldout, candidates)
        report["common_domain_train"] = train_common
        report["common_domain_heldout"] = heldout_common
        (output / "common_train_source_tracks.json").write_text(json.dumps(train))
        (output / "common_heldout_source_tracks.json").write_text(json.dumps(heldout))
    for candidate in candidates:
        label, model, prepared = candidate["label"], candidate["model"], candidate["prepared_dir"]
        reconstruction = candidate["reconstruction"]
        source_calibrations = candidate["calibrations"]
        bae = None
        before = None
        if args.independent_holdout:
            from ffba.dualfisheye.bae import bundle_adjust_rig

            reconstruction = build_fixed_graph_scene(
                reconstruction, train, source_calibrations,
                reuse_seed_points=args.reuse_seed_points,
            )
            before = evaluate_source_observations(
                reconstruction, train, source_calibrations, canonical
            )
            reconstruction, bae = bundle_adjust_rig(
                reconstruction, iterations=args.bae_iterations,
                optimize_extrinsics=True, device=args.device, huber_delta=4.,
            )
            model_output = output / label / "training_model"
            model_output.mkdir(parents=True, exist_ok=True)
            reconstruction.write(str(model_output))
        fitting_tracks = train if args.independent_holdout else tracks
        test_tracks = heldout if args.independent_holdout else tracks
        report["candidates"][label] = {
            "model": model, "prepared": prepared,
            "rig": audit_rig(reconstruction),
            "trajectory": trajectory_diagnostics(reconstruction),
            "coverage": observation_coverage(reconstruction, prepared),
            "training_reference_observations": evaluate_source_observations(
                reconstruction, fitting_tracks, source_calibrations, canonical
            ),
            "cross_view_consistency": evaluate_source_cross_view(
                reconstruction, test_tracks, source_calibrations, canonical,
                independent_of_bae=args.independent_holdout,
            ),
            "training_before": before, "bae": bae,
        }
        (output / "source_pixel_evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(label, json.dumps(report["candidates"][label]["cross_view_consistency"]["source_pixels"]), flush=True)


if __name__ == "__main__":
    main()
