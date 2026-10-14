"""Fit two shared source fisheyes from cached five-view GeoCalib fields.

Only estimated source projections and the coarse Pi3X rear rotation are inputs.
Raw network fields stay frozen while the CPU solver fits source focal/k1 and one
rig gravity per selected time. Candidates require separate reconstruction tests.
"""

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from try_geocalib_centers import file_hash, predict_fields

from ffba.dualfisheye.geometry import VIEW_NAMES, calibration_from_dict, view_rotations


def select_capture_indices(manifest, number):
    captures = manifest["captures"]
    if number < 3 or len(captures) < 3:
        raise ValueError("Need at least three calibration captures")
    positions = np.unique(
        np.linspace(0, len(captures) - 1, min(number, len(captures))).round().astype(int)
    )
    return [captures[index]["capture_index"] for index in positions]


def checked_records(manifest, lens, view, capture_indices):
    rows = [row for row in manifest["images"]
            if row["lens_index"] == lens and row["view_name"] == view
            and row["capture_index"] in capture_indices]
    selected = {row["capture_index"]: row for row in rows}
    if len(rows) != len(capture_indices) or len(selected) != len(capture_indices):
        raise ValueError("Missing or duplicate calibration view records")
    return [selected[index] for index in capture_indices]


def network_intrinsics(work_intrinsics, fields):
    """Express COLMAP work K in the network's integer-centred resize grid."""
    scales = np.asarray(fields["scales"], dtype=np.float64)
    crop = np.asarray(fields.get("crop_pad", [0, 0]), dtype=np.float64)
    if scales.shape != (2,) or np.any(scales <= 0) or not np.allclose(crop, 0):
        raise ValueError("This field trial requires positive pure-resize preprocessing")
    intrinsic = np.asarray(work_intrinsics, dtype=np.float64).copy()
    intrinsic[:2] *= scales[:, None]
    intrinsic[:2, 2] -= 0.5
    return intrinsic


def uniform_pixels(height, width, max_samples):
    if min(height, width) < 4 or max_samples < 16:
        raise ValueError("Need a nontrivial field grid and at least 16 samples")
    side = int(np.sqrt(max_samples))
    yy, xx = np.meshgrid(
        np.linspace(1, height - 2, side).round().astype(int),
        np.linspace(1, width - 2, side).round().astype(int), indexing="ij",
    )
    return np.stack([xx.ravel(), yy.ravel()], axis=-1)


def overlap_weights(source_uv, lens_indices, capture_indices, bin_pixels=24.0):
    """Give repeatedly sampled source regions one combined unit of weight."""
    if bin_pixels <= 0:
        raise ValueError("Overlap bin size must be positive")
    bins = np.floor(np.asarray(source_uv) / bin_pixels).astype(np.int64)
    keys = np.column_stack([lens_indices, capture_indices, bins])
    _, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return 1.0 / count[inverse]


def group_lineage(prepared, manifest_path, manifest, records, identity, seed_policy):
    return {
        "schema_version": 1,
        "source_prepared_dir": str(prepared),
        "source_prepared_fingerprint": manifest["fingerprint"],
        "source_prepared_manifest_sha256": file_hash(manifest_path),
        "source_calibrations": manifest["source_calibrations"],
        "records": [{key: row[key] for key in (
            "image_id", "capture_index", "lens_index", "view_name", "image_name",
            "source_path", "path", "mask_path", "view_from_lens",
        )} for row in records],
        "input_hashes": [[file_hash(prepared / row[key]) for key in ("path", "mask_path")]
                         for row in records],
        "model_identity": identity,
        "rng_seed_policy": seed_policy,
        "pixel_convention": "network integer pixel centres",
        "resize_convention": "input_pixel=(network_pixel+0.5)/scale-0.5",
        "mask_application": "original RGB; eroded source/person mask weights fields",
        "raw_field_retention": "all original up/latitude/confidence values, no refit",
    }


def collect_group(model, prepared, records, output, lineage, reuse_center=None):
    metadata = output.with_suffix(".lineage.json")
    if output.exists():
        recorded = json.loads(metadata.read_text())
        if recorded["configuration"] != lineage or recorded["fields_sha256"] != file_hash(output):
            raise ValueError("Field group changed; use a fresh output directory")
        print(f"[SOURCE FIELDS] Checked cached {output.name}", flush=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if reuse_center is not None:
        # The imported cache reader verifies exact images, masks and model identity.
        predict_fields(None, prepared, records, reuse_center, lineage["model_identity"])
        shutil.copyfile(reuse_center, output)
    else:
        batch_keys = ("up_field", "latitude_field", "up_confidence",
                      "latitude_confidence", "valid_mask", "image")
        assembled = {key: [] for key in batch_keys}
        preprocessing = None
        single_directory = output.parent / ".single_predictions" / output.stem
        for row in records:
            seed = 42 + row["image_id"]
            torch.manual_seed(seed)
            single_identity = {**lineage["model_identity"], "rng_seed": seed}
            single = predict_fields(
                model, prepared, [row], single_directory / f"{row['image_id']}.npz",
                single_identity,
            )
            current_preprocessing = {key: value for key, value in single.items()
                                     if key not in batch_keys}
            if preprocessing is None:
                preprocessing = current_preprocessing
            elif any(not np.array_equal(value, preprocessing[key])
                     for key, value in current_preprocessing.items()):
                raise ValueError("Preprocessing varies within a field group")
            for key in batch_keys:
                # valid_mask has a batch axis just like network predictions.
                assembled[key].append(single[key])
        fields = {key: np.concatenate(value) for key, value in assembled.items()}
        fields.update(preprocessing)
        np.savez_compressed(output, **fields)
        shutil.rmtree(single_directory)
    metadata.write_text(json.dumps(
        {"configuration": lineage, "fields_sha256": file_hash(output)},
        indent=2, allow_nan=False,
    ))
    print(f"[SOURCE FIELDS] Frozen {output.name}", flush=True)


def build_observations(manifest, capture_indices, field_directory, max_samples, bin_pixels):
    from ffba.dualfisheye.source_field_calibration import build_fixed_field_geometry

    calibrations = [calibration_from_dict(row) for row in manifest["source_calibrations"]]
    blocks = {}
    group_reports = []
    for lens in (0, 1):
        for view_index, view in enumerate(VIEW_NAMES):
            path = field_directory / f"camera{lens + 1}_{view}.npz"
            with np.load(path) as fields:
                height, width = fields["valid_mask"].shape[-2:]
                pixels = uniform_pixels(height, width, max_samples)
                network_K = network_intrinsics(manifest["work_intrinsics"], fields)
                geometry = build_fixed_field_geometry(
                    pixels, calibrations[lens], view_rotations()[view], network_K,
                    image_size=(width, height),
                )
                source_uv = geometry["source_uv"]
                inverse_jacobian = geometry["inverse_map_jacobian"]
                geometric_valid = geometry["valid"]
                xx, yy = pixels.T
                valid = geometric_valid & np.isfinite(source_uv).all(axis=-1)
                source_radius = np.linalg.norm(
                    source_uv - [calibrations[lens].cx, calibrations[lens].cy], axis=-1
                ) / calibrations[lens].radius
                counts = []
                for compact_capture, capture in enumerate(capture_indices):
                    up = fields["up_field"][compact_capture, :, yy, xx]
                    if up.shape != (len(pixels), 2):
                        raise ValueError("Unexpected GeoCalib up field indexing")
                    latitude = fields["latitude_field"][compact_capture, 0, yy, xx]
                    up_confidence = fields["up_confidence"][compact_capture, yy, xx]
                    latitude_confidence = fields["latitude_confidence"][compact_capture, yy, xx]
                    selected = (
                        valid & fields["valid_mask"][compact_capture, yy, xx]
                        & np.isfinite(up).all(axis=-1) & np.isfinite(latitude)
                        & np.isfinite(up_confidence) & np.isfinite(latitude_confidence)
                        & (np.linalg.norm(up, axis=-1) > 1e-8)
                        & ((up_confidence > 0) | (latitude_confidence > 0))
                    )
                    count = int(selected.sum())
                    counts.append(count)
                    entries = {
                        "source_uv": source_uv[selected],
                        "inverse_map_jacobian": inverse_jacobian[selected],
                        "up": up[selected] / np.linalg.norm(up[selected], axis=-1, keepdims=True),
                        "sin_latitude": np.sin(latitude[selected]),
                        "up_weight": np.clip(up_confidence[selected], 0, 1),
                        "latitude_weight": np.clip(latitude_confidence[selected], 0, 1),
                        "lens_indices": np.full(count, lens, dtype=np.int32),
                        "capture_indices": np.full(count, compact_capture, dtype=np.int32),
                        "original_capture_indices": np.full(count, capture, dtype=np.int32),
                        "view_indices": np.full(count, view_index, dtype=np.int32),
                        "network_pixels": pixels[selected],
                        "source_radius": source_radius[selected],
                    }
                    for key, value in entries.items():
                        blocks.setdefault(key, []).append(value)
                group_reports.append({"lens_index": lens, "view_name": view,
                                      "samples_per_capture": counts,
                                      "network_K_integer_centres": network_K.tolist(),
                                      "field_cache_sha256": file_hash(path)})
    observations = {key: np.concatenate(value) for key, value in blocks.items()}
    factors = overlap_weights(observations["source_uv"], observations["lens_indices"],
                              observations["capture_indices"], bin_pixels)
    observations["overlap_weight"] = factors
    observations["up_weight"] *= factors
    observations["latitude_weight"] *= factors
    return observations, group_reports


def fit_candidate(observations, calibrations, rotations, output, max_nfev, protocol):
    from ffba.dualfisheye.source_field_calibration import fit_shared_source_fields

    started = time.time()
    result = fit_shared_source_fields(
        observations, calibrations, rotations, gravity_initial=None, max_nfev=max_nfev
    )
    (output / "candidate_calibration.json").write_text(json.dumps(
        {f"camera{lens + 1}": calibration.to_dict()
         for lens, calibration in enumerate(result["calibrations"])},
        indent=2, allow_nan=False,
    ))
    report = {**result["report"], "protocol": protocol,
              "gravity_vectors": np.asarray(result["gravity_vectors"]).tolist(),
              "fit_seconds": time.time() - started}
    (output / "source_field_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"candidate": str(output / "candidate_calibration.json"),
                      "fit_seconds": report["fit_seconds"],
                      "calibrations": [row.to_dict() for row in result["calibrations"]]},
                     allow_nan=False), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--rough-initialization", required=True,
                        help="Coarse Pi3X rig_initialization.npz; only rear rotation is used")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--geocalib-repo", required=True)
    parser.add_argument("--center-field-cache-dir", help="Optional verified old center caches")
    parser.add_argument("--mode", choices=("all", "predict", "fit"), default="all")
    parser.add_argument("--num-captures", type=int, default=16)
    parser.add_argument("--max-samples-per-view", type=int, default=1024)
    parser.add_argument("--overlap-bin-pixels", type=float, default=24)
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepared = Path(args.prepared_dir).resolve()
    output = Path(args.output_dir).resolve()
    manifest_path = prepared / "prepared_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if any(row["model"] != "equidistant_theta_polynomial"
           or np.any(np.asarray(row["distortion"]) != 0)
           or row.get("focal_pixels") is not None
           for row in manifest["source_calibrations"]):
        raise ValueError("No-INSV field trial must start from original zero-distortion estimate")
    capture_indices = select_capture_indices(manifest, args.num_captures)
    calibrations = [calibration_from_dict(row) for row in manifest["source_calibrations"]]
    initialization = Path(args.rough_initialization).resolve()
    with np.load(initialization) as data:
        rear_rotation = data["back_from_rig"][:3, :3].copy()
    if not np.allclose(rear_rotation @ rear_rotation.T, np.eye(3), atol=1e-6):
        raise ValueError("Invalid physical rear rotation in rough initialization")
    rotations = np.stack([np.eye(3), rear_rotation])
    revision = subprocess.check_output(
        ["git", "-C", args.geocalib_repo, "rev-parse", "HEAD"], text=True
    ).strip()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(torch.hub.get_dir()) / "geocalib/distorted.tar"
    model = None
    if args.mode != "fit":
        sys.path.insert(0, str(Path(args.geocalib_repo).resolve()))
        from geocalib import GeoCalib

        torch.set_num_threads(8)
        model = GeoCalib(weights="distorted").to(args.device).eval()
        preprocessing = vars(model.image_processor.conf)
    else:
        recorded_protocol = json.loads((output / "protocol.json").read_text())
        preprocessing = recorded_protocol["model_identity"]["preprocessing"]
    identity = {"revision": revision, "checkpoint_sha256": file_hash(checkpoint),
                "preprocessing": preprocessing}
    protocol = {
        "schema_version": 1,
        "prepared_dir": str(prepared), "prepared_fingerprint": manifest["fingerprint"],
        "prepared_manifest_sha256": file_hash(manifest_path),
        "calibration_capture_indices": capture_indices,
        "model_identity": identity, "weights": "distorted",
        "views": list(VIEW_NAMES), "max_samples_per_view": args.max_samples_per_view,
        "overlap_bin_pixels": args.overlap_bin_pixels,
        "source_input": "estimated equidistant projection only; no INSV parameters",
        "shared_source_parameters": "one focal scale and theta-polynomial k1 per lens",
        "gravity": "one unit rig up direction per selected capture shared by both lenses",
        "physical_rear_rotation_source": str(initialization),
        "rough_initialization_sha256": file_hash(initialization),
        "lens_from_rig_rotations": rotations.tolist(),
        "physical_rear_rotation_optimization": False,
        "acceptance": "independent reconstruction evaluation; no heldout-based fit selection",
        "new_prediction_rng": "torch.manual_seed(42 + original prepared image_id) per image",
        "legacy_center_rng": "unknown; exact verified cached fields retained if supplied",
        "legacy_center_cache_dir": str(Path(args.center_field_cache_dir).resolve())
        if args.center_field_cache_dir else None,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Source field protocol changed; use a separate output directory")
    protocol_path.write_text(json.dumps(protocol, indent=2, allow_nan=False))
    field_directory = output / "field_cache"
    for lens in (0, 1):
        for view in VIEW_NAMES:
            records = checked_records(manifest, lens, view, capture_indices)
            reuse_center = None
            if args.center_field_cache_dir and view == "center":
                reuse_center = Path(args.center_field_cache_dir) / f"camera{lens + 1}.npz"
            seed_policy = "legacy verified cache; RNG seed unknown" if reuse_center else {
                "torch_manual_seed_by_image_id": {str(row["image_id"]): 42 + row["image_id"]
                                                  for row in records}}
            lineage = group_lineage(prepared, manifest_path, manifest, records,
                                    identity, seed_policy)
            path = field_directory / f"camera{lens + 1}_{view}.npz"
            if args.mode == "fit" and not path.exists():
                raise ValueError(f"Missing frozen field group: {path}")
            collect_group(model, prepared, records, path, lineage, reuse_center)
    del model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    observations, groups = build_observations(
        manifest, capture_indices, field_directory, args.max_samples_per_view,
        args.overlap_bin_pixels,
    )
    observations["lens_from_rig_rotations"] = rotations
    observations["selected_original_capture_indices"] = np.asarray(capture_indices)
    np.savez_compressed(output / "observations.npz", **observations)
    (output / "observation_sampling.json").write_text(json.dumps(
        {"num_observations": len(observations["source_uv"]), "groups": groups,
         "overlap_weight_sum": float(observations["overlap_weight"].sum()),
         "observations_sha256": file_hash(output / "observations.npz"),
         "field_weights": "raw confidence times reciprocal source-bin observation count"},
        indent=2, allow_nan=False,
    ))
    if args.mode != "predict":
        fit_candidate(observations, calibrations, rotations, output, args.max_nfev, protocol)


if __name__ == "__main__":
    main()
