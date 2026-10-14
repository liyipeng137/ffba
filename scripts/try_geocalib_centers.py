"""Estimate shared residual center-view calibration without INSV parameters.

GeoCalib remains an optional external checkout. Predictions are cached before
fitting so that fixed- and free-focal experiments use identical visual fields.
This script proposes candidates; it does not change the reconstruction pipeline.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def predict_fields(model, prepared, records, output, model_identity):
    configuration = {
        "images": [record["image_name"] for record in records],
        "input_hashes": [
            [file_hash(prepared / record[key]) for key in ("path", "mask_path")]
            for record in records
        ],
        "mask_application": "original RGB; valid/person mask multiplies field confidence",
        "mask_erosion_network_pixels": 1,
        "model_identity": model_identity,
    }
    configuration_path = output.with_suffix(".json")
    if output.exists():
        recorded = json.loads(configuration_path.read_text())
        if "model_identity" not in recorded:
            # The first trial predates this cache guard. Its completed result
            # records both the exact checkpoint and revision: require that
            # evidence before adding lineage to the frozen field cache.
            owner_path = output.parent.parent / "free_focal/shared_calibration.json"
            owner = json.loads(owner_path.read_text())
            if (owner["checkpoint_sha256"] != model_identity["checkpoint_sha256"]
                    or owner["geocalib_revision"] != model_identity["revision"]):
                raise ValueError("Legacy fields do not match this checkpoint/revision")
            recorded["model_identity"] = model_identity
            if recorded == configuration:
                configuration_path.write_text(json.dumps(recorded, indent=2))
        if recorded != configuration:
            raise ValueError("Field cache inputs changed; use a new output directory")
        with np.load(output) as cache:
            return {key: cache[key] for key in cache.files}
    predictions, valid_masks, images = {}, [], []
    preprocessing = None
    for index, record in enumerate(records):
        image = cv2.imread(str(prepared / record["path"]))
        mask = cv2.imread(str(prepared / record["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise ValueError(f"Missing image/mask {record['image_name']}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255
        data = model.image_processor(tensor.to(next(model.parameters()).device))
        if preprocessing is None:
            preprocessing = {
                key: np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value)
                for key, value in data.items() if key != "image"
            }
        features = {
            "hl": model.model.backbone(data)["features"],
            "ll": model.model.ll_enc(data)["features"],
        }
        fields = model.model.perspective_decoder({"features": features})
        h, w = data["image"].shape[-2:]
        valid = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8)) > 0
        for key, value in fields.items():
            predictions.setdefault(key, []).append(value.detach().cpu().numpy())
        valid_masks.append(valid)
        images.append(data["image"].detach().cpu().numpy())
        print(f"[GEOCALIB] Predicted {index + 1}/{len(records)} {record['image_name']}", flush=True)
    fields = {key: np.concatenate(value) for key, value in predictions.items()}
    fields.update(
        valid_mask=np.stack(valid_masks), image=np.concatenate(images), **preprocessing
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **fields)
    configuration_path.write_text(json.dumps(configuration, indent=2))
    return fields


def fit_shared(model, fields, fixed_focal, focal, steps):
    from ffba.dualfisheye.geocalib_adapter import create_shared_optimizer

    device = next(model.parameters()).device
    data = {
        key: torch.from_numpy(fields[key]).to(device)
        for key in ("image", "scales", "up_field", "latitude_field",
                    "up_confidence", "latitude_confidence")
    }
    valid = torch.from_numpy(fields["valid_mask"]).to(device)
    for key in ("up_confidence", "latitude_confidence"):
        data[key] = data[key] * valid
    if fixed_focal:
        data["prior_focal"] = torch.full(
            (len(valid),), focal * float(fields["scales"][1]), device=device
        )
    optimizer = create_shared_optimizer(num_steps=steps).to(device).eval()
    result = optimizer(data)
    preprocessing = {
        key: torch.from_numpy(fields[key]).to(device)
        for key in ("scales", "crop_pad") if key in fields
    }
    camera = result["camera"].undo_scale_crop(preprocessing)
    rows = camera._data.detach().cpu().numpy()
    # The network predicts in an integer grid after align_corners=False resize.
    # Upstream undo_scale_crop only divides the principal point by scale. Undo
    # the half-pixel sampling translation as well; keep upstream values in the
    # report so this explicit coordinate correction is reviewable.
    upstream_principal_point = rows[0, 4:6].copy()
    rows = rows.copy()
    rows[:, 4:6] += 0.5 / fields["scales"] - 0.5
    if not np.isfinite(rows).all() or not np.allclose(rows, rows[:1], atol=1e-3):
        raise ValueError("Shared camera parameters are nonfinite or differ across images")
    row = rows[0]
    calibration = {
        "model": "brown_simple_radial", "pixel_convention": "integer_centers",
        "width": round(float(row[0])), "height": round(float(row[1])),
        "fx": float(row[2]), "fy": float(row[3]), "cx": float(row[4]),
        "cy": float(row[5]), "k1": float(row[6]),
    }
    information = {
        key: value.detach().cpu().numpy().tolist()
        for key, value in result.items()
        if isinstance(value, torch.Tensor)
    }
    information["gravity"] = result["gravity"].vec3d.detach().cpu().numpy().tolist()
    information["valid_fraction"] = fields["valid_mask"].mean(axis=(1, 2)).tolist()
    if "focal_uncertainty" in information:
        information["focal_uncertainty"] = (
            np.asarray(information["focal_uncertainty"]) / float(fields["scales"][1])
        ).tolist()
    information["focal_uncertainty_units"] = "original center image pixels"
    information["upstream_principal_point_integer"] = upstream_principal_point.tolist()
    information["resize_consistent_principal_point_integer"] = rows[0, 4:6].tolist()
    return calibration, information


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--geocalib-repo", required=True)
    parser.add_argument("--field-cache-dir", help="Reuse the same checked image/mask field predictions")
    parser.add_argument("--num-captures", type=int, default=16)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.num_captures < 3 or args.steps < 1:
        raise ValueError("Need at least three captures and positive steps")
    sys.path.insert(0, str(Path(args.geocalib_repo).resolve()))
    from geocalib import GeoCalib

    prepared, output = Path(args.prepared_dir).resolve(), Path(args.output_dir).resolve()
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    if any(calibration["model"] != "equidistant_theta_polynomial"
           for calibration in manifest["source_calibrations"]):
        raise ValueError("This no-INSV trial must start from estimated source projection")
    captures = manifest["captures"]
    positions = np.unique(np.linspace(0, len(captures) - 1,
                                     min(args.num_captures, len(captures))).round().astype(int))
    indices = [captures[index]["capture_index"] for index in positions]
    output.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "-C", args.geocalib_repo, "rev-parse", "HEAD"], text=True
    ).strip()
    protocol = {
        "prepared_dir": str(prepared), "prepared_fingerprint": manifest["fingerprint"],
        "calibration_capture_indices": indices, "weights": "distorted",
        "geocalib_revision": revision, "camera_model": "simple_radial",
        "variants": ["free_focal", "fixed_focal"], "num_steps": args.steps,
        "primary_variant": "free_focal", "acceptance": "separate heldout reconstruction evaluation",
        "working_output": {"size": manifest["work_size"], "fov_degrees": manifest["work_fov_degrees"]},
        "input_parameters": "estimated projection only; no INSV calibration or reconstruction",
        "shared_parameters": "one effective focal/k1 per lens across all selected center frames",
        "pixel_convention": "GeoCalib integer-grid coordinates; add 0.5 for COLMAP observations",
        "resize_convention": "align_corners=False: input_pixel=(network_pixel+0.5)/scale-0.5",
        "solver_adapter": "correct fixed-focal distortion update index; upstream checkout unchanged",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Calibration protocol changed; use a separate output directory")
    protocol_path.write_text(json.dumps(protocol, indent=2))
    started = time.time()
    torch.set_num_threads(8)
    model = GeoCalib(weights="distorted").to(args.device).eval()
    checkpoint = Path(torch.hub.get_dir()) / "geocalib/distorted.tar"
    model_identity = {
        "revision": revision, "checkpoint_sha256": file_hash(checkpoint),
        "preprocessing": vars(model.image_processor.conf),
    }
    results = {
        variant: {**protocol, "variant": variant, "cameras": {}, "fits": {},
                  "checkpoint_sha256": file_hash(checkpoint)}
        for variant in protocol["variants"]
    }
    for lens in (0, 1):
        records = [row for row in manifest["images"]
                   if row["lens_index"] == lens and row["view_name"] == "center"
                   and row["capture_index"] in indices]
        if [row["capture_index"] for row in records] != indices:
            raise ValueError("Calibration image identity/order differs from protocol")
        field_cache = Path(args.field_cache_dir) if args.field_cache_dir else output / "field_cache"
        fields = predict_fields(
            model, prepared, records, field_cache / f"camera{lens+1}.npz", model_identity
        )
        for variant in protocol["variants"]:
            calibration, fit = fit_shared(
                model, fields, variant == "fixed_focal",
                manifest["work_intrinsics"][0][0], args.steps
            )
            results[variant]["cameras"][f"camera{lens+1}"] = calibration
            results[variant]["fits"][f"camera{lens+1}"] = fit
            print(f"[GEOCALIB] {variant} camera{lens+1}: {calibration}", flush=True)
    for variant, result in results.items():
        result["seconds"] = time.time() - started
        path = output / variant / "shared_calibration.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"[GEOCALIB] Candidates written to {output}", flush=True)


if __name__ == "__main__":
    main()
