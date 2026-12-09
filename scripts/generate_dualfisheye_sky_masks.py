"""Segment prepared dual-fisheye pinhole views and copy masks onto a converted dataset."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.sky import DEFAULT_THRESHOLD, generate_image_sky_masks


def _selected_captures(records, max_captures):
    captures = sorted({int(record["capture_index"]) for record in records})
    if max_captures < 0:
        raise ValueError("max_captures must be nonnegative")
    if not max_captures or len(captures) <= max_captures:
        return captures
    if max_captures == 1:
        return [captures[len(captures) // 2]]
    step = (len(captures) - 1) / (max_captures - 1)
    return [captures[round(index * step)] for index in range(max_captures)]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True, type=Path)
    parser.add_argument("--sfm_dir", required=True, type=Path, help="Converted MoGe/FastGS dataset")
    parser.add_argument("--output_dir", required=True, type=Path, help="Native view masks and provenance")
    parser.add_argument("--model", required=True, type=Path, help="Local skyseg.onnx")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_captures", type=int, default=0, help="0 runs all; otherwise sample evenly")
    args = parser.parse_args()
    prepared, sfm, output = (path.resolve() for path in (args.prepared_dir, args.sfm_dir, args.output_dir))
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    conversion = json.loads((sfm / "conversion_manifest.json").read_text())
    prepared_keys = {
        (record["capture_index"], record["lens_index"], record["view_name"]): record
        for record in manifest["images"]
    }
    captures = _selected_captures(conversion["images"], args.max_captures)
    records = [record for record in conversion["images"] if record["capture_index"] in set(captures)]
    if len(records) != 10 * len(captures):
        raise ValueError("Sky export requires all ten converted views per selected capture")
    names = []
    for record in records:
        key = (record["capture_index"], record["lens_index"], record["view_name"])
        if key not in prepared_keys:
            raise ValueError(f"Converted view is missing from prepared images: {key}")
        names.append(prepared_keys[key]["image_name"])
    report = generate_image_sky_masks(
        prepared / "images", names, output / "skymasks",
        model_dir=args.model, device=args.device, threshold=args.threshold,
    )
    sky_root = sfm / "skymasks"
    sky_root.mkdir(parents=True, exist_ok=True)
    native_root = Path(report["mask_dir"])
    for record, name in zip(records, names, strict=True):
        source = native_root / Path(name).with_suffix(".png")
        target = sky_root / f"{Path(record['image_name']).stem}.png"
        data = source.read_bytes()
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Existing converted sky mask differs: {target}")
        if not target.exists():
            target.write_bytes(data)
    print(json.dumps({key: report[key] for key in ("status", "fingerprint", "num_images", "num_generated", "mask_dir")}, indent=2))


if __name__ == "__main__":
    main()
