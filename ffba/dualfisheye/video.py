"""Decode synchronized dual-stream INSV input with explicit lens calibration."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from bisect import bisect_left
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from .calibration_source import calibrations_from_insv
from .insv import extract_insv_calibration


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(arguments):
    try:
        result = subprocess.run(arguments, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"Required video tool is unavailable: {arguments[0]}") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{arguments[0]} failed: {error.stderr[-4000:]}") from error
    return result.stdout


def _probe_streams(path):
    result = json.loads(_run([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=index,codec_name,width,height,time_base,nb_frames,start_time,duration",
        "-of", "json", str(path),
    ]))
    streams = sorted(result.get("streams", []), key=lambda row: row["index"])
    if len(streams) not in (1, 2):
        raise ValueError(f"INSV input needs one or two video streams, found {len(streams)}")
    for stream in streams:
        if min(stream.get("width", 0), stream.get("height", 0)) <= 0:
            raise ValueError("INSV video stream has invalid image dimensions")
        try:
            time_base = Fraction(stream["time_base"])
        except (KeyError, ValueError, ZeroDivisionError) as error:
            raise ValueError("INSV video stream has no valid time base") from error
        if time_base <= 0:
            raise ValueError("INSV video stream time base must be positive")
    return streams


def _paired_filename(path):
    return re.match(r"^(.*)_(00|10)_([^/]+)\.insv$", path.name, flags=re.IGNORECASE)


def _resolve_stream_layout(requested_path, companion_path):
    primary = requested_path.resolve()
    primary_streams = _probe_streams(primary)
    if len(primary_streams) == 2:
        if companion_path:
            raise ValueError("A dual-stream INSV must not also specify a companion file")
        return [primary], [dict(stream, input_index=0, source_path=str(primary))
                           for stream in primary_streams], {"kind": "single_file_dual_stream"}
    companion = Path(companion_path).expanduser().resolve() if companion_path else None
    name = _paired_filename(requested_path)
    if companion is None and name:
        other_lens = "10" if name[2] == "00" else "00"
        sibling = f"{name[1]}_{other_lens}_{name[3]}.insv"
        for parent in (requested_path.parent, primary.parent):
            candidate = parent / sibling
            if candidate.is_file():
                companion = candidate.resolve()
                break
    if companion is None or not companion.is_file():
        raise ValueError(
            "This INSV contains only one video stream; the other physical lens video "
            "is required. Set companion_path or place its matching _00_/_10_ sibling "
            "in the same directory. Archives are not extracted automatically."
        )
    if companion == primary:
        raise ValueError("INSV companion must be a different video file")
    companion_streams = _probe_streams(companion)
    if len(companion_streams) != 1:
        raise ValueError("An INSV companion must contain exactly one lens video stream")
    other_name = _paired_filename(companion)
    known_pair = bool(name and other_name and name[1] == other_name[1]
                      and name[3] == other_name[3] and {name[2], other_name[2]} == {"00", "10"})
    sources = [(primary, primary_streams[0]), (companion, companion_streams[0])]
    if known_pair and name[2] == "10":
        sources.reverse()
    paths = [item[0] for item in sources]
    streams = [dict(stream, input_index=index, source_path=str(path))
               for index, (path, stream) in enumerate(sources)]
    return paths, streams, {
        "kind": "paired_single_stream_files", "filename_binding_known": known_pair,
        "evidence": "matching _00_/_10_ filenames; camera1 is _00_, camera2 is _10_"
        if known_pair else "explicitly supplied file order; lens identity requires mapping_json",
        "physical_front_back_identity_verified": False,
    }


def uniform_frame_indices(total, maximum):
    """Sample the whole sequence, retaining both endpoints when there are two."""
    if type(total) is not int or type(maximum) is not int or min(total, maximum) <= 0:
        raise ValueError("Frame count and maximum frame pairs must be positive integers")
    count = min(total, maximum)
    if total > 1 and count == 1:
        raise ValueError("At least two frame pairs are needed to include the first and last frame")
    return np.linspace(0, total - 1, count).round().astype(int).tolist()


def timestamp_frame_indices(timestamps, time_base, sampling_fps, maximum=-1):
    """Select nearest unique frames at 0, 1/fps, ... from the first PTS.

    Targets cover the complete common timeline. A positive maximum is a guard,
    not permission to truncate the video or silently lower its sampling rate.
    Equal-distance targets choose the earlier source frame.
    """
    if (type(sampling_fps) not in (int, float) or not math.isfinite(sampling_fps)
            or sampling_fps <= 0):
        raise ValueError("sampling_fps must be finite and positive")
    if type(maximum) is not int or (maximum != -1 and maximum <= 0):
        raise ValueError("max_frame_pairs must be -1 or a positive integer")
    if not timestamps or any(type(value) is not int for value in timestamps):
        raise ValueError("Timestamp sampling requires integer frame PTS")
    base = Fraction(time_base)
    if base <= 0 or any(right <= left for left, right in pairwise(timestamps)):
        raise ValueError("Timestamp sampling requires a positive time base and increasing PTS")
    times = [value * base for value in timestamps]
    rate = Fraction(str(sampling_fps))
    target_count = int((times[-1] - times[0]) * rate) + 1
    indices = []
    for ordinal in range(target_count):
        target = times[0] + ordinal / rate
        right = bisect_left(times, target)
        if right == 0:
            index = 0
        elif right == len(times) or target - times[right - 1] <= times[right] - target:
            index = right - 1
        else:
            index = right
        if not indices or index != indices[-1]:
            indices.append(index)
            if maximum > 0 and len(indices) > maximum:
                raise ValueError(
                    "sampling_fps selects more frames than max_frame_pairs; "
                    "set max_frame_pairs=-1 to retain the requested rate over the full video"
                )
    return indices


def _select_frame_indices(timestamps, time_bases, synchronization, maximum, sampling_fps):
    count = synchronization["num_source_frame_pairs"]
    if sampling_fps > 0:
        return timestamp_frame_indices(timestamps[0][:count], time_bases[0], sampling_fps, maximum)
    return uniform_frame_indices(count, maximum)


def validate_synchronized_timestamps(timestamps, time_bases):
    """Validate the synchronized common prefix and report unpaired tail frames."""
    if len(timestamps) != 2 or len(time_bases) != 2:
        raise ValueError("Synchronization validation needs two lens timelines")
    if not timestamps[0] or not timestamps[1]:
        raise ValueError("INSV lens streams have missing frame timestamps")
    bases = [Fraction(value) for value in time_bases]
    if any(base <= 0 for base in bases):
        raise ValueError("Video time bases must be positive")
    tolerance = max(bases) / 2
    for values in timestamps:
        if any(type(value) is not int for value in values):
            raise ValueError("Video frame PTS must be available as integer time-base ticks")
        if any(right <= left for left, right in pairwise(values)):
            raise ValueError("INSV frame PTS must increase strictly in display order")
    common_count = min(map(len, timestamps))
    differences = [abs(a * bases[0] - b * bases[1])
                   for a, b in zip(timestamps[0][:common_count], timestamps[1][:common_count], strict=True)]
    maximum = max(differences)
    if maximum > tolerance:
        raise ValueError(
            "INSV lens streams are not synchronized: frame PTS difference "
            f"{float(maximum):.9f}s exceeds {float(tolerance):.9f}s. "
            "Frame offsets are not corrected automatically."
        )
    shared_start = max(values[0] * base for values, base in zip(timestamps, bases, strict=True))
    shared_end = min(values[common_count - 1] * base
                     for values, base in zip(timestamps, bases, strict=True))
    return {"num_source_frame_pairs": common_count,
            "individual_stream_frame_counts": list(map(len, timestamps)),
            "unpaired_trailing_frames": [len(values) - common_count for values in timestamps],
            "unpaired_trailing_pts": [values[common_count:] for values in timestamps],
            "shared_time_range_seconds": [float(shared_start), float(shared_end)],
            "maximum_pts_difference_seconds": float(maximum),
            "pts_tolerance_seconds": float(tolerance),
            "policy": "common display-frame prefix; absolute PTS within half the coarser clock tick; excess tails excluded"}


def _probe_timestamps(paths, streams):
    timelines = {}
    for input_index, path in enumerate(paths):
        result = json.loads(_run([
            "ffprobe", "-v", "error", "-threads", "4", "-select_streams", "v", "-show_frames",
            "-show_entries", "frame=stream_index,best_effort_timestamp,pts", "-of", "json", str(path),
        ]))
        for frame in result.get("frames", []):
            pts = frame.get("pts", frame.get("best_effort_timestamp"))
            if pts is None:
                raise ValueError("INSV frame has no usable presentation timestamp")
            timelines.setdefault((input_index, frame["stream_index"]), []).append(int(pts))
    timestamps = [timelines.get((stream["input_index"], stream["index"]), []) for stream in streams]
    validation = validate_synchronized_timestamps(timestamps, [s["time_base"] for s in streams])
    for stream, values in zip(streams, timestamps, strict=True):
        declared = stream.get("nb_frames")
        if declared not in (None, "N/A", "0") and int(declared) != len(values):
            raise ValueError("INSV declared frame count disagrees with decoded frame timestamps")
    return timestamps, validation


def _lens_mapping(report, paths, mapping_json, layout):
    stream_type = report["metadata"].get("stream_type")
    if mapping_json:
        mapping_path = Path(mapping_json).expanduser().resolve()
        mapping = json.loads(mapping_path.read_text())
        if mapping.get("source_insv") and Path(mapping["source_insv"]).expanduser().resolve() not in paths:
            raise ValueError("Explicit lens mapping belongs to a different INSV file")
        for name in ("camera1", "camera2"):
            if mapping["cameras"][name].get("rotation_degrees", 0) != 0:
                raise ValueError("Direct INSV decoding requires zero image rotation in mapping_json")
        return mapping, {"source": "explicit_mapping", "path": str(mapping_path),
                         "sha256": _sha256(mapping_path), "stream_type": stream_type,
                         "metadata_or_filename_order_overridden": True}
    if layout["kind"] == "paired_single_stream_files":
        if not layout["filename_binding_known"]:
            raise ValueError("Unknown paired INSV filenames need an explicit lens mapping_json")
        order, evidence = (0, 1), layout["evidence"]
        source = "paired_filename_layout"
    elif stream_type in (3, 4):
        order = (0, 1) if stream_type == 3 else (1, 0)
        evidence, source = f"INSV metadata stream_type={stream_type}", "insv_stream_type"
    else:
        raise ValueError("Unknown or missing INSV stream_type needs an explicit lens mapping_json")
    return {
        "pixel_convention": "continuous_corners",
        "cameras": {
            f"camera{index + 1}": {
                "lens_index": lens, "rotation_degrees": 0,
                "evidence": f"{evidence}; decoded camera ordinal {index}",
            } for index, lens in enumerate(order)
        },
    }, {"source": source, "stream_type": stream_type,
         "physical_front_back_identity_verified": False}


def _extract_images(paths, staging, streams, indices):
    expression = "+".join(f"eq(n,{index})" for index in indices)
    filter_path = staging / "extract_filter.txt"
    filter_path.write_text(";".join(
        f"[{stream['input_index']}:{stream['index']}]select='{expression}',setsar=1[lens{lens}]"
        for lens, stream in enumerate(streams)
    ))
    arguments = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for path in paths:
        arguments.extend(["-threads", "4", "-noautorotate", "-i", str(path)])
    arguments.extend(["-filter_complex_threads", "2", "-filter_complex_script", str(filter_path),
                      "-vsync", "0"])
    for lens in (0, 1):
        directory = staging / "dataset" / f"camera{lens + 1}"
        directory.mkdir(parents=True)
        arguments.extend(["-map", f"[lens{lens}]", "-an", "-c:v", "png", "-pix_fmt", "rgb24",
                          "-threads", "2", "-compression_level", "3", "-start_number", "0",
                          str(directory / "selected_%06d.png")])
    _run(arguments)
    filter_path.unlink()
    records = []
    for lens, stream in enumerate(streams):
        directory = staging / "dataset" / f"camera{lens + 1}"
        files = sorted(directory.glob("selected_*.png"))
        if len(files) != len(indices):
            raise ValueError("Decoded image count differs from selected source frame indices")
        for ordinal, (source_index, temporary) in enumerate(zip(indices, files, strict=True)):
            image = cv2.imread(str(temporary), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (stream["height"], stream["width"]):
                raise ValueError("Decoded PNG dimensions disagree with the source video stream")
            image_path = directory / f"frame_{source_index:06d}.png"
            temporary.rename(image_path)
            records.append({"camera": f"camera{lens + 1}", "capture_index": ordinal,
                            "source_frame_index": source_index,
                            "relative_path": image_path.relative_to(staging).as_posix(),
                            "size": [stream["width"], stream["height"]],
                            "sha256": _sha256(image_path)})
    return records


def _check_cached_images(output, manifest):
    expected = {output / row["relative_path"] for row in manifest["images"]}
    actual = {path for path in (output / "dataset").rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("Cached INSV image inventory changed; use a fresh output directory")
    for row in manifest["images"]:
        image_path = output / row["relative_path"]
        if _sha256(image_path) != row["sha256"]:
            raise ValueError("Cached INSV image hash changed; use a fresh output directory")


def prepare_insv_input(path, output_dir, max_frame_pairs=200, mapping_json="",
                       fov=200.0, radius_scale=25 / 24, companion_path="", sampling_fps=0.0):
    """Return (dataset_path, typed calibrations, calibration selection, input report).

    The dataset contains lossless RGB PNGs from both unrotated native-size video
    streams, either in one file or a synchronized _00_/_10_ pair. Metadata or
    paired filenames establish default lens order; an explicit mapping can
    override it. Unknown layouts require that mapping. The output is an
    immutable cache; changed inputs or sampling require another directory.
    sampling_fps=0 keeps uniform budget sampling; positive values sample the
    complete synchronized timeline by PTS. max_frame_pairs=-1 removes the cap
    only in that timestamp mode. Decoding never rotates or resizes images.
    Uniform mode retains the legacy cache protocol; timestamp caches also
    bind sampling_fps so changing the rate cannot reuse another frame set.
    """
    if (type(sampling_fps) not in (int, float) or not math.isfinite(sampling_fps)
            or sampling_fps < 0):
        raise ValueError("sampling_fps must be finite and nonnegative")
    if (type(max_frame_pairs) is not int
            or (max_frame_pairs != -1 and max_frame_pairs <= 0)
            or (max_frame_pairs == -1 and sampling_fps == 0)):
        raise ValueError("max_frame_pairs must be positive, or -1 with positive sampling_fps")
    requested_path = Path(path).expanduser().absolute()
    path = requested_path.resolve()
    output = Path(output_dir).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"INSV input file does not exist: {path}")
    if output == path or output in path.parents:
        raise ValueError("INSV output cannot replace the source file or its parent directory")
    paths, streams, layout = _resolve_stream_layout(requested_path, companion_path)
    if any(output == source or output in source.parents for source in paths):
        raise ValueError("INSV output cannot replace a source file or its parent directory")
    metadata = extract_insv_calibration(paths[0])
    mapping, mapping_identity = _lens_mapping(metadata, paths, mapping_json, layout)
    sizes = [(stream["width"], stream["height"]) for stream in streams]
    calibrations, transforms = calibrations_from_insv(metadata, sizes, mapping, fov, radius_scale)
    source_stats = [source.stat() for source in paths]
    source_files = [{"path": str(source), "size_bytes": status.st_size,
                     "mtime_ns": status.st_mtime_ns, "sha256": _sha256(source)}
                    for source, status in zip(paths, source_stats, strict=True)]
    protocol = {
        "source_files": source_files, "input_layout": layout,
        "metadata_sha256": metadata["source"]["metadata_sha256"],
        "metadata_field": metadata["selected_offset_field"],
        "max_frame_pairs": max_frame_pairs, "source_fov_degrees": fov,
        "source_radius_scale": radius_scale, "video_streams": streams,
        "lens_mapping": mapping, "mapping_identity": mapping_identity,
        "decode": {"format": "png", "pixel_format": "rgb24", "rotate": False,
                   "resize": False, "mask_people": False},
        "sampling": (
            "nearest unique display frames at k/sampling_fps seconds from the first shared PTS; "
            "complete synchronized prefix, earlier frame wins ties, positive max_frame_pairs is an error guard"
            if sampling_fps > 0 else
            "uniform display-frame indices over the common synchronized prefix including endpoints"
        ),
    }
    if sampling_fps > 0:
        protocol["sampling_fps"] = sampling_fps
    selection = {
        "requested": "insv_video", "selected": "insv", "source_insv": str(paths[0]),
        "source_videos": [str(source) for source in paths],
        "metadata_field": metadata["selected_offset_field"],
        "metadata_sha256": metadata["source"]["metadata_sha256"],
        "mapping": mapping_identity, "transforms": transforms,
        "baseline_metres_candidate_not_applied": metadata.get("baseline_metres_candidate"),
        "projection_policy": "exact source model from INSV; native unrotated decoded RGB pixels",
    }
    manifest_path = output / "input_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("protocol") != protocol:
            raise ValueError("INSV input/cache configuration changed; use a fresh output directory")
        _check_cached_images(output, manifest)
        synchronization = validate_synchronized_timestamps(manifest["timeline"]["pts"],
                                                           manifest["timeline"]["time_bases"])
        indices = _select_frame_indices(manifest["timeline"]["pts"], manifest["timeline"]["time_bases"],
                                        synchronization, max_frame_pairs, sampling_fps)
        if (manifest["available_frame_pairs"] != synchronization["num_source_frame_pairs"]
                or manifest["selected_source_frame_indices"] != indices
                or manifest["selected_frame_pairs"] != len(indices)):
            raise ValueError("Cached INSV sampling differs from synchronized common range")
        return output / "dataset", calibrations, selection, manifest
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("INSV output has no complete input manifest; use a fresh output directory")
    timestamps, synchronization = _probe_timestamps(paths, streams)
    indices = _select_frame_indices(timestamps, [stream["time_base"] for stream in streams],
                                    synchronization, max_frame_pairs, sampling_fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        records = _extract_images(paths, staging, streams, indices)
        for source, status in zip(paths, source_stats, strict=True):
            if source.stat().st_size != status.st_size or source.stat().st_mtime_ns != status.st_mtime_ns:
                raise ValueError("INSV input changed during frame extraction")
        for record in records:
            lens = int(record["camera"][-1]) - 1
            pts = timestamps[lens][record["source_frame_index"]]
            record["pts"] = pts
            record["timestamp_seconds"] = float(pts * Fraction(streams[lens]["time_base"]))
        manifest = {
            "schema": "ffba.insv_input.v1", "protocol": protocol, "input_type": "insv",
            "dataset_relative_path": "dataset", "num_frame_pairs": len(indices),
            "selected_frame_pairs": len(indices),
            "available_frame_pairs": synchronization["num_source_frame_pairs"],
            "selected_source_frame_indices": indices,
            "timeline": {"time_bases": [stream["time_base"] for stream in streams],
                         "pts": timestamps, "synchronization": synchronization},
            "calibration_selection": selection,
            "source_calibrations": {f"camera{lens + 1}": calibration.to_dict()
                                    for lens, calibration in enumerate(calibrations)},
            "images": records,
        }
        (staging / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        (staging / "insv_calibration.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
        if output.exists():
            output.rmdir()
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output / "dataset", calibrations, selection, manifest
