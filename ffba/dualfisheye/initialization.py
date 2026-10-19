"""Panorama two-sequence and drone ground-lens Pi3X initialization."""

import gc
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .alignment import (
    align_shared_images,
    recover_front_pose_fragments,
    robust_relative_extrinsic,
    to_homogeneous,
    transform_prediction,
)
from .geometry import VIEW_NAMES, expand_rig_poses
from .rig_bootstrap import bootstrap_initial_rig


def _serializable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serializable(v) for v in value]
    return value


def _load_initial_rig(path):
    """Load an explicit physical back-from-front rigid transform and evidence."""
    path = Path(path).expanduser().resolve()
    payload = path.read_bytes()
    report = json.loads(payload)
    if not isinstance(report, dict) or "back_from_rig" not in report:
        raise ValueError("Initial rig JSON must contain back_from_rig and evidence")
    matrix = np.asarray(report["back_from_rig"])
    if matrix.shape != (4, 4) or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
        raise ValueError("Initial back_from_rig must be a finite numeric 4x4 rigid transform")
    matrix = matrix.astype(np.float64)
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
            or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-7)):
        raise ValueError("Initial back_from_rig must have a proper rotation and homogeneous bottom row")
    evidence = report.get("evidence")
    if not isinstance(evidence, (str, dict)) or not evidence or (isinstance(evidence, str) and not evidence.strip()):
        raise ValueError("Initial rig JSON requires nonempty evidence (a string or object)")
    return matrix, {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "evidence": evidence}


def _finish_single_lens(manifest, lookup, captures, prediction, sequence_report, output, config, fingerprint,
                        back_from_rig, rig_source, started, sequence_cache_reused, ground_lens,
                        legacy_front_only=False):
    predicted_poses = to_homogeneous(prediction["extrinsic"])
    # The canonical rig reference remains camera1 for either ground camera.
    front_poses = (predicted_poses if ground_lens == 0
                   else np.linalg.inv(back_from_rig)[None] @ predicted_poses)
    back_poses = back_from_rig[None] @ front_poses
    ground_camera = f"camera{ground_lens + 1}"
    skipped = {"status": "skipped", "reason": f"drone profile uses only {ground_camera} center images for Pi3X"}
    records = [lookup[t, lens, view] for t in captures for lens in (0, 1) for view in VIEW_NAMES]
    result = {
        "rig_from_world": front_poses,
        "back_from_rig": back_from_rig,
        "extrinsics": expand_rig_poses(front_poses, back_from_rig).reshape(-1, 4, 4),
        "capture_indices": np.asarray(captures),
        "image_ids": np.asarray([r["image_id"] for r in records]),
        "front_unconstrained": front_poses,
        # Retain the legacy NPZ key, with explicit provenance in this report.
        "back_unconstrained": back_poses,
        "front_independently_predicted": np.asarray(ground_lens == 0),
        "back_independently_predicted": np.asarray(ground_lens == 1),
        "intrinsics": np.asarray(manifest["work_intrinsics"]),
    }
    report = {
        "fingerprint": fingerprint, "configuration": config,
        "profile": "drone", "ground_camera": ground_camera,
        "initialization_strategy": "front_only" if legacy_front_only else "single_lens",
        "front": sequence_report if ground_lens == 0 else skipped,
        "back": sequence_report if ground_lens == 1 else skipped,
        "ground_sequence_cache_reused": sequence_cache_reused,
        "front_sequence_cache_reused": sequence_cache_reused and ground_lens == 0,
        "bridges": [], "selected_bridge": None,
        "bridge_status": "skipped; only one physical lens sequence was predicted",
        "rig_quality": {
            "method": rig_source.get("method", "explicit_initial_rig"),
            "status": "not_estimated_from_synchronized_poses",
            "baseline_scene_units": float(np.linalg.norm(back_from_rig[:3, 3])),
            "initial_baseline_is_zero": bool(np.all(back_from_rig[:3, 3] == 0)),
        },
        "initial_rig_source": rig_source,
        "pose_recovery": {"status": "skipped", "reason": "no independent second trajectory", "recovered_capture_positions": []},
        "pose_provenance": {
            "front_unconstrained": ("Pi3X camera1 center sequence" if ground_lens == 0 else
                                    "derived as inverse(back_from_rig) @ Pi3X camera2 center poses; not independently predicted"),
            "back_unconstrained": ("Pi3X camera2 center sequence" if ground_lens == 1 else
                                   "derived as back_from_rig @ Pi3X camera1 center poses; not independently predicted")},
        "back_from_rig": back_from_rig.tolist(),
        "num_formal_images": len(records), "num_rig_frames": len(captures),
        "auxiliary_cameras_in_final_model": 0, "seconds": time.time() - started,
    }
    np.savez_compressed(output / "rig_initialization.npz", **result)
    (output / "initialization_report.json").write_text(json.dumps(report, indent=2))
    print(f"[DUALFISH] Drone initialization complete from {ground_camera}; other sequence and bridges skipped", flush=True)
    return result, report


def load_work_views(prepared_dir, records, size):
    images, masks = [], []
    for record in records:
        image = cv2.imread(str(Path(prepared_dir) / record["path"]))
        mask = cv2.imread(
            str(Path(prepared_dir) / record["mask_path"]), cv2.IMREAD_GRAYSCALE
        )
        if image is None or mask is None:
            raise ValueError(f"Missing prepared view: {record['image_name']}")
        images.append(
            cv2.cvtColor(
                cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
        )
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
        masks.append(cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0)
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    return tensor, np.stack(masks)


def _infer(model, images, K, device, poses=None, pose_mask=None):
    from ffba.initialization.feedforward import run_inference_step_by_step

    # Pi3X ray conditioning uses integer tensor pixels, unlike COLMAP's +0.5.
    model_K = K.copy()
    model_K[:2, 2] -= 0.5
    prediction = run_inference_step_by_step(
        model,
        [images],
        images.shape[-2:],
        device,
        intrinsics_batches=[np.repeat(model_K[None], len(images), axis=0)],
        poses_batches=[poses] if poses is not None else None,
        pose_masks_batches=[pose_mask] if pose_mask is not None else None,
    )[0]
    result = {}
    for key in ("extrinsic", "intrinsic", "depth", "depth_conf"):
        result[key] = prediction[key].detach().cpu().numpy()
    result["depth"] = result["depth"][0]
    del prediction
    return result


def temporal_schedule(num_images, subset_size, overlap):
    """Contiguous capture-order blocks with the existing small-tail balancing."""
    if num_images < 1 or not 2 <= overlap < subset_size:
        raise ValueError("Require images>0 and subset_size>overlap>=2")
    groups = []
    start = 0
    while start < num_images:
        groups.append(np.arange(start, min(start + subset_size, num_images)))
        start += subset_size - overlap
        if start + overlap >= num_images:
            break
    if len(groups) > 1 and len(groups[-1]) < 0.5 * subset_size:
        combined = np.arange(groups[-2][0], num_images)
        split = (len(combined) + overlap) // 2
        groups[-2:] = [combined[:split], combined[split - overlap:]]
    return groups


def _lens_sequence(
    prepared_dir,
    records,
    output,
    model,
    size,
    K,
    device,
    subset_size,
    overlap,
    splitting_type,
    sequence_order,
):
    output.mkdir(parents=True, exist_ok=True)
    final_cache = output / "merged.npz"
    if final_cache.exists() and (output / "alignment.json").exists():
        return dict(np.load(final_cache)), json.loads(
            (output / "alignment.json").read_text()
        )
    images, masks = load_work_views(prepared_dir, records, size)
    schedule_path = output / "schedule.json"
    if schedule_path.exists():
        ids_groups = [
            np.asarray(ids, dtype=int) for ids in json.loads(schedule_path.read_text())
        ]
    else:
        if sequence_order == "temporal":
            ids_groups = temporal_schedule(len(records), subset_size, overlap)
        else:
            from ffba.initialization.partition import create_sequence

            sequence = create_sequence(
                images,
                [r["image_name"] for r in records],
                subset_size=subset_size,
                overlap=overlap,
                splitting_type=splitting_type,
            )
            ids_groups = [
                ids.cpu().numpy().astype(int)
                for ids in sequence.subset_to_img_ids.values()
            ]
            del sequence
        schedule_path.write_text(json.dumps([ids.tolist() for ids in ids_groups]))
    merged = {}
    previous = None
    previous_ids = None
    alignments = []
    for node, ids in enumerate(ids_groups):
        cache = output / f"batch_{node:03d}.npz"
        if cache.exists():
            prediction = dict(np.load(cache))
            if not np.array_equal(prediction.pop("ids"), ids):
                raise ValueError("Cached block identities differ from current schedule")
        else:
            prediction = _infer(model, images[ids], K, device)
            np.savez_compressed(cache, ids=ids, **prediction)
        if previous is not None:
            shared = sorted(set(previous_ids) & set(ids))
            if len(shared) < 2:
                raise ValueError("Lens-local blocks require at least two shared images")
            ia = [int(np.flatnonzero(previous_ids == i)[0]) for i in shared]
            ib = [int(np.flatnonzero(ids == i)[0]) for i in shared]
            similarity = align_shared_images(
                previous, prediction, ia, ib, masks[shared]
            )
            prediction = transform_prediction(prediction, similarity)
            alignments.append(
                {
                    "parent": node - 1,
                    "child": node,
                    "shared_ids": shared,
                    **_serializable(similarity),
                }
            )
            print(
                f"[DUALFISH] Lens block {node}: {_serializable(similarity['quality'])}",
                flush=True,
            )
        for local, identity in enumerate(ids):
            if int(identity) not in merged:
                merged[int(identity)] = {
                    key: value[local] for key, value in prediction.items()
                }
        previous, previous_ids = prediction, ids
    result = {
        key: np.stack([merged[i][key] for i in range(len(records))]) for key in previous
    }
    report = {
        "num_images": len(records),
        "batches": [ids.tolist() for ids in ids_groups],
        "alignments": alignments,
        "view": records[0]["view_name"],
        "sequence_order": sequence_order,
    }
    report = _serializable(report)
    (output / "alignment.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(final_cache, **result)
    del images, masks
    gc.collect()
    torch.cuda.empty_cache()
    return result, report


def initialize_dataset(
    prepared_dir,
    output_dir,
    device="cuda",
    low_size=280,
    subset_size=120,
    overlap=5,
    splitting_type="interleave",
    back_view="center",
    capture_stride=1,
    num_captures=-1,
    bridge_batches=3,
    bridge_captures=8,
    bridge_pose_conditioning=False,
    sequence_order="temporal",
    initialization_strategy=None,
    initial_rig_path="",
    profile="panorama",
    ground_camera="",
):
    # Keep the diagnostic scripts' old keyword API without exposing two ways to
    # choose a profile in the main configuration surface.
    legacy_front_only = initialization_strategy == "front_only"
    if initialization_strategy not in {None, "dual_sequence", "front_only"}:
        raise ValueError("initialization_strategy must be dual_sequence or front_only")
    if profile not in {"panorama", "drone"}:
        raise ValueError("profile must be panorama or drone")
    if initialization_strategy is not None and (profile != "panorama" or ground_camera):
        raise ValueError("Use profile/ground_camera or legacy initialization_strategy, not both")
    if initialization_strategy is not None and legacy_front_only != bool(initial_rig_path):
        raise ValueError("front_only requires initial_rig_path; dual_sequence must leave it empty")
    if legacy_front_only:
        profile, ground_camera = "drone", "camera1"
    single_lens = profile == "drone"
    if single_lens and ground_camera not in {"camera1", "camera2"}:
        raise ValueError("drone profile requires explicit ground_camera=camera1 or camera2; lens ordinals do not identify up/down")
    if not single_lens and (ground_camera or initial_rig_path):
        raise ValueError("panorama profile must leave ground_camera and initial_rig_path empty")
    ground_lens = 0 if ground_camera != "camera2" else 1
    started = time.time()
    initial_rig, rig_source = _load_initial_rig(initial_rig_path) if initial_rig_path else (None, None)
    if low_size <= 0 or low_size % 14:
        raise ValueError("Pi3X low_size must be a positive multiple of 14")
    if not 2 <= overlap < subset_size or (not single_lens and (bridge_batches < 1 or bridge_captures < 3)):
        raise ValueError(
            "Require overlap>=2, subset_size>overlap and bridge_captures>=3"
        )
    if (not single_lens and back_view not in VIEW_NAMES) or capture_stride <= 0:
        raise ValueError("Invalid main view or capture stride")
    if sequence_order not in {"temporal", "appearance"}:
        raise ValueError("sequence_order must be temporal or appearance")
    prepared_dir, output = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text())
    if not manifest["person_masks_enabled"]:
        raise ValueError(
            "Reconstruction requires person masks; unmasked preparation is diagnostic only"
        )
    captures = list(range(len(manifest["captures"])))[::capture_stride]
    if num_captures > 0:
        captures = captures[:num_captures]
    if len(captures) < 3:
        raise ValueError("Need at least three synchronized captures")
    config = {
        "prepared_fingerprint": manifest["fingerprint"],
        "low_size": low_size,
        "subset_size": subset_size,
        "overlap": overlap,
        "splitting_type": splitting_type,
        "sequence_order": sequence_order,
        "back_view": back_view,
        "captures": captures,
        "bridge_batches": bridge_batches,
        "bridge_captures": bridge_captures,
        "pixel_convention": "colmap_half_pi3_integer",
        "version": 3,
    }
    config["bridge_pose_conditioning"] = bridge_pose_conditioning
    if single_lens:
        # Preserve the exact legacy dual-sequence cache protocol by adding
        # strategy/file identity only for the new initialization branch.
        for key in ("back_view", "bridge_batches", "bridge_captures", "bridge_pose_conditioning"):
            config.pop(key)
        if legacy_front_only:
            config.update(initialization_strategy="front_only", version=4)
        else:
            config.update(profile="drone", ground_camera=ground_camera,
                          initial_rig_mode="explicit" if initial_rig_path else "sift_rotation", version=5)
            # Refuse a changed profile/projection before spending CPU time on
            # SIFT. Source identity is compared again after loading the rig.
            prior_path = output / "initialization_configuration.json"
            if prior_path.exists():
                prior = json.loads(prior_path.read_text())["configuration"]
                if {key: value for key, value in prior.items() if key != "initial_rig_source"} != config:
                    raise ValueError("Initialization cache differs; use a separate output directory")
        if initial_rig is None:
            initial_rig, rig_source = bootstrap_initial_rig(prepared_dir, output / "rig_bootstrap", captures)
        config["initial_rig_source"] = rig_source
    fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "initialization_configuration.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text())["fingerprint"] != fingerprint
    ):
        raise ValueError(
            "Initialization cache differs; use a separate output directory"
        )
    config_path.write_text(
        json.dumps({"fingerprint": fingerprint, "configuration": config}, indent=2)
    )
    final_path = output / "rig_initialization.npz"
    if final_path.exists():
        return dict(np.load(final_path)), json.loads(
            (output / "initialization_report.json").read_text()
        )
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)
    lookup = {
        (r["capture_index"], r["lens_index"], r["view_name"]): r
        for r in manifest["images"]
    }
    main_views = [(ground_lens if single_lens else 0, "center")]
    if not single_lens:
        main_views.append((1, back_view))
    main_records = [[lookup[t, lens, view] for t in captures] for lens, view in main_views]
    K = np.asarray(manifest["work_intrinsics"]) * low_size / manifest["work_size"]
    K[2, 2] = 1
    sequence_output = output / ("ground_camera2" if single_lens and ground_lens == 1 else "front")
    front_cache_reused = all((sequence_output / name).is_file() for name in ("merged.npz", "alignment.json"))
    model = None
    if not single_lens or not front_cache_reused:
        from ffba.initialization.feedforward import load_model

        model, device = load_model(device=device)
    front, front_report = _lens_sequence(
        prepared_dir,
        main_records[0],
        sequence_output,
        model,
        low_size,
        K,
        device,
        subset_size,
        overlap,
        splitting_type,
        sequence_order,
    )
    if single_lens:
        result, report = _finish_single_lens(
            manifest, lookup, captures, front, front_report, output, config, fingerprint,
            initial_rig, rig_source, started, front_cache_reused, ground_lens, legacy_front_only,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return result, report
    back, back_report = _lens_sequence(
        prepared_dir,
        main_records[1],
        output / "back",
        model,
        low_size,
        K,
        device,
        subset_size,
        overlap,
        splitting_type,
        sequence_order,
    )
    bridge_results = []
    for group_index, positions in enumerate(
        np.array_split(np.arange(len(captures)), bridge_batches)
    ):
        if len(positions) < 3:
            continue
        anchors = np.unique(
            np.linspace(
                positions[0], positions[-1], min(bridge_captures, len(positions))
            )
            .round()
            .astype(int)
        )
        views = [
            (0, "center"),
            (0, "left"),
            (0, "right"),
            (1, back_view),
            (1, "left"),
            (1, "right"),
        ]
        views = list(dict.fromkeys(views))
        records = [
            lookup[captures[a], lens, view] for a in anchors for lens, view in views
        ]
        index = {
            (r["capture_index"], r["lens_index"], r["view_name"]): i
            for i, r in enumerate(records)
        }
        images, masks = load_work_views(prepared_dir, records, low_size)
        cache = output / f"bridge_{group_index:03d}.npz"
        if cache.exists():
            prediction = dict(np.load(cache))
        else:
            poses, pose_mask = None, None
            if bridge_pose_conditioning:
                poses, pose_mask = [], []
                for a in anchors:
                    front_pose = to_homogeneous(front["extrinsic"][a])
                    for lens, view in views:
                        # Rear dummies carry the same temporal motion but are not injected.
                        view_pose = (
                            np.asarray(
                                lookup[captures[a], lens, view]["view_from_lens"]
                            )
                            @ front_pose
                        )
                        poses.append(np.linalg.inv(view_pose))
                        pose_mask.append(lens == 0)
                poses, pose_mask = np.stack(poses), np.asarray(pose_mask)
            prediction = _infer(model, images, K, device, poses, pose_mask)
            np.savez_compressed(cache, **prediction)
        front_ids = [index[captures[a], 0, "center"] for a in anchors]
        back_ids = [index[captures[a], 1, back_view] for a in anchors]
        bridge_to_front = align_shared_images(
            front, prediction, anchors, front_ids, masks[front_ids]
        )
        bridge_in_front = transform_prediction(prediction, bridge_to_front)
        back_to_front = align_shared_images(
            bridge_in_front, back, back_ids, anchors, masks[back_ids]
        )
        score = (
            bridge_to_front["quality"]["normalized_median_error"]
            + back_to_front["quality"]["normalized_median_error"]
        )
        bridge_results.append(
            {
                "batch": group_index,
                "anchor_positions": anchors.tolist(),
                "num_views": len(records),
                "image_ids": [r["image_id"] for r in records],
                "bridge_to_front": bridge_to_front,
                "back_to_front": back_to_front,
                "score": float(score),
            }
        )
        print(
            f"[DUALFISH] Bridge {group_index}: score={score:.4f}, scale={back_to_front['scale']:.4f}",
            flush=True,
        )
        del images, masks, prediction, bridge_in_front
    if not bridge_results:
        raise ValueError("No valid bridge batches")
    (output / "bridge_report.json").write_text(
        json.dumps(_serializable(bridge_results), indent=2)
    )
    best = min(bridge_results, key=lambda r: r["score"])
    if best["score"] > 0.2:
        raise ValueError(
            f"Bridge alignment too inconsistent: score={best['score']:.4f}"
        )
    similarity = best["back_to_front"]
    for result in bridge_results:
        transform = result["back_to_front"]
        relative = Rotation.from_matrix(
            transform["rotation"] @ similarity["rotation"].T
        )
        result["difference_from_selected"] = {
            "rotation_degrees": float(np.rad2deg(relative.magnitude())),
            "scale_ratio": transform["scale"] / similarity["scale"],
            "translation_distance": float(
                np.linalg.norm(transform["translation"] - similarity["translation"])
            ),
        }
    aligned_back = transform_prediction(back, similarity)
    front_poses = to_homogeneous(front["extrinsic"])
    back_poses = to_homogeneous(aligned_back["extrinsic"])
    # Convert a side main view to its physical lens before synchronized averaging.
    view_from_lens = np.asarray(main_records[1][0]["view_from_lens"])
    back_poses = np.linalg.inv(view_from_lens)[None] @ back_poses
    back_from_rig, rig_quality = robust_relative_extrinsic(front_poses, back_poses)
    rig_poses, pose_recovery = recover_front_pose_fragments(
        front_poses, back_poses, back_from_rig
    )
    formal_records = [
        lookup[t, lens, view]
        for t in captures
        for lens in (0, 1)
        for view in VIEW_NAMES
    ]
    result = {
        "rig_from_world": rig_poses,
        "back_from_rig": back_from_rig,
        "extrinsics": expand_rig_poses(rig_poses, back_from_rig).reshape(-1, 4, 4),
        "capture_indices": np.asarray(captures),
        "image_ids": np.asarray([r["image_id"] for r in formal_records]),
        "front_unconstrained": front_poses,
        "back_unconstrained": back_poses,
        "intrinsics": np.asarray(manifest["work_intrinsics"]),
    }
    report = {
        "fingerprint": fingerprint,
        "configuration": config,
        "front": front_report,
        "back": back_report,
        "bridges": _serializable(bridge_results),
        "selected_bridge": best["batch"],
        "rig_quality": rig_quality,
        "pose_recovery": pose_recovery,
        "back_from_rig": back_from_rig.tolist(),
        "num_formal_images": len(formal_records),
        "num_rig_frames": len(captures),
        "auxiliary_cameras_in_final_model": 0,
        "seconds": time.time() - started,
    }
    np.savez_compressed(final_path, **result)
    (output / "initialization_report.json").write_text(json.dumps(report, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DUALFISH] Initialization complete: {rig_quality}", flush=True)
    return result, report
