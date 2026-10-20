"""Native video decoding preserves synchronized endpoints and metadata geometry."""

import json
import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from ffba.dualfisheye import video


def vendor_report(stream_type=4):
    lenses = []
    for index in (0, 1):
        lenses.append({
            "lens_index": index, "model": "MEI_BROWN", "xi": 2,
            "fx": 100 + 40 * index, "fy": 110 + 40 * index,
            "local_domain": {"width": 80, "height": 80, "cx": 40 + 4 * index, "cy": 38},
            "distortion": {key: 0.0 for key in ("k1", "k2", "k3", "p1", "p2")},
        })
    return {
        "source": {"metadata_sha256": "test-metadata-digest"},
        "selected_offset_field": "offset_v3", "offsets": {"offset_v3": {"lenses": lenses}},
        "metadata": {"stream_type": stream_type, "window_crop_info": {
            "src_width": 80, "src_height": 80, "dst_width": 64, "dst_height": 64}},
    }


@pytest.fixture
def dual_video(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Video integration needs ffmpeg and ffprobe")
    path = tmp_path / "dual.insv"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "testsrc=size=64x64:rate=4:duration=2.5", "-f", "lavfi", "-i",
        "testsrc2=size=64x64:rate=4:duration=2.5", "-map", "0:v", "-map", "1:v",
        "-c:v", "ffv1", "-threads", "1", "-f", "matroska", str(path),
    ], check=True, capture_output=True)
    monkeypatch.setattr(video, "extract_insv_calibration", lambda _path: vendor_report())
    return path


@pytest.mark.parametrize("total,maximum,expected", [
    (10, 3, [0, 4, 9]), (200, 4, [0, 66, 133, 199]),
    (3, 200, [0, 1, 2]), (1, 200, [0]),
])
def test_uniform_sampling_includes_full_sequence_endpoints(total, maximum, expected):
    assert video.uniform_frame_indices(total, maximum) == expected


def test_uniform_sampling_cannot_claim_two_endpoints_for_single_sample():
    with pytest.raises(ValueError, match="first and last"):
        video.uniform_frame_indices(10, 1)


@pytest.mark.parametrize("timestamps,time_base,fps,expected", [
    ([1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250], "1/1000", 1, [0, 4, 8]),
    ([100, 130, 165, 191, 232, 260, 300], "1/100", 1, [0, 3, 6]),
    ([0, 2, 4, 6], "1/1", 1, [0, 1, 2, 3]),
    ([0, 1, 2, 3, 4], "1/4", 2, [0, 2, 4]),
    ([0], "1/30", 1, [0]),
])
def test_timestamp_sampling_uses_pts_relative_to_start_and_deduplicates(timestamps, time_base, fps, expected):
    assert video.timestamp_frame_indices(timestamps, time_base, fps) == expected


def test_timestamp_sampling_has_no_implicit_200_pair_limit():
    indices = video.timestamp_frame_indices(list(range(30 * 301)), "1/30", 1, maximum=-1)
    assert indices == list(range(0, 30 * 301, 30))
    with pytest.raises(ValueError, match="set max_frame_pairs=-1"):
        video.timestamp_frame_indices(list(range(30 * 301)), "1/30", 1, maximum=200)


def test_one_fps_ntsc_video_uses_integer_second_targets_without_frame_stride_drift():
    # 6828 frames at 30000/1001 fps end at 227.794233 seconds.
    indices = video.timestamp_frame_indices([i * 1001 for i in range(6828)], "1/30000", 1)
    assert len(indices) == 228
    assert indices[:18] == [*range(0, 481, 30), 509]
    assert indices[50] == 1499
    assert indices[200] == 5994
    assert indices[-1] == 6803


@pytest.mark.parametrize("fps", [True, -1, 0, float("nan"), float("inf")])
def test_timestamp_sampling_rejects_invalid_rates(fps):
    with pytest.raises(ValueError, match="sampling_fps"):
        video.timestamp_frame_indices([0, 30, 60], "1/30", fps)


def test_synchronization_uses_absolute_pts_not_individual_zeroed_clocks():
    report = video.validate_synchronized_timestamps([[0, 10, 20], [0, 20, 40]], ["1/100", "1/200"])
    assert report["maximum_pts_difference_seconds"] == 0
    with pytest.raises(ValueError, match="not synchronized"):
        video.validate_synchronized_timestamps([[0, 10, 20], [1, 11, 21]], ["1/100"] * 2)
    prefix = video.validate_synchronized_timestamps([[0, 10], [0]], ["1/100"] * 2)
    assert prefix["num_source_frame_pairs"] == 1
    assert prefix["unpaired_trailing_frames"] == [1, 0]
    with pytest.raises(ValueError, match="missing"):
        video.validate_synchronized_timestamps([[0, 10], []], ["1/100"] * 2)
    with pytest.raises(ValueError, match="strictly"):
        video.validate_synchronized_timestamps([[0, 10, 10], [0, 10, 10]], ["1/100"] * 2)


def test_dual_stream_decode_binds_type4_and_converts_crop_intrinsics(dual_video, tmp_path):
    dataset, calibrations, selection, report = video.prepare_insv_input(
        dual_video, tmp_path / "input", max_frame_pairs=3
    )
    assert report["selected_source_frame_indices"] == [0, 4, 9]
    assert report["available_frame_pairs"] == 10
    assert report["selected_frame_pairs"] == 3
    assert report["input_type"] == "insv"
    assert selection["mapping"]["source"] == "insv_stream_type"
    assert [row["lens_index"] for row in selection["transforms"]] == [1, 0]
    assert selection["transforms"][0]["crop"] == [8, 8, 64, 64]
    assert calibrations[0].focal == 140
    assert (calibrations[0].cx, calibrations[0].cy) == (35.5, 29.5)
    assert calibrations[1].focal == 100
    images = sorted((dataset / "camera1").glob("*.png"))
    assert [path.name for path in images] == ["frame_000000.png", "frame_000004.png", "frame_000009.png"]
    assert cv2.imread(str(images[0])).shape == (64, 64, 3)
    assert not np.array_equal(cv2.imread(str(images[0])), cv2.imread(str(images[-1])))
    assert all(row["pts"] >= 0 for row in report["images"])


def test_cache_requires_identical_budget_and_unchanged_images(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    first = video.prepare_insv_input(dual_video, output, 3)
    monkeypatch.setattr(video, "_probe_timestamps", lambda *_: pytest.fail("Cached input must not decode again"))
    assert video.prepare_insv_input(dual_video, output, 3)[3] == first[3]
    with pytest.raises(ValueError, match="configuration changed"):
        video.prepare_insv_input(dual_video, output, 4)
    image = next((first[0] / "camera1").glob("*.png"))
    image.write_bytes(b"changed cached image")
    with pytest.raises(ValueError, match="image hash changed"):
        video.prepare_insv_input(dual_video, output, 3)


def test_uniform_sampling_reuses_legacy_cache_without_rate_field(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    first = video.prepare_insv_input(dual_video, output, max_frame_pairs=3)
    manifest_path = output / "input_manifest.json"
    legacy = json.loads(manifest_path.read_text())
    legacy["protocol"].pop("sampling_fps", None)
    manifest_path.write_text(json.dumps(legacy))
    monkeypatch.setattr(video, "_probe_timestamps", lambda *_: pytest.fail("Legacy cache must not probe again"))
    monkeypatch.setattr(video, "_extract_images", lambda *_: pytest.fail("Legacy cache must not decode again"))
    assert video.prepare_insv_input(dual_video, output, max_frame_pairs=3, sampling_fps=0)[3] == legacy
    assert "sampling_fps" not in first[3]["protocol"]
    assert legacy["selected_source_frame_indices"] == [0, 4, 9]
    with pytest.raises(ValueError, match="configuration changed"):
        video.prepare_insv_input(dual_video, output, max_frame_pairs=3, sampling_fps=1)


def test_timestamp_decode_preserves_native_dimensions_full_rate_and_cache(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    dataset, _, _, report = video.prepare_insv_input(
        dual_video, output, max_frame_pairs=-1, sampling_fps=1.0
    )
    assert report["selected_source_frame_indices"] == [0, 4, 8]
    assert report["protocol"]["sampling_fps"] == 1.0
    assert report["protocol"]["max_frame_pairs"] == -1
    assert report["protocol"]["decode"]["resize"] is False
    assert len(report["images"]) == 6
    assert {tuple(row["size"]) for row in report["images"]} == {(64, 64)}
    for image in dataset.rglob("*.png"):
        assert cv2.imread(str(image)).shape == (64, 64, 3)
    monkeypatch.setattr(video, "_probe_timestamps", lambda *_: pytest.fail("Cache must reuse the full timeline"))
    assert video.prepare_insv_input(dual_video, output, -1, sampling_fps=1)[3] == report
    with pytest.raises(ValueError, match="configuration changed"):
        video.prepare_insv_input(dual_video, output, -1, sampling_fps=2)


def test_timestamp_budget_guard_rejects_before_decode_without_partial_output(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    monkeypatch.setattr(video, "_extract_images", lambda *_: pytest.fail("Do not extract partial-rate output"))
    with pytest.raises(ValueError, match="more frames than max_frame_pairs"):
        video.prepare_insv_input(dual_video, output, 2, sampling_fps=1)
    assert not output.exists()


def test_uncapped_sampling_requires_explicit_timestamp_rate(tmp_path):
    with pytest.raises(ValueError, match="positive sampling_fps"):
        video.prepare_insv_input(tmp_path / "missing.insv", tmp_path / "input", max_frame_pairs=-1)


def test_cache_binds_source_stat_and_metadata_digest(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    video.prepare_insv_input(dual_video, output, 3)
    original = dual_video.stat()
    os.utime(dual_video, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="configuration changed"):
        video.prepare_insv_input(dual_video, output, 3)
    os.utime(dual_video, ns=(original.st_atime_ns, original.st_mtime_ns))
    changed = vendor_report()
    changed["source"]["metadata_sha256"] = "changed-vendor-metadata"
    monkeypatch.setattr(video, "extract_insv_calibration", lambda _: changed)
    with pytest.raises(ValueError, match="configuration changed"):
        video.prepare_insv_input(dual_video, output, 3)


def test_single_stream_reports_missing_physical_lens_before_metadata(tmp_path, monkeypatch):
    path = tmp_path / "single.insv"
    path.write_bytes(b"test video identity")
    monkeypatch.setattr(video, "_probe_streams", lambda _: [{"index": 0}])
    monkeypatch.setattr(video, "extract_insv_calibration", lambda _: pytest.fail("Single missing lens is rejected first"))
    with pytest.raises(ValueError, match="other physical lens"):
        video.prepare_insv_input(path, tmp_path / "output")


def test_explicit_mapping_overrides_known_type_and_unknown_needs_mapping(tmp_path):
    path = tmp_path / "source.insv"
    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text(json.dumps({"pixel_convention": "continuous_corners", "cameras": {
        "camera1": {"lens_index": 0}, "camera2": {"lens_index": 1}}}))
    layout = {"kind": "single_file_dual_stream"}
    mapping, identity = video._lens_mapping(vendor_report(), [path], mapping_path, layout)
    assert identity["source"] == "explicit_mapping"
    assert mapping["cameras"]["camera1"]["lens_index"] == 0
    with pytest.raises(ValueError, match="stream_type"):
        video._lens_mapping(vendor_report(99), [path], "", layout)


def test_extraction_failure_keeps_output_absent_and_removes_staging(dual_video, tmp_path, monkeypatch):
    output = tmp_path / "input"
    def interrupted(*_):
        raise RuntimeError("decoder interruption")
    monkeypatch.setattr(video, "_extract_images", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        video.prepare_insv_input(dual_video, output, 3)
    assert not output.exists()
    assert not list(tmp_path.glob(".input.tmp-*"))


def test_named_single_stream_pair_uses_companion_with_shared_source_indices(dual_video, tmp_path):
    sources = []
    for lens in ("00", "10"):
        source = tmp_path / f"VID_test_{lens}_004.insv"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(dual_video),
                        "-map", f"0:v:{int(lens == '10')}", "-c", "copy", "-f", "matroska", str(source)],
                       check=True, capture_output=True)
        sources.append(source)
    # Starting from the _10_ file still yields canonical camera1=_00_.
    dataset, calibrations, selection, report = video.prepare_insv_input(sources[1], tmp_path / "pair", 3)
    assert selection["mapping"]["source"] == "paired_filename_layout"
    assert [row["lens_index"] for row in selection["transforms"]] == [0, 1]
    assert [row["path"] for row in report["protocol"]["source_files"]] == [str(source) for source in sources]
    assert calibrations[0].focal == 100
    assert report["selected_source_frame_indices"] == [0, 4, 9]
    assert len(list(dataset.rglob("*.png"))) == 6


def test_unknown_paired_filenames_do_not_guess_lens_identity(dual_video, tmp_path):
    sources = []
    for index in (0, 1):
        source = tmp_path / f"unknown{index}.insv"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(dual_video),
                        "-map", f"0:v:{index}", "-c", "copy", "-f", "matroska", str(source)],
                       check=True, capture_output=True)
        sources.append(source)
    with pytest.raises(ValueError, match="Unknown paired INSV filenames"):
        video.prepare_insv_input(sources[0], tmp_path / "output", 3, companion_path=sources[1])


def test_auto_companion_search_uses_symlink_directory(tmp_path, monkeypatch):
    native = tmp_path / "native"
    paired = tmp_path / "paired"
    native.mkdir()
    paired.mkdir()
    primary = native / "VID_test_00_004.insv"
    primary.write_bytes(b"primary")
    (paired / primary.name).symlink_to(primary)
    companion = paired / "VID_test_10_004.insv"
    companion.write_bytes(b"companion")
    monkeypatch.setattr(video, "_probe_streams", lambda _: [{"index": 0, "width": 64, "height": 64}])
    paths, streams, layout = video._resolve_stream_layout(paired / primary.name, "")
    assert paths == [primary, companion]
    assert [stream["input_index"] for stream in streams] == [0, 1]
    assert layout["filename_binding_known"]


def test_paired_tail_difference_samples_shared_first_and_last_frames(dual_video, tmp_path, monkeypatch):
    sources = []
    for index, (lens, count) in enumerate((("00", 9), ("10", 8))):
        source = tmp_path / f"VID_tail_{lens}_004.insv"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(dual_video),
                        "-map", f"0:v:{index}", "-frames:v", str(count), "-c", "copy",
                        "-f", "matroska", str(source)], check=True, capture_output=True)
        sources.append(source)
    output = tmp_path / "shared"
    dataset, _, _, report = video.prepare_insv_input(sources[0], output, 3)
    assert report["available_frame_pairs"] == 8
    assert report["selected_source_frame_indices"] == [0, 4, 7]
    sync = report["timeline"]["synchronization"]
    assert sync["individual_stream_frame_counts"] == [9, 8]
    assert sync["unpaired_trailing_frames"] == [1, 0]
    assert len(report["timeline"]["pts"][0]) == 9
    assert sync["shared_time_range_seconds"] == [0, 1.75]
    assert sorted(path.name for path in (dataset / "camera1").glob("*.png")) == [
        "frame_000000.png", "frame_000004.png", "frame_000007.png"]
    monkeypatch.setattr(video, "_probe_timestamps", lambda *_: pytest.fail("Cache must preserve shared range"))
    assert video.prepare_insv_input(sources[0], output, 3)[3] == report


def test_direct_video_rejects_unknown_pixel_crop_before_decoding(dual_video, tmp_path, monkeypatch):
    report = vendor_report()
    report["metadata"]["window_crop_info"]["src_width"] = 99
    monkeypatch.setattr(video, "extract_insv_calibration", lambda _: report)
    monkeypatch.setattr(video, "_extract_images", lambda *_: pytest.fail("Unknown crop must be rejected before decoding"))
    with pytest.raises(ValueError, match="Unknown.*crop"):
        video.prepare_insv_input(dual_video, tmp_path / "bad", 3)
    assert not (tmp_path / "bad").exists()


def test_direct_video_type3_uses_forward_stream_order_without_resizing(dual_video, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "extract_insv_calibration", lambda _: vendor_report(3))
    dataset, cameras, selection, manifest = video.prepare_insv_input(dual_video, tmp_path / "type3", 3)
    assert [r["lens_index"] for r in selection["transforms"]] == [0, 1]
    assert [c.focal for c in cameras] == [100, 140]
    assert manifest["selected_source_frame_indices"] == [0, 4, 9]
    assert manifest["protocol"]["decode"]["resize"] is False
    assert all(cv2.imread(str(p)).shape[:2] == (64, 64) for p in dataset.rglob("*.png"))
