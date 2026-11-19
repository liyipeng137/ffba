"""Final dual-fisheye output filters are explicit, independent and strict."""

import pytest
import yaml

from ffba.config import load_config as load_pinhole_config
from ffba.dualfisheye.config import DEFAULT_CONFIG, flatten, load_config, parse_args
from ffba.reconstruction_config import save_resolved_config


def write_config(tmp_path, **settings):
    path = tmp_path / "point_filter.yaml"
    path.write_text(yaml.safe_dump({"dualfisheye": settings}))
    return path


def test_default_output_filters_and_manual_resolution_apply_to_all_dual_presets():
    for path in (None, *DEFAULT_CONFIG.parent.glob("dualfisheye*.yaml")):
        values = flatten(load_config(path))
        assert values["dualfish_pinhole_size"] == 1024
        assert values["dualfish_final_min_tri_angle"] == 1.0
        assert values["dualfish_max_point_distance_ratio"] == 10.0


@pytest.mark.parametrize("angle,ratio", [(0, 0), (0, 10), (1, 0), (1.5, 12.5), (90, 100)])
def test_filter_overrides_parse_flatten_and_save_without_changing_defaults(tmp_path, angle, ratio):
    path = write_config(tmp_path, final_min_tri_angle=angle, max_point_distance_ratio=ratio)
    args = parse_args(["--config", str(path), "--dataset", "images", "--output_dir", str(tmp_path)])
    assert args.dualfish_final_min_tri_angle == angle
    assert args.dualfish_max_point_distance_ratio == ratio
    save_resolved_config(args, tmp_path)
    saved = yaml.safe_load((tmp_path / "resolved_config.yaml").read_text())
    assert saved["dualfisheye"]["final_min_tri_angle"] == angle
    assert saved["dualfisheye"]["max_point_distance_ratio"] == ratio
    assert flatten(load_config())["dualfish_final_min_tri_angle"] == 1.0
    assert flatten(load_config())["dualfish_max_point_distance_ratio"] == 10.0


@pytest.mark.parametrize("field,value", [
    ("final_min_tri_angle", -1), ("final_min_tri_angle", 90.01), ("max_point_distance_ratio", -1),
])
def test_invalid_filter_ranges_fail_before_optional_models(tmp_path, field, value):
    with pytest.raises(ValueError, match=rf"dualfisheye\.{field}"):
        load_config(write_config(tmp_path, **{field: value}))


@pytest.mark.parametrize("field", ["final_min_tri_angle", "max_point_distance_ratio"])
def test_pinhole_rejects_rig_filter_overrides(tmp_path, field):
    with pytest.raises(ValueError, match="Unknown configuration field: dualfisheye"):
        load_pinhole_config(write_config(tmp_path, **{field: 0}))
