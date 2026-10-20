"""Compare the formal controller against the previous BAE filtering contract."""

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import logging
from dataclasses import dataclass
from unittest.mock import Mock

import pytest


def load_controller(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("final_round", [False, True])
@pytest.mark.parametrize("filter_rounds", [1, 3, 5])
def test_bae_controller_matches_existing_filter_schedule(
    monkeypatch, final_round, filter_rounds
):
    root = Path(__file__).resolve().parents[1]
    solver = ModuleType("gluemap.estimators.bae_solver")
    calls = []

    def solve(reconstruction, virtual, negative, **kwargs):
        calls.append(("solve", kwargs))
        return reconstruction, virtual, {"successful": True}

    solver.bundle_adjustment_bae = solve
    monkeypatch.setitem(sys.modules, "gluemap.estimators.bae_solver", solver)

    def filter_(reconstruction, error_type, threshold, min_length, **kwargs):
        calls.append(("filter", threshold, min_length))
        # Enough removal to have triggered the old Ceres re-BA path.
        return 100, 10

    namespace = dict(
        __name__=__name__,
        dataclass=dataclass,
        pycolmap=SimpleNamespace(Reconstruction=object),
        logger=logging.getLogger("test"),
        logging=logging,
        filter_reconstruction_by_reprojection_error=filter_,
        ReprojectionErrorType=SimpleNamespace(NORMALIZED="normalized"),
    )
    previous = load_controller(
        root / "third_party/gluemap/gluemap/controllers/augmented_bundle_adjustment.py",
        {"IterativeBAOptions", "iterative_bundle_adjustment"},
        dict(namespace),
    )
    current = load_controller(
        root / "ffba/reconstruction/bae.py",
        {"IterativeBAOptions", "iterative_bundle_adjustment"},
        dict(namespace),
    )
    common = dict(
        max_filter_iterations=filter_rounds,
        normalized_reproj_threshold=0.01,
        min_track_length=2,
        bae_device="cuda",
        bae_max_iterations=20,
        bae_optimize_intrinsics=True,
        bae_fix_gauge="two_cams",
        bae_robust_loss="huber",
        bae_huber_delta=2.0,
        run_post_ba_filter=final_round,
    )
    reconstruction = SimpleNamespace(
        points3D={1: SimpleNamespace(track=SimpleNamespace(elements=[1, 2, 3]))}
    )
    old_options = previous["IterativeBAOptions"](
        **common, ba_backend="bae", allow_re_ba_after_filter=False
    )
    new_options = current["IterativeBAOptions"](**common)
    previous["iterative_bundle_adjustment"](reconstruction, None, {}, old_options)
    expected = list(calls)
    calls.clear()
    current["iterative_bundle_adjustment"](
        reconstruction, None, {}, options=new_options
    )
    assert calls == expected
    assert len([c for c in calls if c[0] == "solve"]) == 1
    assert new_options.last_ba_summary == old_options.last_ba_summary
    with pytest.raises(ValueError, match="real tracks only"):
        current["iterative_bundle_adjustment"](
            reconstruction, object(), {}, options=new_options
        )


@pytest.mark.parametrize("matrix_free_normal", [False, True])
def test_bae_controller_forwards_matrix_free_normal(monkeypatch, matrix_free_normal):
    root = Path(__file__).resolve().parents[1]
    calls = []
    solver = ModuleType("gluemap.estimators.bae_solver")

    def solve(reconstruction, virtual, negative, *, matrix_free_normal=False, **kwargs):
        calls.append(matrix_free_normal)
        return reconstruction, virtual, {"matrix_free_normal": matrix_free_normal}

    solver.bundle_adjustment_bae = solve
    monkeypatch.setitem(sys.modules, "gluemap.estimators.bae_solver", solver)
    current = load_controller(
        root / "ffba/reconstruction/bae.py",
        {"IterativeBAOptions", "iterative_bundle_adjustment"},
        {"__name__": __name__, "dataclass": dataclass},
    )
    options = current["IterativeBAOptions"](
        max_filter_iterations=3,
        normalized_reproj_threshold=0.01,
        min_track_length=2,
        bae_device="cuda",
        bae_max_iterations=20,
        bae_optimize_intrinsics=True,
        bae_fix_gauge="two_cams",
        bae_robust_loss="huber",
        bae_huber_delta=2.0,
        bae_matrix_free_normal=matrix_free_normal,
        run_post_ba_filter=False,
    )
    reconstruction = object()
    assert current["iterative_bundle_adjustment"](
        reconstruction, options=options
    ) == (reconstruction, None)
    assert calls == [matrix_free_normal]
    assert options.last_ba_summary["matrix_free_normal"] is matrix_free_normal


@pytest.mark.parametrize("matrix_free_normal", [False, True])
def test_refinement_carries_public_matrix_free_option(monkeypatch, matrix_free_normal):
    """The ordinary refinement entry point must reach the BAE controller option."""
    root = Path(__file__).resolve().parents[1]
    options_type = load_controller(
        root / "ffba/reconstruction/bae.py",
        {"IterativeBAOptions"},
        {"__name__": __name__, "dataclass": dataclass},
    )["IterativeBAOptions"]
    options_factory = Mock(side_effect=options_type)
    imports = {
        "ffba.geometry": {"global_pose_dicts_from_w2c": lambda _: ({}, {})},
        "ffba.reconstruction.budget": {
            "prune_reconstruction_for_bae_observation_budget": Mock(),
        },
        "ffba.reconstruction.database": {
            "load_database_keypoints_per_image": lambda *_: {},
        },
        "ffba.reconstruction.tracks": {
            name: Mock() for name in (
                "run_reprojection_filter_with_stats", "run_select_tracks",
                "triangulate_from_seed_reconstruction",
            )
        },
        "ffba.reporting.tracks": {
            name: Mock(return_value={}) for name in (
                "build_s_keypoint_count", "classify_tracks_by_s_keypoints",
                "count_reconstruction_observations", "log_angular_errors_by_track_source",
                "summarize_angular_errors_by_track_source", "summarize_ba_solver_result",
                "summarize_reconstruction",
            )
        },
        "ffba.runtime": {"debug": Mock()},
        "ffba.reconstruction.bae": {
            "IterativeBAOptions": options_factory,
            "build_seed_reconstruction_for_ba": Mock(return_value=object()),
            "iterative_bundle_adjustment": Mock(),
        },
    }
    for module_name, symbols in imports.items():
        module = ModuleType(module_name)
        module.__dict__.update(symbols)
        monkeypatch.setitem(sys.modules, module_name, module)
    import time

    current = load_controller(
        root / "ffba/reconstruction/refinement.py",
        {"run_merg3r_augmented_refinement_loop"},
        {"time": time},
    )
    # Zero outer rounds isolates setup and avoids changing triangulation/filtering.
    args = SimpleNamespace(
        num_refinement_iterations=0,
        filter_reproj_error_threshold=0.01,
        augmented_ba_max_filter_iterations=3,
        augmented_ba_normalized_reproj_threshold=0.01,
        bae_matrix_free_normal=matrix_free_normal,
    )
    _, _, stats = current["run_merg3r_augmented_refinement_loop"](
        args=args, pycolmap=None, output_dir=root, image_names=[],
        image_size_hw=(32, 32), camera_model="PINHOLE", extrinsic=None,
        global_intrinsics=[], intrinsics_mapping={}, virtual_predictions_dict={},
        features=[], database_path=root / "unused.db",
    )
    assert options_factory.call_args.kwargs["bae_matrix_free_normal"] is matrix_free_normal
    assert stats["bae_matrix_free_normal"] is matrix_free_normal
