"""Render sparse structure and capture trajectory without a COLMAP GUI."""

import argparse
from pathlib import Path

import numpy as np


def render(model_dir, output, align_trajectory_plane=False):
    import matplotlib
    import pycolmap

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reconstruction = pycolmap.Reconstruction(str(model_dir))
    points = list(reconstruction.points3D.values())
    xyz = np.stack([p.xyz for p in points])
    colors = np.stack([p.color for p in points]) / 255
    frames = sorted(reconstruction.frames)
    centers = []
    for frame_id in frames:
        pose = reconstruction.frames[frame_id].rig_from_world.matrix()
        centers.append(-pose[:, :3].T @ pose[:, 3])
    centers = np.stack(centers)
    if align_trajectory_plane:
        origin = centers.mean(axis=0)
        _, _, axes = np.linalg.svd(centers - origin, full_matrices=False)
        up = axes[2]
        camera_up = np.mean(
            [-reconstruction.frames[i].rig_from_world.matrix()[1, :3] for i in frames],
            axis=0,
        )
        if up @ camera_up < 0:
            up = -up
        basis = np.stack([axes[0], -up, np.cross(up, axes[0])])
        xyz = (xyz - origin) @ basis.T
        centers = (centers - origin) @ basis.T
    lo, hi = np.quantile(xyz, [0.005, 0.995], axis=0)
    keep = ((xyz >= lo) & (xyz <= hi)).all(-1)
    ids = np.flatnonzero(keep)
    if len(ids) > 100000:
        ids = np.random.default_rng(42).choice(ids, 100000, replace=False)
    xyz, colors = xyz[ids], colors[ids]
    fig = plt.figure(figsize=(16, 12), layout="constrained")
    for panel, (elev, azim) in enumerate(((20, -60), (65, -100))):
        ax = fig.add_subplot(2, 2, panel + 1, projection="3d")
        ax.scatter(
            xyz[:, 0],
            xyz[:, 2],
            -xyz[:, 1],
            c=colors,
            s=0.3,
            alpha=0.8,
            rasterized=True,
        )
        ax.plot(centers[:, 0], centers[:, 2], -centers[:, 1], c="red", lw=1)
        ax.view_init(elev=elev, azim=azim)
        ax.set(xlabel="world X", ylabel="world Z", zlabel="-world Y")
        ax.set_box_aspect(np.maximum(hi[[0, 2, 1]] - lo[[0, 2, 1]], 0.01))
    for panel, (a, b, title) in enumerate(
        ((0, 2, "Plan view"), (2, 1, "Vertical profile"))
    ):
        ax = fig.add_subplot(2, 2, panel + 3)
        ax.scatter(xyz[:, a], xyz[:, b], c=colors, s=0.5, alpha=0.6, rasterized=True)
        ax.plot(centers[:, a], centers[:, b], c="red", lw=1, label="capture trajectory")
        ax.scatter(centers[0, a], centers[0, b], c="lime", s=25, label="start")
        ax.set_aspect("equal", adjustable="box")
        ax.set(title=title, xlabel=f"world {'XYZ'[a]}", ylabel=f"world {'XYZ'[b]}")
        ax.legend(loc="best")
        if b == 1:
            ax.invert_yaxis()
    coordinate_note = (
        "trajectory plane aligned for display"
        if align_trajectory_plane
        else "original world coordinates"
    )
    fig.suptitle(
        f"{len(frames)} captures / {len(points):,} points — scene units, 0.5–99.5% bounds\n{coordinate_note}"
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--align_trajectory_plane", action="store_true")
    render(**vars(parser.parse_args()))
