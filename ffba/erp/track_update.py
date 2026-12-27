"""Complete and merge verified tracks between spherical rig BA solves."""

from time import perf_counter

import pycolmap as pc


def load_graph(database):
    """Reuse the same verified correspondences across BA and triangulation rounds."""
    db = pc.Database.open(database)
    try:
        options = pc.DatabaseCacheOptions(
            min_num_matches=pc.IncrementalPipelineOptions().min_num_matches, load_all_images=True
        )
        return pc.DatabaseCache.create(db, options).correspondence_graph
    finally:
        db.close()


def deduplicate(model, point_ids=None):
    """Keep the most central observation of each panorama in a track."""
    before = model.compute_num_observations()
    images = dict(model.images.items())
    centers = {i: im.camera.params[1:3] for i, im in images.items()}
    for pid in list(model.points3D) if point_ids is None else point_ids:
        elements = model.points3D[pid].track.elements
        if len({images[e.image_id].frame_id for e in elements}) == len(elements):
            continue
        # Copy the indices before deletion mutates COLMAP's live TrackElement list.
        observations = {(e.image_id, e.point2D_idx) for e in elements}
        best = {}
        for image_id, idx in observations:
            image = images[image_id]
            d = image.point2D(idx).xy - centers[image_id]
            candidate = (float(d @ d), image_id, idx)
            if image.frame_id not in best or candidate < best[image.frame_id]:
                best[image.frame_id] = candidate
        if len(best) < 2:
            model.delete_point3D(pid)
            continue
        keep = {(i, idx) for _, i, idx in best.values()}
        for image_id, idx in sorted(observations - keep):
            model.delete_observation(image_id, idx)
    return before - model.compute_num_observations()


def prepare_tracks(model, graph):
    """Extend existing landmarks before BA. Only weak pairs can seed new points."""
    start = perf_counter()
    points_before = model.num_points3D()
    obs_before = model.compute_num_observations()
    options = pc.IncrementalTriangulatorOptions(
        min_angle=1.0, create_max_angle_error=3.0, ignore_two_view_tracks=True
    )
    manager = pc.ObservationManager(model, graph)
    tri = pc.IncrementalTriangulator(graph, model, manager)
    completed = tri.complete_all_tracks(options)
    merged = tri.merge_all_tracks(options)
    retriangulated = tri.retriangulate(options)
    modified = tri.get_modified_points3D()
    del tri, manager
    duplicates = deduplicate(model, modified)
    return dict(
        points_before=points_before,
        points_after=model.num_points3D(),
        observations_before=obs_before,
        observations_after=model.compute_num_observations(),
        completed=completed,
        merged=merged,
        retriangulated=retriangulated,
        duplicates=duplicates,
        seconds=perf_counter() - start,
    )


def update_tracks(model, graph):
    """Modify a previously deduplicated model in place and report the effective change."""
    start = perf_counter()
    before = model.compute_num_observations()
    options = pc.IncrementalTriangulatorOptions(min_angle=1.0)
    triangulator = pc.IncrementalTriangulator(graph, model)
    completed = triangulator.complete_all_tracks(options)
    merged = triangulator.merge_all_tracks(options)
    modified = triangulator.get_modified_points3D()
    del triangulator
    duplicates = deduplicate(model, modified)
    filtered = pc.ObservationManager(model).filter_all_points3D(4.0, options.min_angle)
    # Overlapping faces can repeatedly add the same ray. Do not count it as progress.
    fraction = (max(0, completed - duplicates) + merged + filtered) / max(1, before)
    return dict(
        completed=completed,
        merged=merged,
        duplicates=duplicates,
        filtered=filtered,
        changed_fraction=fraction,
        converged=fraction < 0.001,
        seconds=perf_counter() - start,
    )
