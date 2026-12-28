"""Depth-guided matching for six-face panorama rigs."""

import cv2
import numpy as np


def _project_samples(centers, views, K, depths, masks, edges, faces):
    """Project a horizontal 8x8 grid. Return useful overlap and its cells on both faces."""
    height, width = depths.shape[1:]
    scale = np.array([width, height]) / (2 * K[:2, 2])
    f = (K.diagonal()[:2] * scale).astype(np.float32)
    c = (K[:2, 2] * scale).astype(np.float32)
    axis = (np.arange(8, dtype=np.float32) + 0.5) / 8
    uv = np.stack(np.meshgrid(axis * width, axis * height), axis=-1).reshape(-1, 2)
    rays = np.column_stack(((uv - c) / f, np.ones(len(uv), np.float32)))
    x, y = uv.astype(int).T
    horizontal = np.flatnonzero(np.arange(len(views)) % faces < 4)
    z = depths[:, y, x]
    valid = np.isfinite(z) & (z > 0) & masks[horizontal[:, None], y, x]
    vectors = (rays @ views[horizontal]) * np.where(valid, z, 0)[..., None]
    result = {}
    for start in range(0, len(edges), 512):
        batch = edges[start : start + 512]
        src, dst = np.asarray(batch).T
        si = src // faces * 4 + src % faces
        a = vectors[si]
        offset = centers[src // faces] - centers[dst // faces]
        b = a + offset[:, None]
        target = b @ views[dst].transpose(0, 2, 1)
        tz = target[..., 2]
        mapped = target[..., :2] / np.maximum(tz[..., None], 1e-7) * f + c
        u, v = np.floor(mapped).astype(np.int64).transpose(2, 0, 1)
        visible = valid[si] & (tz > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
        u = u.clip(0, width - 1)
        v = v.clip(0, height - 1)
        visible &= masks[dst[:, None], v, u]
        # Vertical views have no predicted depth. There we can only test
        # forward visibility. All horizontal-to-horizontal batches have Z.
        if dst[0] % faces < 4:
            di = dst // faces * 4 + dst % faces
            ratio = depths[di[:, None], v, u] / np.maximum(tz, 1e-7)
            # Lift in the target and return to the source in the original grid.
            ratio = np.where(visible & (np.abs(ratio - 1) < 0.15), ratio, 0)
            back = (a + (ratio - 1)[..., None] * b) @ views[src].transpose(0, 2, 1)
            pixel = back[..., :2] / np.maximum(back[..., 2:], 1e-7) * f + c
            error = pixel - uv
            # Compare both axes in horizontal depth-pixel units after rounding the Z size.
            error[..., 1] *= scale[0] / scale[1]
            overlap = (
                (ratio > 0) & (back[..., 2] > 0) & (np.linalg.norm(error, axis=-1) < 0.02 * width)
            )
        else:
            overlap = visible
        # sin(angle) measures how useful this particular baseline is for depth.
        parallax = np.linalg.norm(np.cross(a, b), axis=-1)
        lengths = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        gain = np.minimum(1, parallax / np.maximum(lengths * 0.12, 1e-8))
        score = 0.12 * visible.mean(1) + 0.38 * overlap.mean(1) + 0.5 * (gain * overlap).mean(1)
        target_cells = np.zeros_like(overlap)
        row, col = np.nonzero(overlap)
        cells = (v * 8 // height) * 8 + u * 8 // width
        target_cells[row, cells[row, col]] = True
        for k, edge in enumerate(batch):
            result[edge] = (float(score[k]), overlap[k], target_cells[k])
    return result


def select_sift_pairs(
    poses,
    rotations,
    K,
    depths,
    valid_masks,
    *,
    temporal_window=2,
    pose_neighbors=5,
):
    """Rank rig pairs first, then match a few complementary faces of each one."""
    n, faces = len(poses), len(rotations)
    centers = -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3]).astype(np.float32)
    views = (rotations[None] @ poses[:, None, :3, :3]).reshape(-1, 3, 3).astype(np.float32)
    active = valid_masks.any(axis=(1, 2))
    candidates = [(a, b) for a in range(n) for b in range(a + 1, n)]
    horizontal = [
        (a * faces + i, b * faces + j) for a, b in candidates for i in range(4) for j in range(4)
    ]
    directed = _project_samples(
        centers, views, K, depths, valid_masks, horizontal + [(j, i) for i, j in horizontal], faces
    )
    scores, grids = {}, {}
    by_rig = {p: [] for p in candidates}
    for edge in horizontal:
        i, j = edge
        if not active[i] or not active[j]:
            continue
        forward, left, _ = directed[i, j]
        reverse, right, _ = directed[j, i]
        scores[edge] = (forward + reverse) / 2
        grids[edge] = (left, right)
        by_rig[i // faces, j // faces].append(edge)
    del directed
    neighbors = [[] for _ in range(n)]
    temporal = set()
    for (a, b), options in by_rig.items():
        options.sort(key=scores.get, reverse=True)
        if b - a <= temporal_window:
            temporal.add((a, b))
        elif options and scores[options[0]] >= 0.08:
            # Avoid letting near-duplicates of a single face dominate the graph.
            quality = sum(scores[e] for e in options[:3])
            neighbors[a].append((quality, b))
            neighbors[b].append((quality, a))
    selected = set()
    for i, row in enumerate(neighbors):
        chosen = []
        row.sort(reverse=True)
        for _, j in row:
            if abs(j - i) > max(temporal_window, n // 6):
                chosen.append(j)
                break
        for _, j in row:
            if len(chosen) >= pose_neighbors:
                break
            if all(abs(j - k) > temporal_window for k in chosen):
                chosen.append(j)
        selected.update(tuple(sorted((i, j))) for j in chosen)
    selected.update(temporal)
    pairs = set()
    for p in sorted(selected):
        a, b = p
        options = by_rig[p]
        if p in temporal:
            # Keep an adjacent-time fallback even if the feed-forward pose is off.
            for i in range(a * faces, a * faces + 4):
                choices = [e for e in options if e[0] == i]
                if choices:
                    best = choices[0]
                    if scores[best] < 0.06:
                        best = max(choices, key=lambda e: views[i, 2] @ views[e[1], 2])
                    pairs.add(best)
        for e in options[: 6 if p in temporal else 4]:
            if scores[e] >= 0.1:
                pairs.add(e)
    mixed = [
        (i * faces + k, j * faces + s)
        for a, b in sorted(selected)
        for i, j in ((a, b), (b, a))
        for k in range(4)
        for s in (4, 5)
    ]
    vertical = _project_samples(centers, views, K, depths, valid_masks, mixed, faces)
    side_pairs = {p: [] for p in selected}
    for (i, j), (score, left, right) in vertical.items():
        if score < 0.06:
            continue
        edge = tuple(sorted((i, j)))
        scores[edge] = score
        grids[edge] = (left, right) if i < j else (right, left)
        side_pairs[edge[0] // faces, edge[1] // faces].append(edge)
    polar_grids = {
        idx: cv2.resize(
            valid_masks[idx].astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA
        ).ravel()
        > 0.5
        for idx in range(len(views))
        if idx % faces >= 4
    }
    for (a, b), options in side_pairs.items():
        best = sorted(options, key=scores.get, reverse=True)[:2]
        pairs.update(best)
        # The poles have no depth. Only propose same-pole matches on
        # nearby captures. The matcher must verify them independently.
        if (a, b) in temporal:
            for k in (4, 5):
                i, j = a * faces + k, b * faces + k
                if active[i] and active[j]:
                    pairs.add((i, j))
                    scores[i, j] = 0.24
                    grids[i, j] = (polar_grids[i], polar_grids[j])
    # Keep untried horizontal overlaps for targeted rescue, not all N² edges.
    pool = {e for p in selected for e in by_rig[p][:6]} | pairs
    summary = dict(
        candidate_rig_pairs=len(candidates),
        selected_rig_pairs=len(selected),
        temporal_rig_pairs=len(temporal),
        sift_face_pairs=len(pairs),
        sift_polar_pairs=sum(i % faces >= 4 or j % faces >= 4 for i, j in pairs),
    )
    return sorted(pairs), dict(
        n=n,
        faces=faces,
        size=2 * K[:2, 2],
        scores={e: scores[e] for e in sorted(pool)},
        grids={e: grids[e] for e in pool},
        summary=summary,
    )


def _coverage(points, ids, overlap, size):
    # Only the part of this face that both cameras can see is in the denominator.
    xy = points[np.unique(ids), :2]
    x, y = np.floor(xy * (8 / size)).astype(int).clip(0, 7).T
    counts = np.bincount(8 * y + x, minlength=64)
    return float(np.count_nonzero(overlap & (counts >= 2)) / max(1, overlap.sum()))


def _pose_support(reconstruction, landmarks):
    """Weakest local pose direction with landmarks held fixed (not a BA covariance)."""
    # Unit-ray Jacobians: Jrot = -[u]x, Jtrans = (I-uu') / range.
    # Use a median-range translation unit so scene scale cannot set the ranking.
    xyz = {i: p.xyz for i, p in reconstruction.points3D.items()}
    minima = []
    for i, ids in enumerate(landmarks, 1):
        if not ids:
            minima.append(0.0)
            continue
        center = reconstruction.frames[i].rig_from_world.inverse().translation
        v = np.stack([xyz[k] for k in ids]) - center
        distance = np.maximum(np.linalg.norm(v, axis=1), 1e-8)
        direction = v / distance[:, None]
        relative = np.minimum(np.median(distance) / distance, 4)
        projection = np.eye(3) - direction[:, :, None] * direction[:, None, :]
        x, y, z = relative @ direction
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        information = np.block(
            [[projection.sum(0), cross], [cross.T, np.einsum("i,ijk->jk", relative**2, projection)]]
        )
        minima.append(float(max(0, np.linalg.eigvalsh(information)[0])))
    return np.array(minima)


def rig_support(reconstruction):
    from scipy.sparse.csgraph import connected_components

    n = reconstruction.num_frames()
    # Multiple overlapping faces can see one landmark at one timestamp.
    landmarks = [set() for _ in range(n)]
    for image in reconstruction.images.values():
        landmarks[image.frame_id - 1].update(
            point.point3D_id for point in image.get_observation_points2D()
        )
    shared = np.zeros((n, n), dtype=int)
    for a in range(n):
        for b in range(a):
            shared[a, b] = shared[b, a] = len(landmarks[a] & landmarks[b])
    graph = shared >= 12
    components, labels = connected_components(graph, directed=False)
    counts = np.array([len(points) for points in landmarks])
    strength = _pose_support(reconstruction, landmarks)
    weak = (counts < 128) | (graph.sum(1) < 2) | (strength < np.median(strength) * 0.35)
    return (
        graph,
        labels,
        weak,
        {
            "rig_components": int(components),
            "pose_support_per_rig": strength.tolist(),
            "sift_landmarks_per_rig": counts.tolist(),
            "supported_neighbors_per_rig": graph.sum(1).tolist(),
            "weak_rigs": np.flatnonzero(weak).tolist(),
        },
    )


def select_rescue_pairs(context, pairs, keypoints, inliers, support, *, max_pairs):
    """Spend the learned budget on missing constraints, with two targets per query.

    LoMa has its own keypoints. An isolated LoMa pair cannot produce a three-view
    track even if SIFT already connects both endpoints to many other cameras.
    """
    n, size = context["n"], context["size"]
    scores, grids = context["scores"], context["grids"]
    faces = context["faces"]
    graph, labels, weak, report = support
    report.update(context["summary"])
    if not max_pairs:
        report.update(rescue_groups=[], rescue_face_pairs=0, rescue_images=0)
        return [], report
    sift = {}
    for i, j in pairs:
        matches = inliers.get((i, j))
        if matches is None or len(matches) == 0:
            sift[i, j] = (0, 0.0)
            continue
        left, right = grids[i, j]
        coverage = min(
            _coverage(keypoints[i], matches[:, 0], left, size),
            _coverage(keypoints[j], matches[:, 1], right, size),
        )
        sift[i, j] = (len(matches), coverage)

    # A short overlap can be well covered with fewer than 128 inliers.
    by_face = [[] for _ in keypoints]
    ranked = []
    strength = np.array(report["pose_support_per_rig"])
    # A low score gives modest preference to intervals with poor geometric support.
    relative = np.clip(np.median(strength) / np.maximum(strength, 1), 0.5, 2)
    sufficient = 0
    for (i, j), quality in scores.items():
        a, b = i // faces, j // faces
        left, right = grids[i, j]
        area = min(left.sum(), right.sum())
        if area < 4 or quality < 0.08:
            continue
        by_face[i].append((j, left, quality))
        by_face[j].append((i, right, quality))
        count, coverage = sift.get((i, j), (0, 0.0))
        enough = count >= max(32, 2 * area) and coverage >= 0.2
        sufficient += int(enough)
        if labels[a] != labels[b]:
            reason, priority = "bridge", 3
        elif weak[a] or weak[b]:
            reason, priority = "weak_rig", 2
        elif b - a > n // 6 and not graph[a, b] and not enough:
            reason, priority = "revisit", 1
        elif (i, j) in sift and (not enough or coverage < 0.5):
            reason, priority = "coverage", 0
        else:
            continue
        utility = quality * (1 - coverage) * np.sqrt(max(relative[a], relative[b]))
        if i % faces >= 4 or j % faces >= 4:
            # Avoid spending learned matches on a blank sky or nadir.
            if min(len(keypoints[i]), len(keypoints[j])) < 48:
                continue
            utility *= 0.65
        ranked.append((priority, utility, i, j, reason))

    # Spread the first groups across deficient captures before spending a
    # second group on one of their other faces.
    groups, selected, covered = [], set(), set()
    ranked.sort(reverse=True)
    for repeat in (False, True):
        for _, _, i, j, reason in ranked:
            if len(selected) + 2 > max_pairs:
                break
            if (i, j) in selected or (
                not repeat and i // faces in covered and j // faces in covered
            ):
                continue
            # Find a third timestamp covering the same part of one endpoint.
            best_score, companion = 0.0, None
            for anchor, overlap in zip((i, j), grids[i, j], strict=True):
                for target, mask, quality in by_face[anchor]:
                    if target // faces in (i // faces, j // faces):
                        continue
                    edge = tuple(sorted((anchor, target)))
                    if edge in selected:
                        continue
                    common = np.count_nonzero(mask & overlap)
                    if common >= 3 and common * quality > best_score:
                        best_score = common * quality
                        companion = edge
            if companion is None:
                continue
            selected.update(((i, j), companion))
            covered.update(k // faces for k in (i, j, *companion))
            count, coverage = sift.get((i, j), (None, None))
            groups.append(
                {
                    "reason": reason,
                    "pair": [i, j],
                    "companion": list(companion),
                    "sift_inliers": count,
                    "static_overlap_coverage": coverage,
                }
            )

    report.update(
        sift_sufficient_pairs=sufficient,
        rescue_groups=groups,
        rescue_face_pairs=len(selected),
        rescue_images=len({i for pair in selected for i in pair}),
    )
    return sorted(selected), report
