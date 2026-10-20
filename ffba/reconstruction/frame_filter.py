"""Remove unsupported registered views without changing retained geometry."""


def _registered_counts(reconstruction):
    return {
        "registered_images": int(reconstruction.num_reg_images()),
        "registered_frames": int(reconstruction.num_reg_frames()),
    }


def prune_zero_observation_frames(reconstruction):
    """Permanently remove registered single-image frames with no 3D support.

    An observation must have reciprocal links between an existing Point3D track
    and the image's Point2D. Unregistered images are left alone. Cameras and rigs
    are retained, as are all IDs, poses and observation indices of other views.

    Deregistration affects every image in a frame. Consequently a candidate in
    a frame with multiple data items is rejected *before any mutation*, rather
    than risking deletion of a supported rig member. Malformed observation links
    are likewise rejected instead of silently deleting referenced geometry.

    Removing the final registered frame is allowed; callers can report an empty
    result or stop before attempting another BA. The report is JSON serializable.
    """
    before = _registered_counts(reconstruction)
    registered_ids = set(map(int, reconstruction.reg_image_ids()))
    skipped_unregistered = len(reconstruction.images) - len(registered_ids)
    counts = dict.fromkeys(registered_ids, 0)
    for point_id, point in reconstruction.points3D.items():
        for element in point.track.elements:
            image_id = int(element.image_id)
            if image_id not in counts:
                continue
            image = reconstruction.images[image_id]
            point2d_index = int(element.point2D_idx)
            if (point2d_index >= len(image.points2D)
                    or int(image.points2D[point2d_index].point3D_id) != int(point_id)):
                raise ValueError(
                    f"Inconsistent 3D observation for image {image_id}, "
                    f"point {point_id}, index {point2d_index}"
                )
            counts[image_id] += 1

    # Complete all safety checks before touching even an unrelated trivial frame.
    dropped = []
    frame_members = {}
    for image_id, image in reconstruction.images.items():
        frame_members.setdefault(int(image.frame_id), set()).add(int(image_id))
    for image_id in sorted(registered_ids):
        if counts[image_id]:
            continue
        image = reconstruction.images[image_id]
        frame_id = int(image.frame_id)
        frame = reconstruction.frames[frame_id]
        if (frame_members[frame_id] != {image_id}
                or {int(data.id) for data in frame.image_ids} != {image_id}
                or frame.num_data_ids() != 1):
            raise ValueError(
                "Zero-observation frame pruning requires a single-image frame; "
                f"image {image_id} shares frame {frame_id} with other data"
            )
        if any(point.has_point3D() for point in image.points2D):
            raise ValueError(
                f"Image {image_id} has 3D references without reciprocal track links"
            )
        dropped.append({
            "image_id": image_id,
            "frame_id": frame_id,
            "name": image.name,
            "num_observations": 0,
        })

    for row in dropped:
        # pycolmap 4.1 has no delete_image/delete_frame methods. Deregister first
        # to update the registered-ID bookkeeping, then erase the public maps so
        # neither an unsupported pose nor its image/frame remains in the seed.
        reconstruction.deregister_frame(row["frame_id"])
        del reconstruction.images[row["image_id"]]
        del reconstruction.frames[row["frame_id"]]

    return {
        "before": before,
        "after": _registered_counts(reconstruction),
        "num_dropped": len(dropped),
        "num_dropped_images": len(dropped),
        "num_dropped_frames": len(dropped),
        "skipped_unregistered_images": skipped_unregistered,
        "dropped": dropped,
    }
