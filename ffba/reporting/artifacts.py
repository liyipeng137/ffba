"""Shared image and JSON artifact writers used by pipeline reporting."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def _save_one_work_image(item):
    idx, image, images_dir = item
    name = f"frame_{idx:06d}.png"
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(images_dir / name)
    return name


def _save_work_images(images, output_dir, num_workers=16):
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    images_cpu = images.detach().cpu().float().clamp(0, 1)

    num_workers = int(num_workers)
    if num_workers <= 0:
        raise ValueError("num_workers must be >= 1")
    if int(images_cpu.shape[0]) == 0:
        raise ValueError("Cannot save work images from an empty tensor")
    worker_count = min(num_workers, int(images_cpu.shape[0]))

    work_items = [(idx, image, images_dir) for idx, image in enumerate(images_cpu)]
    if worker_count == 1:
        image_names = [_save_one_work_image(item) for item in work_items]
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            image_names = list(executor.map(_save_one_work_image, work_items))

    print(
        "[PIPELINE-REFINE] Saved work images: "
        f"images={len(image_names)}, workers={worker_count}, images_dir={images_dir}"
    )
    return images_dir, image_names


def _write_json(path, payload):
    with open(path, "w") as f:
        # default=str keeps the stats dump from crashing after expensive compute
        # if a value (e.g. a Path or numpy scalar) is not JSON-serializable.
        json.dump(payload, f, indent=2, default=str)


