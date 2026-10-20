#!/usr/bin/env python3
"""Legacy CLI for explicit geometry projection and optional LingBot refinement."""
import argparse
import json
from pathlib import Path
import sys


def _frame_list(value):
    path = Path(value)
    text = path.read_text() if path.is_file() else value.replace(',', '\n')
    return [line.split('#', 1)[0].strip() for line in text.splitlines()
            if line.split('#', 1)[0].strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Project COLMAP-aligned geometry to camera-Z depths and refine with LingBot')
    parser.add_argument('--mesh', default='')
    parser.add_argument('--pcd', default='')
    parser.add_argument('--source', choices=['pcd', 'mesh'], default='pcd')
    parser.add_argument('--frames', default='', help='Frame-list file or comma-separated keys; absent means all frames')
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--refined_colmap', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--depth_min', type=float, default=.05)
    parser.add_argument('--depth_max', type=float, default=50.)
    parser.add_argument('--point_chunk_size', type=int, default=1_000_000)
    parser.add_argument('--splat_radius', type=int, default=0)
    parser.add_argument('--sparsify_stride', type=int, default=1)
    parser.add_argument('--mesh_max_normal_angle', type=float, default=0.)
    parser.add_argument('--raycast_threads', type=int, default=0)
    parser.add_argument('--min_valid_pixels', type=int, default=16)
    parser.add_argument('--skip_lingbot', action='store_true')
    parser.add_argument('--lingbot_model', default='robbyant/lingbot-depth-pretrain-vitl-14-v0.5')
    parser.add_argument('--lingbot_device', default='cuda')
    parser.add_argument('--no_lingbot_fp16', action='store_true')
    parser.add_argument('--disable_depth_mask', action='store_true')
    parser.add_argument('--lingbot_batch_size', type=int, default=1)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ffba.depth.projection import project_depths
    if args.frames:
        requested = _frame_list(args.frames)
    else:
        from ffba.depth.colmap import depth_key, read_colmap_model
        _, images, _ = read_colmap_model(args.refined_colmap)
        requested = [depth_key(row['name']) for _, row in sorted(images.items())]
    output = Path(args.output)
    projected = output / 'projected_depth'
    projection = project_depths(
        args.refined_colmap, args.image_dir, projected,
        mesh_path=args.mesh, pcd_path=args.pcd, frame_stems=requested,
        source=args.source, depth_min=args.depth_min, depth_max=args.depth_max,
        point_chunk_size=args.point_chunk_size, splat_radius=args.splat_radius,
        sparsify_stride=args.sparsify_stride, mesh_max_normal_angle=args.mesh_max_normal_angle,
        raycast_threads=args.raycast_threads, min_valid_pixels=args.min_valid_pixels)
    lingbot = {'status': 'skipped', 'reason': 'skip_lingbot'}
    if not args.skip_lingbot:
        from ffba.depth.lingbot import refine_projected_depths
        lingbot = refine_projected_depths(
            args.refined_colmap, args.image_dir, projected / 'depth_npy', output / 'lingbot_depth',
            frame_stems=requested, model_name=args.lingbot_model, device=args.lingbot_device,
            use_fp16=not args.no_lingbot_fp16, enable_depth_mask=not args.disable_depth_mask,
            batch_size=args.lingbot_batch_size)
    summary = {**projection, 'projection': projection, 'lingbot': lingbot}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'projection_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    main()
