#!/usr/bin/env python3
"""Legacy CLI for trusted camera-Z fusion in ffba.depth.fusion."""
import argparse
import json
from pathlib import Path
import sys


def _frame_list(value):
    if not value:
        return []
    path = Path(value)
    text = path.read_text() if path.is_file() else value.replace(',', '\n')
    return [line.split('#', 1)[0].strip() for line in text.splitlines()
            if line.split('#', 1)[0].strip()]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description='TSDF fusion from COLMAP (.txt or .bin) and camera-Z depths')
    parser.add_argument('--colmap', required=True)
    parser.add_argument('--depth', required=True, help='Directory containing depth_npy and/or depth_u16')
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', default='mesh.ply')
    parser.add_argument('--pcd_output', default='')
    parser.add_argument('--sampled_pcd_output', default='')
    parser.add_argument('--num_points', type=int, default=200_000)
    parser.add_argument('--voxel_size', '--voxel_length', dest='voxel_length', type=float,
                        default=0.01, help='Voxel length in scene units (default 0.01)')
    parser.add_argument('--sdf_trunc', type=float, default=0.03,
                        help='Signed distance truncation in scene units (default 0.03)')
    parser.add_argument('--depth_scale', type=float, default=1000., help='PNG divisor; NPY values stay unchanged')
    parser.add_argument('--depth_min', type=float, default=.1)
    parser.add_argument('--depth_max', type=float, default=20.)
    parser.add_argument('--max_frames', type=int, default=0)
    # The singular spelling already worked as an argparse abbreviation. Make
    # it explicit so both spellings are discoverable and recorded consistently.
    parser.add_argument('--exclude_frames', '--exclude_frame', dest='exclude_frames',
                        default='', help='Frame-list file or comma-separated relative keys')
    parser.add_argument('--min_valid_pixels', type=int, default=1000)
    args = parser.parse_args(argv)
    excluded_frames = _frame_list(args.exclude_frames)
    exclude_file = Path(args.exclude_frames) if args.exclude_frames else None
    if exclude_file is not None and exclude_file.is_file():
        exclude_source = {'kind': 'file', 'path': str(exclude_file.resolve())}
    else:
        exclude_source = {'kind': 'inline' if args.exclude_frames else 'none'}
    invocation = {
        'argv': argv,
        'cwd': str(Path.cwd().resolve()),
        'script': str(Path(__file__).resolve()),
        'exclude_frames_argument': args.exclude_frames,
        'exclude_frames_source': exclude_source,
        'exclude_frames_parsed_keys': excluded_frames,
        'refined': str(Path(args.colmap).resolve()),
        'depth': str(Path(args.depth).resolve()),
        'image': str(Path(args.image).resolve()),
    }
    source_label = exclude_source.get('path', exclude_source['kind'])
    print(f'[TSDF] Exclusion source={source_label!r}, parsed_keys={len(excluded_frames)}', flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ffba.depth.fusion import fuse_depths
    summary = fuse_depths(
        args.colmap, args.depth, args.image, args.output,
        excluded_frames=excluded_frames, voxel_length=args.voxel_length,
        sdf_trunc=args.sdf_trunc, depth_min=args.depth_min, depth_max=args.depth_max,
        depth_scale=args.depth_scale, max_frames=args.max_frames,
        min_valid_pixels=args.min_valid_pixels, pcd_output=args.pcd_output,
        sampled_pcd_output=args.sampled_pcd_output, num_points=args.num_points,
        keep_largest_three=True)
    summary['cli_invocation'] = invocation
    summary_path = Path(args.output).with_suffix('.fusion.json')
    temporary = summary_path.with_suffix(summary_path.suffix + '.tmp')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    temporary.replace(summary_path)
    print(f"[TSDF] Fusion complete: integrated={summary['num_integrated']}, excluded={summary['num_excluded']}", flush=True)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    main()
