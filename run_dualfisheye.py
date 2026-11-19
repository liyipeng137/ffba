"""Reconstruct a synchronized dual-fisheye rig using configs/dualfisheye.yaml."""

from ffba.dualfisheye.config import parse_args
from ffba.runtime import configure_pi3x_cuda_allocator


def main():
    args = parse_args()
    # The rig pipeline imports torch, so configure its allocator first.
    args.pi3x_cuda_allocator = configure_pi3x_cuda_allocator(args)
    from ffba.dualfisheye.pipeline import run_pipeline

    run_pipeline(args)


if __name__ == "__main__":
    main()
