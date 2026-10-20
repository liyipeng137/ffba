"""Entry point for the FFBA pipeline. Algorithm settings live in config.yaml."""

from ffba.config import parse_args
from ffba.runtime import configure_pi3x_cuda_allocator


def main():
    args = parse_args()
    # Importing a GPU pipeline can initialize the CUDA allocator. Apply the
    # Pi3X default first, including before the earlier DINO retrieval stage.
    args.pi3x_cuda_allocator = configure_pi3x_cuda_allocator(args)
    if args.input_format == "dualfisheye":
        from ffba.dualfisheye.pipeline import run_pipeline
    else:
        from ffba.pipeline import run_pipeline

    run_pipeline(args)


if __name__ == "__main__":
    main()
