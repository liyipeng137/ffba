"""Run depth processing on a completed pinhole reconstruction."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("postprocess", "global"),
                        help="Correct exported depth (postprocess) or generate Pi3X depth from BA cameras (global)")
    workflow = parser.parse_args(argv[:1]).workflow
    if workflow == "postprocess":
        from ffba.depth.pipeline import main as run
    else:
        from ffba.depth.generation.pipeline import main as run
    return run(argv[1:], prog=f"{parser.prog} {workflow}")


if __name__ == "__main__":
    main()
