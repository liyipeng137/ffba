"""runtime for the formal SIFT + prior + BAE pipeline."""

import contextlib
import os
import sys
from pathlib import Path


def configure_pi3x_cuda_allocator(args):
    """Set the Pi3X pipeline's process-wide default before importing torch.

    DINO uses CUDA before Pi3X is loaded. Setting this in ``load_model`` is
    therefore too late for the allocator. Explicit caller settings, including
    an empty value, take precedence; no allocator is reconfigured at runtime.
    """
    if (not args.device.startswith("cuda") or args.prior_transforms_json
            or getattr(args, "feedforward_model", "pi3x") != "pi3x"):
        return None
    # Use the CUDA name supported by our PyTorch 2.8 environment. Honour the
    # general alias too, for callers using newer PyTorch versions.
    name = "PYTORCH_CUDA_ALLOC_CONF"
    alias = "PYTORCH_ALLOC_CONF"
    source = "environment"
    inherited_from = None
    if name not in os.environ and alias in os.environ:
        # PyTorch 2.8 does not read the newer general name itself. Mirror the
        # caller's complete value, never concatenate allocator option strings.
        os.environ[name] = os.environ[alias]
        inherited_from = alias
    elif name not in os.environ:
        os.environ[name] = "max_split_size_mb:1024"
        source = "default"
    report = {"env_var": name, "value": os.environ[name],
              "source": source, "scope": "process",
              "environment": {key: os.environ[key] for key in (name, alias) if key in os.environ}}
    if inherited_from:
        report["inherited_from"] = inherited_from
    print(f"[PI3X-RUNTIME] {name}={report['value']!r} ({source}, process-wide)", flush=True)
    return report


def _lazy_import_pycolmap():
    try:
        import pycolmap  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pycolmap is required. Run this script in the Gluemap environment."
        ) from exc
    return pycolmap


def _ensure_gluemap_imports():
    repo_root = Path(__file__).resolve().parents[1] / "third_party" / "gluemap"
    if not (repo_root / "gluemap").is_dir():
        raise FileNotFoundError(f"GlueMap directory not found: {repo_root}")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import thirdparty.path_to_thirdparty  # noqa: F401, PLC0415


def debug(args, message):
    if args.debug_print:
        print(f"[MERG3R-REFINE] {message}", flush=True)


@contextlib.contextmanager
def suppress_native_stdio(enabled=True):
    if not enabled:
        yield
        return
    saved_fds = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_fds[0], 1)
        os.dup2(saved_fds[1], 2)
        os.close(devnull)
        os.close(saved_fds[0])
        os.close(saved_fds[1])
