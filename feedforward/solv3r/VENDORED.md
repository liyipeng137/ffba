# SOLV3R vendored inference package

This package is copied without algorithm changes from the tested SOLV3R fork at
commit `be27d290dce2b51826b26d9a7c50b14e43108d22` (branch
`codex/shared-intrinsics-default`, source checkout `/workspace/solv3r`).
The upstream project is https://github.com/ubc-vision/solv3r.

Only the `solv3r/` runtime package and license files are included. Examples,
datasets, evaluation tools, demo and model weights are not vendored.
`LICENSE` covers the code; `LICENSES/NVIDIA-LICENSE.txt` documents the separately
distributed pretrained weights. The existing local checkpoint is configured
outside this package and is never committed to FFBA.

The fork's `cameras_from_prediction` uses equal-weight ray-fitting poses and
shared intrinsics recovered from the raw point maps. FFBA-specific adaptation
lives in `ffba/initialization/solv3r.py`; changes to image grids, diagnostics or
pipeline contracts belong there rather than in this vendored implementation.
