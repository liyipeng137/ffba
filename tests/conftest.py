import ast
import logging
import os
from pathlib import Path

import pytest


@pytest.fixture
def merge_databases():
    """Use the vendored SQLite merger in CPU tests without loading the GPU tracker."""
    import numpy as np

    pycolmap = pytest.importorskip("pycolmap")
    path = Path(__file__).resolve().parents[1] / "third_party/gluemap/gluemap/utils/colmap.py"
    functions = {"_remap_matches_to_output_pair", "merge_colmap_databases"}
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
    namespace = {"np": np, "pycolmap": pycolmap, "os": os,
                 "logger": logging.getLogger(__name__)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["merge_colmap_databases"]
