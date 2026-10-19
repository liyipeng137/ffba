"""Compatibility import; the implementation lives in ffba.initialization.geometry."""
import sys

import ffba.initialization.geometry as implementation

sys.modules[__name__] = implementation
