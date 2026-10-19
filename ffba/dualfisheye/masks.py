"""Compatibility import for the shared perspective person-mask backend."""

import sys

from ffba import masks as implementation

sys.modules[__name__] = implementation
