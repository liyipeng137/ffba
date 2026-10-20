#!/usr/bin/env python3
"""Select reliable corrected depths for a coarse guidance mesh; no model inference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.depth.admission import main

if __name__ == '__main__':
    main()
