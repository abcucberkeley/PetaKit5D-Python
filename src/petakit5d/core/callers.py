"""The user's line in a warning."""

from __future__ import annotations

import os
import sys

__all__ = ["caller_level"]


def caller_level() -> int:
    """the stacklevel of a warning that names the first caller outside the petakit5d package
    (the user's line, also through the MATLAB-name layer and the command line)"""
    package = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "")
    frame = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    return level
