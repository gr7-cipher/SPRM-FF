"""Loading of TIFF image sequences."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import numpy as np
from PIL import Image


def frame_number(path: Path) -> int:
    """Last integer in the file name, so that frame 10 sorts after frame 9."""
    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"no frame number in file name: {path.name}")
    return int(numbers[-1])


def list_frames(folder: str | Path, pattern: str = "*.tif*") -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"data folder not found: {folder}")
    files = [
        p for p in folder.iterdir()
        if p.is_file() and fnmatch.fnmatch(p.name.lower(), pattern.lower())
    ]
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {folder}")
    return sorted(files, key=lambda p: (frame_number(p), p.name))


def load_sequence(
    folder: str | Path, pattern: str = "*.tif*", max_frames: int | None = None
) -> np.ndarray:
    """Return the sequence as an array of shape (frames, height, width).

    An unreadable or odd-sized frame is an error: skipping it would shift every
    later binding time. Integer data that fits is kept as uint16 to save memory.
    """
    files = list_frames(folder, pattern)[:max_frames]
    stack: np.ndarray | None = None
    for i, path in enumerate(files):
        with Image.open(path) as image:
            frame = np.asarray(image)
        if frame.ndim != 2:
            raise ValueError(f"{path.name} is not a single-channel image")
        is_uint16 = (
            np.issubdtype(frame.dtype, np.integer) and frame.min() >= 0 and frame.max() <= 65535
        )
        if stack is None:
            dtype = np.uint16 if is_uint16 else np.float32
            stack = np.empty((len(files), *frame.shape), dtype=dtype)
        if frame.shape != stack.shape[1:]:
            raise ValueError(f"{path.name} has shape {frame.shape}, expected {stack.shape[1:]}")
        if stack.dtype == np.uint16 and not is_uint16:
            raise ValueError(f"{path.name} does not fit the uint16 range of the earlier frames")
        stack[i] = frame
    return stack
