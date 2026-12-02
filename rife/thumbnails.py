"""Reuse RGB thumbnails across the pixel and RIFE stages of one solve."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from PIL import Image

_active = ContextVar("rife_thumbnails", default=None)
# Each uint8 thumbnail is 30 KiB. Longer inputs stream after this limit.
_MAX_FRAMES = 256


@contextmanager
def thumbnail_cache():
    token = _active.set({})
    try:
        yield
    finally:
        _active.reset(token)


def _resize(rgb):
    return np.array(rgb.resize((128, 80), Image.Resampling.BOX))


def remember(path, rgb):
    cache = _active.get()
    if cache is not None and len(cache) < _MAX_FRAMES and path not in cache:
        cache[path] = _resize(rgb)


def pixels(path):
    cache = _active.get()
    if cache is not None and path in cache:
        return cache[path]
    with Image.open(path) as image:
        return _resize(image.convert("RGB"))
