"""PNG tiles: read, check the hifiem tag, write tagged atomically."""
import os
import numpy as np
from PIL import Image, PngImagePlugin

Image.MAX_IMAGE_PIXELS = None
TAG = "hifiem_destripe"


def read_png(path):
    with Image.open(path) as im:
        im.load()
        arr = np.asarray(im)
        text = dict(getattr(im, "text", {}))
    if arr.dtype == np.int32:  # older Pillow opens 16-bit grayscale as mode "I"
        arr = arr.astype(np.uint16)
    return arr, text


def read_tag(path):
    """The hifiem tag value of a PNG, or None when it was never destriped."""
    with Image.open(path) as im:
        return dict(getattr(im, "text", {})).get(TAG)


def is_tagged(path, version):
    return read_tag(path) == version


def write_png_tagged(path, arr, version):
    info = PngImagePlugin.PngInfo()
    info.add_text(TAG, version)
    tmp = f"{path}.hifiem_tmp"
    Image.fromarray(arr).save(tmp, format="PNG", pnginfo=info)
    os.replace(tmp, path)
