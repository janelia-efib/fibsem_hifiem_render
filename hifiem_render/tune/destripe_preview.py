"""Step 59 previews: preview spot store and PNG rendering of whole-tile and spot images (pure, no Session)."""
import io
import os
import threading

import numpy as np
from PIL import Image

from . import destripe_core as core
from .server import display8

SPOT_SIZES = (512, 1024, 2048)   # preview spot sizes (px) the page offers
SPOT_SIZE = 2048                 # the default, also for spots saved before spots had a size
THUMB_MAX = 512                  # thumbnails (thumb=1) are block means at most this many px on a side
TILE_FACTOR = 8   # removed_tile downsampling (block mean)
P_ABS = 99.5
HIST_BINS = 65536


def png_bytes(img8):
    buf = io.BytesIO()
    Image.fromarray(img8).save(buf, format="PNG")
    return buf.getvalue()


def spot_window(shape, x, y, size=None):
    """Slices of a size x size window centred on tile pixel (x, y), moved inside the tile where it can."""
    size = size or SPOT_SIZE
    h, w = shape
    y0 = min(max(0, int(y) - size // 2), max(0, h - size))
    x0 = min(max(0, int(x) - size // 2), max(0, w - size))
    return np.s_[y0:y0 + size, x0:x0 + size]


def _spot(v):
    """(x, y, size) of a stored [x, y] or [x, y, size]; read SPOT_SIZE at call time."""
    return int(v[0]), int(v[1]), int(v[2]) if len(v) > 2 else SPOT_SIZE


class SpotStore:
    """One preview spot (x, y, size) per z in <root>/spots.json."""

    def __init__(self, root):
        self.path = os.path.join(root, "spots.json")
        self.lock = threading.Lock()

    def _read(self):
        return core.read_json(self.path) if os.path.exists(self.path) else {}

    def all(self):
        """{z: (x, y, size)} read once."""
        with self.lock:
            return {float(k): _spot(v) for k, v in self._read().items()}

    def get(self, z):
        with self.lock:
            v = self._read().get(f"{float(z):g}")
        return None if v is None else _spot(v)

    def set(self, z, x, y, size=None):
        with self.lock:
            d = self._read()
            d[f"{float(z):g}"] = [int(x), int(y), int(SPOT_SIZE if size is None else size)]
            core.write_json_atomic(self.path, d)


def _removed_chunks(raw, out, min_x, chunk):
    """(first column, R float64) for column chunks aligned to the downsampling factor, rows cut to a multiple of it;
    columns < min_x are zeroed."""
    f = TILE_FACTOR
    h, w = raw.shape[0] // f * f, raw.shape[1] // f * f
    chunk = max(f, chunk // f * f)
    for c0 in range(0, w, chunk):
        c1 = min(w, c0 + chunk)
        r = raw[:h, c0:c1].astype(np.float64) - out[:h, c0:c1]
        r[:, :max(0, min_x - c0)] = 0
        yield c0, r


def abs_percentile(raw, out, min_x, q, chunk=512):
    """q-th percentile of |raw - out| over x >= min_x at full resolution, from a 65536-bin histogram."""
    top = 0.0
    for c0, r in _removed_chunks(raw, out, min_x, chunk):
        top = max(top, float(np.abs(r[:, max(0, min_x - c0):]).max(initial=0.0)))
    top = max(top, 1e-9)
    hist = np.zeros(HIST_BINS)
    for c0, r in _removed_chunks(raw, out, min_x, chunk):
        hist += np.histogram(np.abs(r[:, max(0, min_x - c0):]), bins=HIST_BINS, range=(0, top))[0]
    k = int(np.searchsorted(np.cumsum(hist), q / 100.0 * hist.sum()))
    return (k + 1) * top / HIST_BINS


def removed_tile_png(raw, out, min_x, chunk=512):
    """Whole-tile removed image, 8x block mean, symmetric range +-p99.5(|R|); the region x < min_x is 0."""
    m = max(abs_percentile(raw, out, min_x, P_ABS, chunk), 1.0)
    f = TILE_FACTOR
    cols = [r.reshape(r.shape[0] // f, f, r.shape[1] // f, f).mean(axis=(1, 3))
            for _, r in _removed_chunks(raw, out, min_x, chunk)]
    return png_bytes(display8(np.concatenate(cols, axis=1), -m, m))


def raw8(raw, win, rng):
    return display8(np.asarray(raw[win]), *rng)


def removed8(raw, out, win):
    d = np.asarray(raw[win]).astype(np.float32) - np.asarray(out[win])
    m = max(float(np.percentile(np.abs(d), P_ABS)), 1.0)
    return display8(d, -m, m)


def raw_png(raw, win, rng):
    return png_bytes(raw8(raw, win, rng))


corrected_png = raw_png   # same rendering (the raw tile's display range) of a different array
corrected8 = raw8


def removed_png(raw, out, win):
    return png_bytes(removed8(raw, out, win))


def thumb8(a):
    """An 8-bit image block-mean downsampled by the smallest integer factor that brings it to <= THUMB_MAX px."""
    k = max(1, -(-max(a.shape) // THUMB_MAX))
    if k == 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    m = a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return np.floor(m + 0.5).astype(np.uint8)


def png_array(data):
    """The 8-bit array of PNG bytes (to build a thumbnail from a cached full-size PNG)."""
    return np.asarray(Image.open(io.BytesIO(data)))


# ---- Fourier spectra of the crop panes ----

FFT_P_LO, FFT_P_HI = 0.5, 99.95   # the shared display range of the spectra: percentiles of the raw spectrum


def norm01(a, lo, hi, centred=False):
    """float32 crop in display units: 0 = lo, 1 = hi (centred: 0 stays 0, so a difference spans the range width)."""
    return (np.asarray(a, np.float32) - (0.0 if centred else np.float32(lo))) / np.float32(max(hi - lo, 1e-6))


def spectrum(a):
    """log10(1 + |FFT|) of a 2-D float32 image after mean subtraction and a 2-D Hann window, zero frequency in the
    centre (fftshift). Vertical stripes put their energy on the centre row."""
    a = np.asarray(a, np.float32)
    if a.ndim != 2:
        raise ValueError("a spectrum needs a 2-D image")
    h, w = a.shape
    win = np.hanning(h).astype(np.float32)[:, None] * np.hanning(w).astype(np.float32)[None, :]
    f = np.fft.fftshift(np.abs(np.fft.fft2((a - a.mean()) * win)))
    return np.log10(1.0 + f).astype(np.float32)


def spectra(panes):
    """{"png": {<pane>_fft: PNG bytes}, "errors": {pane: message}, "range": (lo, hi)} for panes {raw, a, b,
    removed: normalised float32 crop or None}. One range for all: p0.5-p99.95 of the raw spectrum (a pane's own when
    the raw spectrum failed). A failing pane is reported in errors and leaves the others intact."""
    spec, errors = {}, {}
    for k in ("raw", "a", "b", "removed"):
        if panes.get(k) is None:
            continue
        try:
            spec[k] = spectrum(panes[k])
        except Exception as e:
            errors[k] = str(e) or type(e).__name__
    rng = None
    if "raw" in spec:
        try:
            lo, hi = np.percentile(spec["raw"], [FFT_P_LO, FFT_P_HI])
            rng = (float(lo), float(hi))
        except Exception as e:   # no shared range: each pane falls back to its own
            errors["raw"] = str(e) or type(e).__name__
    png = {}
    for k, s in spec.items():
        try:
            lo, hi = rng or tuple(float(v) for v in np.percentile(s, [FFT_P_LO, FFT_P_HI]))
            img8 = display8(s, lo, hi) if hi > lo else np.full(s.shape, 128, np.uint8)   # flat crop: flat grey
            png[f"{k}_fft"] = png_bytes(img8)
        except Exception as e:
            errors[k] = str(e) or type(e).__name__
    return {"png": png, "errors": errors, "range": rng}
