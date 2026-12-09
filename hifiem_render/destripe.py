"""Per-tile hifiem stripe removal."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .hifiem import deband_v_3_00, DEBAND


def destripe_tile(arr, min_x, params=None):
    """Debands columns x >= min_x (render mask) in float32; columns x < min_x are returned unchanged."""
    out = arr.astype(np.float32)
    out[:, min_x:] = deband_v_3_00(out[:, min_x:], **(DEBAND if params is None else params))
    info = np.iinfo(arr.dtype)
    return np.clip(np.rint(out), info.min, info.max).astype(arr.dtype)


def stripe_score(img):
    """RMS of the column-mean profile minus its 51-px running mean (as in issue211_tune_contrast.py)."""
    p = img.astype(np.float64).mean(axis=0)
    return float(np.sqrt(np.mean((p - uniform_filter1d(p, 51, mode="reflect")) ** 2)))
