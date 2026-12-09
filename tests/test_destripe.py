import numpy as np
from scipy.ndimage import gaussian_filter
from hifiem_render.destripe import destripe_tile, stripe_score


def striped(dtype, base, amp, n=1024, seed=0):
    rng = np.random.default_rng(seed)
    img = base + gaussian_filter(rng.normal(0, amp, (n, n)), 20) * 20 + rng.normal(0, amp / 4, (n, n))
    cols = rng.choice(np.arange(150, n), 60, replace=False)
    img[:, cols] += amp * 2  # full-height column offsets = vertical stripes
    return np.clip(img, 1, np.iinfo(dtype).max).astype(dtype)


def test_destripe_16bit_reduces_stripes_and_keeps_masked_columns():
    a = striped(np.uint16, 32000.0, 200.0)
    out = destripe_tile(a, min_x=100)
    assert out.dtype == np.uint16 and out.shape == a.shape
    assert np.array_equal(out[:, :100], a[:, :100])
    assert stripe_score(out[:, 100:]) < stripe_score(a[:, 100:])


def test_destripe_8bit_dtype():
    a = striped(np.uint8, 128.0, 8.0, n=512)
    out = destripe_tile(a, min_x=0)
    assert out.dtype == np.uint8 and out.shape == a.shape


def test_stripe_score_flat_is_zero():
    assert stripe_score(np.full((64, 256), 7, np.uint16)) == 0.0
