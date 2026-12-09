import json
import numpy as np
from scipy.ndimage import gaussian_filter
from hifiem_render import contrast as ct
from hifiem_render.hifiem import TUNED_C, TUNED_C_REF_MAPPING

SMALL = {"smoothing": 31, "sigma": 200.0}  # LCE window small enough for synthetic test images


def section16(seed=0):
    rng = np.random.default_rng(seed)
    a = 34000 + gaussian_filter(rng.normal(0, 800, (200, 300)), 6) * 6 + rng.normal(0, 150, (200, 300))
    a = np.clip(a, 1, 65535).astype(np.uint16)
    a[:, :20] = 0
    return a


def test_valid_mask_16bit():
    a = section16()
    m = ct.valid_mask(a)
    assert not m[:, :20].any() and m[:, 20:].all()


def test_valid_mask_8bit_keeps_interior_zeros():
    a = np.full((50, 60), 100, np.uint8)
    a[:, :5] = 0          # border-connected: fill
    a[20:23, 30:33] = 0   # interior: clipped data
    m = ct.valid_mask(a)
    assert not m[:, :5].any() and m[20:23, 30:33].all()


def test_contrast_section_fill_and_range():
    a = section16()
    mp = {"gain": 3.0, "offset": -76000.0}
    params = dict(ct.default_params(dict(mp), "uint16"), **SMALL)
    out8 = ct.contrast_section(a, mp, params, bits=8)
    assert out8.dtype == np.uint8 and (out8[:, :20] == 0).all() and (out8[:, 20:] >= 1).all()
    out16 = ct.contrast_section(a, mp, params, bits=16, denoise=False)
    assert out16.dtype == np.uint16 and (out16[:, :20] == 0).all() and out16[:, 20:].max() > 255


def test_all_fill_section():
    out = ct.contrast_section(np.zeros((40, 40), np.uint16), {"gain": 1.0, "offset": 0.0}, {}, bits=8)
    assert out.dtype == np.uint8 and not out.any()


def test_prepare_then_finish_equals_contrast_section():
    a = section16(1)
    mp = {"gain": 3.0, "offset": -76000.0}
    params = dict(ct.default_params(dict(mp), "uint16"), **SMALL)
    prep = ct.prepare(a, mp, denoise=True)
    assert np.array_equal(ct.finish(prep, params, 8), ct.contrast_section(a, mp, params, 8, True))
    assert np.array_equal(ct.finish(prep, params, 8), ct.finish(prep, params, 8))  # finish does not modify prep


def test_unit_conversion_round_trip():
    inp = ct.to_input_units(TUNED_C, TUNED_C_REF_MAPPING)
    assert abs(inp["mean"] - 36294.0) < 1.0 and abs(inp["hp_sigma"] - 1008.27) < 0.1
    back = ct.from_input_units(inp["mean"], inp["hp_sigma"], TUNED_C_REF_MAPPING)
    assert abs(back["mean"] - 27500.0) < 1e-6 and abs(back["hp_sigma"] - 3000.0) < 1e-6


def test_default_params():
    mp = {"gain": 3.5, "offset": -90000.0}
    p16 = ct.default_params(mp, "uint16")
    assert abs(p16["input_units"]["mean"] - 36294.0) < 1.0
    p8 = ct.default_params(mp, "uint8")
    assert p8["mean"] == 27500.0 and p8["hp_sigma"] == 3000.0 and p8["smoothing"] == 501


def test_save_and_load_params(tmp_path):
    p = ct.save_params(str(tmp_path), "/render/p/ds", {"mean": 1.0, "hp_sigma": 2.0})
    assert p.endswith("hifiem/params_render__p__ds.json")
    assert ct.load_params(p) == {"mean": 1.0, "hp_sigma": 2.0}
    copies = [x.name for x in (tmp_path / "hifiem").iterdir()]
    assert len(copies) == 2 and any(c.startswith("params_render__p__ds.2") for c in copies)


def test_prepare_default_offsets_bit_identical():
    a = section16()
    mp = {"gain": 3.0, "offset": -76000.0}
    base = ct.prepare(a, mp)
    explicit = ct.prepare(a, mp, params=dict(ct.DENOISE_DEFAULTS))
    assert np.array_equal(base.x, explicit.x) and ct.DENOISE_DEFAULTS == {"denoise_offset_fine": -1.123, "denoise_offset_next": 4.394}
    assert ct.denoise_kwargs({}) == ct.DENOISE and ct.denoise_kwargs({}) is not ct.DENOISE
    assert ct.DENOISE["sigmoid_params"][0]["offset"] == -1.123  # module constant untouched


def test_larger_fine_offset_removes_less():
    a = section16()
    mp = {"gain": 3.0, "offset": -76000.0}
    raw = ct.prepare(a, mp, denoise=False).x
    d0 = np.abs(ct.prepare(a, mp).x - raw).mean()
    d1 = np.abs(ct.prepare(a, mp, params={"denoise_offset_fine": 6.0}).x - raw).mean()
    assert d1 < d0
    assert ct.DENOISE["sigmoid_params"][0]["offset"] == -1.123


def test_default_params_has_denoise_offsets():
    p = ct.default_params({"gain": 3.0, "offset": -76000.0}, "uint16")
    assert p["denoise_offset_fine"] == -1.123 and p["denoise_offset_next"] == 4.394
