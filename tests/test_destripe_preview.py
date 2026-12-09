import io
import os

import numpy as np
import pytest
from PIL import Image

from hifiem_render.tune import destripe_preview as pv

H, W, MIN_X = 256, 512, 20


def png_img(b):
    return Image.open(io.BytesIO(b))


def tile(seed=1):
    rng = np.random.default_rng(seed)
    raw = 30000 + rng.normal(0, 100, (H, W))
    out = raw - rng.normal(0, 30, (1, W)) - rng.normal(0, 10, (H, W))
    return raw, out


def test_spot_window_centres_and_clamps():
    assert pv.spot_window((1000, 2000), 1000, 500, 512) == (np.s_[244:756, 744:1256])
    assert pv.spot_window((1000, 2000), 10, 5, 512) == np.s_[0:512, 0:512]
    assert pv.spot_window((1000, 2000), 1999, 999, 512) == np.s_[488:1000, 1488:2000]
    assert pv.spot_window((H, W), 100, 100, 512) == np.s_[0:512, 0:512]   # tile smaller than the crop


def test_spot_window_size_is_read_at_call_time(monkeypatch):
    monkeypatch.setattr(pv, "SPOT_SIZE", 64)
    assert pv.spot_window((H, W), 100, 100) == np.s_[68:132, 68:132]


def test_spot_store_all_reads_once(tmp_path):
    s = pv.SpotStore(str(tmp_path))
    assert s.all() == {}
    s.set(5.0, 1, 2)
    s.set(6.0, 3, 4, 512)
    assert s.all() == {5.0: (1, 2, 2048), 6.0: (3, 4, 512)}


def test_spot_store_persists_atomically(tmp_path):
    s = pv.SpotStore(str(tmp_path))
    assert s.get(5.0) is None
    s.set(5.0, 100, 200)
    assert s.get(5.0) == (100, 200, 2048)
    assert pv.SpotStore(str(tmp_path)).get(5.0) == (100, 200, 2048)
    assert os.path.exists(tmp_path / "spots.json")
    s.set(5.0, 1, 2, 1024)
    assert pv.SpotStore(str(tmp_path)).get(5.0) == (1, 2, 1024) and s.get(6.0) is None
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".tmp_")]


def test_removed_tile_png_downsampled_symmetric_zero_left_of_min_x():
    raw, out = tile()
    img = png_img(pv.removed_tile_png(raw, out, MIN_X, chunk=64))
    assert img.mode == "L" and img.size == (W // 8, H // 8)
    a = np.asarray(img)
    assert (a[:, :2] == 128).all()          # columns < min_x are 0 = mid grey
    assert a[:, 3:].std() > 5
    # chunk size must not change the picture
    assert pv.removed_tile_png(raw, out, MIN_X, chunk=512) == pv.removed_tile_png(raw, out, MIN_X, chunk=64)


def test_removed_tile_range_is_p995_of_full_resolution_abs():
    raw, out = tile()
    r = (raw - out)[:, MIN_X:]
    p = np.percentile(np.abs(r), 99.5)
    assert pv.abs_percentile(raw, out, MIN_X, 99.5, chunk=100) == pytest.approx(p, rel=2e-3)


def test_crop_pngs():
    raw, out = tile()
    win = pv.spot_window((H, W), 300, 100, 512)
    rng = (float(raw.min()), float(raw.max()))
    c = np.asarray(png_img(pv.corrected_png(out, win, rng)))
    r = np.asarray(png_img(pv.removed_png(raw, out, win)))
    assert c.shape == (H, W) and r.shape == (H, W)
    from hifiem_render.tune.server import display8
    assert np.array_equal(c, display8(out[win], *rng))
    assert not np.array_equal(c, np.asarray(png_img(pv.raw_png(raw, win, rng))))   # raw has the stripes, out does not
    assert np.array_equal(np.asarray(png_img(pv.raw_png(raw, win, rng))), display8(raw[win], *rng))
    assert r.min() < 128 < r.max()


def test_spot_sizes_and_old_spots_without_a_size(tmp_path):
    assert pv.SPOT_SIZES == (512, 1024, 2048) and pv.SPOT_SIZE == 2048
    import json
    (tmp_path / "spots.json").write_text(json.dumps({"5": [10, 20], "6": [1, 2, 512]}))
    s = pv.SpotStore(str(tmp_path))
    assert s.get(5.0) == (10, 20, 2048) and s.get(6.0) == (1, 2, 512)          # saved before sizes: 2048
    assert s.all() == {5.0: (10, 20, 2048), 6.0: (1, 2, 512)}


def test_spot_png_differs_between_sizes_and_window_is_clamped():
    rng = np.random.default_rng(3)
    raw = 30000 + rng.normal(0, 100, (2100, 2300))
    out = raw - rng.normal(0, 30, (1, 2300))
    srng = (float(raw.min()), float(raw.max()))
    pngs = {}
    for size in pv.SPOT_SIZES:
        win = pv.spot_window(raw.shape, 2250, 50, size)                       # near a corner: moved inside
        assert win == np.s_[0:size, 2300 - size:2300]
        pngs[size] = (pv.corrected_png(out, win, srng), pv.removed_png(raw, out, win))
        assert png_img(pngs[size][0]).size == (size, size) and png_img(pngs[size][1]).size == (size, size)
    assert len({p[0] for p in pngs.values()}) == 3 and len({p[1] for p in pngs.values()}) == 3


def test_thumb_is_block_mean_and_at_most_512():
    rng = np.random.default_rng(4)
    for n, want in ((2048, 512), (1024, 512), (512, 512), (300, 300)):
        a = rng.integers(0, 256, (n, n), dtype=np.uint8)
        t = pv.thumb8(a)
        assert t.dtype == np.uint8 and t.shape == (want, want), n
    a = rng.integers(0, 256, (2048, 1024), dtype=np.uint8)
    t = pv.thumb8(a)
    assert t.shape == (512, 256) and max(t.shape) <= pv.THUMB_MAX
    assert t[0, 0] == int(np.floor(a[:4, :4].astype(float).mean() + 0.5))
    assert png_img(pv.png_bytes(t)).size == (256, 512)


# ---- Fourier spectra under the crop panes ----

def _stripes(n=128, col_amp=0.2):
    rng = np.random.default_rng(3)
    cols = rng.normal(0, col_amp, n)
    return (0.5 + cols[None, :] + np.zeros((n, 1))).astype(np.float32)


def test_spectrum_vertical_stripes_sit_on_the_centre_row():
    s = pv.spectrum(_stripes())
    n = s.shape[0]
    centre = s[n // 2]
    assert s.shape == (128, 128) and s.dtype == np.float32
    off = np.delete(s, [n // 2 - 1, n // 2, n // 2 + 1], axis=0)
    assert centre[np.arange(n) != n // 2].mean() > 5 * off.mean()


def test_spectrum_flat_image_is_flat():
    s = pv.spectrum(np.full((64, 64), 0.3, np.float32))
    assert np.allclose(s, s.flat[0]) and s.max() < 1e-4


def test_spectrum_norm_maps_the_display_range_and_removed_is_centred():
    a = np.array([[100.0, 300.0]], np.float32)
    assert pv.norm01(a, 100, 300).tolist() == [[0.0, 1.0]]
    assert pv.norm01(a - 200, 100, 300, centred=True).tolist() == [[-0.5, 0.5]]


def test_spectra_share_one_range_and_a_missing_pane_is_absent():
    raw = _stripes()
    out = pv.spectra({"raw": raw, "a": raw * 0.5, "b": None, "removed": raw - 0.5})
    assert set(out["png"]) == {"raw_fft", "a_fft", "removed_fft"} and out["errors"] == {}
    lo, hi = out["range"]
    ref = pv.spectrum(raw)
    assert lo == pytest.approx(np.percentile(ref, 0.5)) and hi == pytest.approx(np.percentile(ref, 99.95))
    a = pv.png_array(out["png"]["a_fft"])     # half the amplitude: darker than raw under the same range
    r = pv.png_array(out["png"]["raw_fft"])
    assert a.shape == (128, 128) and a.mean() < r.mean()


def test_removed_pure_stripes_has_its_energy_on_the_centre_row():
    st = _stripes() - 0.5
    out = pv.spectra({"raw": _stripes() + np.random.default_rng(4).normal(0, .05, (128, 128)).astype(np.float32),
                      "removed": st})
    im = pv.png_array(out["png"]["removed_fft"]).astype(float)
    n = im.shape[0]
    assert im[n // 2].mean() > 3 * np.delete(im, [n // 2 - 1, n // 2, n // 2 + 1], axis=0).mean()


def test_one_failing_spectrum_leaves_the_others(monkeypatch):
    raw = _stripes()
    out = pv.spectra({"raw": raw, "a": np.zeros((4, 4, 4), np.float32)})   # not 2-D
    assert "raw_fft" in out["png"] and "a_fft" not in out["png"] and "a" in out["errors"]


def test_flat_crop_gives_a_valid_flat_grey_spectrum_png():
    flat = np.full((64, 64), 0.3, np.float32)
    out = pv.spectra({"raw": flat, "a": flat, "removed": np.zeros((64, 64), np.float32)})
    assert out["errors"] == {} and set(out["png"]) == {"raw_fft", "a_fft", "removed_fft"}
    for k in out["png"]:
        im = pv.png_array(out["png"][k])
        assert im.shape == (64, 64) and np.all(im == 128), k      # lo == hi: a flat grey PNG, not black


def test_a_failing_raw_range_leaves_the_crop_intact(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no range")
    monkeypatch.setattr(pv.np, "percentile", boom)
    out = pv.spectra({"raw": _stripes(), "a": _stripes()})   # never raises
    assert out["range"] is None and "no range" in out["errors"]["raw"] and out["png"] == {}
