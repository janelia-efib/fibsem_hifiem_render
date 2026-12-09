import json
import threading
import urllib.request
import numpy as np
from hifiem_render.tune.server import Session, make_server

SMALL = {"smoothing": 31, "sigma": 200.0, "mean": 27500.0, "hp_sigma": 3000.0}


def call(port, path, body=None):
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read() if path == "/" else json.load(r)


def test_server_endpoints(n5_volume):
    s = Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"],
                compare=n5_volume["dataset"], margin=16)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert b"hifiem tuning" in call(port, "/")
        info = call(port, "/api/info")
        assert info["shape_xyz"] == [300, 200, 130] and info["dtype"] == "uint16"
        assert "input_units" in info["params"] and info["compare"] == n5_volume["dataset"]
        ov = call(port, "/api/overview?z=10")
        assert ov["png"] and ov["factor"] == 1
        req = {"z": 10, "x0": 40, "y0": 40, "size": 64, "denoise": True, "bits": 8, "params": SMALL}
        assert call(port, "/api/cached", req) == {"cached": False}
        r = call(port, "/api/render", req)
        assert r["input"] and r["result"] and r["compare"]
        assert isinstance(r["seconds"], float) and r["seconds"] >= 0 and r["cached"] is False
        assert call(port, "/api/cached", req) == {"cached": True}
        assert call(port, "/api/cached", dict(req, denoise=False)) == {"cached": False}
        assert call(port, "/api/render", req)["cached"] is True
        assert len(r["hist_result"]["counts"]) == 256 and 0 < r["valid_fraction"] <= 1
        r16 = call(port, "/api/render", dict(req, bits=16))
        assert r16["hist_result"]["hi"] == 65535
        saved = call(port, "/api/save", {"params": SMALL, "denoise": True, "bits": 8, "crops": [{"name": "a"}]})
        p = json.load(open(saved["saved"]))
        assert p["mean"] == 27500.0 and p["crops"] == [{"name": "a"}] and "input_units" in p
        assert call(port, "/api/stop", {})["stopping"]
    finally:
        srv.server_close()


import io
import json as _json
import os
import pytest
from PIL import Image
from conftest import _write_volume
from hifiem_render import contrast as ct_mod
from hifiem_render import n5io


def _png_shape(b64):
    import base64
    return Image.open(io.BytesIO(base64.b64decode(b64))).size  # (w, h)


def _shifted_copy(v, name, dx, dy, dz, pixel_res=6.0):
    data = v["data"]
    X, Y, Z = data.shape
    cmp = np.zeros_like(data)
    cmp[dx:, :Y + dy, dz:] = data[:X - dx, -dy:, :Z - dz]   # cmp[x+dx, y+dy, z+dz] == src[x, y, z]
    ds = f"render/p/{name}"
    _write_volume(v["root"], ds, cmp, (64, 64, 64), [[1, 1, 1], [2, 2, 2]], {})
    a = n5io.read_attrs(v["root"], ds)
    a["translate"] = [-10 - dx, -20 - dy, 5 - dz]
    a["pixelResolution"] = {"dimensions": [pixel_res] * 3, "unit": "nm"}
    n5io.write_attrs(v["root"], ds, a)
    return ds


def test_compare_alignment_uses_translate_shift(n5_volume):
    ds = _shifted_copy(n5_volume, "shifted___1", 7, -5, 2)
    s = Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"], compare=ds, margin=16)
    assert s.cmp_offset == (7, -5, 2)
    z, x0, y0, size = 10, 40, 40, 64
    got = s.compare_crop(z, x0, y0, size)
    want = n5_volume["data"][x0:x0 + size, y0:y0 + size, z].T
    assert np.array_equal(got, want)
    r = s.render({"z": z, "x0": x0, "y0": y0, "size": size, "params": SMALL})
    assert len(r["hist_compare"]["counts"]) == 256 and r["hist_compare"]["hi"] > r["hist_compare"]["lo"]


def test_compare_resolution_mismatch_rejected(n5_volume):
    ds = _shifted_copy(n5_volume, "coarse___1", 0, 0, 0, pixel_res=12.0)
    with pytest.raises(ValueError, match="different resolution"):
        Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"], compare=ds)


def test_edge_clipping(n5_volume):
    s = Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"], margin=16)
    base = {"z": 10, "params": SMALL}
    r = s.render(dict(base, x0=-20, y0=-30, size=64))
    assert _png_shape(r["result"]) == (44, 34) and _png_shape(r["input"]) == (44, 34)
    r = s.render(dict(base, x0=280, y0=180, size=64))
    assert _png_shape(r["result"]) == (20, 20)


def test_cache_reuse_and_validation(n5_volume, monkeypatch):
    s = Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"], margin=16)
    calls = []
    real = ct_mod.prepare
    monkeypatch.setattr(ct_mod, "prepare", lambda *a, **k: calls.append(1) or real(*a, **k))
    req = {"z": 10, "x0": 40, "y0": 40, "size": 64, "params": SMALL}
    s.render(req)
    s.render(dict(req, params=dict(SMALL, mean=28000.0)))
    assert len(calls) == 1
    s.render(dict(req, denoise=False))
    assert len(calls) == 2
    with pytest.raises(ValueError):
        s.render(dict(req, size=5000))
    with pytest.raises(ValueError):
        s.render(dict(req, bits=12))


def test_stop_ends_serve_forever_and_bad_body_is_400(n5_volume):
    import urllib.error
    s = Session(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"], margin=16)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/api/render", data=b"{not json", method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=30)
        assert e.value.code == 400 and "error" in _json.load(e.value)
        big = urllib.request.Request(f"http://127.0.0.1:{port}/api/render", method="POST",
                                     data=_json.dumps({"z": 1, "x0": 0, "y0": 0, "size": 9999}).encode())
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(big, timeout=30)
        assert e.value.code == 400
        assert call(port, "/api/stop", {})["stopping"]
        t.join(5)
        assert not t.is_alive()
    finally:
        srv.server_close()


def _sess(v):
    return Session(v["align_dir"], v["root"], v["dataset"], margin=16)


def test_changed_denoise_offsets_not_cached(n5_volume):
    s = _sess(n5_volume)
    req = {"z": 10, "x0": 40, "y0": 40, "size": 64, "params": SMALL}
    s.render(req)
    assert s.is_cached(req)
    ch = dict(req, params=dict(SMALL, denoise_offset_fine=3.0))
    assert not s.is_cached(ch)
    assert s.render(ch)["cached"] is False
    assert s.is_cached(ch)
    assert "denoise_offset_fine" in s.info()["params"]


def test_save_writes_denoise_offsets(n5_volume):
    s = _sess(n5_volume)
    saved = s.save({"params": dict(SMALL, denoise_offset_fine=2.5, denoise_offset_next=5.0), "denoise": True})
    p = json.load(open(saved["saved"]))
    assert p["denoise_offset_fine"] == 2.5 and p["denoise_offset_next"] == 5.0


def test_out_of_range_denoise_offset_is_400(n5_volume):
    import urllib.error
    s = _sess(n5_volume)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = {"z": 10, "x0": 40, "y0": 40, "size": 64}
        for path in ("/api/render", "/api/cached", "/api/save"):
            for bad in (25.0, float("nan"), "x"):
                with pytest.raises(urllib.error.HTTPError) as e:
                    call(port, path, dict(req, params=dict(SMALL, denoise_offset_next=bad)))
                assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_info_has_paper_contrast_defaults(n5_volume):
    """The page's reset button restores these: the paper notebook contrast values."""
    d = _sess(n5_volume).info()["contrast_defaults"]
    assert d == {"mean": 28000, "hp_sigma": 1250, "ratio": 2, "sigma": 2000.0, "offset": -2000.0, "smoothing": 501}
