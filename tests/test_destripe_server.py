import json
import os
import threading
import time
import urllib.error
import urllib.request

import h5py
import numpy as np
import pytest
from PIL import Image

from hifiem_render import renderws
from hifiem_render.hifiem import DEBAND
from hifiem_render.tune import destripe_core as core
from hifiem_render.tune.destripe_server import Session, make_server

H, W, MIN_X = 256, 512, 20


def spec(url):
    return {"tileId": "t", "mipmapLevels": {"0": {"imageUrl": url,
                                                  "maskUrl": f"mask://outside-box?minX={MIN_X}&minY=0&maxX={W}"}}}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    x = np.arange(W)
    img = (30000 + rng.normal(0, 200, (H, W)) + rng.normal(0, 150, W)[None, :]
           + 400 * np.exp(-((x - 300) / 25.0) ** 2)[None, :])
    raw = np.clip(np.rint(img), 1, 65535).astype(np.uint16)
    h5 = str(tmp_path / "t.h5")
    with h5py.File(h5, "w") as f:
        f.create_dataset("/0-0-0/c0", data=(32768 - raw.astype(np.int32)).astype(np.int16))
    png = str(tmp_path / "c.png")
    Image.fromarray(np.clip((raw.astype(float) - 29000) / 8, 0, 255).astype(np.uint8)).save(png)
    specs = {"src": {5.0: [spec(f"file://{h5}?dataSet=/0-0-0/c0")], 6.0: [spec(f"file://{h5}?dataSet=/0-0-0/c0")],
                     7.0: [spec(f"file://{tmp_path}/missing.h5?dataSet=/c0")], 8.0: [spec("a"), spec("b")]},
             "cmp": {6.0: [spec(f"file://{png}")]}}
    monkeypatch.setattr(renderws, "all_z_values", lambda cfg, s: sorted(specs[s]))
    monkeypatch.setattr(renderws, "tile_specs", lambda cfg, s, z: specs[s].get(float(z), []))
    align = tmp_path / "align"
    align.mkdir()
    return {"align": str(align), "raw": raw}


@pytest.fixture(autouse=True)
def _close_sessions(monkeypatch):
    """Every Session a test makes gets its monitor thread stopped at teardown."""
    made, real = [], Session.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        made.append(self)
    monkeypatch.setattr(Session, "__init__", init)
    yield
    for s in made:
        s.close()
        s.pool.shutdown(wait=False, cancel_futures=True)   # a failed test must not leave queued tries to run at exit


def wait(s, tid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = s.store.get(tid)
        if t["status"] not in ("queued", "running"):
            return t
        time.sleep(0.5)
    raise AssertionError(f"try {tid} did not finish")


def test_info_and_overview(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=2)
    i = s.info()
    assert i["default_z"] == 5.0 and (i["z_min"], i["z_max"], i["n_z"]) == (5.0, 8.0, 4)
    assert i["paper"] == DEBAND and i["saved"] is None and i["workers"] == 2
    assert i["saved_path"].endswith("hifiem/deband_src.json")
    ov = s.overview(6)
    assert ov["png"] and ov["factor"] == 8 and ov["shape"] == [H, W] and ov["min_x"] == MIN_X
    assert ov["raw"]["broad"] > 0 and ov["compare"]["stripe"] >= 0
    assert "compare_error" in s.overview(5)
    with pytest.raises(ValueError, match="not in stack"):
        s.overview(4)
    with pytest.raises(ValueError, match="one tile per z"):
        s.overview(8)


def test_try_lifecycle_crop_save(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=2)
    paper = core.paper_settings()
    r = s.submit({"z": 6, "settings": paper})
    assert r == {"id": 1, "existing": False}
    assert s.submit({"z": 6.0, "settings": paper}) == {"id": 1, "existing": True}
    with pytest.raises(ValueError, match="scale 5 bands_len"):
        s.submit({"z": 6, "settings": dict(paper, destripe=[dict(d) for d in paper["destripe"]][:4]
                                           + [dict(paper["destripe"][4], bands_len=2), paper["destripe"][5]])})
    t = wait(s, 1)
    assert t["status"] == "done" and t["stats"]["stripe"] < s.overview(6)["raw"]["stripe"]
    lst = s.tries()["tries"]
    assert lst[0]["id"] == 1 and lst[0]["diff"] == [] and lst[0]["seconds"] >= 0 and lst[0]["settings"] == paper
    c = s.crop({"z": 6, "x0": 100, "y0": 50, "size": 128, "a": 1, "b": "compare"})
    assert {"raw", "a", "b", "removed", "a_stats", "b_stats"} <= set(c) and c["removed_range"] >= 1
    c = s.crop({"z": 6, "x0": 10_000, "y0": -5, "size": 128, "a": 1, "b": 1})
    assert (c["x0"], c["y0"]) == (W - 128, 0) and c["b_stats"] == c["a_stats"]
    with pytest.raises(ValueError, match="size"):
        s.crop({"z": 6, "x0": 0, "y0": 0, "size": 4096})
    with pytest.raises(ValueError, match="is for z"):
        s.crop({"z": 5, "x0": 0, "y0": 0, "size": 64, "a": 1})
    with pytest.raises(ValueError, match="no try 9"):
        s.crop({"z": 6, "x0": 0, "y0": 0, "size": 64, "a": 9})
    saved = s.save({"id": 1})["saved"]
    assert core.read_json(saved) == paper == json.load(open(saved))
    d = os.path.dirname(saved)
    names = os.listdir(d)
    assert "deband_src.meta.json" in names and any(n.startswith("deband_src.2") for n in names)
    assert core.read_json(os.path.join(d, "deband_src.meta.json"))["try"] == 1
    assert s.info()["saved"] == paper
    s.pool.shutdown(wait=True)


def test_error_try_and_lost(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    tid = s.submit({"z": 7, "settings": core.paper_settings()})["id"]
    t = wait(s, tid)
    assert t["status"] == "error" and t["error"]
    with pytest.raises(ValueError, match="is error"):
        s.save({"id": tid})
    s.pool.shutdown(wait=True)
    q = s.store.new(6.0, core.paper_settings())
    s2 = Session({}, fake["align"], "src", None, workers=1)
    assert s2.store.get(q)["status"] == "lost"


def test_compare_failure_keeps_raw_view(fake, monkeypatch):
    from hifiem_render import pngio
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = s.submit({"z": 6, "settings": core.paper_settings()})["id"]
    wait(s, tid)
    monkeypatch.setattr(pngio, "read_png", lambda p: (_ for _ in ()).throw(FileNotFoundError("gone.png")))
    ov = s.overview(6)
    assert ov["png"] and "compare" not in ov and "gone.png" in ov["compare_error"]
    c = s.crop({"z": 6, "x0": 0, "y0": 0, "size": 64, "a": tid, "b": "compare"})
    assert c["raw"] and c["a"] and "b" not in c and "gone.png" in c["b_error"]
    s.pool.shutdown(wait=True)


def test_post_requires_json_content_type(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for ctype in ("text/plain", "application/x-www-form-urlencoded", None):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/stop", data=b"{}", method="POST")
            if ctype:
                req.add_header("Content-Type", ctype)
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=30)
            assert e.value.code == 415 and "application/json" in json.load(e.value)["error"]
        assert call(port, "/api/tries")["tries"] == []   # the server was not stopped
    finally:
        srv.shutdown()
        srv.server_close()
        s.pool.shutdown(wait=True)


def call(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read() if path == "/" else json.load(r)


def test_http_endpoints(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert b"hifiem destripe tuning" in call(port, "/")
        assert call(port, "/api/info")["stack"] == "src"
        assert call(port, "/api/overview?z=6")["png"]
        assert call(port, "/api/tries")["tries"] == []
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/try", {"z": 6, "settings": {"bad": 1}})
        assert e.value.code == 400 and "exactly the keys" in json.load(e.value)["error"]
        tid = call(port, "/api/try", {"z": 6, "settings": core.paper_settings()})["id"]
        wait(s, tid)
        assert call(port, "/api/crop", {"z": 6, "x0": 0, "y0": 0, "size": 64, "a": tid})["removed"]
        assert call(port, "/api/save", {"id": tid})["saved"].endswith("deband_src.json")
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/nothing", {})
        assert e.value.code == 404
        assert call(port, "/api/stop", {})["stopping"]
    finally:
        srv.server_close()
        s.pool.shutdown(wait=True)


def test_run_failure_marks_error(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)

    def boom(*a, **k):
        raise RuntimeError("spawn failed")
    monkeypatch.setattr(s.ctx, "Process", boom)
    tid = s.submit({"z": 6, "settings": core.paper_settings()})["id"]
    t = wait(s, tid, timeout=30)
    assert t["status"] == "error" and "spawn failed" in t["error"]
    s.pool.shutdown(wait=True)


def test_tries_waits_for_submit_new(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    in_new, release = threading.Event(), threading.Event()

    def slow_new(z, settings):
        tid = (s.store.ids() or [0])[-1] + 1
        os.makedirs(s.store.path(tid))      # folder exists, settings.json does not yet
        in_new.set()
        release.wait(30)
        core.write_json_atomic(s.store.path(tid, "settings.json"),
                               {"id": tid, "z": z, "settings": settings, "status": "done", "submitted": "x"})
        return tid
    s.store.new = slow_new
    sub = threading.Thread(target=s.submit, args=({"z": 6, "settings": core.paper_settings()},))
    sub.start()
    assert in_new.wait(30)
    res = {}

    def read():
        try:
            res["tries"] = s.tries()["tries"]
        except Exception as e:   # FileNotFoundError without the lock
            res["err"] = e
    rd = threading.Thread(target=read)
    rd.start()
    rd.join(1.0)
    assert rd.is_alive() and not res    # blocked on the lock, not crashed
    release.set()
    sub.join(30)
    rd.join(30)
    assert "err" not in res and [t["id"] for t in res["tries"]] == [1]
    s.pool.shutdown(wait=True)


def test_cold_tile_load_is_single_flight(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    real = core.raw_tile
    calls, entered, release = [], threading.Event(), threading.Event()

    def counting(path):
        calls.append(path)
        entered.set()
        release.wait(30)
        return real(path)
    monkeypatch.setattr(core, "raw_tile", counting)
    out = []
    t1 = threading.Thread(target=lambda: out.append(s.overview(6)))
    t1.start()
    assert entered.wait(30)
    t2 = threading.Thread(target=lambda: out.append(s.overview(6)))
    t2.start()
    t2.join(0.5)                          # t2 must be waiting on the first load
    assert t2.is_alive() and len(calls) == 1
    release.set()
    t1.join(60)
    t2.join(60)
    assert len(calls) == 1 and len(out) == 2 and out[0]["png"] == out[1]["png"]
    s.pool.shutdown(wait=True)


def test_page_has_controls():
    from hifiem_render.tune.destripe_server import STATIC
    page = open(os.path.join(STATIC, "destripe.html")).read()
    for needle in ('id="rows"', 'id="run"', 'id="overview"', 'id="profile"', 'id="tries"', 'id="banner"',
                   "/api/try", "/api/crop", "/api/save", "/api/tries", "/api/overview", "/api/info",
                   "prefers-color-scheme: dark", "color-scheme: light dark", "overflow-x:auto", "loadSeq", "Load a tile first", 'id="statusbar"',
                   'id="sweep_preset"', 'id="sweep_fields"', 'id="sweep_add"', 'id="sweep_mode"', 'id="sweep_zs"',
                   'id="sweep_name"', 'id="sweep_est"', 'id="sweep_start"', 'id="sweeps"', "/api/sweep", "/api/sweeps",
                   "/api/sweep/stop", 'id="gallery"', 'id="gallery_z"', 'id="top10"', 'id="spotmode"', "/api/gallery",
                   "/api/top", "/api/preview", "/api/spot", 'loading="lazy"', 'id="auto_zs"', 'id="auto_start"',
                   'id="auto_est"', 'id="autoruns"', "/api/autorun", "/api/autoruns", "/api/autorun/stop",
                   "/api/autorun/resume", "dry_run", "auto run ", "winner: try", 'data-winner', "r.error",
                   "Top 10 proposals", 'id="proposals"', 'id="proposals_note"', "/api/proposals", "data-pact", "provisional ranking",
                   "autostart_error", "fill(info.paper);", 'id="auto_mode"', '<option value="search" selected>',
                   "(search): round ", "% vs paper", 'id="spot_size"', 'id="spotbox"', "--spot:", ">preview<", "ov.spot", 'class="rounds"', "stop_rule", "r.mode === \"search\"", " queued (starts when",
                   'id="fftpanels"', 'id="f_raw"', 'id="f_a"', 'id="f_b"', 'id="f_removed"', "raw spectrum", "A spectrum",
                   "B spectrum", "removed by A spectrum", "zero\n    frequency", "_fft_error",
                   '"validate"', "validating ", "data-vshow", 'class="validation"', "validation_warning", ".v-fail", ".v-worse",
                   "validating (planning)", 'await selectTry("a", ta)',
                   "<th>local stripe</th><th>local broad</th>", "fmt(t.local_stripe)", "fmt(c.local_stripe)", "fmt(c.local_broad)",
                   "p.mean_local_stripe", "p.mean_local_broad", "props.objective", "p.mean_score", "fmt(q.score)",
                   "q.local_stripe", "gain_local", "v.objective", "objName(r)", "Best local score", "Sorted by local score",
                   "new AbortController()", "panelAbort.abort()", "panelAbort.signal"):
        assert needle in page, needle
    assert "info.saved || info.paper" not in page      # the form opens with the paper values, never the saved file
    assert 'queued.map(t => "try " + t.id)' not in page  # queued tries are one count, not one name each
    assert page.count("setTimeout(pollTries") == 1 and "setInterval" in page   # proposals add no timer chain of their own


def test_tries_has_timestamps_now_and_workers(fake):
    s = Session({}, fake["align"], "src", None, workers=3)
    tid = s.store.new(6.0, core.paper_settings())
    r = s.tries()
    assert r["workers"] == 3 and len(r["now"]) == 19
    t = r["tries"][0]
    assert t["started"] is None and t["finished"] is None
    s.store.set_status(tid, "running")
    s.store.set_status(tid, "error", "x")
    t = s.tries()["tries"][0]
    assert len(t["started"]) == 19 and len(t["finished"]) == 19 and t["submitted"]
    s.pool.shutdown(wait=True)


def _sweep_req(zs=(6,), values=(251, 301), **kw):
    return dict({"name": "t", "base": core.paper_settings(), "mode": "grid", "zs": list(zs),
                 "fields": [{"path": "destripe.4.bands_len", "values": list(values)}]}, **kw)


def _block_runs(s):
    """Replace the real destripe by a worker that waits; returns (started events list, release event)."""
    release, started = threading.Event(), []

    def fake_run(tid, image_path, min_x, settings):
        started.append(tid)
        s.store.set_status(tid, "running")
        release.wait(30)
        s.store.set_status(tid, "done")
    s._run_try = fake_run
    return started, release


def test_info_has_presets_and_paths(fake):
    from hifiem_render.tune import destripe_sweep as sw
    s = Session({}, fake["align"], "src", None, workers=1)
    i = s.info()
    assert i["presets"] == sw.PRESETS and i["sweep_paths"] == sw.all_paths() and i["max_sweep_tries"] == 64
    s.pool.shutdown(wait=True)


def test_sweep_validation_rejects_before_running(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    with pytest.raises(ValueError, match="combination 2"):
        s.sweep(_sweep_req(values=(251, 41)))
    with pytest.raises(ValueError, match="unknown settings path"):
        s.sweep(dict(_sweep_req(), fields=[{"path": "details.nope", "values": [1]}]))
    with pytest.raises(ValueError, match="not in stack"):
        s.sweep(_sweep_req(zs=(6, 99)))
    with pytest.raises(ValueError, match="66 tries"):
        s.sweep(_sweep_req(zs=(5, 6, 7), values=range(101, 101 + 2 * 22, 2)))   # 22 combos x 3 z, capped
    with pytest.raises(ValueError, match="at least one section"):
        s.sweep(_sweep_req(zs=()))
    with pytest.raises(ValueError, match="one tile per z"):
        s.sweep(_sweep_req(zs=(8,)))
    with pytest.raises(KeyError):
        s.sweep({"base": core.paper_settings()})
    assert s.store.ids() == [] and s.sweeps()["sweeps"] == []   # nothing queued, nothing recorded
    s.pool.shutdown(wait=True)


def test_sweep_creates_tries_reuses_and_lists(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    paper = core.paper_settings()
    existing = s.store.new(6.0, paper)       # paper has bands_len 251 at scale 5: an existing queued try
    s.store.set_status(existing, "done")
    r = s.sweep(_sweep_req(zs=(6, 5), values=(251, 301, 251)))
    assert r["id"] == 1 and r["reused"] == 1 and len(r["tries"]) == 4 and existing in r["tries"]
    lst = s.sweeps()["sweeps"]
    assert [x["id"] for x in lst] == [1]
    sw1 = lst[0]
    assert sw1["name"] == "t" and sw1["mode"] == "grid" and sw1["zs"] == [6.0, 5.0] and sw1["stopped"] is False
    assert sw1["fields"] == [{"path": "destripe.4.bands_len", "values": [251, 301, 251]}] and sw1["created"]
    assert [(t["z"], t["values"]) for t in sw1["tries"]] == [(6.0, [251]), (6.0, [301]), (5.0, [251]), (5.0, [301])]
    assert sw1["tries"][0]["id"] == existing and sw1["tries"][0]["status"] == "done"
    assert {"id", "z", "values", "status", "stripe", "broad", "seconds"} <= set(sw1["tries"][1])
    assert core.read_json(os.path.join(s.store.root, "sweep_0001.json"))["id"] == 1
    assert s.sweep(_sweep_req(name="again"))["id"] == 2
    assert [x["id"] for x in s.sweeps()["sweeps"]] == [2, 1]          # newest first
    release.set()
    s.pool.shutdown(wait=True)


def test_sweep_together_and_reload(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    _, release = _block_runs(s)
    fs = [{"path": "destripe.4.bands_len", "values": [251, 301]}, {"path": "destripe.4.max_ratio", "values": [0.2, 0.5]}]
    r = s.sweep(dict(_sweep_req(), fields=fs, mode="together"))
    assert len(r["tries"]) == 2
    with pytest.raises(ValueError, match="same length"):
        s.sweep(dict(_sweep_req(), fields=[fs[0], {"path": fs[1]["path"], "values": [0.2]}], mode="together"))
    release.set()
    s.pool.shutdown(wait=True)
    s2 = Session({}, fake["align"], "src", None, workers=1)          # restart: sweeps listed, tries lost/done
    sw1 = s2.sweeps()["sweeps"][0]
    assert sw1["id"] == 1 and [t["values"] for t in sw1["tries"]] == [[251, 0.2], [301, 0.5]]
    assert {t["status"] for t in sw1["tries"]} <= {"done", "lost"}
    assert s2.sweep(_sweep_req())["id"] == 2
    s2.pool.shutdown(wait=True)


def test_sweep_stop_cancels_only_queued(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    r = s.sweep(_sweep_req(values=(251, 301, 401)))
    t0 = time.time()
    while not started and time.time() - t0 < 30:
        time.sleep(0.05)
    assert started == [r["tries"][0]]
    out = s.stop_sweep({"id": r["id"]})
    assert out == {"cancelled": r["tries"][1:], "kept_shared": []}
    sts = [t["status"] for t in s.sweeps()["sweeps"][0]["tries"]]
    assert sts == ["running", "cancelled", "cancelled"] and s.sweeps()["sweeps"][0]["stopped"] is True
    assert all(len(s.store.get(t)["finished"]) == 19 for t in r["tries"][1:])
    release.set()
    wait(s, r["tries"][0], 30)
    assert s.sweeps()["sweeps"][0]["tries"][0]["status"] == "done"
    assert s.stop_sweep({"id": r["id"]}) == {"cancelled": [], "kept_shared": []}
    # a cancelled try is not reused: the same settings queue again as a new try
    r2 = s.sweep(_sweep_req(values=(301,)))
    assert r2["reused"] == 0 and r2["tries"][0] not in r["tries"]
    with pytest.raises(ValueError, match="no sweep 9"):
        s.stop_sweep({"id": 9})
    release.set()
    s.pool.shutdown(wait=True)


def test_sweep_http_and_real_run(fake):
    s = Session({}, fake["align"], "src", None, workers=2)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert "coarse bands_len" in call(port, "/api/info")["presets"]
        assert call(port, "/api/sweeps") == {"sweeps": []}
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/sweep", _sweep_req(values=(251, 41)))
        assert e.value.code == 400 and "combination 2" in json.load(e.value)["error"]
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/sweep", {"base": core.paper_settings()})
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/sweep/stop", {"id": 9})
        assert e.value.code == 400
        r = call(port, "/api/sweep", _sweep_req(values=(251, 301)))
        assert r["id"] == 1 and len(r["tries"]) == 2 and r["reused"] == 0
        for tid in r["tries"]:
            assert wait(s, tid)["status"] == "done"
        sw1 = call(port, "/api/sweeps")["sweeps"][0]
        assert [t["status"] for t in sw1["tries"]] == ["done", "done"]
        assert all(t["stripe"] is not None and t["broad"] is not None and t["seconds"] is not None for t in sw1["tries"])
        assert call(port, "/api/sweep/stop", {"id": 1}) == {"cancelled": [], "kept_shared": []}
    finally:
        srv.shutdown()
        srv.server_close()
        s.pool.shutdown(wait=True)


def _wait_started(started, n=1):
    t0 = time.time()
    while len(started) < n and time.time() - t0 < 30:
        time.sleep(0.05)
    assert len(started) >= n


def test_stop_keeps_tries_shared_with_another_sweep(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    a = s.sweep(_sweep_req(values=(251, 301, 401)))      # tries 1 (running), 2, 3 queued
    _wait_started(started)
    b = s.sweep(_sweep_req(values=(301, 401, 501)))      # reuses 2 and 3, creates 4
    assert b["tries"] == [2, 3, 4] and b["reused"] == 2
    sw_b = [x for x in s.sweeps()["sweeps"] if x["id"] == b["id"]][0]
    assert [t["reused"] for t in sw_b["tries"]] == [True, True, False]
    assert s.stop_sweep({"id": b["id"]}) == {"cancelled": [4], "kept_shared": [2, 3]}
    st = {t["id"]: t["status"] for t in s.tries()["tries"]}
    assert st == {1: "running", 2: "queued", 3: "queued", 4: "cancelled"}
    assert s.stop_sweep({"id": a["id"]}) == {"cancelled": [2, 3], "kept_shared": []}
    release.set()
    s.pool.shutdown(wait=True)


def test_stop_keeps_plain_run_try_reused_by_sweep(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    s.sweep(_sweep_req(values=(251,)))                   # try 1 occupies the only worker
    _wait_started(started)
    plain = dict(core.paper_settings())
    plain["destripe"] = [dict(d) for d in plain["destripe"]]
    plain["destripe"][4]["bands_len"] = 301
    pid = s.submit({"z": 6, "settings": plain})["id"]    # queued plain Run try
    r = s.sweep(_sweep_req(values=(301, 401)))
    assert r["tries"][0] == pid
    assert s.stop_sweep({"id": r["id"]}) == {"cancelled": [r["tries"][1]], "kept_shared": [pid]}
    assert s.store.get(pid)["status"] == "queued"
    release.set()
    s.pool.shutdown(wait=True)


def test_cap_counts_unique_tries_after_dedup(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    _, release = _block_runs(s)
    vals = list(range(101, 101 + 2 * 10, 2)) * 7        # 70 raw combinations, 10 unique
    r = s.sweep(_sweep_req(values=vals))
    assert len(r["tries"]) == 10
    with pytest.raises(ValueError, match="66 tries"):    # 66 unique
        s.sweep(_sweep_req(values=range(101, 101 + 2 * 66, 2)))
    release.set()
    s.pool.shutdown(wait=True)


def test_futures_pruned_and_registered_with_try(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    tid = s.submit({"z": 6, "settings": core.paper_settings()})["id"]
    assert tid in s.futures                              # visible to Stop as soon as submit returns
    _wait_started(started)
    release.set()
    wait(s, tid, 30)
    t0 = time.time()
    while tid in s.futures and time.time() - t0 < 10:
        time.sleep(0.05)
    assert tid not in s.futures
    s.pool.shutdown(wait=True)


def test_futures_registered_under_the_try_creating_lock(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    _, release = _block_runs(s)
    seen = {}
    real_new = s.store.new

    def spy_new(z, settings):
        tid = real_new(z, settings)
        seen["lock_held"] = s.lock.locked()
        return tid
    s.store.new = spy_new
    real_submit = s.pool.submit

    def spy_pool_submit(*a, **k):
        seen["submit_lock_held"] = s.lock.locked()
        return real_submit(*a, **k)
    s.pool.submit = spy_pool_submit
    s.submit({"z": 6, "settings": core.paper_settings()})
    assert seen == {"lock_held": True, "submit_lock_held": True}
    release.set()
    s.pool.shutdown(wait=True)


def test_stop_keeps_try_created_here_but_listed_in_another_live_sweep(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    a = s.sweep(_sweep_req(values=(251, 301, 401)))      # tries 1 (running), 2, 3 queued
    _wait_started(started)
    b = s.sweep(_sweep_req(values=(301, 401)))           # reuses 2 and 3, creates nothing
    assert b["tries"] == [2, 3] and b["reused"] == 2
    assert s.stop_sweep({"id": a["id"]}) == {"cancelled": [], "kept_shared": [2, 3]}
    st = {t["id"]: t["status"] for t in s.tries()["tries"]}
    assert st == {1: "running", 2: "queued", 3: "queued"}
    sw_b = [x for x in s.sweeps()["sweeps"] if x["id"] == b["id"]][0]
    assert sw_b["stopped"] is False and [t["status"] for t in sw_b["tries"]] == ["queued", "queued"]
    assert s.stop_sweep({"id": b["id"]}) == {"cancelled": [], "kept_shared": [2, 3]}   # B did not create them
    assert {t["id"]: t["status"] for t in s.tries()["tries"]}[2] == "queued"          # they will still run
    release.set()
    s.pool.shutdown(wait=True)


def test_sweep_rejects_huge_raw_grid(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    fs = [{"path": "destripe.4.bands_len", "values": list(range(101, 101 + 2 * 65, 2))},
          {"path": "destripe.4.max_ratio", "values": [round(0.01 * i, 2) for i in range(1, 66)]}]
    with pytest.raises(ValueError, match="4225 combinations is more than the limit of 4096"):
        s.sweep(dict(_sweep_req(), fields=fs))
    assert s.store.ids() == [] and s.sweeps()["sweeps"] == []
    s.pool.shutdown(wait=True)


# ---- Part A: damage, spots, previews, gallery, top ----

def _fake_try(s, z, settings, kind, seed=0):
    """A done try without damage in stats.json (an 'old' try). kind: 'cols' (small non-column part), 'noise'."""
    img = s._image("src", float(z))["img"]
    rng = np.random.default_rng(seed)
    cols = rng.normal(0, 150, (1, img.shape[1]))
    r = cols + rng.normal(0, {"cols": 15, "good": 8, "noise": 150}[kind], img.shape)
    tid = s.store.new(float(z), settings)
    np.save(s.store.path(tid, "result.npy"), (img.astype(np.float64) - r).astype(np.float32))
    core.write_json_atomic(s.store.path(tid, "stats.json"), {"stripe": 1.0, "broad": 5.0 - seed, "min_x": MIN_X})
    s.store.set_status(tid, "done")
    return tid


def _variant(i):
    s = core.paper_settings()
    s["details"]["len"] = 9 + 2 * i
    return s


def test_damage_on_demand_written_back_and_guard_helpers(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    good = _fake_try(s, 5, _variant(1), "good", 2)
    bad = _fake_try(s, 5, _variant(2), "noise", 3)
    lone = _fake_try(s, 6, _variant(3), "good", 4)
    assert s.paper_try(5.0) == paper and s.paper_try(6.0) is None
    d = s.damage(paper)
    assert 0 < d < 0.1 and core.read_json(s.store.path(paper, "stats.json"))["damage"] == d
    assert s.store.get(paper)["stats"]["damage"] == d
    assert s.guard(paper) == "pass" and s.guard(good) == "pass" and s.guard(bad) == "fail"
    assert s.guard(lone) == "unknown"
    with pytest.raises(ValueError, match="no try"):
        s.guard(99)
    s.pool.shutdown(wait=True)


def test_gallery_and_top(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    bad = _fake_try(s, 5, _variant(2), "noise", 3)        # broad 2.0, fails the guard
    good = _fake_try(s, 5, _variant(1), "good", 2)        # broad 3.0
    lone = _fake_try(s, 6, _variant(3), "good", 4)        # broad 1.0, no paper try at z 6
    s.store.set_status(s.store.new(5.0, _variant(4)), "error", "x")   # not done: never listed
    for tid, b in ((paper, 4.0), (bad, 2.0), (good, 3.0), (lone, 1.0)):   # local scores in the broad order
        s.store.add_stats(tid, local_stripe=0.0, local_broad=b, local_stripe_p90=0.0, local_v=core.LOCAL_VERSION)
    g = s.gallery("all")["cards"]
    assert [c["id"] for c in g] == [bad, good, paper, lone]            # z, then local ascending
    byid = {c["id"]: c for c in g}
    assert byid[bad]["guard"] == "fail" and byid[good]["guard"] == "pass" and byid[lone]["guard"] == "unknown"
    assert set(byid[good]) >= {"id", "z", "broad", "stripe", "damage", "guard", "diff", "spot"}
    assert byid[good]["diff"] == ["details.len 11"] and byid[paper]["diff"] == []
    assert [c["id"] for c in s.gallery("6")["cards"]] == [lone]
    assert [c["id"] for c in s.top(5, 10)["tries"]] == [good, paper]   # guard failures out, best broad first
    assert [c["id"] for c in s.top(5, 1)["tries"]] == [good]
    assert [c["id"] for c in s.top(6, 10)["tries"]] == [lone]          # no paper try: unknown is shown
    with pytest.raises(ValueError):
        s.top(5, 0)
    s.pool.shutdown(wait=True)


def test_spot_default_set_and_validation(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    assert s.spot(5.0) == (W // 2, H // 2, 2048)
    assert s.set_spot({"z": 5, "x": 100, "y": 50}) == {"z": 5.0, "x": 100, "y": 50, "size": 2048}
    assert s.spot(5.0) == (100, 50, 2048) and s.spot(6.0) == (W // 2, H // 2, 2048)
    assert s.set_spot({"z": 6, "x": 1, "y": 2, "size": 512})["size"] == 512 and s.spot(6.0) == (1, 2, 512)
    assert Session({}, fake["align"], "src", None, workers=1).spot(5.0) == (100, 50, 2048)
    assert s.overview(6.0)["spot"] == [1, 2, 512]
    for bad in ({"z": 5, "x": -1, "y": 0}, {"z": 5, "x": W, "y": 0}, {"z": 5, "x": 0, "y": H}, {"z": 4, "x": 0, "y": 0},
                {"z": 5, "x": 0, "y": 0, "size": 300}, {"z": 5, "x": 0, "y": 0, "size": "big"},
                {"z": 5, "x": 0, "y": 0, "size": True}):
        with pytest.raises(ValueError):
            s.set_spot(bad)
    s.pool.shutdown(wait=True)


def _png(b):
    from PIL import Image
    import io
    im = Image.open(io.BytesIO(b))
    assert im.format == "PNG"
    return im


def test_preview_kinds_cache_keys_and_errors(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = _fake_try(s, 6, core.paper_settings(), "cols", 1)
    queued = s.store.new(6.0, _variant(1))
    assert _png(s.preview(tid, "removed_tile")).size == (W // 8, H // 8)
    assert os.path.exists(s.store.path(tid, "removed_tile.png"))
    assert _png(s.preview(tid, "corrected_spot")).size == (W, H)    # tile smaller than the spot: whole tile
    assert os.path.exists(s.store.path(tid, f"corrected_spot_{W // 2}_{H // 2}_2048.png"))
    s.preview(tid, "removed_spot")
    s.set_spot({"z": 6, "x": 100, "y": 50})
    s.preview(tid, "removed_spot")
    assert os.path.exists(s.store.path(tid, "removed_spot_100_50_2048.png"))
    assert os.path.exists(s.store.path(tid, f"removed_spot_{W // 2}_{H // 2}_2048.png"))
    s.set_spot({"z": 6, "x": 100, "y": 50, "size": 512})
    s.preview(tid, "removed_spot")
    assert os.path.exists(s.store.path(tid, "removed_spot_100_50_512.png"))         # the size is in the cache key
    assert _png(s.preview(None, "raw_spot", 6)).size == (W, H)
    assert _png(s.preview(None, "compare_spot", 6)).size == (W, H)
    with pytest.raises(ValueError, match="no compare"):
        Session({}, fake["align"], "src", None, workers=1).preview(None, "compare_spot", 6)
    for args in ((99, "removed_tile"), (queued, "removed_tile"), (tid, "nonsense"), (None, "raw_spot", 4),
                 (None, "raw_spot")):
        with pytest.raises((ValueError, TypeError)):
            s.preview(*args)
    s.pool.shutdown(wait=True)


def test_gallery_preview_spot_http(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = _fake_try(s, 6, core.paper_settings(), "cols", 1)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/preview?id={tid}&kind=removed_tile", timeout=60) as r:
            assert r.headers["Content-Type"] == "image/png" and r.read()[:4] == b"\x89PNG"
        with urllib.request.urlopen(f"{base}/api/preview?kind=raw_spot&z=6", timeout=60) as r:
            assert r.headers["Content-Type"] == "image/png"
        for q in (f"id={tid}&kind=bogus", "id=99&kind=removed_tile", f"id={tid}", "kind=raw_spot"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(f"{base}/api/preview?{q}", timeout=60)
            assert e.value.code == 400 and e.value.headers["Content-Type"] == "application/json"
        assert call(port, "/api/gallery?z=all")["cards"][0]["id"] == tid
        assert call(port, "/api/gallery")["cards"][0]["guard"] == "pass"
        assert call(port, "/api/top?z=6&n=3")["tries"][0]["id"] == tid
        for q in ("/api/top?z=6&n=0", "/api/top?n=3", "/api/gallery?z=4", "/api/top?z=6&n=x"):
            with pytest.raises(urllib.error.HTTPError) as e:
                call(port, q)
            assert e.value.code == 400
        assert call(port, "/api/spot", {"z": 6, "x": 7, "y": 8}) == {"z": 6.0, "x": 7, "y": 8, "size": 2048}
        assert call(port, "/api/gallery?z=6")["cards"][0]["spot"] == [7, 8, 2048]
        assert call(port, "/api/spot", {"z": 6, "x": 7, "y": 8, "size": 1024})["size"] == 1024
        for body in ({"z": 6, "x": 7}, {"z": 6, "x": 7, "y": 8, "size": 4096}):
            with pytest.raises(urllib.error.HTTPError) as e:
                call(port, "/api/spot", body)
            assert e.value.code == 400
    finally:
        srv.server_close()
        s.pool.shutdown(wait=True)


# ---- Part A fix round 1 ----

def test_gallery_survives_a_broken_try_and_a_broken_paper_try(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    ok = _fake_try(s, 5, _variant(1), "good", 2)
    gone = _fake_try(s, 5, _variant(2), "good", 3)
    os.remove(s.store.path(gone, "result.npy"))
    nobroad = _fake_try(s, 5, _variant(3), "good", 4)
    core.write_json_atomic(s.store.path(nobroad, "stats.json"), {"stripe": 1.0, "min_x": MIN_X})
    s.store._done_stats.pop(nobroad, None)
    byid = {c["id"]: c for c in s.gallery("all")["cards"]}
    assert set(byid) == {paper, ok, gone, nobroad}
    assert byid[gone]["damage"] is None and byid[gone]["guard"] == "unknown" and byid[gone]["error"]
    assert byid[nobroad]["broad"] is None and byid[nobroad]["error"]
    assert byid[ok]["guard"] == "pass" and "error" not in byid[ok]
    assert [c["id"] for c in s.top(5, 10)["tries"]] == [ok, paper]      # broken ones are unknown: out while a paper exists
    # a broken paper try: every card at that z is unknown, none fails
    os.remove(s.store.path(paper, "result.npy"))
    core.write_json_atomic(s.store.path(paper, "stats.json"), {"stripe": 1.0, "broad": 4.0, "min_x": MIN_X})   # no damage
    s.store._done_stats.pop(paper, None)
    byid = {c["id"]: c for c in s.gallery("5")["cards"]}
    assert byid[paper]["guard"] == "unknown" and byid[paper]["error"]
    assert byid[ok]["guard"] == "unknown" and byid[ok]["damage"] is not None
    assert [c["id"] for c in s.top(5, 10)["tries"]] == [ok]   # nothing passes or fails: shown unfiltered (no usable paper)
    s.pool.shutdown(wait=True)


def test_top_rejects_all_and_unknown_z(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    for z in ("all", 4):
        with pytest.raises(ValueError):
            s.top(z, 10)
    s.pool.shutdown(wait=True)


def test_paper_damage_zero_gives_unknown_guard(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    img = s._image("src", 5.0)["img"]
    pure = (np.random.default_rng(1).normal(0, 150, (1, img.shape[1])) * np.ones((img.shape[0], 1)))
    tid = s.store.new(5.0, core.paper_settings())
    np.save(s.store.path(tid, "result.npy"), (img.astype(np.float64) - pure).astype(np.float64))
    core.write_json_atomic(s.store.path(tid, "stats.json"), {"stripe": 1.0, "broad": 1.0})
    s.store.set_status(tid, "done")
    other = _fake_try(s, 5, _variant(1), "good", 2)
    s.store.add_stats(tid, damage=0.0, damage_v=2)
    assert s.guard(other) == "unknown"
    s.pool.shutdown(wait=True)


def test_damage_runs_without_lock_and_computes_once(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    tid = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    s._image("src", 5.0)
    calls, free = [], []
    real = core.damage_score

    class OwnerLock:   # a Lock that knows which thread holds it
        def __init__(self):
            self.l, self.owner = threading.Lock(), None

        def __enter__(self):
            self.l.acquire()
            self.owner = threading.get_ident()

        def __exit__(self, *a):
            self.owner = None
            self.l.release()
    s.lock = OwnerLock()

    def slow(*a, **k):
        free.append(s.lock.owner != threading.get_ident())   # this thread must not hold self.lock while computing
        calls.append(1)
        time.sleep(0.4)
        return real(*a, **k)
    monkeypatch.setattr(core, "damage_score", slow)
    out = []
    ths = [threading.Thread(target=lambda: out.append(s.damage(tid))) for _ in range(5)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(calls) == 1 and free == [True] and len(set(out)) == 1
    s.pool.shutdown(wait=True)


def test_cold_preview_renders_once_and_concurrency_is_capped(fake, monkeypatch):
    from hifiem_render.tune import destripe_preview as pvm
    s = Session({}, fake["align"], "src", None, workers=1)
    ids = [_fake_try(s, 5, _variant(i), "good", i) for i in range(1, 7)]
    s._image("src", 5.0)
    state = {"n": 0, "cur": 0, "max": 0}
    mu = threading.Lock()
    real = pvm.removed8                            # the spot render (full PNG and thumbnail in one pass)

    def slow(*a, **k):
        with mu:
            state["n"] += 1
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.4)
        try:
            return real(*a, **k)
        finally:
            with mu:
                state["cur"] -= 1
    monkeypatch.setattr(pvm, "removed8", slow)
    ths = [threading.Thread(target=s.preview, args=(ids[0], "removed_spot")) for _ in range(5)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert state["n"] == 1                         # same cold file: rendered once
    state.update(n=0, max=0)
    ths = [threading.Thread(target=s.preview, args=(i, "removed_spot")) for i in ids[1:]]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert state["n"] == 5 and state["max"] == 2   # different files: at most 2 cold renders at once
    s.pool.shutdown(wait=True)


def test_changed_spot_changes_png_content(fake, monkeypatch):
    from hifiem_render.tune import destripe_preview as pvm
    monkeypatch.setattr(pvm, "SPOT_SIZE", 64)
    monkeypatch.setattr(pvm, "SPOT_SIZES", (64, 128))
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = _fake_try(s, 6, core.paper_settings(), "cols", 1)
    s.set_spot({"z": 6, "x": 100, "y": 60})
    a = {k: s.preview(tid, k) if k != "raw_spot" else s.preview(None, k, 6) for k in ("corrected_spot", "removed_spot", "raw_spot")}
    assert _png(a["raw_spot"]).size == (64, 64)
    s.set_spot({"z": 6, "x": 400, "y": 200})
    for k, old in a.items():
        new = s.preview(tid, k) if k != "raw_spot" else s.preview(None, k, 6)
        assert new != old, k
    s.pool.shutdown(wait=True)


def test_preview_thumbnails_bound_cache_and_no_second_tile_read(fake, monkeypatch):
    from hifiem_render.tune import destripe_preview as pvm
    monkeypatch.setattr(pvm, "THUMB_MAX", 128)               # the fixture tile (256 x 512) is smaller than 512
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = _fake_try(s, 6, core.paper_settings(), "cols", 1)
    x, y = W // 2, H // 2
    t = s.preview(tid, "corrected_spot", thumb=True)
    assert _png(t).size == (128, 64)                          # 512 x 256 block mean by 4
    full = s.store.path(tid, f"corrected_spot_{x}_{y}_2048.png")
    assert os.path.exists(full) and os.path.exists(s.store.path(tid, f"corrected_spot_{x}_{y}_2048_t.png"))
    assert _png(s.preview(tid, "corrected_spot")).size == (W, H)         # same render pass wrote the full PNG
    s.preview(tid, "removed_spot")                                       # full only, then the thumbnail from it
    monkeypatch.setattr(s.store, "result", lambda i: (_ for _ in ()).throw(AssertionError("tile re-read")))
    r = s.preview(tid, "removed_spot", thumb=True)
    assert _png(r).size == (128, 64) and os.path.exists(s.store.path(tid, f"removed_spot_{x}_{y}_2048_t.png"))
    assert s.preview(tid, "removed_spot", thumb=True) == r                # cached
    assert _png(s.preview(None, "raw_spot", 6, thumb=True)).size == (128, 64)
    assert _png(s.preview(None, "compare_spot", 6, thumb=True)).size == (128, 64)
    srv = make_server(s, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/preview?id={tid}&kind=corrected_spot&thumb=1", timeout=60) as resp:
            assert resp.headers["Content-Type"] == "image/png" and _png(resp.read()).size == (128, 64)
        with urllib.request.urlopen(f"{base}/api/preview?id={tid}&kind=corrected_spot", timeout=60) as resp:
            assert _png(resp.read()).size == (W, H)
    finally:
        srv.shutdown()
        srv.server_close()
        s.pool.shutdown(wait=True)


def test_page_uses_thumbnails_for_cards_rows_and_proposals():
    import re
    from hifiem_render.tune.destripe_server import STATIC
    page = open(os.path.join(STATIC, "destripe.html")).read()
    assert "&thumb=1" in page and 'target="_blank"' in page and 'ev.target.closest("a")' in page
    for fn in ("function cardHtml", "function topRowHtml", "function renderProposals"):
        body = page[page.index(fn):]
        body = body[:body.index("\n}\n")]
        assert "thumbTag(" in body, fn


def test_spot_size_changes_png_content_and_cache(fake, monkeypatch):
    from hifiem_render.tune import destripe_preview as pvm
    monkeypatch.setattr(pvm, "SPOT_SIZE", 128)
    monkeypatch.setattr(pvm, "SPOT_SIZES", (64, 128))      # the fixture tile (256 x 512) is smaller than 512
    s = Session({}, fake["align"], "src", "cmp", workers=1)
    tid = _fake_try(s, 6, core.paper_settings(), "cols", 1)
    get = lambda k: s.preview(tid, k) if k.startswith(("corrected", "removed")) else s.preview(None, k, 6)
    kinds = ("corrected_spot", "removed_spot", "raw_spot", "compare_spot")
    s.set_spot({"z": 6, "x": 200, "y": 100, "size": 64})
    small = {k: get(k) for k in kinds}
    s.set_spot({"z": 6, "x": 200, "y": 100, "size": 128})
    big = {k: get(k) for k in kinds}
    for k in kinds:
        assert _png(small[k]).size == (64, 64) and _png(big[k]).size == (128, 128) and small[k] != big[k], k
    for k in ("corrected_spot", "removed_spot"):
        assert os.path.exists(s.store.path(tid, f"{k}_200_100_64.png")) and os.path.exists(s.store.path(tid, f"{k}_200_100_128.png"))
    s.set_spot({"z": 6, "x": 200, "y": 100, "size": 64})
    assert get("removed_spot") == small["removed_spot"]     # served from its own cache file
    s.pool.shutdown(wait=True)


# ---- Part B: automatic run ----

from hifiem_render.tune import destripe_autorun as ar   # noqa: E402

AR_GAINS = {"scale 5 bands_len x1.6 (401)": 2.0, "scale 6 mask_len x2 (151)": 1.0, "details.mul x0.6 (12)": 0.5}
AR_BAD = "scale 1 max_angle 9.6"          # best broad of all, but fails the damage guard


def _ar_score(settings):
    diff = set(core.settings_diff(settings))
    names = {"scale 5 bands_len 401": "scale 5 bands_len x1.6 (401)", "scale 6 mask_len 151": "scale 6 mask_len x2 (151)",
             "details.mul 12.0": "details.mul x0.6 (12)", "scale 1 max_angle 9.6": AR_BAD}
    labels = {names[d] for d in diff if d in names}
    broad = 10.0 - sum(AR_GAINS.get(x, 0) for x in labels) - (5.0 if AR_BAD in labels else 0)
    return broad, (0.5 if AR_BAD in labels else 0.1)


def _scored_runs(s, block_after=None):
    """Instant fake tries with synthetic stats (broad from _ar_score, damage 0.1; 0.5 for AR_BAD). With block_after=n,
    tries after the n-th wait for the returned release event."""
    release, started = threading.Event(), []

    def fake_run(tid, image_path, min_x, settings):
        started.append(tid)
        s.store.set_status(tid, "running")
        if block_after is not None and len(started) > block_after:
            release.wait(60)
        broad, dmg = _ar_score(settings)
        core.write_json_atomic(s.store.path(tid, "stats.json"), _ar_stats(broad, dmg))
        s.store.set_status(tid, "done")
    s._run_try = fake_run
    return started, release


def _ar_stats(broad, dmg, local_broad=None):
    """stats.json of an instant fake try: local scores current (LOCAL_VERSION), local_stripe 0 and local_broad the broad unless
    given, so the local score equals the broad one."""
    return {"stripe": 1.0, "broad": broad, "damage": dmg, "damage_v": 2, "seconds": 3.0, "local_stripe": 0.0,
            "local_broad": broad if local_broad is None else local_broad, "local_stripe_p90": 0.0, "local_v": core.LOCAL_VERSION}


def _until(s, cond, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s.autorun_step()
        runs = s.autoruns()["runs"]
        if cond(runs):
            return runs
        time.sleep(0.2)
    raise AssertionError(f"timed out: {s.autoruns()['runs'][:1]}")


def _close(s):
    s.close()
    s.pool.shutdown(wait=True, cancel_futures=True)


def test_autorun_dry_run_plan_and_validation(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    i = s.info()
    assert i["autorun_zs"] == [5760.0, 6000.0, 6240.0] and i["max_autorun_tries"] == 400
    d = s.autorun({"mode": "staged", "zs": [5, 6], "dry_run": True})
    assert d["stage1_tries"] == 124 and d["new_tries"] == 124 and d["stage2_max_tries"] == 22
    assert d["estimate_s"] == 31 * 200 and "id" not in d          # ceil(124 / 4) x 200 s (no done try yet)
    assert s.autoruns()["runs"] == [] and s.store.ids() == []
    for bad, msg in (([], "at least one section"), ([99], "not in stack"), ([8], "one tile per z")):
        with pytest.raises(ValueError, match=msg):
            s.autorun({"zs": bad})
    with pytest.raises(ValueError, match="no auto run 3"):
        s.stop_autorun({"id": 3})
    with pytest.raises(ValueError, match="no auto run 3"):
        s.resume_autorun({"id": 3})
    assert s.autoruns()["runs"] == []
    _close(s)


def test_autorun_full_flow_stage2_and_winner(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    r = s.autorun({"mode": "staged", "zs": [5, 6]})
    assert r["id"] == 1 and r["stage1_tries"] == 124
    with pytest.raises(ValueError, match="auto run 1 is still running"):
        s.autorun({"mode": "staged", "zs": [5]})
    runs = _until(s, lambda runs: runs[0]["state"] == "done")
    run = runs[0]
    assert run["counts"]["stage1"] == {"done": 124, "running": 0, "queued": 0, "failed": 0, "total": 124}
    assert run["counts"]["stage2"] == {"done": 16, "running": 0, "queued": 0, "failed": 0, "total": 16}
    assert [(f["label"], f["improvement"]) for f in run["fields"]] == [
        ("scale 5 bands_len x1.6 (401)", 2.0), ("scale 6 mask_len x2 (151)", 1.0), ("details.mul x0.6 (12)", 0.5)]
    w = run["winner"]
    assert w["stage"] == "stage2" and w["mean_broad"] == 6.5 and len(w["diff"]) == 3 and AR_BAD not in str(w)
    assert [p["z"] for p in w["per_z"]] == [5.0, 6.0] and all(p["damage"] == 0.1 for p in w["per_z"])
    assert s.store.get(w["per_z"][0]["try"])["settings"] == w["settings"]
    tries = s.store.all()
    assert len(tries) == 124 + 4 * 2                         # stage 2 reuses paper and single changes
    assert len({(t["z"], repr(t["settings"])) for t in tries}) == len(tries)   # never a duplicate
    s.autorun_step()                                          # idempotent once done
    assert len(s.store.ids()) == 132
    r2 = s.autorun({"mode": "staged", "zs": [5, 6]})                            # a second run reuses every try
    assert r2["id"] == 2 and r2["new_tries"] == 0
    runs = _until(s, lambda runs: runs[0]["state"] == "done")
    assert [x["id"] for x in runs] == [2, 1] and len(s.store.ids()) == 132
    assert runs[0]["winner"]["per_z"] == w["per_z"]
    _close(s)


def test_autorun_skips_stage2_with_one_improving_field(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    global AR_GAINS
    keep = AR_GAINS
    AR_GAINS = {"details.mul x0.6 (12)": 0.5}
    try:
        s.autorun({"mode": "staged", "zs": [6]})
        run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    finally:
        AR_GAINS = keep
    assert run["stage2_skipped"] and "no combination candidates" in run["notes"] and run["counts"]["stage2"] is None
    assert run["winner"]["stage"] == "stage1" and run["winner"]["label"] == "details.mul x0.6 (12)"
    assert len(s.store.ids()) == 62
    _close(s)


def test_autorun_monitor_thread_advances_by_itself(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    t0 = time.time()
    while s.autoruns()["runs"][0]["state"] != "done" and time.time() - t0 < 120:
        time.sleep(0.2)                                      # no autorun_step() here: the monitor does it
    run = s.autoruns()["runs"][0]
    assert run["state"] == "done" and run["winner"]["stage"] == "stage2"
    _close(s)


def test_autorun_stop_resume_and_shared_tries(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _scored_runs(s, block_after=0)       # the first try blocks the only worker
    sw = s.sweep(_sweep_req(values=(301, 401, 451)))         # 1 (running), 2 and 3 queued
    _wait_started(started)
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()                                         # submits: the 401 variant reuses the sweep's try 2
    run_tries = {e["id"]: e for e in ar.entries(s.autorun_store.get(1))}
    assert run_tries[2]["reused"] and 1 not in run_tries and 3 not in run_tries and len(run_tries) == 62
    # sweep stop: try 2 is the sweep's own but a live auto run lists it
    assert s.stop_sweep({"id": sw["id"]}) == {"cancelled": [3], "kept_shared": [2]}
    paper_id = [e["id"] for e in ar.entries(s.autorun_store.get(1)) if e["item"] == 0][0]
    sw2 = s.sweep(_sweep_req(values=(251,)))                 # the paper settings: reuses the run's queued try
    assert sw2["tries"] == [paper_id] and sw2["reused"] == 1
    # auto run stop: the run's own paper try is listed by the live sweep 2; try 2 was reused
    out = s.stop_autorun({"id": 1})
    assert sorted(out["kept_shared"]) == sorted([2, paper_id]) and len(out["cancelled"]) == 60
    assert s.autoruns()["runs"][0]["state"] == "stopped"
    assert s.store.get(paper_id)["status"] == "queued" and s.store.get(2)["status"] == "queued"
    with pytest.raises(ValueError, match="auto run 1 is stopped"):
        s.stop_autorun({"id": 1})
    r = s.resume_autorun({"id": 1})
    assert r == {"id": 1, "state": "stage1", "resubmit": 60}
    with pytest.raises(ValueError, match="auto run 1 is stage1"):
        s.resume_autorun({"id": 1})
    s.autorun_step()
    assert ar.counts(s.autorun_store.get(1)["stage1"]["tries"], {t["id"]: t["status"] for t in s.store.all()},
                     True)["queued"] == 62
    release.set()
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    assert run["counts"]["stage1"]["done"] == 62 and run["winner"]["stage"] == "stage2"
    live = [t for t in s.store.all() if t["status"] != "cancelled"]
    assert len({(t["z"], repr(t["settings"])) for t in live}) == len(live)
    _close(s)


def test_autorun_interrupted_on_restart_and_resume_reuses_done(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _scored_runs(s, block_after=5)
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()
    _wait_started(started, 6)
    done_before = {e["id"] for e in ar.entries(s.autorun_store.get(1)) if s.store.get(e["id"])["status"] == "done"}
    assert len(done_before) == 5
    s.close()
    s.pool.shutdown(wait=False, cancel_futures=True)
    s2 = Session({}, fake["align"], "src", None, workers=2)
    _scored_runs(s2)
    run = s2.autoruns()["runs"][0]
    assert run["state"] == "interrupted" and run["counts"]["stage1"]["failed"] == 57
    r = s2.resume_autorun({"id": 1})
    assert r == {"id": 1, "state": "stage1", "resubmit": 57}
    release.set()
    run = _until(s2, lambda runs: runs[0]["state"] == "done")[0]
    ids = {e["id"] for e in ar.entries(s2.autorun_store.get(1))}
    assert done_before <= ids and run["counts"]["stage1"]["done"] == 62
    _close(s2)


def test_autorun_monitor_damage_without_self_lock(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    held = []
    real = s._damage_of          # the damage lookup (stored value, or computed on demand)

    class OwnerLock:
        def __init__(self):
            self.l, self.owner = threading.Lock(), None

        def __enter__(self):
            self.l.acquire()
            self.owner = threading.get_ident()

        def __exit__(self, *a):
            self.owner = None
            self.l.release()
    s.lock = OwnerLock()

    def spy(t):
        held.append(s.lock.owner == threading.get_ident())
        return real(t)
    s._damage_of = spy
    s.autorun({"mode": "staged", "zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "done")
    assert held and not any(held)
    _close(s)


def test_autorun_http(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert call(port, "/api/autoruns") == {"runs": [], "autostart_error": None}
        d = call(port, "/api/autorun", {"mode": "staged", "zs": [6], "dry_run": True})
        assert d["stage1_tries"] == 62 and "id" not in d
        for path, body in (("/api/autorun", {"zs": [99]}), ("/api/autorun", {"zs": "x"}),
                           ("/api/autorun/stop", {"id": 5}), ("/api/autorun/resume", {"id": 5}),
                           ("/api/autorun/stop", {})):
            with pytest.raises(urllib.error.HTTPError) as e:
                call(port, path, body)
            assert e.value.code == 400, path
        r = call(port, "/api/autorun", {"mode": "staged", "zs": [6]})
        assert r["id"] == 1 and r["stage1_tries"] == 62 and r["estimate_s"] > 0
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/autorun", {"mode": "staged", "zs": [6]})
        assert e.value.code == 400 and "still running" in json.load(e.value)["error"]
        t0 = time.time()
        while call(port, "/api/autoruns")["runs"][0]["state"] != "done" and time.time() - t0 < 120:
            time.sleep(0.3)
        run = call(port, "/api/autoruns")["runs"][0]
        assert run["state"] == "done" and run["winner"]["settings"]
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/autorun/stop", {"id": 1})
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/autorun/resume", {"id": 1})
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        _close(s)


# ---- Part B fix round 1 ----

def test_close_stops_the_monitor_thread(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    assert s.monitor.is_alive()
    t0 = time.time()
    s.close()
    assert not s.monitor.is_alive() and time.time() - t0 < 5 and s.closing.is_set()
    s.close()                                                # twice is fine
    s.pool.shutdown(wait=True)


def test_sweep_stop_during_submit_batch_keeps_try_the_run_reused(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    s.close()                                                # steps are driven by hand
    started, release = _scored_runs(s, block_after=0)
    sw = s.sweep(_sweep_req(values=(301, 401)))              # 1 running, 2 (the 401 variant) queued
    _wait_started(started)
    s.autorun({"mode": "staged", "zs": [6]})
    real, reused = s.submit, threading.Event()

    def slow_submit(req):
        r = real(req)
        if r["existing"] and r["id"] == 2:
            reused.set()
            time.sleep(0.5)                                  # the batch is still going
        return r
    s.submit = slow_submit
    step = threading.Thread(target=s.autorun_step)
    step.start()
    assert reused.wait(30)
    out = s.stop_sweep({"id": sw["id"]})
    step.join(30)
    assert out == {"cancelled": [], "kept_shared": [2]} and s.store.get(2)["status"] == "queued"
    release.set()
    s.pool.shutdown(wait=True, cancel_futures=True)


def test_submits_in_chunks_persists_only_changes_and_stop_is_not_blocked(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    s.close()
    _, release = _scored_runs(s, block_after=0)
    s.autorun({"mode": "staged", "zs": [6]})
    puts, real_put = [], s.autorun_store.put

    def spy_put(rec):
        puts.append(sum(e["id"] is not None for e in ar.entries(rec)))
        real_put(rec)
    s.autorun_store.put = spy_put
    s.autorun_step()
    assert puts == [16, 32, 48, 62]                          # one write per chunk of 16
    s.autorun_step()
    assert puts == [16, 32, 48, 62]                          # nothing changed: no write
    # a Stop during a slow batch returns after the current chunk, not after the whole batch
    s.stop_autorun({"id": 1})
    s.autorun({"mode": "staged", "zs": [5]})
    real_submit, first = s.submit, threading.Event()

    def slow_submit(req):
        first.set()
        time.sleep(0.05)
        return real_submit(req)
    s.submit = slow_submit
    step = threading.Thread(target=s.autorun_step)
    step.start()
    assert first.wait(30)
    t0 = time.time()
    s.stop_autorun({"id": 2})
    assert time.time() - t0 < 62 * 0.05 * 0.6
    step.join(30)
    n = sum(e["id"] is not None for e in ar.entries(s.autorun_store.get(2)))
    assert n % 16 == 0 and n < 62 and s.autorun_store.get(2)["state"] == "stopped"
    release.set()
    s.pool.shutdown(wait=True, cancel_futures=True)


def test_monitor_step_error_is_recorded_and_cleared(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    s.close()
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    real = s.submit

    def broken(req):
        raise RuntimeError("render-ws down")
    s.submit = broken
    with pytest.raises(RuntimeError):
        s.autorun_step()
    run = s.autoruns()["runs"][0]
    assert "render-ws down" in run["error"] and run["state"] == "stage1"
    with pytest.raises(RuntimeError):
        s.autorun_step()
    assert "render-ws down" in s.autoruns()["runs"][0]["error"]          # overwritten, not appended
    s.submit = real
    s.autorun_step()
    assert s.autoruns()["runs"][0]["error"] is None
    s.pool.shutdown(wait=True)


def test_stop_and_resume_during_stats_do_not_advance_on_stale_stats(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    s.close()
    _, release = _scored_runs(s, block_after=0)              # nothing finishes until every try is submitted
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()
    assert s.autoruns()["runs"][0]["state"] == "stage1"
    release.set()
    entries = s.autorun_store.get(1)["stage1"]["tries"]
    for e in entries:
        wait(s, e["id"], 60)
    lost = entries[3]["id"]
    s.store.set_status(lost, "lost")
    real, calls = s._stage_stats, []

    def racing(rec, stage, by_id):
        if not calls:
            s.stop_autorun({"id": 1})
            s.resume_autorun({"id": 1})                      # resets the lost entry
        calls.append(1)
        return real(rec, stage, by_id)
    s._stage_stats = racing
    s.autorun_step()
    rec = s.autorun_store.get(1)
    assert rec["stage1"]["tries"][3]["id"] not in (None, lost)   # resubmitted before the stage advanced
    _until(s, lambda runs: runs[0]["state"] == "done")
    assert s.autoruns()["runs"][0]["counts"]["stage1"]["done"] == 62
    s.pool.shutdown(wait=True)


def test_v1_damage_is_recomputed_and_guard_ignores_it(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    good = _fake_try(s, 5, _variant(1), "good", 2)
    # old (version 1) values: a paper bar that would fail everything, and a damage that would fail the good try
    s.store.add_stats(paper, damage=0.0001)
    s.store.add_stats(good, damage=0.99)
    d = s.damage(good)
    st = core.read_json(s.store.path(good, "stats.json"))
    assert d != 0.99 and st["damage"] == d and st["damage_v"] == 2
    assert s.guard(good) == "pass"                       # judged on recomputed v2 values, not the v1 ones
    assert core.read_json(s.store.path(paper, "stats.json"))["damage_v"] == 2
    assert s.store.get(good)["stats"]["damage_v"] == 2   # cached copy refreshed
    cards = {c["id"]: c for c in s.gallery("5")["cards"]}
    assert cards[paper]["damage"] != 0.0001 and cards[good]["guard"] == "pass"
    s.pool.shutdown(wait=True)


def test_v2_damage_is_not_recomputed(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    tid = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    s.store.add_stats(tid, damage=0.321, damage_v=2)
    monkeypatch.setattr(core, "damage_score", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    assert s.damage(tid) == 0.321
    s.pool.shutdown(wait=True)


# ---- killed or crashed workers ----

class _FakeProcess:
    """Stands in for the spawn worker: writes what `write` says into the try folder, then 'exits' with `code`."""
    write, code, gate = None, 1, None

    def __init__(self, target=None, args=()):
        self.try_dir = args[0]
        self.exitcode = None

    def start(self):
        if type(self).write == "error":
            with open(os.path.join(self.try_dir, "error.txt"), "w") as f:
                f.write("Traceback (most recent call last):\n  ...\nValueError: bad tile\n")

    def join(self):
        if type(self).gate is not None:
            type(self).gate.wait(30)
        self.exitcode = type(self).code


def _fake_process(monkeypatch, s, write, code, gate=None):
    cls = type("P", (_FakeProcess,), {"write": write, "code": code, "gate": gate})
    monkeypatch.setattr(s.ctx, "Process", cls)


def test_worker_ended_without_result_is_lost_with_error_txt_is_error(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    _fake_process(monkeypatch, s, None, -9)                   # killed: nothing written
    t = wait(s, s.submit({"z": 6, "settings": core.paper_settings()})["id"], 30)
    assert t["status"] == "lost" and t["error"] == "worker ended without a result (exit code -9)"
    _fake_process(monkeypatch, s, "error", 0)                 # run_try_safe recorded the failure
    t = wait(s, s.submit({"z": 6, "settings": _variant(1)})["id"], 30)
    assert t["status"] == "error" and t["error"] == "ValueError: bad tile"
    assert s.submit({"z": 6, "settings": core.paper_settings()})["existing"] is False   # a lost try is not reused
    s.pool.shutdown(wait=True)


def test_resume_reruns_tries_whose_workers_were_killed(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=4)
    s.close()
    gate = threading.Event()
    _fake_process(monkeypatch, s, None, 1, gate)              # every worker dies (the app job is killed)
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()                                          # submits; nothing has ended yet
    gate.set()
    for e in s.autorun_store.get(1)["stage1"]["tries"]:
        assert wait(s, e["id"], 30)["status"] == "lost"
    s.pool.shutdown(wait=True)
    s2 = Session({}, fake["align"], "src", None, workers=4)
    assert s2.autoruns()["runs"][0]["state"] == "interrupted"
    assert s2.resume_autorun({"id": 1}) == {"id": 1, "state": "stage1", "resubmit": 62}
    s2.close()
    s2.pool.shutdown(wait=True)


def test_close_marks_queued_tries_lost(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _block_runs(s)
    ids = [s.submit({"z": 6, "settings": _variant(i)})["id"] for i in range(1, 4)]
    _wait_started(started)
    s.close()
    st = {t["id"]: t for t in s.store.all()}
    assert st[ids[0]]["status"] == "running"
    assert [st[i]["status"] for i in ids[1:]] == ["lost", "lost"] and st[ids[1]]["error"]
    release.set()
    s.pool.shutdown(wait=True)
    assert [s.store.get(i)["status"] for i in ids] == ["done", "lost", "lost"]      # cancelled ones never ran


# ---- top-ten proposals and --autorun ----

def test_proposals_without_a_run_and_validation(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    out = s.proposals()
    assert out["run"] is None and out["proposals"] == [] and out["paper"] is None
    with pytest.raises(ValueError, match="n must be"):
        s.proposals(0)
    _close(s)


def test_proposals_fill_in_and_final_top_is_the_winner(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [5, 6]})
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    out = s.proposals(10)
    assert out["run"] == 1 and out["state"] == "done" and len(out["proposals"]) == 10
    top = out["proposals"][0]
    assert top["rank"] == 1 and top["is_winner"] and top["settings"] == run["winner"]["settings"]
    assert top["mean_broad"] == 6.5 and top["mean_damage"] == pytest.approx(0.1) and top["mean_stripe"] == 1.0
    assert [p["z"] for p in top["per_z"]] == [5.0, 6.0]
    assert out["paper"]["mean_broad"] == 10.0 and out["excluded_guard"] >= 1      # AR_BAD fails the guard
    assert AR_BAD not in str([p["diff"] for p in out["proposals"]])
    assert [p["mean_broad"] for p in out["proposals"]] == sorted(p["mean_broad"] for p in out["proposals"])
    assert len(s.proposals(3)["proposals"]) == 3
    _close(s)


def test_proposals_provisional_while_the_run_is_active(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()      # whole run may finish here; check the state field mirrors the run either way
    out = s.proposals()
    assert out["state"] == s.autoruns()["runs"][0]["state"]
    _close(s)


def test_proposals_compute_damage_without_self_lock(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "done")
    held, real = [], s._damage_of   # the damage lookup (stored value, or computed on demand)

    class OwnerLock:
        def __init__(self):
            self.l, self.owner = threading.Lock(), None

        def __enter__(self):
            self.l.acquire()
            self.owner = threading.get_ident()

        def __exit__(self, *a):
            self.owner = None
            self.l.release()
    s.lock = OwnerLock()

    def spy(t):
        held.append(s.lock.owner == threading.get_ident())
        return real(t)
    s._damage_of = spy
    assert s.proposals()["proposals"]
    assert held and not any(held)
    _close(s)


def test_proposals_http(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert call(port, "/api/proposals?n=5")["proposals"] == []
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/proposals?n=0")
        assert e.value.code == 400
    finally:
        srv.server_close()
        _close(s)


def test_autostart_starts_a_run_on_the_default_sections(fake, capsys, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    monkeypatch.setattr(s, "z_values", [5.0, 6.0])      # z 8 of the fixture has two tiles
    _scored_runs(s)
    assert s.autostart() == {"started": 1}
    run = s.autoruns()["runs"][0]
    assert run["zs"] == [6.0] and run["state"] == "search" and run["mode"] == "search"   # nearest z; search by default
    assert "autorun" in capsys.readouterr().out
    assert s.autostart() == {"active": 1}                          # an active run: nothing new
    assert len(s.autoruns()["runs"]) == 1
    _close(s)


def test_autostart_uses_the_paper_sections_when_present(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    monkeypatch.setattr(s, "z_values", [5760.0, 6000.0, 6100.0, 6240.0, 7000.0])
    monkeypatch.setattr(s, "z_set", set(s.z_values))
    assert s.default_autorun_zs() == [5760.0, 6000.0, 6240.0]
    monkeypatch.setattr(s, "z_values", [5000.0, 6001.0, 9000.0])
    assert s.default_autorun_zs() == [6001.0]       # each nearest to 5760, 6000, 6240
    _close(s)


def test_autostart_resumes_an_interrupted_run(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _scored_runs(s, block_after=2)
    s.autorun({"mode": "staged", "zs": [6]})
    s.autorun_step()
    _wait_started(started, 3)
    s.close()
    s.pool.shutdown(wait=False, cancel_futures=True)
    s2 = Session({}, fake["align"], "src", None, workers=2)
    _scored_runs(s2)
    assert s2.autoruns()["runs"][0]["state"] == "interrupted"
    release.set()
    assert s2.autostart() == {"resumed": 1}
    assert len(s2.autoruns()["runs"]) == 1
    _until(s2, lambda runs: runs[0]["state"] == "done")
    _close(s2)


def test_autostart_error_is_logged_not_fatal(fake, monkeypatch, capsys):
    s = Session({}, fake["align"], "src", None, workers=1)
    monkeypatch.setattr(s, "autorun", lambda req: (_ for _ in ()).throw(ValueError("boom")))
    out = s.autostart()
    assert "boom" in out["error"] and "boom" in capsys.readouterr().out
    assert s.autoruns()["autostart_error"] == out["error"]
    _close(s)


def test_main_autorun_option_starts_the_run(fake, monkeypatch):
    from hifiem_render import config
    from hifiem_render.tune import destripe_server as ds
    monkeypatch.setattr(config, "read_volume_config", lambda d: {})
    calls = []

    class Srv:
        server_address = ("h", 1)
        serve_forever = staticmethod(lambda: None)
        shutdown = staticmethod(lambda: None)
        server_close = staticmethod(lambda: None)
    monkeypatch.setattr(ds, "make_server", lambda s: Srv)
    monkeypatch.setattr(ds.Session, "autostart", lambda self, mode="search": calls.append(mode) or {})
    ds.main(["--align-dir", fake["align"], "--stack", "src"])
    assert calls == []
    ds.main(["--align-dir", fake["align"], "--stack", "src", "--autorun"])
    assert calls == ["search"]
    ds.main(["--align-dir", fake["align"], "--stack", "src", "--autorun", "--autorun-mode", "staged"])
    assert calls == ["search", "staged"]


# ---- mode "search": pattern search until convergence ----

def test_search_is_the_default_mode_dry_run_and_validation(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    assert s.info()["max_search_tries"] == 600
    d = s.autorun({"zs": [5, 6], "dry_run": True})
    assert d["mode"] == "search" and d["round0_tries"] == 124 and d["new_tries"] == 124
    assert d["max_tries"] == 600 and d["max_rounds"] == 8 and d["estimate_s"] == 31 * 200 and "id" not in d
    assert s.autorun({"zs": [5, 6], "dry_run": True, "mode": "staged"})["stage1_tries"] == 124
    with pytest.raises(ValueError, match="mode must be"):
        s.autorun({"zs": [6], "mode": "grid"})
    assert s.autoruns()["runs"] == []
    _close(s)


def test_search_run_advances_rounds_by_itself_and_converges(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    r = s.autorun({"zs": [6]})
    assert r["id"] == 1 and r["round0_tries"] == 62
    t0 = time.time()
    while s.autoruns()["runs"][0]["state"] != "done" and time.time() - t0 < 120:
        time.sleep(0.2)                                      # no autorun_step() here: the monitor does it
    run = s.autoruns()["runs"][0]
    assert run["state"] == "done" and run["mode"] == "search" and run["stop_rule"] == "converged"
    assert run["round"] >= 2 and run["active"] == [] and [x["round"] for x in run["rounds"]] == list(range(run["round"] + 1))
    assert run["rounds"][1]["decision"]["branch"] == "big"   # round 1: the three improving steps together
    w = run["winner"]
    assert w["stage"] == "search" and w["mean_broad"] == 6.5 and len(w["diff"]) == 3 and AR_BAD not in str(w)
    assert run["centre"]["diff"] == w["diff"] and run["centre"]["gain_vs_paper"] == pytest.approx(0.35)
    assert any("converged" in n for n in run["notes"])
    top = s.proposals(10)
    assert top["run"] == 1 and top["proposals"][0]["is_winner"] and top["proposals"][0]["settings"] == w["settings"]
    assert top["paper"]["mean_broad"] == 10.0 and top["excluded_guard"] >= 1
    tries = s.store.all()
    assert len({(t["z"], repr(t["settings"])) for t in tries}) == len(tries) == run["counts"]["search"]["total"]
    _close(s)


def test_search_reuses_a_finished_staged_run(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "done")
    n_staged = len(s.store.ids())
    assert s.autorun({"zs": [6], "dry_run": True})["new_tries"] == 0
    s.autorun({"zs": [6]})
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    rec = s.autorun_store.get(2)
    r0 = [e for e in rec["search"]["tries"] if e["item"] < 62]
    assert len(r0) == 62 and all(e["reused"] for e in r0)    # round 0 cost nothing
    assert run["winner"]["mean_broad"] == 6.5
    assert len(s.store.ids()) == n_staged + sum(not e["reused"] for e in rec["search"]["tries"])
    _close(s)


def test_search_stop_resume_keeps_recorded_rounds(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    s.close()                                                # steps are driven by hand
    started, release = _scored_runs(s, block_after=70)       # round 0 (62) and part of the next rounds finish
    s.autorun({"zs": [6]})
    t0 = time.time()
    while len(started) <= 70 and time.time() - t0 < 60:
        s.autorun_step()
        time.sleep(0.05)
    rec = s.autorun_store.get(1)
    k = rec["round"]
    assert k >= 1 and rec["rounds"][0]["decision"] is not None
    decided = json.dumps([r["decision"] for r in rec["rounds"][:k]], sort_keys=True)
    out = s.stop_autorun({"id": 1})
    assert s.autoruns()["runs"][0]["state"] == "stopped" and out["kept_shared"] == []
    r = s.resume_autorun({"id": 1})
    assert r["state"] == "search" and r["round"] == k
    release.set()
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    rec = s.autorun_store.get(1)
    assert json.dumps([x["decision"] for x in rec["rounds"][:k]], sort_keys=True) == decided
    assert run["stop_rule"] == "converged" and run["winner"]["mean_broad"] == 6.5
    s.pool.shutdown(wait=True)


def test_search_interrupted_on_restart_and_resumed_by_autostart(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    started, release = _scored_runs(s, block_after=5)
    s.autorun({"zs": [6]})
    s.autorun_step()
    _wait_started(started, 6)
    s.close()
    s.pool.shutdown(wait=False, cancel_futures=True)
    s2 = Session({}, fake["align"], "src", None, workers=2)
    _scored_runs(s2)
    assert s2.autoruns()["runs"][0]["state"] == "interrupted"
    release.set()
    assert s2.autostart() == {"resumed": 1}
    run = _until(s2, lambda runs: runs[0]["state"] == "done")[0]
    assert run["mode"] == "search" and run["stop_rule"] == "converged"
    _close(s2)


def test_autostart_mode_staged(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    monkeypatch.setattr(s, "z_values", [5.0, 6.0])
    _scored_runs(s)
    assert s.autostart(mode="staged") == {"started": 1}
    assert s.autoruns()["runs"][0]["state"] == "stage1" and s.autoruns()["runs"][0]["mode"] == "staged"
    _close(s)


def test_search_http(fake):
    s = Session({}, fake["align"], "src", None, workers=4)
    _scored_runs(s)
    srv = make_server(s, "127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            call(port, "/api/autorun", {"zs": [6], "mode": "nope"})
        assert e.value.code == 400
        assert call(port, "/api/autorun", {"zs": [6]})["id"] == 1
        t0 = time.time()
        while call(port, "/api/autoruns")["runs"][0]["state"] != "done" and time.time() - t0 < 120:
            time.sleep(0.3)
        run = call(port, "/api/autoruns")["runs"][0]
        assert run["mode"] == "search" and run["rounds"] and run["centre"]["score"] == 6.5
        assert call(port, "/api/proposals?n=3")["proposals"][0]["is_winner"]
    finally:
        srv.shutdown()
        srv.server_close()
        _close(s)


def test_crop_returns_spectra_and_keeps_its_outputs(fake):
    s = Session({}, fake["align"], "src", "cmp", workers=2)
    s.submit({"z": 6, "settings": core.paper_settings()})
    wait(s, 1)
    c = s.crop({"z": 6, "x0": 100, "y0": 50, "size": 128, "a": 1, "b": "compare"})
    assert {"raw", "a", "b", "removed", "a_stats", "b_stats", "removed_range"} <= set(c)
    for k in ("raw_fft", "a_fft", "b_fft", "removed_fft"):
        assert _png(__import__("base64").b64decode(c[k])).size == (128, 128), k
    assert not any(k.endswith("_fft_error") for k in c) and c["fft_range"][0] < c["fft_range"][1]
    c = s.crop({"z": 6, "x0": 100, "y0": 50, "size": 128})
    assert "raw_fft" in c and not {"a_fft", "b_fft", "removed_fft"} & set(c)
    s.pool.shutdown(wait=True)


def test_crop_spectrum_failure_is_reported_per_pane(fake, monkeypatch):
    from hifiem_render.tune import destripe_preview as dp
    s = Session({}, fake["align"], "src", "cmp", workers=2)
    s.submit({"z": 6, "settings": core.paper_settings()})
    wait(s, 1)
    real = dp.spectrum
    calls = []
    def flaky(a):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(a)
    monkeypatch.setattr(dp, "spectrum", flaky)
    c = s.crop({"z": 6, "x0": 0, "y0": 0, "size": 64, "a": 1})
    assert c["raw_fft"] and "a_fft" not in c and "boom" in c["a_fft_error"] and c["removed_fft"] and c["raw"] and c["a"]
    s.pool.shutdown(wait=True)


# ---- validate the winner on more sections ----

def _vscored(s, gate=None, worse_at=None, damage_at=None):
    """Instant fake tries like _scored_runs; tries at z != 6 wait for the gate event (when given), the winner-like
    (non-paper) settings are worse (broad 11) at worse_at and have damage 0.5 at damage_at."""
    def fake_run(tid, image_path, min_x, settings):
        z = s.store.get(tid)["z"]
        s.store.set_status(tid, "running")
        if gate is not None and z != 6.0:
            gate.wait(60)
        broad, dmg = _ar_score(settings)
        if core.settings_diff(settings) and z == worse_at:
            broad = 11.0
        if core.settings_diff(settings) and z == damage_at:
            dmg = 0.5
        core.write_json_atomic(s.store.path(tid, "stats.json"), _ar_stats(broad, dmg))
        s.store.set_status(tid, "done")
    s._run_try = fake_run


def _vsession(fake, monkeypatch, **kw):
    monkeypatch.setattr(ar, "KEEP_OUT", 0.0)     # the fixture's sections are 1 apart
    return Session({}, fake["align"], "src", None, workers=4, validate_z_min=5.0, validate_z_max=7.0, **kw)


def test_server_validation_options_and_zs_snap_to_one_tile_sections(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    assert (s.validate_z_min, s.validate_z_max) == (4243.0, 8460.0)
    s2 = _vsession(fake, monkeypatch)
    assert s2.validation_zs({"zs": [6.0]}) == [5.0, 6.0, 7.0]
    monkeypatch.setattr(ar, "KEEP_OUT", 0.5)
    assert s2.validation_zs({"zs": [6.0]}) == [5.0, 7.0]                   # the ones near the tuning z 6 move off it
    zs = Session({}, fake["align"], "src", None, workers=1, validate_z_min=5.0, validate_z_max=8.0)
    monkeypatch.setattr(ar, "KEEP_OUT", 0.0)
    assert 8.0 not in zs.validation_zs({"zs": [99.0]})                     # z 8 has 2 tiles: nearest valid z instead
    assert set(zs.validation_zs({"zs": [99.0]})) == {5.0, 6.0, 7.0}
    for x in (s, s2, zs):
        _close(x)


def test_validation_runs_after_the_search_and_ends_done(fake, monkeypatch):
    s = _vsession(fake, monkeypatch)
    gate = threading.Event()
    _vscored(s, gate=gate)
    s.autorun({"zs": [6]})
    runs = _until(s, lambda runs: runs[0]["state"] == "validate")
    run = runs[0]
    assert run["winner"] is not None and run["validation"]["zs"] == [5.0, 6.0, 7.0]
    assert run["counts"]["validate"]["total"] == 6 and run["counts"]["validate"]["done"] == 2   # z 6: paper, winner
    assert [r["verdict"] for r in run["validation"]["rows"]] == [None, "ok", None]
    gate.set()
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    v = run["validation"]
    assert [r["verdict"] for r in v["rows"]] == ["ok"] * 3 and v["counts"] == {"ok": 3, "worse": 0, "fail": 0, "error": 0}
    assert v["rows"][0]["gain_broad"] == pytest.approx(0.35) and v["summary"]["adverse"] == 0
    assert not any("adverse" in n for n in run["notes"]) and run["counts"]["validate"]["done"] == 6
    r = v["rows"][0]
    assert s.store.get(r["paper_try"])["settings"] == core.paper_settings()
    assert s.store.get(r["winner_try"])["settings"] == run["winner"]["settings"] and s.store.get(r["winner_try"])["z"] == 5.0
    assert s.proposals(3)["validation_warning"] is None
    assert any(c["z"] == 5.0 for c in s.gallery("5")["cards"])         # a validation try has its gallery card
    _close(s)


def test_validation_adverse_verdicts_note_and_proposals_warning(fake, monkeypatch):
    s = _vsession(fake, monkeypatch)
    _vscored(s, worse_at=7.0, damage_at=5.0)
    s.autorun({"zs": [6]})
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    assert [r["verdict"] for r in run["validation"]["rows"]] == ["fail", "ok", "worse"]
    assert run["validation"]["summary"]["adverse"] == 2 and run["validation"]["summary"]["worst"]["z"] == 7.0
    assert "winner has adverse effects on 2 sections" in run["notes"]
    out = s.proposals(3)
    assert out["validation_warning"] == 2 and out["proposals"][0]["is_winner"]
    _close(s)


def test_validation_stop_resume_and_interrupted_restart(fake, monkeypatch):
    s = _vsession(fake, monkeypatch)
    gate = threading.Event()
    _vscored(s, gate=gate)
    s.autorun({"zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "validate")
    out = s.stop_autorun({"id": 1})
    assert len(out["cancelled"]) + len(out["kept_shared"]) <= 4
    assert s.autoruns()["runs"][0]["state"] == "stopped"
    r = s.resume_autorun({"id": 1})
    assert r["state"] == "validate" and r["id"] == 1
    s.close()
    gate.set()
    s.pool.shutdown(wait=True, cancel_futures=True)
    s2 = _vsession(fake, monkeypatch)
    _vscored(s2)
    assert s2.autoruns()["runs"][0]["state"] == "interrupted"
    assert s2.resume_autorun({"id": 1})["state"] == "validate"
    run = _until(s2, lambda runs: runs[0]["state"] == "done")[0]
    assert run["validation"]["counts"]["ok"] == 3
    _close(s2)


def test_a_done_run_is_not_retro_validated_and_loads(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=4, validate_z_min=5.0, validate_z_max=7.0)
    _scored_runs(s)
    s.autorun({"mode": "staged", "zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "done")
    rec = s.autorun_store.get(1)
    for k in ("validate", "validation"):
        rec.pop(k, None)
    rec["state"] = "done"
    s.autorun_store.put(rec)
    n = len(s.store.ids())
    s2 = Session({}, fake["align"], "src", None, workers=4)
    s2.autorun_step()
    run = s2.autoruns()["runs"][0]
    assert run["state"] == "done" and run["validation"] is None and len(s2.store.ids()) == n
    assert s2.proposals()["validation_warning"] is None
    _close(s)
    _close(s2)


def test_validation_with_a_stack_without_usable_sections_ends_done_with_a_note(fake, monkeypatch):
    s = _vsession(fake, monkeypatch)
    _vscored(s)
    monkeypatch.setattr(s, "validation_zs", lambda rec: [])
    s.autorun({"zs": [6]})
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    assert run["validation"] is None and any("validation skipped" in n for n in run["notes"])
    _close(s)


def test_validation_status_line_data_and_page_static():
    from hifiem_render.tune.destripe_server import STATIC
    page = open(os.path.join(STATIC, "destripe.html")).read()
    for needle in ('"validate"', "validating ", "Validation", "data-vshow", "validation_warning", "winner has adverse",
                   'class="validation"', "adverse effects"):
        assert needle in page, needle
    assert page.count("setTimeout(pollTries") == 1 and page.count("setInterval") == 1


# ---- local (row-block) scores: on demand, tables, objective ----

class _OwnerLock:   # a Lock that knows which thread holds it
    def __init__(self):
        self.l, self.owner = threading.Lock(), None

    def __enter__(self):
        self.l.acquire()
        self.owner = threading.get_ident()

    def __exit__(self, *a):
        self.owner = None
        self.l.release()


def test_local_on_demand_written_back_computed_once_without_lock(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    tid = _fake_try(s, 5, core.paper_settings(), "cols", 1)          # an old try: no local scores
    raw_rng = core.raw_range(fake["raw"], MIN_X)
    assert raw_rng != core.raw_range(np.load(s.store.path(tid, "result.npy")), MIN_X)   # the result's own range differs
    want = core.local_scores(np.load(s.store.path(tid, "result.npy")), MIN_X, raw_rng)   # scored in raw units
    s._image("src", 5.0)
    s.lock = _OwnerLock()
    calls, free, real = [], [], core.local_scores

    def slow(*a, **k):
        free.append(s.lock.owner != threading.get_ident())
        calls.append(1)
        time.sleep(0.4)
        return real(*a, **k)
    monkeypatch.setattr(core, "local_scores", slow)
    out = []
    ths = [threading.Thread(target=lambda: out.append(s.local(tid))) for _ in range(5)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(calls) == 1 and free == [True] and out == [want] * 5
    st = core.read_json(s.store.path(tid, "stats.json"))
    assert st["local_v"] == 2 and {k: st[k] for k in core.LOCAL_KEYS} == want and st["broad"] == 4.0
    s.store.add_stats(tid, local_v=1, local_stripe=-1.0)            # v1 (the result's own range) is recomputed
    assert s.local(tid) == want and len(calls) == 2
    assert s.local(tid) == want and len(calls) == 2                 # current: read, not computed
    with pytest.raises(ValueError, match="is queued"):
        s.local(s.store.new(5.0, _variant(9)))
    s.pool.shutdown(wait=True)


def test_gallery_top_and_tries_show_local_scores_and_sort_by_local(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)        # broad 4
    a = _fake_try(s, 5, _variant(1), "good", 2)                        # broad 3
    b = _fake_try(s, 5, _variant(2), "good", 3)                        # broad 2
    lone = _fake_try(s, 6, _variant(3), "good", 4)                     # no local scores yet
    for tid, v in ((paper, 1.0), (a, 2.0), (b, 3.0)):                  # local order is the reverse of broad
        s.store.add_stats(tid, local_stripe=v, local_broad=v / 2, local_stripe_p90=v, local_v=core.LOCAL_VERSION)
    g = s.gallery("all")["cards"]
    assert [c["id"] for c in g] == [paper, a, b, lone]                 # z, then local ascending
    byid = {c["id"]: c for c in g}
    assert (byid[a]["local_stripe"], byid[a]["local_broad"], byid[a]["local"]) == (2.0, 1.0, 3.0)
    want = core.local_scores(np.load(s.store.path(lone, "result.npy")), MIN_X, core.raw_range(fake["raw"], MIN_X))
    assert byid[lone]["local_stripe"] == want["local_stripe"] and "error" not in byid[lone]   # computed on demand
    assert [c["id"] for c in s.top(5, 10)["tries"]] == [paper, a, b]  # best local first
    t = {x["id"]: x for x in s.tries()["tries"]}
    assert (t[a]["local_stripe"], t[a]["local_broad"]) == (2.0, 1.0) and t[a]["broad"] == 3.0
    s.store.add_stats(b, local_v=1)
    assert s.tries()["tries"][b - 1]["local_stripe"] is None           # an older definition is not shown
    s.pool.shutdown(wait=True)


def test_gallery_card_of_a_try_whose_local_fails(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    paper = _fake_try(s, 5, core.paper_settings(), "cols", 1)
    gone = _fake_try(s, 5, _variant(1), "good", 2)
    os.remove(s.store.path(gone, "result.npy"))
    byid = {c["id"]: c for c in s.gallery("5")["cards"]}
    assert byid[gone]["local"] is None and byid[gone]["error"] and byid[paper]["local"] is not None
    assert [c["id"] for c in s.gallery("5")["cards"]] == [paper, gone]  # no local score: last
    assert [c["id"] for c in s.top(5, 10)["tries"]] == [paper]
    s.pool.shutdown(wait=True)


def test_stage_stats_compute_local_on_demand_for_reused_old_tries(fake):
    s = Session({}, fake["align"], "src", None, workers=1)
    p = _fake_try(s, 5, core.paper_settings(), "cols", 1)              # a round-0 try made before local scores
    rec = ar.new_search_record([5.0], ar.stage1_items())
    assert (rec["search"]["tries"][0]["item"], rec["search"]["tries"][0]["z"]) == (0, 5.0)
    rec["search"]["tries"][0]["id"] = p
    st = s._stage_stats(rec, "search", {t["id"]: t for t in s.store.all()})[(0, 5.0)]
    want = core.local_scores(np.load(s.store.path(p, "result.npy")), MIN_X, core.raw_range(fake["raw"], MIN_X))
    assert (st["local_stripe"], st["local_broad"]) == (want["local_stripe"], want["local_broad"])
    assert core.read_json(s.store.path(p, "stats.json"))["local_v"] == 2
    s.pool.shutdown(wait=True)


def test_autorun_new_runs_use_the_local_objective(fake):
    s = Session({}, fake["align"], "src", None, workers=4)

    def fake_run(tid, image_path, min_x, settings):   # broad gains as _ar_score; local gains only from adjust_beta
        s.store.set_status(tid, "running")
        broad, dmg = _ar_score(settings)
        lb = 10.0 - (1.0 if "adjust_beta False" in core.settings_diff(settings) else 0.0)
        core.write_json_atomic(s.store.path(tid, "stats.json"), _ar_stats(broad, dmg, lb))
        s.store.set_status(tid, "done")
    s._run_try = fake_run
    s.autorun({"mode": "staged", "zs": [6]})
    run = _until(s, lambda runs: runs[0]["state"] == "done")[0]
    assert s.autorun_store.get(1)["objective"] == "local" and run["objective"] == "local"
    w = run["winner"]
    assert run["stage2_skipped"] and w["label"] == "adjust_beta false" and w["mean_score"] == 9.0
    assert w["per_z"][0]["local_broad"] == 9.0 and w["per_z"][0]["local_stripe"] == 0.0
    out = s.proposals(3)
    assert out["objective"] == "local" and out["proposals"][0]["is_winner"]
    assert out["proposals"][0]["mean_local_broad"] == 9.0 and out["paper"]["mean_score"] == 10.0
    _close(s)


def test_an_old_broad_record_loads_and_displays_by_broad(fake):
    s = Session({}, fake["align"], "src", None, workers=4)

    def fake_run(tid, image_path, min_x, settings):   # local is the reverse of broad: nothing improves on local
        s.store.set_status(tid, "running")
        broad, dmg = _ar_score(settings)
        core.write_json_atomic(s.store.path(tid, "stats.json"), _ar_stats(broad, dmg, 20.0 - broad))
        s.store.set_status(tid, "done")
    s._run_try = fake_run
    s.autorun({"mode": "staged", "zs": [6]})
    _until(s, lambda runs: runs[0]["state"] == "done")
    rec = s.autorun_store.get(1)
    rec.pop("objective")                               # as written before local scores
    s.autorun_store.put(rec)
    s2 = Session({}, fake["align"], "src", None, workers=4)
    run = s2.autoruns()["runs"][0]
    assert run["objective"] == "broad" and run["winner"] == rec["winner"]   # not re-ranked
    out = s2.proposals(5)
    assert out["objective"] == "broad" and out["proposals"][0]["mean_broad"] == 8.0
    assert [p["mean_broad"] for p in out["proposals"]] == sorted(p["mean_broad"] for p in out["proposals"])
    _close(s)
    _close(s2)


# ---- fix round 2: gallery fast path, background warm-up, image cache ----

def test_gallery_and_top_with_current_stats_take_no_per_card_lookup(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    ids = [_fake_try(s, 5, core.paper_settings() if i == 0 else _variant(i), "good", i) for i in range(5)]
    for tid in ids:
        s.damage(tid)
        s.local(tid)                                           # every try now has current damage and local scores
    calls = {"done_try": 0, "listdir": 0}
    real_done, real_ls = s._done_try, core.os.listdir
    monkeypatch.setattr(s, "_done_try", lambda *a, **k: calls.__setitem__("done_try", calls["done_try"] + 1) or real_done(*a, **k))
    monkeypatch.setattr(core.os, "listdir", lambda *a: calls.__setitem__("listdir", calls["listdir"] + 1) or real_ls(*a))
    cards = s.gallery("5")["cards"]
    assert len(cards) == 5 and all(c["local"] is not None and c["damage"] is not None for c in cards)
    assert calls == {"done_try": 0, "listdir": 1}             # one store listing per call, nothing per card
    s.top(5, 10)
    assert calls == {"done_try": 0, "listdir": 2}
    s.pool.shutdown(wait=True)


def test_warm_up_fills_missing_scores_by_z_and_stops_on_close(fake, monkeypatch):
    s = Session({}, fake["align"], "src", None, workers=1)
    ids = [_fake_try(s, z, _variant(i), "good", i) for i, z in enumerate((6, 5, 6, 5))]   # no damage, no local
    _close(s)
    s2 = Session({}, fake["align"], "src", None, workers=1)
    s2.warm.join(60)
    assert not s2.warm.is_alive()
    for tid in ids:
        st = core.read_json(s2.store.path(tid, "stats.json"))
        assert core.current_local(st) is not None and core.current_damage(st) is not None, tid
    _close(s2)
    for tid in ids:                                            # v1 local scores (own range): warmed again, but slowly
        core.TryStore(s2.store.root).add_stats(tid, local_v=1)
    real, order = core.local_scores, []

    def slow(*a, **k):
        time.sleep(0.5)
        return real(*a, **k)
    monkeypatch.setattr(core, "local_scores", slow)
    real_local = Session.local
    monkeypatch.setattr(Session, "local", lambda self, tid: order.append(self.store.get(tid)["z"]) or real_local(self, tid))
    s3 = Session({}, fake["align"], "src", None, workers=1)
    time.sleep(0.2)
    t0 = time.time()
    s3.close()
    assert not s3.warm.is_alive() and time.time() - t0 < 2.0   # stops after the try in progress
    left = sum(core.current_local(core.read_json(s3.store.path(t, "stats.json"))) is None for t in ids)
    assert left >= 2 and order == sorted(order)                # not finished; tries visited by z
    s3.pool.shutdown(wait=True)


def test_image_cache_holds_eight_tiles():
    from hifiem_render.tune import destripe_server as ds
    assert ds.MAX_IMAGES == 8
