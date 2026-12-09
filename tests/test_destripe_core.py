import copy
import json
import os

import h5py
import numpy as np
import pytest

from hifiem_render.destripe import destripe_tile
from hifiem_render.hifiem import DEBAND
from hifiem_render.tune import destripe_core as core

H, W, MIN_X = 256, 512, 20


def synthetic_raw(seed=1, broad=True):
    """uint16 tile with thin column stripes (per-column offsets) and, optionally, one broad soft band."""
    rng = np.random.default_rng(seed)
    x = np.arange(W)
    img = 30000 + rng.normal(0, 200, (H, W)) + rng.normal(0, 150, W)[None, :]
    if broad:
        img = img + 400 * np.exp(-((x - 300) / 25.0) ** 2)[None, :]
    return np.clip(np.rint(img), 1, 65535).astype(np.uint16)


def write_h5(path, raw):
    c0 = (32768 - raw.astype(np.int32)).astype(np.int16)
    with h5py.File(path, "w") as f:
        f.create_dataset("/0-0-0/c0", data=c0)
    return f"{path}?dataSet=/0-0-0/c0"


def test_paper_settings_validate_unchanged():
    assert core.validate_settings(core.paper_settings()) == DEBAND
    p = core.paper_settings()
    p["destripe"][0]["bands_len"] = 7
    assert DEBAND["destripe"][0]["bands_len"] == 161      # a deep copy


@pytest.mark.parametrize("change, msg", [
    (lambda s: s.update(extra=1), "exactly the keys"),
    (lambda s: s.update(direction="horizontal"), "direction"),
    (lambda s: s.update(scales=5), "scales"),
    (lambda s: s.update(adjust_beta="yes"), "adjust_beta"),
    (lambda s: s["details"].pop("mul"), "details must have"),
    (lambda s: s["details"].update(len=188), "details.len"),
    (lambda s: s["details"].update(start=0), "details.start"),
    (lambda s: s["details"].update(mul=float("nan")), "details.mul"),
    (lambda s: s["destripe"].pop(), "list of 6"),
    (lambda s: s["destripe"][4].update(bands_len=250), "scale 5 bands_len"),
    (lambda s: s["destripe"][4].update(bands_len=float("inf")), "scale 5 bands_len"),
    (lambda s: s["destripe"][4].update(mask_len=301), "scale 5 mask_len must be smaller"),
    (lambda s: s["destripe"][1].update(max_angle=0), "scale 2 max_angle"),
    (lambda s: s["destripe"][1].update(max_ratio=1.5), "scale 2 max_ratio"),
    (lambda s: s["destripe"][1].update(max_ratio=True), "scale 2 max_ratio"),
    (lambda s: s["destripe"][0].update(thresh_mul=11), "scale 1 thresh_mul"),
    (lambda s: s["destripe"][1].update(thresh_mul=1.0), "scale 2 must have"),
    (lambda s: s["destripe"][2].update(method="median"), "scale 3 method"),
])
def test_validate_rejects(change, msg):
    s = core.paper_settings()
    change(s)
    with pytest.raises(ValueError, match=msg):
        core.validate_settings(s)


def test_validate_accepts_changed_values():
    s = core.paper_settings()
    s["destripe"][4]["bands_len"], s["destripe"][5]["bands_len"] = 301, 401
    s["details"]["len"] = 251
    out = core.validate_settings(json.loads(json.dumps(s)))
    assert out["destripe"][5]["bands_len"] == 401 and out["details"]["len"] == 251


def test_settings_diff():
    assert core.settings_diff(core.paper_settings()) == []
    s = core.paper_settings()
    s["destripe"][4]["bands_len"] = 301
    s["adjust_beta"] = False
    assert core.settings_diff(s) == ["adjust_beta False", "scale 5 bands_len 301"]


def test_raw_tile_is_32768_minus_c0(tmp_path):
    raw = synthetic_raw()
    url = write_h5(str(tmp_path / "t.h5"), raw)
    out = core.raw_tile(url)
    assert out.dtype == np.uint16 and np.array_equal(out, raw)
    with pytest.raises(ValueError, match="not an h5 tile"):
        core.raw_tile(str(tmp_path / "t.png"))


def test_profile_stats_scores():
    flat = synthetic_raw(broad=False)
    banded = synthetic_raw(broad=True)
    sf, sb = core.profile_stats(flat, MIN_X), core.profile_stats(banded, MIN_X)
    assert sb["broad"] > 2 * sf["broad"]
    assert sf["stripe"] > 0 and sf["min_x"] == MIN_X and sf["step"] == 1
    assert len(sf["profile"]) == W - MIN_X == len(sf["broad_profile"])
    smooth = np.full((H, W), 30000, np.uint16)
    assert core.profile_stats(smooth, MIN_X)["stripe"] == 0.0
    wide = np.tile(synthetic_raw()[:4], (1, 10))           # 5120 columns -> pooled to <= 2048 points
    s = core.profile_stats(wide, 0)
    assert s["step"] == 3 and len(s["profile"]) <= 2048


def test_display_range():
    lo, hi = core.display_range(synthetic_raw(), MIN_X)
    assert 25000 < lo < hi < 35000
    assert core.display_range(np.full((4, 4), 7, np.uint16), 0) == (7.0, 8.0)


def test_write_json_atomic(tmp_path):
    p = str(tmp_path / "a.json")
    core.write_json_atomic(p, {"x": 1})
    core.write_json_atomic(p, {"x": 2})
    assert core.read_json(p) == {"x": 2} and os.listdir(tmp_path) == ["a.json"]


def test_try_store(tmp_path):
    st = core.TryStore(str(tmp_path / "store"))
    s = core.paper_settings()
    a = st.new(6000.0, s)
    b = st.new(6000.0, dict(s, adjust_beta=False))
    assert (a, b) == (1, 2) and st.ids() == [1, 2]
    assert st.find(6000.0, s) == 1 and st.find(5000.0, s) is None
    st.set_status(1, "done")
    st.set_status(2, "error", "boom")
    assert st.get(2)["error"] == "boom" and st.find(6000.0, dict(s, adjust_beta=False)) is None
    c = st.new(6000.0, s | {"scales": 6})
    assert c == 3 and st.get(3)["status"] == "queued"
    core.TryStore(st.root).mark_lost()
    assert [t["status"] for t in st.all()] == ["done", "error", "lost"]
    core.write_json_atomic(st.path(1, "stats.json"), {"stripe": 1.0})
    assert st.get(1)["stats"] == {"stripe": 1.0}


def test_run_try_matches_destripe_tile(tmp_path):
    raw = synthetic_raw()
    url = write_h5(str(tmp_path / "t.h5"), raw)
    d = tmp_path / "try"
    d.mkdir()
    core.run_try_safe(str(d), url, MIN_X, core.paper_settings())
    out = np.load(d / "result.npy")
    assert np.array_equal(out, destripe_tile(raw, MIN_X, DEBAND))
    stats = json.load(open(d / "stats.json"))
    assert stats["seconds"] >= 0 and stats["stripe"] < core.profile_stats(raw, MIN_X)["stripe"]
    assert not (d / "error.txt").exists()


def test_run_try_safe_writes_error(tmp_path):
    d = tmp_path / "try"
    d.mkdir()
    core.run_try_safe(str(d), str(tmp_path / "missing.h5") + "?dataSet=/c0", MIN_X, core.paper_settings())
    assert "Error" in (d / "error.txt").read_text() and not (d / "stats.json").exists()


def test_mark_lost_keeps_finished_try_done(tmp_path):
    st = core.TryStore(str(tmp_path / "store"))
    a = st.new(6000.0, core.paper_settings())
    b = st.new(6001.0, core.paper_settings())
    core.write_json_atomic(st.path(a, "stats.json"), {"stripe": 1.0})   # worker finished, status not yet updated
    st.set_status(b, "running")
    st.mark_lost()
    assert [t["status"] for t in st.all()] == ["done", "lost"]


def test_done_stats_are_read_once(tmp_path, monkeypatch):
    st = core.TryStore(str(tmp_path / "store"))
    a = st.new(6000.0, core.paper_settings())
    core.write_json_atomic(st.path(a, "stats.json"), {"stripe": 1.0})
    reads = []
    real = core.read_json
    monkeypatch.setattr(core, "read_json", lambda p: reads.append(p) or real(p))
    assert st.get(a)["stats"] == {"stripe": 1.0}          # status queued: not cached
    st.set_status(a, "done")
    for _ in range(3):
        assert st.get(a)["stats"] == {"stripe": 1.0}
    assert sum(p.endswith("stats.json") for p in reads) == 2   # once while queued, once when first done


def test_set_status_records_started_and_finished(tmp_path):
    st = core.TryStore(str(tmp_path / "store"))
    s = core.paper_settings()
    a, b, c = st.new(1.0, s), st.new(2.0, s), st.new(3.0, s)
    assert "started" not in st.get(a) and "finished" not in st.get(a)
    st.set_status(a, "running")
    t = st.get(a)
    assert len(t["started"]) == 19 and "finished" not in t
    t["started"] = "2000-01-01T00:00:00"
    core.write_json_atomic(st.path(a, "settings.json"), t)
    st.set_status(a, "running")
    assert st.get(a)["started"] == "2000-01-01T00:00:00"   # never overwritten
    st.set_status(a, "done")
    assert len(st.get(a)["finished"]) == 19 and st.get(a)["started"] == "2000-01-01T00:00:00"
    st.set_status(b, "running"); st.set_status(b, "error", "boom")
    assert "finished" in st.get(b)
    st.set_status(c, "running")
    st.mark_lost()
    assert "finished" in st.get(c) and st.get(c)["status"] == "lost"


def test_mark_lost_done_if_stats_sets_finished(tmp_path):
    st = core.TryStore(str(tmp_path / "store"))
    a = st.new(1.0, core.paper_settings())
    st.set_status(a, "running")
    core.write_json_atomic(st.path(a, "stats.json"), {"stripe": 1.0})
    st.mark_lost()
    t = st.get(a)
    assert t["status"] == "done" and len(t["finished"]) == 19


def test_set_status_cancelled_records_finished(tmp_path):
    st = core.TryStore(str(tmp_path))
    a = st.new(1.0, {"x": 1})
    st.set_status(a, "cancelled")
    t = st.get(a)
    assert t["status"] == "cancelled" and len(t["finished"]) == 19 and "started" not in t
    assert st.find(1.0, {"x": 1}) is None   # a cancelled try is not reused
    st.mark_lost()
    assert st.get(a)["status"] == "cancelled"


def _rn(seed, shape=(H, W)):
    return np.random.default_rng(seed).normal(0, 100, shape)


def test_damage_pure_columns_is_zero_noise_is_one_mixed_between():
    raw = 30000 + _rn(1)
    cols = _rn(2, (1, W))
    assert core.damage_score(raw, raw - cols, MIN_X) == pytest.approx(0.0, abs=1e-9)
    noise = _rn(3)
    d_noise = core.damage_score(raw, raw - noise, MIN_X)
    assert 0.98 < d_noise <= 1.0
    d_mix = core.damage_score(raw, raw - (cols + noise), MIN_X)
    assert 0.1 < d_mix < 0.98
    assert d_mix == round(d_mix, 4)


def test_damage_ignores_columns_below_min_x_and_chunking():
    raw = 30000 + _rn(1)
    out = raw - _rn(3)
    bad = out.copy()
    bad[:, :MIN_X] += 1e6
    assert core.damage_score(raw, bad, MIN_X) == core.damage_score(raw, out, MIN_X)
    assert core.damage_score(raw, out, MIN_X, chunk=7) == pytest.approx(core.damage_score(raw, out, MIN_X, chunk=512), abs=1e-4)


def test_guard_verdict():
    assert core.GUARD_FACTOR == 1.2
    assert core.guard_verdict(0.12, 0.1) == "pass"
    assert core.guard_verdict(0.1200001, 0.1) == "fail"
    assert core.guard_verdict(0.5, None) == "unknown"
    assert core.guard_verdict(0.0, 0.0) == "unknown"   # a paper try that removed only column-shaped stuff: no usable bar
    assert core.guard_verdict(0.001, 0.0) == "unknown"
    assert core.guard_verdict(None, 0.1) == "unknown"


def test_paper_try_ids_picks_done_paper_try_per_z():
    paper = core.paper_settings()
    other = core.paper_settings()
    other["adjust_beta"] = not other["adjust_beta"]
    t = lambda i, z, s, st="done": {"id": i, "z": z, "settings": s, "status": st}
    tries = [t(1, 5.0, other), t(2, 5.0, paper, "error"), t(3, 5.0, paper), t(4, 5.0, paper), t(5, 6.0, other)]
    assert core.paper_try_ids(tries) == {5.0: 3}


def test_store_add_stats_atomic_and_cached(tmp_path):
    st = core.TryStore(str(tmp_path))
    tid = st.new(5.0, core.paper_settings())
    core.write_json_atomic(st.path(tid, "stats.json"), {"stripe": 1.0})
    st.set_status(tid, "done")
    assert "damage" not in st.get(tid)["stats"]
    st.add_stats(tid, damage=0.25)
    assert st.get(tid)["stats"]["damage"] == 0.25
    assert core.read_json(st.path(tid, "stats.json")) == {"stripe": 1.0, "damage": 0.25}
    assert not [n for n in os.listdir(st.path(tid)) if n.startswith(".tmp_")]


def test_run_try_records_damage(tmp_path):
    raw = synthetic_raw()
    url = write_h5(str(tmp_path / "t.h5"), raw)
    d = tmp_path / "try"
    d.mkdir()
    core.run_try_safe(str(d), url, MIN_X, core.paper_settings())
    s = core.read_json(str(d / "stats.json"))
    out = np.load(str(d / "result.npy"))
    assert s["damage"] == core.damage_score(core.raw_tile(url), out, MIN_X) and s["damage_v"] == 2
    assert 0 <= s["damage"] < 1


def _stripes(rows, period, seed=5):
    """Stripe image (rows x W) whose per-column pattern changes every `period` rows."""
    rng = np.random.default_rng(seed)
    pats = rng.normal(0, 100, (-(-rows // period), W))
    return np.repeat(pats, period, axis=0)[:rows]


def test_damage_blocks_constants_and_version():
    assert core.DAMAGE_BLOCK_ROWS == 256 and core.DAMAGE_VERSION == 2


def test_damage_blocks_stripes_that_change_every_block_are_column_shaped():
    raw = 30000 + _rn(1, (768, W))
    assert core.damage_score(raw, raw - _stripes(768, 256), MIN_X) == pytest.approx(0.0, abs=1e-6)
    assert core.damage_score(raw, raw - _stripes(768, 768), MIN_X) == pytest.approx(0.0, abs=1e-6)   # full height
    assert core.damage_score(raw, raw - _rn(3, (768, W)), MIN_X) > 0.98                                # noise


def test_damage_blocks_stripes_changing_every_100_rows_are_damage():
    raw = 30000 + _rn(1, (768, W))
    assert core.damage_score(raw, raw - _stripes(768, 100), MIN_X) > 0.2


def test_damage_blocks_partial_block_dropped_and_short_tile_is_one_block():
    raw = 30000 + _rn(1, (600, W))
    out = raw - _stripes(600, 256) - _rn(3, (600, W))
    junk = out.copy()
    junk[512:] += 1e6                       # the last 88 rows are a partial block: ignored
    assert core.damage_score(raw, junk, MIN_X) == core.damage_score(raw, out, MIN_X)
    short = 30000 + _rn(1, (100, W))
    assert core.damage_score(short, short - _stripes(100, 100), MIN_X) == pytest.approx(0.0, abs=1e-6)
    assert core.damage_score(short, short - _rn(3, (100, W)), MIN_X) > 0.9


def test_damage_blocks_chunked_equals_full():
    raw = 30000 + _rn(1, (768, W))
    out = raw - _stripes(768, 100) - _rn(3, (768, W))
    assert core.damage_score(raw, out, MIN_X, chunk=7) == pytest.approx(core.damage_score(raw, out, MIN_X, chunk=4096), abs=1e-4)


# ---- local (row-block) stripe and broad scores ----

def _ref_local(img, min_x, rng, block):
    """checks/check_local_stripe.py scores(img, min_x, rng, block), rng the raw tile's p1-p99 range."""
    from scipy.ndimage import uniform_filter1d
    v = img[:, min_x:].astype(np.float64)
    n = v.shape[0] // block * block
    p = v[:n].reshape(-1, block, v.shape[1]).mean(axis=1)
    p = 1e3 * (p - p.mean(axis=1, keepdims=True)) / rng
    b51 = uniform_filter1d(p, 51, axis=1, mode="reflect")
    b501 = uniform_filter1d(p, 501, axis=1, mode="reflect")
    s = np.sqrt(((p - b51) ** 2).mean(axis=1))
    b = np.sqrt(((b51 - b501) ** 2).mean(axis=1))
    return np.sqrt((s ** 2).mean()), np.sqrt((b ** 2).mean()), np.percentile(s, 90)


def _raw_rng(raw):
    lo, hi = np.percentile(raw[:, MIN_X:], (1, 99))
    return max(float(hi - lo), 1e-9)


def _local(img, raw=None):
    """Local scores of img in units of raw's range (img itself when it is the raw tile)."""
    return core.local_scores(img, MIN_X, core.raw_range(img if raw is None else raw, MIN_X))


def test_local_constants():
    assert core.LOCAL_BLOCK_ROWS == 256 and core.LOCAL_VERSION == 2


def test_raw_range_is_p1_p99_right_of_min_x():
    raw = 30000 + _rn(1, (512, W))
    raw[:, :MIN_X] = 0                              # left of min_x: not counted
    assert core.raw_range(raw, MIN_X) == pytest.approx(_raw_rng(raw))
    assert core.raw_range(np.full((8, W), 7.0), MIN_X) == 1e-9


def test_local_scores_of_a_try_match_the_check_script_in_raw_units():
    raw = 30000 + _rn(1, (1024, W)) + _stripes(1024, 256)
    out = 0.5 * (raw - 0.8 * _stripes(1024, 256)) + 1000     # a result with a different range than raw
    rng = _raw_rng(raw)
    got = core.local_scores(out, MIN_X, core.raw_range(raw, MIN_X))
    s, b, p90 = _ref_local(out, MIN_X, rng, 256)
    assert set(got) == {"local_stripe", "local_broad", "local_stripe_p90"}
    assert got["local_stripe"] == pytest.approx(s, abs=1e-4) and got["local_broad"] == pytest.approx(b, abs=1e-4)
    assert got["local_stripe_p90"] == pytest.approx(p90, abs=1e-4)
    own_rng = core.raw_range(out, MIN_X)
    assert own_rng < 0.6 * rng                                          # the result's own range is much smaller
    own = core.local_scores(out, MIN_X, own_rng)                        # ... and would inflate its scores by rng / own
    assert own["local_stripe"] == pytest.approx(got["local_stripe"] * rng / own_rng, rel=1e-3)


def test_local_scores_scale_with_the_result_not_with_its_range():
    raw = 30000 + _rn(1, (1024, W)) + _stripes(1024, 256)
    rng = core.raw_range(raw, MIN_X)
    a = core.local_scores(raw - 0.5 * _stripes(1024, 256), MIN_X, rng)
    b = core.local_scores(2 * (raw - 0.5 * _stripes(1024, 256)), MIN_X, rng)   # twice the contrast, same units
    assert b["local_stripe"] == pytest.approx(2 * a["local_stripe"], abs=2e-4)
    assert b["local_broad"] == pytest.approx(2 * a["local_broad"], abs=2e-4)


def test_local_stripe_sees_quarter_height_streaks_the_full_height_stripe_misses():
    base = 30000 + _rn(1, (1024, W))
    streaks = np.zeros((1024, W))
    streaks[:256] = _stripes(256, 256)[0][None, :]          # streaks over a quarter of the height
    full = np.repeat(_stripes(1, 1)[0][None, :], 1024, axis=0)   # the same streaks over the full height
    clean_l, clean_f = _local(base)["local_stripe"], core.profile_stats(base, MIN_X)["stripe"]
    q_l, q_f = _local(base + streaks)["local_stripe"], core.profile_stats(base + streaks, MIN_X)["stripe"]
    assert q_l - clean_l > 1.6 * (q_f - clean_f) > 0
    f_l, f_f = _local(base + full)["local_stripe"], core.profile_stats(base + full, MIN_X)["stripe"]
    assert f_l - clean_l == pytest.approx(f_f - clean_f, rel=0.15) and f_f - clean_f > 5   # full height: both rise
    x = np.arange(W)
    band = np.zeros((1024, W))
    band[:256] = 300 * np.exp(-((x - 300) / 25.0) ** 2)
    assert (_local(base + band)["local_broad"] - _local(base)["local_broad"] >
            1.6 * (core.profile_stats(base + band, MIN_X)["broad"] - core.profile_stats(base, MIN_X)["broad"]))


def test_local_partial_block_dropped_and_short_tile_is_one_block():
    img = 30000 + _rn(1, (600, W)) + _stripes(600, 256)
    junk = img.copy()
    junk[512:, MIN_X:] = junk[512:, :MIN_X - 1:-1]   # same values (same p1-p99 range), other columns, in the partial block
    assert _local(junk) == _local(img)
    assert _local(img) != _local(img[::-1])   # the full blocks do count
    short = 30000 + _rn(1, (100, W)) + _stripes(100, 100)
    got, full = _local(short), core.profile_stats(short, MIN_X)   # raw = the image: profile_stats' units
    assert got["local_stripe"] == pytest.approx(full["stripe"], abs=1e-3)
    assert got["local_broad"] == pytest.approx(full["broad"], abs=1e-3)
    assert got["local_stripe_p90"] == got["local_stripe"]


def test_run_try_records_local_scores(tmp_path):
    raw = synthetic_raw()
    url = write_h5(str(tmp_path / "t.h5"), raw)
    d = tmp_path / "try"
    d.mkdir()
    core.run_try_safe(str(d), url, MIN_X, core.paper_settings())
    s = core.read_json(str(d / "stats.json"))
    out = np.load(str(d / "result.npy"))
    want = core.local_scores(out, MIN_X, core.raw_range(core.raw_tile(url), MIN_X))   # in the raw tile's units
    assert s["local_v"] == 2 and {k: s[k] for k in core.LOCAL_KEYS} == want
    assert s["stripe"] > 0 and s["broad"] > 0                 # the full-height scores stay


def test_current_local_only_for_the_current_definition():
    st = {"local_stripe": 1.0, "local_broad": 2.0, "local_stripe_p90": 3.0, "local_v": 2, "broad": 9.0}
    assert core.current_local(st) == {"local_stripe": 1.0, "local_broad": 2.0, "local_stripe_p90": 3.0}
    assert core.current_local(dict(st, local_v=1)) is None and core.current_local({"broad": 1.0}) is None   # v1: own range
    assert core.current_local({k: v for k, v in st.items() if k != "local_broad"}) is None


def test_current_damage_only_for_the_current_definition():
    assert core.current_damage({"damage": 0.0, "damage_v": 2}) == 0.0          # 0 is a value, not missing
    assert core.current_damage({"damage": 0.2, "damage_v": 1}) is None and core.current_damage({"damage_v": 2}) is None
