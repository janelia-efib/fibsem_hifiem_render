"""Step 59 core: deband settings, the raw tile, column profiles and scores, and the on-disk store of tries."""
import copy
import datetime
import json
import math
import os
import tempfile
import time
import traceback

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..destripe import destripe_tile
from ..hifiem import DEBAND

N_SCALES = 6
TOP_KEYS = ("direction", "scales", "adjust_beta", "details", "destripe")
DETAIL_KEYS = ("start", "end", "middle", "mul", "len")
SCALE_KEYS = ("method", "bands_len", "mask_len", "max_angle", "max_ratio")
PROFILE_POINTS = 2048
DAMAGE_BLOCK_ROWS = 256   # damage column means are taken within blocks of this many rows
DAMAGE_VERSION = 2        # stats.json "damage_v"; older definitions (full-height column means) are recomputed
GUARD_FACTOR = 1.2   # a try passes the guard when its damage <= GUARD_FACTOR x the paper try's damage at the same z
LOCAL_BLOCK_ROWS = 256   # local scores use one column profile per block of this many rows
LOCAL_VERSION = 2        # stats.json "local_v"; older (v1: the result's own range) or missing: computed on demand
LOCAL_KEYS = ("local_stripe", "local_broad", "local_stripe_p90")


def paper_settings():
    return copy.deepcopy(DEBAND)


def _is_number(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _number(v, name, lo, hi):
    """v unchanged (int or float) when lo < v <= hi; bools, strings, nan and inf are rejected."""
    if not _is_number(v) or not lo < v <= hi:
        raise ValueError(f"{name} must be a number in ({lo}, {hi}]")
    return v


def _odd(v, name, lo, hi):
    if not _is_number(v) or v != int(v) or not lo <= v <= hi or int(v) % 2 != 1:
        raise ValueError(f"{name} must be an odd integer in [{lo}, {hi}]")
    return int(v)


def validate_settings(s):
    """A complete deband keyword set -> a clean copy; ValueError names the first bad or unknown value."""
    if not isinstance(s, dict) or set(s) != set(TOP_KEYS):
        raise ValueError(f"settings must have exactly the keys {list(TOP_KEYS)}")
    if s["direction"] != "vertical":
        raise ValueError("direction must be 'vertical'")
    if isinstance(s["scales"], bool) or s["scales"] != N_SCALES:
        raise ValueError(f"scales must be {N_SCALES}")
    if not isinstance(s["adjust_beta"], bool):
        raise ValueError("adjust_beta must be true or false")
    d = s["details"]
    if not isinstance(d, dict) or set(d) != set(DETAIL_KEYS):
        raise ValueError(f"details must have exactly the keys {list(DETAIL_KEYS)}")
    details = {k: _number(d[k], f"details.{k}", 0, 10) for k in ("start", "end", "middle")}
    details["mul"] = _number(d["mul"], "details.mul", 0, 100)
    details["len"] = _odd(d["len"], "details.len", 3, 1001)
    rows = s["destripe"]
    if not isinstance(rows, list) or len(rows) != N_SCALES:
        raise ValueError(f"destripe must be a list of {N_SCALES} scales")
    out = []
    for i, r in enumerate(rows, 1):
        keys = SCALE_KEYS + (("thresh_mul",) if i == 1 else ())
        if not isinstance(r, dict) or set(r) != set(keys):
            raise ValueError(f"scale {i} must have exactly the keys {list(keys)}")
        if r["method"] != "predict":
            raise ValueError(f"scale {i} method must be 'predict'")
        row = {"method": "predict", "bands_len": _odd(r["bands_len"], f"scale {i} bands_len", 5, 1001),
               "mask_len": _odd(r["mask_len"], f"scale {i} mask_len", 3, 999)}
        if row["mask_len"] >= row["bands_len"]:
            raise ValueError(f"scale {i} mask_len must be smaller than bands_len")
        row["max_angle"] = _number(r["max_angle"], f"scale {i} max_angle", 0, 45)
        row["max_ratio"] = _number(r["max_ratio"], f"scale {i} max_ratio", 0, 1)
        if i == 1:
            row["thresh_mul"] = _number(r["thresh_mul"], "scale 1 thresh_mul", 0, 10)
        out.append(row)
    return {"direction": "vertical", "scales": N_SCALES, "adjust_beta": s["adjust_beta"], "details": details,
            "destripe": out}


def settings_diff(s):
    """What differs from the paper settings, e.g. ['scale 5 bands_len 301']."""
    out = [f"adjust_beta {s['adjust_beta']}"] if s["adjust_beta"] != DEBAND["adjust_beta"] else []
    out += [f"details.{k} {v}" for k, v in s["details"].items() if v != DEBAND["details"][k]]
    for i, (r, q) in enumerate(zip(s["destripe"], DEBAND["destripe"]), 1):
        out += [f"scale {i} {k} {v}" for k, v in r.items() if v != q.get(k)]
    return out


def raw_tile(image_path):
    """Step 56's SIXTEEN_BIT input for a raw tile, uint16(32768 - c0), from '<file.h5>?dataSet=<name>'."""
    import h5py
    path, sep, name = image_path.partition("?dataSet=")
    if not sep:
        raise ValueError(f"not an h5 tile url: {image_path}")
    with h5py.File(path, "r") as f:
        c0 = f[name][:].astype(np.int32)
    return (32768 - c0).astype(np.uint16)


def display_range(img, min_x):
    lo, hi = np.percentile(img[:, min_x:], (0.1, 99.9))
    return float(lo), float(max(hi, lo + 1))


def _rms(v):
    return float(np.sqrt(np.mean(v ** 2)))


def profile_stats(img, min_x):
    """Column profile of x >= min_x in units of 1e-3 of the p1-p99 range, its broad part (51 px running mean), and
    the scores: stripe = RMS(profile - 51 px mean), broad = RMS(51 px mean - 501 px mean)."""
    v = img[:, min_x:]
    lo, hi = np.percentile(v, (1, 99))
    rng = max(float(hi - lo), 1e-9)
    p = v.mean(axis=0, dtype=np.float64)
    p = 1e3 * (p - p.mean()) / rng
    b51 = uniform_filter1d(p, 51, mode="reflect")
    b501 = uniform_filter1d(p, 501, mode="reflect")
    step = max(1, -(-p.size // PROFILE_POINTS))
    n = p.size // step * step

    def pool(a):
        return np.round(a[:n].reshape(-1, step).mean(axis=1), 3).tolist()

    return {"stripe": round(_rms(p - b51), 4), "broad": round(_rms(b51 - b501), 4), "min_x": int(min_x),
            "step": step, "profile": pool(p), "broad_profile": pool(b51)}


def raw_range(raw, min_x):
    """The raw tile's p1-p99 range over x >= min_x: the unit of the local scores (as checks/check_local_stripe.py)."""
    lo, hi = np.percentile(raw[:, min_x:], (1, 99))
    return max(float(hi - lo), 1e-9)


def local_scores(img, min_x, rng, block=LOCAL_BLOCK_ROWS):
    """stripe and broad (the profile_stats definitions) of the column profile of each block of LOCAL_BLOCK_ROWS rows
    (x >= min_x; the last partial block is dropped; a tile shorter than a block is one block), in units of 1e-3 of
    rng, the raw tile's p1-p99 range (raw_range), so every setting at a z is measured on the same scale.
    local_stripe and local_broad are the RMS over blocks of the per-block values; local_stripe_p90 is the 90th
    percentile over blocks of the per-block stripe."""
    v = img[:, min_x:]
    block = min(block, v.shape[0])
    n = v.shape[0] // block * block
    p = v[:n].reshape(-1, block, v.shape[1]).mean(axis=1, dtype=np.float64)   # one column profile per block
    p = 1e3 * (p - p.mean(axis=1, keepdims=True)) / rng
    b51 = uniform_filter1d(p, 51, axis=1, mode="reflect")
    b501 = uniform_filter1d(p, 501, axis=1, mode="reflect")
    st = np.sqrt(((p - b51) ** 2).mean(axis=1))
    br = np.sqrt(((b51 - b501) ** 2).mean(axis=1))
    return {"local_stripe": round(_rms(st), 4), "local_broad": round(_rms(br), 4),
            "local_stripe_p90": round(float(np.percentile(st, 90)), 4)}


def current_local(stats):
    """The local scores in a stats dict when they are of the current definition (local_v == LOCAL_VERSION), else None."""
    if stats.get("local_v") != LOCAL_VERSION or any(k not in stats for k in LOCAL_KEYS):
        return None
    return {k: stats[k] for k in LOCAL_KEYS}


def current_damage(stats):
    """The damage in a stats dict when it is of the current definition (damage_v == DAMAGE_VERSION), else None."""
    return stats.get("damage") if stats.get("damage_v") == DAMAGE_VERSION else None


def damage_score(raw, out, min_x, chunk=512, block=DAMAGE_BLOCK_ROWS):
    """Share of what a try removed (R = raw - out, x >= min_x) that is not column-shaped within row blocks:
    sum((R - block column mean)^2) / sum(R^2), the column means taken per block of DAMAGE_BLOCK_ROWS rows (the last
    partial block is dropped; a tile shorter than a block is one block). 0 = pure stripes removed, 1 = nothing
    column-shaped. Column chunks keep the float64 working set small; the means are per column, so chunks are exact."""
    h = raw.shape[0]
    block = min(block, h)
    n = h // block * block
    num = den = 0.0
    for c0 in range(min_x, raw.shape[1], chunk):
        r = raw[:n, c0:c0 + chunk].astype(np.float64) - out[:n, c0:c0 + chunk]
        rb = r.reshape(-1, block, r.shape[1])
        num += float(((rb - rb.mean(axis=1, keepdims=True)) ** 2).sum())
        den += float((r ** 2).sum())
    return round(num / max(den, 1e-12), 4)


def guard_verdict(damage, paper_damage):
    """'pass' / 'fail' against the paper try's damage at the same z. 'unknown' when either is missing, and when the
    paper damage is 0: the bar GUARD_FACTOR x 0 would fail every other try for rounding noise, so it is no bar."""
    if damage is None or not paper_damage:
        return "unknown"
    return "pass" if damage <= GUARD_FACTOR * paper_damage else "fail"


def paper_try_ids(tries):
    """{z: id} of the done try whose settings equal the paper settings at each z (the lowest id)."""
    paper = paper_settings()
    out = {}
    for t in sorted(tries, key=lambda t: t["id"]):
        if t["status"] == "done" and t["settings"] == paper:
            out.setdefault(t["z"], t["id"])
    return out


def write_json_atomic(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.chmod(tmp, 0o664)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


class TryStore:
    """One folder per try: settings.json (id, z, settings, status, submitted, error), result.npy, stats.json."""

    def __init__(self, root):
        self.root = root
        self._done_stats = {}   # finished tries never change; their stats.json (~40 KB) is read once
        os.makedirs(root, exist_ok=True)

    def path(self, tid, name=""):
        return os.path.join(self.root, f"try_{tid:04d}", name)

    def ids(self):
        return sorted(int(n[4:]) for n in os.listdir(self.root) if n.startswith("try_") and n[4:].isdigit())

    def new(self, z, settings):
        tid = (self.ids() or [0])[-1] + 1
        os.makedirs(self.path(tid))
        write_json_atomic(self.path(tid, "settings.json"),
                          {"id": tid, "z": z, "settings": settings, "status": "queued",
                           "submitted": datetime.datetime.now().isoformat(timespec="seconds")})
        return tid

    def get(self, tid):
        t = read_json(self.path(tid, "settings.json"))
        if t["status"] == "done" and tid in self._done_stats:
            t["stats"] = self._done_stats[tid]
        elif os.path.exists(self.path(tid, "stats.json")):
            t["stats"] = read_json(self.path(tid, "stats.json"))
            if t["status"] == "done":
                self._done_stats[tid] = t["stats"]
        return t

    def add_stats(self, tid, **fields):
        """Merge fields into a try's stats.json (atomic) and into the cached copy of a finished try."""
        st = read_json(self.path(tid, "stats.json"))
        st.update(fields)
        write_json_atomic(self.path(tid, "stats.json"), st)
        if tid in self._done_stats:
            self._done_stats[tid] = st

    def set_status(self, tid, status, error=None):
        t = read_json(self.path(tid, "settings.json"))
        t["status"] = status
        now = datetime.datetime.now().isoformat(timespec="seconds")
        if status == "running":
            t.setdefault("started", now)
        elif status in ("done", "error", "lost", "cancelled"):
            t["finished"] = now
        if error is not None:
            t["error"] = error
        write_json_atomic(self.path(tid, "settings.json"), t)

    def all(self):
        return [self.get(t) for t in self.ids()]

    def mark_lost(self):
        """Tries a previous app left queued or running can never finish; one with stats.json had finished."""
        for t in self.all():
            if t["status"] in ("queued", "running"):
                self.set_status(t["id"], "done" if "stats" in t else "lost")

    def find(self, z, settings):
        for t in self.all():
            if t["z"] == z and t["settings"] == settings and t["status"] in ("queued", "running", "done"):
                return t["id"]
        return None

    def result(self, tid):
        return np.load(self.path(tid, "result.npy"), mmap_mode="r")


def run_try(try_dir, image_path, min_x, settings):
    """Destripe one raw tile (in a worker process): result.npy, then stats.json, whose presence marks success."""
    t0 = time.time()
    raw = raw_tile(image_path)
    out = destripe_tile(raw, min_x, settings)
    tmp = os.path.join(try_dir, ".result_tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, os.path.join(try_dir, "result.npy"))
    stats = profile_stats(out, min_x)
    stats["damage"] = damage_score(raw, out, min_x)
    stats["damage_v"] = DAMAGE_VERSION
    stats.update(local_scores(out, min_x, raw_range(raw, min_x)), local_v=LOCAL_VERSION)
    stats["seconds"] = round(time.time() - t0, 1)
    write_json_atomic(os.path.join(try_dir, "stats.json"), stats)


def run_try_safe(try_dir, image_path, min_x, settings):
    """run_try that records any failure in error.txt instead of raising (the process exits normally)."""
    try:
        run_try(try_dir, image_path, min_x, settings)
    except Exception:
        with open(os.path.join(try_dir, "error.txt"), "w") as f:
            f.write(traceback.format_exc())
