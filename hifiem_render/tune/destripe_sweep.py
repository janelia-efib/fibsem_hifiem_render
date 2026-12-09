"""Step 59 settings sweeps: value text, settings paths, combinations, presets and the on-disk sweep records.
Pure: nothing here needs a Session."""
import copy
import datetime
import itertools
import math
import os
import re

from . import destripe_core as core

MAX_TRIES = 64        # combinations x sections per sweep
MAX_VALUES = 1000     # values one field's text may expand to
SCALE_KEYS = ("bands_len", "mask_len", "max_angle", "max_ratio")
DETAIL_KEYS = core.DETAIL_KEYS
_INT = re.compile(r"[+-]?\d+$")


def all_paths():
    """Every sweepable settings cell, in form order."""
    out = [f"destripe.{i}.{k}" for i in range(core.N_SCALES) for k in SCALE_KEYS + (("thresh_mul",) if i == 0 else ())]
    return out + [f"details.{k}" for k in DETAIL_KEYS] + ["adjust_beta"]


def _check_path(path):
    if path not in all_paths():
        raise ValueError(f"unknown settings path '{path}'")


def get_path(settings, path):
    _check_path(path)
    p = path.split(".")
    if p[0] == "destripe":
        return settings["destripe"][int(p[1])][p[2]]
    return settings["details"][p[1]] if p[0] == "details" else settings[path]


def set_path(settings, path, value):
    """A deep copy of settings with one cell replaced."""
    _check_path(path)
    s = copy.deepcopy(settings)
    p = path.split(".")
    if p[0] == "destripe":
        s["destripe"][int(p[1])][p[2]] = value
    elif p[0] == "details":
        s["details"][p[1]] = value
    else:
        s[path] = value
    return s


def _num(tok):
    tok = tok.strip()
    if _INT.match(tok):
        return int(tok)
    try:
        v = float(tok)
    except ValueError:
        raise ValueError(f"'{tok}' is not a number") from None
    if not math.isfinite(v):
        raise ValueError(f"'{tok}' is not a number")
    return v


def parse_values(text, path):
    """'251, 301' or 'start:stop:step' (stop included when it lands on it) -> list of values; ints stay ints.
    adjust_beta takes true/false."""
    _check_path(path)
    text = text.strip()
    if not text:
        raise ValueError(f"{path}: no values")
    if path == "adjust_beta":
        out = []
        for tok in text.split(","):
            t = tok.strip().lower()
            if t not in ("true", "false"):
                raise ValueError("adjust_beta values must be true or false")
            out.append(t == "true")
        return out
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 3:
            raise ValueError(f"{path}: a range is start:stop:step")
        a, b, step = (_num(p) for p in parts)
        if step == 0 or (b - a) * step < 0:
            raise ValueError(f"{path}: step must be non-zero and walk from start towards stop")
        n = int(math.floor((b - a) / step + 1e-9)) + 1
        if n > MAX_VALUES:
            raise ValueError(f"{path}: too many values ({n})")
        ints = all(isinstance(v, int) for v in (a, b, step))
        return [a + k * step if ints else round(a + k * step, 10) for k in range(n)]
    toks = text.split(",")
    if any(not t.strip() for t in toks):
        raise ValueError(f"{path}: empty value in the list")
    if len(toks) > MAX_VALUES:
        raise ValueError(f"{path}: too many values ({len(toks)})")
    return [_num(t) for t in toks]


def _lengths(fields, mode):
    if mode not in ("grid", "together"):
        raise ValueError("mode must be 'grid' or 'together'")
    if not isinstance(fields, list) or not fields:
        raise ValueError("a sweep needs at least one field")
    seen = set()
    for f in fields:
        if not isinstance(f, dict) or not isinstance(f.get("values"), list):
            raise ValueError("each field needs a path and a list of values")
        _check_path(f.get("path"))
        if f["path"] in seen:
            raise ValueError(f"{f['path']} is swept twice")
        seen.add(f["path"])
        if not f["values"]:
            raise ValueError(f"{f['path']}: no values")
    return [len(f["values"]) for f in fields]


def count(fields, mode):
    """Number of combinations (before removing duplicates)."""
    n = _lengths(fields, mode)
    if mode == "together":
        if len(set(n)) != 1:
            raise ValueError(f"together mode needs every field to have the same length, got {n}")
        return n[0]
    return math.prod(n)


MAX_RAW = 4096        # combinations enumerated before duplicates are removed (keeps a huge grid from running away)


def check_raw(n):
    if n > MAX_RAW:
        raise ValueError(f"{n} combinations is more than the limit of {MAX_RAW}")


def check_cap(combos, sections):
    """combos = unique combinations; the limit is on unique (z, settings) tries."""
    if combos * sections > MAX_TRIES:
        raise ValueError(f"{combos * sections} tries ({combos} combinations x {sections} sections) is more than "
                         f"the limit of {MAX_TRIES}")


def combinations(base, fields, mode):
    """[(values in field order, validated settings)], duplicates removed, in run order. ValueError names the first
    failing combination and the rule."""
    count(fields, mode)
    cols = [f["values"] for f in fields]
    rows = zip(*cols) if mode == "together" else itertools.product(*cols)
    out, seen = [], set()
    for k, vals in enumerate(rows, 1):
        s = base
        for f, v in zip(fields, vals):
            s = set_path(s, f["path"], v)
        try:
            s = core.validate_settings(s)
        except ValueError as e:
            what = ", ".join(f"{f['path']}={v}" for f, v in zip(fields, vals))
            raise ValueError(f"combination {k} ({what}): {e}") from None
        if vals not in seen:
            seen.add(vals)
            out.append((tuple(vals), s))
    return out


def _preset(mode, *fields):
    return {"mode": mode, "fields": [{"path": p, "values": v} for p, v in fields]}


PRESETS = {
    "coarse bands_len": _preset("together",
                                ("destripe.3.bands_len", [201, 301, 401, 601]),
                                ("destripe.4.bands_len", [251, 377, 501, 753]),
                                ("destripe.5.bands_len", [301, 451, 601, 903])),
    "coarse mask_len": _preset("together",
                               ("destripe.4.mask_len", [21, 43, 65, 87]),
                               ("destripe.5.mask_len", [37, 75, 113, 151])),
    "coarse max_ratio": _preset("together",
                                ("destripe.4.max_ratio", [0.15, 0.3, 0.5, 0.8]),
                                ("destripe.5.max_ratio", [0.15, 0.3, 0.5, 0.8])),
    "coarse max_angle": _preset("together",
                                ("destripe.4.max_angle", [2.4, 4.8, 9.6]),
                                ("destripe.5.max_angle", [2.4, 4.8, 9.6])),
}


class SweepStore:
    """sweep_NNNN.json files in the try store's root."""
    PREFIX = "sweep"

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, sid):
        return os.path.join(self.root, f"{self.PREFIX}_{sid:04d}.json")

    def ids(self):
        k = len(self.PREFIX) + 1
        return sorted(int(n[k:-5]) for n in os.listdir(self.root)
                      if n.startswith(self.PREFIX + "_") and n.endswith(".json") and n[k:-5].isdigit())

    def new(self, rec):
        sid = (self.ids() or [0])[-1] + 1
        rec = dict(rec, id=sid, created=datetime.datetime.now().isoformat(timespec="seconds"), stopped=False)
        core.write_json_atomic(self.path(sid), rec)
        return sid

    def get(self, sid):
        return core.read_json(self.path(sid))

    def update(self, sid, **kw):
        rec = self.get(sid)
        rec.update(kw)
        core.write_json_atomic(self.path(sid), rec)

    def all(self):
        return [self.get(s) for s in self.ids()]
