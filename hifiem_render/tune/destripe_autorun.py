"""Step 59 automatic run: stage-1 single-change variants of the paper settings, stage-2 selection and on/off
combinations (mode "staged"), or a pattern search from them until it converges (mode "search"); the winner, and the
autorun_NNNN.json records. Pure: nothing here needs a Session.

Per-try stats passed in are {(item index, z): {"id", "status", "broad", "stripe", "local_stripe", "local_broad",
"damage", "guard"}}. A run's record names its objective, the per-z score it minimises: "local" (local_stripe +
local_broad) for new runs, "broad" for records made before local scores (no "objective" key)."""
import copy
import datetime
import itertools
import json
import math

from . import destripe_core as core
from . import destripe_sweep as sweep

DEFAULT_ZS = (5760.0, 6000.0, 6240.0)
MAX_TRIES = 400      # per run, stage 1 plus the most stage 2 can add
TOP_FIELDS = 4
ACTIVE = ("stage1", "stage2", "search", "validate")
FINISHED = ("done", "error", "cancelled", "lost")
LEN_FACTORS = (0.6, 1.6)          # bands_len, details len
MASK_FACTORS = (0.5, 2)
MAX_ANGLES = (2.4, 9.6)
MAX_RATIOS = (0.15, 0.6)
THRESH_MULS = (1.0, 2.5)
DETAIL_FACTORS = (0.6, 1.6)       # details start, end, middle, mul
OBJECTIVE = "local"               # the objective of new runs


def objective(rec):
    """The run's objective; a record made before local scores has none and is "broad"."""
    return rec.get("objective", "broad")


def score(e, obj):
    """The objective score of one stats entry: its broad, or local = local_stripe + local_broad; None when missing."""
    if obj == "broad":
        return e.get("broad")
    ls, lb = e.get("local_stripe"), e.get("local_broad")
    return None if ls is None or lb is None else ls + lb


def tie_key(obj):
    """The first tie-break of an objective (then damage): full-height stripe for broad, local_stripe for local."""
    return "stripe" if obj == "broad" else "local_stripe"


def odd(v):
    """Nearest odd integer, ties upward (4 -> 5)."""
    return 2 * math.floor((round(v, 9) - 1) / 2 + 0.5) + 1


def _name(path):
    p = path.split(".")
    return f"scale {int(p[1]) + 1} {p[2]}" if p[0] == "destripe" else path


def stage1_items(paper=None):
    """[{label, path, value, settings}]: the paper settings first, then every single change from them (61 for
    hifiem's DEBAND). A change equal to the paper value after rounding and clamping is dropped."""
    paper = core.validate_settings(core.paper_settings() if paper is None else paper)
    items = [{"label": "paper", "path": None, "value": None, "settings": paper}]

    def add(path, value, label):
        if value != sweep.get_path(paper, path):
            items.append({"label": label, "path": path, "value": value,
                          "settings": core.validate_settings(sweep.set_path(paper, path, value))})

    for i, r in enumerate(paper["destripe"]):
        p = f"destripe.{i}."
        for f in LEN_FACTORS:
            v = min(max(odd(r["bands_len"] * f), r["mask_len"] + 2), 1001)
            add(p + "bands_len", v, f"{_name(p + 'bands_len')} x{f:g} ({v})")
        for f in MASK_FACTORS:
            v = min(max(odd(r["mask_len"] * f), 3), r["bands_len"] - 2)
            add(p + "mask_len", v, f"{_name(p + 'mask_len')} x{f:g} ({v})")
        for k, vals in (("max_angle", MAX_ANGLES), ("max_ratio", MAX_RATIOS)):
            for v in vals:
                add(p + k, v, f"{_name(p + k)} {v:g}")
    for v in THRESH_MULS:
        add("destripe.0.thresh_mul", v, f"scale 1 thresh_mul {v:g}")
    d = paper["details"]
    for k in ("start", "end", "middle", "mul"):
        for f in DETAIL_FACTORS:
            v = round(d[k] * f, 6)
            add(f"details.{k}", v, f"details.{k} x{f:g} ({v:g})")
    for f in LEN_FACTORS:
        v = min(max(odd(d["len"] * f), 3), 1001)
        add("details.len", v, f"details.len x{f:g} ({v})")
    add("adjust_beta", False, "adjust_beta false")
    return items


def max_stage2_new(n_zs):
    """The most new tries stage 2 can add: all on/off combinations minus paper and the single changes (stage 1)."""
    return (2 ** TOP_FIELDS - 1 - TOP_FIELDS) * n_zs


def check_cap(n_items, n_zs):
    n = n_items * n_zs + max_stage2_new(n_zs)
    if n > MAX_TRIES:
        raise ValueError(f"{n} tries ({n_items} stage-1 settings x {n_zs} sections, plus up to "
                         f"{max_stage2_new(n_zs)} in stage 2) is more than the limit of {MAX_TRIES}")


def plan(items, zs):
    """One entry per (item, z), item-major so each setting finishes at every z close together."""
    return [{"item": k, "z": z, "id": None, "reused": False} for k in range(len(items)) for z in zs]


def new_record(zs, items, obj=OBJECTIVE):
    return {"zs": list(zs), "state": "stage1", "stage1": {"items": items, "tries": plan(items, zs)},
            "stage2": None, "notes": [], "winner": None, "objective": obj}


def _ok(stats, k, zs, obj="broad"):
    """Done with an objective score and passing the guard at every z ('unknown' is not a pass)."""
    return all(_done(stats.get((k, z), {}), obj) and stats[(k, z)].get("guard") == "pass" for z in zs)


def _mean_score(stats, k, zs, obj="broad"):
    return sum(score(stats[(k, z)], obj) for z in zs) / len(zs)


def improvements(items, zs, stats, obj="broad"):
    """{item: mean over z of (paper score - variant score)} for eligible variants; {} without a paper score at
    every z."""
    if not all(_done(stats.get((0, z), {}), obj) for z in zs):
        return {}
    return {k: sum(score(stats[(0, z)], obj) - score(stats[(k, z)], obj) for z in zs) / len(zs)
            for k in range(1, len(items)) if _ok(stats, k, zs, obj)}


def select_fields(items, zs, stats, obj="broad"):
    """Per settings path its best eligible variant with improvement > 0, then the top TOP_FIELDS by improvement."""
    imp = improvements(items, zs, stats, obj)
    best = {}
    for k, v in imp.items():
        p = items[k]["path"]
        if v > 0 and (p not in best or v > imp[best[p]]):
            best[p] = k
    chosen = sorted(best.values(), key=lambda k: (-imp[k], k))[:TOP_FIELDS]
    return [{"item": k, "path": items[k]["path"], "value": items[k]["value"], "label": items[k]["label"],
             "improvement": round(imp[k], 4)} for k in chosen]


def combinations(paper, fields):
    """(candidates, notes): every on/off combination of the fields' changes applied to paper, all-off (paper)
    first; an invalid combination is skipped and noted."""
    cands, notes = [], []
    for bits in itertools.product((False, True), repeat=len(fields)):
        s, on = paper, []
        for f, b in zip(fields, bits):
            if b:
                s = sweep.set_path(s, f["path"], f["value"])
                on.append(f["label"])
        try:
            s = core.validate_settings(s)
        except ValueError as e:
            notes.append(f"combination {' + '.join(on)} skipped: {e}")
            continue
        cands.append({"label": " + ".join(on) or "paper", "on": on, "settings": s})
    return cands, notes


def winner(items, zs, stats, obj="broad"):
    """Index of the lowest mean objective score among items done and passing the guard at every z, or None. Ties:
    local objective by mean local_stripe, then mean damage; broad (records before local scores) by item."""
    ok = [k for k in range(len(items)) if _ok(stats, k, zs, obj)]
    mean = lambda k, key: _mean([stats[(k, z)].get(key) for z in zs])
    tie = (lambda k: ()) if obj == "broad" else (lambda k: (_inf(mean(k, "local_stripe")), _inf(mean(k, "damage"))))
    return min(ok, key=lambda k: (_mean_score(stats, k, zs, obj),) + tie(k) + (k,)) if ok else None


def _inf(v):
    return math.inf if v is None else v


def _round(v):
    return None if v is None else round(v, 4)


PER_Z_KEYS = ("broad", "stripe", "local_stripe", "local_broad", "damage")


def winner_record(items, zs, stats, stage, obj="broad"):
    k = winner(items, zs, stats, obj)
    if k is None:
        return None
    s = items[k]["settings"]
    return {"stage": stage, "item": k, "label": items[k]["label"], "diff": core.settings_diff(s), "settings": s,
            "objective": obj, "mean_score": round(_mean_score(stats, k, zs, obj), 4),
            "mean_broad": _round(_mean([stats[(k, z)].get("broad") for z in zs])),
            "per_z": [dict({"z": z, "try": stats[(k, z)]["id"]}, **{q: stats[(k, z)].get(q) for q in PER_Z_KEYS})
                      for z in zs]}


def _key(settings):
    return json.dumps(settings, sort_keys=True)


def _candidates(rec, stats1, stats2):
    """[{key, settings, label, stage, item, per_z}] one per distinct settings set across the run's stages (stage 1 first);
    per_z[z] is the first stats entry of that settings at z that is done with an objective score, else the first seen."""
    out, obj = {}, objective(rec)
    lists = ((("search", rec["search"]["items"], stats1),) if mode(rec) == "search" else
             (("stage1", rec["stage1"]["items"], stats1),
              ("stage2", (rec.get("stage2") or {}).get("items", []), stats2 or {})))
    for stage, items, stats in lists:
        for k, it in enumerate(items):
            c = out.setdefault(_key(it["settings"]), {"key": _key(it["settings"]), "settings": it["settings"],
                                                      "label": it["label"], "stage": stage, "item": k, "per_z": {}})
            for z in rec["zs"]:
                e = stats.get((k, z))
                if e is not None and (z not in c["per_z"] or not _done(c["per_z"][z], obj) and _done(e, obj)):
                    c["per_z"][z] = e
    return list(out.values())


def _done(e, obj="broad"):
    return e.get("status") == "done" and score(e, obj) is not None


def _mean(vals):
    return None if any(v is None for v in vals) else sum(vals) / len(vals)


MEAN_KEYS = {"mean_broad": "broad", "mean_stripe": "stripe", "mean_local_stripe": "local_stripe",
             "mean_local_broad": "local_broad", "mean_damage": "damage"}


def _row(c, zs, obj):
    pz = [dict({"z": z, "try": c["per_z"][z].get("id")}, **{q: c["per_z"][z].get(q) for q in PER_Z_KEYS},
               score=score(c["per_z"][z], obj)) for z in zs]
    return dict({"settings": c["settings"], "diff": core.settings_diff(c["settings"]), "label": c["label"],
                 "stage": c["stage"], "item": c["item"], "per_z": pz, "mean_score": _mean([p["score"] for p in pz])},
                **{m: _mean([p[q] for p in pz]) for m, q in MEAN_KEYS.items()})


def rank_proposals(rec, stats1, stats2=None, n=10):
    """Top-n settings across all the run's z. A proposal is one settings set (stage-1 variants, paper, stage-2
    combinations) done on every z. Eligible = also passing the guard at every z ('unknown' is not a pass); sorted by
    the mean objective score (mean_score: local, or broad for records before local scores), then the mean of its
    tie_key, then mean damage (lower first). Returns {proposals, excluded_guard, incomplete, paper, objective}; paper
    is always reported (mean_* None until it is done on every z)."""
    zs, obj = rec["zs"], objective(rec)
    cands = _candidates(rec, stats1, stats2)
    ranked, guard_out, incomplete = [], 0, 0
    for c in cands:
        if not all(z in c["per_z"] and _done(c["per_z"][z], obj) for z in zs):
            incomplete += 1
        elif not all(c["per_z"][z].get("guard") == "pass" for z in zs):
            guard_out += 1
        else:
            ranked.append(_row(c, zs, obj))
    tie = "mean_" + tie_key(obj)
    ranked.sort(key=lambda r: (r["mean_score"], _inf(r[tie]), _inf(r["mean_damage"])))
    paper_key = _key(first_items(rec)[0]["settings"])
    paper = next((c for c in cands if c["key"] == paper_key), None)
    paper_row = None
    if paper and all(z in paper["per_z"] for z in zs):
        paper_row = _row(paper, zs, obj)
        if not all(_done(paper["per_z"][z], obj) for z in zs):
            paper_row.update(dict.fromkeys(("mean_score",) + tuple(MEAN_KEYS)))
    winner = rec.get("winner")
    wkey = _key(winner["settings"]) if winner else None
    out = []
    for i, r in enumerate(ranked[:n], 1):
        out.append(dict(r, rank=i, is_paper=_key(r["settings"]) == paper_key, is_winner=_key(r["settings"]) == wkey))
    return {"proposals": out, "excluded_guard": guard_out, "incomplete": incomplete, "paper": paper_row,
            "objective": obj}


def _set_winner(rec, items, stats, stage, stats1=None):
    if stats1 is not None:     # same rule as proposal rank 1: the best settings of either stage
        top = rank_proposals(rec, stats1, stats, 1)["proposals"]
        rec["winner"] = None
        if top:
            r = top[0]
            rec["winner"] = {"stage": r["stage"], "item": r["item"], "label": r["label"], "diff": r["diff"],
                             "settings": r["settings"], "objective": objective(rec),
                             "mean_score": round(r["mean_score"], 4), "mean_broad": _round(r["mean_broad"]),
                             "per_z": [{k: p[k] for k in ("z", "try") + PER_Z_KEYS} for p in r["per_z"]]}
    else:
        rec["winner"] = winner_record(items, rec["zs"], stats, stage, objective(rec))
    if rec["winner"] is None:
        rec["notes"].append("no winner: no candidate is done and passes the guard at every z")
        rec["state"] = "done"
    else:
        rec["state"] = "validate"   # the winner is tried on more sections before the run is done


def finish_stage1(rec, stats):
    """Stage 1 is complete: plan stage 2, or skip it (fewer than 2 improving fields) and pick the winner."""
    items, zs = rec["stage1"]["items"], rec["zs"]
    fields = select_fields(items, zs, stats, objective(rec))
    if len(fields) < 2:
        rec["stage2"] = {"fields": fields, "skipped": True, "items": [], "tries": []}
        rec["notes"].append("no combination candidates")
        _set_winner(rec, items, stats, "stage1")
        return
    cands, notes = combinations(items[0]["settings"], fields)
    rec["notes"] += notes
    rec["stage2"] = {"fields": fields, "skipped": False, "items": cands, "tries": plan(cands, zs)}
    rec["state"] = "stage2"


def finish_stage2(rec, stats, stats1=None):
    _set_winner(rec, rec["stage2"]["items"], stats, "stage2", stats1)


def complete(entries, status):
    """Every entry submitted and its try done, error, cancelled or lost."""
    return all(e["id"] is not None and status.get(e["id"], "lost") in FINISHED for e in entries)


def counts(entries, status, active):
    """done / running / queued / failed; a not yet submitted entry is queued while the run is active."""
    c = {"done": 0, "running": 0, "queued": 0, "failed": 0, "total": len(entries)}
    for e in entries:
        st = "unsubmitted" if e["id"] is None else status.get(e["id"], "lost")
        if st in ("done", "running", "queued"):
            c[st] += 1
        elif st == "unsubmitted" and active:
            c["queued"] += 1
        else:
            c["failed"] += 1
    return c


def reset_missing(entries, status):
    """Clear lost and cancelled tries so they are submitted again; returns how many entries are now unsubmitted."""
    for e in entries:
        if e["id"] is not None and status.get(e["id"], "lost") in ("lost", "cancelled"):
            e.update(id=None, reused=False)
    return sum(e["id"] is None for e in entries)


def entries(rec):
    base = (rec["search"]["tries"] if mode(rec) == "search" else
            rec["stage1"]["tries"] + (rec["stage2"]["tries"] if rec.get("stage2") else []))
    return base + (rec["validate"]["tries"] if rec.get("validate") else [])


def mode(rec):
    return rec.get("mode", "staged")


def first_items(rec):
    """The items holding the paper settings at index 0 (stage 1, or the search's round 0)."""
    return rec["search"]["items"] if mode(rec) == "search" else rec["stage1"]["items"]


def paper_entries(rec, stage=None):
    """The paper tries of the first stage, or of `stage` (validate: item 0 of its two items at each validation z)."""
    src = rec[stage] if stage else rec["search"] if mode(rec) == "search" else rec["stage1"]
    return [e for e in src["tries"] if e["item"] == 0]


def stage_entries(rec, stage):
    """The entries a stage step waits for: the current round's (search) or the whole stage's tries."""
    return round_entries(rec) if stage == "search" else rec[stage]["tries"]   # stage1, stage2, validate


def summary(rec, status):
    """What /api/autoruns shows of a record (no per-try plan)."""
    out = search_summary(rec, status) if mode(rec) == "search" else staged_summary(rec, status)
    if rec.get("validate"):
        out["counts"]["validate"] = counts(rec["validate"]["tries"], status, rec["state"] in ACTIVE)
    return out


def staged_summary(rec, status):
    active = rec["state"] in ACTIVE
    s2 = rec.get("stage2")
    return {"id": rec["id"], "created": rec["created"], "zs": rec["zs"], "state": rec["state"],
            "counts": {"stage1": counts(rec["stage1"]["tries"], status, active),
                       "stage2": counts(s2["tries"], status, active) if s2 and not s2["skipped"] else None},
            "n_stage1": len(rec["stage1"]["items"]), "n_stage2": len(s2["items"]) if s2 else None,
            "stage2_skipped": bool(s2 and s2["skipped"]), "fields": s2["fields"] if s2 else [],
            "notes": rec["notes"], "winner": rec["winner"], "error": rec.get("error"), "mode": "staged",
            "objective": objective(rec)}


# ---- mode "search": pattern search from the paper settings until it converges ----

SEARCH_MAX_ROUNDS = 8     # search rounds, round 0 (the stage-1 neighbourhood) not counted
SEARCH_MAX_TRIES = 600    # per run, every distinct (settings, z) counted once
MIN_GAIN = 0.005          # a round whose best candidate gains less shrinks every step
MIN_FACTOR = 1.13         # a step at or below this factor is still tried; shrinking it drops the field
MIN_FIELD_GAIN = 0.001    # noise floor: a field counts as gaining only from 0.1 % (the centre moves on any gain > 0)
STOP_NOTES = {"converged": "converged: no active field left",
              "rounds": f"stopped after {SEARCH_MAX_ROUNDS} search rounds",
              "tries": f"stopped: the next round would pass {SEARCH_MAX_TRIES} tries"}


def is_length(path):
    return path == "details.len" or path.endswith(".bands_len") or path.endswith(".mask_len")


def step_value(settings, path, direction, factor):
    """The value of one step of a field from settings, or None when it rounds (and clamps) to the current value.
    direction "up" (v x f) or "down" (v / f); adjust_beta: direction is the value itself."""
    cur = sweep.get_path(settings, path)
    if path == "adjust_beta":
        v = direction
    else:
        v = cur * factor if direction == "up" else cur / factor
        if path == "details.len":
            v = min(max(odd(v), 3), 1001)
        elif is_length(path):
            r = settings["destripe"][int(path.split(".")[1])]
            v = (min(max(odd(v), r["mask_len"] + 2), 1001) if path.endswith("bands_len")
                 else min(max(odd(v), 3), r["bands_len"] - 2))
        else:
            v = float(f"{v:.4g}")
    return None if v == cur else v


def step(settings, path, direction, factor):
    """(value, settings) of one step, or None when the step is exhausted (same value, or fails validate_settings)."""
    v = step_value(settings, path, direction, factor)
    if v is None:
        return None
    try:
        return v, core.validate_settings(sweep.set_path(settings, path, v))
    except ValueError:
        return None


def shrink(f):
    return math.sqrt(f)


def at_min(f):
    return f is None or f <= MIN_FACTOR


def _score(stats, k, zs, obj="broad"):
    """Mean objective score over zs when done with one at every z, else None."""
    if not all(_done(stats.get((k, z), {}), obj) for z in zs):
        return None
    return _mean_score(stats, k, zs, obj)


def gain(b, c):
    """(c - b) / c: how much lower score b is than score c, as a fraction."""
    return None if b is None or not c else (c - b) / c


def new_search_record(zs, items, obj=OBJECTIVE):
    """Round 0: the paper settings and the stage-1 variants (items from stage1_items()), on every z."""
    return {"mode": "search", "zs": list(zs), "state": "search", "search": {"items": items, "tries": plan(items, zs)},
            "round": 0, "centre": 0, "centre_score": None, "paper_score": None, "active": [],
            "rounds": [{"round": 0, "centre": 0, "centre_score": None, "decision": None,
                        "candidates": [{"item": k, "field": it["path"], "value": it["value"]}
                                       for k, it in enumerate(items)]}],
            "notes": [], "winner": None, "stop_rule": None, "floor": MIN_FIELD_GAIN, "objective": obj}


def check_search_cap(n_items, n_zs):
    n = n_items * n_zs
    if n > SEARCH_MAX_TRIES:
        raise ValueError(f"{n} tries ({n_items} round-0 settings x {n_zs} sections) is more than the search limit "
                         f"of {SEARCH_MAX_TRIES}")


def round_entries(rec):
    """The tries of the current round's candidates and its centre."""
    ks = {c["item"] for c in rec["rounds"][-1]["candidates"]} | {rec["centre"]}
    return [e for e in rec["search"]["tries"] if e["item"] in ks]


def initial_fields(items, zs, stats, obj="broad"):
    """Active fields after round 0, in form order: each field whose best round-0 variant is eligible and gains over
    the paper settings (item 0); direction from that variant, factor its ratio to the paper value."""
    c = _score(stats, 0, zs, obj)
    best = {}
    for k, it in enumerate(items[1:], 1):
        g = gain(_score(stats, k, zs, obj), c) if _ok(stats, k, zs, obj) else None
        if g is not None and g > 0 and g >= MIN_FIELD_GAIN and (it["path"] not in best or g > best[it["path"]][1]):
            best[it["path"]] = (k, g)
    out = []
    for path in sweep.all_paths():
        if path not in best:
            continue
        v, pv = items[best[path][0]]["value"], sweep.get_path(items[0]["settings"], path)
        if path == "adjust_beta":
            out.append({"path": path, "dir": v, "factor": None})
        else:
            out.append({"path": path, "dir": "up" if v > pv else "down", "factor": v / pv if v > pv else pv / v})
    return out


def decide(rec, stats):
    """Record the decision of the current round (complete), move the centre and update the active fields. A round
    already decided is never decided again."""
    cur, zs, obj = rec["rounds"][-1], rec["zs"], objective(rec)
    if cur["decision"] is not None:
        return
    if cur["round"] == 0:
        rec["paper_score"] = rec["centre_score"] = _score(stats, 0, zs, obj)
        cur["centre_score"] = rec["centre_score"]
    cs = rec["centre_score"]
    for c in cur["candidates"]:
        c.update(score=_score(stats, c["item"], zs, obj), eligible=_ok(stats, c["item"], zs, obj))
        c["gain"] = gain(c["score"], cs)
    elig = [c for c in cur["candidates"] if c["eligible"] and c["gain"] is not None and c["item"] != rec["centre"]]
    best = min(elig, key=lambda c: (c["score"], c["item"])) if elig else None
    d = {"best": best and best["item"], "best_gain": best and best["gain"], "chosen": None, "shrunk": [], "dropped": [],
         "flipped": [], "checked": []}
    if cur["round"] == 0:
        d["branch"] = "start"
        rec["active"] = initial_fields(rec["search"]["items"], zs, stats, obj)
    else:
        own = {}   # field -> {direction: gain} of its single-step candidates
        for c in cur["candidates"]:
            if c["field"] is not None and c["eligible"] and c["gain"] is not None:
                own.setdefault(c["field"], {})[c.get("dir")] = c["gain"]
        if rec.get("floor") != MIN_FIELD_GAIN:   # a record made before the noise floor: apply it to its fields
            _prune_to_floor(rec, d)
        bg = best["gain"] if best else None
        d["branch"] = "big" if bg is not None and bg >= MIN_GAIN else "small" if bg is not None and bg > 0 else "none"
        keep = []
        for f in rec["active"]:
            beta, gains = f["path"] == "adjust_beta", own.get(f["path"], {})
            g_cur = gains.get(f["dir"], gains.get(None))
            g_opp = gains.get(opposite(f["dir"])) if f.get("check") and not beta else None
            g = max((x for x in (g_cur, g_opp) if x is not None), default=None)
            gained = _gains(g)
            nf = dict(f, check=False)
            if _gains(g_opp) and (g_cur is None or g_opp > g_cur):     # the other way gains more
                nf["dir"] = opposite(f["dir"])
                d["flipped"].append(f["path"])
            if d["branch"] == "big" and gained:                          # gained: same factor
                keep.append(nf)
            elif not at_min(f["factor"]):                                # shrunk; without a gain, both ways next
                nf.update(factor=shrink(f["factor"]), check=not beta and not gained)
                keep.append(nf)
                d["shrunk"].append(f["path"])
                if nf["check"]:
                    d["checked"].append(f["path"])
            elif d["branch"] == "small" and g is not None and g >= MIN_GAIN:
                keep.append(nf)
            elif beta or f.get("check"):                                 # both directions failed at the minimum
                d["dropped"].append(f["path"])
                if d["flipped"][-1:] == [f["path"]]:
                    d["flipped"].pop()                                   # a dropped field is not listed as flipped
            else:                                                        # at the minimum, one way tried: the other next
                keep.append(dict(nf, check=True))
                d["checked"].append(f["path"])
        rec["active"] = keep
        if d["branch"] != "none":
            d["chosen"] = best["item"]
            rec["centre"], rec["centre_score"] = best["item"], best["score"]
    d["active"] = copy.deepcopy(rec["active"])
    cur["decision"] = d
    rec["floor"] = MIN_FIELD_GAIN


def _gains(g):
    """A field's own gain counts as gaining: above 0 and at least the noise floor."""
    return g is not None and g > 0 and g >= MIN_FIELD_GAIN


def _prune_to_floor(rec, d):
    """Drop the active fields whose best eligible round-0 gain is under the noise floor (records made before it)."""
    r0 = {}
    for c in rec["rounds"][0]["candidates"]:
        if c["field"] is not None and c.get("eligible") and c.get("gain") is not None:
            r0[c["field"]] = max(r0.get(c["field"], c["gain"]), c["gain"])
    d["pruned"] = [f["path"] for f in rec["active"] if not _gains(r0.get(f["path"]))]
    if d["pruned"]:
        rec["active"] = [f for f in rec["active"] if f["path"] not in d["pruned"]]
        rec["notes"].append(f"noise floor: round {rec['round']} dropped {len(d['pruned'])} fields whose round-0 gain "
                            f"is below {MIN_FIELD_GAIN * 100:g}%: {', '.join(_name(p) for p in d['pruned'])}")


def _add_item(rec, settings, label, path, value):
    items = rec["search"]["items"]
    k = next((i for i, it in enumerate(items) if it["settings"] == settings), None)
    if k is None:
        k = len(items)
        items.append({"label": label, "path": path, "value": value, "settings": settings})
        rec["search"]["tries"] += [{"item": k, "z": z, "id": None, "reused": False} for z in rec["zs"]]
    return k


def opposite(direction):
    return "down" if direction == "up" else "up"


def plan_round(rec):
    """Plan the next round from the centre: each active field one step (a checked field one step each way), plus all
    the steps in their current directions together when there are two or more. A field with no possible step is
    dropped (exhausted). Returns None when planned, else the stop rule ('converged', 'tries')."""
    items, zs = rec["search"]["items"], rec["zs"]
    centre = items[rec["centre"]]["settings"]
    d = rec["rounds"][-1]["decision"]
    singles, steps, d["exhausted"] = [], [], []
    for f in rec["active"]:
        beta = f["path"] == "adjust_beta"
        got = []
        for dr in [f["dir"]] + ([opposite(f["dir"])] if f.get("check") and not beta else []):
            r = step(centre, f["path"], dr, f["factor"])
            if r is not None:
                lab = f"adjust_beta {str(r[0]).lower()}" if beta else f"{_name(f['path'])} {dr} x{f['factor']:.4g} ({r[0]:g})"
                got.append((dr, r, lab))
        if not got:
            d["exhausted"].append(f["path"])
        for dr, r, lab in got:
            singles.append((r[1], lab, f["path"], r[0], dr))
            if dr == f["dir"]:
                steps.append((f, r[0], r[1], lab))
    rec["active"] = [f for f in rec["active"] if f["path"] not in d["exhausted"]]
    d["active"] = copy.deepcopy(rec["active"])
    if not singles:
        return "converged"
    cands = singles
    if len(steps) >= 2:
        s = centre
        for f, v, _, _ in steps:
            s = sweep.set_path(s, f["path"], v)
        try:
            cands.append((core.validate_settings(s), " + ".join(x[3] for x in steps), None, None, None))
        except ValueError as e:
            rec["notes"].append(f"round {rec['round'] + 1}: all steps together skipped: {e}")
    new = sum(not any(it["settings"] == c[0] for it in items) for c in cands)
    if len(rec["search"]["tries"]) + new * len(zs) > SEARCH_MAX_TRIES:
        return "tries"
    rec["round"] += 1
    rec["rounds"].append({"round": rec["round"], "centre": rec["centre"], "centre_score": rec["centre_score"],
                          "decision": None,
                          "candidates": [{"item": _add_item(rec, *c[:4]), "field": c[2], "value": c[3], "dir": c[4]}
                                         for c in cands]})
    return None


def finish_search(rec, stats, rule):
    rec["stop_rule"] = rule
    rec["notes"].append(STOP_NOTES[rule])
    _set_winner(rec, None, None, "search", stats1=stats)


def advance_search(rec, stats):
    """The current round is complete: decide it, then plan the next round or finish the run (winner = proposal
    rank 1 over every settings set the run evaluated on all its z)."""
    if rec["rounds"][-1]["decision"] is not None:
        return
    decide(rec, stats)
    if not rec["active"]:
        rule = "converged"
    elif rec["round"] >= SEARCH_MAX_ROUNDS:
        rule = "rounds"
    else:
        rule = plan_round(rec)
    if rule is not None:
        finish_search(rec, stats, rule)


def search_summary(rec, status):
    items = rec["search"]["items"]
    active = rec["state"] in ACTIVE
    tries_of = {}
    for e in rec["search"]["tries"]:
        tries_of.setdefault(e["item"], []).append(e["id"])
    label = lambda k: items[k]["label"]
    named = lambda fs: [dict(f, label=_name(f["path"])) for f in fs]
    rounds = []
    for r in rec["rounds"]:
        d = r["decision"] and dict(r["decision"], active=named(r["decision"]["active"]))
        rounds.append({"round": r["round"], "centre": r["centre"], "centre_score": r["centre_score"],
                       "centre_diff": core.settings_diff(items[r["centre"]]["settings"]), "decision": d,
                       "candidates": [dict(c, label=label(c["item"]), tries=tries_of.get(c["item"], []))
                                      for c in r["candidates"]]})
    c = rec["centre"]
    return {"id": rec["id"], "created": rec["created"], "zs": rec["zs"], "state": rec["state"], "mode": "search",
            "round": rec["round"], "max_rounds": SEARCH_MAX_ROUNDS, "max_tries": SEARCH_MAX_TRIES,
            "counts": {"search": counts(rec["search"]["tries"], status, active),
                       "round": counts(round_entries(rec), status, active)},
            "centre": {"item": c, "label": label(c), "diff": core.settings_diff(items[c]["settings"]),
                       "score": rec["centre_score"], "gain_vs_paper": gain(rec["centre_score"], rec["paper_score"])},
            "paper_score": rec["paper_score"], "active": named(rec["active"]), "rounds": rounds,
            "stop_rule": rec["stop_rule"], "notes": rec["notes"], "winner": rec["winner"], "error": rec.get("error"),
            "objective": objective(rec)}


# ---- validate the winner on more sections ----

VALIDATE_Z = (4243.0, 8460.0)   # default validation range: the production range
N_VALIDATE = 12                 # sections
KEEP_OUT = 60                   # a section this close to a tuning section moves
MOVE = 70                       # ... this far up, or down past the end of the range
VERDICTS = ("ok", "worse", "fail", "error")


def validation_zs(tuning, lo, hi, snap, n=N_VALIDATE):
    """The validation sections: n evenly spaced over [lo, hi]; one within KEEP_OUT of a tuning section moves MOVE up
    (MOVE down when that passes hi); each is then snapped by snap(z) (nearest stack z with one tile); duplicates after
    snapping are dropped, order kept."""
    pts = [lo + i * (hi - lo) / (n - 1) for i in range(n)] if n > 1 and hi > lo else [lo]
    out = []
    for z in pts:
        if any(abs(z - t) <= KEEP_OUT for t in tuning):
            z = z + MOVE if z + MOVE <= hi else z - MOVE
        z = snap(z)
        if z not in out:
            out.append(z)
    return out


def plan_validation(rec, zs):
    """Plan the validation: the paper settings (item 0) and the winner's settings (item 1) at each z in zs. Dedup in
    the server reuses existing tries (a winner equal to the paper settings is the same try)."""
    items = [{"label": "paper", "path": None, "value": None, "settings": first_items(rec)[0]["settings"]},
             {"label": "winner", "path": None, "value": None, "settings": rec["winner"]["settings"]}]
    rec["validate"] = {"zs": list(zs), "items": items, "tries": plan(items, zs)}


def verdict(p, w, obj="broad"):
    """Verdict of the winner's stats entry w against the paper's p at one z: None while a try is unfinished; 'error'
    for a try that ended in error or was lost (or is done without an objective score); 'fail' when the winner fails
    the guard; 'worse' when its score is higher than paper's (local: local_stripe or local_broad; broad, records
    before local scores: broad, or stripe where both have one); else 'ok'."""
    sts = (p.get("status"), w.get("status"))
    if any(st in ("queued", "running", None) for st in sts):
        return None
    if sts != ("done", "done") or score(p, obj) is None or score(w, obj) is None:
        return "error"
    if w.get("guard") == "fail":
        return "fail"
    if obj != "broad":
        return "worse" if w["local_stripe"] > p["local_stripe"] or w["local_broad"] > p["local_broad"] else "ok"
    if w["broad"] > p["broad"] or (p.get("stripe") is not None and w.get("stripe") is not None
                                   and w["stripe"] > p["stripe"]):
        return "worse"
    return "ok"


def validation_block(rec, stats):
    """{zs, rows, counts, summary} of the validation from the stats of its tries ((item, z) as elsewhere)."""
    zs, rows, obj = rec["validate"]["zs"], [], objective(rec)
    gkey = "gain_broad" if obj == "broad" else "gain_local"   # the objective's gain: worst section and summary
    for z in zs:
        p, w = stats.get((0, z), {}), stats.get((1, z), {})
        v = verdict(p, w, obj)
        usable = v in ("ok", "worse", "fail")
        pick = lambda e: {k: e.get(k) for k in PER_Z_KEYS}
        g = lambda f: gain(f(w), f(p)) if usable else None
        rows.append({"z": z, "paper_try": p.get("id"), "winner_try": w.get("id"), "paper": pick(p), "winner": pick(w),
                     "gain_broad": g(lambda e: e.get("broad")), "gain_stripe": g(lambda e: e.get("stripe")),
                     "gain_local": g(lambda e: score(e, "local")),
                     "gain_local_stripe": g(lambda e: e.get("local_stripe")),
                     "gain_local_broad": g(lambda e: e.get("local_broad")), "verdict": v})
    cnt = {k: sum(r["verdict"] == k for r in rows) for k in VERDICTS}

    def mean(k):
        xs = [r[k] for r in rows if r[k] is not None]
        return sum(xs) / len(xs) if xs else None
    scored = [r for r in rows if r[gkey] is not None]
    worst = min(scored, key=lambda r: (r[gkey], r["z"]), default=None)
    return {"zs": list(zs), "rows": rows, "counts": cnt, "objective": obj,
            "summary": {"mean_gain_broad": mean("gain_broad"), "mean_gain_stripe": mean("gain_stripe"),
                        "mean_gain_local": mean("gain_local"), "mean_gain_local_stripe": mean("gain_local_stripe"),
                        "mean_gain_local_broad": mean("gain_local_broad"),
                        "worst": worst and {"z": worst["z"], "gain_broad": worst["gain_broad"],
                                            "gain_local": worst["gain_local"], "verdict": worst["verdict"]},
                        "adverse": cnt["fail"] + cnt["worse"]}}


def finish_validation(rec, stats):
    """Every validation try is finished: record the verdicts and summary, note adverse effects, the run is done."""
    rec["validation"] = b = validation_block(rec, stats)
    n = b["summary"]["adverse"]
    if n:
        rec["notes"].append(f"winner has adverse effects on {n} section{'s' if n != 1 else ''}")
    rec["state"] = "done"


class AutorunStore(sweep.SweepStore):
    """autorun_NNNN.json files in the try store's root."""
    PREFIX = "autorun"

    def new(self, rec):
        rid = (self.ids() or [0])[-1] + 1
        self.put(dict(rec, id=rid, created=datetime.datetime.now().isoformat(timespec="seconds")))
        return rid

    def put(self, rec):
        core.write_json_atomic(self.path(rec["id"]), rec)

    def mark_interrupted(self):
        """Runs a previous app left in stage 1, 2, search or validate can not go on by themselves; returns their ids."""
        out = []
        for rec in self.all():
            if rec["state"] in ACTIVE:
                self.put(dict(rec, state="interrupted"))
                out.append(rec["id"])
        return out
