import json
import math
import os

import pytest

from hifiem_render.tune import destripe_autorun as ar
from hifiem_render.tune import destripe_core as core
from hifiem_render.tune import destripe_sweep as sweep

ZS = [1.0, 2.0]


def test_odd_rounding_ties_up():
    for v, want in ((96.6, 97), (4, 5), (2, 3), (2.5, 3), (4.5, 5), (9.5, 9), (10, 11), (257.6, 257), (1.8, 1),
                    (112.2, 113), (299.2, 299), (7, 7)):
        assert ar.odd(v) == want, v


def _by_label(items):
    return {it["label"]: k for k, it in enumerate(items)}


def test_stage1_items_count_examples_and_validity():
    items = ar.stage1_items()
    assert len(items) == 62 and items[0]["label"] == "paper" and items[0]["settings"] == core.paper_settings()
    assert len({it["label"] for it in items}) == 62
    keys = {repr(it["settings"]) for it in items}
    assert len(keys) == 62                                          # every setting distinct
    for it in items[1:]:
        assert core.validate_settings(it["settings"]) == it["settings"]
        assert len(core.settings_diff(it["settings"])) == 1         # a single change from paper
        assert sweep.get_path(it["settings"], it["path"]) == it["value"]
    val = lambda path: sorted(it["value"] for it in items[1:] if it["path"] == path)
    assert [val(f"destripe.{i}.bands_len") for i in range(6)] == [
        [97, 257], [97, 257], [97, 257], [121, 321], [151, 401], [181, 481]]
    assert [val(f"destripe.{i}.mask_len") for i in range(6)] == [
        [3, 11], [5, 19], [7, 27], [9, 39], [21, 87], [37, 151]]
    assert val("destripe.0.max_angle") == [2.4, 9.6] and val("destripe.5.max_ratio") == [0.15, 0.6]
    assert val("destripe.0.thresh_mul") == [1.0, 2.5] and val("destripe.1.thresh_mul") == []
    assert val("details.len") == [113, 299] and val("details.start") == [1.26, 3.36]
    assert val("details.mul") == [12, 32] and val("adjust_beta") == [False]
    assert "scale 5 bands_len x1.6 (401)" in _by_label(items)


def test_stage1_clamping_and_drops():
    p = core.paper_settings()
    p["destripe"][0].update(bands_len=9, mask_len=7)       # bands x0.6 -> 5, clamped to mask+2 = 9: dropped
    p["destripe"][1].update(bands_len=801, mask_len=401)   # bands x1.6 -> 1281, clamped to 1001; mask x2 -> 799
    p["details"]["len"] = 3                                # x0.6 -> 1, clamped to 3: dropped
    items = ar.stage1_items(p)
    val = lambda path: sorted(it["value"] for it in items[1:] if it["path"] == path)
    assert val("destripe.0.bands_len") == [15]             # 14.4 -> 15
    assert val("destripe.0.mask_len") == [3]               # x2 -> 15 clamped to bands-2 = 7: dropped; x0.5 -> 3
    assert val("destripe.1.bands_len") == [481, 1001]
    assert val("destripe.1.mask_len") == [201, 799]        # 802 -> 803 clamped to 799
    assert val("details.len") == [5]                       # 4.8 -> 5
    assert len(items) == 62 - 3
    for it in items:
        core.validate_settings(it["settings"])


def _stats(items, broad, zs=ZS, guard=None, status=None, local=None):
    """Synthetic per-(item, z) stats: broad(label, z), every try done and passing unless guard/status say otherwise.
    local_broad is local(label, z) (default the broad), local_stripe 0, so the local score equals the broad one unless
    local is given."""
    out = {}
    for k, it in enumerate(items):
        for z in zs:
            b = broad(it["label"], z)
            out[(k, z)] = {"id": 1000 + k * 10 + int(z), "status": (status or {}).get((it["label"], z), "done"),
                           "broad": b, "damage": 0.1, "guard": (guard or {}).get((it["label"], z), "pass"),
                           "local_stripe": 0.0, "local_broad": b if local is None else local(it["label"], z)}
    return out


GAINS = {"scale 5 bands_len x1.6 (401)": 2.0, "scale 5 bands_len x0.6 (151)": 1.0,
         "scale 6 mask_len x2 (151)": 1.0, "details.mul x0.6 (12)": 0.3, "adjust_beta false": 0.1,
         "scale 2 max_ratio 0.15": 0.05}


def _broad(gains):
    return lambda label, z: 10.0 - gains.get(label, 0.0)


def test_select_fields_eligibility_and_top4():
    items = ar.stage1_items()
    gains = dict(GAINS, **{"scale 1 max_angle 9.6": 5.0, "scale 3 max_angle 9.6": 4.0, "scale 4 max_ratio 0.6": -1})
    b = _broad(gains)
    skew = lambda label, z: b(label, z) + (0.5 if label == "scale 6 mask_len x2 (151)" and z == 1.0 else
                                           -0.5 if label == "scale 6 mask_len x2 (151)" else 0)   # mean gain still 1.0
    st = _stats(items, skew, guard={("scale 1 max_angle 9.6", 2.0): "fail"},
                status={("scale 3 max_angle 9.6", 1.0): "error"})
    fields = ar.select_fields(items, ZS, st)
    assert [f["label"] for f in fields] == ["scale 5 bands_len x1.6 (401)", "scale 6 mask_len x2 (151)",
                                            "details.mul x0.6 (12)", "adjust_beta false"]
    assert [f["improvement"] for f in fields] == [2.0, 1.0, 0.3, 0.1]
    assert fields[0]["path"] == "destripe.4.bands_len" and fields[0]["value"] == 401
    # an unknown guard (no usable paper damage) is not a pass
    st = _stats(items, _broad(GAINS), guard={("scale 5 bands_len x1.6 (401)", 1.0): "unknown"})
    assert ar.select_fields(items, ZS, st)[0]["label"] == "scale 5 bands_len x0.6 (151)"
    # the paper try missing at a z: no improvement can be computed
    st = _stats(items, _broad(GAINS), status={("paper", 2.0): "error"})
    assert ar.select_fields(items, ZS, st) == []


def test_combinations_all_on_off_and_invalid_skipped():
    paper = core.paper_settings()
    items = ar.stage1_items()
    fields = ar.select_fields(items, ZS, _stats(items, _broad(GAINS)))
    cands, notes = ar.combinations(paper, fields)
    assert len(cands) == 16 and notes == [] and cands[0]["settings"] == paper and cands[0]["label"] == "paper"
    assert len({repr(c["settings"]) for c in cands}) == 16
    assert cands[-1]["on"] == [f["label"] for f in fields]
    assert sorted(len(c["on"]) for c in cands) == [0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4]
    bad = [{"path": "destripe.0.bands_len", "value": 7, "label": "b7"},
           {"path": "destripe.0.mask_len", "value": 11, "label": "m11"}]
    cands, notes = ar.combinations(paper, bad)
    assert [c["label"] for c in cands] == ["paper", "m11", "b7"]
    assert len(notes) == 1 and "b7 + m11" in notes[0] and "mask_len" in notes[0]


def test_winner_choice():
    items = ar.stage1_items()
    gains = {"scale 1 max_angle 9.6": 5.0, "scale 2 max_angle 9.6": 4.0, "scale 3 max_angle 9.6": 3.0,
             "details.len x0.6 (113)": 1.0}
    st = _stats(items, _broad(gains), guard={("scale 1 max_angle 9.6", 1.0): "fail"},
                status={("scale 2 max_angle 9.6", 2.0): "lost"})
    assert items[ar.winner(items, ZS, st)]["label"] == "scale 3 max_angle 9.6"
    none = _stats(items, _broad({}), guard={(it["label"], 1.0): "fail" for it in items})
    assert ar.winner(items, ZS, none) is None
    w = ar.winner_record(items, ZS, st, "stage1")
    assert w["label"] == "scale 3 max_angle 9.6" and w["mean_broad"] == 7.0 and w["stage"] == "stage1"
    assert w["diff"] == ["scale 3 max_angle 9.6"] and w["settings"] == items[w["item"]]["settings"]
    assert [(p["z"], p["broad"], p["damage"]) for p in w["per_z"]] == [(1.0, 7.0, 0.1), (2.0, 7.0, 0.1)]
    assert all(isinstance(p["try"], int) for p in w["per_z"])
    assert ar.winner_record(items, ZS, none, "stage1") is None


def test_finish_stage1_plans_stage2():
    rec = ar.new_record(ZS, ar.stage1_items())
    assert rec["state"] == "stage1" and len(rec["stage1"]["tries"]) == 124
    assert all(e["id"] is None for e in rec["stage1"]["tries"])
    ar.finish_stage1(rec, _stats(rec["stage1"]["items"], _broad(GAINS)))
    s2 = rec["stage2"]
    assert rec["state"] == "stage2" and not s2["skipped"] and len(s2["fields"]) == 4
    assert len(s2["items"]) == 16 and len(s2["tries"]) == 32 and all(e["id"] is None for e in s2["tries"])
    assert rec["winner"] is None


def test_finish_stage1_skipped_with_fewer_than_two_fields():
    rec = ar.new_record(ZS, ar.stage1_items())
    ar.finish_stage1(rec, _stats(rec["stage1"]["items"], _broad({"details.len x0.6 (113)": 1.0})))
    assert rec["state"] == "validate" and rec["stage2"]["skipped"] and "no combination candidates" in rec["notes"]
    assert len(rec["stage2"]["fields"]) == 1 and rec["stage2"]["tries"] == []
    assert rec["winner"]["label"] == "details.len x0.6 (113)" and rec["winner"]["stage"] == "stage1"


def test_finish_stage2_winner():
    rec = ar.new_record(ZS, ar.stage1_items())
    ar.finish_stage1(rec, _stats(rec["stage1"]["items"], _broad(GAINS)))
    cands = rec["stage2"]["items"]
    total = lambda label, z: 10.0 - sum(GAINS.get(x, 0) for x in label.split(" + "))
    ar.finish_stage2(rec, _stats(cands, total))
    assert rec["state"] == "validate" and rec["winner"]["stage"] == "stage2" and len(rec["winner"]["diff"]) == 4
    assert rec["winner"]["mean_broad"] == pytest.approx(10 - 3.4)
    rec2 = ar.new_record(ZS, ar.stage1_items())
    ar.finish_stage1(rec2, _stats(rec2["stage1"]["items"], _broad(GAINS)))
    ar.finish_stage2(rec2, _stats(rec2["stage2"]["items"], total, guard={(c["label"], 1.0): "fail"
                                                                         for c in rec2["stage2"]["items"]}))
    assert rec2["state"] == "done" and rec2["winner"] is None and any("winner" in n for n in rec2["notes"])


def test_cap():
    ar.check_cap(62, 5)                     # (62 + 11) x 5 = 365
    with pytest.raises(ValueError, match="438 tries"):
        ar.check_cap(62, 6)
    assert ar.max_stage2_new(3) == 33


def test_counts_complete_and_reset_missing():
    entries = [{"id": None, "item": 0, "z": 1.0, "reused": False}] + [
        {"id": i, "item": i, "z": 1.0, "reused": i == 5} for i in range(1, 8)]
    status = {1: "done", 2: "running", 3: "queued", 4: "error", 5: "lost", 6: "cancelled", 7: "done"}
    assert ar.counts(entries, status, active=True) == {"done": 2, "running": 1, "queued": 2, "failed": 3, "total": 8}
    assert ar.counts(entries, status, active=False) == {"done": 2, "running": 1, "queued": 1, "failed": 4, "total": 8}
    assert not ar.complete(entries, status)
    assert ar.complete(entries[1:2] + entries[4:], status)
    assert not ar.complete(entries[1:3], status)
    assert ar.reset_missing(entries, status) == 3          # lost + cancelled reset, plus the never-submitted one
    assert [e["id"] for e in entries] == [None, 1, 2, 3, 4, None, None, 7]
    assert entries[5]["reused"] is False


def test_store_roundtrip_and_interrupted(tmp_path):
    st = ar.AutorunStore(str(tmp_path))
    rid = st.new(ar.new_record(ZS, ar.stage1_items()))
    assert rid == 1 and st.ids() == [1] and os.path.exists(tmp_path / "autorun_0001.json")
    rec = st.get(1)
    assert rec["id"] == 1 and rec["created"] and rec["zs"] == ZS
    rec["state"] = "stage2"
    st.put(rec)
    st.new(dict(ar.new_record(ZS, ar.stage1_items()), state="done"))
    assert st.mark_interrupted() == [1]
    assert [r["state"] for r in st.all()] == ["interrupted", "done"]
    assert sweep.SweepStore(str(tmp_path)).ids() == []        # the two record kinds do not mix
    sweep.SweepStore(str(tmp_path)).new({"tries": []})
    assert st.ids() == [1, 2]


def test_summary():
    rec = dict(ar.new_record(ZS, ar.stage1_items()), id=3, created="x")
    rec["stage1"]["tries"][0]["id"] = 11
    s = ar.summary(rec, {11: "done"})
    assert s["id"] == 3 and s["state"] == "stage1" and s["zs"] == ZS
    assert s["counts"]["stage1"] == {"done": 1, "running": 0, "queued": 123, "failed": 0, "total": 124}
    assert s["counts"]["stage2"] is None and s["fields"] == [] and s["winner"] is None and s["notes"] == []
    assert s["error"] is None and ar.summary(dict(rec, error="E"), {})["error"] == "E"
    assert "stage1" not in s and "stage2" not in s          # a summary, not the per-try plan


def _two_stage():
    rec = ar.new_record(ZS, ar.stage1_items())
    s1 = _stats(rec["stage1"]["items"], _broad(GAINS))
    ar.finish_stage1(rec, s1)
    total = lambda label, z: 10.0 - sum(GAINS.get(x, 0) for x in label.split(" + "))
    s2 = _stats(rec["stage2"]["items"], total)
    return rec, s1, s2


def test_proposals_rank_dedup_and_paper_reported():
    rec, s1, s2 = _two_stage()
    r = ar.rank_proposals(rec, s1, s2, 10)
    p = r["proposals"]
    assert [x["rank"] for x in p] == list(range(1, 11))
    assert len(p[0]["diff"]) == 4 and p[0]["mean_broad"] == pytest.approx(10 - 3.4)
    assert [x["mean_broad"] for x in p] == sorted(x["mean_broad"] for x in p)
    keys = [repr(x["settings"]) for x in p]
    assert len(set(keys)) == 10                                  # a settings set in both stages counts once
    assert r["incomplete"] == 0 and r["excluded_guard"] == 0
    assert r["paper"]["mean_broad"] == 10.0 and not any(x["is_paper"] for x in p)
    assert [(q["z"], isinstance(q["try"], int)) for q in p[0]["per_z"]] == [(1.0, True), (2.0, True)]
    assert set(p[0]) >= {"rank", "settings", "diff", "mean_broad", "mean_stripe", "mean_damage", "per_z",
                         "is_paper", "is_winner"}
    assert len(ar.rank_proposals(rec, s1, s2, 3)["proposals"]) == 3


def test_proposals_exclusions_ties_and_provisional():
    rec, s1, s2 = _two_stage()
    rec["objective"] = "broad"                                    # ties on broad: a run made before local scores
    items = rec["stage1"]["items"]
    lab = lambda k: items[k]["label"]
    # guard failure at one z excludes; a not-done try at one z makes it incomplete
    bad = _by_label(items)["scale 5 bands_len x1.6 (401)"]
    s1[(bad, 2.0)]["guard"] = "fail"
    lost = _by_label(items)["scale 6 mask_len x2 (151)"]
    s1[(lost, 1.0)]["status"] = "lost"
    s2 = {}                                                       # stage 2 not yet run
    r = ar.rank_proposals(rec, s1, s2, 100)
    got = {x["label"] for x in r["proposals"]}
    assert lab(bad) not in got and lab(lost) not in got
    assert r["excluded_guard"] == 1 and r["incomplete"] == 1 + 11   # lost + the 11 stage-2 combinations not yet run
    # tie on broad -> lower mean stripe first, then lower damage
    a, b = _by_label(items)["details.len x0.6 (113)"], _by_label(items)["adjust_beta false"]
    for z in ZS:
        s1[(a, z)].update(broad=5.0, stripe=2.0, damage=0.1)
        s1[(b, z)].update(broad=5.0, stripe=1.0, damage=0.3)
    p = ar.rank_proposals(rec, s1, None, 2)["proposals"]
    assert [x["label"] for x in p] == ["adjust_beta false", "details.len x0.6 (113)"]
    s1[(a, 1.0)]["stripe"] = s1[(a, 2.0)]["stripe"] = 1.0
    p = ar.rank_proposals(rec, s1, None, 2)["proposals"]
    assert [x["label"] for x in p] == ["details.len x0.6 (113)", "adjust_beta false"]
    # 'unknown' guard is not a pass; paper unfinished -> its means are None
    s1[(a, 1.0)]["guard"] = "unknown"
    assert "details.len x0.6 (113)" not in {x["label"] for x in ar.rank_proposals(rec, s1, None)["proposals"]}
    s1[(0, 1.0)]["status"] = "queued"
    r = ar.rank_proposals(rec, s1, None)
    assert r["paper"]["mean_broad"] is None and all(not x["is_paper"] for x in r["proposals"])


def test_proposals_paper_in_list_and_winner_is_rank1():
    rec = ar.new_record(ZS, ar.stage1_items())
    s1 = _stats(rec["stage1"]["items"], _broad({}))              # nothing improves: paper ties the rest
    p = ar.rank_proposals(rec, s1, None, 100)["proposals"]
    assert sum(x["is_paper"] for x in p) == 1
    rec, s1, s2 = _two_stage()
    ar.finish_stage2(rec, s2, s1)
    top = ar.rank_proposals(rec, s1, s2, 10)["proposals"]
    assert top[0]["is_winner"] and not any(x["is_winner"] for x in top[1:])
    assert rec["winner"]["settings"] == top[0]["settings"] and rec["winner"]["stage"] == "stage2"
    assert rec["winner"]["mean_broad"] == pytest.approx(10 - 3.4)


def test_winner_can_be_a_stage1_variant_when_it_beats_every_combination():
    rec, s1, s2 = _two_stage()
    k = _by_label(rec["stage1"]["items"])["scale 1 max_angle 9.6"]     # not one of the four selected fields
    for z in ZS:
        s1[(k, z)].update(broad=1.0, local_broad=1.0)
    ar.finish_stage2(rec, s2, s1)
    assert rec["winner"]["stage"] == "stage1" and rec["winner"]["label"] == "scale 1 max_angle 9.6"


# ---- search mode: pattern search until convergence ----

def test_search_step_rounding_clamping_and_exhaustion():
    p = core.paper_settings()
    assert ar.step_value(p, "destripe.4.bands_len", "up", 1.6) == 401          # 401.6 -> nearest odd
    assert ar.step_value(p, "destripe.0.bands_len", "down", 161 / 97) == 97
    assert ar.step_value(p, "destripe.0.mask_len", "down", 5 / 3) == 3
    assert ar.step_value(p, "destripe.0.mask_len", "down", 1.6) == 3             # 3.125 -> 3
    assert ar.step_value(p, "destripe.0.mask_len", "up", 1.09) is None         # 5.45 -> 5: exhausted
    assert ar.step_value(p, "destripe.0.max_angle", "up", math.sqrt(1.6)) == 6.072   # 6.0716: 4 significant digits
    assert ar.step_value(p, "details.start", "down", 1 / 0.6) == 1.26
    assert ar.step_value(p, "destripe.0.thresh_mul", "up", 1.125) == 1.879
    q = core.paper_settings()
    q["destripe"][0].update(bands_len=9, mask_len=7)
    q["destripe"][1].update(bands_len=801, mask_len=401)
    q["details"]["len"] = 3
    assert ar.step_value(q, "destripe.0.mask_len", "up", 2) is None            # 15 clamped to bands - 2 = 7
    assert ar.step_value(q, "destripe.0.bands_len", "down", 1.6) is None       # 5 clamped to mask + 2 = 9
    assert ar.step_value(q, "destripe.1.bands_len", "up", 1.6) == 1001         # clamped to 1001
    assert ar.step_value(q, "destripe.1.mask_len", "up", 2) == 799             # 803 clamped to bands - 2
    assert ar.step_value(q, "details.len", "down", 1.6) is None                # 1 clamped to 3
    q["destripe"][1]["bands_len"] = 1001
    assert ar.step_value(q, "destripe.1.bands_len", "up", 1.13) is None
    # a step that fails validate_settings is exhausted too
    q["destripe"][2]["max_ratio"] = 0.8
    assert ar.step(q, "destripe.2.max_ratio", "up", 1.6) is None               # 1.28 > 1
    v, s = ar.step(p, "destripe.4.bands_len", "up", 1.6)
    assert v == 401 and s["destripe"][4]["bands_len"] == 401 and core.validate_settings(s) == s
    # adjust_beta: the step sets the value itself
    assert ar.step_value(p, "adjust_beta", False, None) is False
    assert ar.step_value(sweep.set_path(p, "adjust_beta", False), "adjust_beta", False, None) is None


def test_search_shrink_sequence_and_minimum():
    seq = [1.6]
    while not ar.at_min(seq[-1]):
        seq.append(ar.shrink(seq[-1]))
    assert [round(f, 3) for f in seq] == [1.6, 1.265, 1.125]
    seq = [2.0]
    while not ar.at_min(seq[-1]):
        seq.append(ar.shrink(seq[-1]))
    assert [round(f, 3) for f in seq] == [2.0, 1.414, 1.189, 1.091]
    assert ar.at_min(1.13) and not ar.at_min(1.1301) and ar.at_min(None)       # adjust_beta has no factor


def _fill(rec, score, stats, next_id=None):
    """Give every unsubmitted entry of a search record an id and synthetic stats from score(settings, z) ->
    (broad, guard) or (broad, guard, local); local_broad = local (default the broad), local_stripe 0; returns stats
    (updated in place)."""
    items = rec["search"]["items"]
    nid = max([e["id"] for e in rec["search"]["tries"] if e["id"] is not None] or [0]) + 1
    for e in rec["search"]["tries"]:
        if e["id"] is None:
            broad, guard, *loc = score(items[e["item"]]["settings"], e["z"])
            e["id"] = nid
            stats[(e["item"], e["z"])] = {"id": nid, "status": "done", "broad": broad, "stripe": 1.0,
                                          "damage": 0.1, "guard": guard, "local_stripe": 0.0,
                                          "local_broad": loc[0] if loc else broad}
            nid += 1
    return stats


def _drive(rec, score, stats=None, limit=50):
    stats = {} if stats is None else stats
    for _ in range(limit):
        if rec["state"] != "search":
            return stats
        _fill(rec, score, stats)
        ar.advance_search(rec, stats)
    raise AssertionError("the search did not stop")


def _ln2(s, path, opt):
    return math.log(sweep.get_path(s, path) / opt) ** 2


OPT = {"destripe.4.bands_len": 641, "destripe.5.mask_len": 151, "details.mul": 7.2}


def _smooth(s, z):
    """A smooth objective with its optimum two steps up (bands_len 251 -> 401 -> 641), one step up (mask_len 75 ->
    151) and two steps down (mul 20 -> 12 -> 7.2) from paper: a fixed-direction search can reach it. Any other change
    costs a little; max_angle 9.6 at scale 1 scores best of all but fails the guard."""
    p = core.paper_settings()
    broad = 10.0 * (1 + sum(_ln2(s, k, v) for k, v in OPT.items()))
    broad += sum(0.5 * _ln2(s, k, sweep.get_path(p, k)) for k in sweep.all_paths()
                 if k not in OPT and k != "adjust_beta" and sweep.get_path(s, k) != sweep.get_path(p, k)
                 and k != "destripe.0.max_angle")
    trap = s["destripe"][0]["max_angle"] > 4.8
    return broad - (20.0 if trap else 0.0), "fail" if trap else "pass"


def test_search_initial_fields_from_round0():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    assert rec["state"] == "search" and rec["mode"] == "search" and rec["round"] == 0
    assert len(rec["search"]["tries"]) == 124 and len(rec["rounds"][0]["candidates"]) == 62
    st = _fill(rec, _smooth, {})
    fields = {f["path"]: f for f in ar.initial_fields(rec["search"]["items"], ZS, st)}
    assert set(fields) == set(OPT)                                              # the guard failure is never active
    assert fields["destripe.4.bands_len"]["dir"] == "up"
    assert fields["destripe.4.bands_len"]["factor"] == pytest.approx(401 / 251)
    assert fields["details.mul"]["dir"] == "down" and fields["details.mul"]["factor"] == pytest.approx(1 / 0.6)
    assert fields["destripe.5.mask_len"]["dir"] == "up" and fields["destripe.5.mask_len"]["factor"] == pytest.approx(151 / 75)
    beta = lambda s, z: (9.0 if not s["adjust_beta"] else 10.0, "pass")
    rec = ar.new_search_record(ZS, ar.stage1_items())
    fields = ar.initial_fields(rec["search"]["items"], ZS, _fill(rec, beta, {}))
    assert fields == [{"path": "adjust_beta", "dir": False, "factor": None}]


def _round1(active, score):
    """A search record whose round 0 is decided and whose round 1, from paper, has the given active fields."""
    rec = ar.new_search_record(ZS, ar.stage1_items())
    st = _fill(rec, score, {})
    ar.decide(rec, st)
    rec["rounds"] = rec["rounds"][:1]
    rec["active"] = active
    assert ar.plan_round(rec) is None
    return rec, _fill(rec, score, st)


A, B, C = "destripe.4.bands_len", "destripe.5.mask_len", "details.mul"


def _three(gain_a, gain_b, gain_c, combo=None):
    """Round-1 scores: paper 10; a single step of A, B, C gives 10 - gain; all together 10 - combo."""
    p = core.paper_settings()

    def score(s, z):
        moved = [k for k in (A, B, C) if sweep.get_path(s, k) != sweep.get_path(p, k)]
        if len(moved) == 3:
            return 10.0 - (combo if combo is not None else 0.0), "pass"
        if len(moved) == 1 and sweep.get_path(s, moved[0]) not in (401, 151, 12.0):   # not a round-0 variant
            return 10.0 - {A: gain_a, B: gain_b, C: gain_c}[moved[0]], "pass"
        return 10.0, "pass"
    return score


def test_search_round1_candidates_singles_and_combined():
    rec, st = _round1([{"path": A, "dir": "up", "factor": 2.0}, {"path": B, "dir": "down", "factor": 1.6},
                       {"path": C, "dir": "down", "factor": 1.1}], _three(0, 0, 0))
    r1 = rec["rounds"][1]
    assert r1["round"] == 1 and r1["centre"] == 0 and r1["decision"] is None and rec["round"] == 1
    items = rec["search"]["items"]
    vals = [(c["field"], c["value"]) for c in r1["candidates"]]
    assert vals == [(A, 503), (B, 47), (C, 18.18), (None, None)]               # 502 ties up to 503
    comb = items[r1["candidates"][-1]["item"]]["settings"]
    assert (comb["destripe"][4]["bands_len"], comb["destripe"][5]["mask_len"], comb["details"]["mul"]) == (503, 47, 18.18)
    assert len(rec["search"]["tries"]) == 124 + 4 * 2


def test_search_decision_big_gain():
    # A gains 2 % (>= 0.5 %), B does not, C does not and is at the minimum; the combination gains most
    rec, st = _round1([{"path": A, "dir": "up", "factor": 2.0}, {"path": B, "dir": "down", "factor": 1.6},
                       {"path": C, "dir": "down", "factor": 1.1}], _three(0.2, -0.1, 0.0, combo=0.3))
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    comb = rec["rounds"][1]["candidates"][-1]["item"]
    assert d["branch"] == "big" and d["chosen"] == comb and d["best_gain"] == pytest.approx(0.03)
    assert rec["centre"] == comb and rec["centre_score"] == pytest.approx(9.7)
    assert {f["path"]: f["factor"] for f in rec["active"]} == {A: 2.0, B: pytest.approx(math.sqrt(1.6)), C: 1.1}
    assert {f["path"]: f["check"] for f in rec["active"]} == {A: False, B: True, C: True}
    assert d["shrunk"] == [B] and d["dropped"] == [] and d["checked"] == [B, C] and d["flipped"] == []


def test_search_decision_small_gain():
    rec, st = _round1([{"path": A, "dir": "up", "factor": 2.0}, {"path": B, "dir": "down", "factor": 1.6},
                       {"path": C, "dir": "down", "factor": 1.1}], _three(0.02, 0.015, 0.03))   # 0.2, 0.15, 0.3 %
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    assert d["branch"] == "small" and d["best_gain"] == pytest.approx(0.003)
    assert rec["search"]["items"][rec["centre"]]["settings"]["details"]["mul"] == 18.18   # C's single, 0.3 %
    assert {f["path"]: f["factor"] for f in rec["active"]} == {A: pytest.approx(math.sqrt(2)),
                                                               B: pytest.approx(math.sqrt(1.6)), C: 1.1}
    assert {f["path"]: f["check"] for f in rec["active"]} == {A: False, B: False, C: True}   # A, B gained a little
    assert d["shrunk"] == [A, B] and d["dropped"] == [] and d["checked"] == [C]


def test_search_decision_no_gain_and_guard_failure_never_chosen():
    p = core.paper_settings()
    base = _three(-0.1, -0.2, -0.3)

    def score(s, z):
        if s["destripe"][4]["bands_len"] == 503 and s["destripe"][5]["mask_len"] == 75:   # A's single: best, guard fail
            return 1.0, "fail"
        return base(s, z)
    rec, st = _round1([{"path": A, "dir": "up", "factor": 2.0}, {"path": B, "dir": "down", "factor": 1.6},
                       {"path": C, "dir": "down", "factor": 1.1}], score)
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    assert d["branch"] == "none" and d["chosen"] is None and rec["centre"] == 0
    a_cand = rec["rounds"][1]["candidates"][0]
    assert a_cand["eligible"] is False and a_cand["score"] == 1.0
    assert {f["path"]: f["factor"] for f in rec["active"]} == {A: pytest.approx(math.sqrt(2)),
                                                               B: pytest.approx(math.sqrt(1.6)), C: 1.1}
    assert all(f["check"] for f in rec["active"]) and d["checked"] == [A, B, C]
    assert d["dropped"] == [] and rec["search"]["items"][0]["settings"] == p


def test_search_converges_on_a_smooth_objective():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    st = _drive(rec, _smooth)
    assert rec["state"] == "validate" and rec["stop_rule"] == "converged" and rec["active"] == []
    assert 1 <= rec["round"] <= ar.SEARCH_MAX_ROUNDS and len(rec["search"]["tries"]) <= ar.SEARCH_MAX_TRIES
    w = rec["winner"]["settings"]
    assert {k: sweep.get_path(w, k) for k in OPT} == OPT                         # the known optimum
    assert w == rec["search"]["items"][rec["centre"]]["settings"]
    assert w["destripe"][0]["max_angle"] == 4.8                                  # the guard failure never chosen
    for r in rec["rounds"]:
        ch = r["decision"]["chosen"]
        assert ch is None or next(c for c in r["candidates"] if c["item"] == ch)["eligible"]
    top = ar.rank_proposals(rec, st, None, 10)
    assert top["proposals"][0]["is_winner"] and top["proposals"][0]["settings"] == w
    assert top["paper"]["mean_broad"] == pytest.approx(_smooth(core.paper_settings(), 1.0)[0])
    assert len(core.settings_diff(w)) == 3


def _mul_down(s, z):
    return 1.0 + s["details"]["mul"], "pass"      # lower mul is always better by much more than 0.5 %


def test_search_round_cap():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    _drive(rec, _mul_down)
    assert rec["state"] == "validate" and rec["stop_rule"] == "rounds" and rec["round"] == ar.SEARCH_MAX_ROUNDS == 8
    assert [r["round"] for r in rec["rounds"]] == list(range(9)) and rec["active"]
    assert any("8 search rounds" in n for n in rec["notes"])


def test_search_try_cap():
    zs = [float(z) for z in range(1, 10)]                            # 62 x 9 = 558 in round 0, then 9 per round
    rec = ar.new_search_record(zs, ar.stage1_items())
    _drive(rec, _mul_down)
    assert rec["state"] == "validate" and rec["stop_rule"] == "tries"
    assert 600 - 9 < len(rec["search"]["tries"]) <= 600 and any("600 tries" in n for n in rec["notes"])
    ar.check_search_cap(62, 9)
    with pytest.raises(ValueError, match="620 tries"):
        ar.check_search_cap(62, 10)


def test_search_no_improving_field_converges_at_round0():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    _drive(rec, lambda s, z: (10.0, "pass"))
    assert rec["state"] == "validate" and rec["stop_rule"] == "converged" and rec["round"] == 0
    assert rec["winner"] is not None and len(rec["rounds"]) == 1


def test_search_resume_does_not_redecide_a_recorded_round():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    st = {}
    for _ in range(3):                                                # decide rounds 0, 1 and 2
        _fill(rec, _smooth, st)
        ar.advance_search(rec, st)
    assert rec["round"] == 3 and rec["state"] == "search"
    decided = json.dumps(rec["rounds"][:3], sort_keys=True)
    old_ids = {e["id"] for e in rec["search"]["tries"]} - {None}
    # round 3 was submitted, then the app died: its tries are lost; older rounds have lost tries too
    _fill(rec, _smooth, st)
    cur = {c["item"] for c in rec["rounds"][3]["candidates"]}
    status = {e["id"]: ("lost" if e["item"] in cur or e["item"] == 5 else "done") for e in rec["search"]["tries"]}
    n = ar.reset_missing(ar.round_entries(rec), status)
    assert n == len(cur) * 2 and 5 not in cur                         # only the current round's tries
    assert all(e["id"] is not None for e in rec["search"]["tries"] if e["item"] not in cur)
    _drive(rec, lambda s, z: (_smooth(s, z)[0] + 1.0, "pass"), st)       # a different objective from now on
    assert json.dumps(rec["rounds"][:3], sort_keys=True) == decided       # never re-made
    assert old_ids <= {e["id"] for e in rec["search"]["tries"]}


def test_search_decide_is_a_noop_on_a_decided_round():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    st = _fill(rec, _smooth, {})
    ar.advance_search(rec, st)                         # round 0 decided, round 1 planned
    snap = json.dumps(rec, sort_keys=True)
    rec["rounds"][-1]["decision"] = {"branch": "none"}
    ar.decide(rec, st)
    assert rec["rounds"][-1]["decision"] == {"branch": "none"}
    rec["rounds"][-1]["decision"] = None
    assert json.dumps(rec, sort_keys=True) == snap


def test_search_summary_and_entries():
    rec = dict(ar.new_search_record(ZS, ar.stage1_items()), id=4, created="x")
    st = _fill(rec, _smooth, {})
    ar.advance_search(rec, st)
    status = {e["id"]: "done" for e in rec["search"]["tries"] if e["id"] is not None}
    s = ar.summary(rec, status)
    assert s["mode"] == "search" and s["state"] == "search" and s["round"] == 1
    assert s["counts"]["search"]["total"] == len(rec["search"]["tries"]) and s["counts"]["round"]["total"] >= 2
    assert s["centre"]["diff"] == [] and s["centre"]["score"] == pytest.approx(_smooth(core.paper_settings(), 1)[0])
    assert s["centre"]["gain_vs_paper"] == 0
    assert {f["path"] for f in s["active"]} == set(OPT) and all("label" in f for f in s["active"])
    r0 = s["rounds"][0]
    assert r0["round"] == 0 and r0["decision"]["branch"] == "start" and len(r0["candidates"]) == 62
    assert all(len(c["tries"]) == 2 and "label" in c for c in r0["candidates"])
    assert s["rounds"][1]["decision"] is None and s["stop_rule"] is None
    assert ar.entries(rec) == rec["search"]["tries"] and ar.summary(dict(ar.new_record(ZS, ar.stage1_items()), id=1,
                                                                            created="x"), {})["mode"] == "staged"


# ---- direction check (revision 2026-11-18): after a shrink without gain, both directions ----

def _dir_score(gains):
    """paper 10; a single step of field k in direction d gives 10 - gains[(k, d)] (0 if absent); others 10."""
    p = core.paper_settings()

    def score(s, z):
        moved = [k for k in (A, B, C) if sweep.get_path(s, k) != sweep.get_path(p, k)]
        if len(moved) == 1 and sweep.get_path(s, moved[0]) not in (401, 151, 12.0):
            k = moved[0]
            d = "up" if sweep.get_path(s, k) > sweep.get_path(p, k) else "down"
            return 10.0 - gains.get((k, d), 0.0), "pass"
        return 10.0, "pass"
    return score


def test_search_checked_field_is_tried_both_ways_combination_keeps_direction():
    rec, st = _round1([{"path": A, "dir": "up", "factor": 1.6, "check": True},
                       {"path": B, "dir": "down", "factor": 1.6}], _dir_score({}))
    r1 = rec["rounds"][1]
    assert [(c["field"], c["dir"], c["value"]) for c in r1["candidates"]] == [
        (A, "up", 401), (A, "down", 157), (B, "down", 47), (None, None, None)]
    comb = rec["search"]["items"][r1["candidates"][-1]["item"]]["settings"]
    assert comb["destripe"][4]["bands_len"] == 401 and comb["destripe"][5]["mask_len"] == 47   # current directions


def test_search_direction_flips_when_the_opposite_gains_more():
    rec, st = _round1([{"path": A, "dir": "up", "factor": 1.6, "check": True},
                       {"path": B, "dir": "down", "factor": 1.6, "check": True}],
                      _dir_score({(A, "up"): -0.1, (A, "down"): 0.2, (B, "down"): 0.05, (B, "up"): 0.01}))
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    assert d["branch"] == "big" and d["flipped"] == [A]
    f = {x["path"]: x for x in rec["active"]}
    assert f[A]["dir"] == "down" and f[A]["factor"] == 1.6 and f[A]["check"] is False   # gained: same factor
    assert f[B]["dir"] == "down" and f[B]["factor"] == 1.6                               # current direction gains more
    assert rec["search"]["items"][rec["centre"]]["settings"]["destripe"][4]["bands_len"] == 157


def test_search_dropped_only_after_both_directions_fail_at_the_minimum():
    # at the minimum, only the current direction tried: kept, both ways next round
    rec, st = _round1([{"path": A, "dir": "up", "factor": 1.1}, {"path": B, "dir": "up", "factor": 1.1, "check": True}],
                      _dir_score({(A, "up"): -0.1, (B, "up"): -0.1, (B, "down"): -0.1}))
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    assert d["branch"] == "none" and d["dropped"] == [B] and d["checked"] == [A]
    assert rec["active"] == [{"path": A, "dir": "up", "factor": 1.1, "check": True}]
    assert ar.plan_round(rec) is None
    assert [(c["field"], c["dir"]) for c in rec["rounds"][2]["candidates"]] == [(A, "up"), (A, "down")]
    _fill(rec, _dir_score({(A, "up"): -0.1, (A, "down"): -0.1}), st)
    ar.decide(rec, st)
    assert rec["rounds"][2]["decision"]["dropped"] == [A] and rec["active"] == []


def test_search_adjust_beta_is_not_direction_checked():
    beta = [{"path": "adjust_beta", "dir": False, "factor": None}]
    rec, st = _round1(beta, lambda s, z: (10.0 if not s["adjust_beta"] else 10.0, "pass"))
    assert [(c["field"], c["dir"]) for c in rec["rounds"][1]["candidates"]] == [("adjust_beta", False)]
    ar.decide(rec, st)
    assert rec["rounds"][1]["decision"]["dropped"] == ["adjust_beta"] and rec["active"] == []


def _off(s, z):
    global OPT
    keep, OPT = OPT, {"destripe.4.bands_len": 600, "destripe.5.mask_len": 120, "details.mul": 9}
    try:
        return _smooth(s, z)
    finally:
        OPT = keep


def test_search_off_lattice_optimum_gets_closer_with_the_direction_check():
    rec = ar.new_search_record(ZS, ar.stage1_items())
    _drive(rec, _off)
    assert rec["state"] == "validate" and len(rec["search"]["tries"]) <= ar.SEARCH_MAX_TRIES
    assert rec["winner"]["mean_broad"] < 11.07 - 0.5        # without the check it stopped at 11.07 (optimum 10.0)


# ---- noise floor (revision 2026-11-18): a field gains only with >= 0.1 % ----

def test_search_activation_needs_the_noise_floor():
    assert ar.MIN_FIELD_GAIN == 0.001
    p = core.paper_settings()

    def score(s, z):     # bands_len scale 5 x1.6 gains 0.11 %, mask_len scale 6 x2 gains 0.09 %
        b = 10.0
        if s["destripe"][4]["bands_len"] == 401:
            b -= 0.011
        if s["destripe"][5]["mask_len"] == 151:
            b -= 0.009
        return b, "pass"
    rec = ar.new_search_record(ZS, ar.stage1_items())
    fields = ar.initial_fields(rec["search"]["items"], ZS, _fill(rec, score, {}))
    assert [f["path"] for f in fields] == [A]
    assert rec["floor"] == ar.MIN_FIELD_GAIN and p == core.paper_settings()


def test_search_a_field_gaining_under_the_floor_is_not_gaining():
    # big branch: B gains 0.05 % -> shrunk and checked both ways like a field that did not gain
    rec, st = _round1([{"path": A, "dir": "up", "factor": 2.0}, {"path": B, "dir": "down", "factor": 1.6}],
                      _three(0.2, 0.005, 0.0, combo=0.3))
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    f = {x["path"]: x for x in rec["active"]}
    assert d["branch"] == "big" and f[A]["factor"] == 2.0 and not f[A]["check"]
    assert d["shrunk"] == [B] and f[B]["check"] and d["checked"] == [B]
    # the opposite direction gaining 0.05 % does not flip it, though the centre still moves (any gain > 0)
    rec, st = _round1([{"path": A, "dir": "up", "factor": 1.6, "check": True}],
                      _dir_score({(A, "up"): -0.1, (A, "down"): 0.005}))
    ar.decide(rec, st)
    d = rec["rounds"][1]["decision"]
    assert d["branch"] == "small" and d["flipped"] == [] and rec["active"][0]["dir"] == "up"
    assert rec["active"][0]["check"] and rec["centre"] == d["chosen"] is not None


def _thirty_one(s, z):
    """Every field gains in round 0: fields at even positions 0.05 % per change, the others 0.3 %."""
    p = core.paper_settings()
    paths = sweep.all_paths()
    b = 10.0
    for i, k in enumerate(paths):
        if sweep.get_path(s, k) != sweep.get_path(p, k):
            b -= 0.005 if i % 2 == 0 else 0.03
    return b, "pass"


def test_search_resume_of_a_record_without_the_floor_prunes_at_the_next_decision(monkeypatch):
    monkeypatch.setattr(ar, "MIN_FIELD_GAIN", 0.0)            # the record as the first search version made it
    rec = ar.new_search_record(ZS, ar.stage1_items())
    st = _fill(rec, _thirty_one, {})
    ar.advance_search(rec, st)
    rec.pop("floor")
    assert len(rec["active"]) == 31 and rec["round"] == 1
    r0 = json.dumps(rec["rounds"][0], sort_keys=True)
    monkeypatch.setattr(ar, "MIN_FIELD_GAIN", 0.001)
    _fill(rec, _thirty_one, st)                                  # round 1 finishes after the restart
    ar.advance_search(rec, st)
    paths = sweep.all_paths()
    noise = {k for i, k in enumerate(paths) if i % 2 == 0}
    d = rec["rounds"][1]["decision"]
    assert set(d["pruned"]) == noise and len(d["pruned"]) == 16
    assert set(paths) - noise - {f["path"] for f in d["active"]} == set(d["exhausted"])   # e.g. scale 1 mask_len at 3
    assert {f["path"] for f in d["active"]} <= set(paths) - noise and len(d["active"]) >= 10
    assert any("0.1%" in n and "16" in n for n in rec["notes"]) and rec["floor"] == 0.001
    assert json.dumps(rec["rounds"][0], sort_keys=True) == r0     # the recorded decision is unchanged
    assert len(rec["rounds"][0]["decision"]["active"]) == 31
    r1 = json.dumps(rec["rounds"][1], sort_keys=True)
    _fill(rec, _thirty_one, st)
    ar.advance_search(rec, st)                                   # the next round: no second pruning
    assert json.dumps(rec["rounds"][1], sort_keys=True) == r1
    assert sum("noise floor" in n for n in rec["notes"]) == 1 and "pruned" not in rec["rounds"][2]["decision"]


# ---- validate the winner on more sections (2026-11-18) ----

def _snap_to(zvals):
    return lambda z: min(zvals, key=lambda v: (abs(v - z), v))


def test_validation_zs_even_spacing_and_ends():
    zs = ar.validation_zs((1.0,), 4243.0, 8460.0, lambda z: z)
    assert len(zs) == 12 and zs[0] == 4243.0 and zs[-1] == 8460.0
    steps = [b - a for a, b in zip(zs, zs[1:])]
    assert max(steps) - min(steps) < 1e-6 and steps[0] == pytest.approx((8460 - 4243) / 11)
    assert ar.VALIDATE_Z == (4243.0, 8460.0) and ar.N_VALIDATE == 12


def test_validation_zs_moves_off_tuning_sections_and_down_past_the_end():
    # 0..1100 in 12 points = 100 apart; 300 is a tuning section, so the point at 300 moves up 70
    zs = ar.validation_zs((300.0,), 0.0, 1100.0, lambda z: z)
    assert 370.0 in zs and 300.0 not in zs and 400.0 in zs
    # the point 60 away counts as within 60
    zs = ar.validation_zs((340.0,), 0.0, 1100.0, lambda z: z)
    assert 300.0 not in zs and 370.0 in zs and 400.0 not in zs and 470.0 in zs
    # the last point is on a tuning section: 70 up would pass the end, so it moves 70 down
    zs = ar.validation_zs((1100.0,), 0.0, 1100.0, lambda z: z)
    assert zs[-1] == 1030.0 and 1100.0 not in zs
    # a point 61 away stays
    zs = ar.validation_zs((361.0,), 0.0, 1100.0, lambda z: z)
    assert 300.0 in zs


def test_validation_zs_snaps_and_dedups():
    stack = [float(z) for z in range(0, 1101, 25) if z not in (300, 325)]   # no sections at 300 and 325
    zs = ar.validation_zs((5000.0,), 0.0, 1100.0, _snap_to(stack))
    assert all(z in stack for z in zs) and len(zs) == len(set(zs)) and len(zs) == 12
    tiny = ar.validation_zs((5000.0,), 0.0, 1100.0, _snap_to([0.0, 500.0]))
    assert tiny == [0.0, 500.0]                     # duplicates after snapping are dropped, order kept


def _pair(pb, ps, pd, wb, ws, wd, guard="pass", pst="done", wst="done"):
    return ({"id": 1, "status": pst, "broad": pb, "stripe": ps, "damage": pd, "guard": "pass"},
            {"id": 2, "status": wst, "broad": wb, "stripe": ws, "damage": wd, "guard": guard})


def test_verdict_rules():
    v = ar.verdict
    assert v(*_pair(10, 5, .1, 8, 4, .12)) == "ok"
    assert v(*_pair(10, 5, .1, 10, 5, .1)) == "ok"                       # equal is not worse
    assert v(*_pair(10, 5, .1, 8, 4, .2, guard="fail")) == "fail"
    assert v(*_pair(10, 5, .1, 11, 4, .1)) == "worse"                    # broad higher
    assert v(*_pair(10, 5, .1, 9, 6, .1)) == "worse"                     # stripe higher
    assert v(*_pair(10, 5, .1, 11, 6, .2, guard="fail")) == "fail"       # fail wins over worse
    assert v(*_pair(10, 5, .1, 9, None, .1)) == "ok"                     # no stripe to compare
    assert v(*_pair(10, 5, .1, 9, 4, .1, wst="error")) == "error"
    assert v(*_pair(10, 5, .1, 9, 4, .1, pst="lost")) == "error"
    assert v(*_pair(10, 5, .1, None, 4, .1)) == "error"                  # done without a broad score
    assert v(*_pair(10, 5, .1, 9, 4, .1, wst="running")) is None         # not finished yet
    assert v(*_pair(10, 5, .1, 9, 4, .1, pst="queued")) is None


VZ = [4300.0, 4700.0, 5100.0]


def _validated(rows, winner_settings=None, obj="broad"):
    """A search record at the validate state with the validation planned on VZ; rows[i] = (paper, winner) stats pair.
    The full-height verdict tests use the broad objective (runs made before local scores)."""
    rec = dict(ar.new_search_record(ZS, ar.stage1_items(), obj), id=1, created="x")
    items = rec["search"]["items"]
    rec["winner"] = {"settings": winner_settings or items[1]["settings"], "label": "w", "diff": ["d"], "stage": "search"}
    rec["state"] = "validate"
    ar.plan_validation(rec, VZ)
    stats = {}
    for i, z in enumerate(VZ):
        p, w = rows[i]
        stats[(0, z)], stats[(1, z)] = dict(p, id=10 + i), dict(w, id=20 + i)
    for e in rec["validate"]["tries"]:
        e["id"] = stats[(e["item"], e["z"])]["id"]
    return rec, stats


def test_plan_validation_paper_and_winner_at_each_section():
    rec, _ = _validated([_pair(10, 5, .1, 9, 4, .1)] * 3)
    v = rec["validate"]
    assert v["zs"] == VZ and len(v["tries"]) == 6 and [it["label"] for it in v["items"]] == ["paper", "winner"]
    assert v["items"][0]["settings"] == core.paper_settings() and v["items"][1]["settings"] == rec["winner"]["settings"]
    assert [(e["item"], e["z"]) for e in v["tries"]] == [(0, 4300.0), (0, 4700.0), (0, 5100.0),
                                                          (1, 4300.0), (1, 4700.0), (1, 5100.0)]
    assert ar.entries(rec)[-6:] == v["tries"] and ar.stage_entries(rec, "validate") == v["tries"]
    assert ar.paper_entries(rec, "validate") == [e for e in v["tries"] if e["item"] == 0]
    assert ar.paper_entries(rec) == [e for e in rec["search"]["tries"] if e["item"] == 0]


def test_finish_validation_summary_counts_worst_and_note():
    rec, st = _validated([_pair(10, 5, .1, 8, 4, .1), _pair(10, 5, .1, 12, 4, .1), _pair(10, 5, .1, 9, 4, .3, guard="fail")])
    ar.finish_validation(rec, st)
    b = rec["validation"]
    assert rec["state"] == "done" and b["zs"] == VZ and len(b["rows"]) == 3
    assert [r["verdict"] for r in b["rows"]] == ["ok", "worse", "fail"]
    assert b["counts"] == {"ok": 1, "worse": 1, "fail": 1, "error": 0}
    r0 = b["rows"][0]
    assert (r0["z"], r0["paper_try"], r0["winner_try"]) == (4300.0, 10, 20)
    full = lambda e: {k: e[k] for k in ("broad", "stripe", "damage")}
    assert full(r0["paper"]) == {"broad": 10, "stripe": 5, "damage": .1} and full(r0["winner"]) == {"broad": 8, "stripe": 4, "damage": .1}
    assert r0["gain_broad"] == pytest.approx(0.2) and r0["gain_stripe"] == pytest.approx(0.2)
    s = b["summary"]
    assert s["mean_gain_broad"] == pytest.approx((0.2 - 0.2 + 0.1) / 3) and s["worst"]["z"] == 4700.0
    assert s["worst"]["gain_broad"] == pytest.approx(-0.2) and s["adverse"] == 2
    assert "winner has adverse effects on 2 sections" in rec["notes"]


def test_finish_validation_clean_has_no_note_and_errors_do_not_count_as_adverse():
    rec, st = _validated([_pair(10, 5, .1, 8, 4, .1)] * 2 + [_pair(10, 5, .1, None, 4, .1, wst="error")])
    ar.finish_validation(rec, st)
    b = rec["validation"]
    assert b["counts"] == {"ok": 2, "worse": 0, "fail": 0, "error": 1} and b["summary"]["adverse"] == 0
    assert not any("adverse" in n for n in rec["notes"])
    assert b["summary"]["mean_gain_broad"] == pytest.approx(0.2)          # errors are left out of the means
    assert b["rows"][2]["gain_broad"] is None


def test_live_validation_block_has_pending_rows_and_does_not_end_the_run():
    rec, st = _validated([_pair(10, 5, .1, 8, 4, .1, wst="running")] * 3)
    b = ar.validation_block(rec, st)
    assert [r["verdict"] for r in b["rows"]] == [None] * 3 and rec["state"] == "validate" and b["summary"]["adverse"] == 0
    assert b["summary"]["mean_gain_broad"] is None and b["summary"]["worst"] is None


def test_winner_equal_to_paper_validates_as_ok():
    rec, st = _validated([_pair(10, 5, .1, 10, 5, .1)] * 3, winner_settings=core.paper_settings())
    ar.finish_validation(rec, st)
    assert rec["validation"]["counts"]["ok"] == 3


def test_search_and_staged_enter_validate_and_no_winner_goes_straight_to_done():
    rec = dict(ar.new_search_record(ZS, ar.stage1_items()), id=1, created="x")
    _drive(rec, _smooth)
    assert rec["state"] == "validate" and rec["winner"] is not None and rec.get("validate") is None
    rec = ar.new_record(ZS, ar.stage1_items())
    ar.finish_stage1(rec, _stats(rec["stage1"]["items"], lambda l, z: 10.0, guard={(it["label"], z): "fail"
                                                                                      for it in rec["stage1"]["items"][1:] for z in ZS}))
    assert rec["state"] == "validate"          # the paper settings pass trivially: they are the winner
    rec = ar.new_record(ZS, ar.stage1_items())
    ar.finish_stage1(rec, _stats(rec["stage1"]["items"], lambda l, z: 10.0, status={(it["label"], z): "error"
                                                                                       for it in rec["stage1"]["items"] for z in ZS}))
    assert rec["state"] == "done" and rec["winner"] is None


def test_validate_is_active_and_interrupted_on_restart(tmp_path):
    assert "validate" in ar.ACTIVE and "validate" not in ar.FINISHED
    store = ar.AutorunStore(str(tmp_path))
    rec, _ = _validated([_pair(10, 5, .1, 9, 4, .1)] * 3)
    rid = store.new(rec)
    assert store.mark_interrupted() == [rid] and store.get(rid)["state"] == "interrupted"


def test_summary_carries_validation_try_counts():
    rec, st = _validated([_pair(10, 5, .1, 9, 4, .1)] * 3)
    status = {e["id"]: "done" for e in rec["validate"]["tries"]}
    status[rec["validate"]["tries"][0]["id"]] = "running"
    s = ar.summary(rec, status)
    assert s["counts"]["validate"] == {"done": 5, "running": 1, "queued": 0, "failed": 0, "total": 6}
    assert "validate" not in ar.summary(dict(ar.new_record(ZS, ar.stage1_items()), id=1, created="x"), {})["counts"]


# ---- the objective: local (row-block) scores for new runs, broad for old records ----

def test_objective_new_runs_are_local_old_records_broad():
    assert ar.OBJECTIVE == "local"
    assert ar.new_record(ZS, ar.stage1_items())["objective"] == "local"
    assert ar.new_search_record(ZS, ar.stage1_items())["objective"] == "local"
    assert ar.objective({}) == "broad" and ar.objective({"objective": "local"}) == "local"
    e = {"broad": 5.0, "local_stripe": 2.0, "local_broad": 1.5}
    assert ar.score(e, "broad") == 5.0 and ar.score(e, "local") == 3.5
    assert ar.score({"broad": 5.0, "local_stripe": 2.0}, "local") is None
    assert ar.tie_key("broad") == "stripe" and ar.tie_key("local") == "local_stripe"


def _loc_from(gains):
    """A local score with its own gains (broad stays flat at 10)."""
    return lambda label, z: 10.0 - gains.get(label, 0.0)


LGAINS = {"details.mul x0.6 (12)": 2.0, "adjust_beta false": 1.0, "scale 2 max_ratio 0.15": 0.5}


def test_staged_local_objective_selects_fields_and_winner_by_local():
    rec = ar.new_record(ZS, ar.stage1_items())
    s1 = _stats(rec["stage1"]["items"], _broad(GAINS), local=_loc_from(LGAINS))
    fields = ar.select_fields(rec["stage1"]["items"], ZS, s1, "local")
    assert [f["label"] for f in fields] == list(LGAINS)                       # local gains, not the broad ones
    ar.finish_stage1(rec, s1)
    assert [f["label"] for f in rec["stage2"]["fields"]] == list(LGAINS)
    total = lambda label, z: 10.0 - sum(LGAINS.get(x, 0) for x in label.split(" + "))
    s2 = _stats(rec["stage2"]["items"], lambda l, z: 10.0, local=total)
    ar.finish_stage2(rec, s2, s1)
    w = rec["winner"]
    assert w["objective"] == "local" and w["mean_score"] == pytest.approx(10 - 3.5) and len(w["diff"]) == 3
    assert w["mean_broad"] == 10.0 and {"local_stripe", "local_broad", "broad", "stripe", "damage"} <= set(w["per_z"][0])
    r = ar.rank_proposals(rec, s1, s2, 5)
    assert r["objective"] == "local" and r["proposals"][0]["is_winner"]
    assert [p["mean_score"] for p in r["proposals"]] == sorted(p["mean_score"] for p in r["proposals"])
    p0 = r["proposals"][0]
    assert p0["mean_local_broad"] == pytest.approx(6.5) and p0["mean_local_stripe"] == 0.0
    assert p0["per_z"][0]["score"] == pytest.approx(6.5) and r["paper"]["mean_score"] == 10.0


def test_staged_local_winner_without_stage2_uses_local():
    rec = ar.new_record(ZS, ar.stage1_items())
    s1 = _stats(rec["stage1"]["items"], _broad(GAINS), local=_loc_from({"adjust_beta false": 1.0}))
    ar.finish_stage1(rec, s1)                                                 # one improving field: no stage 2
    assert rec["stage2"]["skipped"] and rec["winner"]["label"] == "adjust_beta false"
    assert rec["winner"]["objective"] == "local" and rec["winner"]["mean_score"] == 9.0


def test_local_ties_lower_local_stripe_then_damage():
    rec, s1, s2 = _two_stage()
    items = rec["stage1"]["items"]
    a, b = _by_label(items)["details.len x0.6 (113)"], _by_label(items)["adjust_beta false"]
    for z in ZS:
        s1[(a, z)].update(local_stripe=1.0, local_broad=1.0, stripe=9.0, damage=0.1)
        s1[(b, z)].update(local_stripe=0.5, local_broad=1.5, stripe=0.0, damage=0.3)
    p = ar.rank_proposals(rec, s1, None, 2)["proposals"]
    assert [x["label"] for x in p] == ["adjust_beta false", "details.len x0.6 (113)"]   # local_stripe, not stripe
    for z in ZS:
        s1[(a, z)].update(local_stripe=0.5, local_broad=1.5)
    p = ar.rank_proposals(rec, s1, None, 2)["proposals"]
    assert [x["label"] for x in p] == ["details.len x0.6 (113)", "adjust_beta false"]   # then damage
    assert items[ar.winner(items, ZS, s1, "local")]["label"] == "details.len x0.6 (113)"


def _local_split(s, z):
    """broad favours details.mul down, local favours scale 5 bands_len up (optimum 401); both pass the guard."""
    p = core.paper_settings()
    broad = 10.0 - (2.0 if s["details"]["mul"] < p["details"]["mul"] else 0.0)
    bl = s["destripe"][4]["bands_len"]
    local = 10.0 * (1 + math.log(bl / 401) ** 2) + (0.5 if s["details"]["mul"] != p["details"]["mul"] else 0)
    return broad, "pass", local


def test_search_local_objective_moves_on_local_gains_and_the_winner_is_local():
    rec = dict(ar.new_search_record(ZS, ar.stage1_items()), id=1, created="x")
    _drive(rec, _local_split)
    r0 = rec["rounds"][0]["decision"]
    assert [f["path"] for f in r0["active"]] == ["destripe.4.bands_len"]     # only the local gain activates a field
    assert rec["paper_score"] == pytest.approx(10.0 * (1 + math.log(251 / 401) ** 2))
    w = rec["winner"]
    assert w["objective"] == "local" and w["settings"]["destripe"][4]["bands_len"] == 401
    assert w["settings"]["details"]["mul"] == core.paper_settings()["details"]["mul"]
    old = dict(ar.new_search_record(ZS, ar.stage1_items()), id=2, created="x")
    old.pop("objective")                                                      # a record made before local scores
    _drive(old, _local_split)
    assert [f["path"] for f in old["rounds"][0]["decision"]["active"]] == ["details.mul"]
    assert old["winner"]["settings"]["details"]["mul"] < core.paper_settings()["details"]["mul"]


def test_search_local_noise_floor_and_round_threshold_use_local():
    def tiny(s, z):   # a local gain under the 0.1 % noise floor does not activate a field; broad gains are ignored
        bl = s["destripe"][4]["bands_len"]
        return 1.0 if bl != 251 else 10.0, "pass", 10.0 - (0.005 if bl > 251 else 0.0)
    rec = dict(ar.new_search_record(ZS, ar.stage1_items()), id=1, created="x")
    _drive(rec, tiny)
    assert rec["rounds"][0]["decision"]["active"] == [] and rec["stop_rule"] == "converged"
    assert ar.search_summary(rec, {})["objective"] == "local"


def test_old_broad_record_still_ranks_and_displays_by_broad():
    rec, s1, s2 = _two_stage()
    rec.pop("objective")
    for e in list(s1.values()) + list(s2.values()):
        e["local_broad"] = 100.0 - e["broad"]                               # local disagrees everywhere
    r = ar.rank_proposals(rec, s1, s2, 5)
    assert r["objective"] == "broad" and r["proposals"][0]["mean_score"] == pytest.approx(10 - 3.4)
    assert [p["mean_broad"] for p in r["proposals"]] == sorted(p["mean_broad"] for p in r["proposals"])
    ar.finish_stage2(rec, s2, s1)
    assert rec["winner"]["objective"] == "broad" and rec["winner"]["mean_broad"] == pytest.approx(10 - 3.4)
    rec = dict(rec, id=1, created="x")
    assert ar.summary(rec, {})["objective"] == "broad"


def _lpair(pl, wl, guard="pass", pst="done", wst="done", pb=10.0, wb=10.0):
    """Paper and winner entries with local (stripe, broad) pl / wl and full-height broad pb / wb (stripe 5)."""
    return ({"id": 1, "status": pst, "broad": pb, "stripe": 5.0, "damage": .1, "guard": "pass",
             "local_stripe": pl[0], "local_broad": pl[1]},
            {"id": 2, "status": wst, "broad": wb, "stripe": 5.0, "damage": .1, "guard": guard,
             "local_stripe": wl[0], "local_broad": wl[1]})


def test_verdict_on_local_scores():
    v = lambda *a, **k: ar.verdict(*_lpair(*a, **k), "local")
    assert v((10, 4), (8, 3)) == "ok" and v((10, 4), (10, 4)) == "ok"
    assert v((10, 4), (11, 2)) == "worse"                                   # local_stripe higher, sum lower
    assert v((10, 4), (8, 5)) == "worse"                                    # local_broad higher
    assert v((10, 4), (8, 3), wb=20.0) == "ok"                              # full-height scores no longer decide
    assert ar.verdict(*_lpair((10, 4), (8, 3), wb=20.0)) == "worse"         # (the broad objective's rule)
    assert v((10, 4), (11, 5), guard="fail") == "fail"
    assert v((10, 4), (None, 3)) == "error" and v((10, 4), (8, 3), wst="running") is None


def test_local_validation_block_rows_gains_and_worst():
    rows = [_lpair((10, 4), (8, 3)), _lpair((10, 4), (12, 3)), _lpair((10, 4), (9, 4), wb=20.0)]
    rec, st = _validated(rows, obj="local")
    ar.finish_validation(rec, st)
    b = rec["validation"]
    assert b["objective"] == "local" and [r["verdict"] for r in b["rows"]] == ["ok", "worse", "ok"]
    r0 = b["rows"][0]
    assert r0["paper"]["local_stripe"] == 10 and r0["winner"]["local_broad"] == 3
    assert r0["gain_local"] == pytest.approx(3 / 14) and r0["gain_local_stripe"] == pytest.approx(0.2)
    assert r0["gain_local_broad"] == pytest.approx(0.25) and r0["gain_broad"] == 0.0
    s = b["summary"]
    assert s["worst"]["z"] == VZ[1] and s["worst"]["gain_local"] == pytest.approx(-1 / 14)   # worst by local gain
    assert s["mean_gain_local"] == pytest.approx((3 / 14 - 1 / 14 + 1 / 14) / 3) and s["adverse"] == 1
