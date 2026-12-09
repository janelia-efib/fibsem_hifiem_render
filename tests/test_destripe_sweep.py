import pytest

from hifiem_render.tune import destripe_core as core
from hifiem_render.tune import destripe_sweep as sw

PAPER = core.paper_settings()


@pytest.mark.parametrize("text,path,want", [
    ("251, 301,401", "destripe.4.bands_len", [251, 301, 401]),
    ("201:501:100", "destripe.3.bands_len", [201, 301, 401, 501]),
    ("201:450:100", "destripe.3.bands_len", [201, 301, 401]),
    ("0.15, 0.3", "destripe.4.max_ratio", [0.15, 0.3]),
    ("0.1:0.5:0.1", "destripe.4.max_ratio", [0.1, 0.2, 0.3, 0.4, 0.5]),
    ("4.8", "destripe.4.max_angle", [4.8]),
    ("true, false", "adjust_beta", [True, False]),
    ("FALSE", "adjust_beta", [False]),
])
def test_parse_values(text, path, want):
    got = sw.parse_values(text, path)
    assert got == want
    assert [type(v) for v in got] == [type(v) for v in want]


@pytest.mark.parametrize("text,path,msg", [
    ("", "destripe.4.bands_len", "no values"),
    ("1,,2", "destripe.4.bands_len", "empty"),
    ("a, 2", "destripe.4.bands_len", "not a number"),
    ("1:2", "destripe.4.bands_len", "start:stop:step"),
    ("1:5:0", "destripe.4.bands_len", "step"),
    ("5:1:1", "destripe.4.bands_len", "step"),
    ("true", "destripe.4.bands_len", "not a number"),
    ("1", "adjust_beta", "true or false"),
    ("1:100000:1", "destripe.4.bands_len", "too many"),
])
def test_parse_values_bad(text, path, msg):
    with pytest.raises(ValueError, match=msg):
        sw.parse_values(text, path)


def test_paths():
    assert sw.get_path(PAPER, "destripe.4.bands_len") == 251
    assert sw.get_path(PAPER, "details.len") == 187
    assert sw.get_path(PAPER, "adjust_beta") is True
    assert sw.get_path(PAPER, "destripe.0.thresh_mul") == 1.67
    s = sw.set_path(PAPER, "destripe.4.bands_len", 301)
    assert s["destripe"][4]["bands_len"] == 301 and PAPER["destripe"][4]["bands_len"] == 251
    assert len(sw.all_paths()) == 6 * 4 + 1 + 5 + 1
    for bad in ("destripe.1.thresh_mul", "destripe.6.bands_len", "destripe.4.method", "details.x", "scales", "",
                "destripe.a.bands_len", "destripe.4"):
        with pytest.raises(ValueError, match="unknown"):
            sw.get_path(PAPER, bad)


def f(path, *values):
    return {"path": path, "values": list(values)}


def test_combinations_grid_and_together():
    fs = [f("destripe.4.bands_len", 251, 301, 401), f("destripe.4.max_ratio", 0.2, 0.5)]
    g = sw.combinations(PAPER, fs, "grid")
    assert [v for v, _ in g] == [(251, 0.2), (251, 0.5), (301, 0.2), (301, 0.5), (401, 0.2), (401, 0.5)]
    assert g[3][1]["destripe"][4]["bands_len"] == 301 and g[3][1]["destripe"][4]["max_ratio"] == 0.5
    assert sw.count(fs, "grid") == 6
    t = sw.combinations(PAPER, [f("destripe.4.bands_len", 251, 301), f("destripe.4.max_ratio", 0.2, 0.5)], "together")
    assert [v for v, _ in t] == [(251, 0.2), (301, 0.5)]
    assert sw.count([f("destripe.4.bands_len", 251, 301)], "together") == 2


def test_combinations_errors():
    with pytest.raises(ValueError, match="same length"):
        sw.combinations(PAPER, [f("destripe.4.bands_len", 251, 301), f("destripe.4.max_ratio", 0.2)], "together")
    with pytest.raises(ValueError, match="mode"):
        sw.combinations(PAPER, [f("adjust_beta", True)], "diag")
    with pytest.raises(ValueError, match="at least one"):
        sw.combinations(PAPER, [], "grid")
    with pytest.raises(ValueError, match="unknown"):
        sw.combinations(PAPER, [f("destripe.9.bands_len", 5)], "grid")
    with pytest.raises(ValueError, match="twice"):
        sw.combinations(PAPER, [f("adjust_beta", True), f("adjust_beta", False)], "grid")
    with pytest.raises(ValueError, match="no values"):
        sw.combinations(PAPER, [f("adjust_beta")], "grid")
    # first failing combination is named, with the rule
    with pytest.raises(ValueError, match=r"combination 2 .*destripe\.4\.bands_len=41.*scale 5 mask_len must be smaller"):
        sw.combinations(PAPER, [f("destripe.4.bands_len", 251, 41)], "grid")
    with pytest.raises(ValueError, match="scale 5 bands_len"):
        sw.combinations(PAPER, [f("destripe.4.bands_len", 251, "x")], "grid")


def test_duplicates_run_once():
    g = sw.combinations(PAPER, [f("destripe.4.bands_len", 251, 301, 251)], "grid")
    assert [v for v, _ in g] == [(251,), (301,)]


def test_cap():
    fs = [f("destripe.4.bands_len", *range(51, 260, 2)[:10]), f("destripe.4.max_ratio", 0.1, 0.2, 0.3, 0.4)]
    assert sw.count(fs, "grid") == 40
    sw.check_cap(40, 1)
    sw.check_cap(32, 2)
    with pytest.raises(ValueError, match="65 tries"):
        sw.check_cap(13, 5)
    assert sw.MAX_TRIES == 64


def test_presets_validate_against_paper():
    assert {"coarse bands_len", "coarse mask_len", "coarse max_ratio", "coarse max_angle"} <= set(sw.PRESETS)
    for name, p in sw.PRESETS.items():
        assert p["mode"] == "together"
        combos = sw.combinations(PAPER, p["fields"], p["mode"])
        assert len(combos) == len(p["fields"][0]["values"]) >= 3, name
    b = sw.PRESETS["coarse bands_len"]["fields"]
    assert [x["path"] for x in b] == ["destripe.3.bands_len", "destripe.4.bands_len", "destripe.5.bands_len"]
    assert b[0]["values"] == [201, 301, 401, 601] and b[1]["values"] == [251, 377, 501, 753]
    assert b[2]["values"] == [301, 451, 601, 903]
    m = sw.PRESETS["coarse mask_len"]["fields"]
    assert m[0]["values"] == [21, 43, 65, 87] and m[1]["values"] == [37, 75, 113, 151]
    assert sw.PRESETS["coarse max_ratio"]["fields"][0]["values"] == [0.15, 0.3, 0.5, 0.8]
    assert sw.PRESETS["coarse max_angle"]["fields"][1]["values"] == [2.4, 4.8, 9.6]


def test_sweep_store(tmp_path):
    st = sw.SweepStore(str(tmp_path))
    assert st.all() == []
    a = st.new({"name": "x"})
    b = st.new({"name": "y"})
    assert (a, b) == (1, 2)
    assert (tmp_path / "sweep_0001.json").exists()
    assert st.get(1)["id"] == 1 and st.get(1)["name"] == "x"
    st.update(1, stopped=True)
    st2 = sw.SweepStore(str(tmp_path))
    assert [s["id"] for s in st2.all()] == [1, 2] and st2.get(1)["stopped"] is True
    assert st2.new({}) == 3


def test_check_raw_bounds_enumeration():
    sw.check_raw(sw.MAX_RAW)
    with pytest.raises(ValueError, match="5000 combinations"):
        sw.check_raw(5000)
