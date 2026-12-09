import json
import numpy as np
from PIL import Image
from hifiem_render import tiles, renderws, pngio
from hifiem_render.cluster import local_client

CFG = {"BASE_DATA_URL": "http://h:1/render-ws/v1", "RENDER_OWNER": "o", "RENDER_PROJECT": "p"}


def cfg(tmp_path):
    return dict(CFG, RENDER_NRS_ROOT=str(tmp_path))


def fake_render(monkeypatch, tmp_path, n=2, missing=False, tile_dir="tiles_hifiem", source_extra=(), stack_z=None):
    """Output stack with one tile per z in 0..n-1. The source stack has the same tiles plus source_extra; the output
    stack's full z list is stack_z (default: the z values above)."""
    rng = np.random.default_rng(1)
    specs = {}
    (tmp_path / tile_dir).mkdir(parents=True, exist_ok=True)
    for z in range(n):
        p = tmp_path / tile_dir / f"tile_{z}.png"
        if not (missing and z == 1):
            # 512 x 600: larger than the paper's longest band (301 px)
            Image.fromarray((32000 + rng.normal(0, 100, (512, 600))).astype(np.uint16)).save(p)
        specs[float(z)] = [{"tileId": f"t{z}", "mipmapLevels": {"0": {
            "imageUrl": f"file://{p}", "maskUrl": "mask://outside-box?minX=20&minY=0"}}}]
    states = []
    monkeypatch.setattr(renderws, "stack_exists", lambda cfg, s: True)
    monkeypatch.setattr(renderws, "z_values", lambda cfg, s, a, b: sorted(specs))
    monkeypatch.setattr(renderws, "tile_specs", lambda cfg, s, z: specs[z])
    monkeypatch.setattr(renderws, "tile_ids", lambda cfg, s, a, b: [f"t{z}" for z in range(n)] + list(source_extra))
    monkeypatch.setattr(renderws, "all_z_values", lambda cfg, s: sorted(specs) if stack_z is None else stack_z)
    monkeypatch.setattr(renderws, "set_state", lambda cfg, s, st: states.append((s, st)))
    return states


def test_run_destripes_tags_and_completes(monkeypatch, tmp_path):
    states = fake_render(monkeypatch, tmp_path)
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path), version="t1", score_every=1,
                        source_stack="src")
    assert rep["complete"] and states == [("out_stack", "COMPLETE")]
    assert all(pngio.is_tagged(str(tmp_path / "tiles_hifiem" / f"tile_{z}.png"), "t1") for z in range(2))
    assert {r["status"] for r in rep["tiles"]} == {"done"}
    assert "stripe_before" in rep["tiles"][0]
    assert json.load(open(tmp_path / "report.json"))["complete"]
    with local_client(2) as client:  # rerun skips tagged tiles
        rep2 = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path), version="t1", source_stack="src")
    assert {r["status"] for r in rep2["tiles"]} == {"skipped"}


def test_missing_tile_keeps_stack_loading(monkeypatch, tmp_path):
    states = fake_render(monkeypatch, tmp_path, missing=True)
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path), version="t1", source_stack="src")
    assert not rep["complete"] and states == []
    assert [r["tile_id"] for r in rep["problems"]] == ["t1"]


def test_source_tile_missing_from_output_keeps_stack_loading(monkeypatch, tmp_path):
    """B1: a section with two source tiles and only one in the output stack is not complete."""
    states = fake_render(monkeypatch, tmp_path, n=2, source_extra=["t1b"])
    run_dir = tmp_path / "newdir"
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(run_dir), version="t1", source_stack="src")
    assert rep["complete"] is False and states == []
    assert rep["expected_tiles"] == 3
    assert rep["problems"] == [{"z": None, "tile_id": "t1b", "status": "missing_tile"}]
    assert json.load(open(run_dir / "report.json"))["complete"] is False


def test_run_over_part_of_the_stack_does_not_complete_it(monkeypatch, tmp_path):
    """B1: COMPLETE is set on the whole stack, so a resume of z 0-1 of a stack with z 0-2 must not set it."""
    states = fake_render(monkeypatch, tmp_path, n=2, stack_z=[0.0, 1.0, 2.0])
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "rd"), version="t1",
                        source_stack="src")
    assert rep["complete"] is False and states == []
    assert {r["status"] for r in rep["tiles"]} == {"done"}
    assert rep["problems"] == [{"z": None, "tile_id": None, "status": "sections_outside_range", "count": 1,
                                "min_z": 2.0, "max_z": 2.0}]


def test_missing_output_stack_writes_report_and_returns(monkeypatch, tmp_path):
    monkeypatch.setattr(renderws, "stack_exists", lambda cfg, s: False)
    def boom(*a, **k):
        raise AssertionError("must not list tiles")
    monkeypatch.setattr(renderws, "z_values", boom)
    rep = tiles.run(None, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "rd"), version="t1",
                    source_stack="src")
    assert rep == {"complete": False, "problems": [{"status": "missing_stack", "stack": "out_stack"}]}
    assert json.load(open(tmp_path / "rd" / "report.json")) == rep


def _pngs(tmp_path, tile_dir="tiles_hifiem"):
    return {p.name: p.read_bytes() for p in sorted((tmp_path / tile_dir).glob("*.png"))}


def test_tiles_outside_tiles_hifiem_are_never_touched(monkeypatch, tmp_path):
    """I2: a --resume pointed at another stack (e.g. the step 52 output) must not destripe its PNGs in place."""
    states = fake_render(monkeypatch, tmp_path, tile_dir="destreak_tiles")
    before = _pngs(tmp_path, "destreak_tiles")
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "rd"), source_stack="src")
    assert not rep["complete"] and states == []
    assert {r["status"] for r in rep["problems"]} == {"foreign_path"} and len(rep["problems"]) == 2
    assert _pngs(tmp_path, "destreak_tiles") == before


def test_default_tag_carries_the_settings_and_a_resume_with_other_settings_is_refused(monkeypatch, tmp_path):
    """I4: tiles done with one deband table are never re-destriped or mixed with another."""
    states = fake_render(monkeypatch, tmp_path)
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "a"), source_stack="src")
    assert rep["complete"] and rep["version"] == tiles.settings_tag(None) and rep["deband"] == tiles.DEBAND
    assert pngio.read_tag(str(tmp_path / "tiles_hifiem" / "tile_0.png")) == tiles.settings_tag(None)
    done = _pngs(tmp_path)
    other = json.loads(json.dumps(tiles.DEBAND))
    other["details"]["start"] = 5.4
    with local_client(2) as client:
        rep2 = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "b"), deband=other,
                         source_stack="src")
    assert not rep2["complete"] and {r["status"] for r in rep2["problems"]} == {"settings_differ"}
    assert _pngs(tmp_path) == done and states == [("out_stack", "COMPLETE")]
    with local_client(2) as client:    # same settings again (an equal copy): all skipped
        rep3 = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "c"),
                         deband=json.loads(json.dumps(tiles.DEBAND)), source_stack="src")
    assert rep3["complete"] and {r["status"] for r in rep3["tiles"]} == {"skipped"}


def test_legacy_version_tag_counts_as_paper_settings_only(monkeypatch, tmp_path):
    """Runs before the settings hash (e.g. the z4243-8460 run) tagged bare VERSION with the paper DEBAND."""
    fake_render(monkeypatch, tmp_path)
    for z in range(2):
        p = str(tmp_path / "tiles_hifiem" / f"tile_{z}.png")
        arr, _ = pngio.read_png(p)
        pngio.write_png_tagged(p, arr, tiles.VERSION)
    done = _pngs(tmp_path)
    with local_client(2) as client:
        rep = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "a"), source_stack="src")
    assert rep["complete"] and {r["status"] for r in rep["tiles"]} == {"skipped"}
    other = json.loads(json.dumps(tiles.DEBAND))
    other["details"]["middle"] = 0.96
    with local_client(2) as client:
        rep2 = tiles.run(client, cfg(tmp_path), "out_stack", 0, 1, str(tmp_path / "b"), deband=other,
                         source_stack="src")
    assert {r["status"] for r in rep2["problems"]} == {"settings_differ"}
    assert _pngs(tmp_path) == done


def test_settings_tag():
    assert tiles.settings_tag(None) == tiles.settings_tag(json.loads(json.dumps(tiles.DEBAND)))
    assert tiles.settings_tag(None).startswith(tiles.VERSION + ":")
    assert tiles.accepted_tags(None) == {tiles.settings_tag(None), tiles.VERSION}
    other = json.loads(json.dumps(tiles.DEBAND))
    other["details"]["start"] = 3.36
    assert tiles.accepted_tags(other) == {tiles.settings_tag(other)}
