import json
import os
import numpy as np
import pytest
from hifiem_render import n5job, n5io
from hifiem_render.cluster import local_client

SMALL = {"smoothing": 31, "sigma": 200.0}


def test_slab_ranges():
    assert n5job.slab_ranges(130, 64) == [(0, 64), (64, 128), (128, 130)]


def test_level_factors():
    assert n5job.level_factors([[1, 1, 1], [2, 2, 1], [4, 4, 1]], 2) == [2, 2, 1]


def test_downsample_block_ignores_fill():
    a = np.zeros((2, 2, 4), np.uint8)
    a[0, 0, 0], a[1, 1, 1] = 10, 20          # block 1: two valid pixels -> 15
    out = n5job.downsample_block(a, (2, 2, 2))
    assert out.shape == (1, 1, 2) and out[0, 0, 0] == 15 and out[0, 0, 1] == 0
    odd = n5job.downsample_block(np.full((3, 3, 3), 9, np.uint16), (2, 2, 2))
    assert odd.shape == (2, 2, 2) and (odd == 9).all()


def run_job(vol, tmp_path, resume=False, bits=8):
    params = dict(SMALL, mean=27500.0, hp_sigma=3000.0)
    with local_client(2) as client:
        return n5job.run(client, vol["root"], vol["dataset"], vol["dataset"] + "_hifiem", params, bits, True,
                         vol["align_dir"], str(tmp_path), resume=resume)


def test_run_writes_s0_pyramid_attrs_and_resumes(n5_volume, tmp_path):
    rep = run_job(n5_volume, tmp_path)
    out = n5_volume["dataset"] + "_hifiem"
    root = n5_volume["root"]
    s0 = n5io.read_region(n5io.open_level(root, out, 0), 0, 300, 0, 200, 0, 130)
    assert s0.dtype == np.uint8
    assert (s0[:, :, :20] == 0).all() and (s0[:, 180:, :] == 0).all() and (s0[:, :180, 20:] >= 1).all()
    s1 = n5io.open_level(root, out, 1)
    assert tuple(s1.shape) == tuple(n5io.open_level(root, n5_volume["dataset"], 1).shape)
    s0_zyx = n5io.read_region(n5io.open_level(root, out, 0), 0, 300, 0, 200, 0, 130)
    s1_zyx = n5io.read_region(s1, 0, int(s1.shape[0]), 0, int(s1.shape[1]), 0, int(s1.shape[2]))
    expect = n5job.downsample_block(s0_zyx, (2, 2, 2))[:s1_zyx.shape[0], :s1_zyx.shape[1], :s1_zyx.shape[2]]
    assert (s1_zyx == expect).all()
    attrs = n5io.read_attrs(root, out)
    assert attrs["scales"] == [[1, 1, 1], [2, 2, 2]] and attrs["translate"] == [-10, -20, 5]
    assert attrs["hifiem"]["input"] == n5_volume["dataset"] and attrs["hifiem"]["bits"] == 8
    a0 = n5io.read_attrs(root, out + "/s0")
    assert a0["dataType"] == "uint8" and a0["transform"]["scale"] == [6.0, 6.0, 6.0]
    assert [r["status"] for r in rep["slabs"]] == ["done"] * 3
    with pytest.raises(SystemExit):
        run_job(n5_volume, tmp_path)               # output exists, no --resume
    rep2 = run_job(n5_volume, tmp_path, resume=True)
    assert [r["status"] for r in rep2["slabs"]] == ["skipped"] * 3
    assert json.load(open(tmp_path / "report.json"))["complete"]


def test_resume_rejects_changed_settings(n5_volume, tmp_path):
    run_job(n5_volume, tmp_path)
    out = n5_volume["dataset"] + "_hifiem"
    before = n5io.read_attrs(n5_volume["root"], out)["hifiem"]
    changed = dict(SMALL, mean=27500.0, hp_sigma=1234.0)
    with local_client(2) as client:
        with pytest.raises(SystemExit, match="params"):
            n5job.run(client, n5_volume["root"], n5_volume["dataset"], out, changed, 8, True,
                      n5_volume["align_dir"], str(tmp_path), resume=True)
        with pytest.raises(SystemExit, match="denoise"):
            n5job.run(client, n5_volume["root"], n5_volume["dataset"], out, dict(changed, hp_sigma=3000.0), 8, False,
                      n5_volume["align_dir"], str(tmp_path), resume=True)
    assert n5io.read_attrs(n5_volume["root"], out)["hifiem"] == before


def test_missing_denoise_offsets_equal_explicit_defaults(n5_volume, tmp_path):
    outs = []
    for name, extra in (("nokeys", {}), ("explicit", dict(__import__("hifiem_render.contrast").contrast.DENOISE_DEFAULTS))):
        params = dict(SMALL, mean=27500.0, hp_sigma=3000.0, **extra)
        out = n5_volume["dataset"] + "_" + name
        os.makedirs(tmp_path / name)
        with local_client(2) as client:
            n5job.run(client, n5_volume["root"], n5_volume["dataset"], out, params, 8, True,
                      n5_volume["align_dir"], str(tmp_path / name))
        outs.append(n5io.read_region(n5io.open_level(n5_volume["root"], out, 0), 0, 300, 0, 200, 0, 130))
    assert np.array_equal(outs[0], outs[1])


def test_section_threads_do_not_change_output(n5_volume, tmp_path, monkeypatch):
    outs = []
    for threads in (1, 3):
        monkeypatch.setattr(n5job, "SECTION_THREADS", threads)
        out = n5_volume["dataset"] + f"_t{threads}"
        os.makedirs(tmp_path / str(threads))
        with local_client(2) as client:
            n5job.run(client, n5_volume["root"], n5_volume["dataset"], out, dict(SMALL, mean=27500.0, hp_sigma=3000.0),
                      8, True, n5_volume["align_dir"], str(tmp_path / str(threads)))
        outs.append(n5io.read_region(n5io.open_level(n5_volume["root"], out, 0), 0, 300, 0, 200, 0, 130))
    assert np.array_equal(outs[0], outs[1])


def _read_all(root, ds, level=0):
    a = n5io.open_level(root, ds, level)
    return n5io.read_region(a, 0, int(a.shape[0]), 0, int(a.shape[1]), 0, int(a.shape[2]))


def test_run_16bit_matches_contrast_section(n5_volume, tmp_path):
    """bits=16 path (uint16 clip) and the thread limits in process_slab: equal to contrast_section run directly."""
    from hifiem_render.contrast import contrast_section
    rep = run_job(n5_volume, tmp_path, bits=16)
    assert rep["complete"]
    root, out = n5_volume["root"], n5_volume["dataset"] + "_hifiem"
    s0 = _read_all(root, out)                                    # z, y, x
    assert s0.dtype == np.uint16 and n5io.read_attrs(root, out + "/s0")["dataType"] == "uint16"
    assert (s0[:, :, :20] == 0).all() and (s0[:, 180:, :] == 0).all() and (s0[:, :180, 20:] >= 1).all()
    assert s0[:, :180, 20:].max() > 255                          # really 16-bit values, not 8-bit in a uint16
    params = dict(SMALL, mean=27500.0, hp_sigma=3000.0)
    m = rep["mapping"]
    for z in (0, 77, 129):
        expect = contrast_section(n5_volume["data"][:, :, z].T, m, params, 16, True)
        assert np.array_equal(s0[z], expect)
    assert n5io.read_attrs(root, out)["hifiem"]["bits"] == 16


def test_run_8bit_input_and_221_pyramid(n5_volume_8bit, tmp_path):
    v = n5_volume_8bit
    out = v["dataset"] + "_hifiem"
    params = dict(SMALL, mean=27500.0, hp_sigma=3000.0)
    with local_client(2) as client:
        rep = n5job.run(client, v["root"], v["dataset"], out, params, 8, True, v["align_dir"], str(tmp_path))
    assert rep["complete"] and [r["status"] for r in rep["levels"]] == ["done", "done"]
    s0 = _read_all(v["root"], out)                               # z, y, x
    assert s0.dtype == np.uint8
    assert (s0[:, :, :16] == 0).all() and (s0[:, 140:, :] == 0).all()
    assert (s0[:, 60:63, 90:93] >= 1).all()                      # interior zeros are data, not fill
    assert (s0[:, :140, 16:] >= 1).all()
    s1, s2 = _read_all(v["root"], out, 1), _read_all(v["root"], out, 2)
    assert s1.shape[0] == s0.shape[0] and s2.shape[0] == s0.shape[0]   # z kept at every level (2,2,1)
    assert np.array_equal(s1, n5job.downsample_block(s0, (1, 2, 2))[:, :s1.shape[1], :s1.shape[2]])
    assert np.array_equal(s2, n5job.downsample_block(s1, (1, 2, 2))[:, :s2.shape[1], :s2.shape[2]])
    assert n5io.read_attrs(v["root"], out)["scales"] == [[1, 1, 1], [2, 2, 1], [4, 4, 1]]


def test_output_equal_to_input_is_refused(n5_volume, tmp_path):
    before = _read_all(n5_volume["root"], n5_volume["dataset"])
    for out in (n5_volume["dataset"], "/" + n5_volume["dataset"] + "/"):
        for resume in (False, True):
            with local_client(1) as client, pytest.raises(SystemExit, match="is the input"):
                n5job.run(client, n5_volume["root"], n5_volume["dataset"], out, dict(SMALL, mean=27500.0,
                          hp_sigma=3000.0), 8, True, n5_volume["align_dir"], str(tmp_path), resume=resume)
    assert np.array_equal(_read_all(n5_volume["root"], n5_volume["dataset"]), before)


def test_resume_into_a_non_hifiem_dataset_is_refused(n5_volume, n5_volume_8bit, tmp_path):
    """--resume pointed at another existing dataset (no .hifiem_done/job.json) must not write into it."""
    from conftest import _write_volume
    other = "render/p/other___2"
    _write_volume(n5_volume["root"], other, n5_volume["data"], (64, 64, 64), [[1, 1, 1], [2, 2, 2]], {})
    before = _read_all(n5_volume["root"], other)
    with local_client(1) as client, pytest.raises(SystemExit, match="not a hifiem output"):
        n5job.run(client, n5_volume["root"], n5_volume["dataset"], other, dict(SMALL, mean=27500.0, hp_sigma=3000.0),
                  8, True, n5_volume["align_dir"], str(tmp_path), resume=True)
    assert np.array_equal(_read_all(n5_volume["root"], other), before)
    assert not os.path.exists(os.path.join(n5_volume["root"], other, ".hifiem_done"))


def test_resume_with_other_bits_names_the_setting(n5_volume, tmp_path):
    """M7: the resume check runs before the arrays are opened, so a bits change gives the clear message."""
    run_job(n5_volume, tmp_path)
    with pytest.raises(SystemExit, match="bits"):
        run_job(n5_volume, tmp_path, resume=True, bits=16)


def test_run_creates_run_dir(n5_volume, tmp_path):
    run_dir = tmp_path / "not" / "yet"
    with local_client(2) as client:
        n5job.run(client, n5_volume["root"], n5_volume["dataset"], n5_volume["dataset"] + "_hifiem",
                  dict(SMALL, mean=27500.0, hp_sigma=3000.0), 8, True, n5_volume["align_dir"], str(run_dir))
    assert json.load(open(run_dir / "report.json"))["complete"]


def test_effective_bits_denoise():
    assert n5job.effective_bits_denoise({}) == (8, True)
    saved = {"bits": 16, "denoise": False}
    assert n5job.effective_bits_denoise(saved) == (16, False)
    assert n5job.effective_bits_denoise(saved, bits=8) == (8, False)
    assert n5job.effective_bits_denoise(saved, denoise=True) == (16, True)


def test_main_takes_bits_and_denoise_from_the_params_file(n5_volume, tmp_path, monkeypatch):
    """I5: the step 58 tuner saves bits/denoise with the params; main uses them unless a flag overrides."""
    from hifiem_render import cluster
    align = tmp_path / "align_main"
    align.mkdir()
    (align / "00_config.sh").write_text(
        f'BILL_TO=fibsem\nSERVICE_HOST=h:1\nRENDER_OWNER=o\nRENDER_PROJECT=p\nRENDER_NRS_ROOT=/x\nN5_PATH={n5_volume["root"]}\n')
    pfile = tmp_path / "params.json"
    pfile.write_text(json.dumps(dict(SMALL, mean=27500.0, hp_sigma=3000.0, bits=16, denoise=False)))
    seen = []
    monkeypatch.setattr(n5job, "run", lambda client, root, inp, out, params, bits, denoise, *a: seen.append(
        (bits, denoise)) or {"output": out, "complete": True, "seconds": 0})
    monkeypatch.setattr(cluster, "local_client", lambda *a, **k: __import__("contextlib").nullcontext(None))
    base = ["--align-dir", str(align), "--input", n5_volume["dataset"], "--params", str(pfile),
            "--run-dir", str(tmp_path / "r"), "--local"]
    n5job.main(base)
    n5job.main(base + ["--bits", "8"])
    n5job.main(base + ["--denoise"])
    assert seen == [(16, False), (8, False), (16, True)]


def test_main_passes_ncpus_to_the_lsf_workers(n5_volume, tmp_path, monkeypatch):
    """Large sections (jrc_mus_gut-1, 20122x15982) need 12-slot / 180 GB workers; default stays 4."""
    from hifiem_render import cluster
    align = tmp_path / "align_ncpus"
    align.mkdir()
    (align / "00_config.sh").write_text(
        f'BILL_TO=fibsem\nSERVICE_HOST=h:1\nRENDER_OWNER=o\nRENDER_PROJECT=p\nRENDER_NRS_ROOT=/x\nN5_PATH={n5_volume["root"]}\n')
    pfile = tmp_path / "params.json"
    pfile.write_text(json.dumps(dict(SMALL, mean=27500.0, hp_sigma=3000.0)))
    seen = []
    monkeypatch.setattr(n5job, "run", lambda client, root, inp, out, *a, **k: {"output": out, "complete": True,
                                                                               "seconds": 0})
    monkeypatch.setattr(cluster, "lsf_client", lambda bill_to, max_workers, walltime, ncpus=4: seen.append(
        (bill_to, max_workers, walltime, ncpus)) or __import__("contextlib").nullcontext(None))
    base = ["--align-dir", str(align), "--input", n5_volume["dataset"], "--params", str(pfile),
            "--run-dir", str(tmp_path / "r"), "--max-workers", "70", "--walltime", "5:59"]
    n5job.main(base)
    n5job.main(base + ["--ncpus", "12"])
    assert seen == [("fibsem", 70, "5:59", 4), ("fibsem", 70, "5:59", 12)]


def test_main_refuses_a_missing_params_file(tmp_path, monkeypatch):
    """S2: a mistyped --params must stop the run, not fall back to the default settings."""
    from hifiem_render import cluster, mapping
    def boom(*a, **k):
        raise AssertionError("must stop before any mapping, cluster or run")
    for mod, name in ((mapping, "load_or_compute"), (cluster, "local_client"), (n5job, "run")):
        monkeypatch.setattr(mod, name, boom)
    with pytest.raises(SystemExit, match="not found"):
        n5job.main(["--align-dir", str(tmp_path), "--input", "/render/p/s", "--params", str(tmp_path / "typo.json"),
                    "--run-dir", str(tmp_path / "r"), "--local"])
    assert not (tmp_path / "r").exists()
