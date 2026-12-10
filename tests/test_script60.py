import os
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "60_hifiem_destripe_zarr.sh")


@pytest.fixture
def zroot(tmp_path):
    z = tmp_path / "in.zarr" / "s0"
    z.mkdir(parents=True)
    (z / ".zarray").write_text("{}")
    return tmp_path


def run(stage, *args):
    return subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, env=stage["env"])


def test_dry_run(stage, zroot):
    r = run(stage, str(zroot / "in.zarr"), str(zroot / "out.zarr"), "cellmap", "--z-range", "128:256", "--procs", "6")
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("\\", "")
    assert "bsub -P cellmap" in out and "-W 48:00" in out and "-oo" not in out and "-o " in out
    assert "hifiem_render.zarrjob" in out and "--bill-to cellmap" in out
    assert "--z-range 128:256" in out and "--procs 6" in out


@pytest.mark.parametrize("out, msg", [("in.zarr", "is the input"), ("in.zarr/x.zarr", "is the input"),
                                      ("missing/../in.zarr", "is the input")])
def test_refuses_input(stage, zroot, out, msg):
    r = run(stage, str(zroot / "in.zarr"), str(zroot / out), "cellmap")
    assert r.returncode == 1 and msg in r.stderr


def test_missing_input_and_existing_output(stage, zroot):
    r = run(stage, str(zroot / "nope.zarr"), str(zroot / "out.zarr"), "cellmap")
    assert r.returncode == 1 and "not found" in r.stderr
    (zroot / "out.zarr").mkdir()
    r = run(stage, str(zroot / "in.zarr"), str(zroot / "out.zarr"), "cellmap")
    assert r.returncode == 1 and "pass --resume" in r.stderr
    r = run(stage, str(zroot / "in.zarr"), str(zroot / "out.zarr"), "cellmap", "--resume")
    assert r.returncode == 1 and "not a hifiem output" in r.stderr
