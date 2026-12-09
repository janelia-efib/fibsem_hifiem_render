import subprocess
import os

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "58_hifiem_tune.sh")
DS = "/render/p/stack___1"


@pytest.fixture
def align(stage, tmp_path):
    """The stage align dir plus an N5 with the tuned dataset and a compare dataset."""
    n5 = tmp_path / "v.n5"
    for d in (DS, DS + "_hifiem"):
        (n5 / d.strip("/") / "s0").mkdir(parents=True)
        (n5 / d.strip("/") / "s0" / "attributes.json").write_text("{}")
    with open(os.path.join(stage["dir"], "00_config.sh"), "a") as f:
        f.write(f"N5_PATH={n5}\n")
    return stage


def run(align, *args, env=None):
    return subprocess.run(["bash", SCRIPT, align["dir"], *args], capture_output=True, text=True,
                          env=env or align["env"])


def test_usage(align):
    r = subprocess.run(["bash", SCRIPT, align["dir"]], capture_output=True, text=True, env=align["env"])
    assert r.returncode == 1 and "USAGE" in r.stderr


def test_missing_dataset(align):
    r = run(align, "/render/p/does_not_exist")
    assert r.returncode == 1 and "not found" in r.stderr
    r = run(align, DS, "--compare", "/render/p/nope")
    assert r.returncode == 1 and "nope/s0 not found" in r.stderr


def test_bad_hours(align):
    r = run(align, DS, "--hours", "2.5")
    assert r.returncode == 1 and "integer" in r.stderr


def test_interpreter_must_be_set(align):
    env = {k: v for k, v in align["env"].items() if k != "HIFIEM_RENDER_PY"}
    r = run(align, DS, env=env)
    assert r.returncode != 0 and "HIFIEM_RENDER_PY" in r.stderr and "bsub" not in r.stdout


def test_dry_run(align):
    r = run(align, DS.lstrip("/") + "/", "--compare", DS + "_hifiem", "--hours", "6")
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("\\", "")
    assert "bsub -P fibsem" in out and "-n 8" in out and "-W 6:00" in out and "-oo" not in out
    assert "/hifiem/logs/tune.%J.out" in out and "-J hifiem_tune_stack___1" in out
    assert "/env/bin/python3 -m hifiem_render.tune.server" in out and f"--dataset {DS} " in out
    assert f"--compare {DS}_hifiem" in out and "--hours 6" in out and "PYTHONNOUSERSITE=1" in out
