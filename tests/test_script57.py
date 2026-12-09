import os
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "57_hifiem_contrast_n5.sh")
DS = "/render/p/stack___1"


@pytest.fixture
def align(tmp_path, stage):
    """A stand-in align dir (00_config.sh) and N5 with one input dataset, so the test does not need a live volume."""
    n5 = tmp_path / "v.n5"
    (n5 / DS.strip("/") / "s0").mkdir(parents=True)
    (n5 / DS.strip("/") / "s0" / "attributes.json").write_text("{}")
    a = tmp_path / "align"
    a.mkdir()
    (a / "00_config.sh").write_text(f"BILL_TO=fibsem\nN5_PATH={n5}\n")
    return {"dir": str(a), "n5": n5, "env": stage["env"]}


def run(align, *args):
    return subprocess.run(["bash", SCRIPT, align["dir"], *args], capture_output=True, text=True, env=align["env"])


def driver(r):
    assert r.returncode == 0, r.stderr
    return r.stdout.replace("\\", "")


def test_missing_dataset(align):
    r = run(align, "/render/p/does_not_exist")
    assert r.returncode == 1 and "not found" in r.stderr


def test_dry_run(align):
    out = driver(run(align, DS, "--bits", "16"))
    assert "bsub -P fibsem" in out and "-W 48:00" in out and "-oo" not in out
    assert "hifiem_render.n5job" in out and f"--input {DS}" in out and f"--output {DS}_hifiem" in out
    assert "--bits 16" in out


def test_bits_and_denoise_left_to_the_params_file_unless_given(align):
    out = driver(run(align, DS))
    assert " --bits " not in out and " --denoise" not in out and " --no-denoise" not in out
    assert "--no-denoise" in driver(run(align, DS, "--no-denoise"))
    out = driver(run(align, DS, "--denoise"))
    assert " --denoise" in out and "--no-denoise" not in out


def test_output_equal_to_input_is_refused(align):
    for out in (DS, DS + "/", DS.strip("/")):
        r = run(align, DS, "--output", out, "--resume")
        assert r.returncode == 1 and "is the input" in r.stderr


def test_existing_output_needs_resume_and_must_be_a_hifiem_output(align):
    other = align["n5"] / "render/p/other"
    other.mkdir(parents=True)
    r = run(align, DS, "--output", "/render/p/other")
    assert r.returncode == 1 and "pass --resume" in r.stderr
    r = run(align, DS, "--output", "/render/p/other", "--resume")
    assert r.returncode == 1 and "not a hifiem output" in r.stderr
    (other / ".hifiem_done").mkdir()
    (other / ".hifiem_done" / "job.json").write_text("{}")
    assert "--resume" in driver(run(align, DS, "--output", "/render/p/other", "--resume"))


def test_missing_params_file_is_refused(align, tmp_path):
    r = run(align, DS, "--params", str(tmp_path / "typo.json"))
    assert r.returncode == 1 and "not found" in r.stderr and r.stdout == ""
