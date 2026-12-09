import os
import re
import subprocess
import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "56_hifiem_destripe_tiles.sh")


def run(stage, *args, env=None):
    return subprocess.run(["bash", SCRIPT, stage["dir"], *args], capture_output=True, text=True,
                          env=env or stage["env"])


def test_bad_render_type(stage):
    r = run(stage, "v1_acquire_align_16bit", "ARGB", "5750", "6250")
    assert r.returncode == 1 and "USAGE" in r.stderr


@pytest.mark.parametrize("name", ["bad-name", "a__b", "_a", "a_"])
def test_bad_output_stack(stage, name):
    r = run(stage, "v1_acquire_align_16bit", "SIXTEEN_BIT", "5750", "6250", "--output-stack", name)
    assert r.returncode == 1 and "alphanumeric" in r.stderr and "consecutive underscores" in r.stderr
    assert r.stdout == ""


def test_bad_source_stack(stage):
    r = run(stage, "bad-src", "SIXTEEN_BIT", "5750", "6250")
    assert r.returncode == 1 and "alphanumeric" in r.stderr


def test_missing_source_stack(stage):
    r = run(stage, "does_not_exist", "SIXTEEN_BIT", "5750", "6250")
    assert r.returncode == 1 and "stack does_not_exist not found" in r.stderr


def test_existing_output_stack_needs_resume(stage):
    r = run(stage, "v1_acquire_align_16bit", "SIXTEEN_BIT", "5750", "6250",
            "--output-stack", "v1_acquire_align_destreak")
    assert r.returncode == 1 and "pass --resume" in r.stderr


def test_interpreter_must_be_set(stage):
    env = {k: v for k, v in stage["env"].items() if k != "HIFIEM_RENDER_PY"}
    r = run(stage, "v1_acquire_align_16bit", "SIXTEEN_BIT", "5750", "6250", env=env)
    assert r.returncode != 0 and "HIFIEM_RENDER_PY" in r.stderr and "bsub" not in r.stdout


def test_dry_run_commands(stage):
    r = run(stage, "v1_acquire_align_16bit", "SIXTEEN_BIT", "5750", "6250", "--output-stack", "dry_hifiem_test")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "gen_batched_run_lsf.sh" in out and "--hackStack dry_hifiem_test" in out.replace("\\ ", " ")
    assert "zValues?minZ=5750&maxZ=6250" in out.replace("\\", "")
    assert "http://renderer.int.janelia.org:8080/render-ws/v1/owner/" in out.replace("\\", "")
    assert "--filterListPath" not in out
    assert "bsub -P fibsem" in out and "ended\\(DRYRUN_CHECK_JOB_ID\\)" in out
    assert "--source-stack v1_acquire_align_16bit" in out.replace("\\ ", " ")
    assert "/env/bin/python3 -m hifiem_render.tiles" in out.replace("\\ ", " ")
    assert re.search(r" -o \S*driver\.%J\.out", out.replace("\\", "")) and " -oo " not in out and "-W 48:00" in out
