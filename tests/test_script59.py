import os
import subprocess

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "59_hifiem_destripe_tune.sh")


def run(stage, *args, env=None):
    return subprocess.run(["bash", SCRIPT, stage["dir"], *args], capture_output=True, text=True,
                          env=env or stage["env"])


def test_usage(stage):
    assert run(stage).returncode == 1


def test_missing_stack(stage):
    r = run(stage, "does_not_exist")
    assert r.returncode == 1 and "stack does_not_exist not found" in r.stderr
    r = run(stage, "v1_acquire_align_16bit", "--compare-stack", "nope")
    assert r.returncode == 1 and "stack nope not found" in r.stderr


def test_bad_hours(stage):
    r = run(stage, "v1_acquire_align_16bit", "--hours", "2.5")
    assert r.returncode == 1 and "integer" in r.stderr


def test_dry_run(stage):
    r = run(stage, "v1_acquire_align_16bit", "--compare-stack", "v1_acquire_align_destreak", "--hours", "6")
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("\\", "")
    assert "bsub -P fibsem" in out and "-n 16" in out and "-W 6:00" in out and "-oo" not in out
    assert "/hifiem/logs/tune_destripe.%J.out" in out
    assert "hifiem_render.tune.destripe_server" in out and "--stack v1_acquire_align_16bit" in out
    assert "--compare-stack v1_acquire_align_destreak" in out and "--hours 6" in out
    assert "OMP_NUM_THREADS=4" in out and "PYTHONNOUSERSITE=1" in out


def fake_bjobs(stage, out):
    b = stage["bin"] / "bjobs"
    b.write_text(f"#!/bin/bash\ncat <<'EOF'\n{out}\nEOF\n")
    return stage["env"]


def test_refuses_when_app_job_already_active(stage):
    for stat in ("RUN", "PEND"):
        fake_bjobs(stage, f"123 user {stat} gpu login1 16*h01 hifiem_tune_destripe_v1_acquire_align_16bit Nov 17 10:00")
        r = run(stage, "v1_acquire_align_16bit")
        assert r.returncode == 1 and "already" in r.stderr and "hifiem_tune_destripe_v1_acquire_align_16bit" in r.stderr
    fake_bjobs(stage, "Job <hifiem_tune_destripe_v1_acquire_align_16bit> is not found")
    r = run(stage, "v1_acquire_align_16bit")
    assert r.returncode == 0, r.stderr


def test_usage_mentions_live_repo(stage):
    assert "live repo" in run(stage).stderr


def test_slots_sets_cores_and_workers(stage):
    r = run(stage, "v1_acquire_align_16bit", "--slots", "32")
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("\\", "")
    assert "-n 32" in out and "--workers 8" in out and "-n 16" not in out
    out = run(stage, "v1_acquire_align_16bit").stdout.replace("\\", "")
    assert "-n 16" in out and "--workers 4" in out        # default 16 slots, 4 tries at once
    for bad in ("30", "0", "68", "x", "2", "040", "08"):
        r = run(stage, "v1_acquire_align_16bit", "--slots", bad)
        assert r.returncode == 1 and "--slots" in r.stderr, bad


def test_autorun_flag_is_passed_through(stage):
    out = run(stage, "v1_acquire_align_16bit", "--autorun").stdout.replace("\\", "")
    assert "--autorun" in out and "hifiem_render.tune.destripe_server" in out
    assert "--autorun" not in run(stage, "v1_acquire_align_16bit").stdout
    assert "--autorun" in run(stage).stderr


def test_autorun_mode_search_by_default_and_staged_on_request(stage):
    out = run(stage, "v1_acquire_align_16bit", "--autorun").stdout.replace("\\", "")
    assert "--autorun --autorun-mode search" in out
    out = run(stage, "v1_acquire_align_16bit", "--autorun", "--autorun-mode", "staged").stdout.replace("\\", "")
    assert "--autorun --autorun-mode staged" in out
    out = run(stage, "v1_acquire_align_16bit", "--autorun-mode", "staged").stdout
    assert "--autorun" not in out                              # the mode alone starts nothing
    r = run(stage, "v1_acquire_align_16bit", "--autorun", "--autorun-mode", "grid")
    assert r.returncode == 1 and "--autorun-mode" in r.stderr
    assert "--autorun-mode" in run(stage).stderr
