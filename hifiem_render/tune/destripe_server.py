"""Step 59: destripe tuning web app. Runs inside an LSF job on a compute node, never on c13u01 or a login node."""
import argparse
import base64
import datetime
import json
import multiprocessing
import os
import socket
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np

from .. import renderws, pngio
from ..mapping import hifiem_dir
from . import destripe_autorun as autorun
from . import destripe_core as core
from . import destripe_preview as preview
from . import destripe_sweep as sweep
from .server import png_b64, display8

STATIC = os.path.join(os.path.dirname(__file__), "static")
OVERVIEW = 8          # overview downsampling factor
MAX_CROP = 2048
MAX_TOP = 100
MAX_RENDERS = 2       # cold preview renders at once; keeps /api/tries, crops and the status bar responsive
MAX_IMAGES = 8        # raw/compare tiles kept in memory (150-300 MB each), with their raw ranges
WARM_LOG_EVERY = 50   # the score warm-up logs its progress every this many tries
MONITOR_S = 10        # the auto run monitor also wakes this often without a finished try
DEFAULT_SECONDS = 200  # time estimate per try before any try has finished
SUBMIT_CHUNK = 16     # auto run tries submitted per autorun_lock hold, so Stop never waits for a whole batch


class Session:
    def __init__(self, cfg, align_dir, stack, compare_stack=None, workers=4, store_root=None,
                 validate_z_min=autorun.VALIDATE_Z[0], validate_z_max=autorun.VALIDATE_Z[1]):
        self.cfg, self.align_dir, self.stack, self.compare_stack = cfg, align_dir, stack, compare_stack
        self.workers = workers
        self.validate_z_min, self.validate_z_max = float(validate_z_min), float(validate_z_max)
        self.z_values = sorted(float(z) for z in renderws.all_z_values(cfg, stack))
        if not self.z_values:
            raise ValueError(f"stack {stack} has no sections")
        self.z_set = set(self.z_values)
        self.store = core.TryStore(store_root or os.path.join(hifiem_dir(align_dir), "tune_destripe", stack))
        self.store.mark_lost()
        warm_todo = self._warm_todo()   # snapshot now: tries made after start are scored by run_try
        self.sweep_store = sweep.SweepStore(self.store.root)
        self.spots = preview.SpotStore(self.store.root)
        self.render_locks = {}   # (tid, file) -> lock: a cold preview file is rendered once
        self.render_sem = threading.BoundedSemaphore(MAX_RENDERS)
        self.damage_locks = {}   # tid -> lock, so concurrent requests compute an old try's damage once
        self.local_locks = {}    # tid -> lock, the same for its local scores
        self.futures = {}   # tid -> executor Future, so a stopped sweep can cancel tries not yet started
        self.pool = ThreadPoolExecutor(workers)
        self.ctx = multiprocessing.get_context("spawn")   # the HTTP server is threaded; never fork it
        self.lock = threading.Lock()
        self.tiles = {}
        self.images = OrderedDict()
        self.load_locks = {}
        self.autorun_store = autorun.AutorunStore(self.store.root)
        self.autorun_store.mark_interrupted()   # after mark_lost: their queued tries are gone too
        self.autorun_lock = threading.Lock()    # auto run record changes (create, submit, stop, resume, advance)
        self.step_lock = threading.Lock()       # one stage step at a time
        self.wake = threading.Event()           # set when a try finishes
        self.closing = threading.Event()
        self.autostart_error = None
        self.monitor = threading.Thread(target=self._monitor, daemon=True, name="autorun-monitor")
        self.monitor.start()
        self.warm = threading.Thread(target=self._warm_up, args=(warm_todo,), daemon=True, name="score-warm-up")
        self.warm.start()

    def close(self, timeout=5.0):
        """Stop the auto run monitor (waits briefly for a step in progress) and cancel this session's queued tries,
        marking them lost so a clean shutdown leaves nothing queued; running tries and the pool are left to the
        caller."""
        self.closing.set()
        self.wake.set()
        t0 = time.time()
        for th in (self.monitor, self.warm):
            if th is not threading.current_thread():
                th.join(max(0.0, timeout - (time.time() - t0)))
        with self.lock:
            for tid, fut in list(self.futures.items()):
                if fut.cancel():
                    self.store.set_status(tid, "lost", "the app closed before the try started")

    def _warm_todo(self):
        """Done tries without current damage or local scores, sorted by z (each raw tile is loaded once)."""
        old = lambda st: core.current_damage(st) is None or core.current_local(st) is None
        return sorted(((t["id"], t["z"]) for t in self.store.all() if t["status"] == "done" and old(t.get("stats", {}))),
                      key=lambda x: (x[1], x[0]))

    def _warm_up(self, todo):
        """Background thread: compute the missing or old damage and local scores of the tries in todo, through
        damage() and local() (their single-flight locks: a request never duplicates this work; self.lock is never held
        while computing). Stops between tries when the session closes; progress goes to the job log."""
        if todo:
            print(f"score warm-up: {len(todo)} tries", flush=True)
        n = 0
        for tid, _ in todo:
            if self.closing.is_set():
                print(f"score warm-up stopped after {n}/{len(todo)} tries", flush=True)
                return
            for fn in (self.damage, self.local):
                try:
                    fn(tid)
                except Exception as e:
                    print(f"score warm-up: try {tid} {fn.__name__}: {type(e).__name__}: {e}", flush=True)
            n += 1
            if n % WARM_LOG_EVERY == 0 or n == len(todo):
                print(f"score warm-up: {n}/{len(todo)} tries", flush=True)

    def _damage_of(self, t):
        """A done try's damage: the stored value when current (no lock, no file access), else damage()."""
        d = core.current_damage(t.get("stats", {}))
        return d if d is not None else self.damage(t["id"])

    def _local_of(self, t):
        """A done try's local scores: the stored ones when current (no lock, no file access), else local()."""
        return core.current_local(t.get("stats", {})) or self.local(t["id"])

    def _z(self, z):
        z = float(z)
        if z not in self.z_set:
            raise ValueError(f"z {z:g} is not in stack {self.stack}")
        return z

    def _tile(self, stack, z):
        key = (stack, z)
        if key not in self.tiles:
            specs = renderws.tile_specs(self.cfg, stack, z)
            if len(specs) != 1:
                raise ValueError(f"{stack} z {z:g} has {len(specs)} tiles; only one tile per z is supported")
            self.tiles[key] = {"path": renderws.tile_image_path(specs[0]), "min_x": renderws.mask_min_x(specs[0])}
        return self.tiles[key]

    def _image(self, stack, z):
        """The raw tile (source stack) or the compare tile (PNG), with display range and profile stats; cached.
        Single-flight per (stack, z): a concurrent cold request waits for the first load, then reads the cache."""
        key = (stack, z)
        with self.lock:
            if key in self.images:
                self.images.move_to_end(key)
                return self.images[key]
            klock = self.load_locks.setdefault(key, threading.Lock())
        with klock:   # self.lock is never held across the tile load
            with self.lock:
                if key in self.images:
                    self.images.move_to_end(key)
                    return self.images[key]
            t = self._tile(stack, z)
            img = core.raw_tile(t["path"]) if stack == self.stack else pngio.read_png(t["path"])[0]
            e = {"img": img, "min_x": t["min_x"], "range": core.display_range(img, t["min_x"]),
                 "stats": core.profile_stats(img, t["min_x"])}
            with self.lock:
                self.images[key] = e
                while len(self.images) > MAX_IMAGES:
                    self.images.popitem(last=False)
            return e

    def saved_path(self):
        return os.path.join(hifiem_dir(self.align_dir), f"deband_{self.stack}.json")

    def info(self):
        p = self.saved_path()
        return {"stack": self.stack, "compare_stack": self.compare_stack, "n_z": len(self.z_values),
                "z_min": self.z_values[0], "z_max": self.z_values[-1],
                "default_z": 6000.0 if 6000.0 in self.z_set else self.z_values[0],
                "paper": core.paper_settings(), "saved": core.read_json(p) if os.path.exists(p) else None,
                "saved_path": p, "workers": self.workers, "presets": sweep.PRESETS,
                "sweep_paths": sweep.all_paths(), "max_sweep_tries": sweep.MAX_TRIES,
                "autorun_zs": list(autorun.DEFAULT_ZS), "max_autorun_tries": autorun.MAX_TRIES,
                "max_search_tries": autorun.SEARCH_MAX_TRIES, "max_search_rounds": autorun.SEARCH_MAX_ROUNDS}

    def overview(self, z):
        z = self._z(z)
        e = self._image(self.stack, z)
        img, f = e["img"], OVERVIEW
        h, w = img.shape[0] // f * f, img.shape[1] // f * f
        small = img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
        out = {"z": z, "png": png_b64(display8(small, *e["range"])), "factor": f, "shape": list(img.shape),
               "min_x": e["min_x"], "raw": e["stats"], "spot": list(self.spot(z))}
        if self.compare_stack:
            try:
                out["compare"] = self._image(self.compare_stack, z)["stats"]
            except Exception as err:   # a bad compare tile must not break the raw view
                out["compare_error"] = str(err) or type(err).__name__
        return out

    def tries(self):
        out = []
        with self.lock:   # TryStore.new creates the folder before settings.json; serialize with submit()
            all_tries = self.store.all()
        for t in all_tries:
            st = t.get("stats", {})
            loc = core.current_local(st) or {}   # never computed here: shown once known
            out.append({"id": t["id"], "z": t["z"], "status": t["status"], "submitted": t["submitted"],
                        "started": t.get("started"), "finished": t.get("finished"),
                        "error": t.get("error"), "seconds": st.get("seconds"), "stripe": st.get("stripe"),
                        "broad": st.get("broad"), "local_stripe": loc.get("local_stripe"),
                        "local_broad": loc.get("local_broad"), "diff": core.settings_diff(t["settings"]),
                        "settings": t["settings"]})
        return {"tries": out, "now": datetime.datetime.now().isoformat(timespec="seconds"), "workers": self.workers}

    def _run(self, tid, image_path, min_x, settings):
        """Pool entry point. Never lets an exception vanish in the executor: the try must end done or error."""
        try:
            self._run_try(tid, image_path, min_x, settings)
        except BaseException as e:
            try:
                self.store.set_status(tid, "error", repr(e))
            except BaseException:
                traceback.print_exc()   # last resort: the job log
                print(f"try {tid} could not be marked error: {e!r}", flush=True)
        finally:
            self.wake.set()

    def _run_try(self, tid, image_path, min_x, settings):
        self.store.set_status(tid, "running")
        p = self.ctx.Process(target=core.run_try_safe, args=(self.store.path(tid), image_path, min_x, settings))
        p.start()
        p.join()
        if os.path.exists(self.store.path(tid, "stats.json")):
            self.store.set_status(tid, "done")
            return
        err_path = self.store.path(tid, "error.txt")
        if not os.path.exists(err_path):   # killed or crashed (e.g. the app job was killed): not the settings' fault
            self.store.set_status(tid, "lost", f"worker ended without a result (exit code {p.exitcode})")
            return
        lines = [ln for ln in open(err_path).read().splitlines() if ln.strip()]
        self.store.set_status(tid, "error", lines[-1] if lines else f"worker exited with code {p.exitcode}")

    def submit(self, req):
        z = self._z(req["z"])
        settings = core.validate_settings(req["settings"])
        t = self._tile(self.stack, z)
        with self.lock:
            tid = self.store.find(z, settings)
            if tid is not None:
                return {"id": tid, "existing": True}
            tid = self.store.new(z, settings)
            fut = self.pool.submit(self._run, tid, t["path"], t["min_x"], settings)   # never blocks
            self.futures[tid] = fut      # same lock section as new(): Stop always sees a queued try's future
            fut.add_done_callback(lambda _, t=tid: self.futures.pop(t, None))   # no lock: may run inside this section
        return {"id": tid, "existing": False}

    def sweep(self, req):
        """Validate every combination, then submit each (z, settings) through submit(); record the sweep."""
        base = core.validate_settings(req["base"])
        fields = req["fields"]
        mode = req["mode"]
        zs = list(dict.fromkeys(self._z(z) for z in req["zs"]))
        if not zs:
            raise ValueError("a sweep needs at least one section (z)")
        sweep.check_raw(sweep.count(fields, mode))
        combos = sweep.combinations(base, fields, mode)
        sweep.check_cap(len(combos), len(zs))   # the cap counts unique tries, after duplicates are removed
        for z in zs:
            self._tile(self.stack, z)   # fail before anything is queued
        tries, reused = [], 0
        for z in zs:
            for vals, s in combos:
                r = self.submit({"z": z, "settings": s})
                reused += r["existing"]
                tries.append({"id": r["id"], "z": z, "values": list(vals), "reused": r["existing"]})
        with self.lock:
            sid = self.sweep_store.new({"name": str(req.get("name") or ""), "mode": mode, "zs": zs,
                                        "fields": [{"path": f["path"], "values": f["values"]} for f in fields],
                                        "tries": tries})
        return {"id": sid, "tries": [t["id"] for t in tries], "reused": reused}

    def sweeps(self):
        """Newest first; each try carries its current status and scores."""
        with self.lock:
            recs = self.sweep_store.all()
            by_id = {t["id"]: t for t in self.store.all()}
        out = []
        for rec in reversed(recs):
            rows = []
            for e in rec["tries"]:
                t = by_id.get(e["id"], {})
                st = t.get("stats", {})
                rows.append(dict(e, status=t.get("status", "lost"), stripe=st.get("stripe"), broad=st.get("broad"),
                                 seconds=st.get("seconds")))
            out.append(dict(rec, tries=rows))
        return {"sweeps": out}

    def _live_ids(self, sweep_id=None, run_id=None):
        """Try ids listed by sweeps that are not stopped and auto runs in stage 1 or 2, except the one given."""
        out = {e["id"] for r in self.sweep_store.all() if r["id"] != sweep_id and not r["stopped"] for e in r["tries"]}
        return out | {e["id"] for r in self.autorun_store.all() if r["id"] != run_id and r["state"] in autorun.ACTIVE
                      for e in autorun.entries(r) if e["id"] is not None}

    def stop_sweep(self, req):
        """Cancel the tries this sweep created that have not started; running tries finish. A queued try the sweep
        reused (a plain Run try or another sweep's), or that another sweep that is not stopped or a live auto run
        also lists, is kept and listed in kept_shared."""
        sid = int(req["id"])
        # autorun_lock first (same order as stop_autorun): a try the monitor has just reused is in the run's record
        # before this reads it, since the monitor persists each submit chunk before releasing the lock.
        with self.autorun_lock, self.lock:
            if sid not in self.sweep_store.ids():
                raise ValueError(f"no sweep {sid}")
            rec = self.sweep_store.get(sid)
            by_status = {t["id"]: t["status"] for t in self.store.all()}
            live_elsewhere = self._live_ids(sweep_id=sid)
            cancelled, kept = [], []
            for e in rec["tries"]:
                if by_status.get(e["id"]) != "queued":
                    continue
                fut = self.futures.get(e["id"])
                if e.get("reused") or e["id"] in live_elsewhere:
                    kept.append(e["id"])
                elif fut is not None and fut.cancel():
                    self.store.set_status(e["id"], "cancelled")
                    cancelled.append(e["id"])
            self.sweep_store.update(sid, stopped=True)
        return {"cancelled": cancelled, "kept_shared": kept}

    # ---- automatic run ----

    def _active_run(self):
        return next((r["id"] for r in self.autorun_store.all() if r["state"] in autorun.ACTIVE), None)

    def _run_rec(self, rid):
        rid = int(rid)
        if rid not in self.autorun_store.ids():
            raise ValueError(f"no auto run {rid}")
        return self.autorun_store.get(rid)

    def autorun(self, req):
        """Plan an auto run on req['zs'] (default 5760, 6000, 6240); the monitor submits its tries. mode: 'search'
        (default; pattern search until it converges) or 'staged' (stage 1, then on/off combinations). dry_run: only
        the plan size and time estimate."""
        mode = req.get("mode", "search")
        if mode not in ("search", "staged"):
            raise ValueError("mode must be 'search' or 'staged'")
        zs = list(dict.fromkeys(self._z(z) for z in req.get("zs", autorun.DEFAULT_ZS)))
        if not zs:
            raise ValueError("an auto run needs at least one section (z)")
        items = autorun.stage1_items()
        if mode == "search":
            autorun.check_search_cap(len(items), len(zs))
        else:
            autorun.check_cap(len(items), len(zs))
        for z in zs:
            self._tile(self.stack, z)   # fail before anything is recorded
        with self.lock:
            tries = self.store.all()
        have = {(t["z"], json.dumps(t["settings"], sort_keys=True)) for t in tries
                if t["status"] in ("queued", "running", "done")}
        new = sum((z, json.dumps(it["settings"], sort_keys=True)) not in have for it in items for z in zs)
        secs = sorted(t["stats"]["seconds"] for t in tries
                      if t["status"] == "done" and isinstance(t.get("stats", {}).get("seconds"), (int, float)))
        med = (secs[len(secs) // 2] + secs[(len(secs) - 1) // 2]) / 2 if secs else DEFAULT_SECONDS
        out = {"mode": mode, "new_tries": new, "estimate_s": round(-(-new // self.workers) * med)}
        if mode == "search":
            out.update(round0_tries=len(items) * len(zs), max_tries=autorun.SEARCH_MAX_TRIES,
                       max_rounds=autorun.SEARCH_MAX_ROUNDS)
        else:
            out.update(stage1_tries=len(items) * len(zs), stage2_max_tries=autorun.max_stage2_new(len(zs)))
        if req.get("dry_run"):
            return out
        with self.autorun_lock:
            active = self._active_run()
            if active is not None:
                raise ValueError(f"auto run {active} is still running; stop it first")
            out["id"] = self.autorun_store.new(autorun.new_search_record(zs, items) if mode == "search"
                                               else autorun.new_record(zs, items))
        self.wake.set()
        return out

    def default_autorun_zs(self):
        """The paper's sections (5760, 6000, 6240) when in the stack, else the stack's z nearest to each."""
        return list(dict.fromkeys(min(self.z_values, key=lambda v: (abs(v - z), v)) for z in autorun.DEFAULT_ZS))

    def autostart(self, mode="search"):
        """--autorun: unless a run is active, resume the newest interrupted run, else start one (mode) on the default
        sections. Logged; an error is logged and kept for the run panel, never raised."""
        try:
            with self.autorun_lock:
                active = self._active_run()
                interrupted = [r["id"] for r in self.autorun_store.all() if r["state"] == "interrupted"]
            if active is not None:
                out = {"active": active}
            elif interrupted:
                out = {"resumed": self.resume_autorun({"id": interrupted[-1]})["id"]}
            else:
                out = {"started": self.autorun({"zs": self.default_autorun_zs(), "mode": mode})["id"]}
            self.autostart_error = None
            print(f"autorun on start: {out}", flush=True)
            return out
        except Exception as e:
            self.autostart_error = f"{type(e).__name__}: {e}"
            print(f"autorun on start failed: {self.autostart_error}", flush=True)
            return {"error": self.autostart_error}

    def autoruns(self):
        """Newest first, as summaries with counts per stage and the validation of the winner (live while the run is
        validating, the recorded one when done, None for a run that has none)."""
        with self.lock:
            recs = self.autorun_store.all()
            by_id = {t["id"]: t for t in self.store.all()}
        status = {i: t["status"] for i, t in by_id.items()}
        runs = []
        for r in reversed(recs):
            out = autorun.summary(r, status)
            if r["state"] == "validate" and r.get("validate"):   # damage on demand: no lock held
                out["validation"] = autorun.validation_block(r, self._stage_stats(r, "validate", by_id))
            else:
                out["validation"] = r.get("validation")
            runs.append(out)
        return {"runs": runs, "autostart_error": self.autostart_error}

    def _snap_one_tile(self, z):
        """The stack z nearest to z (lower on a tie) that has exactly one tile."""
        for v in sorted(self.z_values, key=lambda v: (abs(v - z), v)):
            try:
                self._tile(self.stack, v)
                return v
            except ValueError:
                continue
        raise ValueError("no section with one tile to validate on")

    def validation_zs(self, rec):
        """The sections to validate the run's winner on (see autorun.validation_zs), within the stack's z range."""
        lo, hi = max(self.validate_z_min, self.z_values[0]), min(self.validate_z_max, self.z_values[-1])
        return autorun.validation_zs(rec["zs"], lo, hi, self._snap_one_tile) if lo <= hi else []

    def proposals(self, n=10):
        """The top n settings of the newest auto run across all its z (see autorun.rank_proposals). The damage of
        done tries is computed on demand with no lock held."""
        n = int(n)
        if not 0 < n <= MAX_TOP:
            raise ValueError(f"n must be in 1..{MAX_TOP}")
        with self.autorun_lock:
            ids = self.autorun_store.ids()
            rec = self.autorun_store.get(ids[-1]) if ids else None
        if rec is None:
            return {"run": None, "state": None, "proposals": [], "excluded_guard": 0, "incomplete": 0, "paper": None,
                    "validation_warning": None}
        with self.lock:
            by_id = {t["id"]: t for t in self.store.all()}
        adverse = ((rec.get("validation") or {}).get("summary") or {}).get("adverse") or None   # N sections, else None
        if autorun.mode(rec) == "search":
            return dict(autorun.rank_proposals(rec, self._stage_stats(rec, "search", by_id), None, n),
                        run=rec["id"], state=rec["state"], validation_warning=adverse)
        s2 = rec.get("stage2")
        s2 = s2 if s2 and not s2["skipped"] else None
        stats1 = self._stage_stats(rec, "stage1", by_id)
        stats2 = self._stage_stats(rec, "stage2", by_id) if s2 else None
        return dict(autorun.rank_proposals(rec, stats1, stats2, n), run=rec["id"], state=rec["state"],
                    validation_warning=adverse)

    def stop_autorun(self, req):
        """Cancel the run's queued tries (the sweep stop rule) and mark it stopped; running tries finish.
        Mirror case not covered: a sweep() still submitting has not written its record yet, so a try it has just
        reused from this run can be cancelled here (the same window as between two sweeps)."""
        with self.autorun_lock:
            rec = self._run_rec(req["id"])
            if rec["state"] not in autorun.ACTIVE:
                raise ValueError(f"auto run {rec['id']} is {rec['state']}")
            cancelled, kept = [], []
            with self.lock:
                status = {t["id"]: t["status"] for t in self.store.all()}
                live_elsewhere = self._live_ids(run_id=rec["id"])
                for e in autorun.entries(rec):
                    if e["id"] is None or status.get(e["id"]) != "queued" or e["id"] in cancelled + kept:
                        continue
                    fut = self.futures.get(e["id"])
                    if e["reused"] or e["id"] in live_elsewhere:
                        kept.append(e["id"])
                    elif fut is not None and fut.cancel():
                        self.store.set_status(e["id"], "cancelled")
                        cancelled.append(e["id"])
                self.autorun_store.put(dict(rec, state="stopped"))
        return {"cancelled": cancelled, "kept_shared": kept}

    def resume_autorun(self, req):
        """A stopped or interrupted run: clear its lost and cancelled tries and go on with its stage. A search run
        goes on with its current round (recorded decisions stand); only that round's tries are submitted again."""
        with self.autorun_lock:
            rec = self._run_rec(req["id"])
            if rec["state"] not in ("stopped", "interrupted"):
                raise ValueError(f"auto run {rec['id']} is {rec['state']}; only a stopped or interrupted run resumes")
            active = self._active_run()
            if active is not None:
                raise ValueError(f"auto run {active} is still running; stop it first")
            search = autorun.mode(rec) == "search"
            stage = ("validate" if rec["winner"] is not None else "search" if search else
                     "stage2" if rec["stage2"] and not rec["stage2"]["skipped"] else "stage1")   # a winner: validating
            with self.lock:
                status = {t["id"]: t["status"] for t in self.store.all()}
            n = autorun.reset_missing(autorun.stage_entries(rec, stage), status) if rec.get(stage) else 0
            rec["state"] = stage
            self.autorun_store.put(rec)
        self.wake.set()
        return dict({"id": rec["id"], "state": stage, "resubmit": n}, **({"round": rec["round"]} if search else {}))

    def _monitor(self):
        while not self.closing.is_set():
            self.wake.wait(MONITOR_S)
            self.wake.clear()
            if self.closing.is_set():
                break
            try:
                self.autorun_step()
            except Exception:
                traceback.print_exc()

    def autorun_step(self):
        """Submit the active run's missing tries; when its stage is complete, advance it. Idempotent. An exception is
        kept in the run record ("error", shown on the page) until a step succeeds, then re-raised."""
        with self.step_lock:
            self._step_rid = None
            try:
                while self._step_once():
                    pass
            except Exception as e:
                self._set_run_error(f"{type(e).__name__}: {e}")
                raise
            self._set_run_error(None)

    def _set_run_error(self, msg):
        """Store (or clear, msg None) the step error of the run this step worked on; written only when it changes."""
        if self._step_rid is None:
            return
        with self.autorun_lock:
            rec = self.autorun_store.get(self._step_rid)
            if rec.get("error") != msg:
                if msg is None:
                    rec.pop("error", None)
                else:
                    rec["error"] = msg
                self.autorun_store.put(rec)

    def _step_once(self):
        """One pass: submit in chunks (autorun_lock released between them, each chunk persisted), then advance a
        complete stage. True when the stage advanced or changed under it (look again)."""
        while True:
            with self.autorun_lock:
                rid = self._active_run()
                if rid is None:
                    return False
                self._step_rid = rid
                rec = self.autorun_store.get(rid)
                stage = rec["state"]
                if stage == "validate" and rec.get("validate") is None:
                    return self._plan_validation(rid)
                items = rec[stage]["items"]
                todo = [e for e in rec[stage]["tries"] if e["id"] is None][:SUBMIT_CHUNK]
                if not todo:
                    break
                try:
                    for e in todo:   # submit() dedups: done, running and queued tries are reused
                        r = self.submit({"z": e["z"], "settings": items[e["item"]]["settings"]})
                        e.update(id=r["id"], reused=r["existing"])
                finally:
                    self.autorun_store.put(rec)
            time.sleep(0.01)   # Lock is not fair: let a waiting Stop take autorun_lock before the next chunk
        with self.lock:
            by_id = {t["id"]: t for t in self.store.all()}
        if not autorun.complete(autorun.stage_entries(rec, stage), {i: t["status"] for i, t in by_id.items()}):
            return False
        stats = self._stage_stats(rec, stage, by_id)   # damage on demand: no lock held
        stats1 = self._stage_stats(rec, "stage1", by_id) if stage == "stage2" else stats
        ids = lambda r: [e["id"] for e in r[stage]["tries"]]
        with self.autorun_lock:
            cur = self.autorun_store.get(rid)
            if cur["state"] != stage:   # stopped meanwhile
                return False
            if ids(cur) != ids(rec):    # stopped and resumed meanwhile: these stats are stale
                return True
            if stage == "search":
                autorun.advance_search(cur, stats)   # decides the current round once, then plans the next or finishes
            elif stage == "validate":
                autorun.finish_validation(cur, stats)
            elif stage == "stage1":
                autorun.finish_stage1(cur, stats)
            else:
                autorun.finish_stage2(cur, stats, stats1)
            self.autorun_store.put(cur)
        return True

    def _plan_validation(self, rid):
        """The winner is found: choose the validation sections (tile lookups, so autorun_lock is released) and plan the
        validation; a run with no usable section is done with a note. True: look again."""
        rec = self.autorun_store.get(rid)
        self.autorun_lock.release()
        try:
            try:
                zs, why = self.validation_zs(rec), "no validation section"
            except ValueError as e:
                zs, why = [], str(e)
        finally:
            self.autorun_lock.acquire()
        cur = self.autorun_store.get(rid)
        if cur["state"] != "validate" or cur.get("validate") is not None:
            return True    # stopped meanwhile (or planned): look again
        if zs:
            autorun.plan_validation(cur, zs)
        else:
            cur["notes"].append(f"validation skipped: {why}")
            cur["state"] = "done"
        self.autorun_store.put(cur)
        return True

    def _damage_or_none(self, t):
        try:
            return self._damage_of(t)
        except Exception:
            return None

    def _local_or_none(self, t):
        try:
            return self._local_of(t)
        except Exception:
            return {}

    def _stage_stats(self, rec, stage, by_id):
        """{(item, z): {id, status, broad, stripe, local_stripe, local_broad, damage, guard}}; the guard compares with
        the run's paper try at each z. Damage and local scores missing from a done try are computed on demand."""
        paper = {e["z"]: e["id"] for e in autorun.paper_entries(rec, stage if stage == "validate" else None)}
        pdmg = {z: self._damage_or_none(by_id[i]) if by_id.get(i, {}).get("status") == "done" else None
                for z, i in paper.items()}
        out = {}
        for e in rec[stage]["tries"]:
            t = by_id.get(e["id"], {})
            done = t.get("status") == "done"
            d = self._damage_or_none(t) if done else None
            loc = self._local_or_none(t) if done else {}
            out[(e["item"], e["z"])] = {"id": e["id"], "status": t.get("status", "lost"),
                                        "broad": t.get("stats", {}).get("broad"), "damage": d,
                                        "stripe": t.get("stats", {}).get("stripe"),
                                        "local_stripe": loc.get("local_stripe"), "local_broad": loc.get("local_broad"),
                                        "guard": core.guard_verdict(d, pdmg.get(e["z"]))}
        return out

    def _done_try(self, tid, z=None):
        tid = int(tid)
        with self.lock:
            if tid not in self.store.ids():
                raise ValueError(f"no try {tid}")
            t = self.store.get(tid)
        if t["status"] != "done":
            raise ValueError(f"try {tid} is {t['status']}")
        if z is not None and t["z"] != z:
            raise ValueError(f"try {tid} is for z {t['z']:g}, not {z:g}")
        return t

    def crop(self, req):
        z = self._z(req["z"])
        size = int(req["size"])
        if not 0 < size <= MAX_CROP:
            raise ValueError(f"size must be in 1..{MAX_CROP}")
        e = self._image(self.stack, z)
        img = e["img"]
        hh, ww = img.shape
        x0 = min(max(0, int(req["x0"])), max(0, ww - size))
        y0 = min(max(0, int(req["y0"])), max(0, hh - size))
        win = np.s_[y0:y0 + size, x0:x0 + size]
        raw = img[win]
        out = {"x0": x0, "y0": y0, "size": size, "raw": png_b64(display8(raw, *e["range"]))}
        a, b = req.get("a"), req.get("b")
        lo, hi = e["range"]
        fin = {"raw": preview.norm01(raw, lo, hi)}   # float32 crops in display units, for the spectra
        if a is not None:
            ta = self._done_try(a, z)
            ra = np.asarray(self.store.result(ta["id"])[win])
            d = raw.astype(np.float32) - ra
            m = max(float(np.percentile(np.abs(d), 99.5)), 1.0)
            out.update(a=png_b64(display8(ra, *e["range"])), removed=png_b64(display8(d, -m, m)),
                       removed_range=m, a_stats=ta["stats"])
            fin["a"], fin["removed"] = preview.norm01(ra, lo, hi), preview.norm01(d, lo, hi, centred=True)
        if b == "compare":
            if not self.compare_stack:
                raise ValueError("no compare stack")
            try:
                c = self._image(self.compare_stack, z)
                out.update(b=png_b64(display8(c["img"][win], *c["range"])), b_stats=c["stats"])
                fin["b"] = preview.norm01(c["img"][win], *c["range"])
            except Exception as err:   # a bad compare tile must not break the raw/A panes
                out["b_error"] = str(err) or type(err).__name__
        elif b is not None:
            tb = self._done_try(b, z)
            rb = np.asarray(self.store.result(tb["id"])[win])
            out.update(b=png_b64(display8(rb, *e["range"])), b_stats=tb["stats"])
            fin["b"] = preview.norm01(rb, lo, hi)
        self._add_spectra(out, fin)
        return out

    @staticmethod
    def _add_spectra(out, panes):
        """Add the Fourier spectra of the crop's panes (<pane>_fft PNGs, fft_range, <pane>_fft_error); the panes are
        float32 crops in display units, so the spectra are computed on the crop only and compare directly."""
        res = preview.spectra(panes)
        for k, v in res["png"].items():
            out[k] = base64.b64encode(v).decode("ascii")
        for k, msg in res["errors"].items():
            out[f"{k}_fft_error"] = msg
        if res["range"] is not None:
            out["fft_range"] = list(res["range"])

    # ---- damage, guard, previews, gallery ----

    def damage(self, tid):
        """A done try's damage score (current definition, damage_v == DAMAGE_VERSION). A try without one, or with an
        older definition, is computed from result.npy and the raw tile (no self.lock held) and written back to its
        stats.json together with damage_v; an old value is never returned."""
        t = self._done_try(tid)
        cur = lambda st: st.get("damage_v") == core.DAMAGE_VERSION and "damage" in st
        if cur(t["stats"]):
            return t["stats"]["damage"]
        with self.lock:
            klock = self.damage_locks.setdefault(t["id"], threading.Lock())
        with klock:
            st = self.store.get(t["id"])["stats"]
            if not cur(st):
                e = self._image(self.stack, t["z"])
                self.store.add_stats(t["id"], damage=core.damage_score(e["img"], self.store.result(t["id"]), e["min_x"]),
                                     damage_v=core.DAMAGE_VERSION)
            return self.store.get(t["id"])["stats"]["damage"]

    def local(self, tid):
        """A done try's local scores {local_stripe, local_broad, local_stripe_p90} (local_v == LOCAL_VERSION). A try
        without them, or with an older definition, gets them computed from result.npy in units of the raw tile's range
        (min_x and the range from the cached raw tile; no self.lock held) and written back to its stats.json together
        with local_v; an old value is never returned."""
        t = self._done_try(tid)
        loc = core.current_local(t["stats"])
        if loc is not None:
            return loc
        with self.lock:
            klock = self.local_locks.setdefault(t["id"], threading.Lock())
        with klock:
            loc = core.current_local(self.store.get(t["id"])["stats"])
            if loc is None:
                e = self._image(self.stack, t["z"])
                if "raw_range" not in e:   # once per cached raw tile (a race only computes it twice)
                    e["raw_range"] = core.raw_range(e["img"], e["min_x"])
                loc = core.local_scores(self.store.result(t["id"]), e["min_x"], e["raw_range"])
                self.store.add_stats(t["id"], **loc, local_v=core.LOCAL_VERSION)
            return loc

    def paper_try(self, z):
        """Id of the done try with the paper settings at z, or None."""
        z = self._z(z)
        with self.lock:
            tries = [t for t in self.store.all() if t["z"] == z]
        return core.paper_try_ids(tries).get(z)

    def guard(self, tid):
        """'pass', 'fail' or 'unknown' (no paper try at the try's z) for a done try."""
        t = self._done_try(tid)
        p = self.paper_try(t["z"])
        return core.guard_verdict(self.damage(t["id"]), None if p is None else self.damage(p))

    def spot(self, z):
        """The preview spot (x, y, size) of z: the stored one, else the centre of the tile at the default size."""
        z = self._z(z)
        s = self.spots.get(z)
        if s is not None:
            return s
        h, w = self._image(self.stack, z)["img"].shape
        return (w // 2, h // 2, preview.SPOT_SIZE)

    def set_spot(self, req):
        z = self._z(req["z"])
        x, y = int(req["x"]), int(req["y"])
        size = req.get("size", preview.SPOT_SIZE)
        if isinstance(size, bool) or size not in preview.SPOT_SIZES:
            raise ValueError(f"size must be one of {list(preview.SPOT_SIZES)}")
        h, w = self._image(self.stack, z)["img"].shape
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"spot ({x}, {y}) is outside the tile ({w} x {h})")
        self.spots.set(z, x, y, int(size))
        return {"z": z, "x": x, "y": y, "size": int(size)}

    def preview(self, tid, kind, z=None, thumb=False):
        """PNG bytes of a preview image; try kinds are cached in the try's folder. thumb: a spot image block-mean
        downsampled to at most THUMB_MAX px (cached as <kind>_<x>_<y>_<size>_t.png, made in the same render pass as
        the full PNG, or from the cached full PNG); removed_tile has no thumbnail."""
        if kind in ("raw_spot", "compare_spot"):
            z = self._z(z)
            x, y, size = self.spot(z)
            if kind == "compare_spot" and not self.compare_stack:
                raise ValueError("no compare stack")
            e = self._image(self.stack if kind == "raw_spot" else self.compare_stack, z)
            a = preview.raw8(e["img"], preview.spot_window(e["img"].shape, x, y, size), e["range"])
            return preview.png_bytes(preview.thumb8(a) if thumb else a)
        if kind not in ("removed_tile", "corrected_spot", "removed_spot"):
            raise ValueError(f"unknown preview kind {kind}")
        t = self._done_try(tid)
        thumb = bool(thumb) and kind != "removed_tile"
        if kind == "removed_tile":
            name = "removed_tile.png"
        else:
            x, y, size = self.spot(t["z"])
            name = f"{kind}_{x}_{y}_{size}.png"   # the key includes the spot centre and size
        path = self.store.path(t["id"], name)
        tpath = path[:-len(".png")] + "_t.png"
        want = tpath if thumb else path
        if os.path.exists(want):
            return self._read_png(want)
        with self.lock:
            flock = self.render_locks.setdefault(path, threading.Lock())   # one lock for a PNG and its thumbnail
        with flock:   # single flight per file; the file is re-checked inside
            if os.path.exists(want):
                return self._read_png(want)
            with self.render_sem:
                if os.path.exists(path):          # only the thumbnail is missing: from the full PNG, not the tile
                    self._write_png(t["id"], tpath, preview.png_bytes(preview.thumb8(preview.png_array(self._read_png(path)))))
                else:
                    e = self._image(self.stack, t["z"])
                    out = self.store.result(t["id"])
                    if kind == "removed_tile":
                        self._write_png(t["id"], path, preview.removed_tile_png(e["img"], out, e["min_x"]))
                    else:
                        win = preview.spot_window(e["img"].shape, x, y, size)   # only the window is copied
                        a = (preview.corrected8(out, win, e["range"]) if kind == "corrected_spot"
                             else preview.removed8(e["img"], out, win))
                        self._write_png(t["id"], path, preview.png_bytes(a))
                        self._write_png(t["id"], tpath, preview.png_bytes(preview.thumb8(a)))   # same pass
            data = self._read_png(want)
        with self.lock:
            self.render_locks.pop(path, None)
        return data

    def _write_png(self, tid, path, data):
        tmp = self.store.path(tid, f".tmp_{threading.get_ident()}_{os.path.basename(path)}")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    @staticmethod
    def _read_png(path):
        with open(path, "rb") as f:
            return f.read()

    def gallery(self, z="all"):
        """Cards of the done tries (all z, or one), sorted by z then local (local_stripe + local_broad; none last);
        damage and local scores computed where missing. A try whose damage or local scores cannot be computed (missing
        result, unreadable tile, no stats) still gets a card: damage / local None, guard 'unknown' and an "error"
        string; the paper try's damage failing makes every card at that z unknown."""
        zf = None if z == "all" else self._z(z)
        with self.lock:
            done = [t for t in self.store.all() if t["status"] == "done"]
        paper = core.paper_try_ids(done)
        by_id = {t["id"]: t for t in done}
        spots = self.spots.all()   # once per call
        pdmg = {}
        cards = []
        broad = lambda t: t.get("stats", {}).get("broad")
        for t in sorted((t for t in done if zf is None or t["z"] == zf), key=lambda t: (t["z"], t["id"])):
            if t["z"] not in pdmg:
                try:
                    pdmg[t["z"]] = self._damage_of(by_id[paper[t["z"]]]) if t["z"] in paper else None
                except Exception:
                    pdmg[t["z"]] = None
            card = {"id": t["id"], "z": t["z"], "broad": broad(t), "stripe": t.get("stats", {}).get("stripe"),
                    "local_stripe": None, "local_broad": None, "local": None,
                    "damage": None, "guard": "unknown", "diff": core.settings_diff(t["settings"]),
                    "spot": list(spots[t["z"]]) if t["z"] in spots else None}
            try:
                card["damage"] = self._damage_of(t)
                card["guard"] = core.guard_verdict(card["damage"], pdmg[t["z"]])
            except Exception as err:
                card["error"] = f"damage: {str(err) or type(err).__name__}"
            try:
                loc = self._local_of(t)
                card.update(local_stripe=loc["local_stripe"], local_broad=loc["local_broad"],
                            local=autorun.score(loc, "local"))
            except Exception as err:
                card.setdefault("error", f"local: {str(err) or type(err).__name__}")
            if broad(t) is None:
                card.setdefault("error", "stats.json has no broad score")
            cards.append(card)
        cards.sort(key=lambda c: (c["z"], c["local"] is None, c["local"] or 0, c["id"]))
        return {"cards": cards}

    def top(self, z, n=10):
        """The n best by local at z among tries passing the guard (all of them when z has no usable paper try)."""
        z = self._z(z)
        n = int(n)
        if not 0 < n <= MAX_TOP:
            raise ValueError(f"n must be in 1..{MAX_TOP}")
        cards = [c for c in self.gallery(z)["cards"] if c["local"] is not None and "error" not in c]
        if any(c["guard"] != "unknown" for c in cards):
            cards = [c for c in cards if c["guard"] == "pass"]
        return {"tries": cards[:n]}

    def save(self, req):
        t = self._done_try(req["id"])
        path = self.saved_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = path[:-len(".json")]
        core.write_json_atomic(path, t["settings"])
        core.write_json_atomic(f"{base}.{stamp}.json", t["settings"])
        core.write_json_atomic(f"{base}.meta.json", {"try": t["id"], "z": t["z"], "stripe": t["stats"]["stripe"],
                                                     "broad": t["stats"]["broad"], "saved": stamp,
                                                     "store": self.store.root})
        return {"saved": path}


def make_server(session, host="0.0.0.0", port=0):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), "application/json", code)

        def _guard(self, fn):
            try:
                fn()
            except (ValueError, KeyError, TypeError) as e:  # bad request (includes malformed JSON)
                self._json({"error": str(e) if isinstance(e, ValueError) else repr(e)}, 400)
            except Exception as e:  # report to the page instead of dropping the connection
                self._json({"error": repr(e)}, 500)

        def do_GET(self):
            u = urlparse(self.path)

            def go():
                if u.path in ("/", "/index.html", "/destripe.html"):
                    with open(os.path.join(STATIC, "destripe.html"), "rb") as f:
                        self._send(f.read(), "text/html; charset=utf-8")
                elif u.path == "/api/info":
                    self._json(session.info())
                elif u.path == "/api/overview":
                    self._json(session.overview(parse_qs(u.query)["z"][0]))
                elif u.path == "/api/tries":
                    self._json(session.tries())
                elif u.path == "/api/sweeps":
                    self._json(session.sweeps())
                elif u.path == "/api/autoruns":
                    self._json(session.autoruns())
                elif u.path == "/api/proposals":
                    self._json(session.proposals(parse_qs(u.query).get("n", ["10"])[0]))
                elif u.path == "/api/preview":
                    q = parse_qs(u.query)
                    self._send(session.preview(q.get("id", [None])[0], q["kind"][0], q.get("z", [None])[0],
                                               q.get("thumb", ["0"])[0] == "1"), "image/png")
                elif u.path == "/api/gallery":
                    self._json(session.gallery(parse_qs(u.query).get("z", ["all"])[0]))
                elif u.path == "/api/top":
                    q = parse_qs(u.query)
                    self._json(session.top(q["z"][0], q.get("n", ["10"])[0]))
                else:
                    self._json({"error": "not found"}, 404)
            self._guard(go)

        def do_POST(self):
            def go():
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    self._json({"error": "Content-Type must be application/json"}, 415)
                    return
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/try":
                    self._json(session.submit(req))
                elif self.path == "/api/sweep":
                    self._json(session.sweep(req))
                elif self.path == "/api/sweep/stop":
                    self._json(session.stop_sweep(req))
                elif self.path == "/api/autorun":
                    self._json(session.autorun(req))
                elif self.path == "/api/autorun/stop":
                    self._json(session.stop_autorun(req))
                elif self.path == "/api/autorun/resume":
                    self._json(session.resume_autorun(req))
                elif self.path == "/api/crop":
                    self._json(session.crop(req))
                elif self.path == "/api/spot":
                    self._json(session.set_spot(req))
                elif self.path == "/api/save":
                    self._json(session.save(req))
                elif self.path == "/api/stop":
                    self._json({"stopping": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._json({"error": "not found"}, 404)
            self._guard(go)

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    from ..config import read_volume_config
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--stack", required=True)
    ap.add_argument("--compare-stack", default=None)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--autorun", action="store_true", help="start (or resume) the automatic run when the app starts")
    ap.add_argument("--autorun-mode", choices=("search", "staged"), default="search",
                    help="the mode of a run --autorun starts (default search)")
    ap.add_argument("--validate-z-min", type=float, default=autorun.VALIDATE_Z[0],
                    help="first section of the winner's validation range (default the production range)")
    ap.add_argument("--validate-z-max", type=float, default=autorun.VALIDATE_Z[1], help="last section of that range")
    a = ap.parse_args(argv)
    cfg = read_volume_config(a.align_dir)
    session = Session(cfg, a.align_dir, a.stack, a.compare_stack, a.workers, validate_z_min=a.validate_z_min,
                      validate_z_max=a.validate_z_max)
    srv = make_server(session)
    url = f"http://{socket.gethostname().split('.')[0]}.int.janelia.org:{srv.server_address[1]}/"
    os.makedirs(hifiem_dir(a.align_dir), exist_ok=True)
    with open(os.path.join(hifiem_dir(a.align_dir), "tune_destripe_url.txt"), "w") as f:
        f.write(url + "\n")
    print(f"destripe tuning app: {url}", flush=True)
    if a.autorun:
        session.autostart(mode=a.autorun_mode)
    timer = threading.Timer(max(60.0, a.hours * 3600 - 300), srv.shutdown)  # stop 5 min before the LSF wall
    timer.daemon = True
    timer.start()
    try:
        srv.serve_forever()
    finally:
        timer.cancel()
        session.close()
        srv.server_close()
        session.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
