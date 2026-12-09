"""Step 56B/56C: destripe the PNG tiles of a hack stack in place, then set the stack COMPLETE."""
import argparse
import hashlib
import json
import os
import time

from . import renderws, pngio
from .destripe import destripe_tile, stripe_score
from .hifiem import DEBAND
from .version import VERSION


def settings_tag(deband=None):
    """PNG tag: code version + a hash of the deband settings, so a resume with other settings is caught."""
    d = json.dumps(DEBAND if deband is None else deband, sort_keys=True)
    return f"{VERSION}:{hashlib.sha1(d.encode()).hexdigest()[:12]}"


def accepted_tags(deband=None):
    """Tags that mean "done with these settings". Runs before the settings hash tagged bare VERSION, and always used
    the paper DEBAND, so that tag counts as done only for the paper settings."""
    tags = {settings_tag(deband)}
    if deband is None or json.dumps(deband, sort_keys=True) == json.dumps(DEBAND, sort_keys=True):
        tags.add(VERSION)
    return tags


def under(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


def list_tiles(cfg, stack, min_z, max_z):
    tiles = []
    for z in renderws.z_values(cfg, stack, min_z, max_z):
        for s in renderws.tile_specs(cfg, stack, z):
            tiles.append({"tile_id": s["tileId"], "z": z, "path": renderws.tile_image_path(s),
                          "min_x": renderws.mask_min_x(s)})
    return tiles


def process_tile(tile, deband, version, score, accept=()):
    t0 = time.time()
    if not os.path.exists(tile["path"]):
        return dict(tile, status="missing")
    tag = pngio.read_tag(tile["path"])
    if tag == version or tag in accept:
        return dict(tile, status="skipped")
    if tag is not None:   # destriped before with other settings: never destripe twice or mix settings
        return dict(tile, status="settings_differ", tag=tag)
    arr, _ = pngio.read_png(tile["path"])
    out = destripe_tile(arr, tile["min_x"], deband)
    pngio.write_png_tagged(tile["path"], out, version)
    r = dict(tile, status="done", seconds=round(time.time() - t0, 1))
    if score:
        mx = tile["min_x"]
        r.update(stripe_before=stripe_score(arr[:, mx:]), stripe_after=stripe_score(out[:, mx:]))
    return r


def run(client, cfg, stack, min_z, max_z, run_dir, deband=None, version=None, score_every=50, *, source_stack):
    """source_stack: the stack the render pass read. version: the PNG tag to write; default settings_tag(deband)."""
    from .cluster import gather_all
    t0 = time.time()
    accept = tuple(sorted(accepted_tags(deband))) if version is None else ()
    version = version or settings_tag(deband)
    tile_root = os.path.join(cfg["RENDER_NRS_ROOT"], "tiles_hifiem")
    if not renderws.stack_exists(cfg, stack):
        report = {"complete": False, "problems": [{"status": "missing_stack", "stack": stack}]}
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
        return report
    tiles = list_tiles(cfg, stack, min_z, max_z)
    # destripe works in place: only ever touch PNGs that step 56's own render pass wrote, never another stack's images
    foreign = [dict(t, status="foreign_path") for t in tiles if not under(t["path"], tile_root)]
    ours = [t for t in tiles if under(t["path"], tile_root)]
    futs = {client.submit(process_tile, t, deband, version, i % score_every == 0, accept, pure=False, retries=2): t
            for i, t in enumerate(ours)}
    results = [dict(t, **r) if r.get("status") == "error" else r for t, r in gather_all(client, futs)] + foreign
    results.sort(key=lambda r: (r["z"], r["tile_id"]))
    problems = [r for r in results if r["status"] not in ("done", "skipped")]
    # the render pass keeps the source tile ids, so every source tile in the range must be in the output
    expected = set(renderws.tile_ids(cfg, source_stack, min_z, max_z))
    have = {t["tile_id"] for t in tiles}
    problems += [{"z": None, "tile_id": i, "status": "missing_tile"} for i in sorted(expected - have)]
    problems += [{"z": None, "tile_id": i, "status": "not_in_source"} for i in sorted(have - expected)]
    # COMPLETE is for the whole stack, so this run must have covered all of it
    outside = [z for z in renderws.all_z_values(cfg, stack) if z < min_z or z > max_z]
    if outside:
        problems.append({"z": None, "tile_id": None, "status": "sections_outside_range", "count": len(outside),
                         "min_z": min(outside), "max_z": max(outside)})
    complete = bool(tiles) and not problems
    report = {"stack": stack, "min_z": min_z, "max_z": max_z, "version": version,
              "deband": DEBAND if deband is None else deband, "n_tiles": len(tiles),
              "expected_tiles": len(expected),
              "complete": complete, "problems": problems, "seconds": round(time.time() - t0, 1), "tiles": results}
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    if complete:
        renderws.set_state(cfg, stack, "COMPLETE")
    return report


def main(argv=None):
    from .config import read_volume_config
    from . import cluster
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--stack", required=True)
    ap.add_argument("--source-stack", required=True, help="the stack the render pass read; its tiles must all be done")
    ap.add_argument("--min-z", type=float, required=True)
    ap.add_argument("--max-z", type=float, required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--deband-json", default=None)
    ap.add_argument("--max-workers", type=int, default=100)
    ap.add_argument("--walltime", default="7:59")
    ap.add_argument("--local", action="store_true", help="local Dask cluster (tests only)")
    a = ap.parse_args(argv)
    cfg = read_volume_config(a.align_dir)
    deband = json.load(open(a.deband_json)) if a.deband_json else None
    ctx = cluster.local_client() if a.local else cluster.lsf_client(cfg["BILL_TO"], a.max_workers, a.walltime)
    with ctx as client:
        rep = run(client, cfg, a.stack, a.min_z, a.max_z, a.run_dir, deband, source_stack=a.source_stack)
    print(json.dumps({k: rep[k] for k in ("stack", "n_tiles", "complete", "seconds")}), flush=True)
    if not rep["complete"]:
        print(f"{len(rep['problems'])} problem tiles; stack left LOADING; see {a.run_dir}/report.json", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
