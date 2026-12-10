"""Step 60: hifiem destripe of an aligned OME-Zarr v2 volume (z, y, x), section by section -> a new zarr with the
same shape, chunks, compression and OME-NGFF metadata, plus its pyramid. The zero fill outside the tissue is masked
(deband bwmask) and stays zero."""
import argparse
import datetime
import json
import mmap
import multiprocessing as mp
import os
import time

import numpy as np
import tensorstore as ts
from threadpoolctl import threadpool_limits

from .hifiem import DEBAND, deband_v_3_00
from .n5job import STRIP, _check_resume, _gather, _start_job, downsample_block, slab_ranges
from .version import VERSION


def _spec(root, k):
    return {"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(root, f"s{k}")}}


def open_level(root, k, write=False):
    return ts.open(_spec(root, k), read=True, write=write).result()


def zarray(root, k):
    with open(os.path.join(root, f"s{k}", ".zarray")) as f:
        return json.load(f)


def create_level(in_root, out_root, k):
    meta = {key: v for key, v in zarray(in_root, k).items() if key != "node_type"}  # not a zarr v2 key
    return ts.open(dict(_spec(out_root, k), metadata=meta), create=True, open=True, read=True, write=True).result()


def levels(root):
    k = 0
    while os.path.exists(os.path.join(root, f"s{k}", ".zarray")):
        k += 1
    return list(range(k))


def destripe_section(sec, params):
    """One z section; pixels == 0 are fill: masked out of the deband and kept 0. Tissue is clipped to >= 1 so it
    never turns into fill."""
    m = sec > 0
    if not m.any():
        return sec
    d = deband_v_3_00(sec.astype(np.float32), bwmask=m, **params)
    return np.where(m, np.clip(np.rint(d), 1, np.iinfo(sec.dtype).max), 0).astype(sec.dtype)


_SLAB, _PARAMS = None, None   # set before the fork; the children destripe sections of the shared slab in place


def _destripe_in_place(i):
    _SLAB[i] = destripe_section(_SLAB[i], _PARAMS)


def destripe_slab(slab, params, procs):
    """Destripes every section of a z slab in forked processes (hifiem is GIL-bound: 4 threads ran 1.7x faster than
    one). The slab sits in shared memory, so the children write their sections in place with no copies."""
    global _SLAB, _PARAMS
    shared = np.frombuffer(mmap.mmap(-1, slab.nbytes), slab.dtype).reshape(slab.shape)
    shared[:] = slab
    del slab
    _SLAB, _PARAMS = shared, params
    import cv2
    cv2.setNumThreads(1)
    try:
        with threadpool_limits(1), mp.get_context("fork").Pool(procs) as pool:   # one core per section
            pool.map(_destripe_in_place, range(shared.shape[0]), chunksize=1)
    finally:
        _SLAB, _PARAMS = None, None
    return shared


def _done_dir(job):
    return os.path.join(job["output"], ".hifiem_done")


def process_slab(job, k):
    marker = os.path.join(_done_dir(job), f"slab_{k:05d}.json")
    if os.path.exists(marker):
        return {"slab": k, "status": "skipped"}
    t0 = time.time()
    z0, z1 = job["slabs"][k]
    slab = np.asarray(open_level(job["input"], 0)[z0:z1].read().result())
    status = "empty"
    if slab.any():
        slab = destripe_slab(slab, job["params"], job["procs"])
        open_level(job["output"], 0, write=True)[z0:z1].write(slab).result()
        status = "done"
    r = {"slab": k, "z0": z0, "z1": z1, "status": status, "seconds": round(time.time() - t0, 1)}
    with open(marker, "w") as f:
        json.dump(r, f)
    return r


def downsample_task(job, level, z0, z1, y0, y1):
    prev, cur = open_level(job["output"], level - 1), open_level(job["output"], level, write=True)
    fz, fy, fx = job["factors"][level]
    Zc, Yc, Xc = (int(s) for s in cur.shape)
    a = np.asarray(prev[z0 * fz:min(int(prev.shape[0]), z1 * fz), y0 * fy:min(int(prev.shape[1]), y1 * fy)].read().result())
    out = downsample_block(a, (fz, fy, fx))[:z1 - z0, :y1 - y0, :Xc]
    cur[z0:z0 + out.shape[0], y0:y0 + out.shape[1], :out.shape[2]].write(out).result()
    return {"level": level, "z0": z0, "y0": y0, "status": "done"}


def level_factors(attrs, k):
    ds = attrs["multiscales"][0]["datasets"]
    sc = [next(t["scale"] for t in d["coordinateTransformations"] if t["type"] == "scale") for d in ds[k - 1:k + 1]]
    return [int(round(b / a)) for a, b in zip(*sc)]


def run(client, input_root, output_root, run_dir, params=None, procs=8, z_range=None, resume=False):
    t0 = time.time()
    params = DEBAND if params is None else params
    input_root, output_root = os.path.realpath(input_root), os.path.realpath(output_root)
    if output_root == input_root or output_root.startswith(input_root + os.sep):
        raise SystemExit(f"output {output_root} is the input or inside it; refusing to write there")
    if os.path.exists(output_root) and not resume:
        raise SystemExit(f"{output_root} exists; pass --resume to finish it")
    with open(os.path.join(input_root, ".zattrs")) as f:
        in_attrs = json.load(f)
    lv = levels(input_root)
    z0a = zarray(input_root, 0)
    depth = z0a["chunks"][0]
    if z_range and (z_range[0] % depth or z_range[1] % depth or z_range[0] >= z_range[1]):
        raise SystemExit(f"--z-range {z_range} must be an increasing pair of multiples of the chunk depth {depth}")
    done_dir = os.path.join(output_root, ".hifiem_done")
    settings = {"input": input_root, "params": params}   # the z range is not a setting: a full run resumes a test range
    if os.path.exists(output_root):
        _check_resume(done_dir, settings)
    else:
        _start_job(done_dir, settings)
    os.makedirs(run_dir, exist_ok=True)
    for k in lv:
        create_level(input_root, output_root, k)
    with open(os.path.join(output_root, ".zgroup"), "w") as f:
        json.dump({"zarr_format": 2}, f)
    slabs = slab_ranges(z0a["shape"][0], depth)
    todo = [k for k, (a, b) in enumerate(slabs) if not z_range or (a >= z_range[0] and b <= z_range[1])]
    job = {"input": input_root, "output": output_root, "params": params, "slabs": slabs, "procs": procs,
           "factors": {k: level_factors(in_attrs, k) for k in lv[1:]}}
    slab_results = _gather(client, {client.submit(process_slab, job, k, pure=False, retries=2): {"slab": k}
                                    for k in todo})
    slab_results.sort(key=lambda r: r.get("slab", -1))
    problems = [r for r in slab_results if r["status"] not in ("done", "skipped", "empty")]
    level_results = []
    za, zb = z_range or (0, z0a["shape"][0])
    tag = "" if not z_range else f"_z{za}-{zb}"
    for level in lv[1:] if not problems else []:
        fz = job["factors"][level][0]
        za, zb = za // fz, -(-zb // fz)           # this level's z range (floor, ceil)
        marker = os.path.join(done_dir, f"s{level}{tag}.json")
        if os.path.exists(marker):
            level_results.append({"level": level, "status": "skipped"})
            continue
        a = zarray(output_root, level)
        (Zc, Yc, _), (bz, by, _) = a["shape"], a["chunks"]
        zb = min(zb, Zc)
        strip = by * max(1, STRIP // by)
        futs = {client.submit(downsample_task, job, level, z, min(zb, (z // bz + 1) * bz), y0, min(Yc, y0 + strip),
                              pure=False, retries=2): {"level": level, "z0": z, "y0": y0}
                for z in [za] + list(range((za // bz + 1) * bz, zb, bz)) for y0 in range(0, Yc, strip)}
        res = _gather(client, futs)
        bad = [r for r in res if r["status"] != "done"]
        if bad:
            problems += bad
            break
        with open(marker, "w") as f:
            json.dump({"level": level, "tasks": len(res)}, f)
        level_results.append({"level": level, "status": "done", "tasks": len(res)})
    complete = not problems
    if complete:
        attrs = dict(in_attrs)
        attrs["hifiem"] = {"step": "destripe", "input": input_root, "params": params, "z_range": z_range,
                           "version": VERSION, "created": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(os.path.join(output_root, ".zattrs"), "w") as f:
            json.dump(attrs, f, indent=1)
    report = {"input": input_root, "output": output_root, "z_range": z_range, "complete": complete,
              "problems": problems, "slabs": slab_results, "levels": level_results, "params": params,
              "procs": procs, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def main(argv=None):
    from . import cluster
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="OME-Zarr v2 root with s0, s1, ... (z, y, x)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bill-to", required=True)
    ap.add_argument("--z-range", default=None, help="z0:z1, multiples of the chunk depth (test sub-volume)")
    ap.add_argument("--procs", type=int, default=8, help="sections destriped at once per worker (18 GB each)")
    ap.add_argument("--ncpus", type=int, default=12, help="slots per Dask worker (15 GB each)")
    ap.add_argument("--max-workers", type=int, default=100)
    ap.add_argument("--walltime", default="11:59")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local", action="store_true", help="local Dask cluster (tests only)")
    a = ap.parse_args(argv)
    z_range = [int(v) for v in a.z_range.split(":")] if a.z_range else None
    os.environ["DASK_DISTRIBUTED__WORKER__DAEMON"] = "False"   # LSF passes it to the workers: they may fork
    ctx = cluster.local_client() if a.local else cluster.lsf_client(a.bill_to, a.max_workers, a.walltime, a.ncpus)
    with ctx as client:
        rep = run(client, a.input, a.output, a.run_dir, procs=a.procs, z_range=z_range, resume=a.resume)
    print(json.dumps({k: rep[k] for k in ("output", "complete", "seconds")}), flush=True)
    if not rep["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    # run from the named module: Dask pickles __main__ functions by value, and the workers then cannot import fltemd
    from hifiem_render.zarrjob import main as _main
    _main()
