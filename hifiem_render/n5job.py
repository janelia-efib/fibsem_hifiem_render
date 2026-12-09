"""Step 57: hifiem contrast on an exported N5 -> <input>_hifiem, in z-slabs aligned to the block depth, plus pyramid."""
import argparse
import datetime
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from . import n5io
from .contrast import contrast_section, default_params, params_path, save_params, load_params
from .version import VERSION

STRIP = 1024  # y rows per pyramid task (multiple of the 128 block size)
SECTION_THREADS = 4  # sections contrasted at once per slab task, one per worker core (cluster ncpus=4)
DEFAULT_BITS, DEFAULT_DENOISE = 8, True


def slab_ranges(nz, depth):
    return [(z0, min(nz, z0 + depth)) for z0 in range(0, nz, depth)]


def level_factors(scales, level):
    return [int(scales[level][i] // scales[level - 1][i]) for i in range(3)]


def downsample_block(a, f_zyx):
    fz, fy, fx = f_zyx
    pad = [(0, (-a.shape[0]) % fz), (0, (-a.shape[1]) % fy), (0, (-a.shape[2]) % fx)]
    a = np.pad(a, pad)
    v = a.reshape(a.shape[0] // fz, fz, a.shape[1] // fy, fy, a.shape[2] // fx, fx)
    s = v.sum(axis=(1, 3, 5), dtype=np.float64)
    n = (v > 0).sum(axis=(1, 3, 5))
    out = np.zeros(s.shape, a.dtype)
    ok = n > 0
    out[ok] = np.maximum(np.rint(s[ok] / n[ok]), 1)
    return out


def _done_dir(job):
    return os.path.join(job["n5_root"], job["output"].strip("/"), ".hifiem_done")


def process_slab(job, k):
    marker = os.path.join(_done_dir(job), f"slab_{k:05d}.json")
    if os.path.exists(marker):
        return {"slab": k, "status": "skipped"}
    t0 = time.time()
    z0, z1 = job["slabs"][k]
    src = n5io.open_level(job["n5_root"], job["input"], 0)
    dst = n5io.open_level(job["n5_root"], job["output"], 0, write=True)
    X, Y, _ = (int(s) for s in src.shape)
    slab = n5io.read_region(src, 0, X, 0, Y, z0, z1)
    out = np.empty(slab.shape, np.uint8 if job["bits"] == 8 else np.uint16)
    # one section per thread, one core each: keep BLAS/OpenMP (ClusterWrap exports 2*ncpus) and OpenCV single-threaded
    import cv2
    cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with threadpool_limits(1), ThreadPoolExecutor(job["threads"]) as ex:  # hifiem work runs outside the GIL
            for i, y in enumerate(ex.map(lambda s: contrast_section(s, job["mapping"], job["params"], job["bits"],
                                                                    job["denoise"]), slab)):
                out[i] = y
    finally:
        cv2.setNumThreads(cv_threads)
    n5io.write_region(dst, 0, 0, z0, out)
    r = {"slab": k, "z0": z0, "z1": z1, "status": "done", "seconds": round(time.time() - t0, 1)}
    with open(marker, "w") as f:
        json.dump(r, f)
    return r


def downsample_task(job, level, z0, z1, y0, y1):
    prev = n5io.open_level(job["n5_root"], job["output"], level - 1)
    cur = n5io.open_level(job["n5_root"], job["output"], level, write=True)
    fx, fy, fz = job["factors"][level]
    Xp, Yp, Zp = (int(s) for s in prev.shape)
    Xc = int(cur.shape[0])
    a = n5io.read_region(prev, 0, Xp, y0 * fy, min(Yp, y1 * fy), z0 * fz, min(Zp, z1 * fz))
    out = downsample_block(a, (fz, fy, fx))[:z1 - z0, :y1 - y0, :Xc]
    n5io.write_region(cur, 0, y0, z0, out)
    return {"level": level, "z0": z0, "y0": y0, "status": "done"}


def _gather(client, futs):
    """futs: {future: dict of item fields}; error results get the item fields so the report names the failure."""
    from .cluster import gather_all
    out = []
    for item, r in gather_all(client, futs):
        if r.get("status") == "error":
            r = {**item, **r}
        out.append(r)
    return out


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True))


def _check_resume(done_dir, settings):
    """Resume only a hifiem output (it has job.json) whose recorded settings match."""
    path = os.path.join(done_dir, "job.json")
    if not os.path.exists(path):
        raise SystemExit(f"{os.path.dirname(done_dir)} is not a hifiem output (no .hifiem_done/job.json); not resuming into it")
    with open(path) as f:
        old = json.load(f)
    diff = [k for k in settings if _norm(settings[k]) != old.get(k)]
    if diff:
        raise SystemExit(f"resume settings differ from the original run: {', '.join(diff)}")


def _start_job(done_dir, settings):
    os.makedirs(done_dir)
    with open(os.path.join(done_dir, "job.json"), "w") as f:
        json.dump(_norm(settings), f)


def run(client, n5_root, input_ds, output_ds, params, bits, denoise, align_dir, run_dir, resume=False):
    from .mapping import load_or_compute
    t0 = time.time()
    if output_ds.strip("/") == input_ds.strip("/"):
        raise SystemExit(f"output {output_ds} is the input; refusing to write into it")
    out_dir = os.path.join(n5_root, output_ds.strip("/"))
    if os.path.exists(out_dir) and not resume:
        raise SystemExit(f"{out_dir} exists; pass --resume to finish it")
    os.makedirs(run_dir, exist_ok=True)
    mapping = load_or_compute(align_dir, n5_root, input_ds)
    in_attrs = n5io.read_attrs(n5_root, input_ds)
    scales = in_attrs.get("scales", [[1, 1, 1]])
    levels = [k for k in range(len(scales)) if n5io.level_exists(n5_root, input_ds, k)]
    dtype = "uint8" if bits == 8 else "uint16"
    done_dir = os.path.join(out_dir, ".hifiem_done")
    settings = {"input": input_ds, "params": params, "bits": bits, "denoise": denoise, "mapping": mapping}
    if os.path.exists(out_dir):        # resume (checked above): before touching any array
        _check_resume(done_dir, settings)
    else:
        _start_job(done_dir, settings)
    for k in levels:
        a = n5io.read_attrs(n5_root, f"{input_ds.strip('/')}/s{k}")
        n5io.create_level(n5_root, output_ds, k, a["dimensions"], a["blockSize"], dtype)
    s0 = n5io.read_attrs(n5_root, f"{input_ds.strip('/')}/s0")
    job = {"n5_root": n5_root, "input": input_ds, "output": output_ds, "mapping": mapping, "params": params,
           "bits": bits, "denoise": denoise, "slabs": slab_ranges(s0["dimensions"][2], s0["blockSize"][2]),
           "factors": {k: level_factors(scales, k) for k in levels[1:]}, "threads": SECTION_THREADS}
    slab_results = _gather(client, {client.submit(process_slab, job, k, pure=False, retries=2): {"slab": k}
                                    for k in range(len(job["slabs"]))})
    slab_results.sort(key=lambda r: r.get("slab", -1))
    problems = [r for r in slab_results if r["status"] not in ("done", "skipped")]
    level_results = []
    if not problems:
        for level in levels[1:]:
            marker = os.path.join(out_dir, ".hifiem_done", f"s{level}.json")
            if os.path.exists(marker):
                level_results.append({"level": level, "status": "skipped"})
                continue
            a = n5io.read_attrs(n5_root, f"{input_ds.strip('/')}/s{level}")
            (_, Yc, Zc), (_, by, bz) = a["dimensions"], a["blockSize"]
            strip = by * max(1, STRIP // by)
            futs = {client.submit(downsample_task, job, level, z0, min(Zc, z0 + bz), y0, min(Yc, y0 + strip),
                                  pure=False, retries=2): {"level": level, "z0": z0, "y0": y0}
                    for z0 in range(0, Zc, bz) for y0 in range(0, Yc, strip)}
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
        for k in levels:
            src_a = n5io.read_attrs(n5_root, f"{input_ds.strip('/')}/s{k}")
            dst_a = n5io.read_attrs(n5_root, f"{output_ds.strip('/')}/s{k}")
            merged = dict(src_a)
            merged.update({key: dst_a[key] for key in ("dimensions", "blockSize", "dataType", "compression")})
            n5io.write_attrs(n5_root, f"{output_ds.strip('/')}/s{k}", merged)
        root_attrs = dict(in_attrs)
        root_attrs["hifiem"] = {"input": input_ds, "mapping": mapping, "params": params, "bits": bits,
                                "denoise": denoise, "version": VERSION,
                                "created": datetime.datetime.now().isoformat(timespec="seconds")}
        n5io.write_attrs(n5_root, output_ds, root_attrs)
    report = {"input": input_ds, "output": output_ds, "complete": complete, "problems": problems,
              "slabs": slab_results, "levels": level_results, "mapping": mapping, "params": params,
              "bits": bits, "denoise": denoise, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def effective_bits_denoise(params, bits=None, denoise=None):
    """Explicit flags win, then the bits/denoise the step 58 tuner saved with the params, then 8-bit with denoise."""
    if bits is None:
        bits = int(params.get("bits", DEFAULT_BITS))
    if denoise is None:
        denoise = bool(params.get("denoise", DEFAULT_DENOISE))
    return bits, denoise


def main(argv=None):
    from .config import read_volume_config
    from .mapping import load_or_compute
    from . import cluster
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--input", required=True, help="dataset path under N5_PATH, e.g. /render/<project>/<name>")
    ap.add_argument("--output", default=None)
    ap.add_argument("--params", default=None)
    ap.add_argument("--bits", type=int, choices=[8, 16], default=None,
                    help="default: the parameter file's bits (saved by step 58), else 8")
    ap.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=None,
                    help="default: the parameter file's denoise (saved by step 58), else on")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-workers", type=int, default=100)
    ap.add_argument("--walltime", default="11:59")
    ap.add_argument("--ncpus", type=int, default=4,
                    help="slots per Dask worker (15 GB each); large sections need 12 (180 GB)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local", action="store_true", help="local Dask cluster (tests only)")
    a = ap.parse_args(argv)
    if a.params and not os.path.isfile(a.params):   # only an omitted --params falls back to the defaults
        raise SystemExit(f"ERROR: --params {a.params} not found")
    cfg = read_volume_config(a.align_dir)
    n5_root, output = cfg["N5_PATH"], a.output or f"{a.input.rstrip('/')}_hifiem"
    ppath = a.params or params_path(a.align_dir, a.input)
    if os.path.exists(ppath):
        params = load_params(ppath)
    else:
        m = load_or_compute(a.align_dir, n5_root, a.input)
        params = default_params(m, m["dtype"])
        print(f"no parameter file; using tuned C defaults, saved to {save_params(a.align_dir, a.input, params)}", flush=True)
    bits, denoise = effective_bits_denoise(params, a.bits, a.denoise)
    print(f"bits {bits}, denoise {denoise}", flush=True)
    ctx = cluster.local_client() if a.local else cluster.lsf_client(cfg["BILL_TO"], a.max_workers, a.walltime, a.ncpus)
    with ctx as client:
        rep = run(client, n5_root, a.input, output, params, bits, denoise, a.align_dir, a.run_dir, a.resume)
    print(json.dumps({k: rep[k] for k in ("output", "complete", "seconds")}), flush=True)
    if not rep["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
