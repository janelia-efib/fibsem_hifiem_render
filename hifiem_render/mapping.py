"""One intensity mapping per volume: pooled p5/p95 of sampled N5 blocks -> the Microwasp reference."""
import datetime
import json
import os
import numpy as np

from . import n5io
from .hifiem import MICROWASP_P5, MICROWASP_P95


def dataset_tag(dataset):
    return dataset.strip("/").replace("/", "__")


def hifiem_dir(align_dir):
    return os.path.join(align_dir, "hifiem")


def mapping_path(align_dir, dataset):
    return os.path.join(hifiem_dir(align_dir), f"mapping_{dataset_tag(dataset)}.json")


def _zeros_in_data(block_xyz):
    """8-bit: zeros not connected to the block's x-y border in their section are data (same rule as valid_mask)."""
    from .contrast import valid_mask
    return sum(int(((p == 0) & valid_mask(p)).sum()) for p in np.moveaxis(block_xyz, 2, 0))


def sample_histogram(ds, block, n_slabs=20, block_step=4):
    """Histogram of every block_step-th block in x and y, in n_slabs z-slabs spread evenly.
    Fill is dropped from bin 0: all zeros at 16 bit; at 8 bit the zeros connected to the block border (data zeros
    touching a block edge are counted as fill, a small undercount)."""
    X, Y, Z = (int(s) for s in ds.shape)
    bx, by, bz = (int(b) for b in block)
    eight = n5io.np_dtype(ds) == np.uint8
    nbins = 256 if eight else 65536
    n_total = -(-Z // bz)
    slabs = sorted({int(round(v)) for v in np.linspace(0, n_total - 1, min(n_slabs, n_total))})
    hist = np.zeros(nbins, np.int64)
    data_zeros = 0
    for k in slabs:
        z0, z1 = k * bz, min(Z, (k + 1) * bz)
        reads = [ds[x0:min(X, x0 + bx), y0:min(Y, y0 + by), z0:z1].read()
                 for x0 in range(0, X, bx * block_step) for y0 in range(0, Y, by * block_step)]
        for r in reads:
            a = r.result()
            hist += np.bincount(a.ravel(), minlength=nbins)[:nbins]
            if eight:
                data_zeros += _zeros_in_data(a)
    hist[0] = data_zeros
    return hist, {"slabs": slabs, "block_step": block_step, "block": [bx, by, bz], "n_values": int(hist.sum())}


def histogram_percentiles(hist, pcts):
    c = np.cumsum(hist)
    return [float(np.searchsorted(c, p / 100.0 * c[-1], side="left")) for p in pcts]


def compute_mapping(hist, ref=(MICROWASP_P5, MICROWASP_P95)):
    if hist.sum() == 0:
        raise ValueError("no valid (non-zero) voxels in the sample")
    lo, hi = histogram_percentiles(hist, (5, 95))
    if hi <= lo:
        raise ValueError(f"sample p5 and p95 are equal ({lo}); cannot build an intensity mapping")
    gain = (ref[1] - ref[0]) / (hi - lo)
    dlo, dhi = histogram_percentiles(hist, (0.01, 99.99))
    return {"gain": gain, "offset": ref[0] - gain * lo, "p5": lo, "p95": hi, "display": [dlo, dhi],
            "reference": list(ref)}


def load_or_compute(align_dir, n5_root, dataset):
    path = mapping_path(align_dir, dataset)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    ds = n5io.open_level(n5_root, dataset, 0)
    block = n5io.read_attrs(n5_root, f"{dataset.strip('/')}/s0")["blockSize"]
    hist, info = sample_histogram(ds, block)
    if hist.sum() == 0:
        raise ValueError(f"no valid (non-zero) voxels in the sample of {dataset}")
    m = compute_mapping(hist)
    m.update(dataset=dataset, n5_root=n5_root, dtype=str(n5io.np_dtype(ds)), sample=info,
             created=datetime.datetime.now().isoformat(timespec="seconds"))
    os.makedirs(hifiem_dir(align_dir), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(m, f, indent=1)
    os.replace(path + ".tmp", path)
    return m
