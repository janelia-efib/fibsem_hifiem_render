import json
import os
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter


def _write_volume(root, dataset, data_xyz, block, scales, extra_root_attrs):
    import tensorstore as ts
    os.makedirs(os.path.join(root, dataset), exist_ok=True)
    with open(os.path.join(root, "attributes.json"), "w") as f:
        json.dump({"n5": "2.5.1"}, f)
    level = data_xyz
    for k, _ in enumerate(scales):
        if k:
            fx, fy, fz = (int(scales[k][i] // scales[k - 1][i]) for i in range(3))
            level = level[::fx, ::fy, ::fz]
        spec = {"driver": "n5", "kvstore": {"driver": "file", "path": root}, "path": f"{dataset}/s{k}",
                "metadata": {"dimensions": list(level.shape), "blockSize": list(block),
                             "dataType": str(level.dtype), "compression": {"type": "gzip"}}}
        ds = ts.open(spec, create=True).result()
        ds.write(level).result()
        p = os.path.join(root, dataset, f"s{k}", "attributes.json")
        with open(p) as f:
            a = json.load(f)
        a["transform"] = {"axes": ["x", "y", "z"], "scale": [6.0 * f for f in scales[k]]}
        with open(p, "w") as f:
            json.dump(a, f)
    attrs = {"scales": scales, "axes": ["x", "y", "z"], "units": ["nm"] * 3, "translate": [-10, -20, 5],
             "pixelResolution": {"dimensions": [6.0, 6.0, 6.0], "unit": "nm"}, **extra_root_attrs}
    with open(os.path.join(root, dataset, "attributes.json"), "w") as f:
        json.dump(attrs, f)


@pytest.fixture
def n5_volume(tmp_path):
    rng = np.random.default_rng(3)
    X, Y, Z = 300, 200, 130
    data = 34000 + gaussian_filter(rng.normal(0, 800, (X, Y, Z)), 6) * 6 + rng.normal(0, 150, (X, Y, Z))
    data = np.clip(data, 1, 65535).astype(np.uint16)
    data[:20, :, :] = 0      # fill at the left edge (outside the tile footprint)
    data[:, 180:, :] = 0     # fill at the bottom edge
    root, dataset = str(tmp_path / "v.n5"), "render/p/stack___1"
    _write_volume(root, dataset, data, (64, 64, 64), [[1, 1, 1], [2, 2, 2]], {"renderExport": {"stack": "stack"}})
    align = tmp_path / "align"
    align.mkdir()
    return {"root": root, "dataset": dataset, "shape_xyz": (X, Y, Z), "align_dir": str(align), "data": data}


@pytest.fixture
def n5_volume_8bit(tmp_path):
    """8-bit volume, pyramid [2,2,1]: fill at the edges plus interior zero pixels that are data."""
    rng = np.random.default_rng(5)
    X, Y, Z = 200, 160, 70
    data = 120 + gaussian_filter(rng.normal(0, 30, (X, Y, Z)), 4) * 4 + rng.normal(0, 8, (X, Y, Z))
    data = np.clip(data, 1, 255).astype(np.uint8)
    data[:16, :, :] = 0      # fill (left edge)
    data[:, 140:, :] = 0     # fill (bottom edge)
    data[90:93, 60:63, :] = 0  # interior zeros: data
    root, dataset = str(tmp_path / "v8.n5"), "render/p/stack8___1"
    _write_volume(root, dataset, data, (64, 64, 32), [[1, 1, 1], [2, 2, 1], [4, 4, 1]], {})
    align = tmp_path / "align8"
    align.mkdir()
    return {"root": root, "dataset": dataset, "shape_xyz": (X, Y, Z), "align_dir": str(align), "data": data}


STACKS = ("v1_acquire_align_16bit", "v1_acquire_align_destreak")   # the stacks the fake render-ws knows


@pytest.fixture
def stage(tmp_path):
    """A stand-in align dir plus fake curl, bjobs and bsub for the stage scripts' DRY_RUN tests.
    No render-ws and no LSF: curl knows only STACKS."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    known = "|".join(f"*/stack/{s}" for s in STACKS)
    curl = f'#!/bin/bash\nfor a in "$@"; do case "$a" in {known}) exit 0 ;; esac; done\nexit 22\n'
    (bin_dir / "curl").write_text(curl)
    (bin_dir / "bjobs").write_text("#!/bin/bash\n")                 # no jobs
    (bin_dir / "bsub").write_text("#!/bin/bash\nexit 99\n")          # DRY_RUN never submits
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    align = tmp_path / "stage_align"
    align.mkdir()
    (align / "00_config.sh").write_text(
        f"BILL_TO=fibsem\nSERVICE_HOST=h:1\nRENDER_OWNER=o\nRENDER_PROJECT=p\nRENDER_NRS_ROOT={tmp_path}/nrs\n")
    env = dict(os.environ, DRY_RUN="1", HIFIEM_RENDER_PY="/env/bin/python3", PATH=f"{bin_dir}:{os.environ['PATH']}")
    return {"dir": str(align), "env": env, "bin": bin_dir}
