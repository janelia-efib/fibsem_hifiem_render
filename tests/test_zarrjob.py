import json
import os

import numpy as np
import pytest
import tensorstore as ts

from hifiem_render import zarrjob
from hifiem_render.cluster import local_client
from hifiem_render.destripe import stripe_score
from hifiem_render.n5job import downsample_block

Z, Y, X, CH = 40, 256, 512, [16, 64, 64]


def _ome(n):
    return {"multiscales": [{"version": "0.4", "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
                             "datasets": [{"path": f"s{k}", "coordinateTransformations": [
                                 {"type": "scale", "scale": [8.0 * 2 ** k] * 3},
                                 {"type": "translation", "translation": [0.0] * 3}]} for k in range(n)]}]}


@pytest.fixture
def zarr_volume(tmp_path):
    """uint8 z, y, x with column stripes, zero fill on the left and at the top, and two empty first sections."""
    rng = np.random.default_rng(7)
    data = 120 + rng.normal(0, 8, (Z, Y, X)) + rng.normal(0, 6, X)[None, None, :]
    data = np.clip(np.rint(data), 1, 255).astype(np.uint8)
    data[:, :, :40] = 0
    data[:, :30, :] = 0
    data[:2] = 0
    root = str(tmp_path / "in.zarr")
    level = data
    for k in range(2):
        if k:
            level = downsample_block(level, (2, 2, 2))
        meta = {"zarr_format": 2, "shape": list(level.shape), "chunks": CH, "dtype": "|u1", "fill_value": 0,
                "order": "C", "filters": None, "compressor": {"id": "zstd", "level": 3}, "dimension_separator": "/"}
        ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": f"{root}/s{k}"}, "metadata": meta},
                create=True).result().write(level).result()
    with open(f"{root}/.zattrs", "w") as f:
        json.dump(_ome(2), f)
    with open(f"{root}/.zgroup", "w") as f:
        json.dump({"zarr_format": 2}, f)
    return root, data


def read(root, k):
    return np.asarray(zarrjob.open_level(root, k)[...].read().result())


def test_destripe_section_keeps_fill_and_removes_stripes(zarr_volume):
    _, data = zarr_volume
    sec = data[5]
    out = zarrjob.destripe_section(sec, zarrjob.DEBAND)
    assert out.dtype == np.uint8
    assert ((out == 0) == (sec == 0)).all()
    t = (slice(30, None), slice(40, None))
    assert stripe_score(out[t]) < 0.5 * stripe_score(sec[t])
    empty = np.zeros_like(sec)
    assert zarrjob.destripe_section(empty, zarrjob.DEBAND) is empty
    slab = zarrjob.destripe_slab(data[1:4].copy(), zarrjob.DEBAND, 2)    # forked processes, shared memory
    assert (slab[0] == 0).all()                                            # data[1] is an empty section
    for i in (1, 2):
        assert (slab[i] == zarrjob.destripe_section(data[1 + i], zarrjob.DEBAND)).all()


def run(root, tmp_path, **kw):
    with local_client(2) as client:
        return zarrjob.run(client, root, str(tmp_path / "out.zarr"), str(tmp_path / "run"), procs=2, **kw)


def test_run_layout_pyramid_and_resume(zarr_volume, tmp_path):
    root, data = zarr_volume
    rep = run(root, tmp_path)
    out = str(tmp_path / "out.zarr")
    assert rep["complete"] and [r["status"] for r in rep["slabs"]] == ["done"] * 3
    s0 = read(out, 0)
    assert ((s0 == 0) == (data == 0)).all() and not (s0 == data).all()
    for k in range(2):
        a, b = zarrjob.zarray(root, k), zarrjob.zarray(out, k)
        for key in ("shape", "chunks", "dtype", "compressor", "fill_value", "dimension_separator"):
            assert a[key] == b[key], key
    assert (read(out, 1) == downsample_block(s0, (2, 2, 2))).all()
    attrs = json.load(open(f"{out}/.zattrs"))
    assert attrs["multiscales"] == _ome(2)["multiscales"] and attrs["hifiem"]["step"] == "destripe"
    with pytest.raises(SystemExit, match="exists"):
        run(root, tmp_path)
    rep2 = run(root, tmp_path, resume=True)
    assert [r["status"] for r in rep2["slabs"]] == ["skipped"] * 3
    with pytest.raises(SystemExit, match="params"):
        run(root, tmp_path, resume=True, params=dict(zarrjob.DEBAND, scales=5))


def test_z_range_then_full_run_resumes(zarr_volume, tmp_path):
    root, data = zarr_volume
    rep = run(root, tmp_path, z_range=[16, 32])
    out = str(tmp_path / "out.zarr")
    assert rep["complete"] and [r["slab"] for r in rep["slabs"]] == [1]
    s0 = read(out, 0)
    assert (s0[:16] == 0).all() and (s0[32:] == 0).all() and ((s0[16:32] == 0) == (data[16:32] == 0)).all()
    assert not os.path.exists(f"{out}/s0/0")                        # slab 0 never written
    assert (read(out, 1)[8:16] == downsample_block(s0[16:32], (2, 2, 2))).all()
    rep2 = run(root, tmp_path, resume=True)
    assert [r["status"] for r in rep2["slabs"]] == ["done", "skipped", "done"]
    assert ((read(out, 0) == 0) == (data == 0)).all()


def test_refuses_input_and_bad_range(zarr_volume, tmp_path):
    root, _ = zarr_volume
    with local_client(1) as client:
        with pytest.raises(SystemExit, match="input"):
            zarrjob.run(client, root, root, str(tmp_path / "run"))
        with pytest.raises(SystemExit, match="input"):
            zarrjob.run(client, root, root + "/sub.zarr", str(tmp_path / "run"))
        with pytest.raises(SystemExit, match="chunk depth"):
            zarrjob.run(client, root, str(tmp_path / "o.zarr"), str(tmp_path / "run"), z_range=[10, 32])
    assert not os.path.exists(tmp_path / "o.zarr")
