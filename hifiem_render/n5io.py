"""N5 through tensorstore. TensorStore index order is (x, y, z); regions are returned as numpy (z, y, x)."""
import json
import os
import numpy as np
import tensorstore as ts


def _spec(n5_root, path):
    return {"driver": "n5", "kvstore": {"driver": "file", "path": n5_root}, "path": path.strip("/")}


def open_level(n5_root, dataset, level=0, write=False):
    return ts.open(_spec(n5_root, f"{dataset.strip('/')}/s{level}"), read=True, write=write).result()


def create_level(n5_root, dataset, level, dims, block, dtype):
    spec = dict(_spec(n5_root, f"{dataset.strip('/')}/s{level}"),
                metadata={"dimensions": [int(d) for d in dims], "blockSize": [int(b) for b in block],
                          "dataType": dtype, "compression": {"type": "gzip"}})
    return ts.open(spec, create=True, open=True, read=True, write=True).result()


def level_exists(n5_root, dataset, level):
    return os.path.exists(os.path.join(n5_root, dataset.strip("/"), f"s{level}", "attributes.json"))


def read_attrs(n5_root, path):
    with open(os.path.join(n5_root, path.strip("/"), "attributes.json")) as f:
        return json.load(f)


def write_attrs(n5_root, path, attrs):
    d = os.path.join(n5_root, path.strip("/"))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "attributes.json"), "w") as f:
        json.dump(attrs, f, indent=1)


def read_region(ds, x0, x1, y0, y1, z0, z1):
    return np.ascontiguousarray(ds[x0:x1, y0:y1, z0:z1].read().result().transpose(2, 1, 0))


def write_region(ds, x0, y0, z0, arr_zyx):
    nz, ny, nx = arr_zyx.shape
    ds[x0:x0 + nx, y0:y0 + ny, z0:z0 + nz].write(arr_zyx.transpose(2, 1, 0)).result()


def np_dtype(ds):
    return np.dtype(ds.dtype.numpy_dtype)
