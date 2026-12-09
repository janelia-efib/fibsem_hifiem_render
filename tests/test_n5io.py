import numpy as np
from hifiem_render import n5io


def test_read_region_is_zyx(n5_volume):
    ds = n5io.open_level(n5_volume["root"], n5_volume["dataset"], 0)
    assert tuple(ds.shape) == n5_volume["shape_xyz"]
    r = n5io.read_region(ds, 10, 50, 5, 25, 3, 7)
    assert r.shape == (4, 20, 40)
    assert np.array_equal(r, n5_volume["data"][10:50, 5:25, 3:7].transpose(2, 1, 0))
    assert n5io.np_dtype(ds) == np.uint16


def test_create_write_and_attrs(n5_volume):
    root = n5_volume["root"]
    ds = n5io.create_level(root, "out/x", 0, (30, 20, 10), (16, 16, 8), "uint8")
    a = np.arange(10 * 20 * 30, dtype=np.uint32).reshape(10, 20, 30).astype(np.uint8)
    n5io.write_region(ds, 0, 0, 0, a)
    back = n5io.read_region(n5io.open_level(root, "out/x", 0), 0, 30, 0, 20, 0, 10)
    assert np.array_equal(a, back)
    assert n5io.level_exists(root, "out/x", 0) and not n5io.level_exists(root, "out/x", 1)
    n5io.write_attrs(root, "out/x", {"k": 1})
    assert n5io.read_attrs(root, "out/x") == {"k": 1}
