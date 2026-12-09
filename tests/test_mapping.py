import json
import numpy as np
import pytest
from hifiem_render import mapping, n5io


def test_histogram_percentiles():
    hist = np.zeros(10, np.int64)
    hist[[2, 5, 8]] = [10, 80, 10]
    assert mapping.histogram_percentiles(hist, (5, 50, 95)) == [2.0, 5.0, 8.0]


def test_compute_mapping_maps_p5_p95_to_reference():
    hist = np.zeros(65536, np.int64)
    hist[30000:40001] = 1
    m = mapping.compute_mapping(hist, ref=(100.0, 200.0))
    assert abs(m["gain"] * m["p5"] + m["offset"] - 100.0) < 1e-9
    assert abs(m["gain"] * m["p95"] + m["offset"] - 200.0) < 1e-9
    assert m["display"][0] < m["p5"] < m["p95"] < m["display"][1]


def test_sample_ignores_fill_and_load_or_compute_caches(n5_volume):
    ds = n5io.open_level(n5_volume["root"], n5_volume["dataset"], 0)
    hist, info = mapping.sample_histogram(ds, (64, 64, 64), n_slabs=20, block_step=1)
    assert info["slabs"] == [0, 1, 2]
    data = n5_volume["data"]  # indexed [x, y, z]
    assert (data == 0).any()
    expected = np.zeros(65536, np.int64)
    for k in info["slabs"]:
        v = data[:, :, k * 64:(k + 1) * 64].ravel()
        expected += np.bincount(v[v != 0], minlength=65536)
    assert np.array_equal(hist, expected)
    assert info["n_values"] == expected.sum()
    m = mapping.load_or_compute(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"])
    p = mapping.mapping_path(n5_volume["align_dir"], n5_volume["dataset"])
    assert p.endswith("hifiem/mapping_render__p__stack___1.json")
    assert json.load(open(p))["gain"] == m["gain"] and m["dtype"] == "uint16"
    assert mapping.load_or_compute(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"]) == m


def test_percentiles_match_numpy_and_map_to_microwasp(n5_volume):
    ds = n5io.open_level(n5_volume["root"], n5_volume["dataset"], 0)
    hist, _ = mapping.sample_histogram(ds, (64, 64, 64), block_step=1)
    vals = n5_volume["data"][n5_volume["data"] != 0]
    ref_p = np.percentile(vals, [5, 95], method="inverted_cdf")
    got = mapping.histogram_percentiles(hist, (5, 95))
    assert np.all(np.abs(np.array(got) - ref_p) <= 1)
    m = mapping.compute_mapping(hist)
    assert abs(m["gain"] * ref_p[0] + m["offset"] - 25714.7) < 1e-6 + m["gain"]
    assert abs(m["gain"] * m["p5"] + m["offset"] - 25714.7) < 1e-6
    assert abs(m["gain"] * m["p95"] + m["offset"] - 31545.4) < 1e-6
    lm = mapping.load_or_compute(n5_volume["align_dir"], n5_volume["root"], n5_volume["dataset"])
    assert abs(lm["gain"] * lm["p5"] + lm["offset"] - 25714.7) < 1e-6
    assert abs(lm["gain"] * lm["p95"] + lm["offset"] - 31545.4) < 1e-6


def test_empty_sample_raises_value_error():
    with pytest.raises(ValueError, match="no valid"):
        mapping.compute_mapping(np.zeros(65536, np.int64))


def test_constant_sample_raises_value_error():
    hist = np.zeros(65536, np.int64)
    hist[30000] = 1000
    with pytest.raises(ValueError, match="p5 and p95 are equal"):
        mapping.compute_mapping(hist)


def test_8bit_sample_keeps_interior_zeros(n5_volume_8bit):
    """8-bit: zeros connected to the border are fill and dropped; interior zeros are data and counted."""
    v = n5_volume_8bit
    ds = n5io.open_level(v["root"], v["dataset"], 0)
    hist, info = mapping.sample_histogram(ds, (64, 64, 32), block_step=1)
    zs = sorted({z for k in info["slabs"] for z in range(k * 32, min(v["shape_xyz"][2], (k + 1) * 32))})
    assert hist[0] == 9 * len(zs)                      # the 3x3 interior patch in every sampled section
    data = v["data"][:, :, zs]
    assert np.array_equal(hist[1:], np.bincount(data[data != 0], minlength=256)[1:])
