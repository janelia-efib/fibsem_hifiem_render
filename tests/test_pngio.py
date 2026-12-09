import numpy as np
from PIL import Image
from hifiem_render import pngio


def test_roundtrip_16bit_and_tag(tmp_path):
    p = str(tmp_path / "t.png")
    a = (np.arange(64 * 48, dtype=np.uint32).reshape(48, 64) * 13 % 65536).astype(np.uint16)
    Image.fromarray(a).save(p)
    assert not pngio.is_tagged(p, "0.1.0")
    b, _ = pngio.read_png(p)
    assert b.dtype == np.uint16 and np.array_equal(a, b)
    pngio.write_png_tagged(p, b, "0.1.0")
    c, text = pngio.read_png(p)
    assert np.array_equal(a, c) and text[pngio.TAG] == "0.1.0"
    assert pngio.is_tagged(p, "0.1.0") and not pngio.is_tagged(p, "0.2.0")
    assert pngio.read_tag(p) == "0.1.0"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["t.png"]  # no temp file left


def test_roundtrip_8bit(tmp_path):
    p = str(tmp_path / "t.png")
    a = (np.arange(32 * 32) % 256).astype(np.uint8).reshape(32, 32)
    pngio.write_png_tagged(p, a, "v")
    b, text = pngio.read_png(p)
    assert b.dtype == np.uint8 and np.array_equal(a, b) and text[pngio.TAG] == "v"
