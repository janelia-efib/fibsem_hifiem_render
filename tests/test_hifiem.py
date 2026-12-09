import numpy as np
from hifiem_render import hifiem


def test_upstream_functions_import():
    assert callable(hifiem.deband_v_3_00)
    assert callable(hifiem.denoise_v_2_10)
    assert callable(hifiem.adjust_histogram_v_3_02)


def test_defaults_match_issue211():
    assert hifiem.DEBAND["scales"] == 6 and hifiem.DEBAND["direction"] == "vertical"
    assert len(hifiem.DEBAND["destripe"]) == 6
    assert hifiem.DENOISE["wsize"] == 7
    assert hifiem.CONTRAST["smoothing"] == 501 and hifiem.CONTRAST["mean"] == 28000
    assert "drange" not in hifiem.CONTRAST and "dtype" not in hifiem.CONTRAST and "bwmask" not in hifiem.CONTRAST
    assert hifiem.TUNED_C == {"mean": 27500.0, "hp_sigma": 3000.0}
    assert abs(hifiem.TUNED_C_REF_MAPPING["gain"] - 2.9753955321740446) < 1e-12
