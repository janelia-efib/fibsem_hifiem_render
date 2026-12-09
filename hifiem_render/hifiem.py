"""Upstream hifiem functions (read-only checkout) and the parameters used on recon_fibsem issue 211."""
import os
import sys
import warnings

HIFIEM_PYTHON = os.environ.get("HIFIEM_PYTHON", os.path.expanduser("~/fibsem_hifiem/python"))
if HIFIEM_PYTHON not in sys.path:
    sys.path.insert(0, HIFIEM_PYTHON)
from fltemd import deband_v_3_00, denoise_v_2_10, adjust_histogram_v_3_02  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning, message="overflow encountered in exp")
warnings.filterwarnings("ignore", category=FutureWarning)

# Paper notebook values, copied from ~/fibsem_hifiem/local/issue211_full_correction.py
DEBAND = dict(direction="vertical", scales=6, adjust_beta=True,
              details={"start": 2.1, "end": 1.5, "middle": 0.6, "mul": 20, "len": 187},
              destripe=[{"method": "predict", "bands_len": 161, "mask_len": 5, "max_angle": 4.8, "max_ratio": 0.3, "thresh_mul": 1.67},
                        {"method": "predict", "bands_len": 161, "mask_len": 9, "max_angle": 4.8, "max_ratio": 0.3},
                        {"method": "predict", "bands_len": 161, "mask_len": 13, "max_angle": 4.8, "max_ratio": 0.3},
                        {"method": "predict", "bands_len": 201, "mask_len": 19, "max_angle": 4.8, "max_ratio": 0.3},
                        {"method": "predict", "bands_len": 251, "mask_len": 43, "max_angle": 4.8, "max_ratio": 0.3},
                        {"method": "predict", "bands_len": 301, "mask_len": 75, "max_angle": 4.8, "max_ratio": 0.3}])
DENOISE = dict(sigmoid_params=[{"gain": 3.418e-6, "offset": -1.123}, {"gain": 4.114e-6, "offset": 4.394}],
               ndims=None, scales=1, wsize=7, split_hipass=True, propagate_noise=True)
# drange, dtype and bwmask are set per call
CONTRAST = dict(smoothing=501, method="image", sigma=2000.0, offset=-2000.0, ratio=2, minmax_size=5,
                clip=[-0.8, 0.8], redistribute="leftmost", hp_sigma=1250, mean=28000, save_memory=True)

# Background-corrected Microwasp section 05600, p5/p95 (issue 211 z=6000 runs)
MICROWASP_P5, MICROWASP_P95 = 25714.7, 31545.4
# Tuned C (issue 211) and the z=6000 mapping it was tuned under (run_20261116_140359 report.json)
TUNED_C = {"mean": 27500.0, "hp_sigma": 3000.0}
TUNED_C_REF_MAPPING = {"gain": 2.9753955321740446, "offset": -80487.80292120817}
