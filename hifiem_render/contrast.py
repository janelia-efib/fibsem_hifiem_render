"""Per-section hifiem contrast: valid mask -> volume mapping -> denoise -> LCE/GCA."""
import copy
import datetime
import json
import os
import shutil
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .hifiem import (denoise_v_2_10, adjust_histogram_v_3_02, DENOISE, CONTRAST, TUNED_C, TUNED_C_REF_MAPPING)
from .mapping import hifiem_dir, dataset_tag

CONTRAST_KEYS = ("mean", "hp_sigma", "ratio", "sigma", "offset", "smoothing")
DENOISE_KEYS = ("denoise_offset_fine", "denoise_offset_next")
DENOISE_DEFAULTS = {k: DENOISE["sigmoid_params"][i]["offset"] for i, k in enumerate(DENOISE_KEYS)}


def denoise_kwargs(params):
    """DENOISE with the two band offsets taken from params; a missing key keeps the paper value."""
    kw = copy.deepcopy(DENOISE)
    for i, k in enumerate(DENOISE_KEYS):
        kw["sigmoid_params"][i]["offset"] = params.get(k, DENOISE_DEFAULTS[k])
    return kw


def valid_mask(section):
    """16-bit: value > 0 (data never reaches 0). 8-bit: zeros connected to the border are fill, other zeros are data."""
    if section.dtype != np.uint8:
        return section > 0
    lab, _ = ndimage.label(section == 0)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return ~np.isin(lab, border[border > 0])


@dataclass
class Prepared:
    x: np.ndarray | None      # mapped (and denoised) float32, cropped to the valid bounding box
    mask: np.ndarray | None   # valid mask inside the bounding box
    sl: tuple | None          # bounding box slice into the section
    valid: np.ndarray         # valid mask of the whole section


def prepare(section, mapping, denoise=True, params=None):
    valid = valid_mask(section)
    if not valid.any():
        return Prepared(None, None, None, valid)
    ys = np.nonzero(valid.any(axis=1))[0]
    xs = np.nonzero(valid.any(axis=0))[0]
    sl = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    m = valid[sl]
    x = (mapping["gain"] * section[sl].astype(np.float64) + mapping["offset"]).astype(np.float32)
    if not m.all():
        x[~m] = np.median(x[m])  # neutral value so fill does not ring into denoise
    if denoise:
        x = denoise_v_2_10(x, **denoise_kwargs(params or {})).astype(np.float32)
    return Prepared(x, m, sl, valid)


def finish(prep, params, bits=8):
    dtype, top = (np.uint8, 255) if bits == 8 else (np.uint16, 65535)
    out = np.zeros(prep.valid.shape, dtype)
    if prep.x is None:
        return out
    kw = dict(CONTRAST)
    kw.update({k: params[k] for k in CONTRAST_KEYS if k in params})
    kw["smoothing"] = int(kw["smoothing"])
    kw.update(drange=top, dtype=dtype, bwmask=None if prep.mask.all() else prep.mask)
    y = adjust_histogram_v_3_02(prep.x.copy(), **kw)  # copy: it overwrites x[~bwmask]
    y = np.clip(y, 1, top).astype(dtype)  # valid pixels never 0, so 0 always means fill
    y[~prep.mask] = 0
    out[prep.sl] = y
    return out


def contrast_section(section, mapping, params, bits=8, denoise=True):
    return finish(prepare(section, mapping, denoise, params), params, bits)


def to_input_units(params, mapping):
    return {"mean": (params["mean"] - mapping["offset"]) / mapping["gain"], "hp_sigma": params["hp_sigma"] / mapping["gain"]}


def from_input_units(mean_in, width_in, mapping):
    return {"mean": mapping["gain"] * mean_in + mapping["offset"], "hp_sigma": mapping["gain"] * width_in}


def default_params(mapping, dtype):
    """Tuned C. 16-bit input: carried over through its 16-bit-domain equivalents. 8-bit: mapped values as is."""
    p = {k: CONTRAST[k] for k in CONTRAST_KEYS}
    p.update(DENOISE_DEFAULTS)
    if dtype == "uint16":
        ref = to_input_units(TUNED_C, TUNED_C_REF_MAPPING)
        p.update(from_input_units(ref["mean"], ref["hp_sigma"], mapping))
    else:
        p.update(TUNED_C)
    p["input_units"] = to_input_units(p, mapping)
    return p


def params_path(align_dir, dataset):
    return os.path.join(hifiem_dir(align_dir), f"params_{dataset_tag(dataset)}.json")


def save_params(align_dir, dataset, params):
    path = params_path(align_dir, dataset)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(params, f, indent=1)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copyfile(path, path[:-len(".json")] + f".{stamp}.json")
    return path


def load_params(path):
    with open(path) as f:
        return json.load(f)
