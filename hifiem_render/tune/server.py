"""Step 58: contrast tuning web app. Runs inside an LSF job on a compute node, never on c13u01 or a login node."""
import argparse
import base64
import io
import json
import os
import socket
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

from .. import n5io
from .. import contrast as ct
from ..mapping import load_or_compute, hifiem_dir

STATIC = os.path.join(os.path.dirname(__file__), "static")


def png_b64(img8):
    buf = io.BytesIO()
    Image.fromarray(img8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def display8(a, lo, hi):
    return np.clip(np.floor(255.0 * (a.astype(np.float32) - lo) / max(hi - lo, 1e-6) + 0.5), 0, 255).astype(np.uint8)


def hist256(a, mask, lo, hi):
    counts, _ = np.histogram(a[mask], bins=256, range=(lo, hi))
    return {"counts": counts.tolist(), "lo": float(lo), "hi": float(hi)}


def denoise_offsets(req):
    """Validated denoise offsets from req["params"]: only the keys present, finite floats in [-20, 20]."""
    out = {}
    for k in ct.DENOISE_KEYS:
        if k in req.get("params", {}):
            v = float(req["params"][k])
            if not -20.0 <= v <= 20.0:  # also rejects nan
                raise ValueError(f"{k} must be a number in [-20, 20]")
            out[k] = v
    return out


class Session:
    def __init__(self, align_dir, n5_root, dataset, compare=None, margin=512, max_cache=8):
        self.align_dir, self.n5_root, self.dataset, self.compare = align_dir, n5_root, dataset, compare
        self.margin, self.max_cache = margin, max_cache
        self.src = n5io.open_level(n5_root, dataset, 0)
        self.dtype = str(n5io.np_dtype(self.src))
        self.mapping = load_or_compute(align_dir, n5_root, dataset)
        p = ct.params_path(align_dir, dataset)
        self.params = ct.load_params(p) if os.path.exists(p) else ct.default_params(self.mapping, self.dtype)
        attrs = n5io.read_attrs(n5_root, dataset)
        self.scales = attrs.get("scales", [[1, 1, 1]])
        levels = [k for k in range(len(self.scales)) if n5io.level_exists(n5_root, dataset, k)]
        X = int(self.src.shape[0])
        fits = [k for k in levels if -(-X // self.scales[k][0]) <= 2048]
        self.overview_level = fits[0] if fits else levels[-1]
        self.cmp, self.cmp_offset = None, (0, 0, 0)
        if compare:
            self.cmp = n5io.open_level(n5_root, compare, 0)
            cattrs = n5io.read_attrs(n5_root, compare)
            r_src = attrs.get("pixelResolution", {}).get("dimensions")
            r_cmp = cattrs.get("pixelResolution", {}).get("dimensions")
            if r_src is not None and r_cmp is not None and list(r_src) != list(r_cmp):
                raise ValueError("compare dataset has a different resolution")
            t_src = attrs.get("translate", [0, 0, 0])
            t_cmp = cattrs.get("translate", [0, 0, 0])
            self.cmp_offset = tuple(int(round(t_src[i] - t_cmp[i])) for i in range(3))
        self.cache, self.lock = {}, threading.Lock()

    def info(self):
        return {"dataset": self.dataset, "compare": self.compare, "shape_xyz": [int(s) for s in self.src.shape],
                "dtype": self.dtype, "mapping": self.mapping, "params": self.params,
                "params_path": ct.params_path(self.align_dir, self.dataset),
                "overview_factor": int(self.scales[self.overview_level][0]),
                "denoise_defaults": dict(ct.DENOISE_DEFAULTS),
                "contrast_defaults": {k: ct.CONTRAST[k] for k in ct.CONTRAST_KEYS}}  # paper values

    def overview(self, z):
        f = self.scales[self.overview_level]
        ds = n5io.open_level(self.n5_root, self.dataset, self.overview_level)
        zz = min(int(ds.shape[2]) - 1, z // int(f[2]))
        a = n5io.read_region(ds, 0, int(ds.shape[0]), 0, int(ds.shape[1]), zz, zz + 1)[0]
        lo, hi = self.mapping["display"] if self.dtype != "uint8" else (0, 255)
        return {"png": png_b64(display8(a, lo, hi)), "factor": int(f[0])}

    def _region(self, ds, z, x0, y0, size):
        X, Y, Z = (int(s) for s in ds.shape)
        if not (0 <= z < Z) or x0 >= X or y0 >= Y or x0 + size <= 0 or y0 + size <= 0:
            return None, None
        m = self.margin
        xa, ya = max(0, x0 - m), max(0, y0 - m)
        xb, yb = min(X, x0 + size + m), min(Y, y0 + size + m)
        a = n5io.read_region(ds, xa, xb, ya, yb, z, z + 1)[0]
        inner = np.s_[max(0, y0) - ya:min(Y, y0 + size) - ya, max(0, x0) - xa:min(X, x0 + size) - xa]
        return a, inner

    def compare_crop(self, z, x0, y0, size):
        """Raw compare pixels (y, x) for the source crop, or None when it lies outside the compare dataset."""
        dx, dy, dz = self.cmp_offset
        c, cin = self._region(self.cmp, z + dz, x0 + dx, y0 + dy, size)
        return None if c is None else c[cin]

    def _denoise_key(self, req):
        p = dict(self.params)
        p.update(denoise_offsets(req))
        return tuple(float(p.get(k, ct.DENOISE_DEFAULTS[k])) for k in ct.DENOISE_KEYS), p

    def is_cached(self, req):
        offs, _ = self._denoise_key(req)
        key = (int(req["z"]), int(req["x0"]), int(req["y0"]), int(req["size"]), bool(req.get("denoise", True))) + offs
        with self.lock:
            return key in self.cache

    def render(self, req):
        t0 = time.monotonic()
        z, x0, y0, size = (int(req[k]) for k in ("z", "x0", "y0", "size"))
        if not 0 < size <= 4096:
            raise ValueError("size must be in 1..4096")
        denoise, bits = bool(req.get("denoise", True)), int(req.get("bits", 8))
        if bits not in (8, 16):
            raise ValueError("bits must be 8 or 16")
        offs, params = self._denoise_key(req)
        params.update({k: float(v) for k, v in req.get("params", {}).items() if k in ct.CONTRAST_KEYS})
        key = (z, x0, y0, size, denoise) + offs
        with self.lock:
            cached = key in self.cache
            if not cached:
                raw, inner = self._region(self.src, z, x0, y0, size)
                if raw is None:
                    raise ValueError("crop is outside the dataset")
                self.cache[key] = (raw, inner, ct.prepare(raw, self.mapping, denoise, params))
                while len(self.cache) > self.max_cache:
                    self.cache.pop(next(iter(self.cache)))
            raw, inner, prep = self.cache[key]
            out = ct.finish(prep, params, bits)
        top = 255 if bits == 8 else 65535
        lo, hi = self.mapping["display"] if self.dtype != "uint8" else (0, 255)
        valid = prep.valid[inner]
        res8 = out[inner] if bits == 8 else (out[inner] >> 8).astype(np.uint8)
        resp = {"input": png_b64(display8(raw[inner], lo, hi)), "result": png_b64(res8),
                "hist_input": hist256(raw[inner], valid, lo, hi), "hist_result": hist256(out[inner], valid, 0, top),
                "valid_fraction": float(valid.mean()), "params": params,
                "input_units": ct.to_input_units(params, self.mapping),
                "cached": cached}
        if self.cmp is not None:
            cc = self.compare_crop(z, x0, y0, size)
            if cc is not None:
                v = cc[cc > 0]
                if cc.dtype == np.uint8:
                    clo, chi = 0, 255
                else:
                    clo, chi = (np.percentile(v, (0.1, 99.9)) if v.size else (0, 1))
                resp["compare"] = png_b64(display8(cc, clo, chi))
                resp["hist_compare"] = hist256(cc, cc > 0, clo, chi)
        resp["seconds"] = round(time.monotonic() - t0, 1)
        return resp

    def save(self, req):
        if int(req.get("bits", 8)) not in (8, 16):
            raise ValueError("bits must be 8 or 16")
        _, params = self._denoise_key(req)
        params.update({k: float(v) for k, v in req.get("params", {}).items() if k in ct.CONTRAST_KEYS})
        params["denoise"] = bool(req.get("denoise", True))
        params["bits"] = int(req.get("bits", 8))
        params["crops"] = req.get("crops", [])
        params["input_units"] = ct.to_input_units(params, self.mapping)
        path = ct.save_params(self.align_dir, self.dataset, params)
        self.params = params
        return {"saved": path}


def make_server(session, host="0.0.0.0", port=0):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path in ("/", "/index.html"):
                    with open(os.path.join(STATIC, "index.html"), "rb") as f:
                        self._send(f.read(), "text/html; charset=utf-8")
                elif u.path == "/api/info":
                    self._json(session.info())
                elif u.path == "/api/overview":
                    self._json(session.overview(int(parse_qs(u.query)["z"][0])))
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as e:  # report to the page instead of dropping the connection
                self._json({"error": repr(e)}, 500)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/render":
                    self._json(session.render(req))
                elif self.path == "/api/cached":
                    self._json({"cached": session.is_cached(req)})
                elif self.path == "/api/save":
                    self._json(session.save(req))
                elif self.path == "/api/stop":
                    self._json({"stopping": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                else:
                    self._json({"error": "not found"}, 404)
            except (ValueError, KeyError, TypeError) as e:  # bad request (includes malformed JSON)
                self._json({"error": repr(e)}, 400)
            except Exception as e:
                self._json({"error": repr(e)}, 500)

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    from ..config import read_volume_config
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--hours", type=float, default=8.0)
    a = ap.parse_args(argv)
    cfg = read_volume_config(a.align_dir)
    session = Session(a.align_dir, cfg["N5_PATH"], a.dataset, a.compare)
    srv = make_server(session)
    url = f"http://{socket.gethostname().split('.')[0]}.int.janelia.org:{srv.server_address[1]}/"
    os.makedirs(hifiem_dir(a.align_dir), exist_ok=True)
    with open(os.path.join(hifiem_dir(a.align_dir), "tune_url.txt"), "w") as f:
        f.write(url + "\n")
    print(f"tuning app: {url}", flush=True)
    timer = threading.Timer(max(60.0, a.hours * 3600 - 300), srv.shutdown)  # stop 5 min before the LSF wall
    timer.daemon = True
    timer.start()
    try:
        srv.serve_forever()
    finally:
        timer.cancel()
        srv.server_close()


if __name__ == "__main__":
    main()
