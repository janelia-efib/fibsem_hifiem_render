"""Minimal render-ws REST helpers."""
import json
import os
import re
import subprocess
import urllib.error
import urllib.request


def _get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


RUN_WS_CLIENT = "/groups/flyTEM/flyTEM/render/pipeline/bin/run_ws_client.sh"


def stack_url(cfg, stack):
    return f"{cfg['BASE_DATA_URL']}/owner/{cfg['RENDER_OWNER']}/project/{cfg['RENDER_PROJECT']}/stack/{stack}"


def stack_exists(cfg, stack):
    try:
        _get(stack_url(cfg, stack))
    except urllib.error.HTTPError as e:
        if e.code in (400, 404):
            return False
        raise
    return True


def z_values(cfg, stack, min_z, max_z):
    return _get(f"{stack_url(cfg, stack)}/zValues?minZ={min_z}&maxZ={max_z}")


def all_z_values(cfg, stack):
    return _get(f"{stack_url(cfg, stack)}/zValues")


def tile_ids(cfg, stack, min_z, max_z):
    return _get(f"{stack_url(cfg, stack)}/tileIds?minZ={min_z}&maxZ={max_z}")


def tile_specs(cfg, stack, z):
    return _get(f"{stack_url(cfg, stack)}/z/{z}/tile-specs")


def stack_state(cfg, stack):
    return _get(stack_url(cfg, stack))["state"]


def set_state(cfg, stack, state):
    """Stack writes go only through the render Java clients (LSF rules), here StackClient SET_STATE on SERVICE_HOST."""
    cmd = [RUN_WS_CLIENT, "1G", "org.janelia.render.client.StackClient",
           "--baseDataUrl", cfg["WRITE_BASE_DATA_URL"], "--owner", cfg["RENDER_OWNER"],
           "--project", cfg["RENDER_PROJECT"], "--stack", stack, "--action", "SET_STATE", "--stackState", state]
    # inside any LSF job LSB_JOBINDEX is set (0 for a plain job); run_ws_client.sh then reads its options from an array
    # run dir and drops ours, so clear it
    env = {k: v for k, v in os.environ.items() if k != "LSB_JOBINDEX"}
    subprocess.run(cmd, check=True, env=env)


def tile_image_path(spec):
    url = spec["mipmapLevels"]["0"]["imageUrl"]
    return url[len("file://"):] if url.startswith("file://") else url


def mask_min_x(spec):
    m = re.search(r"[?&]minX=(\d+)", spec["mipmapLevels"]["0"].get("maskUrl", ""))
    return int(m.group(1)) if m else 0
