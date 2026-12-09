"""Values from a volume's render alignment config (<align dir>/00_config.sh)."""
import subprocess

READ_BASE_DATA_URL = "http://renderer.int.janelia.org:8080/render-ws/v1"   # HTTP reads only go here
KEYS = ("BILL_TO", "SERVICE_HOST", "RENDER_OWNER", "RENDER_PROJECT", "RENDER_NRS_ROOT", "N5_PATH")


def read_volume_config(align_dir):
    prints = "; ".join(f'printf "%s=%s\\n" {k} "${{{k}}}"' for k in KEYS)
    script = f'source "{align_dir}/00_config.sh" >/dev/null 2>&1; {prints}'
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, cwd=align_dir).stdout
    cfg = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    missing = [k for k in KEYS if not cfg.get(k)]
    if missing:
        raise ValueError(f"{align_dir}/00_config.sh does not define {', '.join(missing)}")
    cfg["BASE_DATA_URL"] = READ_BASE_DATA_URL
    cfg["WRITE_BASE_DATA_URL"] = f"http://{cfg['SERVICE_HOST']}/render-ws/v1"
    return cfg
