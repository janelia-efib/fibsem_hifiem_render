#!/bin/bash
# Step 60: hifiem destripe of an aligned OME-Zarr v2 volume (z, y, x), section by section -> a new zarr (one Dask
# driver job). Run on a login node; it only submits. DRY_RUN=1 prints the bsub command instead.
set -eo pipefail
umask 0002

usage() {
  echo "USAGE: $0 <input zarr> <output zarr> <bill to> [--z-range <z0:z1>] [--procs <n>] [--ncpus <slots per worker>] [--max-workers <n>] [--walltime <H:MM>] [--resume]" >&2
  exit 1
}
(( $# >= 3 )) || usage
INPUT=$(readlink -m "$1"); OUTPUT=$(readlink -m "$2"); BILL_TO=$3; shift 3
EXTRA=""; RESUME=""
while (( $# )); do
  case "$1" in
    --z-range|--procs|--ncpus|--max-workers|--walltime) EXTRA="${EXTRA} $1 $2"; shift 2 ;;
    --resume) RESUME=1; EXTRA="${EXTRA} --resume"; shift ;;
    *) usage ;;
  esac
done
if [[ ! -f "${INPUT}/s0/.zarray" ]]; then echo "ERROR: ${INPUT}/s0/.zarray not found" >&2; exit 1; fi
if [[ "${OUTPUT}" == "${INPUT}" || "${OUTPUT}" == "${INPUT}/"* ]]; then echo "ERROR: output ${OUTPUT} is the input or inside it" >&2; exit 1; fi
if [[ -e "${OUTPUT}" && -z "${RESUME}" ]]; then echo "ERROR: ${OUTPUT} exists; pass --resume" >&2; exit 1; fi
if [[ -e "${OUTPUT}" && ! -f "${OUTPUT}/.hifiem_done/job.json" ]]; then
  echo "ERROR: ${OUTPUT} is not a hifiem output (no .hifiem_done/job.json); not resuming into it" >&2; exit 1
fi

run() { if [[ -n "${DRY_RUN}" ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

PY="${HIFIEM_RENDER_PY:?set HIFIEM_RENDER_PY to the python3 of the env that has hifiem_render installed (see README)}"
RUN_DIR="$(dirname "${OUTPUT}")/hifiem_runs/run_$(date +"%Y%m%d_%H%M%S")_destripe_$(basename "${OUTPUT}" .zarr)"
run mkdir -p "${RUN_DIR}/logs"
DRIVER="cd ${RUN_DIR} && PYTHONNOUSERSITE=1 ${PY} -m hifiem_render.zarrjob --input ${INPUT} --output ${OUTPUT} --run-dir ${RUN_DIR} --bill-to ${BILL_TO}${EXTRA}"
run bsub -P "${BILL_TO}" -J "hifiem_destripe_$(basename "${OUTPUT}" .zarr)" -n 2 -W 48:00 -o "${RUN_DIR}/logs/driver.%J.out" "${DRIVER}"
