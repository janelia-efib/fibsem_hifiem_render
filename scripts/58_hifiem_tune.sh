#!/bin/bash
# Step 58: start the hifiem contrast tuning web app in one LSF job (never on c13u01 or a login node).
# Run on a login node; it only submits. The URL is written to <align dir>/hifiem/tune_url.txt and the job log.
set -eo pipefail
umask 0002

usage() { echo "USAGE: $0 <align dir> <n5 dataset> [--compare <dataset>] [--hours <h>]" >&2; exit 1; }
(( $# >= 2 )) || usage
ALIGN_DIR=$(readlink -m "$1"); DATASET="/${2#/}"; DATASET="${DATASET%/}"; shift 2
COMPARE=""; HOURS=8
while (( $# )); do
  case "$1" in
    --compare) COMPARE="/${2#/}"; shift 2 ;;
    --hours) HOURS=$2; shift 2 ;;
    *) usage ;;
  esac
done
[[ "${HOURS}" =~ ^[0-9]+$ ]] || { echo "ERROR: --hours must be an integer" >&2; exit 1; }
if [[ ! -f "${ALIGN_DIR}/00_config.sh" ]]; then echo "ERROR: ${ALIGN_DIR}/00_config.sh not found" >&2; exit 1; fi
source "${ALIGN_DIR}/00_config.sh"
if [[ -z "${BILL_TO}" ]]; then echo "ERROR: BILL_TO is not set by 00_config.sh" >&2; exit 1; fi
if [[ ! -f "${N5_PATH}${DATASET}/s0/attributes.json" ]]; then echo "ERROR: ${N5_PATH}${DATASET}/s0 not found" >&2; exit 1; fi
if [[ -n "${COMPARE}" && ! -f "${N5_PATH}${COMPARE}/s0/attributes.json" ]]; then echo "ERROR: ${N5_PATH}${COMPARE}/s0 not found" >&2; exit 1; fi

run() { if [[ -n "${DRY_RUN}" ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

PY="${HIFIEM_RENDER_PY:?set HIFIEM_RENDER_PY to the python3 of the env that has hifiem_render installed (see README)}"
LOG_DIR="${ALIGN_DIR}/hifiem/logs"
run mkdir -p "${LOG_DIR}"
CMD="PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 ${PY} -m hifiem_render.tune.server --align-dir ${ALIGN_DIR} --dataset ${DATASET} --hours ${HOURS}"
if [[ -n "${COMPARE}" ]]; then CMD="${CMD} --compare ${COMPARE}"; fi
run bsub -P "${BILL_TO}" -J "hifiem_tune_$(basename "${DATASET}")" -n 8 -W "${HOURS}:00" -o "${LOG_DIR}/tune.%J.out" "${CMD}"
echo "When the job runs: cat ${ALIGN_DIR}/hifiem/tune_url.txt"
