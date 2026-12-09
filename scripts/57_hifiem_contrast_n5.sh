#!/bin/bash
# Step 57: hifiem contrast on an exported N5 dataset -> <dataset>_hifiem (one Dask driver job).
# Run on a login node; it only submits. DRY_RUN=1 prints the bsub command instead.
set -eo pipefail
umask 0002

usage() {
  echo "USAGE: $0 <align dir> <n5 dataset> [--params <file>] [--bits 8|16] [--denoise|--no-denoise] [--output <dataset>] [--max-workers <n>] [--walltime <H:MM>] [--ncpus <slots per worker>] [--resume]" >&2
  exit 1
}
(( $# >= 2 )) || usage
ALIGN_DIR=$(readlink -m "$1"); DATASET="/${2#/}"; DATASET="${DATASET%/}"; shift 2
# bits and denoise default to what the step 58 tuner saved in the parameter file (else 8-bit, denoise on)
PARAMS=""; BITS=""; DENOISE_FLAG=""; OUTPUT="${DATASET}_hifiem"; MAX_WORKERS=100; WALLTIME="11:59"; NCPUS=4; RESUME=""
while (( $# )); do
  case "$1" in
    --params) PARAMS=$(readlink -m "$2"); shift 2 ;;
    --bits) BITS=$2; shift 2 ;;
    --denoise|--no-denoise) DENOISE_FLAG=$1; shift ;;
    --output) OUTPUT="/${2#/}"; shift 2 ;;
    --max-workers) MAX_WORKERS=$2; shift 2 ;;
    --walltime) WALLTIME=$2; shift 2 ;;
    --ncpus) NCPUS=$2; shift 2 ;;
    --resume) RESUME=1; shift ;;
    *) usage ;;
  esac
done
if [[ -n "${BITS}" && "${BITS}" != "8" && "${BITS}" != "16" ]]; then usage; fi
if [[ -n "${PARAMS}" && ! -f "${PARAMS}" ]]; then echo "ERROR: --params ${PARAMS} not found" >&2; exit 1; fi
if [[ "${OUTPUT%/}" == "${DATASET}" ]]; then echo "ERROR: output ${OUTPUT} is the input dataset" >&2; exit 1; fi
if [[ ! -f "${ALIGN_DIR}/00_config.sh" ]]; then echo "ERROR: ${ALIGN_DIR}/00_config.sh not found" >&2; exit 1; fi
source "${ALIGN_DIR}/00_config.sh"
if [[ -z "${BILL_TO}" ]]; then echo "ERROR: BILL_TO is not set by 00_config.sh" >&2; exit 1; fi
if [[ ! -f "${N5_PATH}${DATASET}/s0/attributes.json" ]]; then echo "ERROR: ${N5_PATH}${DATASET}/s0 not found" >&2; exit 1; fi
if [[ -e "${N5_PATH}${OUTPUT}" && -z "${RESUME}" ]]; then echo "ERROR: ${N5_PATH}${OUTPUT} exists; pass --resume" >&2; exit 1; fi
if [[ -e "${N5_PATH}${OUTPUT}" && ! -f "${N5_PATH}${OUTPUT}/.hifiem_done/job.json" ]]; then
  echo "ERROR: ${N5_PATH}${OUTPUT} is not a hifiem output (no .hifiem_done/job.json); not resuming into it" >&2; exit 1
fi

run() { if [[ -n "${DRY_RUN}" ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

PY="${HIFIEM_RENDER_PY:?set HIFIEM_RENDER_PY to the python3 of the env that has hifiem_render installed (see README)}"
RUN_TIME=$(date +"%Y%m%d_%H%M%S")
RUN_DIR="${ALIGN_DIR}/hifiem/run_${RUN_TIME}_contrast_$(basename "${OUTPUT}")"
run mkdir -p "${RUN_DIR}/logs"
DRIVER="cd ${RUN_DIR} && PYTHONNOUSERSITE=1 ${PY} -m hifiem_render.n5job --align-dir ${ALIGN_DIR} --input ${DATASET} --output ${OUTPUT} --run-dir ${RUN_DIR} --max-workers ${MAX_WORKERS} --walltime ${WALLTIME} --ncpus ${NCPUS}"
if [[ -n "${PARAMS}" ]]; then DRIVER="${DRIVER} --params ${PARAMS}"; fi
if [[ -n "${BITS}" ]]; then DRIVER="${DRIVER} --bits ${BITS}"; fi
if [[ -n "${DENOISE_FLAG}" ]]; then DRIVER="${DRIVER} ${DENOISE_FLAG}"; fi
if [[ -n "${RESUME}" ]]; then DRIVER="${DRIVER} --resume"; fi
run bsub -P "${BILL_TO}" -J "hifiem_contrast_$(basename "${OUTPUT}")" -n 4 -W 48:00 -o "${RUN_DIR}/logs/driver.%J.out" "${DRIVER}"
