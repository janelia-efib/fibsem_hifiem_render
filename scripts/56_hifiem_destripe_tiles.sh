#!/bin/bash
# Step 56: hifiem stripe removal on the tiles of a render stack (alternative to 52).
# Run on a login node; it only submits:
#   A. render pass: gen_batched_run_lsf.sh + RenderTilesClient (no filter) writes PNGs and the hack stack (LOADING);
#   B/C. one Dask driver job destripes the PNGs in place and sets the output stack COMPLETE.
# DRY_RUN=1 prints the commands instead of running them.
set -eo pipefail
umask 0002

usage() {
  echo "USAGE: $0 <align dir> <source stack> <EIGHT_BIT|SIXTEEN_BIT> <min z> <max z> [--output-stack <name>] [--deband-json <file>] [--max-workers <n>] [--walltime <H:MM>] [--resume]" >&2
  exit 1
}
(( $# >= 5 )) || usage
ALIGN_DIR=$(readlink -m "$1"); SOURCE_STACK=$2; RENDER_TYPE=$3; MIN_Z=$4; MAX_Z=$5; shift 5
OUTPUT_STACK="${SOURCE_STACK}_hifiem"; DEBAND_JSON=""; MAX_WORKERS=100; WALLTIME="7:59"; RESUME=""
while (( $# )); do
  case "$1" in
    --output-stack) OUTPUT_STACK=$2; shift 2 ;;
    --deband-json) DEBAND_JSON=$(readlink -m "$2"); shift 2 ;;
    --max-workers) MAX_WORKERS=$2; shift 2 ;;
    --walltime) WALLTIME=$2; shift 2 ;;
    --resume) RESUME=1; shift ;;
    *) usage ;;
  esac
done
NAME_RE='^[A-Za-z0-9]+(_[A-Za-z0-9]+)*$'
for NAME in "${OUTPUT_STACK}" "${SOURCE_STACK}"; do
  if [[ ! "${NAME}" =~ ${NAME_RE} ]]; then
    echo "ERROR: invalid stack name '${NAME}': render-ws names may only contain alphanumeric or underscore '_' characters and may not contain consecutive underscores '_'" >&2
    exit 1
  fi
done
if [[ "${RENDER_TYPE}" != "EIGHT_BIT" && "${RENDER_TYPE}" != "SIXTEEN_BIT" ]]; then usage; fi
if [[ ! -f "${ALIGN_DIR}/00_config.sh" ]]; then echo "ERROR: ${ALIGN_DIR}/00_config.sh not found" >&2; exit 1; fi
source "${ALIGN_DIR}/00_config.sh"
if [[ -z "${BILL_TO}" ]]; then echo "ERROR: BILL_TO is not set by 00_config.sh" >&2; exit 1; fi

run() { if [[ -n "${DRY_RUN}" ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

BASE_DATA_URL="http://${SERVICE_HOST}/render-ws/v1"   # for the Java RenderTilesClient only
READ_URL="http://renderer.int.janelia.org:8080/render-ws/v1"   # curl reads
PROJECT_URL="${READ_URL}/owner/${RENDER_OWNER}/project/${RENDER_PROJECT}"
if ! curl -sf "${PROJECT_URL}/stack/${SOURCE_STACK}" > /dev/null; then
  echo "ERROR: stack ${SOURCE_STACK} not found" >&2; exit 1
fi
if curl -sf "${PROJECT_URL}/stack/${OUTPUT_STACK}" > /dev/null && [[ -z "${RESUME}" ]]; then
  echo "ERROR: stack ${OUTPUT_STACK} already exists; pass --resume to finish it" >&2; exit 1
fi
PY="${HIFIEM_RENDER_PY:?set HIFIEM_RENDER_PY to the python3 of the env that has hifiem_render installed (see README)}"
RUN_TIME=$(date +"%Y%m%d_%H%M%S")
RUN_DIR="${ALIGN_DIR}/hifiem/run_${RUN_TIME}_destripe_${OUTPUT_STACK}"
run mkdir -p "${RUN_DIR}/logs"

DEPENDENCY=()
if [[ -z "${RESUME}" ]]; then
  TILE_ROOT="${RENDER_NRS_ROOT}/tiles_hifiem"
  run mkdir -p "${TILE_ROOT}"
  run chmod 2775 "${TILE_ROOT}"
  ARGV="--baseDataUrl ${BASE_DATA_URL} --owner ${RENDER_OWNER} --project ${RENDER_PROJECT} --stack ${SOURCE_STACK}"
  ARGV="${ARGV} --rootDirectory ${TILE_ROOT} --runTimestamp ${RUN_TIME} --scale 1.0 --format png"
  ARGV="${ARGV} --excludeMask --excludeAllTransforms --hackStack ${OUTPUT_STACK} --renderType ${RENDER_TYPE} --z"
  Z_URL="${PROJECT_URL}/stack/${SOURCE_STACK}/zValues?minZ=${MIN_Z}&maxZ=${MAX_Z}"
  export MAX_RUNNING_TASKS=2000
  export BATCH_AND_QUEUE_PARAMETERS="-n 1 -W 14400"
  unset POST_CHECK_COMMAND LAUNCH_BSUB
  # shellcheck disable=SC2086
  GEN=(/groups/flyTEM/flyTEM/render/pipeline/bin/gen_batched_run_lsf.sh "${Z_URL}" org.janelia.render.client.tile.RenderTilesClient "${ALIGN_DIR}" 10 ${ARGV})
  if [[ -n "${DRY_RUN}" ]]; then
    run "${GEN[@]}"
    RT_DIR="DRYRUN"; JOB_NAME="RenderTiles_DRYRUN"
  else
    "${GEN[@]}" | tee "${RUN_DIR}/gen_batched.out"
    RT_SCRIPT=$(grep -E '/run_[^/]*_RenderTiles/bsub-array\.sh$' "${RUN_DIR}/gen_batched.out" | tail -1 || true)
    if [[ -z "${RT_SCRIPT}" ]]; then
      echo "ERROR: no RenderTiles bsub-array.sh path in ${RUN_DIR}/gen_batched.out" >&2; exit 1
    fi
    RT_DIR=$(dirname "${RT_SCRIPT// /}")
    JOB_NAME="RenderTiles_$(basename "${RT_DIR}" | sed -E 's/^run_(.*)_RenderTiles$/\1/')"
    if ! grep -q "${JOB_NAME}_check_logs" "${RT_DIR}/bsub-array.sh"; then
      echo "ERROR: ${JOB_NAME}_check_logs not found in ${RT_DIR}/bsub-array.sh" >&2; exit 1
    fi
    echo "${RT_DIR}" > "${RUN_DIR}/render_run_dir.txt"
  fi
  # bsub-array.sh submits check_logs last, so the last "Job <N> is submitted" line is its job id
  if [[ -n "${DRY_RUN}" ]]; then
    run "${RT_DIR}/bsub-array.sh"
    CHECK_JOB_ID="DRYRUN_CHECK_JOB_ID"
  else
    "${RT_DIR}/bsub-array.sh" | tee "${RUN_DIR}/bsub_array.out"
    CHECK_JOB_ID=$(sed -nE 's/^Job <([0-9]+)> is submitted.*/\1/p' "${RUN_DIR}/bsub_array.out" | tail -1)
    if [[ -z "${CHECK_JOB_ID}" ]]; then
      echo "ERROR: no 'Job <N> is submitted' line in ${RUN_DIR}/bsub_array.out; driver not submitted" >&2; exit 1
    fi
  fi
  # ended, not done: after a failed render the driver still runs and writes report.json listing the missing tiles
  # (the stack stays LOADING); with done it would pend forever
  DEPENDENCY=(-w "ended(${CHECK_JOB_ID})")
fi
DRIVER="cd ${RUN_DIR} && PYTHONNOUSERSITE=1 ${PY} -m hifiem_render.tiles --align-dir ${ALIGN_DIR} --stack ${OUTPUT_STACK} --source-stack ${SOURCE_STACK} --min-z ${MIN_Z} --max-z ${MAX_Z} --run-dir ${RUN_DIR} --max-workers ${MAX_WORKERS} --walltime ${WALLTIME}"
if [[ -n "${DEBAND_JSON}" ]]; then DRIVER="${DRIVER} --deband-json ${DEBAND_JSON}"; fi
run bsub -P "${BILL_TO}" -J "hifiem_destripe_${OUTPUT_STACK}" "${DEPENDENCY[@]}" -n 2 -W 48:00 -o "${RUN_DIR}/logs/driver.%J.out" "${DRIVER}"
