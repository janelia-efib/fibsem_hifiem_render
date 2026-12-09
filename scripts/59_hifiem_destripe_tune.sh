#!/bin/bash
# Step 59: start the hifiem destripe tuning web app in one LSF job (never on c13u01 or a login node).
# Run on a login node; it only submits. The URL is written to <align dir>/hifiem/tune_destripe_url.txt and the job log.
# The app runs from the live repo (~/fibsem_hifiem_render): do not edit or switch branches there while it runs.
set -eo pipefail
umask 0002

usage() {
  echo "USAGE: $0 <align dir> <source stack> [--compare-stack <stack>] [--hours <h>] [--slots <n>] [--autorun [--autorun-mode search|staged]]" >&2
  echo "--slots: LSF slots (default 16), a multiple of 4 in 4..64; one try runs per 4 slots." >&2
  echo "--autorun: the app starts (or resumes) the automatic run by itself when it starts." >&2
  echo "--autorun-mode: search (default; pattern search until it converges) or staged (stage 1, then combinations)." >&2
  echo "The app runs from the live repo (~/fibsem_hifiem_render): do not edit or switch branches there while it runs." >&2
  exit 1
}
(( $# >= 2 )) || usage
ALIGN_DIR=$(readlink -m "$1"); STACK=$2; shift 2
COMPARE=""; HOURS=8; SLOTS=16; AUTORUN=""; AUTORUN_MODE=search
while (( $# )); do
  case "$1" in
    --compare-stack) COMPARE=$2; shift 2 ;;
    --hours) HOURS=$2; shift 2 ;;
    --slots) SLOTS=$2; shift 2 ;;
    --autorun) AUTORUN=1; shift ;;
    --autorun-mode) AUTORUN_MODE=$2; shift 2 ;;
    *) usage ;;
  esac
done
[[ "${HOURS}" =~ ^[0-9]+$ ]] || { echo "ERROR: --hours must be an integer" >&2; exit 1; }
if ! [[ "${SLOTS}" =~ ^[1-9][0-9]*$ ]] || (( SLOTS < 4 || SLOTS > 64 || SLOTS % 4 )); then
  echo "ERROR: --slots must be a multiple of 4 in 4..64" >&2; exit 1
fi
if [[ "${AUTORUN_MODE}" != search && "${AUTORUN_MODE}" != staged ]]; then
  echo "ERROR: --autorun-mode must be search or staged" >&2; exit 1
fi
if [[ ! -f "${ALIGN_DIR}/00_config.sh" ]]; then echo "ERROR: ${ALIGN_DIR}/00_config.sh not found" >&2; exit 1; fi
source "${ALIGN_DIR}/00_config.sh"
if [[ -z "${BILL_TO}" ]]; then echo "ERROR: BILL_TO is not set by 00_config.sh" >&2; exit 1; fi
JOB_NAME="hifiem_tune_destripe_${STACK}"
if command -v bjobs > /dev/null && [[ -n "$(bjobs -noheader -J "${JOB_NAME}" 2>/dev/null | awk '$3=="PEND" || $3=="RUN"')" ]]; then
  echo "ERROR: ${JOB_NAME} is already pending or running; two apps on one try store interfere. Stop it first (bkill, or POST /api/stop)." >&2; exit 1
fi
PROJECT_URL="http://renderer.int.janelia.org:8080/render-ws/v1/owner/${RENDER_OWNER}/project/${RENDER_PROJECT}"
for S in "${STACK}" ${COMPARE:+"${COMPARE}"}; do
  if ! curl -sf "${PROJECT_URL}/stack/${S}" > /dev/null; then echo "ERROR: stack ${S} not found" >&2; exit 1; fi
done

run() { if [[ -n "${DRY_RUN}" ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

PY="${HIFIEM_RENDER_PY:?set HIFIEM_RENDER_PY to the python3 of the env that has hifiem_render installed (see README)}"
LOG_DIR="${ALIGN_DIR}/hifiem/logs"
run mkdir -p "${LOG_DIR}"
CMD="PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 ${PY} -m hifiem_render.tune.destripe_server --align-dir ${ALIGN_DIR} --stack ${STACK} --hours ${HOURS} --workers $((SLOTS / 4))"
if [[ -n "${COMPARE}" ]]; then CMD="${CMD} --compare-stack ${COMPARE}"; fi
if [[ -n "${AUTORUN}" ]]; then CMD="${CMD} --autorun --autorun-mode ${AUTORUN_MODE}"; fi
run bsub -P "${BILL_TO}" -J "${JOB_NAME}" -n "${SLOTS}" -W "${HOURS}:00" -o "${LOG_DIR}/tune_destripe.%J.out" "${CMD}"
echo "When the job runs: cat ${ALIGN_DIR}/hifiem/tune_destripe_url.txt"
