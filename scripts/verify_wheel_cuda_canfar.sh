#!/usr/bin/env bash
# OPTIONAL CUDA verification tier — never part of preflight/ci-local/
# release-gate. torchfits ships one wheel, and bolide links no libtorch;
# this script installs them against CUDA-flavored PyTorch of each requested
# minor ("lane"; default: the floor and the newest tested minor from
# scripts/torch_support.json) on real GPUs via headless CANFAR sessions.
#
# Soft-fail by default: per-lane [FAIL] lines are printed and results land
# under benchmarks_results/canfar_cuda_verify_<run-id>/ but the script exits 0
# (use TORCHFITS_CUDA_VERIFY_STRICT=1 to fail hard).
#
# Usage:
#   bash scripts/verify_wheel_cuda_canfar.sh [--lanes 2.12,2.13] [--jobs 2] [--ref main]
#
# Env overrides:
#   TORCHFITS_LANES, TORCHFITS_JOBS, TORCHFITS_GIT_REF (default main),
#   TORCHFITS_WHEEL_URL (default: PyPI torchfits==<pyproject version>),
#   TORCHFITS_CU_FLAVORS (default: cu130 cu128 cu126),
#   TORCHFITS_CANFAR_IMAGE, TORCHFITS_CANFAR_CPU, TORCHFITS_CANFAR_MEMORY,
#   TORCHFITS_CUDA_VERIFY_STRICT, TORCHFITS_CANFAR_MAX_WAIT_SECS.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

LANES="${TORCHFITS_LANES:-}"
if [[ -z "${LANES}" ]]; then
  LANES="$(pixi run python -c 'import json; s = json.load(open("scripts/torch_support.json")); print(",".join(dict.fromkeys([s["torch_min"], s["torch_tested"]])))')"
fi
JOBS="${TORCHFITS_JOBS:-2}"
GIT_REF="${TORCHFITS_GIT_REF:-main}"
IMAGE="${TORCHFITS_CANFAR_IMAGE:-images.canfar.net/astroai/base:latest}"
CPU="${TORCHFITS_CANFAR_CPU:-4}"
MEMORY="${TORCHFITS_CANFAR_MEMORY:-16}"
MAX_WAIT_SECS="${TORCHFITS_CANFAR_MAX_WAIT_SECS:-5400}"
STRICT="${TORCHFITS_CUDA_VERIFY_STRICT:-0}"
WHEEL_URL="${TORCHFITS_WHEEL_URL:-}"
CU_FLAVORS="${TORCHFITS_CU_FLAVORS:-cu130 cu128 cu126}"
POLL_SECS="${TORCHFITS_CANFAR_POLL_SECS:-30}"
REPO_URL="${TORCHFITS_GIT_URL:-https://github.com/astroai/torchfits.git}"
CLONE_DIR="/tmp/torchfits"
RUN_ID="cuda_verify_$(date -u +%Y%m%d_%H%M%S)"
LOCAL_OUT="${ROOT_DIR}/benchmarks_results/canfar_${RUN_ID}"
mkdir -p "$LOCAL_OUT"

if ! command -v canfar >/dev/null; then
  echo "canfar CLI not found (install from canfar-portal or CANFAR image venv)" >&2
  exit 1
fi

verify_lane() {
  local lane="$1"
  local safe run_id name session_id status rc=0
  safe="$(printf '%s' "cv-${lane}-${RUN_ID}" | tr '_.' '--' | tr -cd '[:alnum:]-')"
  run_id="${RUN_ID}-${lane}"
  name="torchfits-${safe}"
  local dir="$LOCAL_OUT/${lane}"
  mkdir -p "$dir"

  echo "=== [${lane}] launching GPU session ${name} ==="
  local create_log="$dir/create.log"
  local remote
  remote="git clone --depth 1 --branch ${GIT_REF} ${REPO_URL} ${CLONE_DIR}; cd ${CLONE_DIR}; bash scripts/verify_wheel_cuda_canfar_incontainer.sh"
  local tabs
  tabs="$(printf '%s' "${remote}" | tr ' ' '\t')"
  if ! canfar create headless "${IMAGE}" \
    --name "${name}" \
    --cpu "${CPU}" \
    --memory "${MEMORY}" \
    --gpu 1 \
    --env "TORCHFITS_CUDA_VERIFY_LANE=${lane}" \
    --env "TORCHFITS_WHEEL_URL=${WHEEL_URL}" \
    --env "TORCHFITS_CU_FLAVORS=${CU_FLAVORS}" \
    --env "PIXI_HOME=/scratch/torchfits-pixi-home" \
    --env "PIXI_CACHE_DIR=/scratch/torchfits-pixi-cache" \
    -- bash -c "${tabs}" > "$create_log" 2>&1; then
    echo "[FAIL] lane=${lane}: session create failed (see ${create_log})"
    return 1
  fi

  session_id="$(
    pixi run python - "$create_log" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
m = re.search(r"ID:\s*([^)]+)\)", text)
print(m.group(1).strip() if m else "")
PY
  )"
  if [[ -z "${session_id}" ]]; then
    echo "[FAIL] lane=${lane}: could not parse session ID (see ${create_log})"
    return 1
  fi
  echo "$session_id" > "$dir/session_id.txt"

  local status="" start
  start="$(date +%s)"
  while true; do
    status="$(canfar info "${session_id}" 2>/dev/null | pixi run python -c '
import re, sys
text = sys.stdin.read()
m = re.search(r"^\s*Status\s+(\S+)", text, re.MULTILINE)
print(m.group(1) if m else "")
' || true)"
    case "${status}" in
      Succeeded|Completed|Failed|Error|Terminating) break ;;
    esac
    if (( $(date +%s) - start > MAX_WAIT_SECS )); then
      echo "[FAIL] lane=${lane}: timeout after ${MAX_WAIT_SECS}s (status=${status:-unknown})"
      return 1
    fi
    sleep "${POLL_SECS}"
  done

  canfar logs "${session_id}" > "$dir/canfar_logs.txt" 2>&1 || true

  # grep, not rg: rg is not on the bash PATH everywhere (maintainer's macOS).
  if [[ "${status}" == "Succeeded" || "${status}" == "Completed" ]]; then
    if grep -q '^\[FAIL\]' "$dir/canfar_logs.txt"; then
      grep '^\[FAIL\]' "$dir/canfar_logs.txt"
      rc=1
    elif grep -q '^\[ OK \]' "$dir/canfar_logs.txt"; then
      grep '^\[ OK \]' "$dir/canfar_logs.txt"
    else
      echo "[FAIL] lane=${lane}: session ${status} but no [ OK ] marker in logs"
      rc=1
    fi
  else
    echo "[FAIL] lane=${lane}: session status ${status}"
    rc=1
  fi
  return "$rc"
}

# Record each lane's verdict in <lane>/result so the summary counts launcher
# failures (create/parse/timeout) too, not only [FAIL] lines in session logs.
run_lane() {
  local lane="$1" rc=0
  verify_lane "$lane" || rc=$?
  mkdir -p "$LOCAL_OUT/$lane"
  if (( rc == 0 )); then
    echo OK > "$LOCAL_OUT/$lane/result"
  else
    echo FAIL > "$LOCAL_OUT/$lane/result"
  fi
  return "$rc"
}

export -f verify_lane run_lane
export ROOT_DIR LANES RUN_ID LOCAL_OUT IMAGE CPU MEMORY GIT_REF REPO_URL CLONE_DIR CU_FLAVORS
export WHEEL_URL MAX_WAIT_SECS POLL_SECS

echo "=== CANFAR CUDA wheel verification (soft-fail, strict=${STRICT}) ==="
echo "lanes=${LANES} jobs=${JOBS} ref=${GIT_REF} image=${IMAGE} results=${LOCAL_OUT}"
# Soft-fail by contract (see the header): a failing lane must still reach the
# summary below, so the runner may not abort the script under `set -e`.
XARGS_RC=0
echo "${LANES}" | tr ',' '\n' | xargs -P "${JOBS}" -I{} bash -c 'run_lane "$1"' _ {} ||
  XARGS_RC=$?
OK=0
FAILED_LANES=()
for lane in $(echo "${LANES}" | tr ',' ' '); do
  if [[ "$(cat "${LOCAL_OUT}/${lane}/result" 2>/dev/null)" == "OK" ]]; then
    OK=$((OK + 1))
  else
    FAILED_LANES+=("${lane}")
  fi
done
FAILED="${#FAILED_LANES[@]}"
if [[ "${FAILED}" -eq 0 && "${XARGS_RC}" -ne 0 ]]; then
  FAILED=1  # every lane wrote OK, yet xargs itself failed
fi
echo "=== summary: ${OK} ok, ${FAILED} failed (xargs rc=${XARGS_RC}) ==="
if [[ "${#FAILED_LANES[@]}" -gt 0 ]]; then
  echo "failed lanes: ${FAILED_LANES[*]}"
fi
if [[ "${STRICT}" == "1" && "${FAILED}" -gt 0 ]]; then
  exit 1
fi
echo "soft-fail: exiting 0 (set TORCHFITS_CUDA_VERIFY_STRICT=1 to fail hard)"
