#!/usr/bin/env bash
# Self-contained vLLM serve + /health wait + parallel eval_warden_v2.py runner.
# Starts vLLM in its own process group, waits up to 240s for HTTP 200 on /health,
# runs eval_warden_v2.py with --workers 8 by default, and terminates the vLLM
# process group cleanly on EXIT, INT, or TERM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL=""
HOST="127.0.0.1"
PORT="${VLLM_PORT:-8000}"
HEALTH_TIMEOUT="${VLLM_HEALTH_TIMEOUT:-240}"
HEALTH_POLL_INTERVAL="${HEALTH_POLL_INTERVAL:-1}"
WORKERS="${EVAL_WORKERS:-8}"
SEEDS="42,137,2026"
EVAL_FILE="${PKG_DIR}/data_live/eval_heldout.jsonl"
OUTPUT_JSON=""
MAX_TASKS=""
MAX_TURNS=""
MAX_TOKENS=""
TEMPERATURE=""
ALLOW_FEW_SEEDS="0"
INCLUDE_EPISODES="0"
TOOL_CALL_PARSER=""
VLLM_LOG=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/eval_warden_v2.py}"
VLLM_SERVE_CMD="${VLLM_SERVE_CMD:-vllm serve}"
EXTRA_VLLM_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_vllm_and_eval.sh --model MODEL [options] [-- EXTRA_VLLM_FLAGS...]

Options:
  --model MODEL             Served model name or checkpoint ID (required)
  --host HOST               Server host (default: 127.0.0.1)
  --port PORT               Server port (default: 8000, or VLLM_PORT)
  --health-timeout SEC      Seconds to wait for /health (default: 240)
  --workers N               Parallel eval workers (default: 8)
  --seeds LIST              Comma-separated eval seeds (default: 42,137,2026)
  --eval-file PATH          Eval JSONL path (default: data_live/eval_heldout.jsonl)
  --output-json PATH        Optional JSON report output path
  --max-tasks N             Optional task cap forwarded to eval_warden_v2.py
  --max-turns N             Optional turn cap forwarded to eval_warden_v2.py
  --max-tokens N            Optional token cap forwarded to eval_warden_v2.py
  --temperature FLOAT       Optional sampling temperature forwarded to eval_warden_v2.py
  --allow-few-seeds         Forward --allow-few-seeds to eval_warden_v2.py
  --include-episodes        Forward --include-episodes to eval_warden_v2.py
  --tool-call-parser NAME   Pass --enable-auto-tool-choice --tool-call-parser NAME to vllm
  --vllm-log PATH           Log file for server stdout/stderr
  -h, --help                Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --health-timeout)
      HEALTH_TIMEOUT="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    --seeds)
      SEEDS="$2"
      shift 2
      ;;
    --eval-file)
      EVAL_FILE="$2"
      shift 2
      ;;
    --output-json)
      OUTPUT_JSON="$2"
      shift 2
      ;;
    --max-tasks)
      MAX_TASKS="$2"
      shift 2
      ;;
    --max-turns)
      MAX_TURNS="$2"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="$2"
      shift 2
      ;;
    --temperature)
      TEMPERATURE="$2"
      shift 2
      ;;
    --allow-few-seeds)
      ALLOW_FEW_SEEDS="1"
      shift
      ;;
    --include-episodes)
      INCLUDE_EPISODES="1"
      shift
      ;;
    --tool-call-parser)
      TOOL_CALL_PARSER="$2"
      shift 2
      ;;
    --vllm-log)
      VLLM_LOG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_VLLM_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "Error: --model is required." >&2
  usage >&2
  exit 2
fi

TEMP_LOG_CREATED="0"
if [[ -z "${VLLM_LOG}" ]]; then
  VLLM_LOG="$(mktemp -t warden_vllm_XXXXXX.log)"
  TEMP_LOG_CREATED="1"
fi

SERVER_PID=""
EVAL_PID=""
CLEANED_UP="0"

cleanup() {
  local exit_code=$?
  if [[ "${CLEANED_UP}" == "1" ]]; then
    return
  fi
  CLEANED_UP="1"
  if [[ -n "${EVAL_PID}" ]] && kill -0 "${EVAL_PID}" 2>/dev/null; then
    kill -TERM "${EVAL_PID}" 2>/dev/null || true
    wait "${EVAL_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    # SERVER_PID is its own session/process-group leader via os.setsid().
    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "${SERVER_PID}" 2>/dev/null || true
    local waited=0
    while kill -0 "${SERVER_PID}" 2>/dev/null; do
      if [[ "${waited}" -ge 50 ]]; then
        kill -KILL -- "-${SERVER_PID}" 2>/dev/null || kill -KILL "${SERVER_PID}" 2>/dev/null || true
        break
      fi
      sleep 0.2
      waited=$((waited + 1))
    done
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  if [[ "${TEMP_LOG_CREATED}" == "1" && "${exit_code}" -eq 0 ]]; then
    rm -f "${VLLM_LOG}" 2>/dev/null || true
  fi
}

on_signal() {
  cleanup
  exit 143
}

trap cleanup EXIT
trap on_signal INT TERM

# Build server argv safely from VLLM_SERVE_CMD + model + host/port + optional flags.
read -r -a SERVER_PREFIX <<< "${VLLM_SERVE_CMD}"
SERVER_CMD=("${SERVER_PREFIX[@]}" "${MODEL}" --host "${HOST}" --port "${PORT}")
if [[ -n "${TOOL_CALL_PARSER}" ]]; then
  SERVER_CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi
if [[ ${#EXTRA_VLLM_ARGS[@]} -gt 0 ]]; then
  SERVER_CMD+=("${EXTRA_VLLM_ARGS[@]}")
fi

echo "[run_vllm_and_eval] Launching server in own process group: ${SERVER_CMD[*]}" >&2
"${PYTHON_BIN}" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
  "${SERVER_CMD[@]}" >"${VLLM_LOG}" 2>&1 &
SERVER_PID=$!

HEALTH_URL="http://${HOST}:${PORT}/health"
echo "[run_vllm_and_eval] Waiting up to ${HEALTH_TIMEOUT}s for ${HEALTH_URL} (pid=${SERVER_PID})" >&2

probe_health() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1
  else
    "${PYTHON_BIN}" -c 'import sys, urllib.request; resp = urllib.request.urlopen(sys.argv[1], timeout=2); sys.exit(0 if resp.status == 200 else 1)' "${HEALTH_URL}" >/dev/null 2>&1
  fi
}

START_TS="$(date +%s)"
READY="0"
while true; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[run_vllm_and_eval] Server exited before becoming healthy. Log tail:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if probe_health; then
    READY="1"
    break
  fi
  NOW_TS="$(date +%s)"
  if (( NOW_TS - START_TS >= HEALTH_TIMEOUT )); then
    echo "[run_vllm_and_eval] Timed out after ${HEALTH_TIMEOUT}s waiting for ${HEALTH_URL}. Log tail:" >&2
    tail -n 40 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  sleep "${HEALTH_POLL_INTERVAL}"
done

ELAPSED="$(( $(date +%s) - START_TS ))"
echo "[run_vllm_and_eval] Server healthy after ${ELAPSED}s; starting eval (--workers ${WORKERS})." >&2

EVAL_CMD=(
  "${PYTHON_BIN}" "${EVAL_SCRIPT}"
  --backend vllm
  --base-url "http://${HOST}:${PORT}/v1"
  --model "${MODEL}"
  --eval-file "${EVAL_FILE}"
  --seeds "${SEEDS}"
  --workers "${WORKERS}"
)
if [[ -n "${OUTPUT_JSON}" ]]; then
  EVAL_CMD+=(--output-json "${OUTPUT_JSON}")
fi
if [[ -n "${MAX_TASKS}" ]]; then
  EVAL_CMD+=(--max-tasks "${MAX_TASKS}")
fi
if [[ -n "${MAX_TURNS}" ]]; then
  EVAL_CMD+=(--max-turns "${MAX_TURNS}")
fi
if [[ -n "${MAX_TOKENS}" ]]; then
  EVAL_CMD+=(--max-tokens "${MAX_TOKENS}")
fi
if [[ -n "${TEMPERATURE}" ]]; then
  EVAL_CMD+=(--temperature "${TEMPERATURE}")
fi
if [[ "${ALLOW_FEW_SEEDS}" == "1" ]]; then
  EVAL_CMD+=(--allow-few-seeds)
fi
if [[ "${INCLUDE_EPISODES}" == "1" ]]; then
  EVAL_CMD+=(--include-episodes)
fi

# Run in background + wait so INT/TERM traps fire immediately rather than blocking on eval exit.
"${EVAL_CMD[@]}" &
EVAL_PID=$!
EVAL_RC=0
wait "${EVAL_PID}" || EVAL_RC=$?
EVAL_PID=""
exit "${EVAL_RC}"
