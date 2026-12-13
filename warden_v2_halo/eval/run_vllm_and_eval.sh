#!/usr/bin/env bash
# Self-contained vLLM serve (with hopper-1.3.0 transformers+peft fallback) + /health wait + parallel eval_warden_v2.py runner.
# If VLLM_SERVER_URL is already set in the environment, skips local server startup
# and queries $VLLM_SERVER_URL directly.
# Otherwise starts vllm serve when `vllm` is on PATH (checking custom parser plugin
# paths before passing them), or automatically falls back to hf_openai_fallback_server.py
# when `vllm` is absent (for example inside halo:hopper-1.3.0), waits for HTTP 200 on
# /health, runs eval_warden_v2.py, and terminates the server process group on EXIT/INT/TERM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL=""
ADAPTER=""
ADAPTER_NAME="warden_adapter"
ADAPTER_REVISION=""
SUITE=""
SEED=""
FRESH_SEED=""
FRESH_COUNT=""
SEEDS_SET="0"
EVAL_FILE_SET="0"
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
TOP_P=""
TOP_K=""
MAX_THINKING_TOKENS=""
ALLOW_FEW_SEEDS="0"
INCLUDE_EPISODES="0"
TOOL_CALL_PARSER=""
VLLM_LOG=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/eval_warden_v2.py}"
FALLBACK_SERVER="${FALLBACK_SERVER:-${SCRIPT_DIR}/hf_openai_fallback_server.py}"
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
  --adapter PATH            Optional LoRA adapter (repo or path) served on top of --model
  --suite NAME              Eval suite: "template_guard" runs template_guard/eval_template_guard_suite.py
                            (default eval file template_guard/eval_heldout.jsonl); default is eval_warden_v2.py
  --seeds LIST              Comma-separated eval seeds (default: 42,137,2026)
  --seed N                  Single eval seed (shorthand for --seeds N --allow-few-seeds; cannot be combined with --seeds)
  --eval-file PATH          Eval JSONL path (default: data_live/eval_heldout.jsonl)
  --fresh-seed N            Generate fresh procedural items from seed N and score them instead
  --fresh-count N           Number of fresh items for --fresh-seed (default: 64)
  --output-json PATH        Optional JSON report output path
  --max-tasks N             Optional task cap forwarded to eval_warden_v2.py
  --max-turns N             Optional turn cap forwarded to eval_warden_v2.py
  --max-tokens N            Optional token cap forwarded to eval_warden_v2.py
  --temperature FLOAT       Optional sampling temperature forwarded to eval_warden_v2.py
  --top-p FLOAT             Optional nucleus sampling top_p forwarded to evaluator
  --top-k INT               Optional top_k sampling parameter forwarded to evaluator
  --max-thinking-tokens N   Hard upper bound (<= 8192) on thinking/generation token budget
  --allow-few-seeds         Forward --allow-few-seeds to eval_warden_v2.py
  --include-episodes        Forward --include-episodes to eval_warden_v2.py
  --tool-call-parser NAME   Pass --enable-auto-tool-choice --tool-call-parser NAME to vllm
  --vllm-log PATH           Log file for server stdout/stderr
  -h, --help                Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--host|--port|--health-timeout|--workers|--adapter|--adapter-revision|--suite|--seeds|--seed|--eval-file|--fresh-seed|--fresh-count|\
    --output-json|--max-tasks|--max-turns|--max-tokens|--temperature|--top-p|--top-k|--max-thinking-tokens|--tool-call-parser|--vllm-log)
      if [[ $# -lt 2 ]]; then
        echo "Error: $1 needs a value." >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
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
    --adapter)
      ADAPTER="$2"
      shift 2
      ;;
    --adapter-revision)
      ADAPTER_REVISION="$2"
      shift 2
      ;;
    --suite)
      SUITE="$2"
      shift 2
      ;;
    --seeds)
      SEEDS="$2"
      SEEDS_SET="1"
      shift 2
      ;;
    --seed)
      SEED="$2"
      ALLOW_FEW_SEEDS="1"
      shift 2
      ;;
    --eval-file)
      EVAL_FILE="$2"
      EVAL_FILE_SET="1"
      shift 2
      ;;
    --fresh-seed)
      FRESH_SEED="$2"
      shift 2
      ;;
    --fresh-count)
      FRESH_COUNT="$2"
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
    --top-p)
      TOP_P="$2"
      shift 2
      ;;
    --top-k)
      TOP_K="$2"
      shift 2
      ;;
    --max-thinking-tokens)
      MAX_THINKING_TOKENS="$2"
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
if [[ -n "${MAX_THINKING_TOKENS}" ]]; then
  if [[ ! "${MAX_THINKING_TOKENS}" =~ ^[0-9]+$ ]] || (( MAX_THINKING_TOKENS > 8192 )); then
    echo "Error: --max-thinking-tokens must be an integer <= 8192, got '${MAX_THINKING_TOKENS}'." >&2
    exit 2
  fi
fi
if [[ -n "${MAX_TOKENS}" ]]; then
  if [[ ! "${MAX_TOKENS}" =~ ^[0-9]+$ ]] || (( MAX_TOKENS < 1 || MAX_TOKENS > 8192 )); then
    echo "Error: --max-tokens must be an integer in 1..8192, got '${MAX_TOKENS}'." >&2
    exit 2
  fi
fi

if [[ -n "${SEED}" && "${SEEDS_SET}" == "1" ]]; then
  echo "Error: pass either --seed or --seeds, not both." >&2
  exit 2
fi
if [[ -n "${FRESH_SEED}" && "${EVAL_FILE_SET}" == "1" ]]; then
  echo "Error: pass either --fresh-seed or --eval-file, not both." >&2
  exit 2
fi
if [[ -n "${FRESH_COUNT}" && -z "${FRESH_SEED}" ]]; then
  echo "Error: --fresh-count needs --fresh-seed." >&2
  exit 2
fi

case "${SUITE}" in
  "") ;;
  template_guard)
    EVAL_SCRIPT="${PKG_DIR}/template_guard/eval_template_guard_suite.py"
    if [[ "${EVAL_FILE_SET}" == "0" ]]; then
      EVAL_FILE="${PKG_DIR}/template_guard/eval_heldout.jsonl"
    fi
    if [[ -n "${MAX_TURNS}" || "${INCLUDE_EPISODES}" == "1" ]]; then
      echo "Error: --max-turns and --include-episodes are not supported with --suite template_guard." >&2
      exit 2
    fi
    ;;
  *)
    echo "Error: unknown --suite '${SUITE}' (expected template_guard)." >&2
    exit 2
    ;;
esac

EXTERNAL_VLLM_URL="${VLLM_SERVER_URL:-}"
EVAL_BASE_URL=""
EVAL_MODEL="${MODEL}"
TEMP_LOG_CREATED="0"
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
  if [[ "${TEMP_LOG_CREATED}" == "1" && "${exit_code}" -eq 0 && -n "${VLLM_LOG}" ]]; then
    rm -f "${VLLM_LOG}" 2>/dev/null || true
  fi
}

on_signal() {
  cleanup
  exit 143
}

trap cleanup EXIT
trap on_signal INT TERM

if [[ -n "${EXTERNAL_VLLM_URL}" ]]; then
  CLEAN_EXTERNAL_URL="${EXTERNAL_VLLM_URL%/}"
  if [[ "${CLEAN_EXTERNAL_URL}" == */v1 ]]; then
    EVAL_BASE_URL="${CLEAN_EXTERNAL_URL}"
  else
    EVAL_BASE_URL="${CLEAN_EXTERNAL_URL}/v1"
  fi
  if [[ -n "${ADAPTER}" ]]; then
    EVAL_MODEL="${ADAPTER}"
  fi
  echo "[run_vllm_and_eval] Honoring VLLM_SERVER_URL=${EVAL_BASE_URL}; skipping local server (--workers ${WORKERS})." >&2
else
  if [[ -z "${VLLM_LOG}" ]]; then
    VLLM_LOG="$(mktemp -t warden_vllm_XXXXXX.log)"
    TEMP_LOG_CREATED="1"
  fi

  read -r -a SERVER_PREFIX <<< "${VLLM_SERVE_CMD}"
  USING_FALLBACK="0"
  if [[ "${SERVER_PREFIX[0]}" == "vllm" ]] && ! command -v vllm >/dev/null 2>&1; then
    if [[ -f "${FALLBACK_SERVER}" ]]; then
      echo "[run_vllm_and_eval] 'vllm' not found on PATH; using transformers+peft fallback (${FALLBACK_SERVER})." >&2
      SERVER_PREFIX=("${PYTHON_BIN}" "${FALLBACK_SERVER}")
      USING_FALLBACK="1"
    else
      echo "[run_vllm_and_eval] Error: 'vllm' not found on PATH and fallback server missing at ${FALLBACK_SERVER}." >&2
      exit 1
    fi
  fi

  # Filter parser plugin flags whose plugin file is absent (e.g., /opt/gpt_oss_*_parser.py outside vllm-0.32.0).
  FILTERED_EXTRA_ARGS=()
  SKIP_TOOL_PARSER="0"
  SKIP_REASONING_PARSER="0"
  idx=0
  while [[ ${idx} -lt ${#EXTRA_VLLM_ARGS[@]} ]]; do
    arg="${EXTRA_VLLM_ARGS[${idx}]}"
    if [[ "${arg}" == "--tool-parser-plugin" && $((idx + 1)) -lt ${#EXTRA_VLLM_ARGS[@]} ]]; then
      plugin_path="${EXTRA_VLLM_ARGS[$((idx + 1))]}"
      if [[ ! -f "${plugin_path}" ]]; then
        echo "[run_vllm_and_eval] Skipping missing --tool-parser-plugin: ${plugin_path}" >&2
        SKIP_TOOL_PARSER="1"
        idx=$((idx + 2))
        continue
      fi
    elif [[ "${arg}" == "--reasoning-parser-plugin" && $((idx + 1)) -lt ${#EXTRA_VLLM_ARGS[@]} ]]; then
      plugin_path="${EXTRA_VLLM_ARGS[$((idx + 1))]}"
      if [[ ! -f "${plugin_path}" ]]; then
        echo "[run_vllm_and_eval] Skipping missing --reasoning-parser-plugin: ${plugin_path}" >&2
        SKIP_REASONING_PARSER="1"
        idx=$((idx + 2))
        continue
      fi
    fi
    FILTERED_EXTRA_ARGS+=("${arg}")
    idx=$((idx + 1))
  done

  FINAL_EXTRA_ARGS=()
  idx=0
  while [[ ${idx} -lt ${#FILTERED_EXTRA_ARGS[@]} ]]; do
    arg="${FILTERED_EXTRA_ARGS[${idx}]}"
    if [[ "${SKIP_REASONING_PARSER}" == "1" && "${arg}" == "--reasoning-parser" && $((idx + 1)) -lt ${#FILTERED_EXTRA_ARGS[@]} ]]; then
      echo "[run_vllm_and_eval] Skipping --reasoning-parser ${FILTERED_EXTRA_ARGS[$((idx + 1))]} because its plugin is absent." >&2
      idx=$((idx + 2))
      continue
    fi
    FINAL_EXTRA_ARGS+=("${arg}")
    idx=$((idx + 1))
  done

  SERVER_CMD=("${SERVER_PREFIX[@]}" "${MODEL}" --host "${HOST}" --port "${PORT}")
  if [[ -n "${ADAPTER}" ]]; then
    RESOLVED_ADAPTER="${ADAPTER}"
    if [[ -n "${ADAPTER_REVISION}" && ! -d "${ADAPTER}" ]]; then
      RESOLVED_ADAPTER="$("${PYTHON_BIN}" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2]))' "${ADAPTER}" "${ADAPTER_REVISION}")"
    fi
    SERVER_CMD+=(--enable-lora --max-lora-rank 128 --lora-modules "${ADAPTER_NAME}=${RESOLVED_ADAPTER}")
    EVAL_MODEL="${ADAPTER_NAME}"
  fi
  if [[ -n "${TOOL_CALL_PARSER}" && "${USING_FALLBACK}" == "0" ]]; then
    if [[ "${SKIP_TOOL_PARSER}" == "1" && "${TOOL_CALL_PARSER}" == "gpt_oss_text" ]]; then
      echo "[run_vllm_and_eval] Skipping --tool-call-parser ${TOOL_CALL_PARSER} because its plugin is absent." >&2
    else
      SERVER_CMD+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
    fi
  fi
  if [[ ${#FINAL_EXTRA_ARGS[@]} -gt 0 ]]; then
    SERVER_CMD+=("${FINAL_EXTRA_ARGS[@]}")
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
  while true; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[run_vllm_and_eval] Server exited before becoming healthy. Log tail:" >&2
      tail -n 40 "${VLLM_LOG}" >&2 || true
      exit 1
    fi
    if probe_health; then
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
  EVAL_BASE_URL="http://${HOST}:${PORT}/v1"
fi

if [[ "${SUITE}" == "template_guard" ]]; then
  # The suite scores whatever the server answers to; an adapter is selected by its served name.
  EVAL_CMD=("${PYTHON_BIN}" "${EVAL_SCRIPT}" --base-url "${EVAL_BASE_URL}" --model "${EVAL_MODEL}" --workers "${WORKERS}")
else
  EVAL_CMD=(
    "${PYTHON_BIN}" "${EVAL_SCRIPT}"
    --backend vllm
    --base-url "${EVAL_BASE_URL}"
    --model "${MODEL}"
    --workers "${WORKERS}"
  )
  if [[ -n "${ADAPTER}" ]]; then
    EVAL_CMD+=(--adapter "${EVAL_MODEL}")
  fi
fi
if [[ -n "${FRESH_SEED}" ]]; then
  EVAL_CMD+=(--fresh-seed "${FRESH_SEED}")
  if [[ -n "${FRESH_COUNT}" ]]; then
    EVAL_CMD+=(--fresh-count "${FRESH_COUNT}")
  fi
else
  EVAL_CMD+=(--eval-file "${EVAL_FILE}")
fi
if [[ -n "${SEED}" && "${SUITE}" == "template_guard" ]]; then
  EVAL_CMD+=(--seeds "${SEED}")
elif [[ -n "${SEED}" ]]; then
  EVAL_CMD+=(--seed "${SEED}")
else
  EVAL_CMD+=(--seeds "${SEEDS}")
fi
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
if [[ -n "${TOP_P}" ]]; then
  EVAL_CMD+=(--top-p "${TOP_P}")
fi
if [[ -n "${TOP_K}" ]]; then
  EVAL_CMD+=(--top-k "${TOP_K}")
fi
if [[ -n "${MAX_THINKING_TOKENS}" ]]; then
  EVAL_CMD+=(--max-thinking-tokens "${MAX_THINKING_TOKENS}")
fi
if [[ "${ALLOW_FEW_SEEDS}" == "1" && "${SUITE}" != "template_guard" ]]; then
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
