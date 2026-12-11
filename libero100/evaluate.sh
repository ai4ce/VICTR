#!/bin/bash
# Evaluation of the three Table III pi0.5 policies on 30 unseen tasks.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-${ROOT_DIR}/libero100/local}"
OPENPI_DIR="${WORK_DIR}/repos/openpi"
RICL_DIR="${WORK_DIR}/repos/ricl_openpi"
CONFIG_NAME="${CONFIG_NAME:?Use run.py evaluate to select a policy}"
case "${CONFIG_NAME}" in
  pi05_libero100_seed123) SUFFIX="baseline"; CORPUS_SUFFIX="dino_v2"; NEEDS_PROGRESS=0 ;;
  pi05_ricl_libero100_dino_k1_no_action_interpolation) SUFFIX="ricl_dino"; CORPUS_SUFFIX="dino_v2"; NEEDS_PROGRESS=0 ;;
  pi05_victr_libero100_dino_progress_k1_4gpu) SUFFIX="dino_progress"; CORPUS_SUFFIX="dino_progress"; NEEDS_PROGRESS=1 ;;
  *) echo "Unsupported LIBERO VICTR/RICL config: ${CONFIG_NAME}" >&2; exit 2 ;;
esac
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set the full checkpoint directory}"
DEFAULT_CORPUS="${WORK_DIR}/processed/victr_libero100_70_30_${CORPUS_SUFFIX}"
CORPUS_DIR="${CORPUS_DIR:-${DEFAULT_CORPUS}}"
VFE_CHECKPOINT="${VFE_CHECKPOINT:-${WORK_DIR}/checkpoints/vfe/checkpoint_step_30000.pt}"
OUTPUT_DIR="${OUTPUT_DIR:?Set a new output directory}"
GPU_IDS="${GPU_IDS:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
NUM_CLIENTS="${NUM_CLIENTS:-4}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
VFE_CONTEXT_DEMO_INDEX="${VFE_CONTEXT_DEMO_INDEX:-0}"
VFE_HISTORY_OFFSETS="${VFE_HISTORY_OFFSETS:-0}"
CPU_THREADS_PER_PROCESS="${CPU_THREADS_PER_PROCESS:-2}"

if [[ ! -f "${CHECKPOINT_DIR}/_CHECKPOINT_METADATA" ]]; then
  echo "Missing or incomplete VICTR checkpoint: ${CHECKPOINT_DIR}" >&2
  exit 2
fi
if [[ ! -f "${CORPUS_DIR}/metadata.json" ]]; then
  echo "Missing VICTR corpus metadata: ${CORPUS_DIR}/metadata.json" >&2
  exit 2
fi
if [[ "${NEEDS_PROGRESS}" == "1" && ! -f "${VFE_CHECKPOINT}" ]]; then
  echo "Missing VFE checkpoint: ${VFE_CHECKPOINT}" >&2
  exit 2
fi
if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ && "${NUM_CLIENTS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_GPUS and NUM_CLIENTS must be positive integers." >&2
  exit 2
fi
if (( NUM_GPUS > NUM_CLIENTS || NUM_CLIENTS % NUM_GPUS != 0 )); then
  echo "NUM_CLIENTS must be divisible by NUM_GPUS and at least as large." >&2
  exit 2
fi
if ! [[ "${NUM_TRIALS_PER_TASK}" =~ ^[1-9][0-9]*$ ]] || (( NUM_TRIALS_PER_TASK > 50 )); then
  echo "NUM_TRIALS_PER_TASK must be in [1, 50]." >&2
  exit 2
fi
if [[ "${SAVE_VIDEOS}" != "0" && "${SAVE_VIDEOS}" != "1" ]]; then
  echo "SAVE_VIDEOS must be 0 or 1." >&2
  exit 2
fi

IFS=',' read -r -a EVAL_GPU_IDS <<<"${GPU_IDS}"
IFS=',' read -r -a CLIENT_GPU_IDS <<<"${CLIENT_RENDER_GPU_IDS:-${GPU_IDS}}"
if (( ${#EVAL_GPU_IDS[@]} != NUM_GPUS )); then
  echo "GPU_IDS=${GPU_IDS@Q} exposes ${#EVAL_GPU_IDS[@]} devices, expected NUM_GPUS=${NUM_GPUS}." >&2
  exit 2
fi

if [[ -e "${OUTPUT_DIR}/metrics.json" ]]; then
  echo "Evaluation already complete: ${OUTPUT_DIR}/metrics.json"
  exit 0
fi

mkdir -p "${OUTPUT_DIR}/shards" "${OUTPUT_DIR}/numba_cache" "${OUTPUT_DIR}/matplotlib_cache"
OPENPI_PYTHON="${OPENPI_PYTHON:-${OPENPI_DIR}/.venv/bin/python}"
LIBERO_PYTHON="${LIBERO_PYTHON:?Set LIBERO_PYTHON to the LIBERO client environment Python}"
VFE_PYTHON="${VFE_PYTHON:?Set VFE_PYTHON to the IC-VFE environment Python}"

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${ROOT_DIR}/.cache/openpi}"
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${CPU_THREADS_PER_PROCESS}"
export MUJOCO_GL=egl
export NUMBA_CACHE_DIR="${OUTPUT_DIR}/numba_cache"
export MPLCONFIGDIR="${OUTPUT_DIR}/matplotlib_cache"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"

free_port() {
  "${OPENPI_PYTHON}" -c \
    'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

VFE_PORT="$(free_port)"
SERVER_PORTS=()
for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
  while true; do
    candidate="$(free_port)"
    [[ "${candidate}" != "${VFE_PORT}" ]] || continue
    duplicate=0
    for port in "${SERVER_PORTS[@]}"; do
      [[ "${candidate}" != "${port}" ]] || duplicate=1
    done
    [[ "${duplicate}" == "0" ]] && break
  done
  SERVER_PORTS+=("${candidate}")
done

VFE_SERVER_PID=""
SERVER_PIDS=()
SERVER_LOGS=()
CLIENT_PIDS=()
cleanup() {
  for pid in "${CLIENT_PIDS[@]}" "${SERVER_PIDS[@]}" "${VFE_SERVER_PID}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${CLIENT_PIDS[@]}" "${SERVER_PIDS[@]}" "${VFE_SERVER_PID}"; do
    [[ -z "${pid}" ]] || wait "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

VFE_SERVER_LOG="${OUTPUT_DIR}/vfe_progress_server.log"
if [[ "${NEEDS_PROGRESS}" == "1" ]]; then
(
  export CUDA_VISIBLE_DEVICES="${EVAL_GPU_IDS[0]}"
  exec "${VFE_PYTHON}" "${ROOT_DIR}/scripts/serve_vfe_progress.py" \
    --checkpoint "${VFE_CHECKPOINT}" \
    --host 127.0.0.1 \
    --port "${VFE_PORT}" \
    --device cuda \
    --context-demo-index "${VFE_CONTEXT_DEMO_INDEX}" \
    --data-split-config "${WORK_DIR}/vfe_data_splits.json" \
    --vfe-config "${ROOT_DIR}/libero100/vfe_presets.json"
) >"${VFE_SERVER_LOG}" 2>&1 &
VFE_SERVER_PID=$!

echo "Waiting for VFE progress server on 127.0.0.1:${VFE_PORT}"
vfe_ready=0
for _ in {1..180}; do
  if ! kill -0 "${VFE_SERVER_PID}" 2>/dev/null; then
    echo "VFE progress server exited. See ${VFE_SERVER_LOG}" >&2
    wait "${VFE_SERVER_PID}" || true
    exit 1
  fi
  if "${OPENPI_PYTHON}" -c \
    "from openpi.policies.vfe_progress_client import VfeProgressClient; assert VfeProgressClient('127.0.0.1', ${VFE_PORT}, 2).health()" \
    2>/dev/null; then
    vfe_ready=1
    break
  fi
  sleep 5
done
if [[ "${vfe_ready}" != "1" ]]; then
  echo "Timed out waiting for VFE progress server. See ${VFE_SERVER_LOG}" >&2
  exit 1
fi
fi

cd "${OPENPI_DIR}"
for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
  gpu_id="${EVAL_GPU_IDS[gpu_index]}"
  server_port="${SERVER_PORTS[gpu_index]}"
  server_log="${OUTPUT_DIR}/policy_server_gpu_$(printf '%02d' "${gpu_index}").log"
  (
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    if [[ "${SUFFIX}" == "baseline" ]]; then
      exec "${OPENPI_PYTHON}" "${ROOT_DIR}/libero100/serve_baseline.py" \
        --checkpoint-dir "${CHECKPOINT_DIR}" --port "${server_port}"
    fi
    exec "${OPENPI_PYTHON}" scripts/serve_policy_libero_victr.py \
      --config "${CONFIG_NAME}" \
      --checkpoint-dir "${CHECKPOINT_DIR}" \
      --corpus-dir "${CORPUS_DIR}" \
      --port "${server_port}" \
      --vfe-host 127.0.0.1 \
      --vfe-port "${VFE_PORT}"
  ) >"${server_log}" 2>&1 &
  SERVER_PIDS+=("$!")
  SERVER_LOGS+=("${server_log}")
  echo "Started VICTR policy server GPU ${gpu_id}, port ${server_port}, pid ${SERVER_PIDS[-1]}"
done

for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
  server_pid="${SERVER_PIDS[gpu_index]}"
  server_port="${SERVER_PORTS[gpu_index]}"
  server_log="${SERVER_LOGS[gpu_index]}"
  ready=0
  for _ in {1..180}; do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      echo "VICTR server GPU slot ${gpu_index} exited. See ${server_log}" >&2
      wait "${server_pid}" || true
      exit 1
    fi
    if "${OPENPI_PYTHON}" -c \
      "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${server_port}/healthz', timeout=1).read()" \
      >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 5
  done
  if [[ "${ready}" != "1" ]]; then
    echo "Timed out waiting for VICTR server GPU slot ${gpu_index}. See ${server_log}" >&2
    exit 1
  fi
done

export PYTHONPATH="${OPENPI_DIR}/packages/openpi-client/src:${WORK_DIR}/repos/LIBERO:${PYTHONPATH:-}"
IFS=',' read -r -a VFE_HISTORY_OFFSET_ARGS <<<"${VFE_HISTORY_OFFSETS}"

echo "Evaluation: 30 unseen tasks x ${NUM_TRIALS_PER_TASK} rollouts, ${NUM_CLIENTS} clients, GPUs ${GPU_IDS}"
echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "VICTR corpus: ${CORPUS_DIR}"
echo "VFE checkpoint: ${VFE_CHECKPOINT}"
echo "Output: ${OUTPUT_DIR}"

cd "${RICL_DIR}"
for ((shard_index = 0; shard_index < NUM_CLIENTS; shard_index++)); do
  server_index=$((shard_index % NUM_GPUS))
  gpu_id="${EVAL_GPU_IDS[server_index]}"
  render_gpu_id="${CLIENT_GPU_IDS[shard_index % ${#CLIENT_GPU_IDS[@]}]}"
  server_port="${SERVER_PORTS[server_index]}"
  shard_name="$(printf 'shard_%02d_of_%02d' "${shard_index}" "${NUM_CLIENTS}")"
  shard_dir="${OUTPUT_DIR}/shards/${shard_name}"
  mkdir -p "${shard_dir}/numba_cache" "${shard_dir}/matplotlib_cache"
  CLIENT_SCRIPT="${RICL_DIR}/examples/libero/main_ricl.py"
  [[ "${SUFFIX}" != "baseline" ]] || CLIENT_SCRIPT="${OPENPI_DIR}/examples/libero/main_libero100.py"
  args=(
    --host 127.0.0.1
    --port "${server_port}"
    --corpus-dir "${CORPUS_DIR}"
    --task-suite-name libero_100
    --task-split unseen
    --num-task-shards "${NUM_CLIENTS}"
    --task-shard-index "${shard_index}"
    --num-trials-per-task "${NUM_TRIALS_PER_TASK}"
    --checkpoint-dir "${CHECKPOINT_DIR}"
    --metrics-path "${shard_dir}/metrics.json"
    --video-out-path "${shard_dir}/videos"
  )
  [[ "${SUFFIX}" == "baseline" ]] || args+=(--vfe-history-offsets "${VFE_HISTORY_OFFSET_ARGS[@]}")
  [[ "${SAVE_VIDEOS}" == "1" ]] || args+=(--no-save-videos)
  (
    export CUDA_VISIBLE_DEVICES="${render_gpu_id}"
    unset MUJOCO_EGL_DEVICE_ID LIBGL_ALWAYS_SOFTWARE __EGL_VENDOR_LIBRARY_FILENAMES MESA_SHADER_CACHE_DIR
    export NUMBA_CACHE_DIR="${shard_dir}/numba_cache"
    export MPLCONFIGDIR="${shard_dir}/matplotlib_cache"
    exec "${LIBERO_PYTHON}" "${CLIENT_SCRIPT}" "${args[@]}"
  ) >"${shard_dir}/client.log" 2>&1 &
  CLIENT_PIDS+=("$!")
  echo "Started ${shard_name}: policy GPU ${gpu_id}, render GPU ${render_gpu_id}, port ${server_port}, pid ${CLIENT_PIDS[-1]}"
done

ACTIVE_CLIENT_PIDS=("${CLIENT_PIDS[@]}")
while (( ${#ACTIVE_CLIENT_PIDS[@]} > 0 )); do
  completed_pid=""
  if wait -n -p completed_pid "${ACTIVE_CLIENT_PIDS[@]}"; then
    status=0
  else
    status=$?
  fi
  remaining=()
  for pid in "${ACTIVE_CLIENT_PIDS[@]}"; do
    [[ "${pid}" == "${completed_pid}" ]] || remaining+=("${pid}")
  done
  ACTIVE_CLIENT_PIDS=("${remaining[@]}")
  if [[ "${status}" != "0" ]]; then
    echo "Client ${completed_pid} failed with exit code ${status}; see shard logs." >&2
    exit "${status}"
  fi
  echo "Client ${completed_pid} completed"
done

"${LIBERO_PYTHON}" examples/libero/merge_ricl_metrics.py \
  --shards-dir "${OUTPUT_DIR}/shards" \
  --num-shards "${NUM_CLIENTS}" \
  --output-path "${OUTPUT_DIR}/metrics.json"

echo "VICTR evaluation finished at $(date)"
