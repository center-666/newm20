#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
isaac_lab_root="${ISAAC_LAB_ROOT:-/mnt/afs2/zxmulu/isaac/IsaacLab-2.3.2}"
isaac_sim_root="${ISAAC_SIM_ROOT:-/mnt/afs2/zxmulu/isaac/isaac-sim-5.1.0}"
export ISAACSIM_PATH="$isaac_sim_root"
export ISAACSIM_PYTHON_EXE="$isaac_sim_root/python.sh"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/m20_single_teacher_mpl}"
if [[ ! -f "$isaac_lab_root/isaaclab.sh" ]]; then
    echo "Missing Isaac Lab launcher: $isaac_lab_root/isaaclab.sh" >&2
    exit 2
fi
if [[ ! -d "$isaac_sim_root" ]]; then
    echo "Missing Isaac Sim directory: $isaac_sim_root" >&2
    exit 2
fi
cd "$task_dir"
arguments=(--headless --num_envs "${NUM_ENVS:-1024}" --seed "${SEED:-45}"
    --max_iterations "${MAX_ITERATIONS:-30000}")
if [[ -n "${M20_SOURCE_ROOT:-}" ]]; then arguments+=(--source_root "$M20_SOURCE_ROOT"); fi
if [[ -n "${M20_ASSETS_DIR:-}" ]]; then arguments+=(--assets_dir "$M20_ASSETS_DIR"); fi
if [[ -n "${TEACHER_LOG_ROOT:-}" ]]; then arguments+=(--log_root "$TEACHER_LOG_ROOT"); fi
if [[ -n "${PYTHON_BIN:-}" ]]; then
    exec "$PYTHON_BIN" "$task_dir/train.py" "${arguments[@]}" "$@"
else
    exec bash "$isaac_lab_root/isaaclab.sh" -p "$task_dir/train.py" "${arguments[@]}" "$@"
fi
