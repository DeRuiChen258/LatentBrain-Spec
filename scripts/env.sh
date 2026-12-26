#!/usr/bin/env bash
# Project-local environment helper for Decision-Making (World Model Brain).
# Source this file; it does not mutate global shell rc files.
DECISION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export DECISION_ROOT

export ACTION_RESEARCH_ROOT="${ACTION_RESEARCH_ROOT:-/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Action_research}"
export UNITREE_ACTION_ROOT="${UNITREE_ACTION_ROOT:-$ACTION_RESEARCH_ROOT/Action}"
export UNITREE_MODEL_DIR="${UNITREE_MODEL_DIR:-$UNITREE_ACTION_ROOT/Unitree_rl/assets/unitree_model}"
export VISUAL_ROOT="${VISUAL_ROOT:-/home/violet/WorkSpace/Code/Embedded_AI/Unitree/Visual_experiment/Visual}"
export UNITREE_DATA_ROOT="${UNITREE_DATA_ROOT:-/home/violet/WorkSpace/Data/Embodied_AI/Unitree_G1}"

# Prefer the verified IsaacLab3 + Newton/MJWarp + CUDA 13.0 + PyTorch 2.11 + h5py + pyarrow Python interpreter.
export DECISION_PYTHON="${DECISION_PYTHON:-/home/violet/WorkSpace/IDE/Physical_AI/unitree_rl_isaaclab3/bin/python}"
export UNITREE_RT_PYTHON="${UNITREE_RT_PYTHON:-/home/violet/WorkSpace/miniconda/envs/unitree_rt/bin/python}"

# Preload system libxml2 when OpenCV/Visual native libs are loaded in conda-derived runtimes.
if [ -f /usr/lib/x86_64-linux-gnu/libxml2.so.16 ]; then
  export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}/usr/lib/x86_64-linux-gnu/libxml2.so.16"
fi

# Cache downloaded models inside the designated Data root by default.
export HF_HOME="${HF_HOME:-$UNITREE_DATA_ROOT/pretrained_models/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$UNITREE_DATA_ROOT/pretrained_models/torch_cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

export PYTHONPATH="$DECISION_ROOT:$VISUAL_ROOT/build:$VISUAL_ROOT/python:$UNITREE_ACTION_ROOT/Unitree_rl/unitree_rl_lab/source/unitree_rl_lab:$ACTION_RESEARCH_ROOT/WBC/Whole_body_control/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
