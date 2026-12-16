# Source from the repository root: sets the Python path and the runtime defaults of the organic model.
#   CKPT_DIR : directory holding the files of checkpoints.json under their 'filename'
#   PY       : Python interpreter of the environment in ENVIRONMENT.md
#   M1_MODEL : key of the organic model's checkpoint in checkpoints.json (default m1_joint_6k; m1pt_joint for the
#              fine-tuned model); sets M1_CKPT
#   M1_J_GRID: another learned J grid file for the selected checkpoint (optional)
# M1_CKPT and MLES_J_GRID are fixed when this file is sourced: after changing M1_MODEL, source it again, or the run
# keeps the previous model's J grid (no error, but wrong results).
: "${CKPT_DIR:?set CKPT_DIR to the directory with the checkpoints}"
: "${PY:=python}"
export PYTHONPATH=$PWD:$PWD/third_party/equiformer_v3${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
# Checkpoint of the organic model; it holds its learned Coulomb grid.
: "${M1_MODEL:=m1_joint_6k}"
export M1_MODEL M1_CKPT=$CKPT_DIR/$M1_MODEL.pt
export MLES_J_GRID=${M1_J_GRID:-$M1_CKPT} MLES_ML_J=0
export NAO_EQUIFORMER_TARGET_CHUNK_NODES=64 NAO_EQUIFORMER_CHECKPOINT_BLOCKS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Near-null overlap treatment: the smooth metric of scripts/smooth_metric.py (organic model from 30 atoms on,
# transition-metal model at every size), which keeps energies smooth and forces exact.
cache=${TMPDIR:-/tmp}/fock-test-suite-cache-${SLURM_JOB_ID:-$$}
export CUPY_CACHE_DIR=$cache/cupy TRITON_CACHE_DIR=$cache/triton TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
       XDG_CACHE_HOME=$cache/xdg CUDA_CACHE_PATH=$cache/cuda
mkdir -p "$CUPY_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
