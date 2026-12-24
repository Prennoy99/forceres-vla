# Source this on the GPU server before any project command: `source scripts/server_env.sh`
#
# Layout: <root>/repo (this checkout), <root>/bin (uv), <root>/home (all caches, models, assets).
# HOME is redirected for this shell only, because LIBERO hardcodes ~/.cache/libero. Everything the
# project writes therefore stays under <root>, and removing <root> removes the project (D-020).
FORCERES_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export FORCERES_ROOT
export HOME="$FORCERES_ROOT/home"
export PATH="$FORCERES_ROOT/bin:$PATH"
unset XDG_CACHE_HOME XDG_DATA_HOME XDG_CONFIG_HOME HF_HOME
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$HOME"
# Use GPU 1 only, for compute and rendering; GPU 0 is left free. Override: FORCERES_GPU=0 source ...
export CUDA_VISIBLE_DEVICES="${FORCERES_GPU:-1}"
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"
export MUJOCO_GL=egl
