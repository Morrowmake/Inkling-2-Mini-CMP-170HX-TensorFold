# shellcheck shell=bash disable=SC2034
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Shared settings for start.sh, stop.sh and scripts/*.sh (1x CMP 170HX, 64 GB, sm_80).
# A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never executed)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Model checkpoint (mounted read-only at /models/ink).
MODEL_REPO="${MODEL_REPO:-Morrowmake/Inkling-2-Mini-FITQ-4.70bpw-Morrowmake}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini-FITQ-4.70bpw}"
MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini (FITQ 4.70 bpw)}"
MODEL_FILE="${MODEL_FILE:-Inkling-2-Mini-FITQ-4.70bpw-Morrowmake.fitq}"
MODEL_SHA256="${MODEL_SHA256:-67a75a4c9c4ee2aab679fe1f2a107a815f22bd65a647bfd1c53951f13a0713be}"
MODEL_MOUNT=/models/ink
MODEL_FETCH="${MODEL_FETCH:-1}"
QUANT_LABEL="FITQ 4.70 bpw (15.90 GB)"
CKPT_GIB=16

# Standalone DFlash2 drafter (mounted read-only at /models/draft).
DRAFTS="${DRAFTS:-1}"
DRAFTER_REPO="${DRAFTER_REPO:-Morrowmake/Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake}"
DRAFTER_REV="${DRAFTER_REV:-main}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Inkling-2-Mini-DFlash2-FITQ-6.00bpw}"
DRAFTER_FILE="${DRAFTER_FILE:-Inkling-2-Mini-DFlash2-FITQ-6.00bpw-Morrowmake.fitq}"
DRAFTER_SHA256="${DRAFTER_SHA256:-942a53764d880b814fb580e489b775b8f4a48681c24842ae89c12ea96e34b6c7}"
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"
drafts_label() { if [[ "$DRAFTS" == 1 ]]; then echo DFlash2; else echo off; fi; }

# Optional Target-PHOTON compact INT8 KV sidecar (mounted read-only at /models/photon).
# One 6.13 MiB C=8 sidecar supports both selectable profiles (0% impact when TARGET_PHOTON=off):
#   off      = stock full INT8 global KV (default; 8 x 256K / 2 x 1M on 64 GB)
#   lossless = 3/8 global visits compressed (L11 passes 1-3; 12 x 256K / 3 x 1M on 64 GB, 100% 248K gate)
#   balanced = 4/8 global visits compressed (visits 17,23,35,41; 15 x 256K / 4 x 1M on 64 GB, 93.5% 248K gate)
TARGET_PHOTON="${TARGET_PHOTON:-off}"
TARGET_PHOTON="${TARGET_PHOTON,,}"
TARGET_PHOTON_REPO="${TARGET_PHOTON_REPO:-cambash23/Inkling-2-Mini-Target-PHOTON-C8}"
TARGET_PHOTON_REV="${TARGET_PHOTON_REV:-main}"
TARGET_PHOTON_DIR="${TARGET_PHOTON_DIR:-$HOME/models/hf/Inkling-2-Mini-Target-PHOTON-C8}"
TARGET_PHOTON_FILE="${TARGET_PHOTON_FILE:-inkling2_mini_target_photon_c8.tpkv}"
TARGET_PHOTON_SHA256="${TARGET_PHOTON_SHA256:-604e1f9e7082c913cb78cb0f27eeaa81f452740faa63398e79a146d5e4d86fc9}"
TARGET_PHOTON_MOUNT=/models/photon
TARGET_PHOTON_FETCH="${TARGET_PHOTON_FETCH:-1}"
kv_label() {
  if [[ "$KV_DTYPE" == int8 && "$TARGET_PHOTON" != off ]]; then
    echo "int8 (Target-PHOTON $TARGET_PHOTON)"
  else
    echo "$KV_DTYPE"
  fi
}

# GPU selection and CUDA architecture (CMP 170HX / A100: GA100, sm_80, 64-80 GB HBM2e).
GPU_ID="${GPU_ID:-0}"
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
SM="${SM:-80}"
GPU_LABEL="${GPU_LABEL:-CMP 170HX}"
ZIG_CPU="${ZIG_CPU:-x86_64_v3}"

# Pinned upstream TensorFold 1.3.7 + patches/*.patch.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-420bd93fbec9b019e5c3b3f3b317e9169892e963}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
HOST_ARCH="$(uname -m)"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *) echo "unsupported host architecture: $HOST_ARCH" >&2; exit 1 ;;
esac
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
IMAGE="${IMAGE:-tensorfold-fitq:${TF_REF:0:7}-sm${SM}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF sm-$SM cpu-$ZIG_CPU zig-$ZIG_VERSION-$ZIG_ARCH-$ZIG_SHA256 $BUILD_BASE_IMAGE $RUNTIME_BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-mini-170hx-tf}"

# Serving defaults: 8 x 256K int8 KV + ~8.6 GiB GPU prompt cache on 64 GB HBM (fused FITQ prefill, 0 GiB shadow cache).
SERVED_NAME="${SERVED_NAME:-inkling2-mini}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-8}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
KV_DTYPE="${KV_DTYPE:-int8}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
VISION="${VISION:-0}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-}"

export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-1}"

# 14.81 GiB target + 0.48 GiB DFlash2 + ~1.7 GiB CUDA/runtime scratch (~17 GiB; fused FITQ prefill uses 0 GiB shadow cache).
# Inkling-2-Mini KV cache bytes/token:
#   bf16 = 32,768 B/tok + 256 MiB fixed; int8 = 16,896 B/tok + 256 MiB fixed;
#   int8 + Target-PHOTON lossless = 11,180 B/tok + 536 MiB fixed (3,331 MiB @ 256K, 11,716 MiB @ 1M);
#   int8 + Target-PHOTON balanced = 9,360 B/tok + 544 MiB fixed (2,884 MiB @ 256K, 9,904 MiB @ 1M).
WEIGHTS_GIB="${WEIGHTS_GIB:-17}"
kv_mib() {
  local ctx=${1:-$CONTEXT} per=32768 fixed=256
  if [[ "$KV_DTYPE" == int8 ]]; then
    case "$TARGET_PHOTON" in
      lossless) per=11180; fixed=536 ;;
      balanced) per=9360;  fixed=544 ;;
      *)        per=16896; fixed=256 ;;
    esac
  fi
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  echo $(( (per * ctx + 1048575) / 1048576 + fixed ))
}
mem_need_gib() {
  local ctx=${1:-$CONTEXT} par=${2:-$PARALLEL}
  [[ "$par" =~ ^[0-9]+$ ]] || par=$PARALLEL
  echo $(( WEIGHTS_GIB + (par * $(kv_mib "$ctx") + 1023) / 1024 + MEM_SLACK_GIB + MEM_FLOOR_GIB ))
}
MEM_SLACK_GIB="${MEM_SLACK_GIB:-2}"
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
HOST_MEM_FLOOR_GIB="${HOST_MEM_FLOOR_GIB:-8}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-fitq}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/inkling2-mini-170hx-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-fitq/logs/inkling2-mini-170hx}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-15}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# Size and mtime of the weight files: a change makes prepare.sh re-verify SHA-256.
weights_stamp() {
  local f out=""
  local -a files=("$MODEL_DIR/$MODEL_FILE")
  [[ "$DRAFTS" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_FILE")
  [[ "$TARGET_PHOTON" != off ]] && files+=("$TARGET_PHOTON_DIR/$TARGET_PHOTON_FILE")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR drafts=$DRAFTS photon=$TARGET_PHOTON $(weights_stamp)image=$label patches=$(image_hash)"
}
