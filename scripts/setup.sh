#!/usr/bin/env bash
# Install Python deps and compile GroundingDINO from third_party/.
# Run after: conda activate <env>
# Usage (from repo root):
#   bash scripts/setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "ERROR: activate the conda env first." >&2
  exit 1
fi

GDINO_DIR="${ROOT}/third_party/OvSGTR/GroundingDINO"
if [[ ! -f "${GDINO_DIR}/setup.py" ]]; then
  echo "ERROR: missing ${GDINO_DIR}/setup.py" >&2
  exit 1
fi

CUSPARSE_H=""
for _inc in \
  "${CONDA_PREFIX}/include" \
  "${CONDA_PREFIX}/targets/x86_64-linux/include"
do
  if [[ -f "${_inc}/cusparse.h" ]]; then
    CUSPARSE_H="${_inc}/cusparse.h"
    export CPATH="${_inc}${CPATH:+:${CPATH}}"
    export CPLUS_INCLUDE_PATH="${_inc}${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
    break
  fi
done
if [[ -z "${CUSPARSE_H}" ]]; then
  echo "ERROR: cusparse.h not found under ${CONDA_PREFIX}." >&2
  echo "Install CUDA 11.8 library headers, then rerun:" >&2
  echo "  conda install -y -c nvidia cuda-libraries-dev=11.8 cuda-driver-dev=11.8" >&2
  exit 1
fi
echo "using ${CUSPARSE_H}"

export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

# CUDA 11.8 nvcc cannot parse Ubuntu 24.04 glibc headers via gcc 13
# (_Float32). Use system gcc-11 as the host compiler. Do NOT install
# conda gcc_linux-64=11.2: it pulls binutils 2.36, which cannot link
# Ubuntu 24.04 glibc (RELR in libm).
if command -v g++-11 >/dev/null 2>&1; then
  export CC="$(command -v gcc-11)"
  export CXX="$(command -v g++-11)"
  export CUDAHOSTCXX="${CXX}"
else
  echo "ERROR: g++-11 not found. CUDA 11.8 needs gcc 11 on this OS:" >&2
  echo "  sudo apt-get install -y gcc-11 g++-11" >&2
  exit 1
fi

# conda python injects -B $CONDA_PREFIX/compiler_compat. If that ld is
# older than ~2.42 it cannot link Ubuntu 24.04. Prefer system ld.
if [[ -x /usr/bin/ld && -d "${CONDA_PREFIX}/compiler_compat" ]]; then
  ln -sfn /usr/bin/ld "${CONDA_PREFIX}/compiler_compat/ld"
fi

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "host gcc: $(${CC} --version | head -1)"

pip install -r "${ROOT}/requirements.txt"
rm -rf "${GDINO_DIR}/build" "${GDINO_DIR}/groundingdino.egg-info"
pip install -e "${GDINO_DIR}" --no-build-isolation

python - <<'PY'
import torch
import groundingdino
from pathlib import Path
import sys
sys.path.insert(0, str(Path("third_party/OvSGTR").resolve()))
import util.box_ops
print("ok", torch.__version__, groundingdino.__file__, util.box_ops.__file__)
PY
