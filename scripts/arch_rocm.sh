#!/usr/bin/env bash
# Single-command Arch Linux + AMD Radeon AI PRO R9700 (gfx1201, ROCm 7.2) launcher.
#
# Global context:
#   Works identically when invoked from bash, zsh, OR fish shell (`./scripts/arch_rocm.sh <cmd>`).
#   Automatically applies safe ROCm 7.2 / gfx1201 defaults on every invocation (`unset LD_LIBRARY_PATH`,
#   `/opt/rocm/bin` on PATH, `UV_NO_SYNC=1`, `QUANTIZE_4BIT=1` default for exact QLoRA parity,
#   `USE_HUB_KERNELS=0`, single-card `HIP_VISIBLE_DEVICES`) and runs `.venv/bin/python` directly
#   so `uv.lock` (pinned to NVIDIA cu128) NEVER overwrites ROCm PyTorch.
#
# Usage:
#   ./scripts/arch_rocm.sh install [--skip-pacman] [--skip-verify] [--force-env]
#   ./scripts/arch_rocm.sh gpus
#   ./scripts/arch_rocm.sh verify
#   ./scripts/arch_rocm.sh download [all|nanachi|nanachi-abliterated|pinkie|pinkie-abliterated]
#   ./scripts/arch_rocm.sh dashboard [--download all] [--host 127.0.0.1] [--port 8765]
#   ./scripts/arch_rocm.sh chat [nanachi|nanachi-abliterated|pinkie|pinkie-abliterated|b1-nanachi|b1|b0|--list]
#   ./scripts/arch_rocm.sh prepare-data
#   ./scripts/arch_rocm.sh eval-nanachi [--publish]
#   ./scripts/arch_rocm.sh reproduce-pinkie [--skip-train] [--publish]
#   ./scripts/arch_rocm.sh test
#   ./scripts/arch_rocm.sh reports
#   ./scripts/arch_rocm.sh pipeline <raw src.pipeline args...>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Load non-empty KEY=VALUE defaults from `.env` without overriding explicit caller env vars.
load_dotenv_defaults() {
  local env_file="${REPO_ROOT}/.env"
  [[ -f "${env_file}" ]] || return 0
  while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
    local line="${raw_line%$'\r'}"
    [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# || "${line}" != *"="* ]] && continue
    local key="${line%%=*}"
    local val="${line#*=}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ -z "${key}" || ! "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && continue
    if [[ -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < "${env_file}"
}

# Apply safe Arch Linux ROCm 7.2 + RDNA 4 (gfx1201) runtime environment once per invocation.
setup_rocm_env() {
  # CRITICAL: Official PyTorch rocm7.2 pip wheels bundle their own ROCm runtime libs inside torch/lib;
  # exporting LD_LIBRARY_PATH=/opt/rocm/lib causes ABI crashes against rolling Arch system ROCm.
  unset LD_LIBRARY_PATH
  if [[ -d "/opt/rocm/bin" ]]; then
    export PATH="/opt/rocm/bin:${PATH}"
  fi
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
  export AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1201}"
  export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1201}"
  export UV_NO_SYNC=1
  export QUANTIZE_4BIT="${QUANTIZE_4BIT:-1}"
  export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"
  export INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-32}"
  # Pin single-GPU jobs to one R9700 card unless caller explicitly set HIP_VISIBLE_DEVICES
  # (never set both ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES to the same non-zero index).
  if [[ -z "${HIP_VISIBLE_DEVICES+x}" && -z "${ROCR_VISIBLE_DEVICES+x}" ]]; then
    export HIP_VISIBLE_DEVICES=0
  fi
}

cmd_install() {
  local skip_pacman=0
  local skip_verify=0
  local force_env=0
  for arg in "$@"; do
    case "${arg}" in
      --skip-pacman) skip_pacman=1 ;;
      --skip-verify) skip_verify=1 ;;
      --force-env) force_env=1 ;;
      -h|--help)
        echo "Usage: ./scripts/arch_rocm.sh install [--skip-pacman] [--skip-verify] [--force-env]"
        return 0
        ;;
      *)
        echo "Unknown install flag: ${arg}" >&2
        return 2
        ;;
    esac
  done

  local added_groups=0
  if [[ "${skip_pacman}" -eq 0 ]]; then
    echo "==> [1/5] Installing Arch Linux prerequisites & ROCm runtime via pacman..."
    sudo pacman -S --needed git uv python hip-runtime-amd rocminfo rocm-smi-lib
    local cur_groups
    cur_groups="$(id -nG "${USER}" || true)"
    if [[ " ${cur_groups} " != *" render "* || " ${cur_groups} " != *" video "* ]]; then
      sudo usermod -aG render,video "${USER}"
      added_groups=1
    fi
    if [[ -f "/usr/share/libdrm/amdgpu.ids" && ! -e "/opt/amdgpu/share/libdrm/amdgpu.ids" ]]; then
      echo "==> Creating /opt/amdgpu/share/libdrm/amdgpu.ids symlink for PyTorch ROCm wheels..."
      sudo mkdir -p /opt/amdgpu/share/libdrm
      sudo ln -sf /usr/share/libdrm/amdgpu.ids /opt/amdgpu/share/libdrm/amdgpu.ids
    fi
  else
    echo "==> [1/5] Skipping pacman/group setup (--skip-pacman)."
  fi

  echo "==> [2/5] Creating Python 3.12 venv + official ROCm 7.2 PyTorch (zero CUDA/nvidia bloat)..."
  uv venv --python 3.12
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/rocm7.2 "torch>=2.11.0"
  .venv/bin/python -c "import tomllib; print('\n'.join(d for d in tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'] if not d.startswith('torch')))" \
    | uv pip install --python .venv/bin/python -r -

  echo "==> [3/5] Pre-creating ~/AI storage directories & POSIX .env..."
  local env_flags=()
  [[ "${force_env}" -eq 1 ]] && env_flags+=(--force)
  .venv/bin/python scripts/manage.py setup-env --quantize-4bit "${QUANTIZE_4BIT:-1}" "${env_flags[@]}"

  load_dotenv_defaults
  setup_rocm_env

  echo "==> [4/5] Inspecting all PyTorch-visible GPUs (unfiltered)..."
  .venv/bin/python scripts/manage.py gpus || true

  if [[ "${added_groups}" -eq 1 ]]; then
    echo ""
    echo "NOTE: Added '${USER}' to 'render,video' groups. Log out and back in once so /dev/kfd permissions apply,"
    echo "      then run: ./scripts/arch_rocm.sh verify"
  fi

  if [[ "${skip_verify}" -eq 0 ]]; then
    echo "==> [5/5] Running verification (pinned GPU, bitsandbytes, CPU tests, build_all)..."
    if [[ "${added_groups}" -eq 1 ]]; then
      .venv/bin/python scripts/manage.py verify --skip-gpu
    else
      .venv/bin/python scripts/manage.py verify
    fi
  else
    echo "==> [5/5] Skipping verification (--skip-verify)."
  fi

  echo ""
  echo "Setup complete! Next steps (one command each):"
  echo "  ./scripts/arch_rocm.sh dashboard --download all    # Download all 4 adapters + open Browser Chat Studio"
  echo "  ./scripts/arch_rocm.sh chat nanachi                # Or chat in terminal (auto-downloads if missing)"
}

if [[ $# -eq 0 || "${1}" == "-h" || "${1}" == "--help" || "${1}" == "help" ]]; then
  cat <<'EOF'
Arch Linux + AMD Radeon AI PRO R9700 (gfx1201, ROCm 7.2) One-Command Runner
Works identically from bash, zsh, AND fish shell.

Setup & Diagnostics:
  ./scripts/arch_rocm.sh install [--skip-pacman] [--skip-verify] [--force-env]
  ./scripts/arch_rocm.sh gpus                 List all PyTorch GPU indices (unfiltered)
  ./scripts/arch_rocm.sh verify               Verify GPU, bitsandbytes, CPU tests, & build_all
  ./scripts/arch_rocm.sh test                 Run full GPU-masked CPU unit test suite
  ./scripts/arch_rocm.sh reports              Regenerate tables, figures, GIFs, & docs/data.json

Chat Studio & Adapters:
  ./scripts/arch_rocm.sh download [all|nanachi|nanachi-abliterated|pinkie|pinkie-abliterated]
  ./scripts/arch_rocm.sh dashboard [--download all] [--host 127.0.0.1] [--port 8765]
  ./scripts/arch_rocm.sh chat [nanachi|nanachi-abliterated|pinkie|pinkie-abliterated|b1-nanachi|b1|b0|--list]

Data, Formal Evaluations, & Training:
  ./scripts/arch_rocm.sh prepare-data         Prepare Pinkie Pie & Nanachi datasets + classifiers
  ./scripts/arch_rocm.sh eval-nanachi         Run all 6 Nanachi Gemma-4 evals + build_all
  ./scripts/arch_rocm.sh reproduce-pinkie     Train & evaluate M1_oct + M2_opcd + pairwise + reports
  ./scripts/arch_rocm.sh pipeline <args...>   Run any raw `src.pipeline` subcommand

Env overrides (prefix any command, e.g. `HIP_VISIBLE_DEVICES=1 ./scripts/arch_rocm.sh ...`):
  HIP_VISIBLE_DEVICES=0   Select which R9700 card to use (check `./scripts/arch_rocm.sh gpus`)
  QUANTIZE_4BIT=1         1 = exact 4-bit NF4 QLoRA parity (default), 0 = optional native BF16
  INFERENCE_BATCH_SIZE=32 Raise up to 64 for 4B inference on a 32 GB R9700 card
EOF
  exit 0
fi

SUBCMD="${1}"
shift

if [[ "${SUBCMD}" == "install" ]]; then
  cmd_install "$@"
  exit 0
fi

if [[ ! -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  echo "Missing ${REPO_ROOT}/.venv/bin/python. Run './scripts/arch_rocm.sh install' first." >&2
  exit 1
fi

load_dotenv_defaults
setup_rocm_env
exec "${REPO_ROOT}/.venv/bin/python" "${REPO_ROOT}/scripts/manage.py" "${SUBCMD}" "$@"
