#!/usr/bin/env bash
set -euo pipefail

# Evaluate an ATMOS RNA checkpoint on fixed 5-frame RNAConformer windows (100 ps stride).
DRY_RUN=false
EXTRA_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [-- extra evaluate_rna_windows.py args...]"
      echo "Environment overrides:"
      echo "  PYTHON_BIN              Python executable (default: python)"
      echo "  CHECKPOINT_PATH         Trained ATMOS checkpoint .pt (required unless --dry-run)"
      echo "  CONFIG_PATH             Optional training config.yaml"
      echo "  MODEL_NAME              Model name if CONFIG_PATH unset (default: protenix_base_default_v1.0.0)"
      echo "  COMPETITOR_ROOT         Shared competitor workspace (default: /scratch/csiv212/competitor)"
      echo "  PROTENIX_ROOT_DIR       Protenix common assets dir (default: \${COMPETITOR_ROOT})"
      echo "  ATMOS_ROOT_DIR          ATMOS output root dir (default: \${COMPETITOR_ROOT}/outputs/atmos)"
      echo "  RNA_PREPROCESSED_DIR    Preprocessed RNA dir (default: \${ATMOS_ROOT_DIR}/rna_md)"
      echo "  RNA_TRAJ_DATA_DIR       Optional raw RNA trajectory dir for exact reference PDBs"
      echo "  WINDOWS_CSV             Evaluation windows CSV (default: vendored formal_windows_31.csv)"
      echo "  OUTPUT_DIR              Evaluation output dir (default: \${ATMOS_ROOT_DIR}/eval/rna_t5)"
      echo "  N_SAMPLES               Rollout samples per window (default: 8)"
      echo "  N_STEP                  Diffusion steps (default: 50)"
      echo "  NOISE_SCALE_LAMBDA      Diffusion noise scale (default: 1.5)"
      echo "  STEP_SCALE_ETA          Diffusion step scale (default: 1.5)"
      echo "  SEED                    Evaluation seed (default: 2026)"
      echo "  USALIGN_BIN             Path to USalign executable (default: \${COMPETITOR_ROOT}/USalign)"
      echo "  TRIANGLE_ATTENTION      Kernel (default: triattention)"
      echo "  TRIANGLE_MULTIPLICATIVE Kernel (default: cuequivariance)"
      exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1") ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export ATMOS_ROOT_DIR="${ATMOS_ROOT_DIR:-${COMPETITOR_ROOT}/outputs/atmos}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export TRIANGLE_ATTENTION="${TRIANGLE_ATTENTION:-triattention}"
export TRIANGLE_MULTIPLICATIVE="${TRIANGLE_MULTIPLICATIVE:-cuequivariance}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
CONFIG_PATH="${CONFIG_PATH:-}"
MODEL_NAME="${MODEL_NAME:-protenix_base_default_v1.0.0}"
RNA_PREPROCESSED_DIR="${RNA_PREPROCESSED_DIR:-${ATMOS_ROOT_DIR}/rna_md}"
RNA_TRAJ_DATA_DIR="${RNA_TRAJ_DATA_DIR:-}"
WINDOWS_CSV="${WINDOWS_CSV:-${REPO_DIR}/atmos/data/preprocessing/rna/splits/formal_windows_31.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${ATMOS_ROOT_DIR}/eval/rna_t5}"
N_SAMPLES="${N_SAMPLES:-8}"
N_STEP="${N_STEP:-50}"
NOISE_SCALE_LAMBDA="${NOISE_SCALE_LAMBDA:-1.5}"
STEP_SCALE_ETA="${STEP_SCALE_ETA:-1.5}"
SEED="${SEED:-2026}"
USALIGN_BIN="${USALIGN_BIN:-${COMPETITOR_ROOT}/USalign}"

command=(
  "${PYTHON_BIN}" -u "${REPO_DIR}/atmos/evaluation/rna/evaluate_rna_windows.py"
  --checkpoint "${CHECKPOINT_PATH:-/path/to/checkpoint.pt}"
  --model_name "${MODEL_NAME}"
  --preprocessed_dir "${RNA_PREPROCESSED_DIR}"
  --windows_csv "${WINDOWS_CSV}"
  --output_dir "${OUTPUT_DIR}"
  --n_samples "${N_SAMPLES}"
  --n_step "${N_STEP}"
  --noise_scale_lambda "${NOISE_SCALE_LAMBDA}"
  --step_scale_eta "${STEP_SCALE_ETA}"
  --n_cycle 4
  --default_temperature 300.0
  --dtype bf16
  --seed "${SEED}"
  --triangle_attention "${TRIANGLE_ATTENTION}"
  --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}"
)
if [[ -n "${CONFIG_PATH}" ]]; then
  command+=(--config "${CONFIG_PATH}")
fi
if [[ -n "${RNA_TRAJ_DATA_DIR}" ]]; then
  command+=(--raw_data_root "${RNA_TRAJ_DATA_DIR}")
fi
if [[ -n "${USALIGN_BIN}" ]]; then
  command+=(--usalign_bin "${USALIGN_BIN}")
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  command+=("${EXTRA_ARGS[@]}")
fi

echo "ATMOS RNA T=5 Evaluation:"
echo "  checkpoint:       ${CHECKPOINT_PATH:-<unset>}"
echo "  preprocessed_dir: ${RNA_PREPROCESSED_DIR}"
echo "  windows_csv:      ${WINDOWS_CSV}"
echo "  output_dir:       ${OUTPUT_DIR}"
echo "  n_samples=${N_SAMPLES}, n_step=${N_STEP}, lambda=${NOISE_SCALE_LAMBDA}, eta=${STEP_SCALE_ETA}, seed=${SEED}"

if "${DRY_RUN}"; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

if [[ -z "${CHECKPOINT_PATH}" || ! -s "${CHECKPOINT_PATH}" ]]; then
  echo "Missing CHECKPOINT_PATH: ${CHECKPOINT_PATH:-<unset>}" >&2
  exit 1
fi
if [[ ! -s "${WINDOWS_CSV}" ]]; then
  echo "Missing WINDOWS_CSV: ${WINDOWS_CSV}" >&2
  exit 1
fi
if [[ ! -d "${RNA_PREPROCESSED_DIR}" ]]; then
  echo "Missing RNA_PREPROCESSED_DIR: ${RNA_PREPROCESSED_DIR}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
exec "${command[@]}"
