#!/usr/bin/env bash
set -euo pipefail

# Preprocess RNA MD trajectories (auto-detecting .zip archives and uncompressed dirs)
# into compact single-topology ATMOS bioassembly pickles (coords_stack).
DRY_RUN=false
EXTRA_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [-- extra prepare_rna_md.py args...]"
      echo "Preprocesses RNA MD trajectories into ATMOS rna_md_train / rna_md_valid datasets."
      echo "Environment overrides:"
      echo "  PYTHON_BIN           Python executable (default: python)"
      echo "  COMPETITOR_ROOT      Shared competitor workspace (default: /scratch/csiv212/competitor)"
      echo "  PROTENIX_ROOT_DIR    Protenix common assets dir (default: \${COMPETITOR_ROOT})"
      echo "  ATMOS_ROOT_DIR       ATMOS output root dir (default: \${COMPETITOR_ROOT}/outputs/atmos)"
      echo "  RNA_TRAJ_DATA_DIR    Raw RNA trajectory dir (default: \${ATMOS_ROOT_DIR}/repaired_raw_1635832.stdct-mgmt-02)"
      echo "  RNA_PREPROCESSED_DIR Output dir (default: \${ATMOS_ROOT_DIR}/rna_md)"
      echo "  SPLIT_JSON           Split JSON (default: vendored main_rna_split.json)"
      echo "  MAX_WORKERS          Parallel worker count (default: 16)"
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
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export ATMOS_ROOT_DIR="${ATMOS_ROOT_DIR:-${COMPETITOR_ROOT}/outputs/atmos}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
# Staged archives used to prepare the train and validation splits for run 1635833.
RNA_TRAJ_DATA_DIR="${RNA_TRAJ_DATA_DIR:-${ATMOS_ROOT_DIR}/repaired_raw_1635832.stdct-mgmt-02}"
RNA_PREPROCESSED_DIR="${RNA_PREPROCESSED_DIR:-${ATMOS_ROOT_DIR}/rna_md}"
SPLIT_JSON="${SPLIT_JSON:-${REPO_DIR}/atmos/data/preprocessing/rna/splits/main_rna_split.json}"
MAX_WORKERS="${MAX_WORKERS:-16}"

command=(
  "${PYTHON_BIN}" -u "${REPO_DIR}/atmos/data/preprocessing/rna/prepare_rna_md.py"
  --raw_data_root "${RNA_TRAJ_DATA_DIR}"
  --output_dir "${RNA_PREPROCESSED_DIR}"
  --split_json "${SPLIT_JSON}"
  --max_workers "${MAX_WORKERS}"
)
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  command+=("${EXTRA_ARGS[@]}")
fi

echo "Preparing RNA MD dataset:"
echo "  raw_data_root: ${RNA_TRAJ_DATA_DIR}"
echo "  output_dir:    ${RNA_PREPROCESSED_DIR}"
echo "  split_json:    ${SPLIT_JSON}"
echo "  max_workers:   ${MAX_WORKERS}"

if "${DRY_RUN}"; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

if [[ ! -d "${RNA_TRAJ_DATA_DIR}" ]]; then
  echo "Missing raw RNA trajectory directory: ${RNA_TRAJ_DATA_DIR}" >&2
  exit 1
fi
if [[ ! -s "${SPLIT_JSON}" ]]; then
  echo "Missing split JSON: ${SPLIT_JSON}" >&2
  exit 1
fi

mkdir -p "${RNA_PREPROCESSED_DIR}"
exec "${command[@]}"
