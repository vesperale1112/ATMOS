#!/usr/bin/env bash
set -euo pipefail

# ATMOS 5-frame RNA MD fine-tuning tuned for 1x NVIDIA A40 (48 GB).
# Task alignment: min_len=2, max_len=5, interval_min=1, interval_max=1, destination_enable=false
# Initialization: Protenix v1.0.0 (protenix_base_default_v1.0.0.pt) with frozen trunk (N_cycle=4).
DRY_RUN=false
EXTRA_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --dry-run) DRY_RUN=true ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [-- extra md_train.py args...]"
      echo "Fine-tunes ATMOS on RNA MD trajectories (100 ps stride, 5-frame horizon) on 1x A40 48 GB."
      echo "Environment overrides:"
      echo "  PYTHON_BIN              Python executable (default: python)"
      echo "  COMPETITOR_ROOT         Shared competitor workspace (default: /scratch/csiv212/competitor)"
      echo "  PROTENIX_ROOT_DIR       Protenix common assets root (default: \${COMPETITOR_ROOT})"
      echo "  ATMOS_ROOT_DIR          ATMOS output root (default: \${COMPETITOR_ROOT}/outputs/atmos)"
      echo "  RNA_TRAJ_DATA_DIR       Raw RNA trajectory root (informational/optional)"
      echo "  RNA_PREPROCESSED_DIR    Parent of rna_md_train/, rna_md_valid/, and their CSVs (default: \${ATMOS_ROOT_DIR}/rna_md)"
      echo "  INIT_CHECKPOINT_PATH    Protenix init checkpoint (default: \${COMPETITOR_ROOT}/protenix_base_default_v1.0.0.pt)"
      echo "  MODEL_NAME              Model type (default: protenix_base_default_v1.0.0)"
      echo "  OUTPUT_ROOT_DIR         Output directory root (default: \${ATMOS_ROOT_DIR}/runs/rna_t5)"
      echo "  RUN_NAME                Run name prefix (default: rna_t5_v100)"
      echo "  GPUS_PER_NODE           GPUs per node (default: 1)"
      echo "  NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT"
      echo "  TRIANGLE_ATTENTION      Kernel (default: triattention; set torch to disable)"
      echo "  TRIANGLE_MULTIPLICATIVE Kernel (default: cuequivariance; set torch to disable)"
      echo "  USE_WANDB               true/false (default: false)"
      echo "  DATA_NUM_DL_WORKERS     Dataloader workers (default: 4)"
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
export WANDB_MODE="${WANDB_MODE:-offline}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export ATMOS_ROOT_DIR="${ATMOS_ROOT_DIR:-${COMPETITOR_ROOT}/outputs/atmos}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export RNA_TRAJ_DATA_DIR="${RNA_TRAJ_DATA_DIR:-/scratch/projects/CFP04/CFP04-CF-042/zyh/rnaconformers/data/RNA_monomers_decoys}"
export NCCL_TIMEOUT_SECOND="${NCCL_TIMEOUT_SECOND:-1800}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TRIANGLE_ATTENTION="${TRIANGLE_ATTENTION:-triattention}"
export TRIANGLE_MULTIPLICATIVE="${TRIANGLE_MULTIPLICATIVE:-cuequivariance}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-protenix_base_default_v1.0.0}"
RNA_PREPROCESSED_DIR="${RNA_PREPROCESSED_DIR:-${ATMOS_ROOT_DIR}/rna_md}"
checkpoint_path="${INIT_CHECKPOINT_PATH:-${COMPETITOR_ROOT}/${MODEL_NAME}.pt}"
OUT_DIR="${OUTPUT_ROOT_DIR:-${ATMOS_ROOT_DIR}/runs/rna_t5}"
RUN_NAME="${RUN_NAME:-rna_t5_v100}"
USE_WANDB="${USE_WANDB:-false}"
DATA_NUM_DL_WORKERS="${DATA_NUM_DL_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-30000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2000}"
SEED="${SEED:-42}"

GPUS_PER_NODE="${GPUS_PER_NODE:-${MLP_WORKER_GPU:-1}}"
NNODES="${NNODES:-${MLP_WORKER_NUM:-1}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-0}}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}"
MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-29510}}"

launcher=()
if (( GPUS_PER_NODE > 1 || NNODES > 1 )); then
  launcher=(
    "${PYTHON_BIN}" -m torch.distributed.run
    --nproc_per_node "${GPUS_PER_NODE}"
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
  )
else
  launcher=("${PYTHON_BIN}" -u)
fi

command=(
  "${launcher[@]}"
  "${REPO_DIR}/atmos/runner/md_train.py"
  --model_name "${MODEL_NAME}"
  --run_name "${RUN_NAME}"
  --seed "${SEED}"
  --base_dir "${OUT_DIR}"
  --dtype bf16
  --project atmos_rna
  --use_wandb "${USE_WANDB}"
  --eval_interval "${EVAL_INTERVAL}"
  --log_interval 10
  --checkpoint_interval "${CHECKPOINT_INTERVAL}"
  --ema_decay 0.999
  --train_crop_size 256
  --max_steps "${MAX_STEPS}"
  --warmup_steps "${WARMUP_STEPS}"
  --lr 0.0005
  --iters_to_accumulate 4
  --blocks_per_ckpt 1
  --model.N_cycle 4
  --model.pairformer.n_blocks 48
  --model_max_track_length 5
  --destination_enable false
  --freeze_pairformer true
  --prefix_batch_size 4
  --model.dyna_ssm.default_temperature 300.0
  --triangle_attention "${TRIANGLE_ATTENTION}"
  --triangle_multiplicative "${TRIANGLE_MULTIPLICATIVE}"
  --load_checkpoint_path "${checkpoint_path}"
  --load_params_only true
  --load_strict false
  --loss.weight.alpha_confidence 0.0
  --loss.weight.alpha_bond 0.0
  --loss.weight.smooth_lddt 0.0
  --data.num_dl_workers "${DATA_NUM_DL_WORKERS}"
  --data.train_sets rna_md_train
  --data.test_sets rna_md_valid
  --data.msa.enable_prot_msa false
  --data.msa.enable_rna_msa false
  --data.template.enable_prot_template false
  --data.rna_md_train.base_info.bioassembly_dict_dir "${RNA_PREPROCESSED_DIR}/rna_md_train"
  --data.rna_md_train.base_info.indices_fpath "${RNA_PREPROCESSED_DIR}/rna_md_train.csv"
  --data.rna_md_valid.base_info.bioassembly_dict_dir "${RNA_PREPROCESSED_DIR}/rna_md_valid"
  --data.rna_md_valid.base_info.indices_fpath "${RNA_PREPROCESSED_DIR}/rna_md_valid.csv"
  --data.rna_md_train.sample_subsequence_configs.min_len 2
  --data.rna_md_train.sample_subsequence_configs.max_len 5
  --data.rna_md_train.sample_subsequence_configs.interval_min 1
  --data.rna_md_train.sample_subsequence_configs.interval_max 1
  --data.rna_md_valid.sample_subsequence_configs.min_len 2
  --data.rna_md_valid.sample_subsequence_configs.max_len 5
  --data.rna_md_valid.sample_subsequence_configs.interval_min 1
  --data.rna_md_valid.sample_subsequence_configs.interval_max 1
  --diffusion_batch_size 4
  --diffusion_chunk_size 4
  --infer_setting.sample_diffusion_chunk_size 1
  --sample_diffusion.N_sample 2
  --sample_diffusion.N_step 50
  --sample_diffusion.noise_scale_lambda 1.003
  --sample_diffusion.step_scale_eta 1.5
)
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  command+=("${EXTRA_ARGS[@]}")
fi

echo "ATMOS RNA T=5 Training: model=${MODEL_NAME}, N_cycle=4, max_track=5, interval=1 (100 ps), T=300K, GPUs=${GPUS_PER_NODE}"
echo "Preprocessed dir: ${RNA_PREPROCESSED_DIR}"
echo "Init checkpoint:  ${checkpoint_path}"
if "${DRY_RUN}"; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

for file in \
  "${checkpoint_path}" \
  "${RNA_PREPROCESSED_DIR}/rna_md_train.csv" \
  "${RNA_PREPROCESSED_DIR}/rna_md_valid.csv"; do
  if [[ ! -s "${file}" ]]; then
    echo "Missing input: ${file}" >&2
    exit 1
  fi
done

for directory in \
  "${RNA_PREPROCESSED_DIR}/rna_md_train" \
  "${RNA_PREPROCESSED_DIR}/rna_md_valid"; do
  if [[ ! -d "${directory}" ]]; then
    echo "Missing input directory: ${directory}" >&2
    exit 1
  fi
done

mkdir -p "${OUT_DIR}/atmos_log"
OUTPUT_LOG_FILE="${OUT_DIR}/atmos_log/${RUN_NAME}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log: ${OUTPUT_LOG_FILE}"
ulimit -n 4096 || true
exec "${command[@]}" > "${OUTPUT_LOG_FILE}" 2>&1
