# ATMOS for 5-Frame RNA Molecular Dynamics

This guide documents the RNA MD adaptation of ATMOS aligned with the RNAConformer
5-frame `first_only` temporal prediction benchmark.

## Task Alignment with RNAConformer

| Setting | Value |
| --- | --- |
| Task | Given **frame 0 (`t = 0 ps`)**, predict frames **1, 2, 3, 4 (`+100, +200, +300, +400 ps`)** |
| Frame stride | `100 ps` (`interval_min = interval_max = 1` stored frame) |
| Architecture | Frozen Protenix v1.0.0 trunk (`N_cycle = 4`) + 4-layer `DynaSSMAA` (coarse 64-bin + fine 96-bin distogram + 8-dim orientation) + end-to-end fine-tuned `DiffusionModule` & `DistogramHead` |
| Training horizon | `min_len = 2`, `max_len = 5`, `model_max_track_length = 5`, `destination_enable = false` |
| Temperature | `model.dyna_ssm.default_temperature = 300.0` (300 K; original mdCATH default `320.0` preserved) |
| MSA / Templates | Query-only RNA (`enable_prot_msa = false`, `enable_rna_msa = false`, `enable_prot_template = false`) |
| Split (`main_rna_split.json`) | 274 train / 31 validation RNAs (`<=900 nt`), vendored under `atmos/data/preprocessing/rna/splits/` |
| Evaluation windows | `formal_windows_31.csv` (155 windows / 31 val RNAs; reports All, `>=50 nt` Flow-matched 20 RNAs / 100 windows, and `<50 nt` 11 RNAs / 55 windows) |

Backward compatibility with original `mdCATH` / `MISATO` (`atom_array_stack`, Protenix `v0.5.0`, `default_temperature = 320.0`) is preserved.

## 1. Preprocessing RNA Trajectories

`prepare_rna_md.py` automatically detects **both**:
- Compressed `<rna_id>.zip` archives containing `*_<time>ps.pdb` snapshots
- Uncompressed `<rna_id>/` directories containing `*_<time>ps.pdb` snapshots (flat or nested)

It runs `pdb_to_cif` + `DataPipeline.get_data_from_mmcif(..., dataset="Distillation")` **once**
per RNA on normalized frame 0 (stripping hydrogens/waters/ions, mapping `O1P/O2P -> OP1/OP2`,
normalizing blank chain IDs to `A`, renumbering residues `1..N`), and stores all `T` frames
in compact arrays (`coords_stack`, `coord_mask_stack`, `frame_times_ps`) inside
`<rna_id.lower()>.pkl.gz`.

```bash
PROTENIX_ROOT_DIR=/scratch/csiv212/competitor \
RNA_TRAJ_DATA_DIR=/scratch/projects/CFP04/CFP04-CF-042/zyh/rnaconformers/data/RNA_monomers_decoys \
RNA_PREPROCESSED_DIR=/scratch/csiv212/competitor/outputs/atmos/rna_md \
MAX_WORKERS=16 \
bash atmos/run_scripts/prepare_rna_md.sh
```

Smoke-test on 2 RNAs:

```bash
bash atmos/run_scripts/prepare_rna_md.sh -- --rna_ids 2AWE_1_D_decoys,4RKV_1_B_decoys --max_workers 2
```

## 2. Fine-Tuning (1× NVIDIA A40 48 GB)

Initializes from `protenix_base_default_v1.0.0.pt` (`--load_params_only true --load_strict false`,
initializing both online and EMA weights from the pretrained checkpoint; frozen trunk modules stay
in `.eval()` mode to prevent dropout noise and 16,384-row MSA padding).

Inspect the command first with `--dry-run`:

```bash
bash atmos/run_scripts/finetune_rna_t5.sh --dry-run
```

Launch training:

```bash
PROTENIX_ROOT_DIR=/scratch/csiv212/competitor \
INIT_CHECKPOINT_PATH=/scratch/csiv212/competitor/protenix_base_default_v1.0.0.pt \
RNA_PREPROCESSED_DIR=/scratch/csiv212/competitor/outputs/atmos/rna_md \
OUTPUT_ROOT_DIR=/scratch/csiv212/competitor/outputs/atmos/runs/rna_t5 \
bash atmos/run_scripts/finetune_rna_t5.sh
```

Default 1× A40 (48 GB) hyperparameters:
- `train_crop_size=256`, `prefix_batch_size=4`, `diffusion_batch_size=4`, `diffusion_chunk_size=4`
- `iters_to_accumulate=4`, `blocks_per_ckpt=1`, `dtype=bf16`, `ema_decay=0.999`
- `lr=0.0005`, `warmup_steps=1000`, `max_steps=30000`, `eval_interval=1000`, `checkpoint_interval=2000`
- Fast kernels (`TRIANGLE_ATTENTION=triattention`, `TRIANGLE_MULTIPLICATIVE=cuequivariance`) enabled by default; set both to `torch` to fall back to PyTorch kernels.

## 3. Exact 5-Frame RNA Window Evaluation

Runs static Protenix trunk conditioning **once per RNA**, rolls out 5 frames from frame `f0`
across `--n_samples 8` independent samples (`N_step=50`, `lambda=1.5`, `eta=1.5`, `seed=2026`),
scores predictions and the first-frame copy baseline (`f0` vs `f1..f4`) with `USalign -mol RNA -outfmt 2`,
and computes heavy-atom geometry diagnostics (`bond_mae_vs_f0`, `o3p_max_dev_vs_f0`, non-bonded
clashes `< 1.5 Å` per 1,000 heavy atoms).

```bash
CHECKPOINT_PATH=/scratch/csiv212/competitor/outputs/atmos/runs/rna_t5/<run_dir>/checkpoints/30000_ema_0.999.pt \
CONFIG_PATH=/scratch/csiv212/competitor/outputs/atmos/runs/rna_t5/<run_dir>/config.yaml \
RNA_PREPROCESSED_DIR=/scratch/csiv212/competitor/outputs/atmos/rna_md \
RNA_TRAJ_DATA_DIR=/scratch/projects/CFP04/CFP04-CF-042/zyh/rnaconformers/data/RNA_monomers_decoys \
OUTPUT_DIR=/scratch/csiv212/competitor/outputs/atmos/eval/rna_t5_formal_31 \
USALIGN_BIN=/scratch/csiv212/competitor/USalign \
bash atmos/run_scripts/evaluate_rna_t5.sh
```

Outputs in `${OUTPUT_DIR}`:
- `structure_metrics.csv` — per `(rna_id, window, offset, sample)` USalign + baseline + geometry rows
- `per_rna.csv` — per-RNA sample-mean & best-of-K summary
- `summary.json` — RNA-balanced metrics for All (31 RNAs), `>=50 nt` (20 RNAs), `<50 nt` (11 RNAs), per-offset (`+100/+200/+300/+400 ps`), and 95% RNA bootstrap CIs
- `evaluation_report.md` — formatted summary tables

## 4. VANDA PBS Submission (`/scratch/csiv212/competitor`)

All PBS scripts default to `#PBS -P CFP04-CF-042`, `miniforge3` (`protenix` env),
`PROTENIX_ROOT_DIR=/scratch/csiv212/competitor`, `INIT_CHECKPOINT_PATH=/scratch/csiv212/competitor/protenix_base_default_v1.0.0.pt`,
`USALIGN_BIN=/scratch/csiv212/competitor/USalign`, and outputs under `/scratch/csiv212/competitor/outputs/atmos/`:

```bash
cd /scratch/csiv212/competitor/ATMOS
# CPU preprocessing (0 GPU hours, uses personal CPU quota)
qsub atmos/run_scripts/vanda_prepare_rna_md.pbs
# 1x A40 fine-tuning (48h walltime)
qsub atmos/run_scripts/vanda_train_rna_t5.pbs
# 1x A40 31-RNA evaluation (12h walltime)
qsub -v CHECKPOINT_PATH=/scratch/csiv212/competitor/outputs/atmos/runs/rna_t5/<run_dir>/checkpoints/30000_ema_0.999.pt,CONFIG_PATH=/scratch/csiv212/competitor/outputs/atmos/runs/rna_t5/<run_dir>/config.yaml \
  atmos/run_scripts/vanda_eval_rna_t5.pbs
```

## 5. Verification Tests

```bash
pytest -v tests/test_rna_atmos.py
```
