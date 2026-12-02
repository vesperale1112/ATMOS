"""Long-trajectory (100 ns) autoregressive RNA rollout for ATMOS.

Runs independent 100 ns (1,001 frames at 100 ps stride) autoregressive rollouts
from MD frame 0 for representative validation RNAs, avoiding the ATMOS
``overlap_structure_num >= model_max_track_length`` out-of-distribution/recompute
bug and keeping VRAM strictly flat by storing only a short sliding window on GPU
while streaming predicted coordinates directly to a CPU float32 buffer.

Outputs conform to the standardized long-trajectory evaluation contract:
- ``<output_dir>/trajectories/<rna_id>/topology.pdb``
- ``<output_dir>/trajectories/<rna_id>/traj_<rep>.npz``
- ``<output_dir>/rollout_manifest.json``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos.data.preprocessing.rna.prepare_rna_md import (
    canonicalize_atom_name,
    canonicalize_res_name,
    normalize_rna_id,
)
from atmos.evaluation.rna.evaluate_rna_windows import (
    _build_eval_model_and_config,
    _build_uncropped_rna_features,
    _locate_bioassembly_pickle,
)

DEFAULT_REPRESENTATIVE_RNAS: tuple[str, ...] = (
    "4ZNP_1_A_decoys",
    "6UFM_1_B_decoys",
    "8UO6_1_B_decoys",
    "8QO2_1_A_decoys",
    "9CBX_1_N_decoys",
)
SMOKE_DEFAULT_RNA = "4ZNP_1_A_decoys"
STEP_PS = 100.0


def _deterministic_rollout_seed(base_seed: int, rna_id: str, rep: int) -> int:
    """Compute a deterministic 32-bit seed from (base_seed, rna_id, rep)."""
    token = f"{int(base_seed)}:{rna_id}:{int(rep)}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest(), 16) % (2**32)


def _parse_rna_ids(raw_items: Optional[Sequence[str]]) -> list[str]:
    """Parse space- and/or comma-separated RNA ID arguments."""
    if not raw_items:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).split(","):
            cleaned = normalize_rna_id(part)
            if cleaned and cleaned not in seen:
                out.append(cleaned)
                seen.add(cleaned)
    return out


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically serialize JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    """Atomically write compressed NPZ archive via ``.tmp.npz`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(str(tmp_path), **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """Format canonical atom name into the 4-character PDB column 13-16 field."""
    if len(atom_name) >= 4:
        return atom_name[:4]
    if len(element) == 2:
        return f"{atom_name:<4s}"
    return f" {atom_name:<3s}"


def _extract_canonical_topology_arrays(atom_array: Any) -> dict[str, np.ndarray]:
    """Extract canonical heavy-atom metadata arrays matching ``atom_array`` order."""
    n_atoms = len(atom_array)
    atom_names: list[str] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    elements: list[str] = []
    res_ids = np.asarray(atom_array.res_id, dtype=np.int32).copy()

    raw_chains = [str(c).strip() or "A" for c in atom_array.chain_id]
    unique_chains = list(dict.fromkeys(raw_chains))
    single_chain = len(unique_chains) == 1

    for idx in range(n_atoms):
        aname = canonicalize_atom_name(str(atom_array.atom_name[idx]))
        elem = str(atom_array.element[idx]).strip().upper()
        if not elem:
            stripped = aname.lstrip("0123456789")
            elem = stripped[0] if stripped else "C"
        if elem in ("H", "D"):
            raise ValueError(
                f"Expected heavy-atom-only RNA topology, found hydrogen atom "
                f"{aname!r} (element={elem!r}) at index {idx}."
            )
        raw_res = str(atom_array.res_name[idx]).strip().upper()
        canon_res = canonicalize_res_name(raw_res)
        if canon_res is None:
            raise ValueError(
                f"Unexpected non-RNA residue {raw_res!r} at atom index {idx}."
            )
        chain_id = "A" if single_chain else raw_chains[idx]

        atom_names.append(aname)
        res_names.append(canon_res)
        chain_ids.append(chain_id)
        elements.append(elem)

    return {
        "atom_names": np.asarray(atom_names, dtype=str),
        "res_ids": res_ids,
        "res_names": np.asarray(res_names, dtype=str),
        "chain_ids": np.asarray(chain_ids, dtype=str),
        "elements": np.asarray(elements, dtype=str),
    }


def _write_canonical_topology_pdb(
    path: Path,
    topo: Mapping[str, np.ndarray],
    f0_coords: np.ndarray,
    coord_mask: np.ndarray,
) -> Path:
    """Write canonical heavy-atom topology PDB in exact axis-1 atom order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_atoms = int(f0_coords.shape[0])
    atom_names = topo["atom_names"]
    res_ids = topo["res_ids"]
    res_names = topo["res_names"]
    chain_ids = topo["chain_ids"]
    elements = topo["elements"]

    lines: list[str] = ["MODEL        1"]
    prev_chain: Optional[str] = None
    for idx in range(n_atoms):
        chain_id = str(chain_ids[idx])
        if prev_chain is not None and chain_id != prev_chain:
            lines.append("TER")
        prev_chain = chain_id

        serial = idx + 1
        atom_name = str(atom_names[idx])
        elem = str(elements[idx])
        atom_field = _format_pdb_atom_name(atom_name, elem)
        res_name = str(res_names[idx])
        res_id = int(res_ids[idx])
        x, y, z = (
            float(f0_coords[idx, 0]),
            float(f0_coords[idx, 1]),
            float(f0_coords[idx, 2]),
        )
        occ = 1.00 if bool(coord_mask[idx]) else 0.00
        lines.append(
            f"ATOM  {serial % 100000:5d} {atom_field:4s} {res_name:>3s} "
            f"{chain_id[0]:1s}{res_id:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}  0.00          {elem:>2s}  "
        )
    lines.extend(["TER", "ENDMDL", "END"])

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def rollout_long_trajectory(
    model: Any,
    input_feature_dict: dict[str, Any],
    s_inputs: Any,
    s_init: Any,
    z_init: Any,
    s_static: Any,
    z_static: Any,
    f0_coords_np: np.ndarray,
    f0_mask_np: np.ndarray,
    *,
    total_frames: int,
    overlap_structure_num: int,
    n_step: int,
    amp_ctx: Any,
    chunk_size: Optional[int],
    step_ps: float = STEP_PS,
    log_every: int = 50,
    log_prefix: str = "",
) -> tuple[np.ndarray, bool, int]:
    """Memory-safe step-by-step autoregressive rollout mirroring ``AtmosProtenix``.

    Maintains only a short sliding GPU window (``<= model_max_track_length`` frames)
    and streams each newly predicted frame immediately to a pre-allocated CPU
    ``float32`` buffer. Enforces ``1 <= overlap_structure_num < model_max_track_length``
    so SSM prefix lengths always stay strictly within the in-distribution training
    horizon (``1 .. model_max_track_length - 1``).
    """
    import torch

    from atmos.model.utils import append_batch_dim

    if getattr(model, "destination_enable", False):
        raise ValueError(
            "rollout_long_trajectory expects destination_enable=False for free RNA rollout."
        )
    if total_frames < 2:
        raise ValueError(f"total_frames must be >= 2, got {total_frames}.")
    max_track = int(model.model_max_track_length)
    if not (1 <= overlap_structure_num < max_track):
        raise ValueError(
            f"overlap_structure_num must satisfy 1 <= overlap < model_max_track_length "
            f"({max_track}), got {overlap_structure_num}."
        )

    f0_coords_f32 = np.asarray(f0_coords_np, dtype=np.float32)
    f0_mask_bool = np.asarray(f0_mask_np, dtype=bool)
    if not np.isfinite(f0_coords_f32).all():
        raise ValueError(f"{log_prefix} Frame 0 contains non-finite coordinates.")

    n_atoms = int(f0_coords_f32.shape[0])
    device = s_init.device

    coords_cpu = np.empty((total_frames, n_atoms, 3), dtype=np.float32)
    coords_cpu[0] = f0_coords_f32

    distogram_rep_atom_mask, frame_feat = model.get_dyna_static_features(
        input_feature_dict
    )

    one_interval = torch.ones((1, 1), device=device, dtype=torch.float32)
    overlap_intervals = torch.ones(
        (1, overlap_structure_num), device=device, dtype=torch.float32
    )
    temperature = model.get_dynamic_temperature(one_interval, s_init.dtype)

    f0_coord_gpu = (
        torch.from_numpy(f0_coords_f32.copy())
        .to(device=device, dtype=torch.float32)
        .view(1, 1, n_atoms, 3)
    )
    f0_mask_gpu = (
        torch.from_numpy(f0_mask_bool.astype(np.float32).copy())
        .to(device=device, dtype=torch.float32)
        .view(1, 1, n_atoms)
    )
    overlap_mask_gpu = f0_mask_gpu.expand(1, overlap_structure_num, n_atoms).contiguous()

    # Keep only the sliding window of recent frames on GPU (flat VRAM across 1000+ steps).
    window_coords: list[torch.Tensor] = [f0_coord_gpu]
    max_window = max(overlap_structure_num, max_track)

    traj_t0 = time.time()
    diverged = False
    diverged_frame = -1
    valid_frames = 1

    with torch.no_grad(), amp_ctx:
        s_next, z_next = model.run_dyna_ssm(
            s_init=s_init,
            z_init=z_init,
            s=s_static,
            z=z_static,
            distogram_rep_atom_mask=distogram_rep_atom_mask,
            frame_feat=frame_feat,
            intervals=one_interval,
            temperature=temperature,
            coordinate=f0_coord_gpu,
            coordinate_mask=f0_mask_gpu,
            prefix_batch_padding_mask=None,
            chunk_size=chunk_size,
        )
    input_prefix_num = 1

    for str_no in range(1, total_frames):
        with torch.no_grad(), amp_ctx:
            batch_shape = s_next.shape[:-2]
            cache = model.prepare_diffusion_cache(
                input_feature_dict, z_next, inplace_safe=True
            )
            pred_coordinate = model.sample_dynamic_diffusion(
                input_feature_dict=input_feature_dict,
                s_inputs=append_batch_dim(s_inputs, batch_shape),
                s=s_next,
                z=z_next,
                cache=cache,
                n_sample=1,
                n_step=int(n_step),
                inplace_safe=True,
            )

        if not bool(torch.isfinite(pred_coordinate).all().item()):
            diverged = True
            diverged_frame = int(str_no)
            valid_frames = int(str_no)
            print(
                f"{log_prefix} [WARN] Non-finite coordinates at frame "
                f"{str_no}/{total_frames - 1}; stopping cleanly with "
                f"{valid_frames} valid frames.",
                flush=True,
            )
            break

        pred_f32 = pred_coordinate.detach().to(dtype=torch.float32)
        coords_cpu[str_no] = pred_f32[0, 0].cpu().numpy()
        valid_frames = str_no + 1

        window_coords.append(pred_f32)
        if len(window_coords) > max_window:
            del window_coords[0]

        if log_every > 0 and (
            (str_no % log_every == 0) or (str_no == total_frames - 1)
        ):
            elapsed = time.time() - traj_t0
            rate = str_no / max(elapsed, 1e-6)
            rem_steps = (total_frames - 1) - str_no
            eta = rem_steps / max(rate, 1e-6)
            print(
                f"{log_prefix} frame {str_no}/{total_frames - 1} "
                f"({str_no * step_ps / 1000.0:.1f} ns) "
                f"elapsed={elapsed:.1f}s rate={rate:.2f} fr/s ETA={eta:.1f}s",
                flush=True,
            )

        if str_no == total_frames - 1:
            break

        with torch.no_grad(), amp_ctx:
            if input_prefix_num + 1 >= max_track:
                input_coordinate = torch.cat(
                    window_coords[-overlap_structure_num:], dim=-3
                )
                s_next, z_next = model.run_dyna_ssm(
                    s_init=s_init,
                    z_init=z_init,
                    s=s_static,
                    z=z_static,
                    distogram_rep_atom_mask=distogram_rep_atom_mask,
                    frame_feat=frame_feat,
                    intervals=overlap_intervals,
                    temperature=temperature,
                    coordinate=input_coordinate,
                    coordinate_mask=overlap_mask_gpu,
                    prefix_batch_padding_mask=None,
                    chunk_size=chunk_size,
                )
                input_prefix_num = overlap_structure_num
            else:
                s_next, z_next = model.run_dyna_ssm_one_cycle(
                    s_init=s_init,
                    z_init=z_init,
                    s=s_static,
                    z=z_static,
                    distogram_rep_atom_mask=distogram_rep_atom_mask,
                    frame_feat=frame_feat,
                    intervals=one_interval,
                    temperature=temperature,
                    coordinate=pred_f32,
                    coordinate_mask=f0_mask_gpu,
                    s_next=s_next,
                    z_next=z_next,
                    chunk_size=chunk_size,
                )
                input_prefix_num += 1

    del s_next, z_next, window_coords, f0_coord_gpu, f0_mask_gpu, overlap_mask_gpu
    return coords_cpu[:valid_frames].copy(), diverged, diverged_frame


def _inspect_existing_npz(path: Path) -> dict[str, Any]:
    """Read summary fields from an already-saved ``traj_<rep>.npz`` on resume."""
    with np.load(str(path), allow_pickle=False) as data:
        coords_shape = tuple(int(x) for x in data["coords"].shape)
        times_ps = np.asarray(data["times_ps"], dtype=np.float32)
        diverged = bool(data["diverged"].item()) if "diverged" in data else False
        diverged_frame = (
            int(data["diverged_frame"].item()) if "diverged_frame" in data else -1
        )
    return {
        "n_frames": coords_shape[0],
        "n_atoms": coords_shape[1],
        "times_ps_min": float(times_ps[0]) if times_ps.size else 0.0,
        "times_ps_max": float(times_ps[-1]) if times_ps.size else 0.0,
        "diverged": diverged,
        "diverged_frame": diverged_frame,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 100 ns autoregressive ATMOS RNA trajectories from MD frame 0."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--model_name", type=str, default="protenix_base_default_v1.0.0"
    )
    parser.add_argument("--preprocessed_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--rna_ids",
        nargs="+",
        default=None,
        help=(
            "Representative RNA IDs (comma- or space-separated). "
            f"Defaults to {','.join(DEFAULT_REPRESENTATIVE_RNAS)}."
        ),
    )
    parser.add_argument("--n_trajectories", type=int, default=3)
    parser.add_argument("--target_ns", type=float, default=100.0)
    parser.add_argument("--total_frames", type=int, default=None)
    parser.add_argument("--n_step", type=int, default=50)
    parser.add_argument("--overlap_structure_num", type=int, default=2)
    parser.add_argument(
        "--model_max_track_length",
        type=int,
        default=None,
        help="Override model_max_track_length (defaults to config value or 5 if no config).",
    )
    parser.add_argument("--noise_scale_lambda", type=float, default=1.5)
    parser.add_argument("--step_scale_eta", type=float, default=1.5)
    parser.add_argument("--n_cycle", type=int, default=4)
    parser.add_argument("--default_temperature", type=float, default=300.0)
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument(
        "--triangle_attention",
        type=str,
        default=os.environ.get("TRIANGLE_ATTENTION", "triattention"),
    )
    parser.add_argument(
        "--triangle_multiplicative",
        type=str,
        default=os.environ.get("TRIANGLE_MULTIPLICATIVE", "cuequivariance"),
    )
    parser.add_argument("--load_strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke test: 1 RNA (4ZNP_1_A_decoys), 1 trajectory, 10 frames, n_step=10.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import torch

    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.file_io import load_gzip_pickle
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    args = parse_args(argv)
    if not args.device:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    explicit_rnas = _parse_rna_ids(args.rna_ids)
    if args.smoke:
        rna_ids = explicit_rnas or [SMOKE_DEFAULT_RNA]
        n_trajectories = 1
        total_frames = 10
        target_ns = float((total_frames - 1) * STEP_PS / 1000.0)
        args.n_step = 10
        log_every = min(args.log_every, 5)
    else:
        rna_ids = explicit_rnas or list(DEFAULT_REPRESENTATIVE_RNAS)
        n_trajectories = int(args.n_trajectories)
        if args.total_frames is not None:
            total_frames = int(args.total_frames)
            target_ns = float((total_frames - 1) * STEP_PS / 1000.0)
        else:
            target_ns = float(args.target_ns)
            total_frames = int(round(target_ns * 1000.0 / STEP_PS)) + 1
        log_every = int(args.log_every)

    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}.")
    if total_frames < 2:
        raise ValueError(f"total_frames must be >= 2, got {total_frames}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "rollout_manifest.json"

    model, configs = _build_eval_model_and_config(args)

    # Resolve model_max_track_length safely (configs_base defaults to 30 when no config YAML).
    if args.model_max_track_length is not None:
        max_track = int(args.model_max_track_length)
    elif args.config is None:
        max_track = 5
    else:
        max_track = int(configs.get("model_max_track_length", 5))
    if max_track < 2:
        raise ValueError(f"model_max_track_length must be >= 2, got {max_track}.")
    configs.model_max_track_length = max_track
    model.model_max_track_length = max_track

    overlap_num = int(args.overlap_structure_num)
    if not (1 <= overlap_num < max_track):
        raise ValueError(
            f"overlap_structure_num must be strictly less than model_max_track_length "
            f"(1 <= {overlap_num} < {max_track} failed). Passing overlap >= max_track "
            f"causes out-of-distribution prefixes and full SSM recomputation every step."
        )
    configs.overlap_structure_num = overlap_num
    model.overlap_structure_num = overlap_num

    device = torch.device(args.device)
    amp_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.dtype]
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda" and args.dtype != "fp32"
        else nullcontext()
    )

    use_template = model.template_embedder.n_blocks > 0
    trajectory_records: list[dict[str, Any]] = []
    failures: dict[str, str] = {}

    def _build_manifest() -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model": "atmos",
            "checkpoint": str(args.checkpoint),
            "config": str(args.config) if args.config else None,
            "n_trajectories": n_trajectories,
            "target_ns": target_ns,
            "step_ps": STEP_PS,
            "n_steps_diffusion": int(args.n_step),
            "overlap_structure_num": overlap_num,
            "model_max_track_length": max_track,
            "seed": int(args.seed),
            "rna_ids": list(rna_ids),
            "trajectories": list(trajectory_records),
            "failures": dict(failures),
        }

    print(
        f"ATMOS 100ns rollout: rnas={len(rna_ids)} n_trajectories={n_trajectories} "
        f"total_frames={total_frames} ({target_ns:.1f} ns) n_step={args.n_step} "
        f"overlap={overlap_num} max_track={max_track} seed={args.seed} "
        f"smoke={args.smoke}",
        flush=True,
    )
    _atomic_write_json(manifest_path, _build_manifest())

    for rna_idx, rna_id in enumerate(rna_ids, start=1):
        rna_dir = args.output_dir / "trajectories" / rna_id
        rna_dir.mkdir(parents=True, exist_ok=True)
        topology_pdb = rna_dir / "topology.pdb"

        try:
            pkl_path = _locate_bioassembly_pickle(args.preprocessed_dir, rna_id)
            bio_dict = load_gzip_pickle(pkl_path)
            coords_stack = np.asarray(bio_dict["coords_stack"], dtype=np.float32)
            coord_mask_stack = (
                np.asarray(bio_dict["coord_mask_stack"], dtype=bool)
                if "coord_mask_stack" in bio_dict
                else np.any(coords_stack != 0, axis=-1)
            )
            f0_coords_np = np.asarray(coords_stack[0], dtype=np.float32)
            f0_mask_np = np.asarray(coord_mask_stack[0], dtype=bool)

            input_feature_dict, atom_array = _build_uncropped_rna_features(
                bio_dict, use_template_embedder=use_template
            )
            n_tokens = int(input_feature_dict["residue_index"].shape[-1])
            n_atoms = int(len(atom_array))
            if f0_coords_np.shape != (n_atoms, 3):
                raise ValueError(
                    f"{rna_id}: frame 0 coords shape {f0_coords_np.shape} != ({n_atoms}, 3)"
                )

            topo = _extract_canonical_topology_arrays(atom_array)
            if args.overwrite or not topology_pdb.is_file():
                _write_canonical_topology_pdb(
                    topology_pdb, topo, f0_coords_np, f0_mask_np
                )

            # Check if all trajectories already exist before running static trunk conditioning.
            pending_reps = [
                rep
                for rep in range(n_trajectories)
                if args.overwrite or not (rna_dir / f"traj_{rep}.npz").is_file()
            ]
            if not pending_reps:
                print(
                    f"[{rna_idx}/{len(rna_ids)}] {rna_id}: all {n_trajectories} trajectories "
                    f"already exist; reusing existing NPZ files.",
                    flush=True,
                )
                for rep in range(n_trajectories):
                    npz_path = rna_dir / f"traj_{rep}.npz"
                    existing = _inspect_existing_npz(npz_path)
                    traj_seed = _deterministic_rollout_seed(args.seed, rna_id, rep)
                    trajectory_records.append(
                        {
                            "rna_id": rna_id,
                            "n_tokens": n_tokens,
                            "n_atoms": n_atoms,
                            "trajectory_index": rep,
                            "seed": traj_seed,
                            "n_frames": existing["n_frames"],
                            "times_ps_min": existing["times_ps_min"],
                            "times_ps_max": existing["times_ps_max"],
                            "diverged": existing["diverged"],
                            "diverged_frame": existing["diverged_frame"],
                            "npz_path": str(npz_path.resolve()),
                            "topology_pdb": str(topology_pdb.resolve()),
                            "elapsed_seconds": 0.0,
                        }
                    )
                    _atomic_write_json(manifest_path, _build_manifest())
                continue

            print(
                f"[{rna_idx}/{len(rna_ids)}] {rna_id} (n_tokens={n_tokens}, n_atoms={n_atoms}): "
                f"running static Protenix conditioning once for {len(pending_reps)} pending trajectories.",
                flush=True,
            )
            input_feature_dict = to_device(input_feature_dict, device)
            with torch.no_grad():
                input_feature_dict = model.relative_position_encoding.generate_relp(
                    input_feature_dict
                )
                input_feature_dict = update_input_feature_dict(input_feature_dict)

                chunk_size = configs.infer_setting.chunk_size
                if getattr(configs.infer_setting, "dynamic_chunk_size", False):
                    chunk_size = model._get_dynamic_chunk_size(n_tokens)

                with amp_ctx:
                    s_inputs, s_init, z_init, s_static, z_static = (
                        model.get_static_conditioning(
                            input_feature_dict=input_feature_dict,
                            n_cycle=int(args.n_cycle),
                            inplace_safe=True,
                            chunk_size=chunk_size,
                        )
                    )

            for rep in range(n_trajectories):
                npz_path = rna_dir / f"traj_{rep}.npz"
                traj_seed = _deterministic_rollout_seed(args.seed, rna_id, rep)

                if npz_path.is_file() and not args.overwrite:
                    existing = _inspect_existing_npz(npz_path)
                    print(
                        f"  [{rna_id} rep={rep}] exists ({existing['n_frames']} frames); skipping.",
                        flush=True,
                    )
                    trajectory_records.append(
                        {
                            "rna_id": rna_id,
                            "n_tokens": n_tokens,
                            "n_atoms": n_atoms,
                            "trajectory_index": rep,
                            "seed": traj_seed,
                            "n_frames": existing["n_frames"],
                            "times_ps_min": existing["times_ps_min"],
                            "times_ps_max": existing["times_ps_max"],
                            "diverged": existing["diverged"],
                            "diverged_frame": existing["diverged_frame"],
                            "npz_path": str(npz_path.resolve()),
                            "topology_pdb": str(topology_pdb.resolve()),
                            "elapsed_seconds": 0.0,
                        }
                    )
                    _atomic_write_json(manifest_path, _build_manifest())
                    continue

                rep_t0 = time.time()
                seed_everything(seed=traj_seed, deterministic=False)
                try:
                    coords_valid, diverged, diverged_frame = rollout_long_trajectory(
                        model=model,
                        input_feature_dict=input_feature_dict,
                        s_inputs=s_inputs,
                        s_init=s_init,
                        z_init=z_init,
                        s_static=s_static,
                        z_static=z_static,
                        f0_coords_np=f0_coords_np,
                        f0_mask_np=f0_mask_np,
                        total_frames=total_frames,
                        overlap_structure_num=overlap_num,
                        n_step=int(args.n_step),
                        amp_ctx=amp_ctx,
                        chunk_size=chunk_size,
                        step_ps=STEP_PS,
                        log_every=log_every,
                        log_prefix=f"[{rna_id} rep={rep}]",
                    )
                except torch.cuda.OutOfMemoryError as oom_err:
                    failures[f"{rna_id}:rep{rep}"] = f"CUDA out of memory: {oom_err}"
                    print(
                        f"[ERROR] {rna_id} rep={rep} CUDA OOM: {oom_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                    _atomic_write_json(manifest_path, _build_manifest())
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

                elapsed = round(time.time() - rep_t0, 2)
                n_valid = int(coords_valid.shape[0])
                times_ps = np.arange(n_valid, dtype=np.float32) * np.float32(STEP_PS)

                _atomic_save_npz(
                    npz_path,
                    coords=coords_valid.astype(np.float32, copy=False),
                    times_ps=times_ps,
                    atom_names=topo["atom_names"],
                    res_ids=topo["res_ids"],
                    res_names=topo["res_names"],
                    chain_ids=topo["chain_ids"],
                    elements=topo["elements"],
                    coord_mask=f0_mask_np.astype(np.bool_, copy=False),
                    diverged=np.bool_(diverged),
                    diverged_frame=np.int32(diverged_frame),
                )

                rec = {
                    "rna_id": rna_id,
                    "n_tokens": n_tokens,
                    "n_atoms": n_atoms,
                    "trajectory_index": rep,
                    "seed": traj_seed,
                    "n_frames": n_valid,
                    "times_ps_min": float(times_ps[0]),
                    "times_ps_max": float(times_ps[-1]),
                    "diverged": bool(diverged),
                    "diverged_frame": int(diverged_frame),
                    "npz_path": str(npz_path.resolve()),
                    "topology_pdb": str(topology_pdb.resolve()),
                    "elapsed_seconds": elapsed,
                }
                trajectory_records.append(rec)
                _atomic_write_json(manifest_path, _build_manifest())
                print(
                    f"  [{rna_id} rep={rep}] saved {n_valid} frames "
                    f"(0..{times_ps[-1]:.0f} ps, diverged={diverged}) in {elapsed:.1f}s -> {npz_path}",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del s_inputs, s_init, z_init, s_static, z_static, input_feature_dict
        except torch.cuda.OutOfMemoryError as oom_err:
            failures[rna_id] = f"CUDA out of memory: {oom_err}"
            print(
                f"[ERROR] {rna_id} CUDA OOM: {oom_err}",
                file=sys.stderr,
                flush=True,
            )
            _atomic_write_json(manifest_path, _build_manifest())
        except Exception as exc:
            failures[rna_id] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            _atomic_write_json(manifest_path, _build_manifest())
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    final_manifest = _build_manifest()
    _atomic_write_json(manifest_path, final_manifest)
    print(
        f"Rollout complete: {len(trajectory_records)} trajectories saved, "
        f"{len(failures)} failures. Manifest: {manifest_path}",
        flush=True,
    )
    if not trajectory_records and failures:
        raise RuntimeError(f"All rollouts failed: {failures}")


if __name__ == "__main__":
    main()
