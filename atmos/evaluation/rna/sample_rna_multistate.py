"""Generate matched ATMOS RNA ensembles from experimental multi-state anchors.

Aligned 100% with the frozen 38-group ``multi_state_20261104`` benchmark
protocol (``sample.py`` and ``score.py``):
- Reads the frozen ``manifest.json`` (optionally remapping ``selected/...``
  paths under ``--dataset_root``) and verifies anchor SHA-256 checksums.
- Builds full-sequence canonical Protenix RNA ``AtomArray`` / ``TokenArray``
  (chain ``A``, ``label_seq_id`` ``1..L``) via ``SampleDictToFeatures`` and maps
  resolved heavy atoms from each experimental anchor ``*_rna.cif`` (using
  ``use_author_fields=False``, normalizing ``O1P/O2P/O3P -> OP1/OP2/OP3`` and
  single chain ``A``) into ``(f0_coords, f0_mask)`` so ``DynaSSMAA`` cleanly
  masks any missing anchor atoms/residues.
- Computes static Protenix trunk conditioning ONCE per group.
- Runs ``len(replicates) x samples_per_slot`` autoregressive rollouts of
  ``max(slots) + 1`` frames (default 3 x 2 x 4 = 24 predicted structures per
  group) across ``smoke`` and ``formal`` phases.
- Saves full-sequence CIFs (``rep{r}_slot{s}_sample{k}.cif`` with chain ``A``,
  ``label_seq_id`` ``1..L``, finite coordinates, and all ``C4'``/``C3'`` atoms),
  ``predictions.csv``, and ``complete.json`` directly consumable by ``score.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos.data.preprocessing.rna.prepare_rna_md import (
    CANONICAL_RNA_RESNAMES,
    RNA_RESNAME_ALIASES,
    canonicalize_atom_name,
)
from atmos.evaluation.rna.evaluate_rna_windows import (
    _build_eval_model_and_config,
    _build_uncropped_rna_features,
    _entity_poly_type_rna,
)

FIELDS = ("group_id", "anchor", "replicate", "slot", "sample", "prediction")


def output_cif_path(
    phase_dir: Path, group_id: str, replicate: int, slot: int, sample: int
) -> Path:
    """Return exact output CIF path expected by ``multi_state_20261104/score.py``."""
    return phase_dir / group_id / f"rep{replicate}_slot{slot}_sample{sample}.cif"


def resolve_anchor_path(
    group: Mapping[str, Any],
    *,
    dataset_root: Optional[Path] = None,
    manifest_dir: Optional[Path] = None,
) -> Path:
    """Resolve the experimental anchor CIF path and verify its SHA-256 digest."""
    anchor_label = str(group["anchor"])
    try:
        state = next(s for s in group["states"] if str(s["state"]) == anchor_label)
    except StopIteration as exc:
        raise ValueError(
            f"Anchor state {anchor_label!r} not found in group {group['group_id']!r}"
        ) from exc

    raw_path_str = str(state["path"])
    raw_path = Path(raw_path_str)
    candidates: list[Path] = [raw_path]

    if dataset_root is not None:
        normalized = raw_path_str.replace("\\", "/")
        marker = "selected/"
        if marker in normalized:
            rel_selected = normalized[normalized.index(marker) :]
            candidates.append(dataset_root / rel_selected)
        if not raw_path.is_absolute():
            candidates.append(dataset_root / raw_path)
        candidates.append(
            dataset_root / "selected" / str(group["group_id"]) / raw_path.name
        )

    if manifest_dir is not None and not raw_path.is_absolute():
        candidates.append(manifest_dir / raw_path)

    resolved: Optional[Path] = None
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate
            break

    if resolved is None:
        checked = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Anchor CIF not found for group {group['group_id']} "
            f"(anchor={anchor_label}). Checked: {checked}"
        )

    expected_sha = str(state["sha256"]).strip().lower()
    actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest().lower()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Experimental input changed (SHA-256 mismatch) for {group['group_id']} "
            f"anchor {anchor_label}: {resolved} "
            f"(expected {expected_sha}, got {actual_sha})"
        )
    return resolved


def _deterministic_multistate_seed(
    base_seed: int,
    group_id: str,
    replicate: Mapping[str, Any],
    sample_index: int,
) -> int:
    """Compute a deterministic, replicate- and sample-distinct 32-bit seed."""
    rep = int(replicate["replicate"])
    latent_seed = int(replicate.get("latent_seed", base_seed))
    bio_seed = int(replicate.get("bio_seed", base_seed + rep))
    decoder_seed = int(replicate.get("decoder_seed", 0))
    token = (
        f"{int(base_seed)}:{group_id}:rep{rep}:lat{latent_seed}:"
        f"bio{bio_seed}:dec{decoder_seed}:s{int(sample_index)}"
    ).encode("utf-8")
    return int(hashlib.sha256(token).hexdigest(), 16) % (2**32)


def _save_full_sequence_cif(
    path: Path,
    coordinate: Any,
    atom_array: Any,
    sample_name: str,
) -> Path:
    """Save full-sequence predicted RNA structure to ``path`` without dropping residues."""
    import torch
    from protenix.data.utils import save_structure_cif

    path.parent.mkdir(parents=True, exist_ok=True)
    coord_tensor = (
        coordinate.detach().cpu().float()
        if isinstance(coordinate, torch.Tensor)
        else torch.as_tensor(coordinate, dtype=torch.float32)
    )
    if not bool(torch.isfinite(coord_tensor).all().item()):
        raise ValueError(f"Refusing to write non-finite coordinates to {path}")

    save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=coord_tensor,
        output_fpath=str(path),
        entity_poly_type=_entity_poly_type_rna(atom_array),
        pdb_id=sample_name,
        save_wo_unresolved=False,
    )
    if not path.is_file():
        raise FileNotFoundError(f"Expected CIF output was not created: {path}")
    return path


def _build_multistate_group_inputs(
    group: Mapping[str, Any],
    anchor_cif_path: Path,
    *,
    use_template_embedder: bool,
) -> tuple[dict[str, Any], Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build full-sequence Protenix static features and anchor ``(f0_coords, f0_mask)``.

    Constructs the canonical single-chain RNA ``AtomArray`` (chain ``A``,
    ``res_id`` / ``label_seq_id`` strictly ``1..L``) from ``group["sequence"]``
    using ``SampleDictToFeatures``, builds ATMOS input features via
    ``_build_uncropped_rna_features``, and maps present heavy atoms from
    ``anchor_cif_path`` (read with ``use_author_fields=False``) into
    ``f0_coords`` (``float32[N_atom, 3]``) and ``f0_mask`` (``bool[N_atom]``).
    Unresolved/missing atoms or residues in the anchor have ``f0_mask == False``
    so ``DynaSSMAA`` masks them out cleanly, while the returned ``atom_array``
    retains the full ``1..L`` sequence for saving predicted CIFs.
    """
    from biotite.structure.io import pdbx

    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.tokenizer import AtomArrayTokenizer

    group_id = str(group["group_id"])
    sequence = str(group["sequence"]).strip().upper()
    if not sequence or any(ch not in CANONICAL_RNA_RESNAMES for ch in sequence):
        raise ValueError(
            f"{group_id}: expected canonical A/C/G/U sequence, got {sequence!r}"
        )
    seq_len = len(sequence)

    # 1. Construct full-sequence canonical Protenix AtomArray + TokenArray.
    single_sample_dict = {
        "name": group_id,
        "sequences": [
            {"rnaSequence": {"sequence": sequence, "count": 1}},
        ],
    }
    sample2feat = SampleDictToFeatures(
        single_sample_dict, extract_features_for_tfg=False
    )
    base_atom_array = sample2feat.get_atom_array()
    token_array = AtomArrayTokenizer(base_atom_array).get_token_array()

    if len(token_array) != seq_len:
        raise ValueError(
            f"{group_id}: token count mismatch (expected {seq_len}, got {len(token_array)})"
        )
    if set(str(c) for c in base_atom_array.chain_id) != {"A"}:
        raise ValueError(
            f"{group_id}: expected single canonical chain 'A', "
            f"got {sorted(set(str(c) for c in base_atom_array.chain_id))}"
        )
    if int(base_atom_array.res_id.min()) != 1 or int(base_atom_array.res_id.max()) != seq_len:
        raise ValueError(
            f"{group_id}: canonical AtomArray residue numbering must span 1..{seq_len}, "
            f"got {int(base_atom_array.res_id.min())}..{int(base_atom_array.res_id.max())}"
        )

    # Verify full-sequence AtomArray contains one C4' and one C3' per residue for score.py.
    for backbone_atom in ("C4'", "C3'"):
        bb = base_atom_array[base_atom_array.atom_name == backbone_atom]
        if len(bb) != seq_len or len(set(int(r) for r in bb.res_id)) != seq_len:
            raise ValueError(
                f"{group_id}: canonical AtomArray missing {backbone_atom} on some residues "
                f"(found {len(bb)}/{seq_len})"
            )

    bioassembly_dict = {
        "pdb_id": group_id.lower(),
        "atom_array": base_atom_array,
        "token_array": token_array,
        "sequences": sample2feat.entity_to_sequences,
        "entity_poly_type": sample2feat.entity_poly_type,
    }
    input_feature_dict, atom_array = _build_uncropped_rna_features(
        bioassembly_dict, use_template_embedder=use_template_embedder
    )

    # 2. Read experimental anchor CIF using canonical label fields (use_author_fields=False).
    anchor_atoms = pdbx.get_structure(
        pdbx.CIFFile.read(str(anchor_cif_path)),
        model=1,
        use_author_fields=False,
    )
    if np.asarray(anchor_atoms.coord).ndim == 3:
        anchor_atoms = anchor_atoms[0]
    if len(anchor_atoms) == 0:
        raise ValueError(f"{group_id}: empty anchor CIF {anchor_cif_path}")

    anchor_chains = {str(c) for c in anchor_atoms.chain_id}
    if len(anchor_chains) != 1:
        raise ValueError(
            f"{group_id}: expected single chain in anchor CIF {anchor_cif_path}, "
            f"got {sorted(anchor_chains)}"
        )

    # Normalize chain to 'A' and index heavy atoms by (label_seq_id, canonical_atom_name).
    anchor_lookup: dict[tuple[int, str], np.ndarray] = {}
    anchor_res_names: dict[int, set[str]] = {}
    for idx in range(len(anchor_atoms)):
        elem = str(anchor_atoms.element[idx]).strip().upper()
        if elem in ("H", "D"):
            continue
        coord = np.asarray(anchor_atoms.coord[idx], dtype=np.float32)
        if not np.isfinite(coord).all():
            continue
        res_id = int(anchor_atoms.res_id[idx])
        if res_id < 1 or res_id > seq_len:
            raise ValueError(
                f"{group_id}: anchor CIF {anchor_cif_path} has out-of-range "
                f"label_seq_id={res_id} for sequence length {seq_len}"
            )
        aname = canonicalize_atom_name(str(anchor_atoms.atom_name[idx]))
        if not elem:
            stripped = aname.lstrip("0123456789")
            if stripped.startswith(("H", "D")):
                continue
        raw_rname = str(anchor_atoms.res_name[idx]).strip().upper()
        anchor_res_names.setdefault(res_id, set()).add(raw_rname)
        anchor_lookup.setdefault((res_id, aname), coord)

    # Validate residue identities wherever canonical RNA residue names appear.
    mismatches: list[tuple[int, str, str]] = []
    noncanonical_positions: list[tuple[int, str]] = []
    for res_id, rnames in sorted(anchor_res_names.items()):
        expected_base = sequence[res_id - 1]
        if len(rnames) != 1:
            raise ValueError(
                f"{group_id}: inconsistent residue names at res_id={res_id}: {sorted(rnames)}"
            )
        raw_rname = next(iter(rnames))
        mapped = RNA_RESNAME_ALIASES.get(raw_rname)
        if mapped is not None:
            if mapped != expected_base:
                mismatches.append((res_id, expected_base, raw_rname))
        else:
            noncanonical_positions.append((res_id, raw_rname))
    if mismatches:
        raise ValueError(
            f"{group_id}: anchor residue mismatch vs manifest sequence at "
            f"(res_id, expected, anchor): {mismatches[:5]}"
        )
    if noncanonical_positions:
        logging.warning(
            "%s: anchor %s contains %d modified residue(s) mapped onto canonical sequence: %s",
            group_id,
            anchor_cif_path.name,
            len(noncanonical_positions),
            noncanonical_positions[:5],
        )

    # 3. Map anchor coordinates onto full-sequence AtomArray.
    n_atoms = len(atom_array)
    f0_coords = np.zeros((n_atoms, 3), dtype=np.float32)
    f0_mask = np.zeros(n_atoms, dtype=bool)
    for idx in range(n_atoms):
        res_id = int(atom_array.res_id[idx])
        aname = canonicalize_atom_name(str(atom_array.atom_name[idx]))
        coord = anchor_lookup.get((res_id, aname))
        if coord is not None:
            f0_coords[idx] = coord
            f0_mask[idx] = True

    resolved_atoms = int(f0_mask.sum())
    if resolved_atoms == 0:
        raise ValueError(
            f"{group_id}: zero atoms mapped from anchor CIF {anchor_cif_path}"
        )

    rep_mask = np.asarray(atom_array.distogram_rep_atom_mask, dtype=bool)
    resolved_rep_tokens = int((rep_mask & f0_mask).sum())
    if resolved_rep_tokens < 3:
        raise ValueError(
            f"{group_id}: too few resolved representative RNA tokens in anchor "
            f"({resolved_rep_tokens}/{seq_len})"
        )

    coverage_info = {
        "n_tokens": seq_len,
        "n_atoms": n_atoms,
        "resolved_atoms": resolved_atoms,
        "atom_coverage": resolved_atoms / float(n_atoms),
        "resolved_rep_tokens": resolved_rep_tokens,
        "token_rep_coverage": resolved_rep_tokens / float(seq_len),
    }
    return input_feature_dict, atom_array, f0_coords, f0_mask, coverage_info


def _run_phase(
    *,
    phase_name: str,
    model: Any,
    configs: Any,
    protocol: Mapping[str, Any],
    phase_dir: Path,
    steps: int,
    args: argparse.Namespace,
    device: Any,
    amp_ctx: Any,
    dataset_root: Optional[Path],
    manifest_dir: Path,
) -> dict[str, Any]:
    """Run one benchmark phase (``smoke`` or ``formal``) and write CSV + complete.json."""
    import torch

    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    phase_t0 = time.time()
    step_ps = int(protocol.get("step_ps", 100))
    if step_ps != 100:
        raise ValueError(
            f"ATMOS RNA checkpoint expects 100 ps step stride, got step_ps={step_ps}"
        )
    slots = [int(s) for s in protocol["slots"]]
    if not slots or any(s < 1 for s in slots) or len(set(slots)) != len(slots):
        raise ValueError(f"Invalid protocol slots: {slots}")
    max_slot = max(slots)
    total_frames = max_slot + 1
    samples_per_slot = int(protocol["samples_per_slot"])
    replicates = list(protocol["replicates"])
    groups = list(protocol["groups"])
    if not groups:
        raise ValueError(f"Phase {phase_name} has no groups to sample.")

    # Match sample.py: prevent accidental overwrite unless --overwrite is explicitly set.
    phase_dir.mkdir(parents=True, exist_ok=bool(args.overwrite))
    csv_path = phase_dir / "predictions.csv"
    complete_path = phase_dir / "complete.json"
    if not args.overwrite and (csv_path.exists() or complete_path.exists()):
        raise FileExistsError(
            f"Output already exists in {phase_dir}; pass --overwrite to replace."
        )

    # Set exact diffusion step count for this phase.
    configs.sample_diffusion.N_sample = 1
    configs.sample_diffusion.N_step = int(steps)

    expected = {
        (int(r["replicate"]), int(slot), int(sample_idx))
        for r in replicates
        for slot in slots
        for sample_idx in range(samples_per_slot)
    }
    use_template = model.template_embedder.n_blocks > 0
    failures: dict[str, str] = {}

    print(
        f"[{phase_name}] Starting ATMOS multi-state sampling: "
        f"groups={len(groups)} replicates={len(replicates)} "
        f"slots={slots} samples_per_slot={samples_per_slot} "
        f"n_step={steps} -> {phase_dir}",
        flush=True,
    )

    csv_mode = "w" if args.overwrite else "x"
    with csv_path.open(csv_mode, newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)

        for group_idx, group in enumerate(groups, start=1):
            group_id = str(group["group_id"])
            anchor_label = str(group["anchor"])
            (phase_dir / group_id).mkdir(parents=True, exist_ok=bool(args.overwrite))

            group_t0 = time.time()
            try:
                anchor_cif = resolve_anchor_path(
                    group,
                    dataset_root=dataset_root,
                    manifest_dir=manifest_dir,
                )
                (
                    input_feature_dict,
                    atom_array,
                    f0_coords_np,
                    f0_mask_np,
                    cov,
                ) = _build_multistate_group_inputs(
                    group,
                    anchor_cif,
                    use_template_embedder=use_template,
                )
                n_tokens = int(cov["n_tokens"])
                output_atom_array = deepcopy(atom_array)

                # Run static Protenix trunk conditioning ONCE per group.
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

                f0_coord_t = (
                    torch.from_numpy(f0_coords_np.copy())
                    .to(device=device, dtype=torch.float32)
                    .view(1, 1, -1, 3)
                )
                f0_mask_t = (
                    torch.from_numpy(f0_mask_np.astype(np.float32).copy())
                    .to(device=device, dtype=torch.float32)
                    .view(1, 1, -1)
                )
                intervals_t = torch.ones(
                    (1, total_frames - 1), device=device, dtype=torch.float32
                )

                rows: list[tuple[int, int, int, Path]] = []
                for replicate in replicates:
                    rep = int(replicate["replicate"])
                    for sample_idx in range(samples_per_slot):
                        rollout_seed = _deterministic_multistate_seed(
                            args.seed, group_id, replicate, sample_idx
                        )
                        seed_everything(seed=rollout_seed, deterministic=False)

                        input_feature_dict["coordinate"] = f0_coord_t
                        input_feature_dict["coordinate_mask"] = f0_mask_t
                        input_feature_dict["intervals"] = intervals_t
                        input_feature_dict["prefix_batch_padding_mask"] = None

                        with torch.no_grad(), amp_ctx:
                            pred_traj = model.rollout_dynamic_trajectory(
                                input_feature_dict=input_feature_dict,
                                s_inputs=s_inputs,
                                s_init=s_init,
                                z_init=z_init,
                                s=s_static,
                                z=z_static,
                                infer_trajectory_max_length=total_frames,
                                inplace_safe=True,
                                chunk_size=chunk_size,
                            )

                        if not bool(torch.isfinite(pred_traj).all().item()):
                            raise ValueError(
                                f"Non-finite ATMOS coordinates for {group_id} "
                                f"(rep={rep}, sample={sample_idx})"
                            )

                        pred_np = (
                            pred_traj[0].detach().cpu().float().numpy()
                        )  # [total_frames, N_atom, 3]
                        del pred_traj

                        for slot in slots:
                            cif_out = output_cif_path(
                                phase_dir, group_id, rep, slot, sample_idx
                            )
                            written = _save_full_sequence_cif(
                                path=cif_out,
                                coordinate=pred_np[slot],
                                atom_array=output_atom_array,
                                sample_name=f"{group_id}_{cif_out.stem}",
                            )
                            rows.append((rep, slot, sample_idx, written))

                del s_inputs, s_init, z_init, s_static, z_static, input_feature_dict
                del f0_coord_t, f0_mask_t, intervals_t

            except torch.cuda.OutOfMemoryError as error:
                logging.error("CUDA out of memory for %s: %s", group_id, error)
                failures[group_id] = "CUDA out of memory"
            else:
                if len(rows) != len(expected) or {r[:3] for r in rows} != expected:
                    raise ValueError(
                        f"Incorrect sample count or IDs for {group_id}: "
                        f"got {len(rows)}, expected {len(expected)}"
                    )
                for rep, slot, sample_idx, path in rows:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    writer.writerow(
                        (
                            group_id,
                            anchor_label,
                            rep,
                            slot,
                            sample_idx,
                            str(path.resolve()),
                        )
                    )
                handle.flush()
                elapsed_g = time.time() - group_t0
                print(
                    f"[{phase_name} {group_idx}/{len(groups)}] {group_id} "
                    f"L={n_tokens} anchor={anchor_label} "
                    f"atom_cov={cov['atom_coverage']:.3f} "
                    f"samples={len(rows)} elapsed={elapsed_g:.1f}s",
                    flush=True,
                )
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if len(failures) == len(groups):
        raise RuntimeError(f"All groups failed in phase {phase_name}: {failures}")

    completion = {
        "failures": failures,
        "method": "atmos",
        "checkpoint": str(args.checkpoint),
        "config": str(args.config) if args.config else None,
        "n_step": int(steps),
        "seed": int(args.seed),
        "elapsed_seconds": round(time.time() - phase_t0, 2),
    }
    complete_path.write_text(json.dumps(completion, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{phase_name}] Complete: succeeded={len(groups) - len(failures)}/{len(groups)} "
        f"failures={len(failures)} elapsed={completion['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return completion


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample ATMOS ensembles on the 38-group RNA multi-state benchmark."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--model_name", type=str, default="protenix_base_default_v1.0.0"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=None,
        help=(
            "Optional dataset root (e.g. /scratch/csiv212/rnaconformers/"
            "rna_multi_state_dataset_20261104) used to remap selected/... paths "
            "if manifest paths are not directly present on this host."
        ),
    )
    parser.add_argument(
        "--output_dir",
        "--output",
        dest="output_dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--n_step", type=int, default=50)
    parser.add_argument("--smoke_n_step", type=int, default=20)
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
    parser.add_argument("--skip_smoke", action="store_true")
    parser.add_argument("--smoke_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import torch

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.device:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest file not found: {args.manifest}")

    protocol = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not protocol.get("groups"):
        raise ValueError(f"Manifest contains no groups: {args.manifest}")

    model, configs = _build_eval_model_and_config(args)

    # Ensure model_max_track_length and overlap_structure_num are safe even if slots > 4.
    if args.config is None:
        max_track = 5
    else:
        max_track = int(configs.get("model_max_track_length", 5))
    configs.model_max_track_length = max_track
    model.model_max_track_length = max_track
    safe_overlap = min(2, max(1, max_track - 1))
    configs.overlap_structure_num = safe_overlap
    model.overlap_structure_num = safe_overlap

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

    manifest_dir = args.manifest.resolve().parent
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_smoke:
        smoke_group = min(
            protocol["groups"],
            key=lambda g: (len(g["sequence"]), str(g["group_id"])),
        )
        smoke_protocol = {
            **protocol,
            "groups": [smoke_group],
            "samples_per_slot": 1,
            "replicates": protocol["replicates"][:1],
        }
        _run_phase(
            phase_name="smoke",
            model=model,
            configs=configs,
            protocol=smoke_protocol,
            phase_dir=args.output_dir / "smoke",
            steps=int(args.smoke_n_step),
            args=args,
            device=device,
            amp_ctx=amp_ctx,
            dataset_root=args.dataset_root,
            manifest_dir=manifest_dir,
        )

    if not args.smoke_only:
        _run_phase(
            phase_name="formal",
            model=model,
            configs=configs,
            protocol=protocol,
            phase_dir=args.output_dir / "formal",
            steps=int(args.n_step),
            args=args,
            device=device,
            amp_ctx=amp_ctx,
            dataset_root=args.dataset_root,
            manifest_dir=manifest_dir,
        )


if __name__ == "__main__":
    main()
