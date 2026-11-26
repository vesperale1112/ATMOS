"""Fast single-topology preprocessing of RNA MD trajectories for ATMOS.

Supports both compressed ``<rna_id>.zip`` archives and uncompressed ``<rna_id>/``
directories containing per-frame GROMACS RNA PDB snapshots (``*_<time>ps.pdb``).

For each RNA trajectory:
1. Auto-detects zip archive or directory, parses timestamps in ps, and sorts
   strictly ascending.
2. Reads frame 0, strips hydrogens/waters/ions, standardizes canonical RNA
   residue names (A/C/G/U) and phosphate oxygen atom names (O1P/O2P -> OP1/OP2),
   normalizes blank chain IDs to ``A`` (and multi-chain IDs to A, B, ...), and
   renumbers residues contiguously ``1..N`` per chain using a fixed residue map.
3. Calls ``pdb_to_cif`` and ``DataPipeline.get_data_from_mmcif(..., dataset="Distillation")``
   ONCE per RNA to obtain the exact Protenix template ``AtomArray``, ``TokenArray``,
   and dataset index entries.
4. Parses heavy-atom coordinates for all ``T`` frames directly into compact
   ``coords_stack`` (``float32[T, N_atom, 3]``), ``coord_mask_stack``
   (``bool[T, N_atom]``), and ``frame_times_ps`` (``float32[T]``) aligned to
   ``bioassembly_dict["atom_array"]``.
5. Saves train and validation splits under ``<output_dir>/rna_md_train/``,
   ``<output_dir>/rna_md_valid/``, ``rna_md_train.csv``, ``rna_md_valid.csv``,
   and ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SPLIT_JSON = (
    Path(__file__).resolve().parent / "splits" / "main_rna_split.json"
)

TIMESTAMP_RE = re.compile(r"_(\d+)ps\.pdb$", re.IGNORECASE)

CANONICAL_RNA_RESNAMES = frozenset({"A", "C", "G", "U"})
RNA_RESNAME_ALIASES: dict[str, str] = {
    "A": "A",
    "RA": "A",
    "ADE": "A",
    "A5": "A",
    "A3": "A",
    "RA5": "A",
    "RA3": "A",
    "AMP": "A",
    "C": "C",
    "RC": "C",
    "CYT": "C",
    "C5": "C",
    "C3": "C",
    "RC5": "C",
    "RC3": "C",
    "CMP": "C",
    "G": "G",
    "RG": "G",
    "GUA": "G",
    "G5": "G",
    "G3": "G",
    "RG5": "G",
    "RG3": "G",
    "GMP": "G",
    "U": "U",
    "RU": "U",
    "URA": "U",
    "U5": "U",
    "U3": "U",
    "RU5": "U",
    "RU3": "U",
    "UMP": "U",
}

WATER_RESNAMES = frozenset(
    {"HOH", "WAT", "SOL", "TIP", "TIP3", "TIP4", "OPC", "SPC", "H2O"}
)
ION_RESNAMES = frozenset(
    {
        "NA",
        "NA+",
        "SOD",
        "K",
        "K+",
        "POT",
        "CL",
        "CL-",
        "CLA",
        "MG",
        "MG2",
        "MG2+",
        "CA",
        "CA2",
        "CA2+",
        "ZN",
        "ZN2",
        "MN",
        "FE",
        "CU",
        "LI",
        "CS",
        "RB",
        "SR",
        "BA",
        "NH4",
        "ION",
    }
)

ATOM_NAME_ALIASES: dict[str, str] = {
    "O1P": "OP1",
    "O2P": "OP2",
    "O3P": "OP3",
}

IGNORED_DIR_NAMES = frozenset({"__MACOSX"})


@dataclass(frozen=True)
class TrajectorySource:
    """Represents a single RNA trajectory stored as a zip archive or directory."""

    rna_id: str
    path: Path
    source_type: str  # "zip" or "dir"


@dataclass(frozen=True)
class FrameRef:
    """Represents one timestamped PDB frame inside a zip archive or directory."""

    time_ps: int
    location: str  # zip member name or filesystem path


def normalize_rna_id(raw_id: str) -> str:
    """Normalize an RNA identifier (strip trailing slashes and optional .zip)."""
    name = raw_id.strip().rstrip("/")
    name = Path(name).name
    if name.lower().endswith(".zip"):
        name = name[:-4]
    return name


def _int_to_chain_id(index: int) -> str:
    """Convert 1-based chain index to A..Z, AA.. (same convention as Protenix)."""
    if index < 1:
        raise ValueError(f"Chain index must be >= 1, got {index}")
    chars: list[str] = []
    while index > 0:
        index, rem = divmod(index - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def canonicalize_res_name(raw_res_name: str) -> Optional[str]:
    """Map an RNA residue name alias to canonical A/C/G/U, or None if water/ion."""
    cleaned = raw_res_name.strip().upper()
    if not cleaned or cleaned in WATER_RESNAMES or cleaned in ION_RESNAMES:
        return None
    if cleaned in RNA_RESNAME_ALIASES:
        return RNA_RESNAME_ALIASES[cleaned]
    raise ValueError(
        f"Unsupported residue name {raw_res_name!r}; expected canonical RNA A/C/G/U "
        "(or RA/RC/RG/RU/ADE/CYT/GUA/URA aliases)."
    )


def canonicalize_atom_name(raw_atom_name: str) -> str:
    """Canonicalize PDB v2 / GROMACS RNA heavy-atom names to wwPDB v3 / CCD names."""
    name = raw_atom_name.strip().upper()
    if "*" in name:
        name = name.replace("*", "'")
    return ATOM_NAME_ALIASES.get(name, name)


def _infer_element(atom_name: str, raw_element: str) -> str:
    """Return uppercase element symbol, inferring from atom name if column 77-78 is blank."""
    elem = raw_element.strip().upper()
    if elem:
        return elem
    stripped = atom_name.strip().lstrip("0123456789").upper()
    if not stripped:
        return ""
    return stripped[0]


def _is_hydrogen(atom_name: str, element: str) -> bool:
    """Determine whether an atom record is hydrogen/deuterium."""
    if element in ("H", "D"):
        return True
    stripped = atom_name.strip().lstrip("0123456789").upper()
    return stripped.startswith("H") or stripped.startswith("D")


def _is_ignored_member(name: str) -> bool:
    """Ignore hidden files and macOS archive metadata."""
    parts = Path(name).parts
    return any(
        part.startswith(".") or part in IGNORED_DIR_NAMES for part in parts
    )


def parse_timestamp_ps(filename: str) -> Optional[int]:
    """Extract frame timestamp in picoseconds from a filename like *_58900ps.pdb."""
    base = Path(filename).name
    if base.startswith("."):
        return None
    match = TIMESTAMP_RE.search(base)
    if match is None:
        return None
    return int(match.group(1))


def discover_rna_trajectory_sources(
    raw_data_root: Path | str,
) -> dict[str, TrajectorySource]:
    """Auto-detect both ``<rna_id>.zip`` archives and uncompressed ``<rna_id>/`` directories.

    Ignores non-trajectory files (``.pt``, ``.json``, ``.csv``, hidden files, etc.).
    If both an uncompressed directory with PDB frames and a ``.zip`` archive exist
    for the same ``rna_id``, the uncompressed directory is preferred.
    """
    root = Path(raw_data_root)
    if not root.exists():
        raise FileNotFoundError(f"Raw data root does not exist: {root}")

    sources: dict[str, TrajectorySource] = {}
    entries = sorted(root.iterdir(), key=lambda p: p.name)

    # First register .zip archives.
    for entry in entries:
        if entry.name.startswith(".") or entry.name in IGNORED_DIR_NAMES:
            continue
        if entry.is_file() and entry.suffix.lower() == ".zip":
            rna_id = normalize_rna_id(entry.name)
            sources[rna_id] = TrajectorySource(
                rna_id=rna_id, path=entry, source_type="zip"
            )

    # Then register uncompressed directories containing *.pdb frames (preferred over zip).
    for entry in entries:
        if entry.name.startswith(".") or entry.name in IGNORED_DIR_NAMES:
            continue
        if entry.is_dir():
            has_pdb = any(
                not _is_ignored_member(str(p.relative_to(entry)))
                for p in entry.rglob("*.pdb")
                if p.is_file()
            )
            if has_pdb:
                rna_id = normalize_rna_id(entry.name)
                sources[rna_id] = TrajectorySource(
                    rna_id=rna_id, path=entry, source_type="dir"
                )

    return sources


def list_trajectory_frames(source: TrajectorySource) -> list[FrameRef]:
    """List and strictly sort all timestamped PDB frames in a zip or directory source."""
    frames: list[FrameRef] = []
    if source.source_type == "zip":
        with zipfile.ZipFile(source.path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or _is_ignored_member(member):
                    continue
                if not member.lower().endswith(".pdb"):
                    continue
                ts = parse_timestamp_ps(member)
                if ts is None:
                    continue
                frames.append(FrameRef(time_ps=ts, location=member))
    elif source.source_type == "dir":
        for pdb_path in source.path.rglob("*.pdb"):
            if not pdb_path.is_file():
                continue
            rel = str(pdb_path.relative_to(source.path))
            if _is_ignored_member(rel):
                continue
            ts = parse_timestamp_ps(pdb_path.name)
            if ts is None:
                continue
            frames.append(FrameRef(time_ps=ts, location=str(pdb_path)))
    else:
        raise ValueError(f"Unsupported source_type: {source.source_type}")

    if not frames:
        raise ValueError(
            f"No timestamped (*_<time>ps.pdb) frames found in {source.path}"
        )

    frames.sort(key=lambda f: (f.time_ps, f.location))
    seen_ts: set[int] = set()
    for frame in frames:
        if frame.time_ps in seen_ts:
            raise ValueError(
                f"Duplicate timestamp {frame.time_ps} ps in trajectory {source.rna_id}"
            )
        seen_ts.add(frame.time_ps)
    return frames


def read_frame_text(
    source: TrajectorySource,
    frame: FrameRef,
    zip_handle: Optional[zipfile.ZipFile] = None,
) -> str:
    """Read UTF-8 PDB text for a single frame from a zip archive or filesystem."""
    if source.source_type == "zip":
        if zip_handle is not None:
            return zip_handle.read(frame.location).decode("utf-8", errors="replace")
        with zipfile.ZipFile(source.path, "r") as zf:
            return zf.read(frame.location).decode("utf-8", errors="replace")
    return Path(frame.location).read_text(encoding="utf-8", errors="replace")


def parse_heavy_pdb_records(pdb_text: str) -> list[dict[str, Any]]:
    """Parse model-1 heavy RNA atoms from PDB text, stripping hydrogens/waters/ions."""
    records: list[dict[str, Any]] = []
    seen_atom_keys: set[tuple[str, int, str, str]] = set()
    saw_atom = False

    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            if saw_atom:
                break
            continue
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue

        raw_res_name = line[17:20].strip()
        canon_res_name = canonicalize_res_name(raw_res_name)
        if canon_res_name is None:
            continue

        raw_atom_name = line[12:16].strip()
        raw_element = line[76:78] if len(line) >= 78 else ""
        element = _infer_element(raw_atom_name, raw_element)
        if _is_hydrogen(raw_atom_name, element):
            continue

        altloc = line[16] if len(line) > 16 else " "
        source_chain_id = line[21] if len(line) > 21 else " "
        source_res_id_str = line[22:26].strip()
        source_res_id = int(source_res_id_str)
        source_ins_code = line[26] if len(line) > 26 else " "
        canon_atom_name = canonicalize_atom_name(raw_atom_name)

        # Keep first altloc encountered for each (residue, atom) pair.
        atom_key = (source_chain_id, source_res_id, source_ins_code, canon_atom_name)
        if atom_key in seen_atom_keys:
            continue
        if altloc not in (" ", "", "A", "1"):
            # Only skip non-primary altloc if primary wasn't seen yet? Accept first encountered.
            pass
        seen_atom_keys.add(atom_key)

        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        occupancy = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
        b_factor = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0

        saw_atom = True
        records.append(
            {
                "source_chain_id": source_chain_id,
                "source_res_id": source_res_id,
                "source_res_id_str": source_res_id_str,
                "source_ins_code": source_ins_code,
                "res_name": canon_res_name,
                "atom_name": canon_atom_name,
                "element": element,
                "x": x,
                "y": y,
                "z": z,
                "occupancy": occupancy,
                "b_factor": b_factor,
            }
        )

    if not records:
        raise ValueError("PDB frame contains no canonical RNA heavy atoms.")
    return records


def build_residue_map(
    records: Sequence[Mapping[str, Any]], rna_id: str
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], tuple[str, int, str]]]:
    """Construct a fixed source -> normalized (chain A.., res_id 1..N) residue map."""
    ordered_residues: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    ordered_chains: list[str] = []

    for rec in records:
        key = (
            str(rec["source_chain_id"]),
            int(rec["source_res_id"]),
            str(rec["source_ins_code"]),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_residues.append(
                {
                    "source_chain_id": key[0],
                    "source_res_id": key[1],
                    "source_ins_code": key[2],
                    "res_name": str(rec["res_name"]),
                }
            )
            if key[0] not in ordered_chains:
                ordered_chains.append(key[0])

    if not ordered_residues:
        raise ValueError(f"Empty residue map for {rna_id}")

    source_to_query_chain = {
        src_chain: _int_to_chain_id(i)
        for i, src_chain in enumerate(ordered_chains, start=1)
    }
    res_counter_by_chain: dict[str, int] = {c: 0 for c in ordered_chains}
    key_to_query: dict[tuple[str, int, str], tuple[str, int, str]] = {}

    for item in ordered_residues:
        src_chain = item["source_chain_id"]
        res_counter_by_chain[src_chain] += 1
        q_chain = source_to_query_chain[src_chain]
        q_res_id = res_counter_by_chain[src_chain]
        item["query_chain_id"] = q_chain
        item["query_res_id"] = q_res_id
        key = (src_chain, item["source_res_id"], item["source_ins_code"])
        key_to_query[key] = (q_chain, q_res_id, item["res_name"])

    return ordered_residues, key_to_query


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """Format atom name into 4-character PDB column 13-16 field."""
    if len(atom_name) >= 4:
        return atom_name[:4]
    if len(element) == 2:
        return f"{atom_name:<4s}"
    return f" {atom_name:<3s}"


def write_normalized_pdb(
    records: Sequence[Mapping[str, Any]],
    key_to_query: Mapping[tuple[str, int, str], tuple[str, int, str]],
    output_pdb_path: Path | str,
) -> None:
    """Write a clean heavy-atom normalized RNA PDB (chains A.., res_id 1..N)."""
    lines: list[str] = ["MODEL        1"]
    serial = 0
    prev_chain: Optional[str] = None
    for rec in records:
        key = (
            str(rec["source_chain_id"]),
            int(rec["source_res_id"]),
            str(rec["source_ins_code"]),
        )
        q_chain, q_res_id, res_name = key_to_query[key]
        if prev_chain is not None and q_chain != prev_chain:
            lines.append("TER")
        prev_chain = q_chain
        serial += 1
        atom_field = _format_pdb_atom_name(str(rec["atom_name"]), str(rec["element"]))
        lines.append(
            f"ATOM  {serial % 100000:5d} {atom_field:4s} {res_name:>3s} "
            f"{q_chain[0]:1s}{q_res_id:4d}    "
            f"{float(rec['x']):8.3f}{float(rec['y']):8.3f}{float(rec['z']):8.3f}"
            f"{float(rec['occupancy']):6.2f}{float(rec['b_factor']):6.2f}"
            f"          {str(rec['element']):>2s}  "
        )
    lines.append("TER")
    lines.append("ENDMDL")
    lines.append("END")
    Path(output_pdb_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_source_atom_lookup(
    atom_array: Any,
    residue_map: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str, str], int]:
    """Build a direct lookup from raw PDB (chain, res_id_str, ins_code, atom_name) to atom_array idx.

    Includes both canonical CCD atom names (OP1/OP2/OP3) and legacy/GROMACS aliases
    (O1P/O2P/O3P, ``*`` prime variants) for zero-overhead per-frame parsing.
    """
    has_label_asym = (
        hasattr(atom_array, "get_annotation_categories")
        and "label_asym_id" in atom_array.get_annotation_categories()
    )
    chain_arr = atom_array.label_asym_id if has_label_asym else atom_array.chain_id

    target_lookup: dict[tuple[str, int, str], int] = {}
    for idx in range(len(atom_array)):
        q_chain = str(chain_arr[idx])
        q_res_id = int(atom_array.res_id[idx])
        a_name = str(atom_array.atom_name[idx]).strip().upper()
        target_lookup[(q_chain, q_res_id, a_name)] = idx

    # Build reverse alias map: canonical -> all accepted raw names.
    canon_to_raw_names: dict[str, list[str]] = {}
    for raw_alias, canon_name in ATOM_NAME_ALIASES.items():
        canon_to_raw_names.setdefault(canon_name, []).append(raw_alias)

    # Group atom names per (q_chain, q_res_id).
    res_to_atoms: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for (q_chain, q_res_id, a_name), idx in target_lookup.items():
        res_to_atoms.setdefault((q_chain, q_res_id), []).append((a_name, idx))

    source_lookup: dict[tuple[str, str, str, str], int] = {}
    for item in residue_map:
        src_chain = str(item["source_chain_id"])
        src_res_id_str = str(int(item["source_res_id"]))
        src_ins = str(item["source_ins_code"])
        q_key = (str(item["query_chain_id"]), int(item["query_res_id"]))
        for canon_name, idx in res_to_atoms.get(q_key, []):
            candidate_names = [canon_name]
            candidate_names.extend(canon_to_raw_names.get(canon_name, []))
            if "'" in canon_name:
                candidate_names.append(canon_name.replace("'", "*"))
            for name_variant in candidate_names:
                source_lookup[(src_chain, src_res_id_str, src_ins, name_variant)] = idx

    return source_lookup


def extract_frame_coords_fast(
    pdb_text: str,
    source_lookup: Mapping[tuple[str, str, str, str], int],
    coords_out: np.ndarray,
    mask_out: np.ndarray,
) -> int:
    """Parse one PDB frame's heavy-atom coordinates directly into pre-allocated arrays."""
    filled = 0
    saw_atom = False
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            if saw_atom:
                break
            continue
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        if len(line) >= 78:
            elem = line[76:78].strip()
            if elem == "H" or elem == "D":
                continue
        key = (
            line[21],
            line[22:26].strip(),
            line[26],
            line[12:16].strip().upper(),
        )
        idx = source_lookup.get(key)
        if idx is None:
            continue
        saw_atom = True
        if mask_out[idx]:
            continue
        coords_out[idx, 0] = float(line[30:38])
        coords_out[idx, 1] = float(line[38:46])
        coords_out[idx, 2] = float(line[46:54])
        mask_out[idx] = True
        filled += 1
    return filled


def preprocess_single_rna(
    source: TrajectorySource,
    save_dir: Path,
    tmp_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Preprocess one RNA trajectory into a compact ``<pdb_id>.pkl.gz`` file."""
    from protenix.data.pipeline.data_pipeline import DataPipeline
    from protenix.data.utils import pdb_to_cif
    from protenix.utils.file_io import dump_gzip_pickle, load_gzip_pickle

    rna_id = source.rna_id
    pdb_id = rna_id.lower()
    save_path = save_dir / f"{pdb_id}.pkl.gz"

    if save_path.is_file() and not overwrite:
        cached = load_gzip_pickle(save_path)
        cached_indices = cached.get("sample_indices_list")
        if cached_indices:
            return {
                "rna_id": rna_id,
                "pdb_id": pdb_id,
                "source_type": source.source_type,
                "n_frames": int(cached["coords_stack"].shape[0]),
                "n_atoms": int(cached["coords_stack"].shape[1]),
                "n_tokens": int(cached["num_tokens"]),
                "resolved_atoms_f0": int(cached["coord_mask_stack"][0].sum()),
                "skipped_existing": True,
                "sample_indices_list": cached_indices,
            }

    frames = list_trajectory_frames(source)
    frame_times_ps = np.asarray([f.time_ps for f in frames], dtype=np.float32)

    zip_handle = (
        zipfile.ZipFile(source.path, "r") if source.source_type == "zip" else None
    )
    try:
        frame0_text = read_frame_text(source, frames[0], zip_handle=zip_handle)
        frame0_records = parse_heavy_pdb_records(frame0_text)
        residue_map, key_to_query = build_residue_map(frame0_records, rna_id=rna_id)

        with tempfile.TemporaryDirectory(
            prefix=f"{pdb_id}_", dir=str(tmp_root)
        ) as work_dir:
            work_path = Path(work_dir)
            filtered_pdb_path = work_path / f"{pdb_id}_frame0.pdb"
            cif_path = work_path / f"{pdb_id}_frame0.cif"
            write_normalized_pdb(frame0_records, key_to_query, filtered_pdb_path)
            pdb_to_cif(
                input_fname=str(filtered_pdb_path),
                output_fname=str(cif_path),
                entry_id=pdb_id,
            )
            sample_indices_list, bioassembly_dict = DataPipeline.get_data_from_mmcif(
                mmcif=str(cif_path),
                dataset="Distillation",
            )

        if (
            not sample_indices_list
            or bioassembly_dict.get("atom_array") is None
            or "token_array" not in bioassembly_dict
        ):
            raise RuntimeError(
                f"{rna_id}: DataPipeline.get_data_from_mmcif returned empty bioassembly."
            )

        atom_array = bioassembly_dict["atom_array"]
        n_frames = len(frames)
        n_atoms = len(atom_array)
        source_lookup = build_source_atom_lookup(atom_array, residue_map)

        coords_stack = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
        coord_mask_stack = np.zeros((n_frames, n_atoms), dtype=np.bool_)

        # Populate frame 0 from already-read text, then frames 1..T-1.
        extract_frame_coords_fast(
            frame0_text, source_lookup, coords_stack[0], coord_mask_stack[0]
        )
        expected_resolved = int(coord_mask_stack[0].sum())
        if expected_resolved == 0:
            raise RuntimeError(
                f"{rna_id}: frame 0 mapped zero atoms onto template AtomArray."
            )

        # Verify frame 0 aligns cleanly with DistillationMMCIFParser coordinates.
        both_resolved = coord_mask_stack[0] & np.asarray(
            atom_array.is_resolved, dtype=bool
        )
        if not np.any(both_resolved):
            raise RuntimeError(
                f"{rna_id}: no overlapping resolved atoms between frame 0 and parsed mmCIF."
            )
        max_f0_diff = float(
            np.max(
                np.abs(
                    coords_stack[0, both_resolved] - atom_array.coord[both_resolved]
                )
            )
        )
        if max_f0_diff > 1e-2:
            raise RuntimeError(
                f"{rna_id}: frame 0 coordinate mismatch vs parsed mmCIF ({max_f0_diff:.4f} A)."
            )

        for frame_idx in range(1, n_frames):
            frame_text = read_frame_text(
                source, frames[frame_idx], zip_handle=zip_handle
            )
            filled = extract_frame_coords_fast(
                frame_text,
                source_lookup,
                coords_stack[frame_idx],
                coord_mask_stack[frame_idx],
            )
            if filled == 0:
                raise RuntimeError(
                    f"{rna_id}: frame {frame_idx} ({frames[frame_idx].time_ps} ps) "
                    "mapped zero atoms."
                )
    finally:
        if zip_handle is not None:
            zip_handle.close()

    # Keep template atom_array synced with frame 0 and store compact trajectory arrays.
    atom_array.coord = coords_stack[0].copy()
    atom_array.set_annotation("is_resolved", coord_mask_stack[0].copy())
    bioassembly_dict["atom_array"] = atom_array
    bioassembly_dict["pdb_id"] = pdb_id
    bioassembly_dict["rna_id"] = rna_id
    bioassembly_dict["coords_stack"] = coords_stack
    bioassembly_dict["coord_mask_stack"] = coord_mask_stack
    bioassembly_dict["frame_times_ps"] = frame_times_ps
    bioassembly_dict["residue_map"] = residue_map
    bioassembly_dict["source_type"] = source.source_type

    for row in sample_indices_list:
        row["pdb_id"] = pdb_id
    bioassembly_dict["sample_indices_list"] = sample_indices_list

    save_dir.mkdir(parents=True, exist_ok=True)
    tmp_save_path = save_dir / f".{pdb_id}.pkl.gz.tmp.{os.getpid()}"
    try:
        dump_gzip_pickle(bioassembly_dict, tmp_save_path)
        os.replace(tmp_save_path, save_path)
    finally:
        if tmp_save_path.exists():
            tmp_save_path.unlink()

    return {
        "rna_id": rna_id,
        "pdb_id": pdb_id,
        "source_type": source.source_type,
        "n_frames": n_frames,
        "n_atoms": n_atoms,
        "n_tokens": int(bioassembly_dict["num_tokens"]),
        "resolved_atoms_f0": expected_resolved,
        "skipped_existing": False,
        "sample_indices_list": sample_indices_list,
    }


def _write_indices_csv(rows: Sequence[Mapping[str, Any]], csv_path: Path) -> None:
    """Write Protenix-compatible indices CSV with non-numeric quoting."""
    import pandas as pd

    df = pd.DataFrame(list(rows))
    if not df.empty and {"pdb_id", "chain_1_id", "chain_2_id"}.issubset(df.columns):
        df = df.sort_values(["pdb_id", "chain_1_id", "chain_2_id"]).reset_index(
            drop=True
        )
    tmp_path = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
    os.replace(tmp_path, csv_path)


def _resolve_trajectory_source(
    rid: str, sources: Mapping[str, TrajectorySource]
) -> Optional[TrajectorySource]:
    """Resolve `rid` in `sources`, falling back to `<pdb>_1_<chain>_decoys` <-> `<pdb>_<chain>_decoys`."""
    if rid in sources:
        return sources[rid]
    m_with = re.fullmatch(r"([A-Za-z0-9]{4})_1_(.+)_decoys", rid)
    if m_with:
        alt = f"{m_with.group(1)}_{m_with.group(2)}_decoys"
        if alt in sources:
            src = sources[alt]
            return TrajectorySource(rna_id=rid, path=src.path, source_type=src.source_type)
    m_without = re.fullmatch(r"([A-Za-z0-9]{4})_([A-Za-z0-9-]+)_decoys", rid)
    if m_without and not m_without.group(2).isdigit():
        alt = f"{m_without.group(1)}_1_{m_without.group(2)}_decoys"
        if alt in sources:
            src = sources[alt]
            return TrajectorySource(rna_id=rid, path=src.path, source_type=src.source_type)
    return None


def _process_split(
    split_name: str,
    rna_ids: Sequence[str],
    sources: Mapping[str, TrajectorySource],
    save_dir: Path,
    indices_csv: Path,
    tmp_root: Path,
    max_workers: int,
    overwrite: bool,
) -> dict[str, Any]:
    """Process one split (train or valid) in parallel and emit CSV + stats."""
    save_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    missing_ids: list[str] = []
    available_sources: list[TrajectorySource] = []
    for rid in rna_ids:
        resolved = _resolve_trajectory_source(rid, sources)
        if resolved is None:
            missing_ids.append(rid)
        else:
            available_sources.append(resolved)

    all_indices: list[dict[str, Any]] = []
    succeeded: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    if missing_ids:
        for rid in missing_ids:
            failed.append(
                {
                    "rna_id": rid,
                    "error_type": "FileNotFoundError",
                    "message": f"Trajectory source not found for {rid}",
                }
            )

    if available_sources:
        if max_workers <= 1 or len(available_sources) == 1:
            for src in available_sources:
                try:
                    info = preprocess_single_rna(
                        source=src,
                        save_dir=save_dir,
                        tmp_root=tmp_root,
                        overwrite=overwrite,
                    )
                except Exception as exc:
                    failed.append(
                        {
                            "rna_id": src.rna_id,
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                else:
                    all_indices.extend(info["sample_indices_list"])
                    succeeded.append(
                        {k: v for k, v in info.items() if k != "sample_indices_list"}
                    )
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_src = {
                    executor.submit(
                        preprocess_single_rna,
                        src,
                        save_dir,
                        tmp_root,
                        overwrite,
                    ): src
                    for src in available_sources
                }
                for future in as_completed(future_to_src):
                    src = future_to_src[future]
                    try:
                        info = future.result()
                    except Exception as exc:
                        failed.append(
                            {
                                "rna_id": src.rna_id,
                                "error_type": type(exc).__name__,
                                "message": str(exc),
                                "traceback": traceback.format_exc(),
                            }
                        )
                    else:
                        all_indices.extend(info["sample_indices_list"])
                        succeeded.append(
                            {
                                k: v
                                for k, v in info.items()
                                if k != "sample_indices_list"
                            }
                        )

    if all_indices:
        _write_indices_csv(all_indices, indices_csv)

    return {
        "split": split_name,
        "requested": len(rna_ids),
        "succeeded": len(succeeded),
        "failed": len(failed),
        "index_rows": len(all_indices),
        "indices_csv": str(indices_csv),
        "bioassembly_dir": str(save_dir),
        "items": sorted(succeeded, key=lambda x: x["rna_id"]),
        "failures": failed,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast single-topology preprocessing of RNA MD trajectories for ATMOS."
    )
    parser.add_argument(
        "--raw_data_root",
        type=Path,
        required=True,
        help="Directory containing RNA trajectory .zip archives and/or uncompressed directories.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory (creates rna_md_train/, rna_md_valid/, CSVs, and summary.json).",
    )
    parser.add_argument(
        "--split_json",
        type=Path,
        default=DEFAULT_SPLIT_JSON,
        help=f"Path to RNAConformer split JSON (default: {DEFAULT_SPLIT_JSON}).",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=8,
        help="Number of worker processes for parallel RNA preprocessing.",
    )
    parser.add_argument(
        "--max_rnas",
        type=int,
        default=None,
        help="Optional cap on total RNAs processed per split (useful for smoke tests).",
    )
    parser.add_argument(
        "--rna_ids",
        type=str,
        default="",
        help="Optional comma-separated subset of RNA IDs to process (accepts with or without .zip).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite already preprocessed .pkl.gz files.",
    )
    parser.add_argument(
        "--tmp_root",
        type=Path,
        default=None,
        help="Optional temporary directory for per-RNA frame-0 PDB/mmCIF conversion.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    started = time.time()

    split_data = json.loads(args.split_json.read_text(encoding="utf-8"))
    train_ids = [normalize_rna_id(x) for x in split_data["train_rna_ids"]]
    valid_ids = [normalize_rna_id(x) for x in split_data["validation_rna_ids"]]

    if args.rna_ids.strip():
        requested_set = {
            normalize_rna_id(x) for x in args.rna_ids.split(",") if x.strip()
        }
        train_ids = [x for x in train_ids if x in requested_set]
        valid_ids = [x for x in valid_ids if x in requested_set]
        # Any requested ID not in split_json defaults to valid for ad-hoc smoke runs.
        known = set(train_ids) | set(valid_ids)
        extra = sorted(requested_set - known)
        if extra:
            valid_ids.extend(extra)

    if args.max_rnas is not None and args.max_rnas > 0:
        train_ids = train_ids[: args.max_rnas]
        valid_ids = valid_ids[: args.max_rnas]

    sources = discover_rna_trajectory_sources(args.raw_data_root)
    print(
        f"Discovered {len(sources)} trajectory sources in {args.raw_data_root} "
        f"(zip={sum(1 for s in sources.values() if s.source_type == 'zip')}, "
        f"dir={sum(1 for s in sources.values() if s.source_type == 'dir')}).",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp_root or (args.output_dir / ".tmp_preprocess")
    tmp_root.mkdir(parents=True, exist_ok=True)

    train_report = _process_split(
        split_name="train",
        rna_ids=train_ids,
        sources=sources,
        save_dir=args.output_dir / "rna_md_train",
        indices_csv=args.output_dir / "rna_md_train.csv",
        tmp_root=tmp_root,
        max_workers=args.max_workers,
        overwrite=args.overwrite,
    )
    valid_report = _process_split(
        split_name="valid",
        rna_ids=valid_ids,
        sources=sources,
        save_dir=args.output_dir / "rna_md_valid",
        indices_csv=args.output_dir / "rna_md_valid.csv",
        tmp_root=tmp_root,
        max_workers=args.max_workers,
        overwrite=args.overwrite,
    )

    summary = {
        "raw_data_root": str(args.raw_data_root),
        "output_dir": str(args.output_dir),
        "split_json": str(args.split_json),
        "elapsed_seconds": round(time.time() - started, 2),
        "discovered_sources": len(sources),
        "train": train_report,
        "valid": valid_report,
    }
    summary_path = args.output_dir / "summary.json"
    summary_tmp = args.output_dir / "summary.json.tmp"
    summary_tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(summary_tmp, summary_path)

    print(
        f"Preprocessing finished in {summary['elapsed_seconds']}s: "
        f"train={train_report['succeeded']}/{train_report['requested']} "
        f"(failed={train_report['failed']}), "
        f"valid={valid_report['succeeded']}/{valid_report['requested']} "
        f"(failed={valid_report['failed']}). "
        f"Summary: {summary_path}",
        flush=True,
    )
    if train_report["failed"] > 0 or valid_report["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
