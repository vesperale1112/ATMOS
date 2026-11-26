"""Exact 5-frame RNA temporal window evaluation for ATMOS.

Matches the RNAConformer ``first_only`` 5-frame evaluation protocol:
- Given ONLY frame ``f0`` (``t = 0 ps``) of each evaluation window
  ``[f0, f1, f2, f3, f4]`` (at 100 ps stride), run ATMOS autoregressive rollout
  of length 5 (``intervals = [1, 1, 1, 1]``) across ``--n_samples`` independent
  samples to predict frames ``f1, f2, f3, f4`` (``+100, +200, +300, +400 ps``).
- Static Protenix trunk conditioning is computed ONCE per RNA and reused across
  all windows and samples of that RNA.
- Scores predicted structures and the first-frame copy baseline (``f0`` vs
  ``f1..f4``) with USalign in RNA mode (``USalign <pred> <ref> -mol RNA -outfmt 2``),
  plus heavy-atom geometry diagnostics (covalent bond MAE vs frame 0, ``O3'-P``
  max absolute deviation vs frame 0, and non-bonded heavy-atom steric clashes
  ``< 1.5 A`` per 1,000 heavy atoms).
- Emits ``structure_metrics.csv``, ``per_rna.csv``, ``summary.json``, and
  ``evaluation_report.md`` covering all validation RNAs, the ``>=50 nt`` subset
  (apples-to-apples with RNAConformer Flow), the ``<50 nt`` subset, per-offset
  (``+100/+200/+300/+400 ps``) breakdowns, sample-mean and best-of-K metrics,
  and paired deltas vs the first-frame copy baseline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos.data.preprocessing.rna.prepare_rna_md import (
    TrajectorySource,
    discover_rna_trajectory_sources,
    list_trajectory_frames,
    normalize_rna_id,
)

DEFAULT_WINDOWS_CSV = (
    REPO_ROOT
    / "atmos"
    / "data"
    / "preprocessing"
    / "rna"
    / "splits"
    / "formal_windows_31.csv"
)


def resolve_usalign_binary(usalign_bin: Optional[str] = None) -> Path:
    """Resolve the USalign executable path."""
    candidates: list[str] = []
    if usalign_bin:
        candidates.append(usalign_bin)
    env_bin = os.environ.get("USALIGN_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("USalign") or shutil.which("usalign")
    if which_bin:
        candidates.append(which_bin)
    candidates.append("/scratch/csiv212/competitor/USalign")

    for candidate in candidates:
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return path

    raise FileNotFoundError(
        "USalign binary not found. Pass --usalign_bin /path/to/USalign, "
        "set USALIGN_BIN, or ensure USalign is on PATH."
    )


def run_usalign(
    binary: Path,
    prediction: Path,
    reference: Path,
) -> dict[str, float]:
    """Run USalign in RNA mode and parse its tabular metrics.

    Exact invocation and column mapping as RNAConformer
    ``runner/temporal_evaluation_common.py``:
    ``USalign <pred> <ref> -mol RNA -outfmt 2``
    - ``fields[2]`` -> ``tm_prediction_normalized``
    - ``fields[3]`` -> ``tm_reference_normalized``
    - ``fields[4]`` -> ``rmsd``
    """
    result = subprocess.run(
        [
            str(binary),
            str(prediction),
            str(reference),
            "-mol",
            "RNA",
            "-outfmt",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"USalign failed with status {result.returncode} for "
            f"{prediction} vs {reference}: {detail}"
        )
    for line in result.stdout.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            fields = line.split()
        if len(fields) >= 5:
            return {
                "tm_prediction_normalized": float(fields[2]),
                "tm_reference_normalized": float(fields[3]),
                "rmsd": float(fields[4]),
            }
    raise RuntimeError(
        f"USalign produced no parseable metric row for {prediction} vs {reference}."
    )


def extract_topology_bond_info(
    atom_array: Any,
) -> tuple[np.ndarray, np.ndarray, set[tuple[int, int]]]:
    """Extract covalent bond pairs, consecutive O3'-P pairs, and 1-2/1-3 excluded pairs.

    Returns:
        bond_pairs: ``int64[N_bonds, 2]`` unique undirected covalent heavy-atom bonds.
        o3p_pairs: ``int64[N_o3p, 2]`` consecutive intra-chain ``(O3'_i, P_{i+1})`` atom index pairs.
        excluded_pairs: set of canonical ``(min(i, j), max(i, j))`` 1-2 and 1-3 bonded pairs
            excluded from non-bonded steric clash checks.
    """
    n_atoms = len(atom_array)
    bond_set: set[tuple[int, int]] = set()
    adjacency: list[set[int]] = [set() for _ in range(n_atoms)]

    if getattr(atom_array, "bonds", None) is not None:
        raw_bonds = atom_array.bonds.as_array()
        if raw_bonds.size > 0:
            for row in raw_bonds:
                i, j = int(row[0]), int(row[1])
                if i == j or i < 0 or j < 0 or i >= n_atoms or j >= n_atoms:
                    continue
                pair = (i, j) if i < j else (j, i)
                bond_set.add(pair)
                adjacency[i].add(j)
                adjacency[j].add(i)

    # Identify consecutive intra-chain O3'(res r) -> P(res r+1) pairs explicitly.
    o3_by_chain_res: dict[tuple[str, int], int] = {}
    p_by_chain_res: dict[tuple[str, int], int] = {}
    for idx in range(n_atoms):
        aname = str(atom_array.atom_name[idx]).strip()
        if aname == "O3'":
            o3_by_chain_res[(str(atom_array.chain_id[idx]), int(atom_array.res_id[idx]))] = idx
        elif aname == "P":
            p_by_chain_res[(str(atom_array.chain_id[idx]), int(atom_array.res_id[idx]))] = idx

    o3p_list: list[tuple[int, int]] = []
    for (chain_id, res_id), o3_idx in sorted(o3_by_chain_res.items()):
        p_idx = p_by_chain_res.get((chain_id, res_id + 1))
        if p_idx is not None:
            o3p_list.append((o3_idx, p_idx))
            pair = (o3_idx, p_idx) if o3_idx < p_idx else (p_idx, o3_idx)
            bond_set.add(pair)
            adjacency[o3_idx].add(p_idx)
            adjacency[p_idx].add(o3_idx)

    # Exclude 1-2 (bonded) and 1-3 (angle-bonded) atom pairs from steric clash checks.
    excluded_pairs: set[tuple[int, int]] = set(bond_set)
    for center in range(n_atoms):
        neighbors = sorted(adjacency[center])
        deg = len(neighbors)
        for a_i in range(deg):
            u = neighbors[a_i]
            for b_i in range(a_i + 1, deg):
                v = neighbors[b_i]
                excluded_pairs.add((u, v) if u < v else (v, u))

    bond_pairs = (
        np.asarray(sorted(bond_set), dtype=np.int64)
        if bond_set
        else np.zeros((0, 2), dtype=np.int64)
    )
    o3p_pairs = (
        np.asarray(o3p_list, dtype=np.int64)
        if o3p_list
        else np.zeros((0, 2), dtype=np.int64)
    )
    return bond_pairs, o3p_pairs, excluded_pairs


def compute_geometry_diagnostics(
    pred_coords: np.ndarray,
    ref_f0_coords: np.ndarray,
    resolved_mask: np.ndarray,
    bond_pairs: np.ndarray,
    o3p_pairs: np.ndarray,
    excluded_pairs: set[tuple[int, int]],
    clash_cutoff: float = 1.5,
) -> dict[str, float]:
    """Compute heavy-atom geometry diagnostics for one predicted frame vs frame 0.

    Metrics:
    - ``bond_mae_vs_f0``: mean absolute deviation (A) of covalent heavy-atom bond
      lengths relative to frame 0.
    - ``o3p_max_dev_vs_f0``: max absolute deviation (A) of consecutive ``O3'-P``
      phosphodiester bond lengths relative to frame 0.
    - ``clashes_per_1k_atoms``: count of non-bonded (non 1-2, non 1-3) resolved
      heavy-atom pairs closer than ``clash_cutoff`` (1.5 A) per 1,000 resolved
      heavy atoms.
    """
    pred = np.asarray(pred_coords, dtype=np.float64)
    ref0 = np.asarray(ref_f0_coords, dtype=np.float64)
    mask = np.asarray(resolved_mask, dtype=bool)

    # 1. Covalent heavy-atom bond MAE vs frame 0
    if len(bond_pairs) > 0:
        valid_b = mask[bond_pairs[:, 0]] & mask[bond_pairs[:, 1]]
        vp = bond_pairs[valid_b]
    else:
        vp = bond_pairs
    if len(vp) > 0:
        pred_len = np.linalg.norm(pred[vp[:, 0]] - pred[vp[:, 1]], axis=-1)
        ref_len = np.linalg.norm(ref0[vp[:, 0]] - ref0[vp[:, 1]], axis=-1)
        bond_mae = float(np.mean(np.abs(pred_len - ref_len)))
    else:
        bond_mae = float("nan")

    # 2. O3'-P max deviation vs frame 0
    if len(o3p_pairs) > 0:
        valid_o = mask[o3p_pairs[:, 0]] & mask[o3p_pairs[:, 1]]
        vo = o3p_pairs[valid_o]
    else:
        vo = o3p_pairs
    if len(vo) > 0:
        pred_o3p = np.linalg.norm(pred[vo[:, 0]] - pred[vo[:, 1]], axis=-1)
        ref_o3p = np.linalg.norm(ref0[vo[:, 0]] - ref0[vo[:, 1]], axis=-1)
        o3p_max_dev = float(np.max(np.abs(pred_o3p - ref_o3p)))
    else:
        o3p_max_dev = float("nan")

    # 3. Non-bonded heavy-atom steric clashes < clash_cutoff per 1,000 heavy atoms
    resolved_indices = np.flatnonzero(mask)
    n_resolved = int(resolved_indices.size)
    if n_resolved < 2:
        clashes_per_1k = 0.0
    else:
        res_coords = pred[resolved_indices]
        clash_count = 0
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(res_coords)
            for local_i, local_j in tree.query_pairs(r=clash_cutoff):
                orig_i = int(resolved_indices[local_i])
                orig_j = int(resolved_indices[local_j])
                pair = (orig_i, orig_j) if orig_i < orig_j else (orig_j, orig_i)
                if pair not in excluded_pairs:
                    clash_count += 1
        except ImportError:
            diff = res_coords[:, None, :] - res_coords[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            ii, jj = np.where(np.triu(dist2 < clash_cutoff * clash_cutoff, k=1))
            for local_i, local_j in zip(ii.tolist(), jj.tolist()):
                orig_i = int(resolved_indices[local_i])
                orig_j = int(resolved_indices[local_j])
                pair = (orig_i, orig_j) if orig_i < orig_j else (orig_j, orig_i)
                if pair not in excluded_pairs:
                    clash_count += 1
        clashes_per_1k = float(clash_count) * 1000.0 / float(n_resolved)

    return {
        "bond_mae_vs_f0": bond_mae,
        "o3p_max_dev_vs_f0": o3p_max_dev,
        "clashes_per_1k_atoms": clashes_per_1k,
    }


def _finite_mean(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.fmean(finite) if finite else float("nan")


def _bootstrap_ci(
    values: Sequence[float], n_resamples: int = 5000, seed: int = 2026
) -> list[float]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return [float("nan"), float("nan")]
    if len(clean) == 1:
        return [clean[0], clean[0]]
    rng = random.Random(seed)
    k = len(clean)
    boot = sorted(
        statistics.fmean(rng.choices(clean, k=k)) for _ in range(n_resamples)
    )
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return [boot[lo_idx], boot[hi_idx]]


def aggregate_evaluation_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 2026,
    metadata: Optional[Mapping[str, Any]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Aggregate per-(window, offset, sample) evaluation rows into tables & report.

    Produces:
    - ``per_rna_rows``: list of per-RNA summary dicts (for ``per_rna.csv``)
    - ``summary``: structured summary dict with ``all``, ``ge_50_nt``, ``lt_50_nt``
      subsets, per-offset (``+100/+200/+300/+400 ps``) breakdowns, sample-mean and
      best-of-K metrics, paired deltas vs first-frame copy baseline, 95% RNA-level
      bootstrap CIs, and geometry diagnostics (for ``summary.json``)
    - ``report_md``: human-readable markdown report (for ``evaluation_report.md``)
    """
    if not rows:
        raise ValueError("Cannot aggregate empty evaluation results.")

    # Step 1: Collapse across sample_idx for each (rna_id, window_frame_indices, offset).
    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    rna_n_tokens: dict[str, int] = {}
    for row in rows:
        rna_id = str(row["rna_id"])
        win_key = str(row["window_frame_indices"])
        offset = int(row["frame_offset"])
        rna_n_tokens[rna_id] = int(row["n_tokens"])
        grouped[(rna_id, win_key, offset)].append(row)

    target_records: list[dict[str, Any]] = []
    for (rna_id, win_key, offset), samples in sorted(grouped.items()):
        tm_ref_vals = [float(s["tm_reference_normalized"]) for s in samples]
        tm_pred_vals = [float(s["tm_prediction_normalized"]) for s in samples]
        rmsd_vals = [float(s["rmsd"]) for s in samples]
        bond_vals = [float(s["bond_mae_vs_f0"]) for s in samples]
        o3p_vals = [float(s["o3p_max_dev_vs_f0"]) for s in samples]
        clash_vals = [float(s["clashes_per_1k_atoms"]) for s in samples]

        base_tm_ref = float(samples[0]["baseline_tm_reference_normalized"])
        base_tm_pred = float(samples[0]["baseline_tm_prediction_normalized"])
        base_rmsd = float(samples[0]["baseline_rmsd"])

        mean_tm_ref = _finite_mean(tm_ref_vals)
        mean_tm_pred = _finite_mean(tm_pred_vals)
        mean_rmsd = _finite_mean(rmsd_vals)

        best_tm_idx = max(range(len(tm_ref_vals)), key=lambda i: tm_ref_vals[i])
        best_tm_ref = tm_ref_vals[best_tm_idx]
        best_tm_paired_rmsd = rmsd_vals[best_tm_idx]
        best_rmsd = min(rmsd_vals)

        target_records.append(
            {
                "rna_id": rna_id,
                "n_tokens": rna_n_tokens[rna_id],
                "window_frame_indices": win_key,
                "frame_offset": offset,
                "offset_ps": int(samples[0].get("offset_ps", offset * 100)),
                "n_samples": len(samples),
                "sample_mean_tm_ref": mean_tm_ref,
                "sample_mean_tm_pred": mean_tm_pred,
                "sample_mean_rmsd": mean_rmsd,
                "best_of_k_tm_ref": best_tm_ref,
                "best_of_k_tm_paired_rmsd": best_tm_paired_rmsd,
                "best_of_k_rmsd": best_rmsd,
                "baseline_tm_ref": base_tm_ref,
                "baseline_tm_pred": base_tm_pred,
                "baseline_rmsd": base_rmsd,
                "sample_mean_tm_improvement": mean_tm_ref - base_tm_ref,
                "sample_mean_rmsd_reduction": base_rmsd - mean_rmsd,
                "best_of_k_tm_improvement": best_tm_ref - base_tm_ref,
                "best_of_k_rmsd_reduction": base_rmsd - best_rmsd,
                "bond_mae_vs_f0": _finite_mean(bond_vals),
                "o3p_max_dev_vs_f0": _finite_mean(o3p_vals),
                "clashes_per_1k_atoms": _finite_mean(clash_vals),
            }
        )

    def _summarize_subset(subset_records: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset_records:
            return {"rna_count": 0, "window_count": 0, "target_count": 0}

        by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
        unique_windows: set[tuple[str, str]] = set()
        for rec in subset_records:
            by_rna[rec["rna_id"]].append(rec)
            unique_windows.add((rec["rna_id"], rec["window_frame_indices"]))

        rna_means: dict[str, dict[str, float]] = {}
        metric_keys = [
            "sample_mean_tm_ref",
            "sample_mean_tm_pred",
            "sample_mean_rmsd",
            "best_of_k_tm_ref",
            "best_of_k_tm_paired_rmsd",
            "best_of_k_rmsd",
            "baseline_tm_ref",
            "baseline_rmsd",
            "sample_mean_tm_improvement",
            "sample_mean_rmsd_reduction",
            "best_of_k_tm_improvement",
            "best_of_k_rmsd_reduction",
            "bond_mae_vs_f0",
            "o3p_max_dev_vs_f0",
            "clashes_per_1k_atoms",
        ]
        for rna_id, recs in by_rna.items():
            rna_means[rna_id] = {
                k: _finite_mean([r[k] for r in recs]) for k in metric_keys
            }

        ordered_rnas = sorted(rna_means.keys())
        out: dict[str, Any] = {
            "rna_count": len(ordered_rnas),
            "window_count": len(unique_windows),
            "target_count": len(subset_records),
        }
        for k in metric_keys:
            out[f"rna_mean_{k}"] = _finite_mean([rna_means[r][k] for r in ordered_rnas])
        out["bootstrap_95_sample_mean_tm_improvement"] = _bootstrap_ci(
            [rna_means[r]["sample_mean_tm_improvement"] for r in ordered_rnas],
            seed=seed,
        )
        out["bootstrap_95_best_of_k_tm_improvement"] = _bootstrap_ci(
            [rna_means[r]["best_of_k_tm_improvement"] for r in ordered_rnas],
            seed=seed + 1,
        )

        # Per-offset (+100, +200, +300, +400 ps) RNA-balanced breakdown.
        per_offset: dict[str, dict[str, Any]] = {}
        offsets = sorted({rec["frame_offset"] for rec in subset_records})
        for offset in offsets:
            off_recs = [rec for rec in subset_records if rec["frame_offset"] == offset]
            off_by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in off_recs:
                off_by_rna[rec["rna_id"]].append(rec)
            off_label = f"+{off_recs[0]['offset_ps']}ps"
            off_summary: dict[str, Any] = {
                "frame_offset": offset,
                "offset_ps": off_recs[0]["offset_ps"],
                "rna_count": len(off_by_rna),
                "window_count": len(off_recs),
            }
            for k in metric_keys:
                off_summary[k] = _finite_mean(
                    [_finite_mean([r[k] for r in r_list]) for r_list in off_by_rna.values()]
                )
            per_offset[off_label] = off_summary
        out["per_offset"] = per_offset
        return out

    # Build per_rna.csv rows.
    by_rna_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in target_records:
        by_rna_all[rec["rna_id"]].append(rec)

    per_rna_rows: list[dict[str, Any]] = []
    for rna_id in sorted(by_rna_all.keys(), key=lambda r: (rna_n_tokens[r], r)):
        recs = by_rna_all[rna_id]
        n_tok = rna_n_tokens[rna_id]
        n_win = len({r["window_frame_indices"] for r in recs})
        per_rna_rows.append(
            {
                "rna_id": rna_id,
                "n_tokens": n_tok,
                "length_bucket": "ge_50_nt" if n_tok >= 50 else "lt_50_nt",
                "window_count": n_win,
                "target_count": len(recs),
                "sample_mean_tm_ref": _finite_mean([r["sample_mean_tm_ref"] for r in recs]),
                "best_of_k_tm_ref": _finite_mean([r["best_of_k_tm_ref"] for r in recs]),
                "baseline_tm_ref": _finite_mean([r["baseline_tm_ref"] for r in recs]),
                "sample_mean_tm_improvement": _finite_mean(
                    [r["sample_mean_tm_improvement"] for r in recs]
                ),
                "best_of_k_tm_improvement": _finite_mean(
                    [r["best_of_k_tm_improvement"] for r in recs]
                ),
                "sample_mean_rmsd": _finite_mean([r["sample_mean_rmsd"] for r in recs]),
                "best_of_k_rmsd": _finite_mean([r["best_of_k_rmsd"] for r in recs]),
                "baseline_rmsd": _finite_mean([r["baseline_rmsd"] for r in recs]),
                "sample_mean_rmsd_reduction": _finite_mean(
                    [r["sample_mean_rmsd_reduction"] for r in recs]
                ),
                "best_of_k_rmsd_reduction": _finite_mean(
                    [r["best_of_k_rmsd_reduction"] for r in recs]
                ),
                "bond_mae_vs_f0": _finite_mean([r["bond_mae_vs_f0"] for r in recs]),
                "o3p_max_dev_vs_f0": _finite_mean([r["o3p_max_dev_vs_f0"] for r in recs]),
                "clashes_per_1k_atoms": _finite_mean(
                    [r["clashes_per_1k_atoms"] for r in recs]
                ),
            }
        )

    subsets = {
        "all": _summarize_subset(target_records),
        "ge_50_nt": _summarize_subset(
            [r for r in target_records if r["n_tokens"] >= 50]
        ),
        "lt_50_nt": _summarize_subset(
            [r for r in target_records if r["n_tokens"] < 50]
        ),
    }

    summary: dict[str, Any] = {
        "protocol": "ATMOS_RNA_5frame_first_only_100ps",
        "tm_normalization": "reference",
        "baseline": "first_frame_copy (frame 0 vs frames 1..4)",
        "metadata": dict(metadata or {}),
        "subsets": subsets,
    }

    # Build markdown report.
    def _fmt(v: float, signed: bool = False) -> str:
        if v is None or not math.isfinite(float(v)):
            return "nan"
        return f"{v:+.4f}" if signed else f"{v:.4f}"

    md_lines = [
        "# ATMOS RNA 5-Frame Temporal Evaluation Report",
        "",
        "Task: given frame 0 (`t = 0 ps`), autoregressively roll out frames 1..4 (`+100, +200, +300, +400 ps`) at 100 ps stride.",
        "",
        "## Subset Summary (RNA-Balanced Means)",
        "",
        "| Subset | RNAs | Windows | Mean TM | Best-of-K TM | Copy-f0 TM | ΔTM (Mean) | ΔTM (Best-of-K) | Mean RMSD (Å) | Best-of-K RMSD (Å) | Copy-f0 RMSD (Å) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, name in [
        ("all", "All RNAs"),
        ("ge_50_nt", ">=50 nt (Flow-matched)"),
        ("lt_50_nt", "<50 nt"),
    ]:
        s = subsets[label]
        if s["rna_count"] == 0:
            continue
        md_lines.append(
            f"| {name} | {s['rna_count']} | {s['window_count']} | "
            f"{_fmt(s['rna_mean_sample_mean_tm_ref'])} | "
            f"{_fmt(s['rna_mean_best_of_k_tm_ref'])} | "
            f"{_fmt(s['rna_mean_baseline_tm_ref'])} | "
            f"{_fmt(s['rna_mean_sample_mean_tm_improvement'], signed=True)} | "
            f"{_fmt(s['rna_mean_best_of_k_tm_improvement'], signed=True)} | "
            f"{_fmt(s['rna_mean_sample_mean_rmsd'])} | "
            f"{_fmt(s['rna_mean_best_of_k_rmsd'])} | "
            f"{_fmt(s['rna_mean_baseline_rmsd'])} |"
        )

    for label, title in [
        ("all", "All RNAs"),
        ("ge_50_nt", ">=50 nt Subset"),
        ("lt_50_nt", "<50 nt Subset"),
    ]:
        s = subsets[label]
        if s["rna_count"] == 0:
            continue
        ci_mean = s["bootstrap_95_sample_mean_tm_improvement"]
        ci_best = s["bootstrap_95_best_of_k_tm_improvement"]
        md_lines.extend(
            [
                "",
                f"### {title} — Per-Offset Breakdown & Geometry",
                "",
                f"- RNA bootstrap 95% CI ΔTM (sample-mean): [{_fmt(ci_mean[0], True)}, {_fmt(ci_mean[1], True)}]",
                f"- RNA bootstrap 95% CI ΔTM (best-of-K): [{_fmt(ci_best[0], True)}, {_fmt(ci_best[1], True)}]",
                f"- Geometry: bond MAE vs f0 = {_fmt(s['rna_mean_bond_mae_vs_f0'])} Å, "
                f"O3'-P max dev vs f0 = {_fmt(s['rna_mean_o3p_max_dev_vs_f0'])} Å, "
                f"clashes (<1.5 Å) = {_fmt(s['rna_mean_clashes_per_1k_atoms'])} / 1k heavy atoms",
                "",
                "| Offset | Mean TM | Best-of-K TM | Copy-f0 TM | ΔTM (Mean) | ΔTM (Best-of-K) | Mean RMSD (Å) | Best-of-K RMSD (Å) | Copy-f0 RMSD (Å) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for off_label, off in s["per_offset"].items():
            md_lines.append(
                f"| {off_label} | {_fmt(off['sample_mean_tm_ref'])} | "
                f"{_fmt(off['best_of_k_tm_ref'])} | {_fmt(off['baseline_tm_ref'])} | "
                f"{_fmt(off['sample_mean_tm_improvement'], True)} | "
                f"{_fmt(off['best_of_k_tm_improvement'], True)} | "
                f"{_fmt(off['sample_mean_rmsd'])} | {_fmt(off['best_of_k_rmsd'])} | "
                f"{_fmt(off['baseline_rmsd'])} |"
            )

    report_md = "\n".join(md_lines) + "\n"
    return per_rna_rows, summary, report_md


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _entity_poly_type_rna(atom_array: Any) -> dict[str, str]:
    entity_ids = np.unique(np.asarray(atom_array.label_entity_id).astype(str))
    return {str(eid): "polyribonucleotide" for eid in entity_ids}


def _save_cif_structure(
    path: Path,
    coordinate: Any,
    atom_array: Any,
    sample_name: str,
) -> Path:
    """Save predicted coordinates via Protenix ``save_structure_cif`` (same as RNAConformer)."""
    import torch
    from protenix.data.utils import save_structure_cif

    path.parent.mkdir(parents=True, exist_ok=True)
    coord_tensor = (
        coordinate.detach().cpu().float()
        if isinstance(coordinate, torch.Tensor)
        else torch.as_tensor(coordinate, dtype=torch.float32)
    )
    save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=coord_tensor,
        output_fpath=str(path),
        entity_poly_type=_entity_poly_type_rna(atom_array),
        pdb_id=sample_name,
    )
    filtered_path = path.with_name(path.stem + "_wounresol.cif")
    return filtered_path if filtered_path.is_file() else path


def _write_reference_pdb_from_coords(
    path: Path,
    atom_array: Any,
    coords: np.ndarray,
    resolved_mask: np.ndarray,
) -> Path:
    """Write a clean heavy-atom reference PDB from preprocessed coordinates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["MODEL        1"]
    serial = 0
    for idx in range(len(atom_array)):
        if not bool(resolved_mask[idx]):
            continue
        serial += 1
        atom_name = str(atom_array.atom_name[idx]).strip()
        elem = str(atom_array.element[idx]).strip().upper()
        atom_field = (
            atom_name[:4]
            if len(atom_name) >= 4
            else (f"{atom_name:<4s}" if len(elem) == 2 else f" {atom_name:<3s}")
        )
        res_name = str(atom_array.res_name[idx]).strip()
        chain_id = str(atom_array.chain_id[idx]).strip() or "A"
        res_id = int(atom_array.res_id[idx])
        x, y, z = float(coords[idx, 0]), float(coords[idx, 1]), float(coords[idx, 2])
        lines.append(
            f"ATOM  {serial % 100000:5d} {atom_field:4s} {res_name:>3s} "
            f"{chain_id[0]:1s}{res_id:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}  "
        )
    lines.extend(["TER", "ENDMDL", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _prepare_reference_pdb(
    ref_dir: Path,
    rna_id: str,
    frame_idx: int,
    atom_array: Any,
    coords_stack: np.ndarray,
    coord_mask_stack: np.ndarray,
    frame_times_ps: Optional[np.ndarray],
    raw_source: Optional[TrajectorySource],
    raw_frames: Optional[list[Any]],
) -> Path:
    """Return path to ground-truth reference PDB (from raw source if supplied, else coords_stack)."""
    time_label = (
        f"{int(round(float(frame_times_ps[frame_idx])))}ps"
        if frame_times_ps is not None
        else f"idx{frame_idx}"
    )
    out_path = ref_dir / rna_id / f"frame_{frame_idx}_{time_label}.pdb"
    if out_path.is_file():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_source is not None and raw_frames is not None and frame_idx < len(raw_frames):
        frame_ref = raw_frames[frame_idx]
        if raw_source.source_type == "zip":
            with zipfile.ZipFile(raw_source.path, "r") as zf:
                out_path.write_bytes(zf.read(frame_ref.location))
        else:
            shutil.copyfile(frame_ref.location, out_path)
        return out_path
    return _write_reference_pdb_from_coords(
        out_path,
        atom_array=atom_array,
        coords=coords_stack[frame_idx],
        resolved_mask=coord_mask_stack[frame_idx],
    )


def _locate_bioassembly_pickle(preprocessed_dir: Path, rna_id: str) -> Path:
    """Locate preprocessed ``<pdb_id>.pkl.gz`` across valid/train/direct directories."""
    pdb_id = normalize_rna_id(rna_id).lower()
    candidates = [
        preprocessed_dir / "rna_md_valid" / f"{pdb_id}.pkl.gz",
        preprocessed_dir / "rna_md_train" / f"{pdb_id}.pkl.gz",
        preprocessed_dir / f"{pdb_id}.pkl.gz",
        preprocessed_dir / "rna_md_valid" / f"{rna_id}.pkl.gz",
        preprocessed_dir / f"{rna_id}.pkl.gz",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Preprocessed pickle not found for {rna_id} under {preprocessed_dir} "
        f"(checked {[str(c) for c in candidates[:3]]})."
    )


def _build_eval_model_and_config(args: argparse.Namespace) -> tuple[Any, Any]:
    """Build AtmosProtenix and load checkpoint weights cleanly for evaluation."""
    import torch
    from ml_collections.config_dict import ConfigDict

    from atmos.model.atmos import AtmosProtenix
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import load_config, parse_configs

    def _deep_update(dst: dict, src: Mapping) -> dict:
        for k, v in src.items():
            if isinstance(v, Mapping) and k in dst and isinstance(dst[k], Mapping):
                _deep_update(dst[k], v)
            else:
                dst[k] = deepcopy(v)
        return dst

    model_name = args.model_name
    loaded_yaml: Optional[dict[str, Any]] = None
    if args.config:
        loaded_yaml = load_config(str(args.config))
        if isinstance(loaded_yaml, Mapping) and loaded_yaml.get("model_name"):
            model_name = str(loaded_yaml["model_name"])

    base_cfg = deepcopy({**configs_base, **{"data": data_configs}})
    if model_name in model_configs:
        _deep_update(base_cfg, model_configs[model_name])
    configs = parse_configs(base_cfg, arg_str="", fill_required_with_null=True)
    configs.model_name = model_name

    if loaded_yaml is not None:
        merged_dict = configs.to_dict()
        _deep_update(merged_dict, loaded_yaml)
        configs = ConfigDict(merged_dict)

    configs.model.N_cycle = int(args.n_cycle)
    configs.model_max_track_length = max(5, int(configs.get("model_max_track_length", 5)))
    configs.destination_enable = False
    configs.model.dyna_ssm.default_temperature = float(args.default_temperature)
    configs.sample_diffusion.N_sample = 1
    configs.sample_diffusion.N_step = int(args.n_step)
    configs.sample_diffusion.noise_scale_lambda = float(args.noise_scale_lambda)
    configs.sample_diffusion.step_scale_eta = float(args.step_scale_eta)
    configs.triangle_attention = args.triangle_attention
    configs.triangle_multiplicative = args.triangle_multiplicative
    configs.dtype = args.dtype

    device = torch.device(args.device)
    model = AtmosProtenix(configs).to(device)

    ckpt = torch.load(str(args.checkpoint), map_location=device, weights_only=False)
    state_dict = (
        ckpt["model"] if isinstance(ckpt, Mapping) and "model" in ckpt else ckpt
    )
    state_dict = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    load_result = model.load_state_dict(state_dict, strict=bool(args.load_strict))
    if load_result.missing_keys:
        print(
            f"[WARN] Checkpoint missing {len(load_result.missing_keys)} keys "
            f"(first 5: {load_result.missing_keys[:5]})",
            flush=True,
        )
    if load_result.unexpected_keys:
        print(
            f"[WARN] Checkpoint had {len(load_result.unexpected_keys)} unexpected keys "
            f"(first 5: {load_result.unexpected_keys[:5]})",
            flush=True,
        )
    model.eval()
    return model, configs


def _build_uncropped_rna_features(
    bioassembly_dict: dict[str, Any],
    use_template_embedder: bool,
) -> tuple[dict[str, Any], Any]:
    """Construct uncropped static input features for one RNA bioassembly."""
    from protenix.data.core.featurizer import Featurizer
    from protenix.data.pipeline.data_pipeline import DataPipeline
    from protenix.data.template.template_featurizer import TemplateFeaturizer
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.utils.torch_utils import dict_to_tensor

    atom_array = deepcopy(bioassembly_dict["atom_array"])
    token_array = deepcopy(bioassembly_dict["token_array"])

    feat_builder = Featurizer(
        cropped_token_array=token_array,
        cropped_atom_array=atom_array,
        ref_pos_augment=False,
        lig_atom_rename=False,
    )
    features_dict = feat_builder.get_all_input_features()

    dummy_feats = ["msa"]
    if use_template_embedder:
        tmpl_featurizer = TemplateFeaturizer(
            dataset_name="rna_md_eval",
            enable_prot_template=False,
            stage="test",
        )
        entity_to_asym = dict(
            DataPipeline.get_label_entity_id_to_asym_id_int(atom_array)
        )
        tmpl_feats = tmpl_featurizer(
            bioassembly_dict={
                **bioassembly_dict,
                "atom_array": atom_array,
                "token_array": token_array,
            },
            selected_indices=None,
            entity_to_asym_id_int=entity_to_asym,
        )
        features_dict.update(dict_to_tensor(tmpl_feats))
    else:
        dummy_feats.append("template")

    features_dict = make_dummy_feature(
        features_dict=features_dict, dummy_feats=dummy_feats
    )
    features_dict = data_type_transform(feat_or_label_dict=features_dict)
    return features_dict, atom_array


def _deterministic_seed(base_seed: int, rna_id: str, win_str: str, sample_idx: int) -> int:
    token = f"{base_seed}:{rna_id}:{win_str}:{sample_idx}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest(), 16) % (2**32)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ATMOS on fixed 5-frame RNA MD windows."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--model_name", type=str, default="protenix_base_default_v1.0.0"
    )
    parser.add_argument("--preprocessed_dir", type=Path, required=True)
    parser.add_argument("--raw_data_root", type=Path, default=None)
    parser.add_argument("--windows_csv", type=Path, default=DEFAULT_WINDOWS_CSV)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=8)
    parser.add_argument("--n_step", type=int, default=50)
    parser.add_argument("--noise_scale_lambda", type=float, default=1.5)
    parser.add_argument("--step_scale_eta", type=float, default=1.5)
    parser.add_argument("--n_cycle", type=int, default=4)
    parser.add_argument("--default_temperature", type=float, default=300.0)
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["fp32", "bf16", "fp16"]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--usalign_bin", type=str, default="")
    parser.add_argument("--max_windows", type=int, default=None)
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
    parser.add_argument("--num_usalign_workers", type=int, default=4)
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

    started = time.time()
    usalign_bin = resolve_usalign_binary(args.usalign_bin)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "predictions"
    base_dir = args.output_dir / "baseline_f0"
    ref_dir = args.output_dir / "references"

    with args.windows_csv.open(newline="", encoding="utf-8") as handle:
        window_rows = list(csv.DictReader(handle))
    if args.max_windows is not None and args.max_windows > 0:
        window_rows = window_rows[: args.max_windows]
    if not window_rows:
        raise ValueError(f"No evaluation windows found in {args.windows_csv}")

    raw_sources: dict[str, TrajectorySource] = {}
    if args.raw_data_root is not None:
        raw_sources = discover_rna_trajectory_sources(args.raw_data_root)

    # Group windows by RNA ID so static trunk conditioning runs ONCE per RNA.
    windows_by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rna_order: list[str] = []
    for row in window_rows:
        rid = str(row["rna_id"])
        if rid not in windows_by_rna:
            rna_order.append(rid)
        windows_by_rna[rid].append(row)

    model, configs = _build_eval_model_and_config(args)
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

    all_metric_rows: list[dict[str, Any]] = []
    use_template = model.template_embedder.n_blocks > 0

    for rna_idx, rna_id in enumerate(rna_order, start=1):
        pkl_path = _locate_bioassembly_pickle(args.preprocessed_dir, rna_id)
        bio_dict = load_gzip_pickle(pkl_path)
        coords_stack = np.asarray(bio_dict["coords_stack"], dtype=np.float32)
        coord_mask_stack = (
            np.asarray(bio_dict["coord_mask_stack"], dtype=bool)
            if "coord_mask_stack" in bio_dict
            else np.any(coords_stack != 0, axis=-1)
        )
        frame_times_ps = (
            np.asarray(bio_dict["frame_times_ps"], dtype=np.float32)
            if "frame_times_ps" in bio_dict
            else None
        )

        input_feature_dict, atom_array = _build_uncropped_rna_features(
            bio_dict, use_template_embedder=use_template
        )
        n_tokens = int(input_feature_dict["residue_index"].shape[-1])
        bond_pairs, o3p_pairs, excluded_pairs = extract_topology_bond_info(atom_array)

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

        raw_source = raw_sources.get(normalize_rna_id(rna_id))
        raw_frames = (
            list_trajectory_frames(raw_source) if raw_source is not None else None
        )

        rna_windows = windows_by_rna[rna_id]
        print(
            f"[{rna_idx}/{len(rna_order)}] {rna_id} (n_tokens={n_tokens}, "
            f"windows={len(rna_windows)}, n_samples={args.n_samples})",
            flush=True,
        )

        for win_row in rna_windows:
            win_str = str(win_row["window_frame_indices"])
            frame_indices = [int(x) for x in win_str.split(",")]
            if len(frame_indices) != 5:
                raise ValueError(
                    f"Expected 5-frame window for {rna_id}, got {frame_indices}"
                )

            f0_idx = frame_indices[0]
            f0_coords_np = coords_stack[f0_idx]
            f0_mask_np = coord_mask_stack[f0_idx]

            # Prepare reference PDBs for f1..f4 and first-frame copy baseline CIF.
            ref_paths: dict[int, Path] = {}
            for offset in (1, 2, 3, 4):
                ref_paths[offset] = _prepare_reference_pdb(
                    ref_dir=ref_dir,
                    rna_id=rna_id,
                    frame_idx=frame_indices[offset],
                    atom_array=atom_array,
                    coords_stack=coords_stack,
                    coord_mask_stack=coord_mask_stack,
                    frame_times_ps=frame_times_ps,
                    raw_source=raw_source,
                    raw_frames=raw_frames,
                )

            win_tag = f"f{'_'.join(str(i) for i in frame_indices)}"
            win_atom_array = deepcopy(atom_array)
            win_atom_array.set_annotation("is_resolved", f0_mask_np.copy())
            f0_cif_path = _save_cif_structure(
                path=base_dir / rna_id / f"{win_tag}_f0.cif",
                coordinate=f0_coords_np,
                atom_array=win_atom_array,
                sample_name=f"{rna_id}_{win_tag}_f0",
            )
            baseline_scores: dict[int, dict[str, float]] = {}
            for offset in (1, 2, 3, 4):
                baseline_scores[offset] = run_usalign(
                    usalign_bin, f0_cif_path, ref_paths[offset]
                )

            # Run n_samples independent autoregressive rollouts from f0 only.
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
            intervals_t = torch.ones((1, 4), device=device, dtype=torch.float32)

            pending_jobs: list[dict[str, Any]] = []
            for sample_idx in range(args.n_samples):
                sample_seed = _deterministic_seed(args.seed, rna_id, win_str, sample_idx)
                seed_everything(seed=sample_seed, deterministic=False)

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
                        infer_trajectory_max_length=5,
                        inplace_safe=True,
                        chunk_size=chunk_size,
                    )
                pred_np = pred_traj[0].detach().cpu().float().numpy()  # [5, N_atom, 3]

                for offset in (1, 2, 3, 4):
                    target_frame_idx = frame_indices[offset]
                    offset_ps = (
                        int(
                            round(
                                float(
                                    frame_times_ps[target_frame_idx]
                                    - frame_times_ps[f0_idx]
                                )
                            )
                        )
                        if frame_times_ps is not None
                        else offset * 100
                    )
                    pred_cif = _save_cif_structure(
                        path=(
                            pred_dir
                            / rna_id
                            / f"{win_tag}_s{sample_idx}_t{offset}.cif"
                        ),
                        coordinate=pred_np[offset],
                        atom_array=win_atom_array,
                        sample_name=f"{rna_id}_{win_tag}_s{sample_idx}_t{offset}",
                    )
                    geom = compute_geometry_diagnostics(
                        pred_coords=pred_np[offset],
                        ref_f0_coords=f0_coords_np,
                        resolved_mask=f0_mask_np,
                        bond_pairs=bond_pairs,
                        o3p_pairs=o3p_pairs,
                        excluded_pairs=excluded_pairs,
                    )
                    pending_jobs.append(
                        {
                            "rna_id": rna_id,
                            "n_tokens": n_tokens,
                            "window_frame_indices": win_str,
                            "frame_offset": offset,
                            "offset_ps": offset_ps,
                            "target_frame_index": target_frame_idx,
                            "sample_idx": sample_idx,
                            "pred_cif": pred_cif,
                            "ref_pdb": ref_paths[offset],
                            "baseline": baseline_scores[offset],
                            "geom": geom,
                        }
                    )

            # Score all (sample, offset) structures for this window with USalign.
            def _score_job(job: dict[str, Any]) -> dict[str, Any]:
                us = run_usalign(usalign_bin, job["pred_cif"], job["ref_pdb"])
                base = job["baseline"]
                return {
                    "rna_id": job["rna_id"],
                    "n_tokens": job["n_tokens"],
                    "window_frame_indices": job["window_frame_indices"],
                    "frame_offset": job["frame_offset"],
                    "offset_ps": job["offset_ps"],
                    "target_frame_index": job["target_frame_index"],
                    "sample_idx": job["sample_idx"],
                    "tm_prediction_normalized": us["tm_prediction_normalized"],
                    "tm_reference_normalized": us["tm_reference_normalized"],
                    "rmsd": us["rmsd"],
                    "baseline_tm_prediction_normalized": base[
                        "tm_prediction_normalized"
                    ],
                    "baseline_tm_reference_normalized": base["tm_reference_normalized"],
                    "baseline_rmsd": base["rmsd"],
                    "tm_improvement": (
                        us["tm_reference_normalized"]
                        - base["tm_reference_normalized"]
                    ),
                    "rmsd_reduction": base["rmsd"] - us["rmsd"],
                    "bond_mae_vs_f0": job["geom"]["bond_mae_vs_f0"],
                    "o3p_max_dev_vs_f0": job["geom"]["o3p_max_dev_vs_f0"],
                    "clashes_per_1k_atoms": job["geom"]["clashes_per_1k_atoms"],
                    "prediction_path": str(job["pred_cif"]),
                    "reference_path": str(job["ref_pdb"]),
                }

            if args.num_usalign_workers > 1 and len(pending_jobs) > 1:
                with ThreadPoolExecutor(max_workers=args.num_usalign_workers) as pool:
                    scored = list(pool.map(_score_job, pending_jobs))
            else:
                scored = [_score_job(job) for job in pending_jobs]
            all_metric_rows.extend(scored)

        # Release GPU cache between RNAs.
        del s_inputs, s_init, z_init, s_static, z_static, input_feature_dict
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(args.output_dir / "structure_metrics.csv", all_metric_rows)
    per_rna_rows, summary, report_md = aggregate_evaluation_results(
        all_metric_rows,
        seed=args.seed,
        metadata={
            "checkpoint": str(args.checkpoint),
            "config": str(args.config) if args.config else None,
            "model_name": str(configs.model_name),
            "windows_csv": str(args.windows_csv),
            "n_samples": args.n_samples,
            "n_step": args.n_step,
            "n_cycle": args.n_cycle,
            "noise_scale_lambda": args.noise_scale_lambda,
            "step_scale_eta": args.step_scale_eta,
            "default_temperature": args.default_temperature,
            "dtype": args.dtype,
            "seed": args.seed,
            "elapsed_seconds": round(time.time() - started, 2),
        },
    )
    _write_csv(args.output_dir / "per_rna.csv", per_rna_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "evaluation_report.md").write_text(report_md, encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
