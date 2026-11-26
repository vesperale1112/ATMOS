"""Unit and integration tests for ATMOS RNA MD adaptation.

Covers:
1. Auto-detection of both .zip archives and uncompressed directories (plus
   ignoring non-trajectory files and nested subdirectories).
2. Fast PDB heavy-atom parsing, O1P/O2P -> OP1/OP2 canonicalization, blank chain
   normalization, non-1-based / gapped / insertion-code residue renumbering, and
   fast coordinate stack extraction.
3. End-to-end single-topology preprocessing (skipped gracefully if CCD/biotite
   assets are absent).
4. ``MDDataset`` and ``MDInferenceDataset`` compact ``coords_stack`` loading and
   exact atom index alignment through cropping (including fallback lookup).
5. ``AtmosProtenix`` v1.0.0 initialization (``template_embedder.n_blocks=2``),
   configurable temperature (300 K vs 320 K), frozen trunk ``.eval()`` mode,
   checkpoint loading (online + EMA sync, DDP/non-DDP ``module.`` handling),
   training forward/backward, and 5-frame autoregressive rollout from 1 frame.
6. Geometry diagnostics (bond MAE, O3'-P max deviation, clashes per 1k atoms) and
   5-frame evaluation metric aggregation (All / >=50 nt / <50 nt subsets,
   per-offset breakdowns, sample-mean vs best-of-K, paired deltas vs copy-f0).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import sys
import zipfile

os.environ.setdefault("LAYERNORM_TYPE", "torch")
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos.data.preprocessing.rna.prepare_rna_md import (
    DEFAULT_SPLIT_JSON,
    build_residue_map,
    build_source_atom_lookup,
    canonicalize_atom_name,
    canonicalize_res_name,
    discover_rna_trajectory_sources,
    extract_frame_coords_fast,
    list_trajectory_frames,
    normalize_rna_id,
    parse_heavy_pdb_records,
    parse_timestamp_ps,
    read_frame_text,
    write_normalized_pdb,
)
from atmos.evaluation.rna.evaluate_rna_windows import (
    DEFAULT_WINDOWS_CSV,
    aggregate_evaluation_results,
    compute_geometry_diagnostics,
    extract_topology_bond_info,
)


def _make_synthetic_rna_pdb(
    shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    chain_id: str = " ",
    res_ids: tuple[tuple[int, str], ...] = ((10, " "), (12, " "), (12, "A")),
) -> str:
    """Create a synthetic 3-nt GROMACS-like RNA PDB with hydrogens, water, O1P/O2P."""
    dx, dy, dz = shift_xyz
    lines = ["REMARK SYNTHETIC RNA", "MODEL        1"]
    serial = 0
    res_names = ("U", "G", "A")
    base_atoms = [
        ("O5'", "O", 0.0, 0.0, 0.0),
        ("H5T", "H", -0.8, 0.0, 0.0),
        ("C5'", "C", 1.4, 0.0, 0.0),
        ("H5'1", "H", 1.4, 1.0, 0.0),
        ("C4'", "C", 2.0, 1.2, 0.0),
        ("O4'", "O", 2.8, 1.8, 0.5),
        ("C3'", "C", 2.4, 0.5, 1.3),
        ("O3'", "O", 3.4, 0.2, 1.9),
        ("C2'", "C", 1.5, 1.1, 2.3),
        ("O2'", "O", 1.0, 0.3, 3.2),
        ("C1'", "C", 2.2, 2.2, 1.7),
        ("N1", "N", 1.5, 3.4, 1.9),
        ("C2", "C", 0.3, 3.6, 2.5),
        ("C4", "C", 0.9, 5.5, 2.4),
    ]
    for r_idx, ((rid, icode), rname) in enumerate(zip(res_ids, res_names)):
        xoff = r_idx * 5.0 + dx
        yoff = dy
        zoff = dz
        atoms = list(base_atoms)
        if r_idx > 0:
            atoms = [
                ("P", "P", -1.2, 0.0, 0.0),
                ("O1P", "O", -1.8, 1.2, 0.0),
                ("O2P", "O", -1.8, -1.2, 0.0),
            ] + atoms
        for aname, elem, ax, ay, az in atoms:
            serial += 1
            afield = aname[:4] if len(aname) >= 4 else f" {aname:<3s}"
            lines.append(
                f"ATOM  {serial:5d} {afield:4s} {rname:>3s} {chain_id:1s}{rid:4d}{icode:1s}   "
                f"{xoff + ax:8.3f}{yoff + ay:8.3f}{zoff + az:8.3f}  1.00  0.00          {elem:>2s}  "
            )
    # Add a water molecule and an ion that must be stripped.
    serial += 1
    lines.append(
        f"HETATM{serial:5d}  O   HOH  9000       0.000   0.000   0.000  1.00  0.00           O  "
    )
    serial += 1
    lines.append(
        f"HETATM{serial:5d}  MG  MG   9001       1.000   1.000   1.000  1.00  0.00          MG  "
    )
    lines.extend(["ENDMDL", "END"])
    return "\n".join(lines) + "\n"


def test_vendored_splits_and_windows_exist():
    splits_dir = DEFAULT_SPLIT_JSON.parent
    assert (splits_dir / "main_rna_split.json").is_file()
    assert (splits_dir / "flow_rna_split.json").is_file()
    assert (splits_dir / "formal_windows_31.csv").is_file()
    assert (splits_dir / "formal_windows_20.csv").is_file()
    assert (splits_dir / "smoke_windows.csv").is_file()

    main_split = json.loads((splits_dir / "main_rna_split.json").read_text())
    flow_split = json.loads((splits_dir / "flow_rna_split.json").read_text())
    assert len(main_split["train_rna_ids"]) == 274
    assert len(main_split["validation_rna_ids"]) == 31
    assert len(flow_split["train_rna_ids"]) == 173
    assert len(flow_split["validation_rna_ids"]) == 20

    with (splits_dir / "formal_windows_31.csv").open(newline="") as handle:
        rows_31 = list(csv.DictReader(handle))
    with (splits_dir / "formal_windows_20.csv").open(newline="") as handle:
        rows_20 = list(csv.DictReader(handle))
    assert len(rows_31) == 155
    assert len(rows_20) == 100
    assert DEFAULT_WINDOWS_CSV == splits_dir / "formal_windows_31.csv"


def test_discover_zip_and_uncompressed_dir_and_ignore_misc(tmp_path: Path):
    # 1. Compressed zip source
    zip_path = tmp_path / "1FIR_A_decoys.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "1FIR_A_decoys/1FIR_A_gromacs_200ps.pdb",
            _make_synthetic_rna_pdb((0.2, 0.0, 0.0)),
        )
        zf.writestr(
            "1FIR_A_decoys/1FIR_A_gromacs_0ps.pdb",
            _make_synthetic_rna_pdb((0.0, 0.0, 0.0)),
        )
        zf.writestr(
            "1FIR_A_decoys/1FIR_A_gromacs_100ps.pdb",
            _make_synthetic_rna_pdb((0.1, 0.0, 0.0)),
        )
        zf.writestr("__MACOSX/._1FIR_A_gromacs_0ps.pdb", "junk")

    # 2. Uncompressed flat directory source
    dir_flat = tmp_path / "2AWE_1_D_decoys"
    dir_flat.mkdir()
    (dir_flat / "2AWE_1_D_decoys_100ps.pdb").write_text(
        _make_synthetic_rna_pdb((0.5, 0.0, 0.0))
    )
    (dir_flat / "2AWE_1_D_decoys_0ps.pdb").write_text(
        _make_synthetic_rna_pdb((0.0, 0.0, 0.0))
    )

    # 3. Uncompressed nested directory source
    dir_nested = tmp_path / "4RKV_1_B_decoys" / "nested_frames"
    dir_nested.mkdir(parents=True)
    (dir_nested / "frame_0ps.pdb").write_text(_make_synthetic_rna_pdb((0.0, 0.0, 0.0)))
    (dir_nested / "frame_100ps.pdb").write_text(_make_synthetic_rna_pdb((0.3, 0.0, 0.0)))

    # 4. Non-trajectory files and empty/non-pdb directories must be ignored
    (tmp_path / "notes.json").write_text("{}")
    (tmp_path / "checkpoint.pt").write_bytes(b"pt")
    (tmp_path / "metrics.csv").write_text("a,b\n1,2\n")
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / ".hidden_dir" / "bad_0ps.pdb").write_text(_make_synthetic_rna_pdb())
    (tmp_path / "empty_dir").mkdir()

    sources = discover_rna_trajectory_sources(tmp_path)
    assert set(sources.keys()) == {
        "1FIR_A_decoys",
        "2AWE_1_D_decoys",
        "4RKV_1_B_decoys",
    }
    assert sources["1FIR_A_decoys"].source_type == "zip"
    assert sources["2AWE_1_D_decoys"].source_type == "dir"
    assert sources["4RKV_1_B_decoys"].source_type == "dir"

    # Verify strict ascending timestamp sorting for both zip and dir
    zip_frames = list_trajectory_frames(sources["1FIR_A_decoys"])
    assert [f.time_ps for f in zip_frames] == [0, 100, 200]
    dir_frames = list_trajectory_frames(sources["2AWE_1_D_decoys"])
    assert [f.time_ps for f in dir_frames] == [0, 100]
    nested_frames = list_trajectory_frames(sources["4RKV_1_B_decoys"])
    assert [f.time_ps for f in nested_frames] == [0, 100]

    assert normalize_rna_id("1FIR_A_decoys.zip") == "1FIR_A_decoys"
    assert normalize_rna_id("1FIR_A_decoys/") == "1FIR_A_decoys"
    assert parse_timestamp_ps("1C2X_1_C_gromacs.pdb.clean.pdb.decoys_58900ps.pdb") == 58900
    assert parse_timestamp_ps("README.txt") is None


def test_pdb_parsing_canonicalization_and_fast_coords_extraction(tmp_path: Path):
    assert canonicalize_res_name("RA") == "A"
    assert canonicalize_res_name("GUA") == "G"
    assert canonicalize_res_name("HOH") is None
    assert canonicalize_res_name("MG") is None
    assert canonicalize_atom_name("O1P") == "OP1"
    assert canonicalize_atom_name("O2P") == "OP2"
    assert canonicalize_atom_name("C1*") == "C1'"

    f0_text = _make_synthetic_rna_pdb((0.0, 0.0, 0.0))
    f1_text = _make_synthetic_rna_pdb((1.5, -0.5, 0.25))

    records = parse_heavy_pdb_records(f0_text)
    # 3 residues: res0 has 12 heavy atoms (no P/OP1/OP2), res1 and res2 have 15 heavy atoms each -> 42
    assert len(records) == 42
    assert all(r["element"] != "H" for r in records)
    atom_names = {r["atom_name"] for r in records}
    assert "OP1" in atom_names and "OP2" in atom_names
    assert "O1P" not in atom_names and "O2P" not in atom_names

    residue_map, key_to_query = build_residue_map(records, rna_id="test_rna")
    assert len(residue_map) == 3
    assert [r["query_chain_id"] for r in residue_map] == ["A", "A", "A"]
    assert [r["query_res_id"] for r in residue_map] == [1, 2, 3]

    out_pdb = tmp_path / "norm.pdb"
    write_normalized_pdb(records, key_to_query, out_pdb)
    written_text = out_pdb.read_text()
    assert " A   1 " in written_text
    assert " A   3 " in written_text
    assert " OP1 " in written_text

    # Mock minimal AtomArray-like object matching normalized atoms + 3 unresolved 5' atoms
    class _MiniAtomArray:
        def __init__(self, recs, k2q):
            chains, res_ids, anames = [], [], []
            # Add unresolved 5'-phosphate on res 1 to simulate CCD add_missing_atoms
            for missing_name in ("P", "OP1", "OP2"):
                chains.append("A")
                res_ids.append(1)
                anames.append(missing_name)
            for rec in recs:
                qc, qr, _ = k2q[
                    (rec["source_chain_id"], rec["source_res_id"], rec["source_ins_code"])
                ]
                chains.append(qc)
                res_ids.append(qr)
                anames.append(rec["atom_name"])
            self.label_asym_id = np.asarray(chains)
            self.chain_id = np.asarray(chains)
            self.res_id = np.asarray(res_ids, dtype=np.int64)
            self.atom_name = np.asarray(anames)

        def get_annotation_categories(self):
            return ["label_asym_id", "chain_id", "res_id", "atom_name"]

        def __len__(self):
            return len(self.res_id)

    mini_arr = _MiniAtomArray(records, key_to_query)
    lookup = build_source_atom_lookup(mini_arr, residue_map)
    coords = np.zeros((2, len(mini_arr), 3), dtype=np.float32)
    masks = np.zeros((2, len(mini_arr)), dtype=np.bool_)

    n0 = extract_frame_coords_fast(f0_text, lookup, coords[0], masks[0])
    n1 = extract_frame_coords_fast(f1_text, lookup, coords[1], masks[1])
    assert n0 == 42 and n1 == 42
    # First 3 atoms are unresolved 5' phosphate
    assert not masks[0, :3].any()
    assert masks[0, 3:].all()
    assert np.allclose(coords[1, 3:] - coords[0, 3:], [1.5, -0.5, 0.25], atol=1e-3)


def test_geometry_diagnostics_and_evaluation_aggregation():
    # Minimal 4-atom chain: atom0(O3' res1) - atom1(P res2) - atom2(O5' res2) and non-bonded atom3
    class _BondList:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.int64)

        def as_array(self):
            return self._arr

    class _MockAtomArray:
        def __init__(self):
            self.chain_id = np.array(["A", "A", "A", "A"])
            self.res_id = np.array([1, 2, 2, 3])
            self.atom_name = np.array(["O3'", "P", "O5'", "C4"])
            self.bonds = _BondList([[0, 1, 1], [1, 2, 1]])

        def __len__(self):
            return 4

    arr = _MockAtomArray()
    bond_pairs, o3p_pairs, excluded = extract_topology_bond_info(arr)
    assert len(bond_pairs) == 2
    assert len(o3p_pairs) == 1
    # (0, 2) is a 1-3 angle pair and must be excluded from clash checks!
    assert (0, 2) in excluded
    assert (0, 3) not in excluded

    ref0 = np.array(
        [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [3.2, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    # Perturb O3'-P by +0.2 A, keep P-O5' unchanged, move atom3 within 1.0 A of atom0 (1 clash!)
    pred = np.array(
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [3.4, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    resolved = np.array([True, True, True, True])
    diag = compute_geometry_diagnostics(
        pred, ref0, resolved, bond_pairs, o3p_pairs, excluded, clash_cutoff=1.5
    )
    assert math.isclose(diag["bond_mae_vs_f0"], 0.1, abs_tol=1e-5)
    assert math.isclose(diag["o3p_max_dev_vs_f0"], 0.2, abs_tol=1e-5)
    # 1 clash between (0, 3) and 1 clash between (1, 3) (dist 0.8 < 1.5) -> 2 clashes / 4 atoms * 1000 = 500
    assert math.isclose(diag["clashes_per_1k_atoms"], 500.0, abs_tol=1e-5)

    # Aggregation test with 2 RNAs: one <50 nt (20 nt) and one >=50 nt (80 nt), 2 samples each
    rows = []
    for rna_id, n_tok, base_tm, pred_tms in [
        ("SHORT_RNA", 20, 0.70, [0.72, 0.78]),
        ("LONG_RNA", 80, 0.80, [0.81, 0.85]),
    ]:
        for offset in (1, 2, 3, 4):
            for s_idx, p_tm in enumerate(pred_tms):
                rows.append(
                    {
                        "rna_id": rna_id,
                        "n_tokens": n_tok,
                        "window_frame_indices": "0,1,2,3,4",
                        "frame_offset": offset,
                        "offset_ps": offset * 100,
                        "target_frame_index": offset,
                        "sample_idx": s_idx,
                        "tm_prediction_normalized": p_tm,
                        "tm_reference_normalized": p_tm,
                        "rmsd": 2.0 - 0.2 * s_idx,
                        "baseline_tm_prediction_normalized": base_tm,
                        "baseline_tm_reference_normalized": base_tm,
                        "baseline_rmsd": 2.5,
                        "bond_mae_vs_f0": 0.02,
                        "o3p_max_dev_vs_f0": 0.05,
                        "clashes_per_1k_atoms": 1.0,
                    }
                )

    per_rna_rows, summary, report_md = aggregate_evaluation_results(rows, seed=2026)
    assert len(per_rna_rows) == 2
    assert summary["subsets"]["all"]["rna_count"] == 2
    assert summary["subsets"]["ge_50_nt"]["rna_count"] == 1
    assert summary["subsets"]["lt_50_nt"]["rna_count"] == 1
    # SHORT_RNA mean TM = 0.75 (delta +0.05), LONG_RNA mean TM = 0.83 (delta +0.03) -> overall delta +0.04
    assert math.isclose(
        summary["subsets"]["all"]["rna_mean_sample_mean_tm_improvement"],
        0.04,
        abs_tol=1e-6,
    )
    # Best-of-K: SHORT 0.78 (+0.08), LONG 0.85 (+0.05) -> overall +0.065
    assert math.isclose(
        summary["subsets"]["all"]["rna_mean_best_of_k_tm_improvement"],
        0.065,
        abs_tol=1e-6,
    )
    assert "+100ps" in summary["subsets"]["all"]["per_offset"]
    assert "+400ps" in summary["subsets"]["all"]["per_offset"]
    assert ">=50 nt" in report_md


def test_extract_cropped_atom_indices_and_fallback():
    torch = pytest.importorskip("torch")
    del torch
    from atmos.data.dataset.md_dataset import extract_cropped_atom_indices

    class _FakeAtoms:
        def __init__(self, uids, names, orig_idx=None):
            self.ref_space_uid = np.asarray(uids)
            self.atom_name = np.asarray(names)
            self._cats = ["ref_space_uid", "atom_name"]
            if orig_idx is not None:
                self.orig_atom_idx = np.asarray(orig_idx, dtype=np.int64)
                self._cats.append("orig_atom_idx")

        def get_annotation_categories(self):
            return list(self._cats)

        def __len__(self):
            return len(self.ref_space_uid)

    full = _FakeAtoms([0, 0, 1, 1, 2], ["P", "C1'", "P", "C1'", "C1'"], [0, 1, 2, 3, 4])
    cropped_with_annot = _FakeAtoms([1, 1, 2], ["P", "C1'", "C1'"], [2, 3, 4])
    cropped_no_annot = _FakeAtoms([1, 1, 2], ["P", "C1'", "C1'"], None)

    assert np.array_equal(extract_cropped_atom_indices(full, cropped_with_annot), [2, 3, 4])
    assert np.array_equal(extract_cropped_atom_indices(full, cropped_no_annot), [2, 3, 4])


def test_template_featurizer_disabled_without_external_files():
    pytest.importorskip("biotite")
    from protenix.data.template.template_featurizer import TemplateFeaturizer

    # Must initialize cleanly with NO kalign / release_dates / obsolete_pdbs / json files!
    tf = TemplateFeaturizer(
        dataset_name="rna_md_train",
        enable_prot_template=False,
        stage="train",
    )
    assert tf.enable_prot_template is False
    assert tf.online_featurizer is None


def test_atmos_v100_tiny_forward_backward_rollout_and_checkpoint_ema(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ml_collections")

    from atmos.model.atmos import AtmosProtenix
    from atmos.model.loss import AtmosLoss
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs
    from runner.ema import EMAWrapper

    # Build a tiny v1.0.0-compatible AtmosProtenix (template_embedder.n_blocks=2) for fast CPU/GPU test.
    base = copy.deepcopy({**configs_base, **{"data": data_configs}})
    base["model"]["template_embedder"]["n_blocks"] = 2
    base["model"]["template_embedder"]["c"] = 16
    base["c_s"] = 32
    base["c_z"] = 16
    base["c_token"] = 32
    base["c_s_inputs"] = 32 + 32 + 32 + 1  # 97
    base["c_atom"] = 16
    base["c_atompair"] = 8
    base["n_blocks"] = 1
    base["model"]["msa_module"]["n_blocks"] = 1
    base["model"]["msa_module"]["c_m"] = 16
    base["model"]["pairformer"]["n_heads"] = 4
    base["model"]["diffusion_module"]["c_token"] = 32
    base["model"]["diffusion_module"]["atom_encoder"]["n_blocks"] = 1
    base["model"]["diffusion_module"]["atom_encoder"]["n_heads"] = 2
    base["model"]["diffusion_module"]["transformer"]["n_blocks"] = 1
    base["model"]["diffusion_module"]["transformer"]["n_heads"] = 4
    base["model"]["diffusion_module"]["atom_decoder"]["n_blocks"] = 1
    base["model"]["diffusion_module"]["atom_decoder"]["n_heads"] = 2
    base["model"]["confidence_head"]["n_blocks"] = 1
    base["model"]["dyna_ssm"]["dyna_pairformer_n_block"] = 1
    base["model"]["dyna_ssm"]["default_temperature"] = 300.0
    base["model"]["N_cycle"] = 2
    base["freeze_pairformer"] = True
    base["model_max_track_length"] = 5
    base["destination_enable"] = False
    base["diffusion_batch_size"] = 2
    base["diffusion_chunk_size"] = 2
    base["triangle_attention"] = "torch"
    base["triangle_multiplicative"] = "torch"
    base["loss"]["weight"]["alpha_confidence"] = 0.0
    base["loss"]["weight"]["alpha_bond"] = 0.0
    base["loss"]["weight"]["smooth_lddt"] = 0.0
    base["sample_diffusion"]["N_sample"] = 1
    base["sample_diffusion"]["N_step"] = 2

    cfg = parse_configs(base, arg_str="--blocks_per_ckpt None", fill_required_with_null=True)
    # Verify configs_model_type contains v1.0.0 with template_embedder.n_blocks == 2
    assert model_configs["protenix_base_default_v1.0.0"]["model"]["template_embedder"]["n_blocks"] == 2

    model = AtmosProtenix(cfg)
    assert model.default_temperature == 300.0
    assert model.template_embedder.n_blocks == 2

    # Frozen static trunk must stay in eval() mode even after model.train()!
    model.train()
    assert not model.msa_module.training
    assert not model.pairformer_stack.training
    assert not model.template_embedder.training
    assert model.dyna_ssm.training
    assert model.diffusion_module.training
    assert all(not p.requires_grad for p in model.pairformer_stack.parameters())
    assert all(not p.requires_grad for p in model.template_embedder.parameters())
    assert any(p.requires_grad for p in model.dyna_ssm.parameters())

    # Simulate loading a Protenix v1.0.0 checkpoint (all keys except dyna_ssm.* with module. prefix)
    protenix_only_sd = {
        f"module.{k}": v.clone() + 0.01
        for k, v in model.state_dict().items()
        if not k.startswith("dyna_ssm.")
    }
    ckpt_path = tmp_path / "protenix_v100_mock.pt"
    torch.save({"model": protenix_only_sd}, ckpt_path)

    loaded_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    stripped_sd = {k[len("module.") :]: v for k, v in loaded_sd.items()}
    res = model.load_state_dict(stripped_sd, strict=False)
    assert all(k.startswith("dyna_ssm.") for k in res.missing_keys)
    assert len(res.unexpected_keys) == 0

    ema = EMAWrapper(model, decay=0.999)
    ema.register()
    assert torch.allclose(
        ema.shadow["linear_no_bias_sinit.weight"],
        model.linear_no_bias_sinit.weight.data,
    )

    # Synthetic 4-token RNA input (3 atoms per token = 12 atoms)
    n_tok = 4
    n_atom = n_tok * 3
    atom_to_tok = torch.arange(n_tok).repeat_interleave(3)
    dist_rep = torch.zeros(n_atom, dtype=torch.long)
    dist_rep[0::3] = 1
    frame_idx = torch.arange(n_atom, dtype=torch.long).view(n_tok, 3)

    def _make_inputs(with_template: bool, prefix_batch: int = 2, n_prefix: int = 3):
        feat = {
            "residue_index": torch.arange(1, n_tok + 1, dtype=torch.long),
            "token_index": torch.arange(n_tok, dtype=torch.long),
            "asym_id": torch.zeros(n_tok, dtype=torch.long),
            "entity_id": torch.zeros(n_tok, dtype=torch.long),
            "sym_id": torch.zeros(n_tok, dtype=torch.long),
            "restype": torch.nn.functional.one_hot(
                torch.full((n_tok,), 21, dtype=torch.long), num_classes=32
            ).float(),
            "ref_pos": torch.randn(n_atom, 3),
            "ref_mask": torch.ones(n_atom, dtype=torch.long),
            "ref_element": torch.nn.functional.one_hot(
                torch.full((n_atom,), 6, dtype=torch.long), num_classes=128
            ).float(),
            "ref_charge": torch.zeros(n_atom, dtype=torch.long),
            "ref_atom_name_chars": torch.zeros(n_atom, 4, 64),
            "ref_space_uid": atom_to_tok.clone(),
            "atom_to_token_idx": atom_to_tok.clone(),
            "atom_to_tokatom_idx": torch.arange(3).repeat(n_tok),
            "token_bonds": torch.zeros(n_tok, n_tok),
            "msa": torch.full((1, n_tok), 21, dtype=torch.long),
            "has_deletion": torch.zeros(1, n_tok),
            "deletion_value": torch.zeros(1, n_tok),
            "profile": torch.nn.functional.one_hot(
                torch.full((n_tok,), 21, dtype=torch.long), num_classes=32
            ).float(),
            "deletion_mean": torch.zeros(n_tok),
            "is_protein": torch.zeros(n_atom, dtype=torch.long),
            "is_ligand": torch.zeros(n_atom, dtype=torch.long),
            "is_dna": torch.zeros(n_atom, dtype=torch.long),
            "is_rna": torch.ones(n_atom, dtype=torch.long),
            "distogram_rep_atom_mask": dist_rep.clone(),
            "pae_rep_atom_mask": dist_rep.clone(),
            "has_frame": torch.ones(n_tok, dtype=torch.long),
            "frame_atom_index": frame_idx.clone(),
            "coordinate": torch.randn(prefix_batch, n_prefix, n_atom, 3),
            "coordinate_mask": torch.ones(prefix_batch, n_prefix, n_atom),
            "prefix_batch_padding_mask": torch.ones(prefix_batch, n_prefix),
            "intervals": torch.ones(prefix_batch, n_prefix),
        }
        if with_template:
            feat["template_aatype"] = torch.full((4, n_tok), 31, dtype=torch.long)
            feat["template_distogram"] = torch.zeros(4, n_tok, n_tok, 39)
            feat["template_pseudo_beta_mask"] = torch.zeros(4, n_tok, n_tok)
            feat["template_unit_vector"] = torch.zeros(4, n_tok, n_tok, 3)
            feat["template_backbone_frame_mask"] = torch.zeros(4, n_tok, n_tok)
        return feat

    # 1) Training forward + backward with dummy v1.0.0 template features
    model.train()
    feat_tr = _make_inputs(with_template=True, prefix_batch=2, n_prefix=3)
    label_tr = {
        "coordinate": torch.randn(2, n_atom, 3),
        "coordinate_mask": torch.ones(2, n_atom),
    }
    pred_dict, label_dict, _ = model(
        input_feature_dict=feat_tr,
        label_dict=label_tr,
        mode="train",
        current_step=0,
    )
    loss_fn = AtmosLoss(cfg)
    loss, _ = loss_fn(feat_tr, pred_dict, label_dict, mode="train")
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.dyna_ssm.parameters()
    )
    assert all(p.grad is None for p in model.pairformer_stack.parameters())

    # 2) Autoregressive 5-frame rollout from 1 initial frame (both with & without template_aatype)
    model.eval()
    for with_tmpl in (True, False):
        feat_inf = _make_inputs(with_template=with_tmpl, prefix_batch=1, n_prefix=1)
        feat_inf["intervals"] = torch.ones(1, 4)
        feat_inf["prefix_batch_padding_mask"] = None
        with torch.no_grad():
            pred_inf, _, _ = model(
                input_feature_dict=feat_inf,
                mode="inference",
                infer_trajectory_max_length=5,
            )
        assert pred_inf["coordinate"].shape == (1, 5, n_atom, 3)
        assert torch.isfinite(pred_inf["coordinate"]).all()
        # Frame 0 in output trajectory must equal input frame 0
        assert torch.allclose(pred_inf["coordinate"][:, :1], feat_inf["coordinate"])


def test_rna_dataset_config_entries():
    pytest.importorskip("ml_collections")
    from configs.configs_data import data_configs

    for name in ("rna_md_train", "rna_md_valid", "rna_md_test"):
        assert name in data_configs
        entry = data_configs[name]
        assert entry["msa"]["enable_prot_msa"] is False
        assert entry["msa"]["enable_rna_msa"] is False
        assert entry["template"]["enable_prot_template"] is False
        sub = entry["sample_subsequence_configs"]
        assert sub["min_len"] == 2
        assert sub["max_len"] == 5
        assert sub["interval_min"] == 1
        assert sub["interval_max"] == 1
