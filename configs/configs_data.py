# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified for ATMOS: dataset splits, trajectory sampling, and asset paths.

# pylint: disable=C0114,C0301
import os
from copy import deepcopy
from pathlib import Path

from protenix.config.extend_types import GlobalConfigValue, ListValue

ATMOS_ROOT_DIR = os.environ.get(
    "ATMOS_ROOT_DIR", str(Path(__file__).resolve().parents[1] / "atmos_oss")
)
PROTENIX_ROOT_DIR = os.environ.get(
    "PROTENIX_ROOT_DIR", str(Path(__file__).resolve().parents[1] / "af3-dev")
)


def _resolve_ccd_file(primary_rel: str, fallback_rel: str) -> str:
    """Resolve versioned CCD asset with fallback to unversioned Protenix layout."""
    primary = os.path.join(PROTENIX_ROOT_DIR, primary_rel)
    if os.path.exists(primary):
        return primary
    fallback = os.path.join(PROTENIX_ROOT_DIR, fallback_rel)
    if os.path.exists(fallback):
        return fallback
    return primary

default_test_configs = {
    "sampler_configs": {
        "sampler_type": "uniform",
    },
    "cropping_configs": {
        "method_weights": [
            0.0,  # ContiguousCropping
            0.0,  # SpatialCropping
            1.0,  # SpatialInterfaceCropping
        ],
        "crop_size": -1,
    },
    "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
    "constraint": {
        "enable": False,
        "fix_seed": False,  # True means use use the same contact in each evaluation.
    },
}

default_weighted_pdb_configs = {
    "sampler_configs": {
        "sampler_type": "weighted",
        "beta_dict": {
            "chain": 0.5,
            "interface": 1,
        },
        "alpha_dict": {
            "prot": 3,
            "nuc": 3,
            "ligand": 1,
        },
        "force_recompute_weight": True,
    },
    "cropping_configs": {
        "method_weights": ListValue([0.2, 0.4, 0.4]),
        "crop_size": GlobalConfigValue("train_crop_size"),
    },
    # "sample_weight": 0.5,
    "limits": -1,
    "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
    # If enabled, the training settings for different constraint types,
    # providing the model a certain proportion of constraints
    # that meet specific conditions.
    "constraint": {
        "enable": False,
        "fix_seed": False,
        "pocket": {
            "prob": 0.0,
            "size": 1 / 3,
            "spec_binder_chain": False,
            "max_distance_range": {"PP": ListValue([6, 20]), "LP": ListValue([6, 20])},
            "group": "complex",
            "distance_type": "center_atom",
        },
        "contact": {
            "prob": 0.0,
            "size": 1 / 3,
            "max_distance_range": {
                "PP": ListValue([6, 30]),
                "PL": ListValue([4, 10]),
            },
            "group": "complex",
            "distance_type": "center_atom",
        },
        "substructure": {
            "prob": 0.0,
            "size": 0.8,
            "mol_type_pairs": {
                "PP": 15,
                "PL": 10,
                "LP": 10,
            },
            "feature_type": "one_hot",
            "ratios": {
                "full": [
                    0.0,
                    0.5,
                    1.0,
                ],  # ratio options of full chain substructure constraint
                "partial": 0.3,  # ratio of partial chain substructure constraint
            },
            "coord_noise_scale": 0.05,
            "spec_asym_id": False,
        },
        "contact_atom": {
            "prob": 0.0,
            "size": 1 / 3,
            "max_distance_range": {
                "PP": ListValue([2, 12]),
                "PL": ListValue([2, 8]),
            },
            "min_distance": -1,
            "group": "complex",
            "distance_type": "atom",
            "feature_type": "continuous",
        },
    },
}

default_protein_monomer_dynamics_configs = {
    "sampler_configs": {
        "sampler_type": "uniform", # disable weighted sampling
    },
    "cropping_configs": {
        "method_weights": ListValue([1.0, 0.0, 0.0]),
        "crop_size": GlobalConfigValue("train_crop_size"),
    },
    # "sample_weight": 0.5,
    "limits": -1,
    "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
    "sample_subsequence_configs": { # Example: forward simulation with frame interval one.
        "min_len": 2,
        "max_len": 20,
        "enable_non_equal_interval": False,
        "interval_min": 1,
        "interval_max": 1,
        "w_destination": GlobalConfigValue("destination_enable"),
    }
}

default_protein_monomer_dynamics_test_configs = {
    "sampler_configs": {
        "sampler_type": "uniform",
    },
    "cropping_configs": {
        "method_weights": [
            1.0,  # ContiguousCropping
            0.0,  # SpatialCropping
            0.0,  # SpatialInterfaceCropping
        ],
        "crop_size": -1,
    },
    "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
    "sample_subsequence_configs": { # Example: forward simulation with frame interval one.
        "min_len": 2,
        "max_len": 20,
        "enable_non_equal_interval": False,
        "interval_min": 1,
        "interval_max": 1,
        "w_destination": GlobalConfigValue("destination_enable")
    }
}

default_misato_dynamics_configs = {
    "sampler_configs": {"sampler_type": "uniform"},
    "cropping_configs": {
        "method_weights": ListValue([0.0, 0.0, 1.0]),
        "crop_size": GlobalConfigValue("train_crop_size"),
        "spatial_crop_complete_lig": True,
        "remove_metal": False,
    },
    "sample_subsequence_configs": {
        "min_len": 2,
        "max_len": GlobalConfigValue("model_max_track_length"),
        "enable_non_equal_interval": False,
        "interval_min": 1,
        "interval_max": 1,
        "w_destination": GlobalConfigValue("destination_enable"),
    },
    "msa": {
        "enable_prot_msa": True,
        "prot_seq_or_filename_to_msadir_jsons": ListValue(
            [os.path.join(ATMOS_ROOT_DIR, "misato/seq_to_pdb_index.json")]
        ),
        "prot_msadir_raw_paths": ListValue(
            [os.path.join(ATMOS_ROOT_DIR, "misato/msa_template")]
        ),
        "enable_rna_msa": False,
    },
    "template": {"enable_prot_template": False},
}

default_mdcath_tempo_msa_template_configs = {
    "msa": {
        "enable_prot_msa": True,
        "prot_seq_or_filename_to_msadir_jsons": ListValue(
            [
                os.path.join(
                    ATMOS_ROOT_DIR,
                    "mdCATH_tempo/mdcath_msa/seq_to_pdb_index.json",
                )
            ]
        ),
        "prot_msadir_raw_paths": ListValue(
            [
                os.path.join(
                    ATMOS_ROOT_DIR,
                    "mdCATH_tempo/mdcath_msa/msa_template",
                )
            ]
        ),
        "enable_rna_msa": False,
    },
    "template": {
        "enable_prot_template": False,
    },
}

default_rna_msa_template_configs = {
    "msa": {
        "enable_prot_msa": False,
        "enable_rna_msa": False,
    },
    "template": {
        "enable_prot_template": False,
    },
}

default_rna_dynamics_configs = {
    "sampler_configs": {
        "sampler_type": "uniform",
    },
    "cropping_configs": {
        "method_weights": ListValue([1.0, 0.0, 0.0]),
        "crop_size": GlobalConfigValue("train_crop_size"),
    },
    "limits": -1,
    "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
    "sample_subsequence_configs": {
        "min_len": 2,
        "max_len": 5,
        "enable_non_equal_interval": False,
        "interval_min": 1,
        "interval_max": 1,
        "w_destination": GlobalConfigValue("destination_enable"),
    },
    **deepcopy(default_rna_msa_template_configs),
}

default_rna_dynamics_test_configs = {
    "sampler_configs": {
        "sampler_type": "uniform",
    },
    "cropping_configs": {
        "method_weights": [
            1.0,  # ContiguousCropping
            0.0,  # SpatialCropping
            0.0,  # SpatialInterfaceCropping
        ],
        "crop_size": -1,
    },
    "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
    "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
    "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
    "sample_subsequence_configs": {
        "min_len": 2,
        "max_len": 5,
        "enable_non_equal_interval": False,
        "interval_min": 1,
        "interval_max": 1,
        "w_destination": GlobalConfigValue("destination_enable"),
    },
    **deepcopy(default_rna_msa_template_configs),
}

data_configs = {
    "num_dl_workers": 16,
    "epoch_size": 10000,
    "train_ref_pos_augment": True,
    "test_ref_pos_augment": True,
    "train_sets": ListValue(["weightedPDB_before2109_wopb_nometalc_0925"]),
    "train_sampler": {
        "train_sample_weights": ListValue([1.0]),
        "sampler_type": "weighted",
    },
    "test_sets": ListValue(["recentPDB_1536_sample384_0925"]),
    # NOTE:
    # `weightedPDB_before2109_wopb_nometalc_0925` is compatible with the `2024.05.22` data version
    # downloaded via `scripts/database/download_protenix_data.sh`.
    # `weightedPDB_before250701_v20260101` and `weightedPDB_before210930_v20260101` are compatible
    # with the `2026.01.01` data version.
    "weightedPDB_before2109_wopb_nometalc_0925": {
        "base_info": {
            "mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                PROTENIX_ROOT_DIR, "mmcif_bioassembly"
            ),
            "indices_fpath": os.path.join(
                PROTENIX_ROOT_DIR,
                "indices/weightedPDB_indices_before_2021-09-30_wo_posebusters_resolution_below_9.csv.gz",
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,  # can be used for removing data with too many tokens.
            "use_reference_chains_only": False,
            "exclusion": {  # do not sample the data based on ions.
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    "weightedPDB_before250701_v20260101": {
        "base_info": {
            "mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                PROTENIX_ROOT_DIR, "mmcif_bioassembly"
            ),
            "indices_fpath": os.path.join(
                PROTENIX_ROOT_DIR,
                "indices/indices_20260107-20chains_before_2025-07-01_res4.5.csv.gz",
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,  # can be used for removing data with too many tokens.
            "use_reference_chains_only": False,
            "exclusion": {  # do not sample the data based on ions.
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    "weightedPDB_before210930_v20260101": {
        "base_info": {
            "mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                PROTENIX_ROOT_DIR, "mmcif_bioassembly"
            ),
            "indices_fpath": os.path.join(
                PROTENIX_ROOT_DIR,
                "indices/indices_20260107-20chains_before_2021-09-30_res4.5.csv.gz",
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,  # can be used for removing data with too many tokens.
            "use_reference_chains_only": False,
            "exclusion": {  # do not sample the data based on ions.
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_weighted_pdb_configs),
    },
    "recentPDB_1536_sample384_0925": {
        "base_info": {
            "mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "mmcif"),
            "bioassembly_dict_dir": os.path.join(
                PROTENIX_ROOT_DIR, "recentPDB_bioassembly"
            ),
            "indices_fpath": os.path.join(
                PROTENIX_ROOT_DIR, "indices/recentPDB_low_homology_maxtoken1536.csv"
            ),
            "pdb_list": os.path.join(
                PROTENIX_ROOT_DIR,
                "indices/recentPDB_low_homology_maxtoken1024_sample384_pdb_id.txt",
            ),
            "max_n_token": GlobalConfigValue("test_max_n_token"),  # filter data
            "sort_by_n_token": False,
            "group_by_pdb_id": True,
            "find_eval_chain_interface": True,
        },
        **deepcopy(default_test_configs),
    },
    "posebusters_0925": {
        "base_info": {
            "mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "posebusters_mmcif"),
            "bioassembly_dict_dir": os.path.join(
                PROTENIX_ROOT_DIR, "posebusters_bioassembly"
            ),
            "indices_fpath": os.path.join(
                PROTENIX_ROOT_DIR, "indices/posebusters_indices_mainchain_interface.csv"
            ),
            "pdb_list": "",
            "find_pocket": True,
            "find_all_pockets": False,
            "max_n_token": GlobalConfigValue("test_max_n_token"),  # filter data
        },
        **deepcopy(default_test_configs),
    },
    "mdCATH_tempo_train": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "mdCATH_tempo/mdCATH_tempo_train"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR,
                "mdCATH_tempo/mdCATH_tempo_train.csv",
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,  # can be used for removing data with too many tokens.
            "use_reference_chains_only": False,
            "exclusion": {  # do not sample the data based on ions.
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_protein_monomer_dynamics_configs),
        **deepcopy(default_mdcath_tempo_msa_template_configs),
    },
    "mdCATH_tempo_valid": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "mdCATH_tempo/mdCATH_tempo_valid"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR,
                "mdCATH_tempo/mdCATH_tempo_valid.csv",
            ),
            "pdb_list": "",
            "max_n_token": GlobalConfigValue("test_max_n_token"),
            "sort_by_n_token": True,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_protein_monomer_dynamics_test_configs),
        **deepcopy(default_mdcath_tempo_msa_template_configs),
    },
    "mdCATH_tempo_test": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "mdCATH_tempo/mdCATH_tempo_test"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR,
                "mdCATH_tempo/mdCATH_tempo_test.csv",
            ),
            "pdb_list": "",
            "max_n_token": GlobalConfigValue("test_max_n_token"),  # filter data
            "sort_by_n_token": True,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_protein_monomer_dynamics_test_configs),
        **deepcopy(default_mdcath_tempo_msa_template_configs),
    },
    "misato_train": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(ATMOS_ROOT_DIR, "misato/train_MD"),
            "indices_fpath": os.path.join(ATMOS_ROOT_DIR, "misato/train_MD.csv"),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,
        },
        **deepcopy(default_misato_dynamics_configs),
        "lig_atom_rename": GlobalConfigValue("train_lig_atom_rename"),
        "shuffle_mols": GlobalConfigValue("train_shuffle_mols"),
        "shuffle_sym_ids": GlobalConfigValue("train_shuffle_sym_ids"),
    },
    "misato_valid": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(ATMOS_ROOT_DIR, "misato/val_MD"),
            "indices_fpath": os.path.join(ATMOS_ROOT_DIR, "misato/val_MD.csv"),
            "pdb_list": "",
            "max_n_token": GlobalConfigValue("test_max_n_token"),
            "sort_by_n_token": True,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_misato_dynamics_configs),
        "lig_atom_rename": GlobalConfigValue("test_lig_atom_rename"),
        "shuffle_mols": GlobalConfigValue("test_shuffle_mols"),
        "shuffle_sym_ids": GlobalConfigValue("test_shuffle_sym_ids"),
    },
    "misato_test": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(ATMOS_ROOT_DIR, "misato/test_MD"),
            "indices_fpath": os.path.join(ATMOS_ROOT_DIR, "misato/test_MD.csv"),
            "pdb_list": str(
                Path(__file__).resolve().parents[1]
                / "atmos/data/preprocessing/misato/misato_test_include_only_list.txt"
            ),
            "max_n_token": GlobalConfigValue("test_max_n_token"),
            "sort_by_n_token": False,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_test_configs),
        "cropping_configs": {
            "method_weights": ListValue([0.0, 0.0, 1.0]),
            "crop_size": GlobalConfigValue("train_crop_size"),
            "spatial_crop_complete_lig": True,
            "remove_metal": False,
        },
        "msa": {
            "enable_prot_msa": True,
            "prot_seq_or_filename_to_msadir_jsons": ListValue(
                [os.path.join(ATMOS_ROOT_DIR, "misato/seq_to_pdb_index.json")]
            ),
            "prot_msadir_raw_paths": ListValue(
                [os.path.join(ATMOS_ROOT_DIR, "misato/msa_template")]
            ),
            "enable_rna_msa": False,
        },
        "template": {"enable_prot_template": False},
    },
    "rna_md_train": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_train"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_train.csv"
            ),
            "pdb_list": "",
            "random_sample_if_failed": True,
            "max_n_token": -1,
            "use_reference_chains_only": False,
            "exclusion": {
                "mol_1_type": ListValue(["ions"]),
                "mol_2_type": ListValue(["ions"]),
            },
        },
        **deepcopy(default_rna_dynamics_configs),
    },
    "rna_md_valid": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_valid"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_valid.csv"
            ),
            "pdb_list": "",
            "max_n_token": GlobalConfigValue("test_max_n_token"),
            "sort_by_n_token": True,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_rna_dynamics_test_configs),
    },
    "rna_md_test": {
        "base_info": {
            "mmcif_dir": "",
            "bioassembly_dict_dir": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_valid"
            ),
            "indices_fpath": os.path.join(
                ATMOS_ROOT_DIR, "rna_md/rna_md_valid.csv"
            ),
            "pdb_list": "",
            "max_n_token": GlobalConfigValue("test_max_n_token"),
            "sort_by_n_token": True,
            "group_by_pdb_id": True,
        },
        **deepcopy(default_rna_dynamics_test_configs),
    },
    "msa": {
        "enable_prot_msa": True,
        "prot_seq_or_filename_to_msadir_jsons": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "common/seq_to_pdb_index.json")]
        ),
        "prot_msadir_raw_paths": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "mmcif_msa_template")]
        ),
        "prot_pairing_dbs": ListValue(["pairing"]),
        "prot_non_pairing_dbs": ListValue(
            ["pairing-non_pairing"]
        ),  # Separated by "-", "pairing-non_pairing" means both pairing and non_pairing are used as non_pairing,
        # with pairing used first.
        "prot_indexing_methods": ListValue(["sequence"]),
        "enable_rna_msa": True,  # enable rna msa
        "rna_seq_or_filename_to_msadir_jsons": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "rna_msa/rna_sequence_to_pdb_chains.json")]
        ),
        "rna_msadir_raw_paths": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "rna_msa/msas")]
        ),
        "rna_indexing_methods": ListValue(["sequence"]),
        "min_size": {
            "train": 1,
            "test": 1,
        },
        "max_size": {
            "train": 16384,
            "test": 16384,
        },
        "sample_cutoff": {
            "train": 16384,
            "test": 16384,
        },
    },
    "template": {
        "enable_prot_template": True,
        "template_dropout_rate": 0.0,
        "prot_template_mmcif_dir": os.path.join(PROTENIX_ROOT_DIR, "mmcif"),
        "prot_template_cache_dir": "",
        "prot_template_raw_paths": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "mmcif_msa_template")]
        ),
        "prot_seq_or_filename_to_templatedir_jsons": ListValue(
            [os.path.join(PROTENIX_ROOT_DIR, "common/seq_to_pdb_index.json")]
        ),
        "prot_indexing_methods": ListValue(["sequence"]),
        "release_dates_path": os.path.join(
            PROTENIX_ROOT_DIR, "common/release_date_cache.json"
        ),
        "obsolete_pdbs_path": os.path.join(
            PROTENIX_ROOT_DIR, "common/obsolete_to_successor.json"
        ),
        "kalign_binary_path": "/usr/bin/kalign",  # apt-get install kalign
    },
    "ccd_components_file": _resolve_ccd_file(
        "common/components.v20240608.cif", "common/components.cif"
    ),
    "ccd_components_rdkit_mol_file": _resolve_ccd_file(
        "common/components.v20240608.cif.rdkit_mol.pkl",
        "common/components.cif.rdkit_mol.pkl",
    ),
    "obsolete_release_data_csv": os.path.join(
        PROTENIX_ROOT_DIR, "common/obsolete_release_date.csv"
    ),
    "pdb_cluster_file": os.path.join(
        PROTENIX_ROOT_DIR, "common/clusters-by-entity-40.txt"
    ),
}
