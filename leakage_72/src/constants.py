"""Frozen constants for the leakage-aware 72-run suite.

Only identifiers and contracts live here.  The optimizer update budget deliberately
does not: it has one pending source in ``configs/common.yaml`` until the development
learning curves are reviewed.
"""

from __future__ import annotations

from pathlib import Path

from .run_identity import CORRECTED_INPUTS, FOLDS, LEAKAGE_CONDITIONS, SEEDS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEAKAGE_ROOT = PROJECT_ROOT / "leakage_72"
UPSTREAM_ROOT = Path("/ssd1/choi/nia_paper")
UPSTREAM_BINDING = PROJECT_ROOT / "protocol" / "upstream_binding.json"
FROZEN_ASSET_SPEC = LEAKAGE_ROOT / "frozen_assets.json"

SEED_TO_POOL_REPLICATE = {17: 0, 29: 1, 41: 2}
POOL_REPLICATES = (0, 1, 2)
MODEL_SEED_SCHEDULE = ((0, 17), (1, 29), (2, 41))

# The P1T value and five-input reshuffle derivation are frozen by
# configs/p1t_matched_pool_v2_a2.yaml.  The corrected suite uses the same sampler
# mechanics under a separate, explicit namespace; it must never silently inherit the
# leakage contract id.
A2_P1T_SAMPLER_CONTRACT_ID = "nia_spatter_p1t_matched_pool_v2_a2"
CORRECTED_SAMPLER_CONTRACT_ID = "nia_spatter_p2_paired_v1"

META5_FIELDS = (
    "work_method",
    "work_location",
    "material_type",
    "material_max_thickness",
    "material_min_thickness",
)
META5_CANONICAL_COLUMNS = tuple(
    f"canonical__work_process.{field}" for field in META5_FIELDS
)
META5_CATEGORICAL_FIELDS = META5_FIELDS[:3]
META5_CONTINUOUS_FIELDS = META5_FIELDS[3:]

# This denylist is intentionally broader than the five source column names.  It is
# used as a defence-in-depth assertion after the strict allowlist projection.
PROHIBITED_METADATA_NAMES = frozenset(
    {
        "work_id",
        "filename",
        "file_name",
        "path",
        "datetime",
        "timestamp",
        "weld_progress",
        "label",
        "label_derived",
        "pm2_5",
        "input_current",
        "design_cell_id",
        "design_cell_signature",
    }
)

MASK_CLASSES = (0, 1, 2, 255)
IGNORE_INDEX = 255
TARGET_HEIGHT = 480
TARGET_WIDTH = 640

EXPECTED_PUBLIC_PAIRS = 68_844
EXPECTED_DEVELOPMENT_WORK_GROUPS = 12
EXPECTED_CONFIRMATORY_WORK_GROUPS = 48
EXPECTED_DEVELOPMENT_MONITOR_FRAMES = 12_863
EXPECTED_CORRECTED_PAIRED_FRAMES = 55_642
EXPECTED_P1T_TEST_BY_FOLD = {0: 1_478, 1: 1_649, 2: 1_548, 3: 1_385}
EXPECTED_P1T_TRAIN_BY_FOLD = {0: 37_929, 1: 35_973, 2: 37_092, 3: 38_331}
EXPECTED_P2_TEST_BY_FOLD = {0: 13_251, 1: 15_448, 2: 14_150, 3: 12_793}
EXPECTED_P2_TRAIN_BY_FOLD = {0: 42_391, 1: 40_194, 2: 41_492, 3: 42_849}

__all__ = [
    "CORRECTED_INPUTS",
    "EXPECTED_CONFIRMATORY_WORK_GROUPS",
    "EXPECTED_CORRECTED_PAIRED_FRAMES",
    "EXPECTED_DEVELOPMENT_MONITOR_FRAMES",
    "EXPECTED_DEVELOPMENT_WORK_GROUPS",
    "EXPECTED_P1T_TEST_BY_FOLD",
    "EXPECTED_P1T_TRAIN_BY_FOLD",
    "EXPECTED_P2_TEST_BY_FOLD",
    "EXPECTED_P2_TRAIN_BY_FOLD",
    "EXPECTED_PUBLIC_PAIRS",
    "FOLDS",
    "FROZEN_ASSET_SPEC",
    "IGNORE_INDEX",
    "LEAKAGE_CONDITIONS",
    "LEAKAGE_ROOT",
    "A2_P1T_SAMPLER_CONTRACT_ID",
    "CORRECTED_SAMPLER_CONTRACT_ID",
    "MASK_CLASSES",
    "META5_CANONICAL_COLUMNS",
    "META5_CATEGORICAL_FIELDS",
    "META5_CONTINUOUS_FIELDS",
    "META5_FIELDS",
    "MODEL_SEED_SCHEDULE",
    "POOL_REPLICATES",
    "PROJECT_ROOT",
    "PROHIBITED_METADATA_NAMES",
    "SEEDS",
    "SEED_TO_POOL_REPLICATE",
    "TARGET_HEIGHT",
    "TARGET_WIDTH",
    "UPSTREAM_BINDING",
    "UPSTREAM_ROOT",
]
