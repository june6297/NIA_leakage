"""Frozen manifest identities for the additional Core222 150-run suite.

These values describe public-corpus support only.  They were derived from the
hash-bound V2 manifests already consumed read-only by :mod:`leakage_72`; no run,
checkpoint, log, aggregate, or performance artifact contributes to this module.
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE222_ROOT = PROJECT_ROOT / "core222_extension_v2"
PRETRAINED_ASSET_SPEC = CORE222_ROOT / "pretrained_assets.json"

SEEDS = (17, 29, 41)
FOLDS = (0, 1, 2, 3)
SEED_TO_POOL_REPLICATE = {17: 0, 29: 1, 41: 2}

P1T_CONDITIONS = (
    "adjacent",
    "embargo_100ms",
    "embargo_500ms",
    "embargo_1000ms",
    "w_excluded",
)
P1T_MATCHED_EXTENSION_CONDITIONS = ("embargo_100ms", "embargo_500ms")
P1T_NATURAL_COLUMN_BY_CONDITION = {
    "adjacent": "same_w_adjacent_candidate",
    "embargo_100ms": "same_w_embargo_100ms_candidate",
    "embargo_500ms": "same_w_embargo_500ms_candidate",
    "embargo_1000ms": "same_w_embargo_1000ms_candidate",
    "w_excluded": None,
}
P1T_CANDIDATE_COLUMNS = (
    "outer_fold",
    "pair_key",
    "work_id",
    "capture_date",
    "epoch_ms",
    "allocation",
    "work_role",
    "test_support",
    "non_test_training_source",
    "same_w_adjacent_candidate",
    "same_w_embargo_100ms_candidate",
    "same_w_embargo_500ms_candidate",
    "same_w_embargo_1000ms_candidate",
    "twin_reserve_source_candidate",
    "reserve_for_test_work_id",
)
P1T_BOOLEAN_COLUMNS = (
    "test_support",
    "non_test_training_source",
    "same_w_adjacent_candidate",
    "same_w_embargo_100ms_candidate",
    "same_w_embargo_500ms_candidate",
    "same_w_embargo_1000ms_candidate",
    "twin_reserve_source_candidate",
)
EXPECTED_P1T_CANDIDATE_ROWS = 223_340
EXPECTED_P1T_CANDIDATE_ROWS_PER_FOLD = 55_835

EXPECTED_P1T_TEST = {
    0: (1_478, "de9866270ac30802018ebb468ff37348c6949a002456942dbeda88e42c159981"),
    1: (1_649, "52ca1bd518dcf3c6a357a9fa28a3a0d4c957d8c42f2579ea0442687798aa79b9"),
    2: (1_548, "22ebc6ea712592385d9c87cf14c33a8b95d17b2e3b1cd64df9fdd671524f77a1"),
    3: (1_385, "21e84a880532550a86e36c83108ffd81b5704f10b9cd4260df5a5b70ed3db363"),
}

# (frame count, canonical pair-key SHA-256, work-group count)
EXPECTED_P1T_NATURAL = {
    0: {
        "adjacent": (49_775, "f0bd3296b725d3d9f8ce64978e07d8dd2f78fb895a6d14b98a5b595b2cb31d05", 48),
        "embargo_100ms": (47_635, "ed6107849d29ecb476dd488c5f68a183e7ccf25b77007ed2dc7c94ea6b340ee2", 48),
        "embargo_500ms": (43_965, "542e2f0793e9b57b453479cc1c565ac1f4671b20d96dd97207186cef635c6896", 48),
        "embargo_1000ms": (42_034, "d86d206a1df3d82e69bda81fdcdb7ef3cfa54de360d70a1b877aab70f970b71d", 48),
        "w_excluded": (37_929, "45f4a2a0f160bfe245721dfbe2a880c66ab89e8cfb15cf731f249bffc3d74a70", 36),
    },
    1: {
        "adjacent": (49_775, "f0bd3296b725d3d9f8ce64978e07d8dd2f78fb895a6d14b98a5b595b2cb31d05", 48),
        "embargo_100ms": (47_377, "0070074805b4bf658312efe86c5f7d2367a806176c225a0f09baf7830dabce59", 48),
        "embargo_500ms": (43_126, "a567cf30548489a1f1d5dee0d54f1a73ebf7d41c745f54760b7bc975e1fb4003", 48),
        "embargo_1000ms": (40_845, "e6083433a91194609a284efc15c90485134c58c775abd0fb8e53352f19f0e017", 48),
        "w_excluded": (35_973, "41350d272e65287eaa1b7a3f7fc7a62045a65c8ec5035f9faf1655eecf74c931", 36),
    },
    2: {
        "adjacent": (49_775, "f0bd3296b725d3d9f8ce64978e07d8dd2f78fb895a6d14b98a5b595b2cb31d05", 48),
        "embargo_100ms": (47_213, "444efdbd26c9f4683c030dbff40dfc53ff049c9010cd3061718eb3903954d753", 48),
        "embargo_500ms": (43_091, "9c709bb2096ed80198deed3a64ed524ca5f61c43b445bce6933c199b1fa0b49f", 48),
        "embargo_1000ms": (41_102, "823b2b6b94314a1629564709b2d8d920acf2b4a83b244bbf2b413cc8fbeb18f4", 48),
        "w_excluded": (37_092, "9e6fc48bb51e29f8c805fad02595b1658d433b184a046bdce3aaf363a1340704", 36),
    },
    3: {
        "adjacent": (49_775, "f0bd3296b725d3d9f8ce64978e07d8dd2f78fb895a6d14b98a5b595b2cb31d05", 48),
        "embargo_100ms": (47_587, "7229651001a284f7270c17baf574a0889bccbf3715be8529f3967129a04c65b3", 48),
        "embargo_500ms": (44_066, "4e056ca838049f1289aa43b6b2066e4d3dd8f3f53ca6d25fdfa122d6911def97", 48),
        "embargo_1000ms": (42_308, "60d79032dd21ce232aee700bd5b577fec157db9f491c059059ba4a0e83efea1a", 48),
        "w_excluded": (38_331, "a443cb8265db99a4ab6496c2f762160b9a0ae34b53f20fb9e54bcebc882e3605", 36),
    },
}

# (train count, train hash, test count, test hash)
EXPECTED_P2_PAIRED = {
    0: (42_391, "dca3789e5a8279b6358a50d872de7cb662ed24f49dfcad4d2453ddbb3581c144", 13_251, "78440f59a08b4a50c1af01e955b71e0263e6c7e977dbdd5bba11986a06e4dda6"),
    1: (40_194, "5b5b4ea00064c9a18c80c17984097618e6dc707874cb08f88374b1417a344236", 15_448, "2f598d93822ec2949ecc552217737a62160af3054b60969bdef821facd8fd9af"),
    2: (41_492, "ccdc96eb677ec1a425fc4f07a8f12b002eb3ed3b40121f6cbc1216cbdfbe60fc", 14_150, "084217ae7d9207733019417e7e7d492ca24454a415414f54635ca20f9010dada"),
    3: (42_849, "7f6b33b8113031e39d2e2773942e4d80a87440c4fb77cff495660634418a836c", 12_793, "85a85b2832051429468d7d4cbbe777c3b3a8047c159c4aa1e9d0c0398c4eec6b"),
}

EXPECTED_P2S_PAIRED = {
    0: (41_577, "9a99cf86d999d13305553d0738ca51772f7129ae5154cdfb7b6a43652a694102", 14_065, "65a6712f3e12e8c2faa2ab0af1d2cf2798cd9af205d68f9b65507c020be6ccc9"),
    1: (41_331, "a792a32b9b437fa3330e3b1d1090eebcf97774fb55f856aa27a98b01ae49e746", 14_311, "6499a696612db2a11808ddf4ab27011651bbe26accd7d1d9b991045f9232c1dc"),
    2: (43_034, "dae4d11eca99c66817cc99ab6540d14877a862c8861512f1c3f85bbbd6a8b4a6", 12_608, "764d16860ac60d04a0f4768fbde012659c0f2da5afa8895ceb403090b85c6db4"),
    3: (40_984, "6ccc47431f427d9bc6790b317dd178ec726564b81ed0204bc4e4d732d48b002c", 14_658, "6d6e9234d21e2662b2315b0c91cd180fad28f09621491ee05d9464b855451c5d"),
}

EXPECTED_P0_RGB = {
    "train": (61_318, "3606c4e37ae3b2334b9ad5cd2595d1d08acffc145d61658a3dd7f3e7df88d184", 60),
    "test": (7_496, "032d59896436635a7e010aca5363cb9363d1416835cff1c6c1874df2644fad62", 60),
    "development_ts_monitor": (11_543, "f723c247555c1c2eb9a420e8a406adf6a55bdf9fec477d89599d7fcced98acfa", 12),
}

EXPECTED_RGB_REFERENCE_POSITIVE = {
    "p0": {"all": (56, 4)},
    "p1t": {0: (11, 1), 1: (11, 1), 2: (12, 0), 3: (11, 1)},
    "p2": {0: (12, 0), 1: (11, 1), 2: (12, 0), 3: (12, 0)},
    "p2s": {0: (11, 1), 1: (12, 0), 2: (12, 0), 3: (12, 0)},
}


__all__ = [name for name in globals() if name.isupper()]
