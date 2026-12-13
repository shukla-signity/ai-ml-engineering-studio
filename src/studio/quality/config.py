"""Every threshold the quality report uses, in one place.

A report embeds the thresholds it was produced with, so each verdict can be
checked against the numbers that caused it. Change a value here and new reports
change; stored ones keep what they were judged by.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    # --- sampling: only the leakage screen (model fits) samples; everything else uses every row ---
    leakage_rows: int = 20_000
    seed: int = 42

    # --- row count (rows that have a target value, when a target is given) ---
    min_rows_fail: int = 20  # same floor the trainer enforces (ml.train.MIN_ROWS)
    min_rows_warn: int = 200

    # --- exact duplicate rows, % of rows that repeat an earlier row ---
    duplicate_warn_pct: float = 1.0
    duplicate_fail_pct: float = 50.0

    # --- missing values, % of a column ---
    missing_warn_pct: float = 20.0
    missing_exclude_pct: float = 95.0  # such a column carries almost nothing: not used

    # --- outliers: values outside Q1 - k*IQR .. Q3 + k*IQR ---
    iqr_k: float = 1.5
    outlier_warn_pct: float = 5.0

    # --- types ---
    numeric_text_share: float = 0.9  # >= this share of a text column parses as numbers
    date_text_share: float = 0.9  # >= this share of a text column looks like dates
    mixed_date_share: float = 0.1  # two date layouts each at least this share = "mixed"

    # --- identifiers ---
    id_unique_ratio: float = 0.9  # text column whose values are almost all different
    id_min_rows: int = 20

    # --- target ---
    target_missing_warn_pct: float = 5.0
    target_missing_fail_pct: float = 50.0
    class_ratio_warn: float = 0.1  # smallest class / largest class
    class_ratio_fail: float = 0.01
    max_classes_warn: int = 50
    continuous_target_unique: int = 20  # a float target with more distinct values than this

    # --- leakage: how well ONE feature alone predicts the target, 0 = chance, 1 = perfect ---
    leakage_warn: float = 0.90
    leakage_exclude: float = 0.98
    leakage_name_hint_min: float = 0.5
    leakage_min_rows: int = 50
    leakage_folds: int = 3
    leakage_max_features: int = 300
    leakage_max_classes: int = 100

    # --- representativeness ---
    segment_min_rows: int = 30
    segment_max_cardinality: int = 50
    segment_warn_pct: float = 5.0  # share of rows that sit in segments smaller than the above
    psi_recent_share: float = 0.2
    psi_min_recent_rows: int = 30
    psi_bins: int = 10
    psi_warn: float = 0.25  # the conventional "significant shift" level

    # --- date coverage ---
    gap_factor: float = 5.0  # a gap this many times the typical step counts as a hole


DEFAULT_THRESHOLDS = Thresholds()
