#!/usr/bin/env python3
"""Audit any sliding-window CSV or Parquet dataset for train/test overlap leakage.

Compares standard random StratifiedKFold against GroupKFold(group_col) using
HistGradientBoostingClassifier to quantify metric inflation caused by overlapping
sliding windows landing in both train and validation folds.

Examples:
    python scripts/check_window_leakage.py --demo
    python scripts/check_window_leakage.py --input data.parquet --target has_sensor_fault --group-col episode_id
    python scripts/check_window_leakage.py --input telemetry.csv --target fault --group-col session_id --folds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

HF_DEMO_URL = (
    "https://huggingface.co/datasets/651shadow/autobus-12v-sensor-fault-sample/"
    "resolve/main/autobus_12v_sample_1000.parquet"
)

AUTOBUS_SECONDARY_FEATURES: List[str] = [
    "v_bus_mean_v",
    "v_bus_std_v",
    "shunt_current_mean_ma",
    "shunt_current_std_ma",
    "branch1_current_mean_a",
    "branch1_current_std_a",
    "branch1_current_rms_a",
    "branch1_current_mad_a",
    "branch1_outlier_frac",
    "branch1_crest_factor",
    "branch2_current_mean_a",
    "branch2_current_std_a",
    "branch_current_ratio",
    "temp_mean_c",
    "temp_slope_c_per_s",
    "didt_peak_a_per_s",
    "didt_std_a_per_s",
    "load_impedance_median_ohm",
    "v_sag_depth_v",
    "v_ripple_span_v",
]

AUTOBUS_META_AND_DIRECT_COLS = {
    "window_id",
    "episode_id",
    "step_in_episode",
    "split",
    "is_deoverlapped_anchor",
    "is_packet_dropout",
    "is_i2c_ov_spike",
    "is_i2c_uv_zero",
    "is_adc_clipped",
    "is_temp_spike",
    "has_sensor_fault",
}

DEFAULT_IGNORED_NAMES = {
    "id",
    "row_id",
    "window_id",
    "step",
    "step_in_episode",
    "timestamp",
    "time",
    "split",
    "fold",
}


def resolve_demo_source() -> str:
    """Locate local AutoBus-12V 1k sample Parquet if present, else return Hugging Face URL."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "sample" / "autobus_12v_sample_1000.parquet",
        script_dir.parent / "dist" / "sample" / "autobus_12v_sample_1000.parquet",
        Path.cwd() / "sample" / "autobus_12v_sample_1000.parquet",
        Path.cwd() / "dist" / "sample" / "autobus_12v_sample_1000.parquet",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return HF_DEMO_URL


def load_table(source: str) -> pd.DataFrame:
    """Load a CSV or Parquet file from a local path or HTTP(S)/HF URL."""
    lower = source.lower().split("?")[0]
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        return pd.read_parquet(source)
    if lower.endswith(".csv") or lower.endswith(".tsv"):
        sep = "\t" if lower.endswith(".tsv") else ","
        return pd.read_csv(source, sep=sep)
    # Fallback: try parquet then csv
    try:
        return pd.read_parquet(source)
    except Exception:
        return pd.read_csv(source)


def select_features(
    df: pd.DataFrame,
    target_col: str,
    group_col: str,
    explicit_features: Optional[Sequence[str]],
    exclude_cols: Sequence[str],
    use_all_numeric: bool,
) -> Tuple[List[str], str]:
    """Resolve numeric feature columns cleanly while preventing label/ID leakage."""
    if explicit_features:
        missing = [c for c in explicit_features if c not in df.columns]
        if missing:
            raise ValueError(f"Requested feature columns not found: {missing}")
        return list(explicit_features), "user-specified"

    # If this is AutoBus-12V schema and user didn't force all numeric columns,
    # mirror the canonical benchmark (20 secondary features, excluding direct register clamps).
    if (
        not use_all_numeric
        and target_col == "has_sensor_fault"
        and all(c in df.columns for c in AUTOBUS_SECONDARY_FEATURES)
    ):
        feats = [c for c in AUTOBUS_SECONDARY_FEATURES if c not in set(exclude_cols)]
        return feats, "AutoBus-12V secondary telemetry (direct clamps excluded)"

    excluded = {target_col, group_col, *exclude_cols}
    if not use_all_numeric:
        excluded |= DEFAULT_IGNORED_NAMES
        if target_col == "has_sensor_fault":
            excluded |= AUTOBUS_META_AND_DIRECT_COLS

    numeric_cols = [
        c
        for c in df.select_dtypes(include=["number", "bool"]).columns
        if c not in excluded
    ]
    if not numeric_cols:
        raise ValueError(
            "No usable numeric feature columns found after exclusions. "
            "Pass --features col1,col2,... explicitly."
        )
    return numeric_cols, f"auto-detected numeric ({len(numeric_cols)} cols)"


def eval_cv(
    X: pd.DataFrame,
    y: pd.Series,
    splitter,
    groups: Optional[pd.Series] = None,
    seed: int = 42,
) -> Tuple[float, float, List[float], List[float]]:
    """Run CV with HistGradientBoostingClassifier and return mean F1, mean ROC-AUC, and per-fold lists."""
    n_classes = int(y.nunique())
    f1_avg = "binary" if n_classes == 2 else "macro"
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)

    f1s: List[float] = []
    aucs: List[float] = []

    for tr_idx, va_idx in splits:
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=120,
            random_state=seed,
        )
        clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        probs = clf.predict_proba(X.iloc[va_idx])
        preds = clf.predict(X.iloc[va_idx])

        f1s.append(float(f1_score(y.iloc[va_idx], preds, average=f1_avg, zero_division=0)))

        y_va = y.iloc[va_idx]
        if y_va.nunique() >= 2:
            if n_classes == 2:
                aucs.append(float(roc_auc_score(y_va, probs[:, 1])))
            else:
                aucs.append(float(roc_auc_score(y_va, probs, multi_class="ovr", average="macro")))

    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    mean_auc = float(np.mean(aucs)) if aucs else float("nan")
    return mean_f1, mean_auc, f1s, aucs


def classify_leakage(delta_f1_pts: float) -> str:
    """Categorize severity of sliding-window overlap leakage in F1 percentage points."""
    if delta_f1_pts >= 5.0:
        return "CRITICAL LEAKAGE (>= +5.0 F1 pts)"
    if delta_f1_pts >= 2.0:
        return "MODERATE LEAKAGE (+2.0 to +5.0 F1 pts)"
    if delta_f1_pts >= 0.5:
        return "MILD LEAKAGE (+0.5 to +2.0 F1 pts)"
    return "LOW / NO LEAKAGE (< +0.5 F1 pts)"


def audit_dataframe(
    df: pd.DataFrame,
    source_label: str,
    target_col: str,
    group_col: str,
    explicit_features: Optional[Sequence[str]],
    exclude_cols: Sequence[str],
    use_all_numeric: bool,
    n_folds: int,
    seed: int,
) -> dict:
    """Validate columns and run StratifiedKFold vs GroupKFold leakage audit."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset.")

    clean_df = df.dropna(subset=[target_col, group_col]).copy()
    if clean_df.empty:
        raise ValueError("Dataset is empty after dropping rows with missing target/group.")

    y_raw = clean_df[target_col]
    if y_raw.dtype == bool:
        y = y_raw.astype(int)
    elif pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int)
    else:
        y = pd.Series(pd.factorize(y_raw)[0], index=clean_df.index)

    if y.nunique() < 2:
        raise ValueError(f"Target column '{target_col}' needs at least 2 classes.")

    groups = clean_df[group_col].astype(str)
    n_groups = int(groups.nunique())
    min_class_count = int(y.value_counts().min())
    effective_folds = min(n_folds, n_groups, min_class_count)
    if effective_folds < 2:
        raise ValueError(
            f"Cannot run CV: unique groups={n_groups}, min class count={min_class_count}."
        )

    feature_cols, feature_mode = select_features(
        clean_df,
        target_col=target_col,
        group_col=group_col,
        explicit_features=explicit_features,
        exclude_cols=exclude_cols,
        use_all_numeric=use_all_numeric,
    )
    X = clean_df[feature_cols].astype(float)

    gkf = GroupKFold(n_splits=effective_folds)
    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)

    gkf_f1, gkf_auc, _, _ = eval_cv(X, y, gkf, groups=groups, seed=seed)
    skf_f1, skf_auc, _, _ = eval_cv(X, y, skf, groups=None, seed=seed)

    delta_f1 = skf_f1 - gkf_f1
    delta_f1_pts = delta_f1 * 100.0
    delta_auc = skf_auc - gkf_auc if not (np.isnan(skf_auc) or np.isnan(gkf_auc)) else float("nan")
    delta_auc_pts = delta_auc * 100.0 if not np.isnan(delta_auc) else float("nan")

    return {
        "source": source_label,
        "rows": int(len(clean_df)),
        "columns": int(len(df.columns)),
        "unique_groups": n_groups,
        "avg_windows_per_group": round(len(clean_df) / n_groups, 2),
        "target_col": target_col,
        "group_col": group_col,
        "positive_rate": round(float((y == 1).mean()) if y.nunique() == 2 else float("nan"), 4),
        "folds": effective_folds,
        "feature_count": len(feature_cols),
        "feature_mode": feature_mode,
        "group_kfold": {
            "f1": round(gkf_f1, 4),
            "roc_auc": round(gkf_auc, 4) if not np.isnan(gkf_auc) else None,
        },
        "stratified_kfold": {
            "f1": round(skf_f1, 4),
            "roc_auc": round(skf_auc, 4) if not np.isnan(skf_auc) else None,
        },
        "leakage_delta": {
            "f1_diff": round(delta_f1, 4),
            "f1_pts": round(delta_f1_pts, 2),
            "roc_auc_pts": round(delta_auc_pts, 2) if not np.isnan(delta_auc_pts) else None,
        },
        "verdict": classify_leakage(delta_f1_pts),
    }


def print_report(result: dict) -> None:
    """Print a clean CLI leakage audit table."""
    gkf = result["group_kfold"]
    skf = result["stratified_kfold"]
    dlt = result["leakage_delta"]

    gkf_auc = f"{gkf['roc_auc']:.4f}" if gkf["roc_auc"] is not None else "n/a"
    skf_auc = f"{skf['roc_auc']:.4f}" if skf["roc_auc"] is not None else "n/a"
    dlt_auc = f"{dlt['roc_auc_pts']:+.2f} pts" if dlt["roc_auc_pts"] is not None else "n/a"

    line = "=" * 74
    dash = "-" * 74
    print(line)
    print("AutoBus Data | Sliding-Window Overlap Leakage Audit")
    print(line)
    print(f"Source        : {result['source']}")
    print(
        f"Dataset Shape : {result['rows']:,} rows x {result['columns']} cols | "
        f"{result['unique_groups']:,} groups ({result['avg_windows_per_group']:.2f} windows/group)"
    )
    print(f"Target / Group: {result['target_col']} / {result['group_col']} | Folds: {result['folds']}")
    print(f"Features Used : {result['feature_mode']} ({result['feature_count']} cols)")
    print(dash)
    print(f"{'CV Strategy':<38} | {'F1 Score':>10} | {'ROC-AUC':>10} | {'Status'}")
    print(dash)
    print(
        f"{'GroupKFold(' + result['group_col'] + ')':<38} | "
        f"{gkf['f1']:>10.4f} | {gkf_auc:>10} | Leakage-Free"
    )
    print(
        f"{'StratifiedKFold (random shuffle)':<38} | "
        f"{skf['f1']:>10.4f} | {skf_auc:>10} | Overlap Risk"
    )
    print(dash)
    print(
        f"Measured Leakage Inflation : {dlt['f1_pts']:+.2f} F1 pts "
        f"({dlt['f1_diff']:+.4f}) | ROC-AUC {dlt_auc}"
    )
    print(f"Leakage Verdict            : {result['verdict']}")
    print(line)
    if dlt["f1_pts"] >= 2.0:
        print(
            "Recommendation: Partition train/val/test strictly by "
            f"'{result['group_col']}' (never random StratifiedKFold)."
        )
    else:
        print(
            "Recommendation: Keep group-aware splitting enabled to guarantee zero "
            "window-overlap leakage in production CI."
        )
    print(dash)
    print("Benchmark : AutoBus-12V (DOI: https://doi.org/10.5281/zenodo.24971218)")
    print("Full 144k : 18,858 train/val/test episodes -> https://651shadow.gumroad.com/l/autobus-12v?utm_source=leakage_cli")
    print("Portal    : https://651shadow.github.io/autobus-12v-benchmark/")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit a sliding-window CSV or Parquet dataset for train/test overlap leakage."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path or URL to CSV/Parquet file.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on the free 1,000-row AutoBus-12V evaluation sample (local or Hugging Face).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="has_sensor_fault",
        help="Binary or multiclass target column (default: has_sensor_fault).",
    )
    parser.add_argument(
        "--group-col",
        type=str,
        default="episode_id",
        help="Trajectory/session/episode ID column used to prevent overlap (default: episode_id).",
    )
    parser.add_argument(
        "--features",
        type=str,
        default=None,
        help="Optional comma-separated list of numeric feature columns.",
    )
    parser.add_argument(
        "--exclude-cols",
        type=str,
        default="",
        help="Optional comma-separated list of columns to exclude.",
    )
    parser.add_argument(
        "--all-numeric",
        action="store_true",
        help="Use all numeric columns (excluding target/group/IDs) instead of AutoBus secondary preset.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of CV folds (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for StratifiedKFold and HistGradientBoostingClassifier (default: 42).",
    )
    parser.add_argument(
        "--fail-above-pts",
        type=float,
        default=None,
        help="Optional CI gate: exit with code 2 if F1 leakage exceeds this threshold (in F1 pts).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output audit summary as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.demo and not args.input:
        print("Error: specify --input <file.parquet|file.csv> or --demo", file=sys.stderr)
        return 1

    source = resolve_demo_source() if args.demo else args.input
    df = load_table(source)

    explicit_features = (
        [c.strip() for c in args.features.split(",") if c.strip()]
        if args.features
        else None
    )
    exclude_cols = [c.strip() for c in args.exclude_cols.split(",") if c.strip()]

    result = audit_dataframe(
        df=df,
        source_label=source,
        target_col=args.target,
        group_col=args.group_col,
        explicit_features=explicit_features,
        exclude_cols=exclude_cols,
        use_all_numeric=args.all_numeric,
        n_folds=args.folds,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_report(result)

    if args.fail_above_pts is not None and result["leakage_delta"]["f1_pts"] > args.fail_above_pts:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
