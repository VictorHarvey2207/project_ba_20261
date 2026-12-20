"""
Deterministic chronological + random split manifest generator for the Ames Housing project.

Contract compliance (docs/DATA_MODEL_CONTRACT.md §5):
1. Reserve latest ~15% labelled records by chronological (YrSold, MoSold) as `replay`,
   selecting the complete-month boundary closest to 15% (no split inside a month).
2. Split remaining development records (~85%) into disjoint 70% `train`, 15% `calibration`,
   and 15% `test` using seed=42 (sorted by Id before shuffling for strict determinism).
3. Does NOT inspect SalePrice during splitting.
4. Outputs:
   - data/processed/split_manifest.csv (Id, YrSold, MoSold, partition, split_version)
   - data/processed/split_metadata.json (exact counts, cutoff month, SHA-256 hashes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

SPLIT_VERSION = "1.0.0"
DEFAULT_SEED = 42
REPLAY_TARGET_SHARE = 0.15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_replay_cutoff_ym(df: pd.DataFrame, target_share: float = REPLAY_TARGET_SHARE) -> int:
    """Choose the complete-month YYYYMM cutoff whose cumulative latest share is closest to target_share."""
    ym_series = df["YrSold"].astype(int) * 100 + df["MoSold"].astype(int)
    counts = ym_series.value_counts().sort_index(ascending=False)
    cum_share = counts.cumsum() / len(df)
    best_ym = int((cum_share - target_share).abs().idxmin())
    return best_ym


def create_split_manifest(
    merged_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    replay_target_share: float = REPLAY_TARGET_SHARE,
    split_version: str = SPLIT_VERSION,
) -> Tuple[pd.DataFrame, dict]:
    """Create disjoint, exhaustive split manifest without reading SalePrice."""
    work = merged_df[["Id", "YrSold", "MoSold"]].copy()
    work["Id"] = work["Id"].astype(int)
    work["YrSold"] = work["YrSold"].astype(int)
    work["MoSold"] = work["MoSold"].astype(int)
    work = work.sort_values("Id").reset_index(drop=True)

    assert work["Id"].is_unique, "Duplicate Id found in input data."

    work["_ym"] = work["YrSold"] * 100 + work["MoSold"]
    cutoff_ym = select_replay_cutoff_ym(work, target_share=replay_target_share)

    replay_mask = work["_ym"] >= cutoff_ym
    dev_indices = work.index[~replay_mask].to_numpy()

    rng = np.random.default_rng(seed)
    shuffled_dev = rng.permutation(dev_indices)

    n_dev = len(shuffled_dev)
    n_cal = int(round(n_dev * 0.15))
    n_test = int(round(n_dev * 0.15))
    n_train = n_dev - n_cal - n_test

    train_idx = shuffled_dev[:n_train]
    cal_idx = shuffled_dev[n_train : n_train + n_cal]
    test_idx = shuffled_dev[n_train + n_cal :]

    work["partition"] = ""
    work.loc[replay_mask, "partition"] = "replay"
    work.loc[train_idx, "partition"] = "train"
    work.loc[cal_idx, "partition"] = "calibration"
    work.loc[test_idx, "partition"] = "test"
    work["split_version"] = split_version

    manifest = work[["Id", "YrSold", "MoSold", "partition", "split_version"]].copy()

    # Strict contract assertions
    valid_parts = {"train", "calibration", "test", "replay"}
    assert set(manifest["partition"].unique()) == valid_parts, "Missing or invalid partition labels."
    assert len(manifest) == len(merged_df), "Manifest row count mismatch."
    assert manifest["Id"].is_unique, "Duplicate Id in split manifest."
    assert set(manifest["Id"]) == set(merged_df["Id"]), "Manifest IDs do not match merged_data IDs."

    dev_max_ym = int(work.loc[~replay_mask, "_ym"].max())
    replay_min_ym = int(work.loc[replay_mask, "_ym"].min())
    assert dev_max_ym < replay_min_ym, f"Chronological overlap: dev max {dev_max_ym} >= replay min {replay_min_ym}"

    part_counts = manifest["partition"].value_counts().to_dict()
    part_shares = {k: round(v / len(manifest), 4) for k, v in part_counts.items()}

    meta = {
        "split_version": split_version,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": len(manifest),
        "replay_cutoff_ym": cutoff_ym,
        "dev_max_ym": dev_max_ym,
        "replay_min_ym": replay_min_ym,
        "partition_counts": part_counts,
        "partition_shares": part_shares,
    }
    return manifest, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Create chronological + random split manifest.")
    parser.add_argument("--merged", type=Path, default=Path("data/processed/merged_data.csv"))
    parser.add_argument("--out-manifest", type=Path, default=Path("data/processed/split_manifest.csv"))
    parser.add_argument("--out-metadata", type=Path, default=Path("data/processed/split_metadata.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    merged_df = pd.read_csv(args.merged)
    manifest, meta = create_split_manifest(merged_df, seed=args.seed)

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out_manifest, index=False)

    meta["input_merged_csv"] = str(args.merged)
    meta["input_merged_sha256"] = sha256_file(args.merged)
    meta["output_manifest_csv"] = str(args.out_manifest)
    meta["output_manifest_sha256"] = sha256_file(args.out_manifest)

    args.out_metadata.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Created split_manifest ({len(manifest)} rows): {meta['partition_counts']} | replay >= {meta['replay_cutoff_ym']}")


if __name__ == "__main__":
    main()
