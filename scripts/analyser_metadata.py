# Analyser Metadata Script
# Summarizes metadata.csv (produced by build_dataset.py) to show how many images came from each source

# Diagram:
#   1. Load metadata.csv - read split, label, source, and priority columns
#   2. Source Summary - print totals, percentage share, train/val split, and breed/reject counts per source
#   3. Per-Class Breakdown (optional) - print a pivot table showing each breed across every source folder

import argparse
from pathlib import Path

import pandas as pd

from inference import CLASSES, REJECT


# --- CLI Flags ---

# --metadata-csv (optional): path to metadata.csv (default: data/output/main/metadata.csv)
# --by-class (optional): also print a full breed-by-source count table

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset Metadata & Source Composition Auditor")

    parser.add_argument("--metadata-csv", type=Path, default=Path("data/output/main/metadata.csv"))
    parser.add_argument("--by-class", action="store_true", help="Print per-class counts for each source")

    args = parser.parse_args()
    if not args.metadata_csv.exists():
        parser.error(f"metadata.csv not found: {args.metadata_csv}")

    return args


# --- Analysis ---

def analyze_metadata(metadata_csv: Path, by_class: bool) -> None:
    df = pd.read_csv(metadata_csv)
    if df.empty:
        print(f"[!] metadata.csv is empty: {metadata_csv}")
        return

    df["label"] = df["label"].astype(int)
    total = len(df)
    train_n = int((df["split"] == "train").sum())
    val_n = int((df["split"] == "val").sum())

    print(f"\n{'='*80}")
    print(f"METADATA SUMMARY | {metadata_csv} | Total: {total:,} (Train: {train_n:,} | Val: {val_n:,})")
    print(f"{'='*80}")

    # 1. Per-source breakdown sorted by hierarchy priority
    header = f"{'Prio':<5} {'Source Folder':<24} {'Total':>7} {'Share':>7} {'Train':>7} {'Val':>7} {'Breeds':>7} {'Reject':>7}"
    print(f"\n{header}")
    print("-" * len(header))

    for (prio, src), grp in df.groupby(["priority", "source"], sort=True):
        cnt = len(grp)
        share = (cnt / total) * 100.0
        t_cnt = int((grp["split"] == "train").sum())
        v_cnt = int((grp["split"] == "val").sum())
        breeds = int((grp["label"] != REJECT).sum())
        rejects = int((grp["label"] == REJECT).sum())
        print(f"{int(prio):<5} {src:<24} {cnt:>7,} {share:>6.1f}% {t_cnt:>7,} {v_cnt:>7,} {breeds:>7,} {rejects:>7,}")

    print("-" * len(header))
    print(
        f"{'':<5} {'TOTAL':<24} {total:>7,} {100.0:>6.1f}% {train_n:>7,} {val_n:>7,} "
        f"{int((df['label'] != REJECT).sum()):>7,} {int((df['label'] == REJECT).sum()):>7,}"
    )

    # 2. Optional breed-by-source cross-tabulation (useful for report tables)
    if by_class:
        print("\n--- Per-Class Composition by Source ---")
        sources = df.sort_values("priority")["source"].unique().tolist()
        pivot = pd.crosstab(df["label"], df["source"]).reindex(
            index=[REJECT] + list(range(len(CLASSES))),
            columns=sources,
            fill_value=0,
        )
        pivot["Total"] = pivot.sum(axis=1)
        pivot.index = ["REJECT(-1)"] + [f"[{i:02d}] {name}" for i, name in enumerate(CLASSES)]
        print(pivot.to_string())

    print(f"\n{'='*80}\n")


# --- Main ---

def main() -> None:
    args = parse_args()
    analyze_metadata(metadata_csv=args.metadata_csv, by_class=args.by_class)


if __name__ == "__main__":
    main()