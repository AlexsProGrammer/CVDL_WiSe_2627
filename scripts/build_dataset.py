# Build Dataset Script
# Combines unified datasets using hierarchy.csv into balanced main (train/val) and mini datasets

# Diagram:
#   1. Load Pool - read hierarchy.csv and combine all unified dataset folders
#   2. Deduplicate - hash 16x16 grayscale thumbnails so priority/resolution winners survive
#   3. Quota Sample - fill target counts per breed (0..19) and REJECT (-1) respecting max_share
#   4. Stratified Split - split into train/ and val/ keeping identical class proportions
#   5. Export - write numbered RGB JPEGs + labels.csv (same format as val_official) + mini subset

import math
import shutil
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from inference import CLASSES, REJECT
from scripts.utils import get_image_stats, label_name, load_hierarchy_pool, save_rgb_jpeg

OUT_DIR = Path("data/output")
TARGET_PER_BREED = 550
TARGET_REJECTS = 3 * TARGET_PER_BREED  # 3x per-breed quota because -1 covers many visual concepts
VAL_RATIO = 0.09                       # 91%/9% split (~500 train, ~50 val per breed)
SEED = 37
PARALLEL_WORKERS = 8
MIN_IMAGE_SIZE = 224


# --- CLI Flags ---

# --data-dir (required): root unified folder containing hierarchy.csv and dataset subfolders
# --out-dir (optional): output folder for the dataset, will have subfolder main/mini with (train/, val/, metadata.csv)
# --hqf (optional): prefer higher-resolution images over dataset priority
# --filter-small (optional): drop images where both width and height are below --min-size

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset Builder")

    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder with hierarchy.csv")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--hqf", action="store_true", help="Prefer highest resolution images first")
    parser.add_argument("--filter-small", action="store_true", help="Drop images with both sides < --min-size")

    return parser.parse_args()


# --- Step 2: Deduplicate & Filter ---

def deduplicate_pool(
    pool_df: pd.DataFrame,
    workers: int,
    highest_quality_first: bool,
    filter_small: bool,
    min_size: int,
) -> pd.DataFrame:
    paths = pool_df["src_path"].tolist()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        stats = list(tqdm(ex.map(get_image_stats, paths), total=len(paths), desc="Hashing"))

    df = pd.concat([pool_df.reset_index(drop=True), pd.DataFrame(stats)], axis=1)
    df = df[df["ok"]].copy()  # Drop corrupt/unreadable images

    if filter_small:
        before = len(df)
        df = df[(df["width"] >= min_size) | (df["height"] >= min_size)]
        print(f"Filtered out {before - len(df):,} images smaller than {min_size}px")

    # Sort BEFORE drop_duplicates(keep="first") so the preferred copy always survives
    if highest_quality_first:
        df = df.sort_values(by=["area", "priority", "source", "src_path"], ascending=[False, True, True, True])
    else:
        df = df.sort_values(by=["priority", "source", "src_path"])

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["img_hash"], keep="first").reset_index(drop=True)
    print(f"Deduplication removed {before_dedup - len(df):,} duplicate images ({len(df):,} unique left)")
    return df


# --- Step 3: Hierarchical Quota Sampling ---

def sample_quotas(
    clean_df: pd.DataFrame,
    per_breed: int,
    rejects: int,
    seed: int,
    highest_quality_first: bool,
) -> pd.DataFrame:
    selected_chunks = []

    for class_id in [REJECT] + list(range(len(CLASSES))):
        quota = rejects if class_id == REJECT else per_breed
        pool = clean_df[clean_df["label"] == class_id]

        # Shuffle first so ties within the same priority tier are picked randomly
        pool = pool.sample(frac=1.0, random_state=seed + int(class_id) + 1)

        # Stable sort (mergesort) keeps the random order inside equal priority/area groups
        if highest_quality_first:
            pool = pool.sort_values(by=["area", "priority"], ascending=[False, True], kind="mergesort")
        else:
            pool = pool.sort_values(by=["priority", "source"], ascending=[True, True], kind="mergesort")

        # Fill up to quota while respecting each source's max_share cap (keeps -1 diverse across sources)
        chosen_idx = []
        source_counts: dict[str, int] = {}
        for row in pool.itertuples():
            if len(chosen_idx) >= quota:
                break
            cap = math.ceil(quota * float(row.max_share))
            if source_counts.get(row.source, 0) < cap:
                chosen_idx.append(row.Index)
                source_counts[row.source] = source_counts.get(row.source, 0) + 1

        if chosen_idx:
            selected_chunks.append(pool.loc[chosen_idx])
        if len(chosen_idx) < quota:
            print(f"[!] Warning: {label_name(class_id)} short by {quota - len(chosen_idx)} images")

    return pd.concat(selected_chunks, ignore_index=True)


# --- Step 4: Stratified Train / Val Split ---

def split_and_number(selected_df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # stratify=label ensures every single class (-1..19) gets the exact same train/val ratio
    train_df, val_df = train_test_split(
        selected_df,
        test_size=val_ratio,
        stratify=selected_df["label"],
        random_state=seed,
    )

    # Shuffle so filenames are not grouped by class
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train_df["filename"] = [f"{i:05d}.jpg" for i in range(1, len(train_df) + 1)]
    train_df["split"] = "train"

    val_df = val_df.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    val_df["filename"] = [f"{i:05d}.jpg" for i in range(1, len(val_df) + 1)]
    val_df["split"] = "val"

    full_df = pd.concat([train_df, val_df], ignore_index=True)
    return full_df, train_df, val_df


# --- Step 5: Export Main & Mini Datasets ---

def export_split(split_df: pd.DataFrame, split_dir: Path, workers: int, desc: str) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(row.src_path, split_dir / row.filename) for row in split_df.itertuples(index=False)]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(tqdm(ex.map(lambda t: save_rgb_jpeg(t[0], t[1]), tasks), total=len(tasks), desc=desc))

    # Write labels.csv directly inside train/ or val/ to match val_official format
    split_df[["filename", "label"]].to_csv(split_dir / "labels.csv", index=False)


def export_mini_split(split_df: pd.DataFrame, src_dir: Path, dst_dir: Path, n_per_class: int, seed: int) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    sampled = pd.concat(
        [g.sample(n=min(len(g), n_per_class), random_state=seed) for _, g in split_df.groupby("label")]
    )
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    records = []
    for idx, row in enumerate(sampled.itertuples(index=False), start=1):
        new_name = f"{idx:05d}.jpg"
        shutil.copy2(src_dir / row.filename, dst_dir / new_name)
        records.append({"filename": new_name, "label": int(row.label)})

    pd.DataFrame(records).to_csv(dst_dir / "labels.csv", index=False)


# --- Main ---

def run_builder(
    data_dir: Path,
    out_dir: Path,
    per_breed: int,
    rejects: int,
    val_ratio: float,
    seed: int,
    workers: int,
    highest_quality_first: bool,
    filter_small: bool,
    min_size: int,
) -> None:
    # 1. Load all unified datasets listed in hierarchy.csv
    pool_df = load_hierarchy_pool(data_dir)

    # 2. Deduplicate using 16x16 grayscale pixel hashes
    clean_df = deduplicate_pool(pool_df, workers, highest_quality_first, filter_small, min_size)

    # 3. Sample balanced quotas per class
    selected_df = sample_quotas(clean_df, per_breed, rejects, seed, highest_quality_first)

    # 4. Stratified split into train and val
    full_df, train_df, val_df = split_and_number(selected_df, val_ratio, seed)

    # 5. Export main dataset + metadata.csv + small debug subset
    main_out_dir = out_dir / "main"
    export_split(train_df, main_out_dir / "train", workers, desc="Exporting train")
    export_split(val_df, main_out_dir / "val", workers, desc="Exporting val  ")
    full_df[["split", "filename", "label", "source", "priority", "img_hash"]].to_csv(
        main_out_dir / "metadata.csv", index=False
    )

    mini_out_dir = out_dir / "mini"
    export_mini_split(train_df, main_out_dir / "train", mini_out_dir / "train", n_per_class=10, seed=seed)
    export_mini_split(val_df, main_out_dir / "val", mini_out_dir / "val", n_per_class=3, seed=seed)
    print(f"Done! Main dataset -> {main_out_dir} | Mini dataset -> {mini_out_dir}")


def main() -> None:
    args = parse_args()
    run_builder(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        per_breed=TARGET_PER_BREED,
        rejects=TARGET_REJECTS,
        val_ratio=VAL_RATIO,
        seed=SEED,
        workers=PARALLEL_WORKERS,
        highest_quality_first=args.hqf,
        filter_small=args.filter_small,
        min_size=MIN_IMAGE_SIZE,
    )


if __name__ == "__main__":
    main()