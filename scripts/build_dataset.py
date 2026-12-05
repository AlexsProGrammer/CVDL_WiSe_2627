# Build Dataset Scirpt
# Raw downloads -> dataset_v1 + dataset_mini

# Diagram:
#   1. Load & Combine all Datasets - loads the export_unified datasets from analyser_eda
#   2. Priority-Aware Deduplication Check - useses the hirachy.csv priority which datasets to use first
#   3. Hierarchical Quota Sampling - uses the hirachy.csv max_chare for the amount of what dataset to use to fill avilable TARGET_* amount
#   4. Train / Val Split - Split in Train and internal Validation set
#   5. Shuffled Export & Packaging - Exports the main and mini dataset into data/output/ folder

# ---

import shutil
import math
import hashlib
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split


# import Classes from inference.py for single source of truth
from inference import CLASSES, REJECT


# ---

TARGET_PER_BREED = 550
TARGET_REJECTS = 3 * TARGET_PER_BREED
VAL_RATIO = 0.09
SEED = 37

PARALLEL_WORKERS = 8
MIN_IMAGE_SIZE = 224


# --- CLI Flags ---

# --data-dir (required): path to images
# --out-dir (optional): path for output of the large main dataset
# --mini-dir (optional): path for the mini dataset
# --pre-breed (optional): the amount of images per breed
# --rejects (optional): the amount of images with -1
# --val-ratio (optional): the ratio between training and validation images
# --seed (optional): the seed
# --workers (optional): the amount of parallel Threads
# --highest-quality-first (optional): prefer highest resolution images first, even if priority is lower
# --filter-small (optional): filter out images where both sides are smaller than --min-size
# --min-size (optional): minimum size for at least one side when --filter-small is enabled

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset Builder")

    # Required arguments
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder of images")

    # Optional arguments
    parser.add_argument("--out-dir", type=Path, default=Path("data/output/main"))
    parser.add_argument("--mini-dir", type=Path, default=Path("data/output/mini"))
    parser.add_argument("--per-breed", type=int, default=TARGET_PER_BREED)
    parser.add_argument("--rejects", type=int, default=TARGET_REJECTS)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=PARALLEL_WORKERS)
    parser.add_argument(
        "--highest-quality-first",
        action="store_true",
        help="Prefer highest resolution images first, even if dataset priority is lower",
    )
    parser.add_argument(
        "--filter-small",
        action="store_true",
        help="Filter out images where both width and height are smaller than --min-size",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=MIN_IMAGE_SIZE,
        help="Minimum size for at least one side when --filter-small is enabled",
    )

    args = parser.parse_args()

    return args


# ---

# --- Load & Combine all Datasets ---

def load_dataset_pool(data_dir: Path) -> pd.DataFrame:
    hierarchy_path = data_dir / "hierarchy.csv"
    hierarchy_df = pd.read_csv(hierarchy_path)
    # Default max_share to 1.0 (100%) if left blank for a row
    hierarchy_df["max_share"] = hierarchy_df["max_share"].fillna(1.0)

    frames = []
    for row in hierarchy_df.itertuples(index=False):
        sub_dir = data_dir / str(row.folder_name)
        labels_path = sub_dir / "labels.csv"
        if not labels_path.exists():
            raise FileNotFoundError(f"Missing labels.csv in {sub_dir}")

        df = pd.read_csv(labels_path, dtype={"filename": str})
        df["src_path"] = df["filename"].apply(lambda f: sub_dir / f)
        df["label"] = df["label"].astype(int)
        df["priority"] = int(row.priority)
        df["source"] = str(row.folder_name)
        df["max_share"] = float(row.max_share)
        frames.append(df[["src_path", "label", "priority", "source", "max_share"]])

    return pd.concat(frames, ignore_index=True)


# ---

# --- Priority-Aware Deduplication Check (using hashes) ---


def compute_image_stats(path: Path) -> tuple[str | None, int, int, int]:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.width, img.height
            thumb = img.convert("L").resize((16, 16))
            return hashlib.md5(thumb.tobytes()).hexdigest(), w, h, w * h
    except Exception:
        return None, 0, 0, 0  # Marks corrupt or unreadable files


def deduplicate_by_priority(
    pool_df: pd.DataFrame,
    workers: int = 8,
    highest_quality_first: bool = False,
    filter_small: bool = False,
    min_size: int = MIN_IMAGE_SIZE,
) -> pd.DataFrame:
    paths = pool_df["src_path"].tolist()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        stats = list(
            tqdm(executor.map(compute_image_stats, paths), total=len(paths), desc="Hashing")
        )

    pool_df = pool_df.copy()
    pool_df["img_hash"] = [h for h, _, _, _ in stats]
    pool_df["width"] = [w for _, w, _, _ in stats]
    pool_df["height"] = [h for _, _, h, _ in stats]
    pool_df["pixel_area"] = [area for _, _, _, area in stats]
    pool_df = pool_df.dropna(subset=["img_hash"])

    if filter_small:
        before = len(pool_df)
        pool_df = pool_df[(pool_df["width"] >= min_size) | (pool_df["height"] >= min_size)]
        filtered = before - len(pool_df)
        print(f"Filtered out {filtered:,} images with both sides < {min_size}px")

    # Sort BEFORE dropping duplicates so the preferred copy always wins
    if highest_quality_first:
        pool_df = pool_df.sort_values(
            by=["pixel_area", "priority", "source", "src_path"],
            ascending=[False, True, True, True],
        )
    else:
        pool_df = pool_df.sort_values(by=["priority", "source", "src_path"])
    return pool_df.drop_duplicates(subset=["img_hash"], keep="first").reset_index(drop=True)


# ---

# --- Hierachical Quota Sampling ---

def sample_hierarchical_quotas(
    clean_df: pd.DataFrame,
    target_per_breed: int = 550,
    target_rejects: int = 1300,
    seed: int = 42,
    highest_quality_first: bool = False,
) -> pd.DataFrame:
    selected_chunks = []

    for class_id in [REJECT] + list(range(len(CLASSES))):
        quota = target_rejects if class_id == REJECT else target_per_breed
        class_pool = clean_df[clean_df["label"] == class_id]
        remaining = quota

        if highest_quality_first:
            ranked_pool = class_pool.sample(frac=1.0, random_state=seed + int(class_id))
            ranked_pool = ranked_pool.sort_values(
                by=["pixel_area", "priority"], ascending=[False, True], kind="mergesort"
            )
            source_counts: dict[str, int] = {}
            chosen_indices = []
            for row in ranked_pool.itertuples():
                if remaining <= 0:
                    break
                src = row.source
                cap = math.ceil(quota * float(row.max_share))
                if source_counts.get(src, 0) < cap:
                    chosen_indices.append(row.Index)
                    source_counts[src] = source_counts.get(src, 0) + 1
                    remaining -= 1
            if chosen_indices:
                selected_chunks.append(ranked_pool.loc[chosen_indices])
        else:
            for (priority_tier, _source), tier_df in class_pool.groupby(["priority", "source"], sort=True):
                if remaining <= 0:
                    break

                tier_df = tier_df.sample(frac=1.0, random_state=seed + int(priority_tier))
                tier_cap = math.ceil(quota * float(tier_df["max_share"].iloc[0]))
                take_n = min(len(tier_df), remaining, tier_cap)

                selected_chunks.append(tier_df.head(take_n))
                remaining -= take_n

        if remaining > 0:
            name = "REJECT(-1)" if class_id == REJECT else CLASSES[class_id]
            print(f"[!] Warning: {name} short by {remaining} images")

    return pd.concat(selected_chunks, ignore_index=True)


# ---

# --- Train / Val Split ---

def split_and_number(
    selected_df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, val_df = train_test_split(
        selected_df,
        test_size=val_ratio,
        stratify=selected_df["label"],
        random_state=seed,
    )

    # Shuffle each split independently and number 00001.jpg..N.jpg like val_official
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train_df["filename"] = [f"{i:05d}.jpg" for i in range(1, len(train_df) + 1)]
    train_df["split"] = "train"

    val_df = val_df.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    val_df["filename"] = [f"{i:05d}.jpg" for i in range(1, len(val_df) + 1)]
    val_df["split"] = "val"

    full_df = pd.concat([train_df, val_df], ignore_index=True)
    return full_df, train_df, val_df


# ---

# --- Shuffled Export & Packaging

def _export_one_image(task: tuple[Path, Path]) -> None:
    src_path, dst_path = task
    with Image.open(src_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(dst_path, format="JPEG", quality=95)


def _export_split_folder(
    split_df: pd.DataFrame, split_dir: Path, workers: int = 8, desc: str = "Exporting"
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(row.src_path, split_dir / row.filename) for row in split_df.itertuples(index=False)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(_export_one_image, tasks), total=len(tasks), desc=desc))

    split_df[["filename", "label"]].to_csv(split_dir / "labels.csv", index=False)


def export_dataset(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: Path,
    workers: int = 8,
) -> None:
    _export_split_folder(train_df, out_dir / "train", workers=workers, desc="Exporting train")
    _export_split_folder(val_df, out_dir / "val", workers=workers, desc="Exporting val")

    full_df[["split", "filename", "label", "source", "priority", "img_hash"]].to_csv(
        out_dir / "metadata.csv", index=False
    )


def _export_mini_split(
    split_df: pd.DataFrame, src_split_dir: Path, dst_split_dir: Path, n_per_class: int, seed: int
) -> None:
    dst_split_dir.mkdir(parents=True, exist_ok=True)

    sampled = pd.concat(
        [g.sample(n=min(len(g), n_per_class), random_state=seed) for _, g in split_df.groupby("label")]
    )
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    records = []
    for idx, row in enumerate(sampled.itertuples(index=False), start=1):
        new_name = f"{idx:05d}.jpg"
        shutil.copy2(src_split_dir / row.filename, dst_split_dir / new_name)
        records.append({"filename": new_name, "label": int(row.label)})

    pd.DataFrame(records).to_csv(dst_split_dir / "labels.csv", index=False)


def export_mini_subset(
    train_df: pd.DataFrame, val_df: pd.DataFrame, main_dir: Path, mini_dir: Path, seed: int = 42
) -> None:
    _export_mini_split(train_df, main_dir / "train", mini_dir / "train", n_per_class=10, seed=seed)
    _export_mini_split(val_df, main_dir / "val", mini_dir / "val", n_per_class=3, seed=seed)


# ---

# --- Main ---

def run_builder(
    data_dir: Path,
    out_dir: Path = Path("data/output/main"),
    mini_dir: Path = Path("data/output/mini"),
    per_breed: int = TARGET_PER_BREED,
    rejects: int = TARGET_REJECTS,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    workers: int = PARALLEL_WORKERS,
    highest_quality_first: bool = False,
    filter_small: bool = False,
    min_size: int = MIN_IMAGE_SIZE,
) -> None:
    # 1. Load & Combine all Datasets
    df = load_dataset_pool(data_dir)

    # 2. Priority-Aware Deduplication Check
    clean_df = deduplicate_by_priority(
        df,
        workers,
        highest_quality_first=highest_quality_first,
        filter_small=filter_small,
        min_size=min_size,
    )

    # 3. Hierarchical Quota Sampling
    final_df = sample_hierarchical_quotas(
        clean_df, per_breed, rejects, seed, highest_quality_first=highest_quality_first
    )

    # 4. Train / Val Split
    full_df, train_df, val_df = split_and_number(final_df, val_ratio, seed)

    # 5. Shuffled Export & Packaging
    export_dataset(full_df, train_df, val_df, out_dir, workers)
    export_mini_subset(train_df, val_df, out_dir, mini_dir, seed)
    


def main() -> None:
    args = parse_args()
    run_builder(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        mini_dir=args.mini_dir,
        per_breed=args.per_breed,
        rejects=args.rejects,
        val_ratio=args.val_ratio,
        seed=args.seed,
        workers=args.workers,
        highest_quality_first=args.highest_quality_first,
        filter_small=args.filter_small,
        min_size=args.min_size,
    )


if __name__ == "__main__":
    main()