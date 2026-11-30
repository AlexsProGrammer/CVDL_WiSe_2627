# Build Dataset Scirpt
# Raw downloads -> dataset_v1 + dataset_mini

# Diagram:
#   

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
VAL_RATIO = 0.15
SEED = 37

PARALLEL_WORKERS = 8


# --- CLI Flags ---

# --data-dir (required): path to images
# --out-dir (optional): path for output of the large main dataset
# --mini-dir (optional): path for the mini dataset
# --pre-breed (optional): the amount of images per breed
# --rejects (optional): the amount of images with -1
# --val-ratio (optional): the ratio between training and validation images
# --seed (optional): the seed
# --workers (optional): the amount of parallel Threads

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


def compute_pixel_hash(path: Path) -> str | None:
    try:
        with Image.open(path) as img:
            thumb = ImageOps.exif_transpose(img).convert("L").resize((16, 16))
            return hashlib.md5(thumb.tobytes()).hexdigest()
    except Exception:
        return None  # Marks corrupt or unreadable files

def deduplicate_by_priority(pool_df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    paths = pool_df["src_path"].tolist()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = list(
            tqdm(executor.map(compute_pixel_hash, paths), total=len(paths), desc="Hashing")
        )

    pool_df = pool_df.copy()
    pool_df["img_hash"] = hashes
    pool_df = pool_df.dropna(subset=["img_hash"])

    # Sort by priority ascending BEFORE dropping duplicates so priority 1 always wins
    pool_df = pool_df.sort_values(by=["priority", "source", "src_path"])
    return pool_df.drop_duplicates(subset=["img_hash"], keep="first").reset_index(drop=True)


# ---

# --- Hierachical Quota Sampling ---

def sample_hierarchical_quotas(
    clean_df: pd.DataFrame,
    target_per_breed: int = 550,
    target_rejects: int = 1300,
    seed: int = 42,
) -> pd.DataFrame:
    selected_chunks = []

    for class_id in [REJECT] + list(range(len(CLASSES))):
        quota = target_rejects if class_id == REJECT else target_per_breed
        class_pool = clean_df[clean_df["label"] == class_id]
        remaining = quota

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
    # Global shuffle so 00001.jpg..N.jpg aren't grouped by class
    shuffled = selected_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shuffled["filename"] = [f"{i:05d}.jpg" for i in range(1, len(shuffled) + 1)]

    train_df, val_df = train_test_split(
        shuffled,
        test_size=val_ratio,
        stratify=shuffled["label"],
        random_state=seed,
    )

    shuffled["split"] = "train"
    shuffled.loc[val_df.index, "split"] = "val"
    return shuffled, train_df.reset_index(drop=True), val_df.reset_index(drop=True)


# ---

# --- Shuffled Export & Packaging

def _export_one_image(task: tuple[Path, Path]) -> None:
    src_path, dst_path = task
    with Image.open(src_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(dst_path, format="JPEG", quality=95)

def export_dataset(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    out_dir: Path,
    workers: int = 8,
) -> None:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(row.src_path, img_dir / row.filename) for row in full_df.itertuples(index=False)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(_export_one_image, tasks), total=len(tasks), desc="Exporting"))

    # Standard CSVs matching inference.py format
    full_df[["filename", "label"]].to_csv(out_dir / "labels.csv", index=False)
    train_df[["filename", "label"]].to_csv(out_dir / "train.csv", index=False)
    val_df[["filename", "label"]].to_csv(out_dir / "val_internal.csv", index=False)
    full_df[["filename", "label", "source", "priority", "split", "img_hash"]].to_csv(
        out_dir / "metadata.csv", index=False
    )

def export_mini_subset(
    train_df: pd.DataFrame, val_df: pd.DataFrame, full_img_dir: Path, mini_dir: Path, seed: int = 42
) -> None:
    mini_img_dir = mini_dir / "images"
    mini_img_dir.mkdir(parents=True, exist_ok=True)

    mini_train = pd.concat(
        [g.sample(n=min(len(g), 10), random_state=seed) for _, g in train_df.groupby("label")]
    )
    mini_val = pd.concat(
        [g.sample(n=min(len(g), 3), random_state=seed) for _, g in val_df.groupby("label")]
    )

    for fname in pd.concat([mini_train["filename"], mini_val["filename"]]):
        shutil.copy2(full_img_dir / fname, mini_img_dir / fname)

    mini_train[["filename", "label"]].to_csv(mini_dir / "train.csv", index=False)
    mini_val[["filename", "label"]].to_csv(mini_dir / "val_internal.csv", index=False)
    mini_all = pd.concat([mini_train, mini_val], ignore_index=True)
    mini_all[["filename", "label"]].to_csv(mini_dir / "labels.csv", index=False)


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
) -> None:
    # 1. Load & Combine all Datasets
    df = load_dataset_pool(data_dir)
    
    # 2. Priority-Aware Deduplication Check
    clean_df = deduplicate_by_priority(df, workers)
    
    # 3. Hierachical Quota Sampling
    final_df = sample_hierarchical_quotas(clean_df, per_breed, rejects, seed)
    
    # 4. Train / Val Split
    shuffled_df, train_df, val_df = split_and_number(final_df, val_ratio, seed)
    
    # 5. Shuffled Export & Packaging
    export_dataset(shuffled_df, train_df, val_df, out_dir, workers)
    export_mini_subset(train_df, val_df, out_dir / "images", mini_dir, seed)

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
        workers=args.workers
    )


if __name__ == "__main__":
    main()