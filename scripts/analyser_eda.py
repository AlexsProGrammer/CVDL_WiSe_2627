# Analyser EDA script
# Plan convert each input format into the exact same table structure for later Stages

# Diagram:
#   1. Load Dataset - load the dataset from either named folders, prefix or a csv file
#   2. Map Ids to Pictures - map the Classes from inference.py to the names extracted from the folder, prefix or csv file
#   3. Print Summary - Print a summary of the amount of matched target classes and unmatched classes
#   4. Optional check images for corruption - check the images if they can be opened
#   5. Optional Export the images with a labels.csv - export the dataframe into the same structure as val_offical

# ---

import re
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image, ImageDraw, ImageOps


# import Classes from inference.py for single source of truth
from inference import CLASSES, REJECT


# ---

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SMALL_IMAGE_SIZE = 224
CLASS_TO_ID = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}

# Map alternative / dataset-specific breed names to canonical CLASSES entries
CLASS_ALIASES: dict[str, str] = {
    # Cat variants
    "Sphinx": "Sphynx",
    "Canadian_Hairless": "Sphynx",
    "British_Short_Hair": "British_Shorthair",
    "British_Blue": "British_Shorthair",
    "Sacred_Birman": "Birman",
    "MaineCoon": "Maine_Coon",

    # Dog variants (Tsinghua / Stanford / Kaggle spellings & common typos)
    "Shiba_Dog": "Shiba_Inu",        # Tsinghua Dogs exact folder name
    "Shiba": "Shiba_Inu",
    "Dalmation": "Dalmatian",        # Very common spelling typo in scraped datasets
    "Dalmatiner": "Dalmatian",
    "German_Shepherd_Dog": "German_Shepherd",
    "Alsatian": "German_Shepherd",
    "Samoyede": "Samoyed",
    "Husky": "Siberian_Husky",       # Note: do NOT alias 'Eskimo_dog' (different breed)
}

# ---

# --- CLI Flags ---

# --data-dir (required): path to images
# --format(required): csv, folder, prefix
# --labels (optional): path to labels
# --out-dir (optional): path for output
# --check-images (optional): opens each img check for corruption, log resolution stats, render thumbnail grid
# --unified-export (optional): maybe extra flag to unified_export the files into the same format as our offical_val dataset is
# --only_reject (optoinal): only export the rejected for specific -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset EDA & Label Auditor")

    # Required arguments
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder of images")
    parser.add_argument("--format", choices=["csv", "folder", "prefix"], required=True)

    # Optional arguments
    parser.add_argument("--labels-csv", type=Path, default=None, help="Required if --format=csv")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_output"))
    parser.add_argument("--check-images", action="store_true", help="Check imgs for corruption & build thumbnail grid")
    parser.add_argument("--unified-export", action="store_true", help="unified_export it into the same folder / labels.csv structure as val_offical is")
    parser.add_argument("--only-reject", action="store_true", help="only export rejected classes")

    args = parser.parse_args()

    # Conditional validation
    if args.format == "csv" and args.labels_csv is None:
        parser.error("--labels-csv is required when --format is 'csv'")
    if not args.data_dir.exists():
        parser.error(f"Directory not found: {args.data_dir}")

    return args

# ---

# --- Helper Funcs ---

def _compile_pattern(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![a-zA-Z]){re.escape(name).replace('_', r'[_\s-]*')}(?![a-zA-Z])",
        re.IGNORECASE,
    )


# Build a regex for each canonical class and alias:
# - Replaces '_' with '[_\s-]*' (matches '_', '-', spaces, or even joined words like 'GoldenRetriever')
# - Uses (?<![a-zA-Z]) and (?![a-zA-Z]) as boundaries (better than \b because \b treats '_' as a word character!)
CLASS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (_compile_pattern(cls_name), cls_name) for cls_name in CLASSES
] + [
    (_compile_pattern(alias), canonical) for alias, canonical in CLASS_ALIASES.items()
]


def match_class(text: str) -> str | None:
    """Returns the canonical class name if found in text, otherwise None."""
    for pattern, cls_name in CLASS_PATTERNS:
        if pattern.search(text):
            return cls_name
    return None


# ---


# --- Stage 1: Loader Adapter (csv | folder | prefix)
# Outputs uniform rows: { "path": Path, "raw_label": str }


def load_records(data_dir: Path, format: str, labels_csv: Path | None = None) -> pd.DataFrame:
    records = []

    # Val Offical
    if format == "csv":
        df_csv = pd.read_csv(labels_csv, dtype={"filename": str})
        for _, row in df_csv.iterrows():
            records.append({"path": data_dir / row["filename"], "raw_label": str(row["label"])})

    # Tsinghua-Dogs, Standford Dogs, CatBreedsRefined, Imagescv (Animals-10, ImageNet-Sketch)
    elif format == "folder":
        for img_path in data_dir.rglob("*"):
            if img_path.suffix.lower() in IMAGE_EXTS:
                # Check parent folder name first (handles e.g. "n02099601-golden_retriever")
                matched = match_class(img_path.parent.name)
                records.append({
                    "path": img_path,
                    "raw_label": matched if matched else img_path.parent.name,
                })

    # Oxford IIIT-Peds, (MS COCO)
    elif format == "prefix":
        for img_path in data_dir.rglob("*"):  # rglob handles nested subfolders too
            if img_path.suffix.lower() in IMAGE_EXTS:
                # Check filename stem (handles e.g. "British_Shorthair_123.jpg" or "british-shorthair-01.jpg")
                matched = match_class(img_path.stem)
                raw_label = matched if matched else img_path.stem.rsplit("_", 1)[0]
                records.append({
                    "path": img_path,
                    "raw_label": raw_label,
                })

    return pd.DataFrame(records)



# ---

# --- Stage 2: Label Normalizer & Target Mapper ---
# Cleans strings -> matches against TARGET_CLASSES -> adds "mapped_id"

def map_to_target_id(raw_label: str) -> int:
    raw_str = str(raw_label).strip()

    # 1. Handle datasets that already use integer IDs (like val_official)
    if raw_str.lstrip("-").isdigit():
        val = int(raw_str)
        return val if 0 <= val < len(CLASSES) else REJECT

    # 2. Search for any of the 20 target classes (or aliases) anywhere in the string
    matched = match_class(raw_str)
    if matched is not None:
        return CLASS_TO_ID[matched]

    return REJECT



# ---

# --- Stage 3: Pass 1 — Fast Tabular Audit (< 1 sec) ---
# Prints class counts, unmatched labels, and imbalance ratio


def print_eda_summary(df: pd.DataFrame, top_n_unmatched: int = 15) -> None:
    """Prints target class counts, imbalance ratio, and unmatched raw labels."""
    total_samples = len(df)
    valid_df = df[df["label"] != REJECT]
    reject_df = df[df["label"] == REJECT]

    print(f"\n{'='*55}")
    print(f"DATASET SUMMARY | Total: {total_samples:,} | Matched: {len(valid_df):,} | Rejected: {len(reject_df):,}")
    print(f"{'='*55}")

    # 1. Count all 20 target classes (reindex ensures 0-count classes still appear!)
    counts = (
        valid_df["label"]
        .value_counts()
        .reindex(range(len(CLASSES)), fill_value=0)
    )

    print("\n--- Target Class Counts (0-19) ---")
    for idx, count in counts.items():
        pct = (count / total_samples * 100) if total_samples > 0 else 0.0
        print(f"[{idx:02d}] {CLASSES[idx]:<20} : {count:>6,} ({pct:5.2f}%)")

    # 2. Imbalance Ratio (Max / Min among present target classes)
    print("\n--- Class Balance ---")
    non_zero_counts = counts[counts > 0]
    if len(non_zero_counts) > 1:
        max_cls_id = non_zero_counts.idxmax()
        min_cls_id = non_zero_counts.idxmin()
        max_val = non_zero_counts.max()
        min_val = non_zero_counts.min()
        ratio = max_val / min_val

        print(f"Most frequent  : {CLASSES[max_cls_id]} ({max_val:,})")
        print(f"Least frequent : {CLASSES[min_cls_id]} ({min_val:,})")
        print(f"Imbalance Ratio: {ratio:.2f}x")
        
        missing = counts[counts == 0].index.tolist()
        if missing:
            missing_names = [CLASSES[i] for i in missing]
            print(f"Missing classes (0 samples): {', '.join(missing_names)}")
    else:
        print("Imbalance Ratio: N/A (fewer than 2 target classes present)")

    # 3. Unmatched / Rejected Labels (requires 'raw_label' column before dropping)
    if "raw_label" in df.columns and not reject_df.empty:
        unmatched = reject_df["raw_label"].value_counts()
        print(f"\n--- Top Unmatched Labels (mapped to REJECT / {len(unmatched)} unique) ---")
        for raw_lbl, count in unmatched.head(top_n_unmatched).items():
            print(f"  {raw_lbl:<35} : {count:>5,}")
        if len(unmatched) > top_n_unmatched:
            print(f"  ... and {len(unmatched) - top_n_unmatched} more unique labels.")
    print(f"{'='*55}\n")


# ---

# --- Stage 4: Pass 2 — Pixel, Duplicate & Visual Audit ---
# Opens images safely -> checks corrupt files, (W, H), MD5 -> saves contact sheet
# Only runs if --check-images is passed



def inspect_single_image(path: Path) -> dict:
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if w <= 0 or h <= 0:
                return {"ok": False, "error": "Zero dimension"}
            return {"ok": True, "width": w, "height": h, "error": None}
    except Exception as e:
        return {"ok": False, "width": 0, "height": 0, "error": str(e)}


def audit_images(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Checks all images for corruption, prints summary, and returns clean DataFrame."""
    paths = [Path(p) for p in df["path"]]

    # Decode images in parallel across CPU cores
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(inspect_single_image, paths, chunksize=64))

    meta_df = pd.DataFrame(results)
    df = pd.concat([df.reset_index(drop=True), meta_df], axis=1)

    # Print corruption & resolution report
    bad_df = df[~df["ok"]]
    print(f"\n--- Image Integrity & Resolution Audit ---")
    print(f"Valid images   : {df['ok'].sum():,}")
    print(f"Corrupted/Bad  : {len(bad_df):,}")

    if not bad_df.empty:
        print("Corrupted files:")
        for _, row in bad_df.head(20).iterrows():
            print(f"  [!] {row['path']} -> {row['error']}")

    clean_df = df[df["ok"]].copy()
    if not clean_df.empty:
        min_w, max_w = clean_df["width"].min(), clean_df["width"].max()
        min_h, max_h = clean_df["height"].min(), clean_df["height"].max()
        tiny = clean_df[(clean_df["width"] < SMALL_IMAGE_SIZE) | (clean_df["height"] < SMALL_IMAGE_SIZE)]
        print(f"Width range    : {min_w}px - {max_w}px")
        print(f"Height range   : {min_h}px - {max_h}px")
        print(f"Tiny (<{SMALL_IMAGE_SIZE}px)   : {len(tiny):,}")

    return clean_df.drop(columns=["ok", "error"])



def build_eda_contact_sheet(
    clean_df: pd.DataFrame, out_path: Path, samples_per_class: int = 2
):
    """Samples N images per present class (including REJECT) and saves a grid."""
    sampled = pd.concat(
        [
            group.sample(n=min(len(group), samples_per_class), random_state=42)
            for _, group in clean_df.groupby("label")
        ]
    ).sort_values("label")

    paths = [Path(p) for p in sampled["path"]]
    labels = [
        "REJECT" if lbl == REJECT else f"{lbl}:{CLASSES[lbl]}"
        for lbl in sampled["label"]
    ]

    save_contact_sheet(
        paths=paths,
        labels=labels,
        out_path=out_path,
        cols=5,
        thumb_size=160,
    )
    print(f"Saved contact sheet ({len(paths)} images) -> {out_path}")


def save_contact_sheet(paths: list[Path], labels: list[str], out_path: Path, cols: int = 5, thumb_size: int = 128):
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb_size, rows * thumb_size), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, (p, lbl) in enumerate(zip(paths, labels)):
        with Image.open(p) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((thumb_size, thumb_size))
            x, y = (idx % cols) * thumb_size, (idx // cols) * thumb_size
            canvas.paste(img, (x, y))
            draw.text((x + 4, y + 4), lbl[:16], fill=(255, 255, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    
    
# ---

# --- unified_export files into similar structure as val_offical

def _process_and_save_single(task: tuple[Path, Path, int]) -> tuple[str, int]:
    """Opens, EXIF-rotates, converts to RGB, and saves a single standardized JPEG."""
    src_path, dst_path, label = task
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.save(dst_path, format="JPEG", quality=95)
    return dst_path.name, label


def export_clean_dataset(
    clean_df: pd.DataFrame,
    out_dir: Path,
    workers: int = 8,
    include_reject: bool = True,
    only_rejected: bool = False,
) -> pd.DataFrame:
    """
    Saves images in clean_df to out_dir as 000001.jpg, 000002.jpg, ...
    and writes labels.csv inside out_dir.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if only_rejected:
        export_df = clean_df[clean_df["label"] == -1].reset_index(drop=True)
    elif not include_reject:
        export_df = clean_df[clean_df["label"] != -1].reset_index(drop=True)
    else:
        export_df = clean_df.reset_index(drop=True)

    if export_df.empty:
        print(f"No images matched filter criteria. Nothing exported to {out_dir}/.")
        return pd.DataFrame(columns=["filename", "label"])

    # Dynamic zero-padding width (minimum 6 digits, e.g. 000001.jpg)
    pad_width = max(6, len(str(len(export_df))))

    tasks = []
    for idx, row in export_df.iterrows():
        new_filename = f"{idx + 1:0{pad_width}d}.jpg"
        dst_path = out_dir / new_filename
        tasks.append((Path(row["path"]), dst_path, int(row["label"])))

    # Process and save images in parallel
    with ProcessPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(_process_and_save_single, tasks, chunksize=64))

    # Save labels.csv inside the same output folder
    labels_df = pd.DataFrame(records, columns=["filename", "label"])
    csv_path = out_dir / "labels.csv"
    labels_df.to_csv(csv_path, index=False)

    print(f"Exported {len(labels_df):,} images to {out_dir}/")
    print(f"Saved labels CSV -> {csv_path}")
    return labels_df



# ---

# --- Main ---

def run_analysis(data_dir: Path, format: str, labels_csv: Path | None = None, out_dir: Path | None = None, check_images: bool | None = False, unified_export: bool | None = False, only_reject: bool | None = False) -> None:
    print(f"Scanning {data_dir} using format='{format}'...")
    # 1. Load Dataset
    df = load_records(data_dir, format, labels_csv)
    if df.empty:
        print(f"[!] No supported images found in {data_dir}")
        return

    # 2. Map Ids to Pictures
    unique_map = {
        lbl: map_to_target_id(lbl) for lbl in df["raw_label"].unique()
    }
    df["label"] = df["raw_label"].map(unique_map)
    
    # 3. Print Summary
    print_eda_summary(df)
    
    target_dir = out_dir or Path("eda_output")
    clean_df = None
    
    # 4. Optional check images for corruption
    if check_images:
        clean_df = audit_images(df)

        build_eda_contact_sheet(clean_df, out_path=target_dir / "contact_sheet.jpg")
    
    # 5. Optional Export the images with a labels.csv
    if unified_export:
        if clean_df is None:
            clean_df = audit_images(df)
                        
        export_clean_dataset(
            clean_df=clean_df,
            out_dir=target_dir / "processed",
            include_reject=False or only_reject,  # Set True if you want to keep -1 (REJECT) samples for OOD training
            only_rejected=only_reject
        )
    
def main() -> None:
    args = parse_args()
    run_analysis(
        data_dir=args.data_dir,
        format=args.format,
        labels_csv=args.labels_csv,
        out_dir=args.out_dir,
        check_images=args.check_images,
        unified_export=args.unified_export,
        only_reject=args.only_reject
    )


if __name__ == "__main__":
    main()