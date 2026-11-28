# Analyser EDA script
# Plan convert each input format into the exact same table structure for later Stages

import re
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


# import Classes from inference.py for single source of truth
from inference import CLASSES, REJECT


# ---

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_TO_ID = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}

# Map alternative / dataset-specific breed names to canonical CLASSES entries
CLASS_ALIASES: dict[str, str] = {
    "Shiba_Dog": "Shiba_Inu",
    "Shiba": "Shiba_Inu",
    "Sphinx": "Sphynx",
    "British_Short_Hair": "British_Shorthair",
}

# ---

# --- CLI Flags ---

# -- data-dir (required): path to images
# --format(required): csv, folder, prefix
# --labels (optional): path to labels
# --out-dir (optional): path for output
# --check-images (optional): opens each img check for corruption, log resolution stats, render thumbnail grid
# --unify (optional): maybe extra flag to unify the files into the same format as our offical_val dataset is


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset EDA & Label Auditor")

    # Required arguments
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder of images")
    parser.add_argument("--format", choices=["csv", "folder", "prefix"], required=True)

    # Optional arguments
    parser.add_argument("--labels-csv", type=Path, default=None, help="Required if --format=csv")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_output"))
    parser.add_argument("--check-images", action="store_true", help="Check imgs for corruption & build thumbnail grid")
    parser.add_argument("--unify", action="store_true", help="Unify it into the same folder / labels.csv structure as val_offical is")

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

    # Tsinghua-Dogs, Standford Dogs, CatBreedsRefined, (Animals-10, ImageNet-Sketch)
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

def clean_label(raw: str) -> str:
    # Strip optional ID prefixes like "n02099601-" and unify separators
    cleaned = re.sub(r"^n\d+-", "", raw.strip().lower())
    return cleaned.replace("-", "_").replace(" ", "_")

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
            return {"ok": True, "width": w, "height": h}
    except Exception as e:
        return {"ok": False, "error": str(e)}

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

# --- Main ---

def run_analysis(data_dir: Path, format: str, labels_csv: Path | None = None, out_dir: Path | None = None, check_images: bool | None = None) -> None:
    print(f"Scanning {data_dir} using format='{format}'...")
    df = load_records(data_dir, format, labels_csv)
    unique_map = {
        lbl: map_to_target_id(lbl) for lbl in df["raw_label"].unique()
    }
    df["label"] = df["raw_label"].map(unique_map)
    print_eda_summary(df)
    
    
def main() -> None:
    args = parse_args()
    run_analysis(
        data_dir=args.data_dir,
        format=args.format,
        labels_csv=args.labels_csv,
        out_dir=args.out_dir,
        check_images=args.check_images
    )


if __name__ == "__main__":
    main()