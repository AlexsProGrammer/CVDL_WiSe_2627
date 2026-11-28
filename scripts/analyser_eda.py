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
CLASS_TO_ID = {name.lower(): idx for idx, name in enumerate(CLASSES)}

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




# ---


# --- Stage 1: Loader Adapter (csv | folder | prefix)
# Outputs uniform rows: { "path": Path, "raw_label": str }


def load_records(data_dir: Path, format: str, labels_csv: Path | None = None) -> pd.DataFrame:
    records = []

    if format == "csv":
        df_csv = pd.read_csv(labels_csv, dtype={"filename": str})
        for _, row in df_csv.iterrows():
            records.append({"path": data_dir / row["filename"], "raw_label": str(row["label"])})

    elif format == "folder":
        # Expects structure: data_dir/<class_name>/image01.jpg
        for img_path in data_dir.rglob("*"):
            if img_path.suffix.lower() in IMAGE_EXTS:
                records.append({"path": img_path, "raw_label": img_path.parent.name})

    elif format == "prefix":
        # TODO: Adapt for filenames like "red_sedan_0012.jpg" -> "red_sedan"
        for img_path in data_dir.iterdir():
            if img_path.suffix.lower() in IMAGE_EXTS:
                raw_label = img_path.stem.rsplit("_", 1)[0]
                records.append({"path": img_path, "raw_label": raw_label})

    return pd.DataFrame(records)



# ---

# --- Stage 2: Label Normalizer & Target Mapper ---
# Cleans strings -> matches against TARGET_CLASSES -> adds "mapped_id"

def clean_label(raw: str) -> str:
    # Strip optional ID prefixes like "n02099601-" and unify separators
    cleaned = re.sub(r"^n\d+-", "", raw.strip().lower())
    return cleaned.replace("-", "_").replace(" ", "_")

def map_to_target_id(raw_label: str) -> int:
    # Handle datasets that already use integer IDs (like val_official)
    if raw_label.lstrip("-").isdigit():
        return int(raw_label)

    normalized = clean_label(raw_label)
    return CLASS_TO_ID.get(normalized, -1)  # -1 if not in TARGET_CLASSES




# ---

# --- Stage 3: Pass 1 — Fast Tabular Audit (< 1 sec) ---
# Prints class counts, unmatched labels, and imbalance ratio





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
    print(df.head)
    
    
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