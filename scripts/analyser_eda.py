# Analyser EDA Script
# Audits raw datasets (csv, folder, or prefix format) and optionally exports them into val_official format

# Diagram:
#   1. Load Dataset - scan images from csv, folder names, or filename prefixes into one table
#   2. Map Labels - match raw breed names/aliases against inference.py CLASSES (0..19) or REJECT (-1)
#   3. Print Summary - show per-class counts, imbalance ratio, and unmatched labels
#   4. Audit Images (optional) - decode all images to catch corrupt files, log sizes, and save a contact sheet
#   5. Unified Export (optional) - save clean RGB JPEGs + labels.csv matching val_official format

import re
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

from inference import CLASSES, REJECT
from scripts.utils import IMAGE_EXTS, get_image_stats, save_rgb_jpeg

WORKERS = 8
SMALL_IMAGE_SIZE = 224
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

# Alternative / dataset-specific spellings mapped to canonical CLASSES names
CLASS_ALIASES = {
    "Sphinx": "Sphynx",
    "Canadian_Hairless": "Sphynx",
    "British_Short_Hair": "British_Shorthair",
    "British_Blue": "British_Shorthair",
    "Sacred_Birman": "Birman",
    "MaineCoon": "Maine_Coon",
    "Shiba_Dog": "Shiba_Inu",        # Tsinghua Dogs folder name
    "Shiba": "Shiba_Inu",
    "Dalmation": "Dalmatian",        # Common typo in web datasets
    "Dalmatiner": "Dalmatian",
    "coach_dog": "Dalmatian",        # WordNet/Tsinghua synonym
    "German_Shepherd_Dog": "German_Shepherd",
    "Alsatian": "German_Shepherd",
    "Samoyede": "Samoyed",
    "Husky": "Siberian_Husky",       # Do NOT alias Eskimo_dog (different breed)
}


# --- CLI Flags ---

# --data-dir (required): root folder containing images
# --format (required): csv | folder | prefix
# --labels-csv (optional): path to labels.csv (required when --format=csv)
# --out-dir (optional): folder for contact sheets and unified exports
# --check-images (optional): open every image to find corrupt files and build a contact sheet
# --unified-export (optional): export clean images + labels.csv into <out-dir>/processed
# --only-reject (optional): when exporting, save only REJECT (-1) images instead of target breeds

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset EDA & Label Auditor")

    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder of images")
    parser.add_argument("--format", choices=["csv", "folder", "prefix"], required=True)
    parser.add_argument("--labels-csv", type=Path, default=None, help="Required if --format=csv")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_output"))
    parser.add_argument("--check-images", action="store_true", help="Check corrupt files & save contact sheet")
    parser.add_argument("--unified-export", action="store_true", help="Export in val_official folder + labels.csv format")
    parser.add_argument("--only-reject", action="store_true", help="Export only REJECT (-1) images")

    args = parser.parse_args()

    if args.format == "csv" and args.labels_csv is None:
        parser.error("--labels-csv is required when --format is 'csv'")
    if not args.data_dir.exists():
        parser.error(f"Directory not found: {args.data_dir}")

    return args


# --- Label Matching ---

def normalize_text(text: str) -> str:
    # Turn spaces, hyphens, and digits into "_" so words sit cleanly between underscores
    return re.sub(r"[^a-z]+", "_", text.lower()).strip("_")


# Build lookup table sorted longest-first so "shiba_inu" matches before "shiba"
_LABEL_LOOKUP = {normalize_text(name): name for name in CLASSES}
for _alias, _canonical in CLASS_ALIASES.items():
    _LABEL_LOOKUP[normalize_text(_alias)] = _canonical
_SORTED_LOOKUP = sorted(_LABEL_LOOKUP.items(), key=lambda x: len(x[0]), reverse=True)


def match_class(text: str) -> str | None:
    """Finds a target breed inside a folder name or filename (e.g. 'n02099601-golden_retriever')."""
    # Wrapping with "_" acts as a word boundary (prevents partial matches like "pug" inside another word)
    clean = f"_{normalize_text(text)}_"
    for key, canonical in _SORTED_LOOKUP:
        if f"_{key}_" in clean:
            return canonical
    return None


def map_to_target_id(raw_label: str) -> int:
    raw_str = str(raw_label).strip()

    # Keep existing integer labels (e.g. val_official)
    if raw_str.lstrip("-").isdigit():
        val = int(raw_str)
        return val if 0 <= val < len(CLASSES) else REJECT

    matched = match_class(raw_str)
    return CLASS_TO_ID[matched] if matched is not None else REJECT


# --- Stage 1: Load Records ---

def load_records(data_dir: Path, fmt: str, labels_csv: Path | None = None) -> pd.DataFrame:
    records = []

    if fmt == "csv":
        df_csv = pd.read_csv(labels_csv, dtype={"filename": str})
        for row in df_csv.itertuples(index=False):
            records.append({"path": data_dir / row.filename, "raw_label": str(row.label)})

    elif fmt == "folder":
        # Folder name is the class (e.g. Stanford Dogs, Tsinghua Dogs, CatBreedsRefined, Animals-10)
        for img_path in data_dir.rglob("*"):
            if img_path.suffix.lower() in IMAGE_EXTS:
                raw_label = match_class(img_path.parent.name) or img_path.parent.name
                records.append({"path": img_path, "raw_label": raw_label})

    elif fmt == "prefix":
        # Filename prefix is the class (e.g. Oxford-IIIT Pet: "British_Shorthair_123.jpg")
        for img_path in data_dir.rglob("*"):
            if img_path.suffix.lower() in IMAGE_EXTS:
                raw_label = match_class(img_path.stem) or img_path.stem.rsplit("_", 1)[0]
                records.append({"path": img_path, "raw_label": raw_label})

    return pd.DataFrame(records)


# --- Stage 2: Print Summary ---

def print_summary(df: pd.DataFrame, top_n_unmatched: int = 15) -> None:
    total = len(df)
    valid_df = df[df["label"] != REJECT]
    reject_df = df[df["label"] == REJECT]

    print(f"\n{'='*55}")
    print(f"DATASET SUMMARY | Total: {total:,} | Matched: {len(valid_df):,} | Rejected: {len(reject_df):,}")
    print(f"{'='*55}")

    # reindex ensures classes with 0 images still show up in the printout
    counts = valid_df["label"].value_counts().reindex(range(len(CLASSES)), fill_value=0)
    print("\n--- Target Class Counts (0-19) ---")
    for idx, count in counts.items():
        pct = (count / total * 100) if total > 0 else 0.0
        print(f"[{idx:02d}] {CLASSES[idx]:<20} : {count:>6,} ({pct:5.2f}%)")

    # Imbalance ratio = largest class / smallest present class
    non_zero = counts[counts > 0]
    print("\n--- Class Balance ---")
    if len(non_zero) > 1:
        max_id, min_id = non_zero.idxmax(), non_zero.idxmin()
        print(f"Most frequent  : {CLASSES[max_id]} ({non_zero[max_id]:,})")
        print(f"Least frequent : {CLASSES[min_id]} ({non_zero[min_id]:,})")
        print(f"Imbalance Ratio: {non_zero[max_id] / non_zero[min_id]:.2f}x")
    else:
        print("Imbalance Ratio: N/A (fewer than 2 target classes present)")

    missing = [CLASSES[i] for i in counts[counts == 0].index]
    if missing:
        print(f"Missing classes (0 samples): {', '.join(missing)}")

    # Show top unmatched raw labels so we can spot missed breed aliases immediately
    if not reject_df.empty:
        unmatched = reject_df["raw_label"].value_counts()
        print(f"\n--- Top Unmatched Labels (mapped to REJECT / {len(unmatched)} unique) ---")
        for raw_lbl, count in unmatched.head(top_n_unmatched).items():
            print(f"  {raw_lbl:<35} : {count:>5,}")
        if len(unmatched) > top_n_unmatched:
            print(f"  ... and {len(unmatched) - top_n_unmatched} more.")
    print(f"{'='*55}\n")


# --- Stage 3: Image Integrity & Contact Sheet ---

# Checks if images are corrupted and the min and max height/width
def audit_images(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    paths = [Path(p) for p in df["path"]]

    # ThreadPoolExecutor works well here because Pillow releases the GIL during C-level image decoding
    with ThreadPoolExecutor(max_workers=workers) as ex:
        stats = list(tqdm(ex.map(get_image_stats, paths), total=len(paths), desc="Auditing"))

    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(stats)], axis=1)
    bad_df = df[~df["ok"]]
    clean_df = df[df["ok"]].copy()

    print("\n--- Image Integrity & Resolution ---")
    print(f"Valid images   : {len(clean_df):,}")
    print(f"Corrupted/Bad  : {len(bad_df):,}")
    for row in bad_df.head(10).itertuples(index=False):
        print(f"  [!] {row.path} -> {row.error}")

    if not clean_df.empty:
        tiny = clean_df[(clean_df["width"] < SMALL_IMAGE_SIZE) | (clean_df["height"] < SMALL_IMAGE_SIZE)]
        print(f"Width range    : {clean_df['width'].min()}px - {clean_df['width'].max()}px")
        print(f"Height range   : {clean_df['height'].min()}px - {clean_df['height'].max()}px")
        print(f"Small (<{SMALL_IMAGE_SIZE}px) : {len(tiny):,}")

    return clean_df.drop(columns=["ok", "error"])


def save_contact_sheet(clean_df: pd.DataFrame, out_path: Path, samples_per_class: int = 2, cols: int = 5, thumb_size: int = 160) -> None:
    sampled = pd.concat(
        [g.sample(n=min(len(g), samples_per_class), random_state=42) for _, g in clean_df.groupby("label")]
    ).sort_values("label")

    rows = (len(sampled) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb_size, rows * thumb_size), color=(30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, row in enumerate(sampled.itertuples(index=False)):
        with Image.open(row.path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((thumb_size, thumb_size))
            x, y = (idx % cols) * thumb_size, (idx // cols) * thumb_size
            canvas.paste(img, (x, y))
            tag = "REJECT" if row.label == REJECT else f"{row.label}:{CLASSES[row.label]}"
            draw.text((x + 4, y + 4), tag[:16], fill=(255, 255, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved contact sheet ({len(sampled)} images) -> {out_path}")


# --- Stage 4: Unified Export ---

def export_unified(clean_df: pd.DataFrame, out_dir: Path, only_reject: bool = False, workers: int = 8) -> None:
    # By default export target breeds (0..19); pass --only-reject when exporting dedicated -1 datasets (COCO, Animals-10)
    if only_reject:
        export_df = clean_df[clean_df["label"] == REJECT].reset_index(drop=True)
    else:
        export_df = clean_df[clean_df["label"] != REJECT].reset_index(drop=True)

    if export_df.empty:
        print(f"[!] No matching images to export into {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    pad_width = max(6, len(str(len(export_df))))

    tasks = []
    records = []
    for idx, row in enumerate(export_df.itertuples(index=False), start=1):
        new_name = f"{idx:0{pad_width}d}.jpg"
        tasks.append((Path(row.path), out_dir / new_name))
        records.append({"filename": new_name, "label": int(row.label)})

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(tqdm(ex.map(lambda t: save_rgb_jpeg(t[0], t[1]), tasks), total=len(tasks), desc="Exporting"))

    csv_path = out_dir / "labels.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    print(f"Exported {len(records):,} images + labels.csv -> {out_dir}/")


# --- Main ---

def run_analysis(
    data_dir: Path,
    fmt: str,
    labels_csv: Path | None,
    out_dir: Path,
    check_images: bool,
    unified_export: bool,
    only_reject: bool,
    workers: int,
) -> None:
    print(f"Scanning {data_dir} using format='{fmt}'...")
    df = load_records(data_dir, fmt, labels_csv)
    if df.empty:
        print(f"[!] No supported images found in {data_dir}")
        return

    # Map unique raw labels once instead of running regex on every row
    label_map = {lbl: map_to_target_id(lbl) for lbl in df["raw_label"].unique()}
    df["label"] = df["raw_label"].map(label_map)
    print_summary(df)

    clean_df = None
    if check_images:
        clean_df = audit_images(df, workers=workers)
        save_contact_sheet(clean_df, out_path=out_dir / "contact_sheet.jpg")

    if unified_export:
        if clean_df is None:
            clean_df = audit_images(df, workers=workers)
        export_unified(clean_df, out_dir=out_dir / "processed", only_reject=only_reject, workers=workers)


def main() -> None:
    args = parse_args()
    run_analysis(
        data_dir=args.data_dir,
        fmt=args.format,
        labels_csv=args.labels_csv,
        out_dir=args.out_dir,
        check_images=args.check_images,
        unified_export=args.unified_export,
        only_reject=args.only_reject,
        workers=WORKERS,
    )


if __name__ == "__main__":
    main()