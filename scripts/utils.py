# Shared Data Utilities
# Common helper functions used across analyser_eda.py and build_dataset.py

import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from inference import CLASSES, REJECT

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# --- Helpers ---

def label_name(label_id: int) -> str:
    """Converts integer label (-1..19) into a readable name for prints and tables."""
    return "REJECT(-1)" if label_id == REJECT else CLASSES[label_id]


def get_image_stats(path: Path, hash_size: int = 16) -> dict:
    """Opens an image safely, reads its size, and computes a resized grayscale hash.
    Note: Image.open() is lazy (only reads headers), so converting pixels catches corrupt files.
    """
    try:
        with Image.open(path) as img:
            # Apply EXIF orientation so phone photos are not stored sideways
            img = ImageOps.exif_transpose(img)
            w, h = img.width, img.height
            if w <= 0 or h <= 0:
                return {"ok": False, "width": 0, "height": 0, "area": 0, "img_hash": None, "error": "Zero dimension"}

            # Resize to 16x16 grayscale before hashing so resized/recompressed duplicates still match
            thumb = img.convert("L").resize((hash_size, hash_size))
            img_hash = hashlib.md5(thumb.tobytes()).hexdigest()
            return {"ok": True, "width": w, "height": h, "area": w * h, "img_hash": img_hash, "error": None}
    except Exception as e:
        return {"ok": False, "width": 0, "height": 0, "area": 0, "img_hash": None, "error": str(e)}


def save_rgb_jpeg(src_path: Path, dst_path: Path, quality: int = 95) -> None:
    """Loads an image, fixes EXIF rotation, forces 3-channel RGB, and saves as JPEG."""
    with Image.open(src_path) as img:
        # convert("RGB") drops alpha channels (RGBA PNGs) and expands grayscale so all training tensors have 3 channels
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.save(dst_path, format="JPEG", quality=quality)


def load_hierarchy_pool(data_dir: Path) -> pd.DataFrame:
    """Reads hierarchy.csv and combines all unified subfolder datasets into one DataFrame."""
    hierarchy_path = data_dir / "hierarchy.csv"
    if not hierarchy_path.exists():
        raise FileNotFoundError(f"Missing hierarchy.csv in {data_dir}")

    hierarchy_df = pd.read_csv(hierarchy_path)
    hierarchy_df["max_share"] = hierarchy_df["max_share"].fillna(1.0)  # Default: allow up to 100% of quota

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
        frames.append(df[["src_path", "filename", "label", "priority", "source", "max_share"]])

    return pd.concat(frames, ignore_index=True)
