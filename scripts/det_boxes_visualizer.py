
import math
import random
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

from inference import CLASSES
from src.utils import load_imgs_from_path_in_array
from src.Computer_vision_YOLO import detect_animal_on_img, crop_and_organize_on_img, detect_animals, crop_and_organize, save_boxes
from src.models import get_device

BOX_COLORS = ["lime", "cyan", "magenta", "yellow", "orange", "red", "deepskyblue", "springgreen", "hotpink", "gold"]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detector Boxes Visualizer")

    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with images")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_output/boxes_grid.png"))
    parser.add_argument("--grid-size", type=int, default=4, help="Grid size eg 4x4")
    parser.add_argument("--use-detector", action="store_true", help="Enable Detector, creates det-box-file csv")
    parser.add_argument("--det-box-count", type=int, default=1, help="amount of boxes")
    parser.add_argument("--det-box-file", type=Path, default="boxes.csv", help="e.g. boxes.csv, same name in train/ and val/")
     
    return parser.parse_args()


def draw_box_on_image(
    img,
    box: tuple[float, float, float, float],  # (x1, y1, x2, y2) in pixels
    label: str = "",
    color: str = "lime",
    width: int = 4,
) -> Image.Image:
    """Loads an image, draws a bounding box + optional text label, and returns a PIL Image."""
    is_numpy = isinstance(img, np.ndarray)
    if is_numpy:
        img = Image.fromarray(img)
    else:
        img = img.copy()

    draw = ImageDraw.Draw(img)

    draw.rectangle(box, outline=color, width=width)

    if label:
        font = ImageFont.load_default(size=24)
        _, _, w, h = draw.textbbox((0, 0), str(label), font=font)
        text_y = max(0, box[1] - h - 10)
        draw.rectangle([box[0], text_y, box[0] + w + 12, text_y + h + 10], fill=color)
        draw.text((box[0] + 6, text_y + 2), str(label), fill="black", font=font)

    return img


def save_imageGrid(
    images: list[Image.Image],
    out_path: str | Path = "grid.png",
    cols: int = 4,
) -> None:
    """Arranges a list of PIL Images into a grid and saves it to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    n = len(images)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() if n > 1 else [axes]

    for idx, ax in enumerate(axes):
        if idx < n:
            ax.imshow(images[idx])
        ax.axis("off")  # Hide axis ticks and empty subplot frames

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    

def run_visualizer(
    data_dir: Path,
    out_dir: Path,
    grid_size: int,
    use_detector: bool,
    det_box_count: int,
    det_box_file: Path,
) -> None:
    device = get_device()
    image_list, filenames = load_imgs_from_path_in_array(data_dir)
    images_with_box = []

    if use_detector:
        print("Running all images through detector. Please wait ...")
        detected_boxes_list = detect_animals(image_list, device, det_box_count)
        sorted_boxes = crop_and_organize(detected_boxes_list)
        save_boxes(sorted_boxes, filenames, data_dir / det_box_file)

    df = pd.read_csv(data_dir / "labels.csv") # filename, label
    
    print("Creating img grid. Please wait ...")
    sample_indices = random.sample(range(len(image_list)), k=min(grid_size**2, len(image_list)))
    for idx in sample_indices:
        row = df[df["filename"] == filenames[idx]]
        label = str(row["label"].iloc[0]) if not row.empty else None

        result_boxes = detect_animal_on_img(image_list[idx], device, 1)[0]
        sorted_boxes = crop_and_organize_on_img(result_boxes)
        for box in sorted_boxes: 
            if len(box) == 0:
                images_with_box.append(image_list[idx])
            for j in range(len(box)):
                cords = box[j].xyxy[0].int().tolist()
                images_with_box.append(draw_box_on_image(image_list[idx], cords, label=label, color=BOX_COLORS[j]))

    save_imageGrid(images_with_box, out_dir)
    print(f"Finished. Safed to {out_dir}")



def main() -> None:
    args = parse_args()
    run_visualizer(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        grid_size=args.grid_size,
        use_detector=args.use_detector,
        det_box_count=args.det_box_count,
        det_box_file=args.det_box_file,
    )


if __name__ == "__main__":
    main()