
import math
import random
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

from src.utils import load_imgs_from_path_in_array
from src.Computer_vision_YOLO import detect_animal
from src.models import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset EDA & Label Auditor")

    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with images")
    parser.add_argument("--out-dir", type=Path, default=Path("eda_output"))
    parser.add_argument("--grid-size", type=int, default=4, help="Grid size eg 4x4")
    parser.add_argument("--use-detector", action="store_true", help="Enable Detector, creates det-box-file csv")
    parser.add_argument("--det-box-count", type=int, default=1, help="amount of boxes")
    parser.add_argument("--det-box-file", type=Path, required=True, default=None, help="e.g. boxes.csv, same name in train/ and val/")
     


def draw_box_on_image(
    img,
    box: tuple[float, float, float, float],  # (x1, y1, x2, y2) in pixels
    label: str = "",
    color: str = "lime",
    width: int = 4,
) -> Image.Image:
    """Loads an image, draws a bounding box + optional text label, and returns a PIL Image."""
    draw = ImageDraw.Draw(img)

    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    if label:
        # Draw a solid background tag behind the text so it's always readable
        font = ImageFont.load_default()
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        # Shift label inside the top edge if box touches the top of the image
        text_y = max(0, y1 - (text_bbox[3] - text_bbox[1]) - 4)
        bg_box = [x1, text_y, x1 + (text_bbox[2] - text_bbox[0]) + 6, text_y + (text_bbox[3] - text_bbox[1]) + 4]
        draw.rectangle(bg_box, fill=color)
        draw.text((x1 + 3, text_y + 2), label, fill="black", font=font)

    return img


def save_imageGrid(
    images: list[Image.Image],
    titles: list[str] | None = None,
    out_path: str | Path = "grid.png",
    cols: int = 4,
) -> None:
    """Arranges a list of PIL Images into a grid and saves it to disk."""
    n = len(images)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() if n > 1 else [axes]

    for idx, ax in enumerate(axes):
        if idx < n:
            ax.imshow(images[idx])
            if titles and idx < len(titles):
                ax.set_title(titles[idx], fontsize=10)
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
    
    for i in range(grid_size**2):
        idx = random.randint(1, len(image_list)+1)
        detect_animal(image_list[idx], device, 1)
        images_with_box = draw_box_on_image(image_list[idx], )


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