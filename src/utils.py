
from pathlib import Path
from PIL import Image
import numpy as np

valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_imgs_from_path_in_array(imgs_path: Path):
    image_list = []
    filenames = []

    for file_path in sorted(imgs_path.iterdir()):
        if file_path.suffix.lower() in valid_extensions:
            with Image.open(file_path) as img:
                # Keep original resolution, just ensure 3 RGB channels
                image_list.append(np.array(img.convert("RGB")))
                filenames.append(file_path.name)

    return image_list, filenames