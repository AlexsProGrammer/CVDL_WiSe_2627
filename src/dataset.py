# Dataset + DataLoader


#data pipeline
# 1. load picture
# 2. crop to size 224x224 pixels for models
# -> 3 methods of cropping: 
# --> resize directly go 224x224, but: strech/squash proportions matter
# --> resize short side to 224, then crop in center, but: may cut of ears, tail
# --> pad to square and tehn resize, but: pixel wasted on padding. 
# anti aliasing
# convert to torch tensors


#antialiasing with BICUBIC

from PIL import Image
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


#crop all images in validation dataset to 224x224
path_to_val_img = Path('/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images')
pics = sorted(path_to_val_img.glob('*.jpg'))

CROP_SIZE = 224

def crop_center(image):
    """Resize an image so its shorter side equals CROP_SIZE, then center-crop it to a square.

    The aspect ratio is preserved during resizing. Bicubic resampling is used,
    which smooths the image while downscaling (anti-aliasing). The longer side
    is then trimmed equally on both ends, so the central CROP_SIZE x CROP_SIZE
    region is kept.

    Args:
        image (str or pathlib.Path): Path to the image file.

    Returns:
        PIL.Image.Image: The cropped image of size (CROP_SIZE, CROP_SIZE).

    Note:
        Parts of the longer side are discarded, which may cut off
        relevant regions near the image border (e.g. ears or tail).
    """

    img = Image.open(image)
    width, height = img.size
    min_side = min(width, height) #crop only longer side
    factor = CROP_SIZE/min_side
    new_width, new_height = round(width*factor), round(height*factor)
    small_img = img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    #cropping with coordinates (left, upper, right, down), with left-right=CROP_SIZE and upper-lower=CROP_SIZE
    left_crop = int((new_width-CROP_SIZE)/2)
    upper_crop = int((new_height-CROP_SIZE)/2)
    crop_img = small_img.crop((left_crop, upper_crop, left_crop + CROP_SIZE, upper_crop + CROP_SIZE))
    return crop_img
    
for image in pics[:5]: 
    result = crop_center(image)
    print(image.name, result.size)

#plot pictures cropped
plt.figure(figsize=(15, 6))
for i, image in enumerate(pics[:5]):
    original = Image.open(image)
    cropped = crop_center(image)

    plt.subplot(2, 5, i + 1)          #original pictures 
    plt.imshow(original)
    plt.title(f"{image.name}\n{original.size}")
    plt.axis("off")

    plt.subplot(2, 5, i + 6)          #cropped pictures
    plt.imshow(cropped)
    plt.title(f"cropped\n{cropped.size}")
    plt.axis("off")
plt.tight_layout()
plt.show()