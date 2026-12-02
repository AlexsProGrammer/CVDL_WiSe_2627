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

from pic_preprocessing import crop_center, padding_resize, CROP_SIZE


#resize all images in validation dataset to 224x224
path_to_val_img = Path('/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images')
pics = sorted(path_to_val_img.glob('*.jpg'))







    
for image in pics[:5]: 
    result = crop_center(image)
    print(image.name, result.size)

#plot pictures padded
plt.figure(figsize=(15, 6))
for i, image in enumerate(pics[:5]):
    original = Image.open(image)
    padded = crop_center(image)

    plt.subplot(2, 5, i + 1)          #original pictures 
    plt.imshow(original)
    plt.title(f"{image.name}\n{original.size}")
    plt.axis("off")

    plt.subplot(2, 5, i + 6)          #padded pictures
    plt.imshow(padded)
    plt.title(f"padded\n{padded.size}")
    plt.axis("off")
plt.tight_layout()
plt.show()


