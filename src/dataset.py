# Dataset + DataLoader


# 1. load picture
# 2. crop to size 224x224 pixels for models with antialiasing with BICUBIC
# -> 3 methods of cropping: 
# --> resize directly go 224x224, but: strech/squash proportions matter
# --> resize short side to 224, then crop in center, but: may cut of ears, tail
# this: --> pad to square and tehn resize, but: pixel wasted on padding. 

# 3. create Dataset class
# -> convert to Tensor
# -> Normalize to [-1,1] for each colour channel
# 4. create Data Loader with batch size 32
# 5. change label -1 to 20 so that the entropy loss works? -> YIMIN? 



#toDo: canlculate mean of pictures and fill padding with the mean
# -> pretrained ResNet
# -> scratch model mit eigenen Werten? 




from PIL import Image
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from pic_preprocessing import crop_center, padding_resize, CROP_SIZE, NORM_MEAN, NORM_STD


#resize all images in validation dataset to 224x224
path_to_CVDL_val_img = Path('/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images')
pics = sorted(path_to_CVDL_val_img.glob('*.jpg'))

path_to_mini_train = Path('/Users/florentine/git-Repos/dataset_mini/train')
path_to_mini_val = Path('/Users/florentine/git-Repos/dataset_mini/val')


# for image in pics[:5]: 
#     result = crop_center(image)
#     print(image.name, result.size)

# #plot pictures padded
# plt.figure(figsize=(15, 6))
# for i, image in enumerate(pics[:5]):
#     original = Image.open(image)
#     padded = crop_center(image)

#     plt.subplot(2, 5, i + 1)          #original pictures 
#     plt.imshow(original)
#     plt.title(f"{image.name}\n{original.size}")
#     plt.axis("off")

#     plt.subplot(2, 5, i + 6)          #padded pictures
#     plt.imshow(padded)
#     plt.title(f"padded\n{padded.size}")
#     plt.axis("off")
# plt.tight_layout()
# plt.show()


#DataLoader
path_to_data = '/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images/'


class AnimalDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for the cat/dog breed images of the Animal Recognition Challenge.

    Expects a folder that contains the images and a ``labels.csv`` file with the
    columns ``filename`` and ``label`` (the same format as the official
    validation set read by ``inference.py``). Images are loaded lazily, one at a
    time, when they are requested, so the whole dataset never has to fit into
    memory.
    Each image is resized to a square of CROP_SIZE x CROP_SIZE pixels with
    ``padding_resize`` (aspect ratio kept, shorter side padded) and converted
    to a tensor.

    Args:
        data_folder (str or pathlib.Path): Folder with the images and labels.csv.

    Example:
        >>> ds = AnimalDataset("data/output/mini/val")
        >>> image, label = ds[0]
        >>> image.shape
        torch.Size([3, 224, 224])
    """

    def __init__(self, data_folder):
        #set path-object with folder pathway
        self.data_folder = Path(data_folder)
        #save filename and label as dataframe
        self.labels_df = pd.read_csv(f'{self.data_folder}/labels.csv')
            
    def __getitem__(self, idx):
        """Load, resize and convert the image at position ``idx``.

        Args:
            idx (int): Row index in labels.csv.

        Returns:
            tuple:
                - torch.Tensor: Image of shape (3, CROP_SIZE, CROP_SIZE),
                  float values in [-1, 1].
                - int: Class label as stored in labels.csv, in {-1, 0, ..., 19}
                  (-1 = no target breed).
        """
        #get picture and label from .csv
        filename = self.labels_df.iloc[idx]['filename']
        label = self.labels_df.iloc[idx]['label']

        path_to_pic = self.data_folder / filename

        #Flavios Detector hier anwenden
    
        resized_img = padding_resize(path_to_pic) #resize image to 224x224
        img_tensor = transforms.ToTensor() (resized_img) #transform to tensor

        #normalisation to -1,1 
        norm_tensor = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)(img_tensor)

        return norm_tensor, label
    
    def __len__(self):
        """Return the number of images in the dataset (= rows in labels.csv)."""
        return len(self.labels_df)

print('AnimalDataset test')
ds = AnimalDataset(path_to_data)
bild, label = ds[0]
print(bild.shape, label)
print('Normalisation test')
print(bild.min(), bild.max())



#Dataloader
#takes dataset (from class above) and makes batches size 32 out of it
train_data = AnimalDataset(path_to_mini_train)
val_data = AnimalDataset(path_to_mini_val)
train_loader = DataLoader(dataset=train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(dataset=val_data, batch_size=32, shuffle=False)

#see if batch size of samples is correct (should be 32)
print('data_loader: see if batch size of samples is correct (should be 32)')
images, labels = next(iter(train_loader))
print(images.shape, images.dtype)   #[32,3,224,224] -> 32 pictures in a batch, size equal
print(labels.shape, labels.dtype)   # 32 labels per batch 




