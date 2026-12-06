# Dataset + DataLoader


# 1. get Detector Coordinates from csv (optional) and crop image to the box (TODO: margin 10%)
# 2. resize to 224x224 pixels for models with antialiasing with BICUBIC (functions in pic_preprocessing.py)
# -> 3 methods of cropping: 
# --> resize directly go 224x224, but: strech/squash proportions matter
# --> resize short side to 224, then crop in center, but: may cut of ears, tail
# this: --> resize long side to 224, then pad to square, but: pixel wasted on padding. 

# 3. create Dataset class
# -> convert to Tensor
# -> Normalize to [-1,1] for each colour channel
# 4. create Data Loader with batch size 32
# 5. change label -1 to 20 so that the CrossEntropyLoss works -> not here, Yimin's to_training_labels in the training loop? (ask team)



#TODO: fill padding with the mean colour (NORM_MEAN * 255) instead of black -> 0 after normalisation
#TODO: normalisation values
# -> pretrained ResNet: ImageNet mean/std
# -> scratch model mit eigenen Werten? 




from PIL import Image
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from pic_preprocessing import resize_center, padding_resize, CROP_SIZE, NORM_MEAN, NORM_STD, crop_box, CROP_MARGIN 



path_to_CVDL_val_img = Path('/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images')
path_to_mini_train = Path('/Users/florentine/git-Repos/dataset_mini/train')
path_to_mini_val = Path('/Users/florentine/git-Repos/dataset_mini/val')
path_to_coordinates = '/Users/florentine/git-Repos/Universität/AnimalRecognitionChallenge/images/test_boxes.csv'



# pics = sorted(path_to_CVDL_val_img.glob('*.jpg'))

# test_boxes = [
#     (300, 170, 475, 440),    # 0000.jpg (Label 17, Husky): linker Husky vorne, 175 x 270
#     (20, 20, 140, 120),      # 0001.jpg (Label -1, Geldautomat): kein Tier -> Beispiel-Crop, 120 x 100
#     (495, 300, 675, 405),    # 0002.jpg (Label 19, Rottweiler): schwarzer Hund hinter den Schafen, 180 x 105
#     (0, 130, 720, 1225),     # 0003.jpg (Label 11, Mops): füllt fast das ganze Bild, 720 x 1095
#     (110, 770, 275, 1015),   # 0004.jpg (Label -1, Gong): kleiner weißer Hund links am Rand, 165 x 245
# ]

# #plot pictures padded
# plt.figure(figsize=(15, 6))
# for i, (image, box) in enumerate(zip(pics[:5], test_boxes)):
#     original = Image.open(image).convert('RGB')
#     small = original.crop(box)
#     padded = padding_resize(small)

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


#structure folder: 
# data_folder 
#   all the images.jpg
#   labels.csv
#   boxes.csv (optional, any name: path is given with det_boxes)
class AnimalDataset(torch.utils.data.Dataset):

    def __init__(self, data_folder, det_boxes=None):
        """
        Args:
            data_folder (str or Path): folder with the images and labels.csv
            det_boxes (str or Path, optional): path to a csv with the detector boxes
                (columns: filename, x1, y1, x2, y2). If None, no detector is used and the
                whole image is used. Empty box (detector did not detect cat/dog) -> whole image.
        """
        self.data_folder = Path(data_folder)
        self.labels_df = pd.read_csv(self.data_folder / 'labels.csv')
        self.used_detector = det_boxes is not None #TRUE if Detector was used and coordinates are there

        #if detector was used on the pictures: add box coordinates to the table
        if self.used_detector:
            boxes_df = pd.read_csv(det_boxes)

            #how='left': keeps all images from labels.csv, so coordinates are added to df, labels are unchanged
            #no box detected: writes NaN in x1, y1, x2, y2 (-> whole image is used later)
            #TODO: remove Images without boxes? 
            self.labels_df = pd.merge(self.labels_df, boxes_df, on='filename', how='left')
        
    def __getitem__(self, idx):
        """Load, crop, resize and convert the image at position ``idx``.

        Args:
            idx (int): Row index in labels.csv.

        Returns:
            tuple:
                - torch.Tensor: Image of shape (3, CROP_SIZE, CROP_SIZE),
                  float values in [-1, 1].
                - int: Class label as stored in labels.csv, in {-1, 0, ..., 19}
                  (-1 = no target breed).
        """

        #get picture and label (at idx) from .csv
        row = self.labels_df.iloc[idx]
        filename = row['filename']
        label = row['label']

        img = Image.open(self.data_folder / filename).convert('RGB') #open picture at row idx, always 3 colour channels

        #crop picture to detector box x1 -> x2 and y1 -> y2 (TODO: add CROP_MARGIN)
        if not self.used_detector or pd.isna(row['x1']):    #either no detector used or no box found for this picture
            crop_img = img #if no coordinates: take whole picture
        else: 
            crop_img = crop_box(img, (row['x1'] , row['y1'], row['x2'], row['y2']))

        #resize to 224x224
        resized_img = padding_resize(crop_img)

        #toTensor
        img_tensor = transforms.ToTensor() (resized_img) #transform to tensor

        #normalisation to -1,1 
        norm_tensor = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)(img_tensor)

        return norm_tensor, label
    
    def __len__(self):
        """Return the number of images in the dataset (= rows in labels.csv)."""
        return len(self.labels_df)

print('AnimalDataset test')
ds = AnimalDataset(path_to_CVDL_val_img, path_to_coordinates)
bild, label = ds[0]
print(bild.shape, label)
print('Normalisation test')
print(bild.min(), bild.max())


#Dataloader
#takes dataset (from class above) and makes batches size 32 out of it
train_data = AnimalDataset(path_to_mini_train, path_to_coordinates)
val_data = AnimalDataset(path_to_mini_val, path_to_coordinates)
train_loader = DataLoader(dataset=train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(dataset=val_data, batch_size=32, shuffle=False)

#see if batch size of samples is correct (should be 32)
print('data_loader: see if batch size of samples is correct (should be 32)')
images, labels = next(iter(train_loader))
print(images.shape, images.dtype)   #[32,3,224,224] -> 32 pictures in a batch, size equal
print(labels.shape, labels.dtype)   # 32 labels per batch 

