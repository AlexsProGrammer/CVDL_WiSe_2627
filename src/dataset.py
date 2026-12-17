"""Dataset + DataLoaders for the animal recognition challenge (20 cat/dog breeds + reject class).

Input files (per split folder train/ or val/, created by scripts/build_dataset.py):
    labels.csv      columns: filename, label
                    one row per image, label in {-1, 0, ..., 19} (-1 = reject class / no target breed)
    <det_box_file>  optional csv from the YOLO detector (save_boxes in src/Computer_vision_YOLO.py),
                    columns: filename, x1, y1, x2, y2
                    one row per image: the largest cat/dog box in absolute pixel coordinates,
                    (x1, y1) = top left corner, (x2, y2) = bottom right corner;
                    x1..y2 are empty if no cat/dog was detected

What AnimalDataset does:
    __init__:    reads labels.csv and, if det_box_file is given, merges the box coordinates
                 to the labels via the column 'filename' (left join: every image from labels.csv
                 is kept, images without a box get NaN as coordinates)
    __getitem__: per image
        1. open the image as RGB (always 3 colour channels, also for greyscale/RGBA images)
        2. crop it to the detector box + CROP_MARGIN (crop_box in pic_preprocessing.py);
           the whole image is used if no det_box_file was given or no box was found
        3. resize the longer side to CROP_SIZE (224) with BICUBIC resampling (anti-aliasing)
           and pad the shorter side to a square with the mean colour of the chosen
           normalisation (padding_resize in pic_preprocessing.py)
        4. convert to a float tensor of shape (3, 224, 224) with values in [0, 1] (ToTensor)
        5. normalise per colour channel ('simple' or 'imagenet', see NORMALIZATION_VALUES)
        -> returns (image tensor, label); the label is returned unchanged from labels.csv
           (the mapping -1 -> 20 for the loss is not done here, but in scripts/train.py)

get_dataloaders() builds the train and val DataLoaders used in scripts/train.py.
"""

from PIL import Image
import pandas as pd
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from pathlib import Path

from src.pic_preprocessing import padding_resize, crop_box, NORMALIZATION_VALUES


# Expected structure of ONE split folder (train/ or val/), as written by scripts/build_dataset.py:
#   <split_folder>/
#       00001.jpg, 00002.jpg, ...
#       labels.csv          columns: filename, label   (label in {-1, 0, ..., 19})
#       <det_box_file>.csv  optional, columns: filename, x1, y1, x2, y2 (from the YOLO detector)


class AnimalDataset(torch.utils.data.Dataset):
    """Dataset for one split folder (train/ or val/): returns (image tensor, label) per image.

    Every image gets the same fixed preprocessing (crop to detector box -> padding_resize
    -> ToTensor -> Normalize), for train and val alike.
    #TODO Augmentation (random changes like flipping) is not implemented yet. If it is added, 
    # only the train dataset should use it, so AnimalDataset then needs an option to 
    # turn it on for train and off for val.
    """

    def __init__(self, data_folder, det_box_file=None, norm='imagenet'):
        """
        Args:
            data_folder (str or Path): folder with the images and labels.csv
            det_box_file (str, optional): name of the csv with the detector boxes in data_folder
                (columns: filename, x1, y1, x2, y2). If None, the whole images are used.
                Empty box (detector did not detect cat/dog) -> whole image is taken.
            norm (str, optional): normalisation, 'simple' or 'imagenet' (see NORMALIZATION_VALUES).
                Defaults to 'imagenet'.
        """
        self.data_folder = Path(data_folder)
        self.labels_df = pd.read_csv(self.data_folder / 'labels.csv')
        self.used_detector = det_box_file is not None #TRUE if Detector was used and coordinates are there
        self.mean, self.std, self.padding_colour = NORMALIZATION_VALUES[norm]


        #if detector was used on the pictures: add box coordinates to the table
        if self.used_detector:
            boxes_df = pd.read_csv(self.data_folder / det_box_file)

            #how='left': keeps all images from labels.csv, so coordinates are added to df, labels are unchanged
            #no box detected: writes NaN in x1, y1, x2, y2 (-> whole image is used later)
            #TODO: remove Images without boxes? - No not for Training, cause we want to train on -1 images as well
            self.labels_df = pd.merge(self.labels_df, boxes_df, on='filename', how='left')
        
    def __getitem__(self, idx):
        """Load, crop, resize and convert the image at position ``idx``.

        Args:
            idx (int): Row index in labels.csv.

        Returns:
            tuple:
                - torch.Tensor: Image of shape (3, IMAGE_SIZE, IMAGE_SIZE),
                  normalised with the chosen norm ('simple': [-1, 1], 'imagenet': ca. [-2.1, 2.6]).
                - int: Class label as stored in labels.csv, in {-1, 0, ..., 19}
                  (-1 = no target breed).
        """

        #get picture and label (at idx) from .csv
        row = self.labels_df.iloc[idx]
        filename = row['filename']
        label = row['label']

        img = Image.open(self.data_folder / filename).convert('RGB') #open picture at row idx, always 3 colour channels

        #crop picture to detector box x1 -> x2 and y1 -> y2 
        if not self.used_detector or pd.isna(row['x1']):    #either no detector used or no box found for this picture
            crop_img = img #if no coordinates: take whole picture
        else: 
            crop_img = crop_box(img, (row['x1'] , row['y1'], row['x2'], row['y2']))

        #resize to 224x224, padding colour depending on normalization values
        resized_img = padding_resize(crop_img, padding_colour=self.padding_colour)

        #toTensor
        img_tensor = transforms.ToTensor() (resized_img) #transform to tensor

        #normalisation (depending on which Normalization Values are chosen)
        norm_tensor = transforms.Normalize(mean=self.mean, std=self.std)(img_tensor)

        return norm_tensor, label
    
    def __len__(self):
        """Return the number of images in the dataset (= rows in labels.csv)."""
        return len(self.labels_df)


def get_dataloaders(data_folder, batch_size, det_box_file=None, seed=None, norm='imagenet'):
    """Create the train and val DataLoader for training of our model.

    Expects the folder structure created by build_dataset.py:
        data_folder/
            train/  images + labels.csv (+ det_box_file)
            val/    images + labels.csv (+ det_box_file)

    Args:
        data_folder (str or Path): folder with the subfolders train/ and val/
        batch_size (int): number of images per batch (we want 32)
        det_box_file (str, optional): name of the csv with the detector boxes,
            must have the same name in train/ and val/ (e.g. 'boxes.csv').
            If None, the whole images are used.
        seed (int, optional): seed for the shuffling of the train loader.
            Same seed -> same order of the images in every epoch -> reproducible runs.
            If None, the order is random every time.
        norm (str, optional): normalisation for train and val, 'simple' or 'imagenet'.
            Defaults to 'imagenet'.

    Returns:
        tuple: (train_loader, val_loader)
            - train_loader: shuffled every epoch
            - val_loader: fixed order
            Each batch: images (batch_size, 3, 224, 224), labels (batch_size,) in {-1, 0, ..., 19}
    """
    train_data = AnimalDataset(Path(data_folder)/'train', det_box_file, norm=norm)
    val_data = AnimalDataset(Path(data_folder)/'val', det_box_file, norm=norm)
    # own random generator for the shuffling, so the image order only depends on the seed
    # (also seeds the 6 worker threads, so loading stays reproducible with num_workers > 0)
    shuffle_generator = None
    if seed is not None:
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(seed)

    train_loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, generator=shuffle_generator, num_workers=6, persistent_workers=True, pin_memory=True) # num_workers = Parallel Thread  |  persistent_workers = keeps worker threads between epochs alive  |  pin_memory = speical RAM section so GPU can copy through PCI files faster
    val_loader = DataLoader(dataset=val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
