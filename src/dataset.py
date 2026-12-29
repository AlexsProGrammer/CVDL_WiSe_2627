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
        2b. only if augment=True (train split): random brightness/contrast change, random
           horizontal flip and random small rotation (see the AUG_ constants below)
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
from src.models.common import SPECIES_LABELS


# --- Data augmentation (only for the train split, switched on with augment=True) ---
# Augmentation = every train image is changed a little bit at random each time it is loaded,
# so the model never sees exactly the same image twice and cannot simply memorise the train set.
# The values below are common starting values (they cannot be derived from our data),
# so they are named here at the top: change them in this one place to test other settings.
AUG_FLIP_PROB = 0.5         # probability of mirroring an image left-right;
                            # a mirrored cat/dog is still the same breed
AUG_ROTATION_DEGREES = 15   # the image is tilted by a random angle in [-15, +15] degrees, like a photo
                            # taken with a slightly tilted phone; bigger angles would create animals
                            # lying on their side, which do not appear in the val and test images
AUG_BRIGHTNESS = 0.2        # brightness is multiplied by a random factor in [0.8, 1.2] (darker / brighter light)
AUG_CONTRAST = 0.2          # contrast is multiplied by a random factor in [0.8, 1.2] (different cameras)
# Saturation and hue are NOT changed on purpose: the fur colour is a breed feature
# (e.g. black Bombay, white Samoyed), so changing colours could turn one breed into another.


# Expected structure of ONE split folder (train/ or val/), as written by scripts/build_dataset.py:
#   <split_folder>/
#       00001.jpg, 00002.jpg, ...
#       labels.csv          columns: filename, label   (label in {-1, 0, ..., 19})
#       <det_box_file>.csv  optional, columns: filename, x1, y1, x2, y2, cls (from the YOLO detector;
#                           cls = cat / dog, what the detector saw; missing in older files)


class AnimalDataset(torch.utils.data.Dataset):
    """Dataset for one split folder (train/ or val/): returns (image tensor, label) per image.

    Every image gets the same fixed preprocessing (crop to detector box -> padding_resize
    -> ToTensor -> Normalize), for train and val alike.
    With augment=True the cropped image is additionally changed at random (brightness/contrast,
    horizontal flip, small rotation) before the padding. This is only meant for the train split:
    get_dataloaders() can switch it on for train and never switches it on for val, so the
    validation images always stay the same and the scores stay comparable.
    With species='cat' or species='dog' only the images for one species are kept (for the
    "two separate models" experiment): the breeds of that species (chosen by their label) and
    the reject images where the detector saw that species (column 'cls' in the boxes csv).
    """

    def __init__(self, data_folder, det_box_file=None, norm='imagenet', augment=False, species=None):
        """
        Args:
            data_folder (str or Path): folder with the images and labels.csv
            det_box_file (str, optional): name of the csv with the detector boxes in data_folder
                (columns: filename, x1, y1, x2, y2). If None, the whole images are used.
                Empty box (detector did not detect cat/dog) -> whole image is taken.
            norm (str, optional): normalisation, 'simple' or 'imagenet' (see NORMALIZATION_VALUES).
                Defaults to 'imagenet'.
            augment (bool, optional): if True, the random data augmentation is applied to every
                image (brightness/contrast, horizontal flip, small rotation). Only use it for
                the train split. Defaults to False.
            species (str, optional): 'cat' or 'dog' keeps only the images for this species:
                its breeds (cat breeds = labels 0..9, dog breeds = labels 10..19) and the
                reject images (label -1) where the detector saw this species. Needs a
                det_box_file with the column 'cls'. If None, all images are used.
                Defaults to None.
        """
        self.data_folder = Path(data_folder)
        self.labels_df = pd.read_csv(self.data_folder / 'labels.csv')
        self.used_detector = det_box_file is not None #TRUE if Detector was used and coordinates are there
        self.mean, self.std, self.padding_colour = NORMALIZATION_VALUES[norm]

        # Data augmentation: the random transforms are built once here and applied in __getitem__.
        # The order matters:
        #   1. ColorJitter first, so only real image pixels get brighter/darker
        #   2. RandomHorizontalFlip
        #   3. RandomRotation last: the empty corners that appear after rotating are filled with the
        #      padding colour, so they look exactly like the padding that is added afterwards
        #      (after the normalisation both are ~0 = neutral for the model)
        self.augment = augment
        self.augmentation = None
        if self.augment:
            self.augmentation = transforms.Compose([
                transforms.ColorJitter(brightness=AUG_BRIGHTNESS, contrast=AUG_CONTRAST),
                transforms.RandomHorizontalFlip(p=AUG_FLIP_PROB),
                transforms.RandomRotation(
                    degrees=AUG_ROTATION_DEGREES,
                    interpolation=transforms.InterpolationMode.BILINEAR, # smooth edges instead of pixel steps
                    fill=self.padding_colour,
                ),
            ])


        #if detector was used on the pictures: add box coordinates to the table
        if self.used_detector:
            boxes_df = pd.read_csv(self.data_folder / det_box_file)

            #how='left': keeps all images from labels.csv, so coordinates are added to df, labels are unchanged
            #no box detected: writes NaN in x1, y1, x2, y2 (-> whole image is used later)
            #TODO: remove Images without boxes? - No not for Training, cause we want to train on -1 images as well
            self.labels_df = pd.merge(self.labels_df, boxes_df, on='filename', how='left')

        # "Two separate models" experiment: keep only the images for one species ('cat' or 'dog').
        #   - breed images: chosen by their label (we know the species of every breed)
        #   - reject images (label -1): chosen by what the detector saw (column 'cls'), because
        #     their label does not tell us the species
        #   - reject images without a box are left out: at prediction time an image without a box
        #     is answered with -1 directly and never reaches a species model
        self.species = species
        if self.species is not None:
            if self.species not in SPECIES_LABELS:
                raise ValueError(f"species must be one of {list(SPECIES_LABELS)} or None, got '{self.species}'")
            if not self.used_detector or 'cls' not in self.labels_df.columns:
                raise ValueError(
                    "species needs a boxes csv with the column 'cls' (cat / dog). Create the boxes csv again "
                    "with the detector (scripts.train with --run-detector) and pass it with det_box_file."
                )
            is_breed_of_species = self.labels_df['label'].isin(SPECIES_LABELS[self.species])
            is_reject_of_species = (self.labels_df['label'] == -1) & (self.labels_df['cls'] == self.species)
            self.labels_df = self.labels_df[is_breed_of_species | is_reject_of_species].reset_index(drop=True)
        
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

        #data augmentation (only if augment=True): random changes on the cropped image,
        #BEFORE the padding, so the padding itself stays the clean padding colour
        if self.augment:
            crop_img = self.augmentation(crop_img)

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


def get_dataloaders(data_folder, batch_size, det_box_file=None, seed=None, norm='imagenet', augment=False, species=None):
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
        augment (bool, optional): if True, the train images get the random data augmentation
            (see the AUG_ constants at the top of this file). The val images are NEVER
            augmented, so the val scores of runs with and without augmentation can be
            compared. Defaults to False.
        species (str, optional): 'cat' or 'dog' -> train and val only contain the images for
            this species (see AnimalDataset). If None, all images are used. Defaults to None.

    Returns:
        tuple: (train_loader, val_loader)
            - train_loader: shuffled every epoch
            - val_loader: fixed order
            Each batch: images (batch_size, 3, 224, 224), labels (batch_size,) in {-1, 0, ..., 19}
    """
    train_data = AnimalDataset(Path(data_folder)/'train', det_box_file, norm=norm, augment=augment, species=species)
    val_data = AnimalDataset(Path(data_folder)/'val', det_box_file, norm=norm, augment=False, species=species) # val is never augmented
    # own random generator for the shuffling, so the image order only depends on the seed
    # (also seeds the 6 worker threads, so loading stays reproducible with num_workers > 0)
    shuffle_generator = None
    if seed is not None:
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(seed)

    train_loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, generator=shuffle_generator, num_workers=6, persistent_workers=True, pin_memory=True) # num_workers = Parallel Thread  |  persistent_workers = keeps worker threads between epochs alive  |  pin_memory = speical RAM section so GPU can copy through PCI files faster
    val_loader = DataLoader(dataset=val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
