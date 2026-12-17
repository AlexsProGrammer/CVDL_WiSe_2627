#here you find the different functions for the preprocessing of 
#the pictures / the boxes from the detector.
#resize_center is currently not used in dataset.py: it is the alternative
#(cropping instead of padding), kept for comparison and for the report.



from PIL import Image
CROP_SIZE = 224 #output size of all pictures for the model (224x224)
CROP_MARGIN = 0.1 #extra border around the detector box, as fraction of box width/height (10 %)




#normalisation options: name -> (mean, std, padding colour) per colour channel (R, G, B)
#padding colour = mean * 255, so the padding becomes ≈ 0 after normalisation (neutral for the model)
#simple:   maps [0,1] to [-1,1]                       -> padding (128, 128, 128)
#imagenet: ImageNet statistics, maps [0,1] to ca. [-2.1, 2.6] -> padding (124, 116, 104), needed for pretrained models
NORMALIZATION_VALUES = {
    'simple':   ([0.5, 0.5, 0.5],       [0.5, 0.5, 0.5],       (128, 128, 128)),
    'imagenet': ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], (124, 116, 104)),
}


def crop_box(image, box, margin=CROP_MARGIN): 
    """Crop an image to a detector box, enlarged by a margin on every side.

    The margin is a fraction of the box width (left/right) and box height
    (top/bottom), so the crop keeps a bit of context around the animal
    (e.g. ears or tail). The enlarged box is clipped to the image borders.

    Args:
        image (PIL Image): Image to crop.
        box (tuple): Box coordinates (x1, y1, x2, y2) 
        margin (float): Fraction of the box size added on each side.
            Defaults to CROP_MARGIN (= 10 %)

    Returns:
        PIL.Image.Image: The cropped image (size depends on box and margin).
    """
    
    width, heigth = image.size
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    new_x1 = max(0, x1 - box_width * margin)
    new_x2 = min(width, x2 + box_width * margin)
    new_y1 = max(0, y1 - box_height * margin)
    new_y2 = min(heigth, y2 + box_height * margin)

    crop_image = image.crop((new_x1, new_y1, new_x2, new_y2))

    return crop_image


def resize_center(image, size=CROP_SIZE):
    """Resize an image so its shorter side equals size, then center-crop it to a square.

    The aspect ratio is preserved during resizing. Bicubic resampling is used,
    which smooths the image while downscaling (anti-aliasing). The longer side
    is then trimmed equally on both ends, so the central size x size
    region is kept.

    Args:
        image (PIL Image): Image or Detector Box to resize
        size (int, optional): Side length of the square output in pixels.
            Defaults to CROP_SIZE (224).

    Returns:
        PIL.Image.Image: The cropped image of size (size, size).

    Note:
        Parts of the longer side are discarded, which may cut off
        relevant regions near the image border (e.g. ears or tail).
    """

    width, height = image.size
    min_side = min(width, height) #shorter side becomes size, longer side gets cropped
    factor = size/min_side
    new_width, new_height = round(width*factor), round(height*factor)
    small_img = image.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    #cropping with coordinates (left, upper, right, lower), with right-left=size and lower-upper=size
    left_crop = int((new_width-size)/2)
    upper_crop = int((new_height-size)/2)
    crop_img = small_img.crop((left_crop, upper_crop, left_crop + size, upper_crop + size))
    return crop_img


def padding_resize(image, size=CROP_SIZE, padding_colour=NORMALIZATION_VALUES['imagenet'][2]):
    """Resize an image so its longer side equals size, then fill the shorter side with padding to a square.

    The aspect ratio is preserved, Bicubic resampling is used,
    which smooths the image while downscaling (anti-aliasing). Detector boxes that are
    smaller than size are upscaled, so that the longer side is size and the shorter side
    is padded. The resized picture is pasted in the center of a size x size picture
    filled with padding_colour.

    Args:
        image (PIL Image): Detector crop to resize
        size (int, optional): Side length of the square output in pixels.
            Defaults to CROP_SIZE (224).
        padding_colour (tuple, optional): RGB fill colour, should match the normalisation
            (see NORMALIZATION_VALUES). Defaults to the ImageNet mean colour (124, 116, 104).

    Returns:
        PIL.Image.Image: The padded image of size (size, size).

    """

    width, height = image.size
    long_side = max(width, height) #longer side becomes size, shorter side gets padded
    factor = size/long_side
    new_width, new_height = round(width*factor), round(height*factor)
    small_img = image.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    square = Image.new('RGB', (size, size), color=padding_colour) #creates coloured square to paste small_img in
    square.paste(small_img, ((size-new_width)//2, (size-new_height)//2)) #needs coordinates of top, left pixel    
    return square


