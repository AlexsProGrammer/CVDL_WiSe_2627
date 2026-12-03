from PIL import Image
CROP_SIZE = 224

#mean for Normalisation
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]

def crop_center(image, size=CROP_SIZE):
    """Resize an image so its shorter side equals size, then center-crop it to a square.

    The aspect ratio is preserved during resizing. Bicubic resampling is used,
    which smooths the image while downscaling (anti-aliasing). The longer side
    is then trimmed equally on both ends, so the central size x size
    region is kept.

    Args:
        image (str or pathlib.Path): Path to the image file.
        size (int, optional): Side length of the square output in pixels.
            Defaults to CROP_SIZE (224).

    Returns:
        PIL.Image.Image: The cropped image of size (size, size).

    Note:
        Parts of the longer side are discarded, which may cut off
        relevant regions near the image border (e.g. ears or tail).
    """

    img = Image.open(image)
    width, height = img.size
    min_side = min(width, height) #crop only longer side
    factor = size/min_side
    new_width, new_height = round(width*factor), round(height*factor)
    small_img = img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    #cropping with coordinates (left, upper, right, down), with right-left=size and lower-upper=size
    left_crop = int((new_width-size)/2)
    upper_crop = int((new_height-size)/2)
    crop_img = small_img.crop((left_crop, upper_crop, left_crop + size, upper_crop + size))
    return crop_img


def padding_resize(image, size=CROP_SIZE):
    """Resize an image so its longer side equals size, then fill the shorter side with padding to a square.

    The aspect ratio is preserved during resizing. Bicubic resampling is used,
    which smooths the image while downscaling (anti-aliasing). The resized picture is 
    then pasted in the center of a size x size black picture, the smaller
    side is filled with padding.

    Args:
        image (str or pathlib.Path): Path to the image file.
        size (int, optional): Side length of the square output in pixels.
            Defaults to CROP_SIZE (224).

    Returns:
        PIL.Image.Image: The padded image of size (size, size).

    Note:
        The original picture will be smaller.
    """

    img = Image.open(image)
    width, height = img.size
    long_side = max(width, height) #longer side becomes size, shorter side gets padded
    factor = size/long_side
    new_width, new_height = round(width*factor), round(height*factor)
    small_img = img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
    square = Image.new('RGB', (size, size), color=(0,0,0,)) #creates black square to paste small_img in
    square.paste(small_img, ((size-new_width)//2, (size-new_height)//2)) #needs coordinates of top, left pixel    
    return square