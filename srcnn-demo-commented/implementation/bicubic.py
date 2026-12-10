"""
This is a script to generate a validation set.
All this copied from 
https://debuggercafe.com/srcnn-implementation-in-pytorch-for-image-super-resolution

"""
from PIL import Image
import glob as glob
import os
import argparse
from hyperparameters import MODEL, ModelEnum, UPSCALE_FACTOR

# Construct the argument parser and parse the command line arguments.
parser = argparse.ArgumentParser()
parser.add_argument('-p', '--path', default='../input/Set14/original', 
                    nargs='+',
                    help='path to the high-res images to convert to low-res')
parser.add_argument('-s', '--scale-factor', dest='scale_factor',
                    help='make low-res by how much factor', 
                    choices=['2x', '3x', '4x'],
                    default=f'{UPSCALE_FACTOR}x')
args = vars(parser.parse_args())

paths = args['path']
images = []
for path in paths:
    images.extend(glob.glob(f"{path}/*.png"))
print(len(images))
# Select scaling-factor and set up directories according to that.
scale = int(args['scale_factor'][:-1])
scale_factor = 1 / scale
save_path_lr = f'../input/test_bicubic_rgb_{scale}x'
save_path_hr = '../input/test_hr'
os.makedirs(save_path_lr, exist_ok=True)
os.makedirs(save_path_hr, exist_ok=True)
print(f"Scaling factor: {args['scale_factor']}")
print(f"Low resolution images save path: {save_path_lr}")
for image in images:
    orig_img = Image.open(image)
    image_name = image.split(os.path.sep)[-1]
    w, h = orig_img.size[:]
    print(f"Original image dimensions: {w}, {h}")
    orig_img.save(f"{save_path_hr}/{image_name}")
    image = orig_img.resize((int(w*scale_factor), int(h*scale_factor)), Image.BICUBIC)
    if MODEL in (ModelEnum.SRCNN, ModelEnum.SRCNN_FAT):
        # Upscale using BICUBIC. (only for SRCNN variants)
        image = image.resize((w, h), Image.BICUBIC)
    image.save(f"{save_path_lr}/{image_name}")