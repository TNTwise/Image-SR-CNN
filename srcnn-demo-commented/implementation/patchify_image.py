"""
This is to break up the images into 32x32 images, created from a stride of 14 from the T91 dataset
Essentially, creates a very large dataset from few images.
Focusing more on feature detection to upscale, rather than recognizing a ton of patterns in data.
We break it up into HR patches and LR patches.
LR patches are downscaled with bicubic, and the upscaled with bicubic.
This is because SRCNN takes in the upscaled image, and does 1x shuffling of the pixels
"""
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import patchify
import numpy as np
import matplotlib.gridspec as gridspec
import glob as glob
import os
import cv2
from hyperparameters import (
    MODEL,
    ModelEnum,
    PATCH_SIZE,
    PATCH_STRIDE,
    SHOW_PATCHES,
    UPSCALE_FACTOR,
)


def show_patches(patches):
    plt.figure(figsize=(patches.shape[0], patches.shape[1]))
    gs = gridspec.GridSpec(patches.shape[0], patches.shape[1])
    gs.update(wspace=0.01, hspace=0.02)
    counter = 0
    for i in range(patches.shape[0]):
        for j in range(patches.shape[1]):
            ax = plt.subplot(gs[counter])
            plt.imshow(patches[i, j, 0, :, :, :])
            plt.axis('off')
            counter += 1
    plt.show()
def create_patches(
    input_paths, out_hr_path, out_lr_path,
):
    os.makedirs(out_hr_path, exist_ok=True)
    os.makedirs(out_lr_path, exist_ok=True)
    all_paths = []
    for input_path in input_paths:
        all_paths.extend(glob.glob(f"{input_path}/*"))
    if not all_paths:
        raise FileNotFoundError("No input images found to create patches.")

    for output_path in (out_hr_path, out_lr_path):
        for old_patch in glob.glob(f"{output_path}/*.png"):
            if os.path.isfile(old_patch):
                os.remove(old_patch)

    print(f"Creating patches for {len(all_paths)} images")
    for image_path in tqdm(all_paths, total=len(all_paths)):
        image = Image.open(image_path)
        image_name = image_path.split(os.path.sep)[-1].split('.')[0]
        w, h = image.size
        patches = patchify.patchify(
            np.array(image), (PATCH_SIZE, PATCH_SIZE, 3), PATCH_STRIDE
        )
        if SHOW_PATCHES:
            show_patches(patches)
        counter = 0
        for i in range(patches.shape[0]):
            for j in range(patches.shape[1]):
                counter += 1
                patch = patches[i, j, 0, :, :, :]
                patch = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
                cv2.imwrite(
                    f"{out_hr_path}/{image_name}_{counter}.png",
                    patch
                )
                # Convert to bicubic and save.
                h, w, _ = patch.shape
                image = cv2.resize(patch, (int(w/UPSCALE_FACTOR), int(h/UPSCALE_FACTOR)),
                                        interpolation=cv2.INTER_CUBIC)
                if MODEL in (ModelEnum.SRCNN, ModelEnum.SRCNN_FAT):
                    # Now upscale using BICUBIC. (ONLY IF SRCNN VARIANT)
                    image = cv2.resize(image, (w, h), 
                                            interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(
                    f"{out_lr_path}/{image_name}_{counter}.png",
                    image
                )


if __name__ == '__main__':
    create_patches(
        ['../datasets/T91'],
        '../datasets/t91_hr_patches',
        '../datasets/t91_lr_patches'
    )