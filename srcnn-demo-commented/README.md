This is just a followed tutorial to get an understanding of CNN-SR training.
Example datasets: 
https://drive.google.com/drive/folders/1B3DJGQKB6eNdwuQIhdskA64qUuVKLZ9u

## Installation

Install `patchify` and `spandrel` separately, without dependencies:

```bash
python -m pip install patchify spandrel --no-deps
```

Then install the remaining requirements:

```bash
python -m pip install -r requirements.txt
```

## Training

Set the model and hyperparameters in `implementation/hyperparameters.py`.

The training script's `--epochs` option can still override the configured default.
When regenerating patches, `patchify_image.py` replaces existing PNG patches so
patches created with different `PATCH_SIZE` values are not mixed.

From the `implementation` directory, run:

```bash
python patchify_image.py

python bicubic.py --path ../datasets/Set14/original ../datasets/Set5/original --scale-factor 2x

python train.py --epochs 2500
```

## Inference

From the `srcnn-demo-commented` directory, run SPAN with the included sample
image and default checkpoint:

```bash
python scripts/inference_model.py
```

To select a trained state-dict checkpoint, input image, or output path, use
`--weights`, `--image`, and `--output`.

Resources:
https://debuggercafe.com/srcnn-implementation-in-pytorch-for-image-super-resolution/

https://arxiv.org/pdf/1501.00092v3

https://www.youtube.com/watch?v=s0i12tUcCb0&list=PLoEMreTa9CNl6RQNFrHnxNWzq3Byy8bAd