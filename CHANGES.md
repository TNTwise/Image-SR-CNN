# Changes from the Original Repository

This document describes the implemented changes relative to `origin/main`
(the original `bacd8ac` state). It distinguishes the `srcnn` branch state
(`d220824`) from later uncommitted working-tree changes.

## Architecture changes

The training entry point already supported three selectable architectures,
and remains model-selected through `ModelEnum` in `hyperparameters.py`.

- **SRCNN**: the original three-stage convolutional network remains available
  as `archs/srcnn.py`: `3 -> 64` channels with a 9x9 convolution, `64 -> 32`
  with a 1x1 convolution, and `32 -> 3` with a 5x5 reconstruction convolution.
  ReLU is applied after the first two convolutions, and no learned upsampling
  is used; SRCNN consumes the bicubically enlarged input.
- **SRCNN 128**: `archs/srcnn_128.py` is an alternate, deeper SRCNN variant
  with five convolutions: `3 -> 64 -> 128 -> 64 -> 32 -> 3`, using 9x9,
  5x5, 1x1, 5x5, and 9x9 kernels. It is an available source variant, but is
  not selected by the model enum or `train.py`.
- **SPAN**: `archs/span.py` implements the Swift Parameter-free Attention
  Network. It uses a 48-channel Conv3XC stem, six SPAB blocks, sigmoid
  attention, SiLU/LeakyReLU activations, concatenated multi-stage features,
  and an output PixelShuffle block. Conv3XC also prepares a collapsed 3x3
  convolution for evaluation. This is now the configured default model.
- **FDAT**: `archs/fdat.py` implements a dual-attention transformer. It has
  alternating spatial-window and channel-attention residual blocks, AIM
  feature fusion, simplified FFNs, residual groups, an embedding
  convolution, and a configurable 2/3/4x upsampler; the default upsampler
  type is transpose convolution. It remains selectable through `ModelEnum`.

No architecture-file implementation was changed between `origin/main` and the
tip of the `srcnn` branch. SPAN remains the configured model, and the notable
implementation addition is SPAN-based inference.

## Training changes

- The configured model remains **SPAN**, matching the original `origin/main`
  configuration.
- The configured training batch size has been restored to the original
  **32**.
- The patch size has been restored to the original **32**; patch stride
  remains 14.
- The learning rate has been restored to the original **0.0001**.
- The default scale factor, epoch count, test batch size, validation interval,
  checkpoint interval, patch display setting, and random seed remain 2x,
  100, 1, 500, 10 epochs, disabled, and 42 respectively.
- Training remains Adam/AdamW-based and uses RGB T91 patches with T91 high-
  resolution labels. Training and validation loaders shuffle only the training
  loader, and validation is batch size 1.
- The training loop reports and plots per-sample-averaged loss and batch PSNR,
  saves full checkpoints every configured interval, saves state-dict snapshots
  every epoch, and writes validation reconstructions every configured interval.
- Spatial dimensions are aligned between model output and label; outputs and
  labels are cropped to their common dimensions, and the training script raises
  an error if dimensions differ by more than one pixel.
- Resume/checkpoint loading uses `weights_only=False` for compatibility with
  checkpoint dictionaries that contain optimizer state, loss objects, and
  model state.
- PSNR plot output filenames now include the selected model name, for example
  `span_psnr.png`, instead of always writing `psnr.png`.

### Current working-tree training change

The current uncommitted edit in
`srcnn-demo-commented/implementation/train.py` also changes:

- the optimizer from **Adam** to **AdamW**;
- the reconstruction criterion from **MSELoss** to **L1Loss**.

These are not committed in the `srcnn` branch tip.

## Hyperparameter experiment history

The committed branch experiments progressed as follows:

1. The patch size was changed from 32 to 64.
2. The training batch size was raised to 128.
3. The batch size was reduced to 8.
4. The final committed experiment increased the batch size to 64 and reduced
   the learning rate to `1e-6`.

The working hyperparameters have subsequently been restored to the original
values: batch size 32, patch size 32, and learning rate `1e-4`.

The recorded SPAN result is 34.5 dB training PSNR and 29.5 dB validation PSNR
from 100 epochs with patch size 64, batch size 8, and learning rate `1e-4`.
The graph PNG in `result_graphs/` corresponds to a later batch-128,
patch-64, learning-rate-`1e-6` experiment name; it is an output artifact, not
an independent architecture change.

## Data preparation changes

- Patch generation now verifies that input images exist.
- Before regeneration, existing PNGs in both the high-resolution and low-
  resolution patch directories are deleted. This prevents old patch-size
  outputs from being mixed with a newly generated patch set.
- SRCNN patches are bicubically downscaled and then bicubically restored to
  the original patch size. SPAN and FDAT retain the true low-resolution patch
  dimensions, because they contain learned upsampling.
- The README now documents patch cleanup and regeneration behavior.

## Inference and I/O changes

- The original inference script hardcoded a SRCNN model and checkpoint and
  wrote a BGR OpenCV image.
- It was replaced with a SPAN inference script that supports `--weights`,
  `--image`, `--output`, and `--scale`.
- It automatically uses CUDA when available, loads state-dict or checkpoint
  dictionaries, performs normalized RGB tensor inference, and saves a clamped
  RGB PNG.
- Default inference uses the packaged `baboon_downscaled.png` input and
  `outputs/model.pth` state-dict checkpoint.
- The old hardcoded `scripts/out.png` was removed from the branch; the script
  now creates its requested output path.