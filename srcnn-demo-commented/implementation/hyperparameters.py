
"""
This file contains the hyperparameters used for training and testing the SR models.

A few hints here since you will be modifying this:

Modify both Train batch size and Learning rate.

A high batch (128) and LR (.001) should be fine for SRCNN.
Those settings will cause many issues with SPAN and FDAT, since they are much larger models and their weights are more finicky.
A max batch size I would test on for those, is 64. The standard for most SR is usually 8/16.

If you see your PSNR fall off a cliff and go into the boiler room of hell, that is normal. 
You may restart training from the previous model using the --weights option in training. (from the model_checkpoint folder, not model_state)
That just means you should likely lower your TRAIN_BATCH_SIZE or LEARNING_RATE parameters.

Happy Training!
"""

from enum import Enum


class ModelEnum(Enum):
    SPAN = "SPAN"
    SRCNN = "SRCNN"
    SRCNN_FAT = "SRCNN_FAT"
    FDAT = "FDAT"


MODEL = ModelEnum.SRCNN
UPSCALE_FACTOR = 2

TRAIN_BATCH_SIZE = 128
TEST_BATCH_SIZE = 1
EPOCHS = 100
LEARNING_RATE = 0.001

PATCH_SIZE = 32
PATCH_STRIDE = 14
SHOW_PATCHES = False

SAVE_VALIDATION_RESULTS = True
VALIDATION_RESULTS_INTERVAL = 500
SAVE_CHECKPOINT_INTERVAL = 10 # (epochs) how often you want a model to save its checkpoint. Due to the instabaility of training SR models, we can do every 10 epoch

RANDOM_SEED = 42