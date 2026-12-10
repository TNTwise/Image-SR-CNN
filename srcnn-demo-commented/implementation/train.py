"""
The actual training script.
"""
# architectures
import archs.srcnn as srcnn
import archs.srcnn_128 as srcnn_128
import archs.span as span
import archs.fdat as fdat

import torch
import time
import torch.optim as optim
import torch.nn as nn
import os
import argparse
from tqdm import tqdm
from datasets import get_datasets, get_dataloaders
from utils import (
    save_model, save_model_state, 
    save_plot, save_validation_results
)
from psnr import psnr

from hyperparameters import (
    EPOCHS,
    LEARNING_RATE,
    MODEL,
    ModelEnum,
    RANDOM_SEED,
    SAVE_CHECKPOINT_INTERVAL,
    SAVE_VALIDATION_RESULTS,
    UPSCALE_FACTOR,
    VALIDATION_RESULTS_INTERVAL,
)

# Constants
TRAIN_LABEL_PATHS = '../datasets/t91_hr_patches'
TRAN_IMAGE_PATHS = '../datasets/t91_lr_patches'
VALID_LABEL_PATHS = '../input/test_hr'
VALID_IMAGE_PATHS = f'../input/test_bicubic_rgb_{UPSCALE_FACTOR}x'
os.makedirs('../outputs/valid_results', exist_ok=True)
os.makedirs('../outputs/models', exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    '-e', '--epochs', default=EPOCHS, type=int,
    help='number of epochs to train for'
)
parser.add_argument(
    '-w', '--weights', default=None,
    help='weights/checkpoint path to resume training'
)
args = vars(parser.parse_args())

epochs = args['epochs'] # Number of epochs to train the model for.
lr = LEARNING_RATE
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(RANDOM_SEED)

# Initialize the model.
print('Computation device: ', device)

# load appropriate model
print('loading model: ' + MODEL.__str__())

match MODEL:
    case ModelEnum.SRCNN:
        model = srcnn.SRCNN().to(device)
    case ModelEnum.SRCNN_FAT:
        model = srcnn_128.SRCNN().to(device)
    case ModelEnum.SPAN:
        model = span.SPAN(3,3, upscale=UPSCALE_FACTOR).to(device)
    case ModelEnum.FDAT:
        model = fdat.FDAT(num_in_ch=3, num_out_ch=3, scale=UPSCALE_FACTOR).to(device)
if args['weights'] is not None:
    print('Loading weights to resume training...')
    checkpoint = torch.load(args['weights'], weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
# Optimizer.
optimizer = optim.Adam(model.parameters(), lr=lr)
# Loss function. 
criterion = nn.MSELoss()
dataset_train, dataset_valid = get_datasets(
    TRAN_IMAGE_PATHS, TRAIN_LABEL_PATHS,
    VALID_IMAGE_PATHS, VALID_LABEL_PATHS
)
train_loader, valid_loader = get_dataloaders(dataset_train, dataset_valid)
print(f"Training samples: {len(dataset_train)}")
print(f"Validation samples: {len(dataset_valid)}")

def align_spatial_dimensions(outputs, label):
    output_height, output_width = outputs.shape[-2:]
    label_height, label_width = label.shape[-2:]
    if abs(output_height - label_height) > 1 or abs(output_width - label_width) > 1:
        raise ValueError(
            "Model output and label dimensions differ by more than one pixel: "
            f"{outputs.shape[-2:]} vs {label.shape[-2:]}"
        )
    height = min(output_height, label_height)
    width = min(output_width, label_width)
    return outputs[..., :height, :width], label[..., :height, :width]

def train(model, dataloader):
    model.train()
    running_loss = 0.0
    running_psnr = 0.0
    for bi, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        image_data = data[0].to(device)
        label = data[1].to(device)
        
        # Zero grad the optimizer.
        optimizer.zero_grad()
        outputs = model(image_data)
        outputs, label = align_spatial_dimensions(outputs, label)
        loss = criterion(outputs, label)
        # Backpropagation.
        loss.backward()
        # Update the parameters.
        optimizer.step()
        # Add loss of each item (total items in a batch = batch size).
        running_loss += loss.item() * image_data.size(0)
        # Calculate batch psnr (once every `batch_size` iterations).
        batch_psnr =  psnr(label, outputs)
        running_psnr += batch_psnr
    final_loss = running_loss/len(dataloader.dataset)
    final_psnr = running_psnr/len(dataloader)
    return final_loss, final_psnr
def validate(model, dataloader, epoch):
    model.eval()
    running_loss = 0.0
    running_psnr = 0.0
    with torch.no_grad():
        for bi, data in tqdm(enumerate(dataloader), total=len(dataloader)):
            image_data = data[0].to(device)
            label = data[1].to(device)
            
            outputs = model(image_data)
            outputs, label = align_spatial_dimensions(outputs, label)
            loss = criterion(outputs, label)
            # Add loss of each item (total items in a batch = batch size) .
            running_loss += loss.item() * image_data.size(0)
            # Calculate batch psnr (once every `batch_size` iterations).
            batch_psnr = psnr(label, outputs)
            running_psnr += batch_psnr
            # For saving the batch samples for the validation results
            # every 500 epochs.
            if SAVE_VALIDATION_RESULTS and (epoch % VALIDATION_RESULTS_INTERVAL) == 0:
                save_validation_results(outputs, epoch, bi)
    final_loss = running_loss/len(dataloader.dataset)
    final_psnr = running_psnr/len(dataloader)
    return final_loss, final_psnr


train_loss, val_loss = [], []
train_psnr, val_psnr = [], []
start = time.time()
for epoch in range(epochs):
    print(f"Epoch {epoch + 1} of {epochs}")
    train_epoch_loss, train_epoch_psnr = train(model, train_loader)
    val_epoch_loss, val_epoch_psnr = validate(model, valid_loader, epoch+1)
    print(f"Train PSNR: {train_epoch_psnr:.3f}")
    print(f"Val PSNR: {val_epoch_psnr:.3f}")
    train_loss.append(train_epoch_loss)
    train_psnr.append(train_epoch_psnr)
    val_loss.append(val_epoch_loss)
    val_psnr.append(val_epoch_psnr)
    
    # Save model with all information every 100 epochs. Can be used 
    # resuming training.
    if (epoch+1) % SAVE_CHECKPOINT_INTERVAL == 0:
        save_model(epoch, model, optimizer, criterion, epoch)
    # Save the model state dictionary only every epoch. Small size, 
    # can be used for inference.
    save_model_state(model, epoch)
    # Save the PSNR and loss plots every epoch.
    save_plot(train_loss, val_loss, train_psnr, val_psnr)
end = time.time()
print(f"Finished training in: {((end-start)/60):.3f} minutes") 