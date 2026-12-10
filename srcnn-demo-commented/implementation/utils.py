"""
All these functions are copy-pasted from here:
https://debuggercafe.com/srcnn-implementation-in-pytorch-for-image-super-resolution/
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image
from hyperparameters import MODEL
plt.style.use('ggplot')




def save_plot(train_loss, val_loss, train_psnr, val_psnr):
    # Loss plots.
    plt.figure(figsize=(10, 7))
    plt.plot(train_loss, color='orange', label='train loss')
    plt.plot(val_loss, color='red', label='validataion loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('../outputs/loss.png')
    plt.close()
    # PSNR plots.
    plt.figure(figsize=(10, 7))
    plt.plot(train_psnr, color='green', label='train PSNR dB')
    plt.plot(val_psnr, color='blue', label='validataion PSNR dB')
    plt.xlabel('Epochs')
    plt.ylabel('PSNR (dB)')
    plt.legend()
    plt.savefig(f'../outputs/{MODEL.value.lower()}_psnr.png')
    plt.close()


def save_model_state(model, epoch):
    # save the model to disk
    print('Saving model...')
    torch.save(model.state_dict(), f'../outputs/model_state/model_{epoch}.pth')
    
def save_model(epochs, model, optimizer, criterion, epoch):
    """
    Function to save the trained model to disk.
    """
    # Remove the last model checkpoint if present.
    torch.save({
                'epoch': epochs+1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': criterion,
                }, f"../outputs/model_checkpoint/model_ckpt_{epoch}.pth")


def save_validation_results(outputs, epoch, batch_iter):
    """
    Function to save the validation reconstructed images.
    """
    save_image(
        outputs, 
        f"../outputs/valid_results/val_sr_{epoch}_{batch_iter}.png"
    )