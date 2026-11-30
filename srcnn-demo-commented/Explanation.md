# Vocab
* **Feature Depth**
	* Simply the number of channels an image tensor has. (B C H W), C is feature depth.
* **Patch Descriptors**
	* Small, local block of pixels. Ex: a 9x9 square around pixels. This is the output of a kernel, given an input 9x9 image.
* Receptive Field:
	* Region of the **original input** that can influence that a given value in a deeper layer.

SRCNN - A basic SR network.

I/O Flow: 
![[Pasted image 20261129172317.png]]
https://www.researchgate.net/figure/Architecture-of-the-superresolution-convolutional-neural-network-SRCNN-scheme-used-in_fig1_320479484

pytorch model:
```python
# Slides 64, 9x9 filters across the image. This captures edges, basic textures, and gradients.
# Stride 1 keeps the conv layer from downsampling
# Pads by 4 on every side. This makes it so the output image isnt cut off
# Shape change (B, 3, H, W) -> (B, 64, H, W)
# Instead of 3 channels, it has 64 number feature vector.
 self.model = nn.Sequential(
          nn.Conv2d(in_channels=3, out_channels=64, kernel_size=9, stride=1, padding=9//2),
# The ReLU activation layer
          nn.ReLU(),
# Takes in the 64 channels created by the output layer:
# (B, 64, H, W) -> (B, 32, H, W). This has a kernel size of 1, This is just to downsample to 32
          nn.Conv2d(in_channels=64, out_channels=32, kernel_size=1, stride=1, padding=0//2),
          nn.ReLU(),
          nn.Conv2d(in_channels=32, out_channels=3, kernel_size=5, stride=1, padding=5//2),
          nn.ReLU(),
        )
```

