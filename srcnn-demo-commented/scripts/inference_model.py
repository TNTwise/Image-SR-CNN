import torch
from PIL import Image
import cv2
import numpy as np

MODEL_PATH = "../outputs/model.pth"
IMAGE_PATH = "../datasets/Set14/LRbicx2/baboon.png"

import torch.nn as nn
import torch.nn.functional as F
class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, 9, 1, 2)
        self.conv2 = nn.Conv2d(64, 32, 1, 1, 2)
        self.conv3 = nn.Conv2d(32, 3, 5, 1, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        return x

SRCNN = SRCNN()

model = torch.load(MODEL_PATH)

SRCNN.load_state_dict(model)

image = Image.open(IMAGE_PATH).convert('RGB')
image = image.resize([image.width*2, image.height*2], resample=Image.Resampling.BICUBIC)
image = np.array(image, dtype=np.float32)
image /= 255.
image = image.transpose([2, 0, 1])

input_tensor = torch.tensor(image, dtype=torch.float)

SRCNN.eval()
with torch.no_grad():
    outputs = SRCNN(input_tensor.unsqueeze(0))

output_image = outputs.squeeze(0).cpu().numpy()
output_image = output_image.transpose(1, 2, 0)
output_image = np.clip(output_image * 255, 0, 255).astype(np.uint8)
output_image = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

cv2.imwrite("out.png", output_image)