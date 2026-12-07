import argparse
import torch
from PIL import Image
import cv2
import numpy as np

DEFAULT_MODEL_PATH = "../outputs/model.pth"
IMAGE_PATH = "../datasets/Set14/LRbicx2/baboon.png"

parser = argparse.ArgumentParser()
parser.add_argument(
    '-m', '--model', default=DEFAULT_MODEL_PATH, type=str,
    help='the path of the model to run'
)
parser.add_argument(
    '-a', '--arch', default="SPAN", type=str,
    help='the architecture of the model to run'
)
args = vars(parser.parse_args())
MODEL_PATH = args['model']

import sys
sys.path.append("../implementation")
import archs.fdat as fdat
import archs.span as span
import archs.srcnn as srcnn

model = ()

match args['arch']:
    case "SRCNN":
        model = srcnn.SRCNN()
    case "SPAN":
        model = span.SPAN(3, 3, upscale=2)
    case "FDAT":
        model = fdat.FDAT(num_in_ch=3, num_out_ch=3, scale=2)
    case a:
        raise Exception(f"unknowen architecture {a}, expected 'SRCNN', 'SPAN', or 'FDAT'")

model_path = torch.load(MODEL_PATH)

model.load_state_dict(model_path)

image = Image.open(IMAGE_PATH).convert('RGB')
if model == "SRCNN":
    image = image.resize([image.width*2, image.height*2], resample=Image.Resampling.BICUBIC)
image = np.array(image, dtype=np.float32)
image /= 255.
image = image.transpose([2, 0, 1])

input_tensor = torch.tensor(image, dtype=torch.float)

model.eval()
with torch.no_grad():
    outputs = model(input_tensor.unsqueeze(0))

output_image = outputs.squeeze(0).cpu().numpy()
output_image = output_image.transpose(1, 2, 0)
output_image = np.clip(output_image * 255, 0, 255).astype(np.uint8)
output_image = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

cv2.imwrite("out.png", output_image)