import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
IMPLEMENTATION_DIR = PROJECT_DIR / "implementation"
sys.path.insert(0, str(IMPLEMENTATION_DIR))

# you can change architecture here
# this will influence what models you can run
# make sure to edit it on line 61
from archs.srcnn import SRCNN
from archs.srcnn_128 import SRCNN as SRCNN_128

from hyperparameters import ModelEnum, UPSCALE_FACTOR, MODEL


def main():
    parser = argparse.ArgumentParser(description="Run SPAN super-resolution inference.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_DIR / "outputs" / "model.pth",
        help="Path to a SPAN state-dict checkpoint.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=SCRIPT_DIR / "baboon_downscaled.png",
        help="Path to the low-resolution RGB input image.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "out.png",
        help="Path for the upscaled output image.",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=UPSCALE_FACTOR,
        help="Super-resolution scale used to construct the SPAN model.",
    )
    args = parser.parse_args()

    if args.scale not in (2, 3, 4):
        parser.error("--scale must be 2, 3, or 4")
    if not args.weights.is_file():
        parser.error(f"weights file not found: {args.weights}")
    if not args.image.is_file():
        parser.error(f"image file not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if MODEL == ModelEnum.SRCNN:
        model = SRCNN_128().to(device)
    elif MODEL == ModelEnum.SRCNN_FAT:
        model = SRCNN_128().to(device)
    else:
        raise ValueError(f"Unsupported SRCNN inference model: {MODEL}")
    try:
        checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    except (TypeError, pickle.UnpicklingError):
        checkpoint = torch.load(args.weights, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    if isinstance(model, (SRCNN, SRCNN_128)):
        image = image.resize(
            (image.width * args.scale, image.height * args.scale),
            resample=Image.Resampling.BICUBIC,
        )
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    
    input_tensor = torch.from_numpy(image_array.transpose(2, 0, 1)).unsqueeze(0)
    input_tensor = input_tensor.to(device)

    with torch.inference_mode():
        output = model(input_tensor)

    output_array = (
        output[0]
        .permute(1, 2, 0)
        .clamp(0, 1)
        .mul(255)
        .round()
        .byte()
        .cpu()
        .numpy()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_array, mode="RGB").save(args.output)
    print(f"Saved {output_array.shape[1]}x{output_array.shape[0]} image to {args.output}")


if __name__ == "__main__":
    main()
