import argparse
import os

import cv2
import numpy as np
import torch
from metric_depth.depth_anything_v2.dpt import DepthAnythingV2


def main(args):
    input_dataset = args.input_dataset
    output_dataset = args.output_dataset
    model_path = args.model_path

    output_dataset = os.path.join(output_dataset, "DepthAnything_VKITTI")

    DEVICE = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {
            "encoder": "vitb",
            "features": 128,
            "out_channels": [96, 192, 384, 768],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }

    encoder = "vitl"  # or 'vits', 'vitb', 'vitg'

    model = DepthAnythingV2(**{**model_configs["vitl"], "max_depth": 10})
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model = model.to(DEVICE).eval()

    input_size = 1036

    for root, dirs, files in os.walk(input_dataset):
        for file in files:
            image_path = os.path.join(root, file)
            rel_path = os.path.relpath(root, input_dataset)

            image = cv2.imread(image_path)
            depth = model.infer_image(image, input_size=input_size)

            # depth = (depth - depth.min()) / (depth.max() - depth.min())
            # depth = 1 - depth

            filename_without_ext = os.path.splitext(file)[0]
            output_path = os.path.join(
                output_dataset, rel_path, filename_without_ext + ".npy"
            )

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.save(output_path, depth)
            print(
                f"[Depth Anything Hypersim] Save result from {image_path} to {output_path}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, default="../public_dataset")
    parser.add_argument("--output_dataset", type=str, default="../output_dataset")
    parser.add_argument("--model_path", type=str, required=True)

    args = parser.parse_args()
    main(args)
