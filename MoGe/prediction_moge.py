import cv2
import numpy as np
import os
import argparse
import torch
from moge.model.v2 import MoGeModel


def main(args):
    input_dataset = args.input_dataset
    output_dataset = args.output_dataset
    model_path = args.model_path

    output_dataset = os.path.join(output_dataset, "MOGE")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained(model_path).to(device).eval()

    for root, dirs, files in os.walk(input_dataset):
        for file in files:
            image_path = os.path.join(root, file)
            rel_path = os.path.relpath(root, input_dataset)

            input_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
            input_image = torch.tensor(
                input_image / 255, dtype=torch.float32, device=device
            ).permute(2, 0, 1)

            depth = model.infer(input_image)["depth"]
            depth = depth.cpu().numpy()

            filename_without_ext = os.path.splitext(file)[0]
            output_path = os.path.join(
                output_dataset, rel_path, filename_without_ext + ".npy"
            )

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.save(output_path, depth)
            print(f"[Moge] Save result from {image_path} to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, default="../public_dataset")
    parser.add_argument("--output_dataset", type=str, default="../output_dataset")
    parser.add_argument("--model_path", type=str, required=True)

    args = parser.parse_args()
    main(args)
