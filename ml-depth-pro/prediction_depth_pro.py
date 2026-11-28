from PIL import Image
import depth_pro
from depth_pro.depth_pro import DepthProConfig

import numpy as np
import os
import argparse


def main(args):
    input_dataset = args.input_dataset
    output_dataset = args.output_dataset
    model_path = args.model_path

    output_dataset = os.path.join(output_dataset, "Depth_Pro")

    DEFAULT_MONODEPTH_CONFIG_DICT = DepthProConfig(
        patch_encoder_preset="dinov2l16_384",
        image_encoder_preset="dinov2l16_384",
        checkpoint_uri=model_path,
        decoder_features=256,
        use_fov_head=True,
        fov_encoder_preset="dinov2l16_384",
    )

    model, transform = depth_pro.create_model_and_transforms(
        config=DEFAULT_MONODEPTH_CONFIG_DICT
    )
    model.eval()

    for root, dirs, files in os.walk(input_dataset):
        for file in files:
            image_path = os.path.join(root, file)
            rel_path = os.path.relpath(root, input_dataset)

            image, _, f_px = depth_pro.load_rgb(image_path)
            image = transform(image)

            prediction = model.infer(image, f_px=f_px)
            depth = prediction["depth"]
            depth = depth.squeeze().cpu().numpy()

            filename_without_ext = os.path.splitext(file)[0]
            output_path = os.path.join(
                output_dataset, rel_path, filename_without_ext + ".npy"
            )

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.save(output_path, depth)
            print(f"[Depth Pro] Save result from {image_path} to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, default="../public_dataset")
    parser.add_argument("--output_dataset", type=str, default="../output_dataset")
    parser.add_argument("--model_path", type=str, required=True)

    args = parser.parse_args()
    main(args)
