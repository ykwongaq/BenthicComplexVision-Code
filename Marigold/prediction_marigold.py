import argparse
import os

import numpy as np
import torch
from PIL import Image

from marigold import MarigoldDepthOutput, MarigoldDepthPipeline


def main(args):
    input_dataset = args.input_dataset
    output_dataset = args.output_dataset
    model_path = args.model_path

    denoise_steps = None
    processing_res = None
    emsemble_size = 1
    half_precision = True
    resample_method = "bilinear"
    color_map = "Spectral"
    seed = None
    batch_size = 0
    variant = "fp16"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if half_precision else torch.float32

    pipe: MarigoldDepthPipeline = MarigoldDepthPipeline.from_pretrained(
        model_path, variant=variant, torch_dtype=dtype
    )

    try:
        pipe.enable_xformers_memory_efficient_attention()
    except ImportError:
        pass  # run without xformers

    pipe = pipe.to(device)

    # -------------------- Inference and saving --------------------
    output_folder = os.path.join(output_dataset, "Marigold")

    for root, dirs, files in os.walk(input_dataset):
        for file in files:

            rel_path = os.path.relpath(root, input_dataset)

            image_path = os.path.join(root, file)
            filename_without_ext = os.path.splitext(file)[0]

            with torch.no_grad():
                input_image = Image.open(image_path)

                if seed is None:
                    generator = None
                else:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(seed)

                pipe_out: MarigoldDepthOutput = pipe(
                    input_image,
                    denoising_steps=denoise_steps,
                    ensemble_size=emsemble_size,
                    processing_res=processing_res,
                    batch_size=batch_size,
                    color_map=color_map,
                    show_progress_bar=True,
                    resample_method=resample_method,
                    generator=generator,
                )

                depth_pred: np.ndarray = pipe_out.depth_np

            output_path = os.path.join(
                output_folder, rel_path, f"{filename_without_ext}.npy"
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            np.save(output_path, depth_pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, required=True)
    parser.add_argument("--output_dataset", type=str, required=True)
    parser.add_argument("--model_path", type=str, default="prs-eth/marigold-depth-v1-1")

    args = parser.parse_args()
    main(args)
