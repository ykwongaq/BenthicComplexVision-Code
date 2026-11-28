import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from benthicvision.analysis import Analysis


def main(args):
    input_dataset = args.input_dataset
    output_path = args.output_path

    analysis = Analysis()
    samples = []

    for root, dirs, files in os.walk(input_dataset):
        for file in files:
            print(f"Processing {file}")
            numpy_file = os.path.join(root, file)
            depth_map = np.load(numpy_file)
            depth_map = (depth_map - np.min(depth_map)) / (
                np.max(depth_map) - np.min(depth_map) + 1e-8
            )
            depth_map = depth_map.astype(np.float32)

            rel_path = os.path.relpath(root, input_dataset)
            model_name = Path(rel_path).parts[0]
            site_name = os.path.splitext(file)[0]

            fractal_dimension = analysis.cal_fractal_dimension(
                depth_map, num_scales=2, min_kernel=5, max_fraction=0.3
            )

            sample = (model_name, site_name, fractal_dimension)

            samples.append(sample)

    df = pd.DataFrame(samples, columns=["model_name", "site_name", "fractal_dimension"])
    pivot_df = df.pivot(index="site_name", columns="model_name", values="fractal_dimension")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pivot_df.to_excel(output_path)
    print(f"Saved fractal dimension results to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, default="output_dataset")
    parser.add_argument(
        "--output_path", type=str, default="./output/fractial_dimension.xlsx"
    )

    args = parser.parse_args()
    main(args)
