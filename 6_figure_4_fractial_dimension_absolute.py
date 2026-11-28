import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_excel(file_path):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    # Set 'site_name' as index, then convert to nested dict
    result = df.set_index("site_name").to_dict(orient="index")
    return result


def plot_error_bar(
    site_names,
    errors,
    output_filename="fd_error_barplot.png",
    transparent=True,
):
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    # Set default font and figure styling
    plt.rcParams.update(
        {
            "font.family": "Calibri",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.figsize": (8, 6),
        }
    )

    plt.figure(figsize=(10, 5), facecolor="none" if transparent else "white")

    plt.bar(
        site_names,
        errors,
        color="#1d3557",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.7,
    )

    plt.xticks(rotation=45, ha="right", fontsize=10)
    # plt.ylim(0, 20)
    plt.tick_params(axis="y", labelsize=12)
    plt.ylabel("Percentage of Difference (%)", fontsize=14)
    plt.xlabel("Coral Reef Sites", fontsize=14)
    plt.title("c) Fractal Dimension Comparison", fontsize=18)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(
        output_filename,
        dpi=300,
        bbox_inches="tight",
        transparent=transparent,
        facecolor="none" if transparent else "white",
    )
    print(f"Figure saved to: {output_filename}")
    plt.close()


def main(args):
    prediction_path = args.prediction_path
    gt_path = args.gt_path

    predictions = read_excel(prediction_path)
    ground_truth = read_excel(gt_path)

    samples = []
    for site_name, prediction in predictions.items():
        if site_name.startswith("CR"):
            continue

        predicted_fd = prediction[args.model_column]
        gt_fd = ground_truth[site_name]["D"]

        error = abs(predicted_fd - gt_fd) / gt_fd * 100.0

        sample = {
            "site_name": site_name,
            "predicted_fd": predicted_fd,
            "gt_fd": gt_fd,
            "error": error,
        }
        samples.append(sample)

    # Sort by error descending
    samples.sort(key=lambda s: s["error"], reverse=True)

    site_names = [s["site_name"] for s in samples]
    errors = [s["error"] for s in samples]

    plot_error_bar(
        site_names=site_names,
        errors=errors,
        output_filename=args.output,
        transparent=args.transparent,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prediction_path", type=str, default="output/fractial_dimension.xlsx"
    )
    parser.add_argument("--gt_path", type=str, default="./output/photogrammetry.xlsx")
    parser.add_argument(
        "--model_column",
        type=str,
        default="DepthAnything_VKITTI",
        help="Column name in prediction Excel for the model to evaluate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figure/figure_4_fractial_dimension_absolute.svg",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Use transparent background instead of white",
    )

    args = parser.parse_args()
    main(args)
