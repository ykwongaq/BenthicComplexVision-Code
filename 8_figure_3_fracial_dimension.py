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


def main(args):
    prediction_path = args.prediction_path
    photogrammetry_path = args.photogrammetry_path
    gt_path = args.gt_path

    predictions = read_excel(prediction_path)
    photogrammetry_predictions = read_excel(photogrammetry_path)
    gt_data = read_excel(gt_path)

    # Collect evaluation results per site
    data = {}
    for site_name in predictions.keys():
        if not site_name.startswith("CR"):
            continue

        # print(f"site name = {site_name}")
        predicted_fractal_dimension = predictions[site_name]["DepthAnything_VKITTI"]
        photogrammetry_fractal_dimension = photogrammetry_predictions[site_name]["D"]
        photogrammetry_medium_fractal_dimension = photogrammetry_predictions[
            f"{site_name}_medium"
        ]["D"]
        gt_fractal_dimension = gt_data[site_name]["Fractial Dimension"]
        # gt_mfd = gt_data[site_name]["MFD"]

        fd_error = (
            abs(predicted_fractal_dimension - gt_fractal_dimension)
            / gt_fractal_dimension
            * 100
        )
        depth_anything_vkitti_acc = 100 - fd_error

        photogrammetry_error = (
            abs(photogrammetry_fractal_dimension - gt_fractal_dimension)
            / gt_fractal_dimension
            * 100
        )
        photogrammetry_acc = 100 - photogrammetry_error

        photogrammetry_medium_error = (
            abs(photogrammetry_medium_fractal_dimension - gt_fractal_dimension)
            / gt_fractal_dimension
            * 100
        )
        photogrammetry_medium_acc = 100 - photogrammetry_medium_error

        print(f"Site: {site_name}")
        print(f"  Depth Anything VKITTI Accuracy: {depth_anything_vkitti_acc:.2f}%")
        print(f"  Photogrammetry Accuracy: {photogrammetry_acc:.2f}%")
        print(f"  Medium Photogrammetry Accuracy: {photogrammetry_medium_acc:.2f}%")

        data[site_name] = {
            "medium_photogrammetry": photogrammetry_medium_acc,
            "photogrammetry": photogrammetry_acc,
            "depth_anything_vkitti": depth_anything_vkitti_acc,
        }

    reefs = list(data.keys())

    # Print out the average and standard deviation
    for method in ["medium_photogrammetry", "photogrammetry", "depth_anything_vkitti"]:
        values = [data[r][method] for r in reefs]
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)  # sample standard deviation (N-1)
        print(f"Average {method}: {mean_val:.2f} ± {std_val:.2f} %")

    # -----------------------------------------------------
    # Radar chart configuration
    # -----------------------------------------------------
    colors = [
        "#4FC3F7",  # light blue
        "#0288D1",  # deep blue
        "#1B5E20",  # deep forest green
    ]

    methods = [
        "medium_photogrammetry",
        "photogrammetry",
        "depth_anything_vkitti",
    ]
    labels = reefs
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # close the radar chart loop

    # -----------------------------------------------------
    # Create the radar chart
    # -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    plt.subplots_adjust(top=0.90, bottom=0.05)

    for i, method in enumerate(methods):
        values = [data[r][method] for r in reefs]
        values = [value / 100 for value in values]  # Normalize to [0, 1]
        values += values[:1]  # close loop
        ax.plot(
            angles,
            values,
            color=colors[i % len(colors)],
            linewidth=4,
            label=method,
        )
        ax.fill(angles, values, color=colors[i % len(colors)], alpha=0.1)

    # -----------------------------------------------------
    # Style and aesthetics
    # -----------------------------------------------------
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Set coral reefs around the circle
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([], fontsize=14)

    # Make radial grid lines and labels neat
    ax.set_yticks([0.8, 0.85, 0.9, 0.95])
    ax.tick_params(axis="y", labelsize=30, colors="#333")
    ax.grid(color="gray", linestyle="dotted", alpha=0.8, linewidth=1.5, zorder=10)

    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_zorder(10)  # Higher value = drawn later (on top)

    ax.set_rlabel_position(0)
    ax.spines["polar"].set_linewidth(2.5)  # Thicker boundary

    ground_truth = [1] * num_vars
    ground_truth += ground_truth[:1]  # close polygon
    ax.plot(
        angles,
        ground_truth,
        color="gray",
        linewidth=2,
        linestyle="dashed",
        alpha=0.7,
        label="ground truth",
    )
    ax.fill(angles, ground_truth, color="gray", alpha=0.05, zorder=0)

    ax.set_ylim(0.8, 1)

    plt.tight_layout(pad=0.5)
    plt.savefig(
        args.output_path,
        transparent=True,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot fractal dimension accuracy comparison for synthetic reefs")
    parser.add_argument(
        "--prediction_path",
        type=str,
        default="./output/fractial_dimension.xlsx",
        help="Path to the predictions",
    )
    parser.add_argument(
        "--photogrammetry_path",
        type=str,
        default="./output/photogrammetry.xlsx",
        help="Path to the photogrammetry data",
    )
    parser.add_argument(
        "--gt_path",
        type=str,
        default="./output/artifical_reef_gt.xlsx",
        help="Path to the ground truth data",
    )
    parser.add_argument(
        "--output_path", type=str, default="figure/figure_3_fracial_dimension.svg"
    )

    args = parser.parse_args()
    main(args)
