import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def read_excel(file_path):
    df = pd.read_excel(file_path, sheet_name="Sheet1")

    # Set 'site_name' as index, then convert to nested dict
    result = df.set_index("site_name").to_dict(orient="index")

    return result


def plot_graph(
    x,
    y,
    point_names,
    title,
    output_filename="fractal_dimension_comparison.png",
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

    x = np.array(x)
    y = np.array(y)

    # Compute linear regression
    coefficients = np.polyfit(x, y, 1)
    slope, intercept = coefficients
    print(f"slope: {slope:.4f}, intercept: {intercept:.4f}")

    regression_line = slope * x + intercept

    # Calculate R-squared
    predicted_y = slope * x + intercept
    ss_res = np.sum((y - predicted_y) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    print(f"R-squared: {r_squared:.4f}")

    # Calculate Pearson correlation coefficient
    pearson_corr, p_value = pearsonr(x, y)
    print(
        f"Pearson correlation coefficient: {pearson_corr:.4f}, p-value: {p_value:.4f}"
    )

    plt.figure(figsize=(10, 5), facecolor="none" if transparent else "white")

    # Scatter plot
    plt.scatter(
        x,
        y,
        color="#1d3557",
        s=150,
        edgecolors="white",
        linewidth=0.7,
        alpha=0.85,
        zorder=3,
    )

    # Regression line
    plt.plot(
        x,
        regression_line,
        color="#457b9d",
        linewidth=2.5,
        label=f"Regression (R²={r_squared:.3f}, Pearson r={pearson_corr:.3f})",
        zorder=2,
    )

    # Axis labels, title, and layout
    plt.xlabel("Fractial Dimension (Photogrammetry)", fontdict={"size": 20})
    plt.ylabel("Fractial Dimension (BCV)", fontdict={"size": 20})
    plt.title(title, fontdict={"size": 24})
    plt.legend(fontsize=20, loc="upper left")
    plt.tick_params(axis="y", labelsize=16)
    plt.tick_params(axis="x", labelsize=16)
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

        predicted_fractal_dimension = prediction["DepthAnything_VKITTI"]
        gt_fractal_dimension = ground_truth[site_name]["D"]
        sample = {
            "site_name": site_name,
            "predicted_fractal_dimension": predicted_fractal_dimension,
            "gt_fractal_dimension": gt_fractal_dimension,
        }
        samples.append(sample)

    # Plot the graph
    plot_graph(
        x=[s["gt_fractal_dimension"] for s in samples],
        y=[s["predicted_fractal_dimension"] for s in samples],
        point_names=[s["site_name"] for s in samples],
        title=args.title,
        output_filename=args.output,
        transparent=args.transparent,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prediction_path", type=str, default="output/fractial_dimension.xlsx"
    )
    parser.add_argument("--gt_path", type=str, default="./output/photogrammetry.xlsx")
    parser.add_argument("--title", type=str, default="b) Fractial Dimension Comparison")
    parser.add_argument(
        "--output", type=str, default="figure/figure_4_fractial_dimension.svg"
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Use transparent background instead of white",
    )

    args = parser.parse_args()
    main(args)
