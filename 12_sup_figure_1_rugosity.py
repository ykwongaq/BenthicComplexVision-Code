import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def calculate_percentage_error(predicted, ground_truth):
    """Calculate percentage error: |predicted - ground_truth| / ground_truth * 100"""
    return np.abs(predicted - ground_truth) / ground_truth * 100


def main(args):
    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Read the ground truth values
    gt_path = os.path.join(input_dir, "artifical_reef_gt.xlsx")
    df_gt = pd.read_excel(gt_path)
    gt_surface_rugosity_dict = dict(zip(df_gt["site_name"], df_gt["Surface Rugosity"]))
    gt_gradient_rugosity_dict = dict(
        zip(df_gt["site_name"], df_gt["Gradient Rugosity"])
    )

    # Read depth model predictions
    depth_prediction_path = os.path.join(input_dir, "rugosity.xlsx")
    df_depth = pd.read_excel(depth_prediction_path)
    depth_model_names = [col for col in df_depth.columns if col != "site_name"]
    depth_predictions = {
        model: dict(zip(df_depth["site_name"], df_depth[model]))
        for model in depth_model_names
    }

    # Read photogrammetry predictions
    photogrammetry_prediction_path = os.path.join(
        input_dir, "photogrammetry.xlsx"
    )
    df_photo = pd.read_excel(photogrammetry_prediction_path)
    photogrammetry_predictions = dict(zip(df_photo["site_name"], df_photo["R"]))

    # CR sites to compare
    cr_sites = ["CR1", "CR2", "CR3", "CR4", "CR5"]

    # Calculate average errors for each method
    errors = {}

    # Photogrammetry (Medium) - use CR_medium sites with Surface Rugosity as ground truth
    errors_photo_medium = []
    for site in cr_sites:
        medium_site = f"{site}_medium"
        if (
            medium_site in photogrammetry_predictions
            and site in gt_surface_rugosity_dict
        ):
            predicted = photogrammetry_predictions[medium_site]
            ground_truth = gt_surface_rugosity_dict[site]
            error = calculate_percentage_error(predicted, ground_truth)
            errors_photo_medium.append(error)
    if errors_photo_medium:
        errors["Photogrammetry (Medium)"] = np.mean(errors_photo_medium)

    # Photogrammetry (Ultra-High) - use CR sites directly with Surface Rugosity as ground truth
    errors_photo_ultra = []
    for site in cr_sites:
        if site in photogrammetry_predictions and site in gt_surface_rugosity_dict:
            predicted = photogrammetry_predictions[site]
            ground_truth = gt_surface_rugosity_dict[site]
            error = calculate_percentage_error(predicted, ground_truth)
            errors_photo_ultra.append(error)
    if errors_photo_ultra:
        errors["Photogrammetry (Ultra-High)"] = np.mean(errors_photo_ultra)

    # Map column names to display names
    model_name_mapping = {
        "DepthAnything_VKITTI": "Depth Anything V2 (KITTI)",
        "DepthAnything_Hypersim": "Depth Anything V2 (Hypersim)",
        "Depth_Pro": "Depth Pro",
        "DepthAnything": "Depth Anything V2",
        "MOGE": "MoGe",
        "Marigold": "Marigold",
    }

    # Depth models
    for model in depth_model_names:
        errors_for_model = []
        for site in cr_sites:
            if site in depth_predictions[model] and site in gt_gradient_rugosity_dict:
                predicted = depth_predictions[model][site]
                ground_truth = gt_gradient_rugosity_dict[site]
                error = calculate_percentage_error(predicted, ground_truth)
                errors_for_model.append(error)
        if errors_for_model:
            display_name = model_name_mapping.get(model, model)
            errors[display_name] = np.mean(errors_for_model)

    # Plot with custom ordering
    _, ax = plt.subplots(figsize=(6, 7))

    # Define desired order: photogrammetry first, then depth models in specified order
    photo_order = ["Photogrammetry (Medium)", "Photogrammetry (Ultra-High)"]
    depth_order = [
        "Depth Anything V2 (KITTI)",
        "Depth Anything V2 (Hypersim)",
        "Depth Pro",
        "Depth Anything V2",
        "MoGe",
        "Marigold",
    ]

    # Build ordered list
    ordered_methods = []
    ordered_errors = []
    for method in photo_order:
        if method in errors:
            ordered_methods.append(method)
            ordered_errors.append(errors[method])

    ordered_methods.append(None)  # Placeholder for spacing
    ordered_errors.append(0)  # Placeholder value (won't be plotted)

    for method in depth_order:
        if method in errors:
            ordered_methods.append(method)
            ordered_errors.append(errors[method])

    # Color and pattern mapping
    color_photo_medium = "#1f77b4"
    color_photo_ultra = "#aec7e8"
    color_depth = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#7f7f7f"]

    hatch_photo = "//"
    hatch_depth = "xx"

    # Build color and hatch lists
    colors = []
    hatches = []
    valid_indices = []

    for i, method in enumerate(ordered_methods):
        if method is None:
            continue
        valid_indices.append(i)

        if method == "Photogrammetry (Medium)":
            colors.append(color_photo_medium)
            hatches.append(hatch_photo)
        elif method == "Photogrammetry (Ultra-High)":
            colors.append(color_photo_ultra)
            hatches.append(hatch_photo)
        else:
            # Assign colors to depth methods
            depth_idx = depth_order.index(method)
            colors.append(color_depth[depth_idx % len(color_depth)])
            hatches.append(hatch_depth)

    # Create bars with proper grouping (no space within groups)
    # Photogrammetry: positions 0-1, Depth models: positions 3-8
    x_pos = []
    bar_errors = []
    photo_count = 0
    depth_count = 0

    for i, method in enumerate(ordered_methods):
        if method is None:
            continue
        if method.startswith("Photogrammetry"):
            x_pos.append(photo_count)
            photo_count += 1
        else:
            x_pos.append(3 + depth_count)
            depth_count += 1
        bar_errors.append(ordered_errors[i])

    x_pos = np.array(x_pos)
    bars = ax.bar(
        x_pos, bar_errors, width=1.0, color=colors, edgecolor="black", linewidth=1.2
    )

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    # Remove x ticks
    ax.set_xticks([])

    ax.set_title("Rugosity Error Comparison", fontsize=14, pad=10)
    ax.set_ylabel("Rugosity Error (%)", fontsize=12)
    ax.set_ylim(0, max(bar_errors) * 1.15)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    # output_png = os.path.join(output_dir, "rugosity_error_comparison.png")
    output_svg = os.path.join(output_dir, "sub_figure_2_rugosity.svg")
    # plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.savefig(output_svg, bbox_inches="tight")
    # print(f"Figure saved to {output_png}")
    print(f"Figure saved to {output_svg}")

    # Print error values
    print("\nAverage Rugosity Error (%) for CR1-CR5:")
    for method in ordered_methods:
        if method is not None:
            print(f"  {method}: {errors[method]:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="./output")
    parser.add_argument("--output_dir", type=str, default="./figure")

    args = parser.parse_args()
    main(args)
