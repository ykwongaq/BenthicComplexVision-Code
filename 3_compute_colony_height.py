import argparse
import os
import random

from pathlib import Path

import numpy as np
import pandas as pd

from benthicvision.analysis import Analysis


def read_excel(file_path):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    return df.set_index("site_name").to_dict(orient="index")


def load_data(input_dataset, reference_folder, gt_path):
    """Preload all depth maps. Returns (sites, gt_depths, gt_data)."""
    gt_data = read_excel(gt_path)

    sites = {}
    for root, _, files in os.walk(input_dataset):
        if "SyntheticReefTopDown" not in root:
            continue
        model_name = Path(os.path.relpath(root, input_dataset)).parts[0]
        for file in sorted(files):
            site_name = os.path.splitext(file)[0]
            if not site_name.startswith("CR"):
                continue
            depth_map = np.load(os.path.join(root, file)).astype(np.float32)
            depth_map = (depth_map - np.min(depth_map)) / (
                np.max(depth_map) - np.min(depth_map) + 1e-8
            )
            sites.setdefault(site_name, {})[model_name] = depth_map

    gt_depths = {}
    for fname in os.listdir(reference_folder):
        site_name = os.path.splitext(fname)[0]
        gt_depths[site_name] = np.load(os.path.join(reference_folder, fname))

    return sites, gt_depths, gt_data


def evaluate_seed(sites, gt_depths, seed, num_samples=20, num_trials=10):
    """
    Evaluate one random seed across all models.
    Returns {model_name: {site_name: avg_colony_height}}.
    """
    analysis = Analysis()
    min_distance, max_distance = 0, 10
    all_models = sorted({m for models in sites.values() for m in models})
    results = {}

    for model_name in all_models:
        random.seed(seed)
        site_heights = {s: [] for s in sites if model_name in sites[s]}

        for trial in range(num_trials):
            for site_name in sorted(site_heights.keys()):
                depth_map = sites[site_name][model_name]
                ref_map = gt_depths[site_name]

                points = []
                for _ in range(num_samples):
                    x = random.randint(0, depth_map.shape[1] - 1)
                    y = random.randint(0, depth_map.shape[0] - 1)
                    real_d = (max_distance - min_distance) * ref_map[
                        y, x
                    ] + min_distance
                    points.append({"x": x, "y": y, "distance": real_d})
                points.sort(key=lambda p: p["x"])

                pred_height = analysis.cal_colony_height(depth_map, points)
                site_heights[site_name].append(pred_height)

        results[model_name] = {s: sum(h) / len(h) for s, h in site_heights.items()}

    return results


def main(args):
    sites, gt_depths, _ = load_data(
        args.input_dataset, args.reference_folder, gt_path=args.gt_path
    )
    results = evaluate_seed(
        sites, gt_depths, args.seed, args.num_samples, args.num_trials
    )

    samples = []
    for model_name, site_heights in results.items():
        for site_name, avg_height in site_heights.items():
            samples.append((model_name, site_name, avg_height))

    df = pd.DataFrame(samples, columns=["model_name", "site_name", "colony_height"])
    pivot_df = df.pivot(index="site_name", columns="model_name", values="colony_height")

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    pivot_df.to_excel(args.output_path)
    print(f"\nSaved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", type=str, default="output_dataset")
    parser.add_argument("--reference_folder", type=str, default="gt_depth_maps")
    parser.add_argument(
        "--gt_path", type=str, default="./output/artifical_reef_gt.xlsx"
    )
    parser.add_argument(
        "--output_path", type=str, default="./output/colony_height.xlsx"
    )
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20)

    args = parser.parse_args()
    main(args)
