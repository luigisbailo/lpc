#!/usr/bin/env python3
"""
Select, for every model and replicate, the learning rate with the best final
test accuracy (the model-selection rule of the paper) and stack the selected
runs into <output-dir>/best_results.pkl:

    {model: {metric: array with one column per replicate, ...}, ...}

A warning is printed for every run without training_completed_<run>.flag
(training not finished).

Usage:
    python scripts/find_best_results.py --results-dir results/cifar10 --output-dir results/cifar10
"""
import argparse
import os
import glob
import pickle
import numpy as np


def _arr_info(x):
    """Return a compact string with type/shape/dtype info for a value."""
    try:
        arr = np.asarray(x)
        shape = getattr(arr, "shape", None)
        dtype = getattr(arr, "dtype", None)
        return f"type={type(x).__name__} shape={shape} dtype={dtype}"
    except Exception as e:
        return f"type={type(x).__name__} shape=? error={e}"


def _safe_hstack(items, model, key, subkey, sources):
    """
    np.hstack with diagnostics. On failure, prints per-item source + shape/type.
    """
    try:
        return np.hstack(items)
    except Exception:
        print("Aggregation error:")
        print(f"  model={model} key={key} subkey={subkey}")
        for i, it in enumerate(items):
            print(f"   [{i}] subdir={sources[i]} {_arr_info(it)}")
        raise


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Aggregate best model results from multiple subdirectories."
    )
    parser.add_argument(
        "--results-dir", required=True, help="Directory containing model results."
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory to save aggregated results."
    )
    return parser.parse_args()


def get_best_result_from_dir(model, subdir_path):
    """
    For a given model and a subdirectory, find the pickle file with the highest test accuracy.

    The function goes through the files matching <model>*.pkl in sorted order and selects
    the one with the highest final test accuracy (res['accuracy_test'][-1][0]); on a tie the
    first file is kept, as in lpc.evaluation.best_lr_run. A warning is printed for every
    run without training_completed_<run>.flag.

    Parameters:
        model (str): The run-name prefix of the model (e.g., 'lpc_lin_pen', 'wide_lpc_lin_pen').
        subdir_path (str): Path to the subdirectory to search within.

    Returns:
        dict or None: The result dictionary corresponding to the highest accuracy in the
                      subdirectory, or None if no matching file was found.
    """
    best_result = None
    max_accuracy = 0
    file_pattern = os.path.join(subdir_path, f"{model}*.pkl")
    for file_path in sorted(glob.glob(file_pattern)):
        run_name = os.path.basename(file_path)[:-len(".pkl")]
        if not os.path.exists(os.path.join(subdir_path, f"training_completed_{run_name}.flag")):
            print(f"  Warning: {file_path} has no training_completed_{run_name}.flag (training not finished)")
        with open(file_path, "rb") as f:
            res = pickle.load(f)

        # Get accuracy from the result dictionary
        accuracy = res["accuracy_test"][-1][0]
        if accuracy > max_accuracy:
            best_result = res
            max_accuracy = accuracy
    return best_result


def aggregate_best_results(best_results, sources, model):
    """
    Aggregate a list of best result dictionaries by concatenating corresponding values.

    For each key of the first result dictionary:
      - The key 'distance_margins_test' is skipped.
      - If the value is a dict, each subkey's arrays are horizontally stacked; the
        per-sample 'distance_ratios' subkey is skipped.
      - Otherwise, the arrays are concatenated using np.hstack.
    Missing (None) values are left out.

    Parameters:
        best_results (list of dict): A list of result dictionaries.
        sources (list of str): The subdirectory of each result (for error messages).
        model (str): The model name (for error messages).

    Returns:
        dict: A single dictionary containing aggregated values.
    """
    aggregated = {}
    keys_to_skip = {"distance_margins_test"}

    # Loop over the keys from the first result dictionary
    for key, value in best_results[0].items():
        if key in keys_to_skip:
            continue

        if isinstance(value, dict):
            # For nested dictionaries, stack each subkey's data horizontally with checks.
            aggregated[key] = {}
            for subkey in value.keys():
                if subkey == "distance_ratios":
                    # raw per-sample ratios (variable length); the tables use average_distance_ratio
                    continue
                vals = []
                srcs = []
                for res, src in zip(best_results, sources, strict=True):
                    v_dict = res.get(key)
                    if v_dict is None:
                        continue
                    v = v_dict.get(subkey)
                    if v is None:
                        continue
                    vals.append(v)
                    srcs.append(src)
                if not vals:
                    aggregated[key][subkey] = None
                    continue
                aggregated[key][subkey] = _safe_hstack(vals, model, key, subkey, srcs)
        else:
            vals = []
            srcs = []
            for res, src in zip(best_results, sources, strict=True):
                v = res.get(key)
                if v is None:
                    continue
                vals.append(v)
                srcs.append(src)
            if not vals:
                aggregated[key] = None
            else:
                aggregated[key] = _safe_hstack(vals, model, key, None, srcs)
    return aggregated


def process_model_results(model, results_dir):
    """
    Process results for a given model across all subdirectories in results_dir.

    This function iterates over the subdirectories in sorted order (ignoring '.ipynb_checkpoints'),
    obtains the best result from each, and then aggregates these results.

    Parameters:
        model (str): The model name.
        results_dir (str): The directory containing subdirectories of results.

    Returns:
        dict or None: The aggregated result dictionary for the model, or None if no results are found.
    """
    best_results = []
    sources = []
    for entry in sorted(os.listdir(results_dir)):
        subdir_path = os.path.join(results_dir, entry)
        if not os.path.isdir(subdir_path) or entry == ".ipynb_checkpoints":
            continue
        print(f"Processing subdirectory '{entry}' for model '{model}'...")
        best_res = get_best_result_from_dir(model, subdir_path)
        if best_res is not None:
            best_results.append(best_res)
            sources.append(entry)

    if not best_results:
        print(f"No results found for model '{model}'.")
        return None

    return aggregate_best_results(best_results, sources, model)


def main():
    args = parse_args()
    results_dir = args.results_dir
    output_dir = args.output_dir

    models = [
        "lpc_lin_pen",
        "wide_lpc_lin_pen",
        "narrow_lpc_lin_pen",
        "scl_lpc_lin_pen",
        "lpc_no_pen",
        "no_pen",
        "scl_no_pen",
        "arcface_no_pen",
        "squentropy_no_pen",
        "lin_pen",
        "nonlin_pen",
    ]

    aggregated_results = {}
    for model in models:
        print(f"\n=== Processing model: {model} ===")
        aggregated = process_model_results(model, results_dir)
        if aggregated is not None:
            aggregated_results[model] = aggregated

    output_file = os.path.join(output_dir, "best_results.pkl")
    with open(output_file, "wb") as f:
        pickle.dump(aggregated_results, f)
    print(f"\nAggregated results saved to {output_file}")


if __name__ == "__main__":
    main()
