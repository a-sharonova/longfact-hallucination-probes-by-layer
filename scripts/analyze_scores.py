"""Compute block metrics and response-level bootstrap intervals."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from tqdm.auto import tqdm


def metrics(labels, scores, weights=None):
    fpr, recall, _ = roc_curve(labels, scores, sample_weight=weights)
    return auc(fpr, recall), recall[fpr <= 0.10].max()


def analyze_scores(scores, response_count, output_dir, *, samples=5_000):
    groups = list(scores.groupby("block", sort=True))
    blocks = [block for block, _ in groups]
    first = groups[0][1]
    keys = ["row_id", "token_start", "token_stop", "label"]
    entities = first[keys].reset_index(drop=True)
    for block, group in groups:
        if not group[keys].reset_index(drop=True).equals(entities):
            raise ValueError(f"Entity annotations differ for decoder block {block}.")

    labels = entities.label.to_numpy()
    row_ids = entities.row_id.to_numpy()
    predictions = [group.max_probability.to_numpy() for _, group in groups]
    point = np.array([metrics(labels, values) for values in predictions])
    draws = np.empty((samples, len(blocks), 2))
    random = np.random.default_rng(42)
    for draw in tqdm(range(samples), desc="Bootstrap over whole responses"):
        sampled = random.integers(response_count, size=response_count)
        weights = np.bincount(sampled, minlength=response_count)[row_ids]
        draws[draw] = [metrics(labels, values, weights) for values in predictions]

    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    intervals = pd.DataFrame({
        "block": blocks,
        "auroc": point[:, 0],
        "auroc_ci_low": lower[:, 0],
        "auroc_ci_high": upper[:, 0],
        "recall_at_fpr_10": point[:, 1],
        "recall_ci_low": lower[:, 1],
        "recall_ci_high": upper[:, 1],
    })
    intervals.to_csv(output_dir / "longfact_layer_bootstrap_intervals.csv", index=False)

    left, right = np.array(list(combinations(range(len(blocks)), 2))).T
    differences = point[left] - point[right]
    paired_draws = draws[:, left] - draws[:, right]
    paired_lower, paired_upper = np.quantile(paired_draws, [0.025, 0.975], axis=0)

    # Calibrate a simultaneous interval over all block pairs, separately for each metric.
    standard_error = paired_draws.std(axis=0, ddof=1)
    centered = paired_draws - differences
    scaled = np.divide(centered, standard_error, out=np.zeros_like(centered), where=standard_error > 0)
    critical = np.quantile(np.abs(scaled).max(axis=1), 0.95, axis=0)
    half_width = standard_error * critical

    pairs = pd.DataFrame({"block_a": np.array(blocks)[left], "block_b": np.array(blocks)[right]})
    for index, metric in enumerate(("auroc", "recall_at_fpr_0_1")):
        pairs[f"{metric}_delta"] = differences[:, index]
        pairs[f"{metric}_pointwise_95_low"] = paired_lower[:, index]
        pairs[f"{metric}_pointwise_95_high"] = paired_upper[:, index]
        pairs[f"{metric}_simultaneous_95_low"] = differences[:, index] - half_width[:, index]
        pairs[f"{metric}_simultaneous_95_high"] = differences[:, index] + half_width[:, index]
    pairs.to_csv(output_dir / "longfact_layer_pairwise_bootstrap.csv", index=False)
    return intervals.set_index("block")
