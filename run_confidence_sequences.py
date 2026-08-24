#!/usr/bin/env python3
"""Compute Wang--Ramdas and universal-inference confidence sequences."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ALPHA,
    HORIZONS,
    RESULTS,
    SCALE_PRECISIONS,
    UI_NIG_BURN_IN,
)
from methods import (
    nig_universal_inference_cs,
    scale_invariant_cs,
    universal_inference_cs,
)


def width_quantile(values: np.ndarray, probability: float) -> float:
    method = "linear" if np.isfinite(values).all() else "inverted_cdf"
    return float(np.quantile(values, probability, method=method))


def summarize_bounds(
    lower: np.ndarray, upper: np.ndarray, *, finite_only: bool
) -> list[dict]:
    finite = np.isfinite(lower) & np.isfinite(upper)
    covered = (lower <= 0.0) & (0.0 <= upper)
    simultaneous = np.logical_and.accumulate(covered, axis=1)
    widths = upper - lower
    rows = []
    for index in range(lower.shape[1]):
        current = widths[:, index]
        summarized = current[np.isfinite(current)] if finite_only else current
        rows.append(
            {
                "effect": 0.0,
                "n": index + 1,
                "pointwise_coverage": covered[:, index].mean(),
                "simultaneous_coverage": simultaneous[:, index].mean(),
                "finite_proportion": finite[:, index].mean(),
                "median_width": (
                    float(np.median(summarized)) if summarized.size else np.inf
                ),
                "width_q25": (
                    width_quantile(summarized, 0.25) if summarized.size else np.inf
                ),
                "width_q75": (
                    width_quantile(summarized, 0.75) if summarized.size else np.inf
                ),
                "repetitions": lower.shape[0],
                "alpha": ALPHA,
            }
        )
    return rows


def main() -> None:
    source = RESULTS / "normal_paths.npy"
    if not source.exists():
        raise FileNotFoundError("Run run_simulations.py first.")
    paths = np.load(source)

    wang_rows = []
    for precision in SCALE_PRECISIONS:
        print(f"Wang--Ramdas confidence sequences: c={precision:g}", flush=True)
        _, lower, upper = scale_invariant_cs(paths, precision, ALPHA)
        for row in summarize_bounds(lower, upper, finite_only=False):
            wang_rows.append({
                **row,
                "method": "Wang-Ramdas scale-invariant",
                "setting": f"c={precision:g}",
            })
    pd.DataFrame(wang_rows).to_csv(
        RESULTS / "wang_ramdas_confidence_sequences.csv", index=False
    )

    settings = (
        ("MLE (burn-in=2)", universal_inference_cs, 2),
        ("MLE (burn-in=10)", universal_inference_cs, 10),
        (
            f"empirical NIG (burn-in={UI_NIG_BURN_IN})",
            nig_universal_inference_cs,
            UI_NIG_BURN_IN,
        ),
    )
    universal_rows = []
    for label, function, burn_in in settings:
        print(f"Universal-inference confidence sequences: {label}", flush=True)
        lower = np.empty_like(paths)
        upper = np.empty_like(paths)
        for repetition, path in enumerate(paths):
            _, lower[repetition], upper[repetition] = function(
                path, ALPHA, burn_in=burn_in
            )
        for row in summarize_bounds(lower, upper, finite_only=True):
            universal_rows.append({
                **row,
                "method": "Universal inference",
                "setting": label,
            })
    pd.DataFrame(universal_rows).to_csv(
        RESULTS / "universal_confidence_sequences.csv", index=False
    )

    print("Saved Python confidence-sequence summaries")


if __name__ == "__main__":
    main()
