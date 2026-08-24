#!/usr/bin/env python3
"""Simulate the small clustered-sampling illustration used in the thesis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from config import ALPHA, REPETITIONS, RESULTS, SEED
from methods import (
    log_scale_invariant_eprocess,
    log_universal_inference_eprocess,
    safestats_evalue,
)


RHO_GRID = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)
CLUSTER_SIZE = 10
N_CLUSTERS = 10
HORIZON = CLUSTER_SIZE * N_CLUSTERS


def cumulative_statistics(paths: np.ndarray):
    n = np.arange(1, HORIZON + 1, dtype=float)
    total = np.cumsum(paths, axis=1)
    squares = np.cumsum(paths**2, axis=1)
    means = total / n
    variance = np.full_like(paths, np.nan)
    variance[:, 1:] = (
        squares[:, 1:] - n[1:] * means[:, 1:] ** 2
    ) / (n[1:] - 1.0)
    return n, means, variance


def main() -> None:
    rng = np.random.default_rng(SEED + 8_310_000)
    cluster_noise = rng.normal(size=(REPETITIONS, N_CLUSTERS, 1))
    residual_noise = rng.normal(size=(REPETITIONS, N_CLUSTERS, CLUSTER_SIZE))
    rows = []
    for rho in RHO_GRID:
        paths = (
            np.sqrt(rho) * cluster_noise
            + np.sqrt(1.0 - rho) * residual_noise
        ).reshape(REPETITIONS, HORIZON)
        n, means, variance = cumulative_statistics(paths)
        statistic = np.zeros_like(paths)
        statistic[:, 1:] = (
            np.sqrt(n[1:]) * means[:, 1:]
            / np.sqrt(np.maximum(variance[:, 1:], 1e-300))
        )
        peeking = np.zeros_like(paths, dtype=bool)
        peeking[:, 1:] = (
            2.0 * student_t.sf(np.abs(statistic[:, 1:]), n[1:] - 1.0) < ALPHA
        )
        safe = np.ones_like(paths)
        safe[:, 1:] = safestats_evalue(statistic[:, 1:], n[1:], 0.5)
        decisions = {
            "Peeking t-test": peeking.any(axis=1),
            "Scale-invariant (c=2)": (
                log_scale_invariant_eprocess(paths, 0.0, 2.0)
                >= np.log(1.0 / ALPHA)
            ).any(axis=1),
            "Universal inference (burn-in=10)": (
                log_universal_inference_eprocess(paths, 0.0, 10)
                >= np.log(1.0 / ALPHA)
            ).any(axis=1),
            "Grünwald safe t-test (delta=0.5)": (safe >= 1.0 / ALPHA).any(axis=1),
        }
        for method, rejected in decisions.items():
            rows.append(
                {
                    "method": method,
                    "cluster_icc": rho,
                    "cluster_size": CLUSTER_SIZE,
                    "n_clusters": N_CLUSTERS,
                    "horizon": HORIZON,
                    "rejections": int(rejected.sum()),
                    "repetitions": REPETITIONS,
                    "rejection_probability": rejected.mean(),
                    "alpha": ALPHA,
                    "data_generating_process": (
                        "Gaussian random intercept; marginal N(0,1)"
                    ),
                    "analysis_unit": "item",
                }
            )
    output = RESULTS / "clustering_illustration.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
