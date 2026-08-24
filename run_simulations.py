#!/usr/bin/env python3
"""Run the final operating-characteristic simulation from scratch."""

from __future__ import annotations

import argparse
import shutil
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from config import (
    ALPHA,
    DISTRIBUTIONS,
    EFFECTS,
    HORIZONS,
    MAIN_EFFECTS,
    MAX_HORIZON,
    REPETITIONS,
    RESULTS,
    SAFE_DELTAS,
    SCALE_PRECISIONS,
    SEED,
    UI_BURN_INS,
    UI_NIG_BURN_IN,
)
from methods import (
    log_nig_universal_inference_eprocess,
    log_scale_invariant_eprocess,
    log_universal_inference_eprocess,
    safestats_evalue,
)


def draw_noise(rng: np.random.Generator, specification: dict) -> np.ndarray:
    """Draw standardized noise for one complete simulation arm."""
    shape = (REPETITIONS, MAX_HORIZON)
    name = specification["name"]
    if name == "normal":
        return rng.normal(size=shape)
    if name == "student_t":
        df = specification["df"]
        return rng.standard_t(df, size=shape) * np.sqrt((df - 2.0) / df)
    if name == "centered_lognormal":
        sigma = specification["shape"]
        raw = rng.lognormal(0.0, sigma, size=shape)
        mean = np.exp(sigma**2 / 2.0)
        sd = np.sqrt((np.exp(sigma**2) - 1.0) * np.exp(sigma**2))
        return (raw - mean) / sd
    if name == "gamma":
        parameter = specification["shape"]
        return (rng.gamma(parameter, 1.0, size=shape) - parameter) / np.sqrt(parameter)
    if name == "contaminated_normal":
        probability = specification["probability"]
        outlier_sd = specification["outlier_sd"]
        contaminated = rng.random(shape) < probability
        raw = rng.normal(0.0, np.where(contaminated, outlier_sd, 1.0))
        return raw / np.sqrt((1.0 - probability) + probability * outlier_sd**2)
    if name == "shifted_outlier_contamination":
        probability = specification["probability"]
        shift = specification["shift"]
        raw = rng.normal(size=shape) + (rng.random(shape) < probability) * shift
        variance = 1.0 + probability * (1.0 - probability) * shift**2
        return (raw - probability * shift) / np.sqrt(variance)
    raise ValueError(f"Unknown distribution: {name}")


def peeking_path(observations: np.ndarray) -> np.ndarray:
    n = np.arange(1, observations.shape[1] + 1, dtype=float)
    total = np.cumsum(observations, axis=1)
    squares = np.cumsum(observations**2, axis=1)
    means = total / n
    variance = np.full_like(observations, np.nan)
    variance[:, 1:] = (
        squares[:, 1:] - n[1:] * means[:, 1:] ** 2
    ) / (n[1:] - 1.0)
    statistic = np.zeros_like(observations)
    statistic[:, 1:] = (
        np.sqrt(n[1:]) * means[:, 1:] / np.sqrt(np.maximum(variance[:, 1:], 1e-300))
    )
    rejected = np.zeros_like(observations, dtype=bool)
    rejected[:, 1:] = (
        2.0 * student_t.sf(np.abs(statistic[:, 1:]), n[1:] - 1.0) < ALPHA
    )
    return np.maximum.accumulate(rejected, axis=1)


def safe_path(observations: np.ndarray, delta: float) -> np.ndarray:
    n = np.arange(1, observations.shape[1] + 1, dtype=float)
    total = np.cumsum(observations, axis=1)
    squares = np.cumsum(observations**2, axis=1)
    means = total / n
    variance = np.full_like(observations, np.nan)
    variance[:, 1:] = (
        squares[:, 1:] - n[1:] * means[:, 1:] ** 2
    ) / (n[1:] - 1.0)
    statistic = np.zeros_like(observations)
    statistic[:, 1:] = (
        np.sqrt(n[1:]) * means[:, 1:] / np.sqrt(np.maximum(variance[:, 1:], 1e-300))
    )
    evalue = np.ones_like(observations)
    evalue[:, 1:] = safestats_evalue(statistic[:, 1:], n[1:], delta)
    return np.maximum.accumulate(evalue >= 1.0 / ALPHA, axis=1)


def summarize_process(
    process: np.ndarray,
    distribution: dict,
    effect: float,
    method: str,
    setting: str,
) -> list[dict]:
    """Summarize rejection probability and unconditional restricted time."""
    crossed = np.maximum.accumulate(process, axis=1)
    any_crossing = crossed.any(axis=1)
    first = np.where(any_crossing, crossed.argmax(axis=1) + 1, MAX_HORIZON + 1)
    rows = []
    for horizon in HORIZONS:
        decisions = crossed[:, horizon - 1]
        probability = decisions.mean()
        capped = np.minimum(first, horizon + 1).astype(float)
        rows.append(
            {
                "distribution": distribution["name"],
                "distribution_label": distribution["label"],
                "effect": effect,
                "method": method,
                "setting": setting,
                "horizon": horizon,
                "rejection_probability": probability,
                "mcse": np.sqrt(probability * (1.0 - probability) / len(process)),
                "repetitions": len(process),
                "alpha": ALPHA,
                "restricted_mean_stopping_time": capped.mean(),
                "rmst_mcse": capped.std(ddof=1) / np.sqrt(len(capped)),
            }
        )
    return rows


def validate_safestats_formula() -> None:
    """Cross-check the fast expression against the installed R package."""
    if shutil.which("Rscript") is None:
        raise RuntimeError("Rscript is required for the safestats validation.")
    r_code = (
        "cat(vapply(seq_along(c(-3.1,-1,.2,2.4,5)),function(i) "
        "safestats::safeTTestStat(t=c(-3.1,-1,.2,2.4,5)[i],"
        "parameter=.5,n1=c(2,10,20,50,100)[i],alternative='twoSided',"
        "tDensity=TRUE),numeric(1)),sep=',')"
    )
    completed = subprocess.run(
        ["Rscript", "-e", r_code], check=True, capture_output=True, text=True
    )
    expected = np.fromstring(completed.stdout, sep=",")
    actual = safestats_evalue(
        np.asarray([-3.1, -1.0, 0.2, 2.4, 5.0]),
        np.asarray([2, 10, 20, 50, 100]),
        0.5,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-10)


def selected_rmst_table(results: pd.DataFrame) -> pd.DataFrame:
    selected = {
        ("Naive repeated t-test", "peek every n"): "Peeking t-test",
        ("Scale-invariant", "c=2"): "Scale-invariant (c=2)",
        ("Universal inference", "MLE (burn-in=10)"): "Universal inference (burn-in=10)",
        ("Safe t-test (R safestats)", "delta0=0.5"): "Grünwald safe t-test (delta=0.5)",
    }
    table = results[
        results["distribution"].eq("normal")
        & results["effect"].isin(MAIN_EFFECTS)
    ].copy()
    table["key"] = list(zip(table["method"], table["setting"]))
    table = table[table["key"].isin(selected)].copy()
    table["display_method"] = table["key"].map(selected)
    table["ci_lower"] = table["restricted_mean_stopping_time"] - 1.96 * table["rmst_mcse"]
    table["ci_upper"] = table["restricted_mean_stopping_time"] + 1.96 * table["rmst_mcse"]
    table["censoring_rule"] = "min(tau, n_max + 1)"
    return table.drop(columns="key")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-r-check",
        action="store_true",
        help="Skip the numerical check against safestats in R.",
    )
    arguments = parser.parse_args()
    if not arguments.skip_r_check:
        validate_safestats_formula()

    RESULTS.mkdir(parents=True, exist_ok=True)
    threshold = np.log(1.0 / ALPHA)
    rows: list[dict] = []
    for distribution_index, specification in enumerate(DISTRIBUTIONS):
        print(f"Simulating {specification['label']}", flush=True)
        rng = np.random.default_rng(SEED + 100_000 * distribution_index)
        noise = draw_noise(rng, specification)
        if specification["name"] == "normal":
            np.save(RESULTS / "normal_paths.npy", noise)
            pd.DataFrame(
                noise, columns=[f"n{index}" for index in range(1, MAX_HORIZON + 1)]
            ).to_csv(RESULTS / "normal_paths.csv.gz", index_label="repetition", compression="gzip")

        for effect in EFFECTS:
            observations = noise + effect
            rows.extend(summarize_process(
                peeking_path(observations), specification, effect,
                "Naive repeated t-test", "peek every n",
            ))
            for precision in SCALE_PRECISIONS:
                process = log_scale_invariant_eprocess(
                    observations, 0.0, precision
                ) >= threshold
                rows.extend(summarize_process(
                    process, specification, effect,
                    "Scale-invariant", f"c={precision:g}",
                ))
            for burn_in in UI_BURN_INS:
                process = log_universal_inference_eprocess(
                    observations, 0.0, burn_in
                ) >= threshold
                rows.extend(summarize_process(
                    process, specification, effect,
                    "Universal inference", f"MLE (burn-in={burn_in})",
                ))
            process = log_nig_universal_inference_eprocess(
                observations, 0.0, UI_NIG_BURN_IN
            ) >= threshold
            rows.extend(summarize_process(
                process, specification, effect,
                "Universal inference",
                f"empirical NIG (burn-in={UI_NIG_BURN_IN})",
            ))
            for delta in SAFE_DELTAS:
                rows.extend(summarize_process(
                    safe_path(observations, delta), specification, effect,
                    "Safe t-test (R safestats)", f"delta0={delta:g}",
                ))

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "operating_characteristics.csv", index=False)
    selected_rmst_table(results).to_csv(
        RESULTS / "restricted_mean_stopping_time.csv", index=False
    )
    print(f"Saved {len(results):,} summary rows in {RESULTS}")


if __name__ == "__main__":
    main()
