#!/usr/bin/env python3
"""Generate all main-text and appendix simulation figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm

from config import (
    ALPHA,
    APPENDIX_FIGURES,
    HORIZONS,
    LABEL_SIZE,
    LEGEND_SIZE,
    MAIN_EFFECT_LABELS,
    MAIN_EFFECTS,
    MAIN_FIGURES,
    METHOD_COLORS,
    RESULTS,
    TICK_SIZE,
    TITLE_SIZE,
)
from plot_style import apply_style, legend_below, panel_figsize


SELECTED = {
    ("Naive repeated t-test", "peek every n"): (
        "Peeking t-test", METHOD_COLORS["peeking"]
    ),
    ("Scale-invariant", "c=2"): (
        "Scale-invariant (c=2)", METHOD_COLORS["scale"]
    ),
    ("Universal inference", "MLE (burn-in=10)"): (
        "Universal inference (burn-in=10)", METHOD_COLORS["universal"]
    ),
    ("Safe t-test (R safestats)", "delta0=0.5"): (
        "Grünwald safe t-test (delta=0.5)", METHOD_COLORS["safe"]
    ),
}

DISTRIBUTION_ORDER = (
    "normal",
    "student_t",
    "contaminated_normal",
    "centered_lognormal",
    "shifted_outlier_contamination",
    "gamma",
)
DISTRIBUTION_LABELS = {
    "normal": "Normal",
    "student_t": "Student t\n(df=3)",
    "contaminated_normal": "Scale\ncontamination",
    "centered_lognormal": "Centered\nlognormal",
    "shifted_outlier_contamination": "Shifted\noutliers",
    "gamma": "Centered gamma\n(shape=0.5)",
}


def save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def select_arms(data: pd.DataFrame, arms: list[tuple]) -> pd.DataFrame:
    mapping = {(method, setting): label for method, setting, label in arms}
    selected = data.copy()
    selected["key"] = list(zip(selected["method"], selected["setting"]))
    selected = selected[selected["key"].isin(mapping)].copy()
    selected["display_method"] = selected["key"].map(mapping)
    return selected.drop(columns="key")


def main_type_i_error(data: pd.DataFrame) -> None:
    null = data[data["effect"].eq(0) & data["horizon"].eq(100)].copy()
    arms = [(method, setting, label) for (method, setting), (label, _) in SELECTED.items()]
    null = select_arms(null, arms)
    repetitions = int(null["repetitions"].max())
    offsets = np.linspace(-0.27, 0.27, len(arms))
    figure, axis = plt.subplots(figsize=panel_figsize())
    for offset, (_, _, label) in zip(offsets, arms):
        group = null[null["display_method"].eq(label)].set_index("distribution")
        group = group.reindex(DISTRIBUTION_ORDER)
        axis.plot(
            np.arange(len(DISTRIBUTION_ORDER)) + offset,
            group["rejection_probability"],
            "o",
            color=dict(SELECTED.values())[label],
            markersize=6.5,
            label=label,
        )
    axis.axhline(ALPHA, color="black", linestyle=":", linewidth=1.4, label=r"$\alpha=0.05$")
    axis.set_xticks(
        np.arange(len(DISTRIBUTION_ORDER)),
        [DISTRIBUTION_LABELS[name] for name in DISTRIBUTION_ORDER],
    )
    axis.set_xlabel("Data-generating distribution")
    axis.set_ylabel(r"Time-uniform type-I error by $n_{\max}=100$")
    axis.set_title(
        f"Type-I error under distributional misspecification ({repetitions:,} repetitions)"
    )
    axis.set_ylim(bottom=0)
    legend_below(figure, axis, ncol=3, bottom=0.17)
    save(figure, MAIN_FIGURES / "type_i_error_misspecification.pdf")


def appendix_type_i_error(data: pd.DataFrame) -> None:
    null = data[data["effect"].eq(0) & data["horizon"].eq(100)].copy()
    repetitions = int(null["repetitions"].max())
    specifications = (
        (
            "scale_invariant",
            "Scale-invariant sensitivity",
            [("Naive repeated t-test", "peek every n", "Peeking t-test")]
            + [
                ("Scale-invariant", f"c={value}", f"Scale-invariant (c={value})")
                for value in ("0.25", "0.5", "1", "2", "5", "10")
            ],
            "Blues",
        ),
        (
            "grunwald_safe_t",
            "Grünwald safe t-test sensitivity",
            [("Naive repeated t-test", "peek every n", "Peeking t-test")]
            + [
                ("Safe t-test (R safestats)", f"delta0={value}", f"Safe t-test (delta={value})")
                for value in ("0.05", "0.1", "0.2", "0.5", "1")
            ],
            "Reds",
        ),
        (
            "universal_inference",
            "Universal inference sensitivity",
            [
                ("Naive repeated t-test", "peek every n", "Peeking t-test"),
                ("Universal inference", "MLE (burn-in=2)", "Universal inference (burn-in=2)"),
                ("Universal inference", "MLE (burn-in=10)", "Universal inference (burn-in=10)"),
                (
                    "Universal inference",
                    "empirical NIG (burn-in=20)",
                    "Universal inference (empirical NIG, burn-in=20)",
                ),
            ],
            "Greens",
        ),
    )
    for slug, title, arms, palette in specifications:
        selected = select_arms(null, arms)
        labels = [arm[2] for arm in arms]
        colors = dict(zip(labels, sns.color_palette(palette, len(labels))))
        colors["Peeking t-test"] = METHOD_COLORS["peeking"]
        figure, axis = plt.subplots(figsize=panel_figsize())
        offsets = np.linspace(-0.32, 0.32, len(labels))
        for offset, label in zip(offsets, labels):
            group = selected[selected["display_method"].eq(label)].set_index("distribution")
            group = group.reindex(DISTRIBUTION_ORDER)
            axis.plot(
                np.arange(len(DISTRIBUTION_ORDER)) + offset,
                group["rejection_probability"],
                "o",
                color=colors[label],
                markersize=6,
                label=label,
            )
        axis.axhline(ALPHA, color="black", linestyle=":", linewidth=1.4, label=r"$\alpha=0.05$")
        axis.set_xticks(
            np.arange(len(DISTRIBUTION_ORDER)),
            [DISTRIBUTION_LABELS[name] for name in DISTRIBUTION_ORDER],
        )
        axis.set_xlabel("Data-generating distribution")
        axis.set_ylabel(r"Time-uniform type-I error by $n_{\max}=100$")
        axis.set_title(f"{title} ({repetitions:,} repetitions)")
        axis.set_ylim(bottom=0)
        legend_below(figure, axis, ncol=3, bottom=0.19)
        save(figure, APPENDIX_FIGURES / f"{slug}_type_i_error.pdf")


def power_arms():
    return (
        (
            "main_selected",
            "Power under IID normal sampling",
            [(method, setting, label) for (method, setting), (label, _) in SELECTED.items()],
            None,
        ),
        (
            "scale_invariant",
            "Scale-invariant power sensitivity",
            [("Naive repeated t-test", "peek every n", "Peeking t-test")]
            + [
                ("Scale-invariant", f"c={value}", f"Scale-invariant (c={value})")
                for value in ("0.25", "0.5", "1", "2", "5", "10")
            ],
            "Blues",
        ),
        (
            "grunwald_safe_t",
            "Grünwald safe t-test power sensitivity",
            [("Naive repeated t-test", "peek every n", "Peeking t-test")]
            + [
                ("Safe t-test (R safestats)", f"delta0={value}", f"Safe t-test (delta={value})")
                for value in ("0.05", "0.1", "0.2", "0.5", "1")
            ],
            "Reds",
        ),
        (
            "universal_inference",
            "Universal inference power sensitivity",
            [
                ("Naive repeated t-test", "peek every n", "Peeking t-test"),
                ("Universal inference", "MLE (burn-in=2)", "Universal inference (burn-in=2)"),
                ("Universal inference", "MLE (burn-in=10)", "Universal inference (burn-in=10)"),
                (
                    "Universal inference",
                    "empirical NIG (burn-in=20)",
                    "Universal inference (empirical NIG, burn-in=20)",
                ),
            ],
            "Greens",
        ),
    )


def power_figures(data: pd.DataFrame) -> None:
    normal = data[data["distribution"].eq("normal") & data["effect"].isin(MAIN_EFFECTS)]
    repetitions = int(normal["repetitions"].max())
    for slug, title, arms, palette in power_arms():
        labels = [arm[2] for arm in arms]
        if palette is None:
            colors = {label: color for label, color in SELECTED.values()}
        else:
            colors = dict(zip(labels, sns.color_palette(palette, len(labels))))
            colors["Peeking t-test"] = METHOD_COLORS["peeking"]
        for horizon in HORIZONS:
            selected = select_arms(normal[normal["horizon"].eq(horizon)], arms)
            figure, axis = plt.subplots(figsize=panel_figsize())
            for label in labels:
                group = selected[selected["display_method"].eq(label)].sort_values("effect")
                axis.plot(
                    group["effect"],
                    group["rejection_probability"],
                    marker="o",
                    linewidth=1.6,
                    markersize=5.5,
                    color=colors[label],
                    label=label,
                )
            axis.axhline(ALPHA, color="black", linestyle=":", linewidth=1.3, label=r"$\alpha=0.05$")
            axis.set_xticks(MAIN_EFFECTS, MAIN_EFFECT_LABELS)
            axis.set_xlabel("Standardized mean effect")
            axis.set_ylabel(rf"Rejection probability by $n_{{\max}}={horizon}$")
            axis.set_title(
                f"{title} ($n_{{\\max}}={horizon}$; {repetitions:,} repetitions)"
            )
            axis.set_ylim(0, 1.02)
            legend_below(figure, axis, ncol=3, bottom=0.18)
            destination = MAIN_FIGURES if slug == "main_selected" else APPENDIX_FIGURES
            filename = (
                f"power_normal_n{horizon}.pdf"
                if slug == "main_selected"
                else f"{slug}_normal_power_n{horizon}.pdf"
            )
            save(figure, destination / filename)

    arms = power_arms()[0][2]
    labels = [arm[2] for arm in arms]
    colors = {label: color for label, color in SELECTED.values()}
    figure, axes = plt.subplots(2, 2, figsize=panel_figsize(2, 2), sharey=True)
    panel_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]
    axes[1, 1].axis("off")
    for axis, horizon in zip(panel_axes, HORIZONS):
        selected = select_arms(normal[normal["horizon"].eq(horizon)], arms)
        for label in labels:
            group = selected[selected["display_method"].eq(label)].sort_values("effect")
            axis.plot(
                group["effect"], group["rejection_probability"],
                marker="o", linewidth=1.5, markersize=4.3,
                color=colors[label], label=label,
            )
        axis.axhline(ALPHA, color="black", linestyle=":", linewidth=1.2, label=r"$\alpha=0.05$")
        axis.set_xticks(MAIN_EFFECTS, MAIN_EFFECT_LABELS)
        axis.set_xlabel("Standardized mean effect")
        axis.set_title(rf"$n_{{\max}}={horizon}$")
        axis.set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("Rejection probability")
    axes[1, 0].set_ylabel("Rejection probability")
    figure.suptitle(f"Power under IID normal sampling ({repetitions:,} repetitions)")
    legend_below(figure, panel_axes, ncol=3, bottom=0.1)
    save(figure, MAIN_FIGURES / "power_normal_horizons.pdf")


def rmst_figures() -> None:
    data = pd.read_csv(RESULTS / "restricted_mean_stopping_time.csv")
    repetitions = int(data["repetitions"].max())
    colors = {label: color for label, color in SELECTED.values()}
    for horizon in HORIZONS:
        subset = data[data["horizon"].eq(horizon)]
        figure, axis = plt.subplots(figsize=panel_figsize())
        for label, color in colors.items():
            group = subset[subset["display_method"].eq(label)].sort_values("effect")
            axis.plot(
                group["effect"], group["restricted_mean_stopping_time"],
                marker="o", linewidth=1.6, markersize=5.5,
                color=color, label=label,
            )
        axis.set_xticks(MAIN_EFFECTS, MAIN_EFFECT_LABELS)
        axis.set_xlabel("Standardized mean effect")
        axis.set_ylabel(r"$E[\min(\tau,n_{\max}+1)]$")
        axis.set_title(
            f"Restricted mean stopping time ($n_{{\\max}}={horizon}$; {repetitions:,} repetitions)"
        )
        axis.set_ylim(0, horizon + 2)
        legend_below(figure, axis, ncol=2, bottom=0.16)
        save(figure, MAIN_FIGURES / f"restricted_mean_stopping_time_n{horizon}.pdf")

    figure, axes = plt.subplots(2, 2, figsize=panel_figsize(2, 2))
    panel_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]
    axes[1, 1].axis("off")
    for axis, horizon in zip(panel_axes, HORIZONS):
        subset = data[data["horizon"].eq(horizon)]
        for label, color in colors.items():
            group = subset[subset["display_method"].eq(label)].sort_values("effect")
            axis.plot(
                group["effect"], group["restricted_mean_stopping_time"],
                marker="o", linewidth=1.5, markersize=4.3,
                color=color, label=label,
            )
        axis.set_xticks(MAIN_EFFECTS, MAIN_EFFECT_LABELS)
        axis.set_xlabel("Standardized mean effect")
        axis.set_title(rf"$n_{{\max}}={horizon}$")
        axis.set_ylim(0, horizon + 2)
    axes[0, 0].set_ylabel(r"$E[\min(\tau,n_{\max}+1)]$")
    axes[1, 0].set_ylabel(r"$E[\min(\tau,n_{\max}+1)]$")
    figure.suptitle(
        f"Restricted mean stopping time under IID normal sampling ({repetitions:,} repetitions)"
    )
    legend_below(figure, panel_axes, ncol=2, bottom=0.1)
    save(figure, MAIN_FIGURES / "restricted_mean_stopping_time_horizons.pdf")


def clustering_figure() -> None:
    data = pd.read_csv(RESULTS / "clustering_illustration.csv")
    labels = {
        "Peeking t-test": ("Peeking t-test", METHOD_COLORS["peeking"]),
        "Scale-invariant (c=2)": ("Scale-invariant (c=2)", METHOD_COLORS["scale"]),
        "Universal inference (burn-in=10)": ("Universal inference (burn-in=10)", METHOD_COLORS["universal"]),
        "Grünwald safe t-test (delta=0.5)": ("Grünwald safe t-test (delta=0.5)", METHOD_COLORS["safe"]),
    }
    figure, axis = plt.subplots(figsize=panel_figsize())
    for method, (label, color) in labels.items():
        group = data[data["method"].eq(method)].sort_values("cluster_icc")
        axis.plot(
            group["cluster_icc"], group["rejection_probability"],
            marker="o", markersize=6.5, linewidth=1.6,
            color=color, label=label,
        )
    axis.axhline(ALPHA, color="black", linestyle=":", linewidth=1.4, label=r"$\alpha=0.05$")
    axis.set_xticks((0, 0.02, 0.05, 0.10, 0.20, 0.40), ("0", "0.02", "0.05", "0.10", "0.20", "0.40"))
    axis.set_xlabel(r"Intracluster correlation $\rho$")
    axis.set_ylabel(r"Time-uniform type-I error by $n_{\max}=100$")
    axis.set_title(
        f"Type-I error under clustered sampling ($m=10$; {int(data['repetitions'].max()):,} repetitions)"
    )
    axis.set_ylim(bottom=0)
    legend_below(figure, axis, ncol=3, bottom=0.17)
    save(figure, MAIN_FIGURES / "type_i_error_clustering.pdf")


def wilson(probability: np.ndarray, repetitions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = norm.ppf(0.975)
    denominator = 1.0 + z**2 / repetitions
    center = (probability + z**2 / (2.0 * repetitions)) / denominator
    radius = z / denominator * np.sqrt(
        probability * (1.0 - probability) / repetitions
        + z**2 / (4.0 * repetitions**2)
    )
    return center - radius, center + radius


def confidence_sequence_figures() -> None:
    wr = pd.read_csv(RESULTS / "wang_ramdas_confidence_sequences.csv")
    ui = pd.read_csv(RESULTS / "universal_confidence_sequences.csv")
    safe_data = pd.read_csv(RESULTS / "safestats_confidence_sequences.csv")
    wr = wr[wr["setting"].eq("c=2") & wr["effect"].eq(0)].copy()
    ui = ui[ui["setting"].eq("MLE (burn-in=10)") & ui["effect"].eq(0)].copy()
    safe_data = safe_data[safe_data["setting"].eq("delta0=0.5") & safe_data["effect"].eq(0)].copy()
    wr["display_method"] = "Wang--Ramdas, c=2"
    ui["display_method"] = "Universal inference, burn-in=10"
    safe_data["display_method"] = "Grünwald, delta=0.5"
    data = pd.concat((wr, ui, safe_data), ignore_index=True)
    colors = {
        "Wang--Ramdas, c=2": METHOD_COLORS["scale"],
        "Universal inference, burn-in=10": METHOD_COLORS["universal"],
        "Grünwald, delta=0.5": METHOD_COLORS["safe"],
    }
    repetitions = int(data["repetitions"].max())

    figure, (coverage_axis, width_axis) = plt.subplots(1, 2, figsize=panel_figsize(1, 2))
    for method, group in data.groupby("display_method", sort=False):
        group = group.sort_values("n")
        color = colors[method]
        linestyle = "--" if method.startswith("Grünwald") else "-"
        coverage_axis.plot(
            group["n"], group["simultaneous_coverage"],
            color=color, linestyle=linestyle, linewidth=2,
            label=method,
        )
        probability = group["simultaneous_coverage"].to_numpy(float)
        lower, upper = wilson(
            probability, group["repetitions"].to_numpy(float)
        )
        if not method.startswith("Grünwald"):
            coverage_axis.fill_between(group["n"], lower, upper, color=color, alpha=0.13)
        eligible = group[group["n"].ge(11)]
        width_axis.plot(
            eligible["n"], eligible["median_width"],
            color=color, linestyle=linestyle, linewidth=2,
            label=method,
        )
        if not method.startswith("Grünwald"):
            width_axis.fill_between(
                eligible["n"], eligible["width_q25"], eligible["width_q75"],
                color=color, alpha=0.13,
            )
    coverage_axis.axhline(0.95, color="black", linestyle=":", linewidth=1.3)
    coverage_axis.set(
        title="Simultaneous coverage",
        xlabel="Sample size",
        ylabel="Coverage through n",
        ylim=(0.94, 1.002),
    )
    width_axis.set(
        title="Confidence-sequence precision",
        xlabel="Sample size",
        ylabel="Median width",
    )
    figure.suptitle(
        f"95% confidence sequences under IID normal sampling ({repetitions:,} repetitions)"
    )
    legend_below(figure, (coverage_axis, width_axis), ncol=3, bottom=0.15)
    save(figure, MAIN_FIGURES / "confidence_sequence_coverage_and_width.pdf")

    comparison = data[data["n"].isin(HORIZONS)].copy()
    if "finite_proportion" not in comparison:
        comparison["finite_proportion"] = 1.0
    else:
        comparison["finite_proportion"] = comparison["finite_proportion"].fillna(1.0)
    comparison[
        [
            "display_method",
            "n",
            "pointwise_coverage",
            "simultaneous_coverage",
            "finite_proportion",
            "median_width",
            "width_q25",
            "width_q75",
            "repetitions",
        ]
    ].rename(columns={"display_method": "method"}).to_csv(
        RESULTS / "selected_confidence_sequence_comparison.csv", index=False
    )

    appendix_specs = (
        ("wang_ramdas", RESULTS / "wang_ramdas_confidence_sequences.csv", "Blues"),
        ("grunwald", RESULTS / "safestats_confidence_sequences.csv", "Reds"),
        ("universal_inference", RESULTS / "universal_confidence_sequences.csv", "Greens"),
    )
    for slug, path, palette in appendix_specs:
        appendix = pd.read_csv(path)
        appendix = appendix[appendix["effect"].eq(0)].copy()
        settings = list(appendix["setting"].drop_duplicates())
        colors_by_setting = dict(zip(settings, sns.color_palette(palette, len(settings))))
        for quantity, ylabel, suffix, ylim in (
            ("simultaneous_coverage", "Simultaneous coverage through n", "coverage", (0.94, 1.002)),
            ("median_width", "Median confidence-sequence width", "width", None),
        ):
            figure, axis = plt.subplots(figsize=panel_figsize())
            for setting in settings:
                group = appendix[appendix["setting"].eq(setting)].sort_values("n")
                if quantity == "median_width":
                    group = group[group["n"].ge(11)]
                axis.plot(
                    group["n"], group[quantity], color=colors_by_setting[setting],
                    linewidth=1.8, label=setting,
                )
                if quantity == "median_width":
                    axis.fill_between(
                        group["n"], group["width_q25"], group["width_q75"],
                        color=colors_by_setting[setting], alpha=0.10,
                    )
            if quantity == "simultaneous_coverage":
                axis.axhline(0.95, color="black", linestyle=":", linewidth=1.3)
            axis.set_xlabel("Sample size")
            axis.set_ylabel(ylabel)
            axis.set_ylim(ylim)
            axis.set_title(
                f"{slug.replace('_', ' ').title()}: 95% confidence-sequence {suffix} ({repetitions:,} repetitions)"
            )
            legend_below(figure, axis, ncol=3, bottom=0.16)
            save(figure, APPENDIX_FIGURES / f"{slug}_confidence_sequence_{suffix}.pdf")


def main() -> None:
    apply_style()
    MAIN_FIGURES.mkdir(parents=True, exist_ok=True)
    APPENDIX_FIGURES.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(RESULTS / "operating_characteristics.csv")
    main_type_i_error(data)
    appendix_type_i_error(data)
    power_figures(data)
    rmst_figures()
    clustering_figure()
    confidence_sequence_figures()
    print(f"Saved final thesis figures under {MAIN_FIGURES.parent}")


if __name__ == "__main__":
    main()
