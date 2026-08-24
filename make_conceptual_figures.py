#!/usr/bin/env python3
"""Generate the standalone conceptual figures used in the thesis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from config import ALPHA, CONCEPTUAL_FIGURES, SEED
from plot_style import apply_style, panel_figsize


def save(figure, name: str) -> None:
    CONCEPTUAL_FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(CONCEPTUAL_FIGURES / name, bbox_inches="tight")
    plt.close(figure)


def gaussian_prior_densities() -> None:
    c_values = (0.5, 1, 2)
    x = np.linspace(-5, 5, 1_000)
    figure, axes = plt.subplots(1, 3, figsize=panel_figsize(1, 3), sharex=True)
    for axis, c in zip(axes, c_values):
        axis.plot(x, stats.norm.pdf(x, scale=1.0 / c), color="#2166ac", linewidth=1.7)
        axis.set_ylim(0, 1)
        axis.set_title(rf"$c={c}$")
        axis.set_xlabel(r"Standardized effect $\theta$")
    axes[0].set_ylabel("Density")
    figure.suptitle(r"Gaussian prior $N(0,1/c^2)$")
    figure.tight_layout()
    save(figure, "gaussian_densities.pdf")


def prior_scale_and_boundaries() -> None:
    delta = 0.5
    c = 1.0 / delta
    x = np.linspace(-1.8, 1.8, 1_000)
    density = stats.norm.pdf(x, scale=1.0 / c)
    figure, axis = plt.subplots(figsize=(7.4, 4.3))
    axis.fill_between(x, density, color="#d6e5f2")
    axis.plot(x, density, color="#245684", linewidth=2.0,
              label=r"Wang--Ramdas: Gaussian prior density, scale $1/c$")
    for location in (-delta, delta):
        axis.vlines(location, 0, 0.5, color="#4a90e2", linewidth=3)
        axis.plot(location, 0.5, "o", color="#4a90e2", markersize=6)
    axis.plot([], [], color="#4a90e2", linewidth=3,
              label=r"Grünwald: mass $\frac{1}{2}$ at each boundary $\pm\delta$")
    axis.annotate(
        r"mass $\frac{1}{2}$", xy=(delta, 0.5), xytext=(delta + 0.2, 0.56),
        color="#4a90e2", arrowprops={"arrowstyle": "-", "color": "#4a90e2"},
    )
    axis.annotate(
        "", xy=(0, -0.06), xytext=(delta, -0.06),
        arrowprops={"arrowstyle": "<->", "color": "0.35"},
    )
    axis.text(
        delta / 2, -0.14,
        r"prior standard deviation $1/c$", ha="center", va="top", color="0.45",
    )
    axis.text(
        0.5, -0.25,
        r"Heuristic calibration: match the prior scale $1/c$ to the boundary effect $\delta$",
        transform=axis.transAxes, ha="center", color="0.45",
    )
    axis.text(1.55, 0.025, r"$\theta=\mu/\sigma$", ha="right")
    axis.set_xticks((-delta, 0, delta), (r"$-\delta$", "0", r"$\delta$"))
    axis.set_yticks([])
    axis.set_ylim(-0.32, 1.0)
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.grid(False)
    axis.legend(loc="upper center", ncol=2, frameon=False)
    figure.subplots_adjust(bottom=0.3, top=0.82)
    save(figure, "prior_scale_vs_boundary_points.pdf")
    # Retain the second filename used in earlier thesis drafts.
    figure, axis = plt.subplots(figsize=(7.4, 4.3))
    axis.fill_between(x, density, color="#d6e5f2")
    axis.plot(x, density, color="#245684", linewidth=2.0,
              label=r"Wang--Ramdas: Gaussian prior density, scale $1/c$")
    for location in (-delta, delta):
        axis.vlines(location, 0, 0.5, color="#4a90e2", linewidth=3)
        axis.plot(location, 0.5, "o", color="#4a90e2", markersize=6)
    axis.plot([], [], color="#4a90e2", linewidth=3,
              label=r"Grünwald: mass $\frac{1}{2}$ at each boundary $\pm\delta$")
    axis.set_xticks((-delta, 0, delta), (r"$-\delta$", "0", r"$\delta$"))
    axis.set_yticks([])
    axis.set_ylim(-0.08, 0.95)
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.grid(False)
    axis.legend(loc="upper center", ncol=2, frameon=False)
    figure.tight_layout()
    save(figure, "c_and_delta_relationship.pdf")


def bernoulli_eprocesses() -> None:
    rng = np.random.default_rng(42)
    alternatives = ((0.5, 0.6), (0.6, 0.5))
    figure, axes = plt.subplots(1, 2, figsize=panel_figsize(1, 2), sharey=True)
    for axis, (p0, p1) in zip(axes, alternatives):
        for _ in range(20):
            observations = rng.binomial(1, 0.5, size=1_000)
            factors = np.where(observations == 1, p1 / p0, (1 - p1) / (1 - p0))
            axis.plot(np.arange(1, 1_001), np.cumsum(np.log(factors)), alpha=0.7)
        axis.axhline(np.log(1 / ALPHA), color="#c62828", linestyle="--", linewidth=1.6,
                     label=r"Rejection threshold $\log(1/\alpha)$")
        axis.set_xlabel("Time t")
        axis.set_title(rf"$p_0={p0},\ p_1={p1}$")
    axes[0].set_ylabel(r"$\log M_t$")
    axes[0].legend()
    figure.suptitle(r"Likelihood-ratio e-processes for Bernoulli data ($p=0.5$)")
    figure.tight_layout()
    save(figure, "sprt_results.pdf")


def peeking_type_i_error() -> None:
    rng = np.random.default_rng(123)
    repetitions, initial, additional = 20_000, 100, 20
    paths = rng.binomial(1, 0.5, size=(repetitions, initial + additional))
    rejection = np.zeros_like(paths, dtype=bool)
    for n in range(initial, initial + additional + 1):
        heads = paths[:, :n].sum(axis=1)
        pvalue = 2 * np.minimum(
            stats.binom.cdf(heads, n, 0.5), stats.binom.sf(heads - 1, n, 0.5)
        )
        rejection[:, n - 1] = pvalue < ALPHA
    cumulative = np.maximum.accumulate(rejection[:, initial - 1 :], axis=1)
    looks = (0, 1, 5, 10, 20)
    estimates = [cumulative[:, look].mean() for look in looks]
    figure, axis = plt.subplots(figsize=panel_figsize())
    axis.plot(looks, estimates, "o-", color="black", linewidth=1.5)
    axis.axhline(ALPHA, color="#c62828", linestyle="--", linewidth=1.4,
                 label=r"$\alpha=0.05$")
    axis.set_xticks(looks)
    axis.set_xlabel("Number of possible additional looks")
    axis.set_ylabel("Estimated type-I error")
    axis.set_title(f"Type-I error under repeated peeking ({repetitions:,} repetitions)")
    axis.legend()
    figure.tight_layout()
    save(figure, "type_i_error_peeking.pdf")


def final_wealth_distribution() -> None:
    rng = np.random.default_rng(42)
    flips = rng.binomial(1, 0.5, size=(20_000, 100))
    wealth = np.prod(np.where(flips == 1, 1.05, 0.95), axis=1)
    log_wealth = np.log(wealth)
    sigma = log_wealth.std()
    mu = log_wealth.mean()
    x = np.linspace(wealth.min(), wealth.max(), 500)
    figure, axis = plt.subplots(figsize=panel_figsize())
    axis.hist(wealth, bins=50, density=True, color="lightblue", edgecolor="white",
              label="Simulated wealth")
    axis.plot(x, stats.lognorm.pdf(x, s=sigma, scale=np.exp(mu)), color="black",
              linewidth=1.8, label="Lognormal fit")
    axis.axvline(wealth.mean(), color="#c62828", linestyle="--", label="Mean")
    axis.axvline(np.median(wealth), color="#c62828", label="Median")
    axis.set_xlabel("Final wealth")
    axis.set_ylabel("Density")
    axis.set_title("Distribution of final wealth after 100 bets")
    axis.legend()
    figure.tight_layout()
    save(figure, "final_wealth_distribution.pdf")


def ripr_illustration() -> None:
    p_alt, boundary = 0.6, 0.5
    p_grid = np.linspace(0.05, 0.95, 1_000)
    divergence = (
        p_alt * np.log(p_alt / p_grid)
        + (1 - p_alt) * np.log((1 - p_alt) / (1 - p_grid))
    )
    figure, axis = plt.subplots(figsize=panel_figsize())
    axis.plot(p_grid, divergence, color="black", linewidth=2)
    axis.axvspan(p_grid.min(), boundary, color="grey", alpha=0.15,
                 label=rf"Composite null $p\leq{boundary}$")
    axis.axvline(boundary, color="#2166ac", linestyle="--")
    axis.scatter([boundary], [
        p_alt * np.log(p_alt / boundary)
        + (1 - p_alt) * np.log((1 - p_alt) / (1 - boundary))
    ], color="#2166ac")
    axis.set_xlabel(r"Candidate null parameter $p_0$")
    axis.set_ylabel(r"$D(\mathrm{Ber}(0.6)\Vert\mathrm{Ber}(p_0))$")
    axis.set_title("RIPr as the closest null distribution")
    axis.set_ylim(bottom=0)
    axis.legend()
    figure.tight_layout()
    save(figure, "bernoulli_ripr.pdf")


def main() -> None:
    apply_style()
    gaussian_prior_densities()
    prior_scale_and_boundaries()
    bernoulli_eprocesses()
    peeking_type_i_error()
    final_wealth_distribution()
    ripr_illustration()
    print(f"Saved conceptual figures under {CONCEPTUAL_FIGURES}")


if __name__ == "__main__":
    main()
