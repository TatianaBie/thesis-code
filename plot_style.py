"""Shared visual style for every thesis figure."""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt

from config import (
    LABEL_SIZE,
    LEGEND_SIZE,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    TICK_SIZE,
    TITLE_SIZE,
)


def panel_figsize(nrows: int = 1, ncols: int = 1) -> tuple[float, float]:
    """Figure size that gives every subplot panel the same footprint."""
    return (ncols * PANEL_WIDTH, nrows * PANEL_HEIGHT)


def apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": TICK_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "figure.titlesize": TITLE_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def legend_below(figure, axes, ncol=3, bottom=0.16) -> None:
    """Place one de-duplicated legend immediately below the axes."""
    if not isinstance(axes, Iterable):
        axes = (axes,)
    handles, labels = [], []
    for axis in axes:
        current_handles, current_labels = axis.get_legend_handles_labels()
        for handle, label in zip(current_handles, current_labels):
            if label and not label.startswith("_") and label not in labels:
                handles.append(handle)
                labels.append(label)
        existing = axis.get_legend()
        if existing is not None:
            existing.remove()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=min(ncol, len(labels)),
            frameon=True,
            fontsize=LEGEND_SIZE,
        )
    figure.tight_layout(rect=(0, bottom, 1, 1))
