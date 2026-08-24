#!/usr/bin/env python3
"""Check the frozen specification, compact results, and figure archive."""

from pathlib import Path

import pandas as pd

from config import FIGURES, HORIZONS, MAIN_EFFECTS, REPETITIONS, RESULTS


EXPECTED_MAIN = {
    "type_i_error_misspecification.pdf",
    "type_i_error_clustering.pdf",
    "power_normal_horizons.pdf",
    "restricted_mean_stopping_time_horizons.pdf",
    "confidence_sequence_coverage_and_width.pdf",
}


def main() -> None:
    operating = pd.read_csv(RESULTS / "operating_characteristics.csv")
    assert set(operating["repetitions"]) == {REPETITIONS}
    assert 2.0 not in set(operating["effect"])
    assert set(HORIZONS).issubset(set(operating["horizon"]))
    normal = operating[
        operating["distribution"].eq("normal")
        & operating["effect"].isin(MAIN_EFFECTS)
    ]
    selected = {
        ("Naive repeated t-test", "peek every n"),
        ("Scale-invariant", "c=2"),
        ("Universal inference", "MLE (burn-in=10)"),
        ("Safe t-test (R safestats)", "delta0=0.5"),
    }
    observed = set(zip(normal["method"], normal["setting"]))
    assert selected.issubset(observed)

    unexpected = [path for path in FIGURES.rglob("*") if path.is_file() and path.suffix != ".pdf"]
    assert not unexpected, f"Non-PDF figure files found: {unexpected}"
    main_names = {path.name for path in (FIGURES / "main").glob("*.pdf")}
    assert EXPECTED_MAIN.issubset(main_names)
    pdfs = list(FIGURES.rglob("*.pdf"))
    assert pdfs
    for path in pdfs:
        assert path.read_bytes()[:4] == b"%PDF", f"Invalid PDF: {path}"
    print(f"Validated {len(operating):,} result rows and {len(pdfs)} PDF figures.")


if __name__ == "__main__":
    main()
