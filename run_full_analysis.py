#!/usr/bin/env python3
"""Run simulations, confidence sequences, and all final figures."""

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    subprocess.run([sys.executable, "run_simulations.py"], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "run_clustering_illustration.py"], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "run_confidence_sequences.py"], check=True, cwd=ROOT)
    if shutil.which("Rscript") is None:
        raise RuntimeError("Rscript is required for the native safestats confidence sequences.")
    subprocess.run(["Rscript", "run_safestats_confidence_sequences.R"], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "generate_all_figures.py"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
