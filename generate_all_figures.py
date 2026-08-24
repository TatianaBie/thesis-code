#!/usr/bin/env python3
"""Regenerate every thesis figure from the saved summary tables."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(script: str) -> None:
    subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)


def main() -> None:
    run("make_figures.py")
    run("make_conceptual_figures.py")
    run("validate_outputs.py")
    print(f"All figures are available under {ROOT / 'figures'}")


if __name__ == "__main__":
    main()
