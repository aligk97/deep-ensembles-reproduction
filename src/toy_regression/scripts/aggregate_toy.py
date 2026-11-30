"""Validate and reuse toy aggregates from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.toy_regression.cli import aggregate_main

if __name__ == "__main__":
    aggregate_main()
