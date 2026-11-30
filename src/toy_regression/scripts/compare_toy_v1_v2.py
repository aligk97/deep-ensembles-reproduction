"""Validate and compare the paired V1 and V2 archives."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.toy_regression.v2_compare import main

if __name__ == "__main__":
    main()
