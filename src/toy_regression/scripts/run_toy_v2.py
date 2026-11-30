"""Run all three paired Toy Regression V2 arms."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.toy_regression.v2_run import main

if __name__ == "__main__":
    main()
