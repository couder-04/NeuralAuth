"""Write the first 10 rows of the training dataset to a small sample file."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def main():
    # Save to a NEW file: never overwrite the source dataset in place.
    pd.read_csv(DATA_DIR / "dataset.csv").head(10).to_csv(DATA_DIR / "test_dataset.csv", index=False)
    print("Created test_dataset.csv with the top 10 rows.")


if __name__ == "__main__":
    main()
