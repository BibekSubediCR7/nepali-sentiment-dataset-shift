"""Appending rows to the results CSVs."""
import pandas as pd


def append_csv(path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns
        if list(header) != list(df.columns):
            # e.g. three class rows have f1_neutral: rewrite with all columns
            pd.concat([pd.read_csv(path), df], ignore_index=True).to_csv(path, index=False)
            return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
