"""Offline test run: refit the DM head on SNU21 (part of notebook 02) and compare with the committed results/dm_head.csv."""

import os
import shutil
import sys
import time

import nbformat
import pandas as pd
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = "## Part: Dirichlet-multinomial head"
TABLE = os.path.join(ROOT, "results", "dm_head.csv")


def main():
    shutil.copy(TABLE, TABLE + ".committed")
    nb = nbformat.read(os.path.join(ROOT, "notebooks", "02_within_patient.ipynb"), 4)
    start = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith(HEAD))
    end = next(i for i, c in enumerate(nb.cells) if i > start and c.cell_type == "markdown" and c.source.startswith("## Part"))
    part = nbformat.v4.new_notebook()
    part.cells = [c for c in nb.cells[start:end] if c.cell_type == "code"]
    t0 = time.time()
    NotebookClient(part, timeout=3600, kernel_name="python3", resources={"metadata": {"path": os.path.join(ROOT, "notebooks")}}).execute()
    new, old = pd.read_csv(TABLE), pd.read_csv(TABLE + ".committed")
    os.remove(TABLE + ".committed")
    same = new.equals(old)
    print(
        "ran %d cells in %.0f s; results/dm_head.csv %s the committed table"
        % (len(part.cells), time.time() - t0, "matches" if same else "differs from")
    )
    print(new.groupby(["regime", "n"])["dm_fraction"].mean().round(3).to_string())
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
