"""Load and clean the raw JSON dataset into a DataFrame."""

import json

import pandas as pd

from src.config import DATA_PATH


def load_dataset(path: str | None = None) -> pd.DataFrame:
    """Read dataset.json and return a clean DataFrame.

    Steps:
        1. Parse JSON, flatten the nested ``_id`` field.
        2. Fill missing ``itemDescription`` with ``itemName`` (they often mirror).
        3. Cast ``itemTotalAmount`` to float.
    """
    path = path or DATA_PATH
    with open(path, "r") as f:
        raw = json.load(f)

    df = pd.json_normalize(raw)
    df.rename(columns={"_id.$oid": "oid"}, inplace=True)

    # Fill missing descriptions with item name
    df["itemDescription"] = df["itemDescription"].fillna("")
    mask = df["itemDescription"].str.strip() == ""
    df.loc[mask, "itemDescription"] = df.loc[mask, "itemName"]

    df["itemTotalAmount"] = df["itemTotalAmount"].astype(float)

    return df
