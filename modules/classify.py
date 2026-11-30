"""
Turns the seven model probabilities into presence/absence flags and the
combined cover description, reproducing the logic of
"script june 2026 no lat longs.R" + "Per waterbody concat results script.R":

* each model's probability is compared (>=) with its maxSensSpec threshold
  (config/thresholds.csv);
* the "present" labels (bare, dryVegBare, dryVeg, greenVeg, veg, wet, water)
  form the cover mix;
* the mix is looked up in config/cover_combinations.csv to get the cover
  description (built from "Cover description rules 2026.csv"; its extra
  flag / flag_reason columns mark logically inconsistent combinations and
  are not used by the app);
* the models in use, and their thresholds, come from config/thresholds.csv;
* a pixel with no valid satellite/background data is "no_data", and a pixel
  where every model says absent is "No prediction".

Rather than building ";"-joined strings and sorting them as the R scripts
did, the lookup is keyed on the *set* of present labels, which gives the same
answer without the string cleaning step.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# The models in use are whatever config/thresholds.csv lists (one row per model,
# named "<cover type>_<extent %>", e.g. "openwater_40"). Each cover type maps to
# the label used in the cover mix / config/cover_combinations.csv. Note the two
# water models: "water" (water including wet soil) is labelled "wet", and
# "openwater" is labelled "water".
COVER_TYPE_LABELS = {
    "bare": "bare",
    "dryVegBare": "dryVegBare",
    "dryVeg": "dryVeg",
    "greenVeg": "greenVeg",
    "veg": "veg",
    "water": "wet",
    "openwater": "water",
}
# order the labels are pasted together in (by cover type)
COVER_TYPE_ORDER = ["bare", "dryVegBare", "dryVeg", "greenVeg", "veg", "water", "openwater"]
COVER_TYPE_DISPLAY = {
    "openwater": "Open water",
    "water": "Wet / water",
    "veg": "Vegetation",
    "greenVeg": "Green vegetation",
    "dryVeg": "Dry vegetation",
    "dryVegBare": "Dry vegetation + bare",
    "bare": "Bare",
}

_THRESHOLDS_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "thresholds.csv")


def _models_from_thresholds(path: str = _THRESHOLDS_CSV) -> list[str]:
    names = pd.read_csv(path)["model"].astype(str).tolist()
    by_type = {}
    for m in names:
        ct = m.rsplit("_", 1)[0]
        if ct not in COVER_TYPE_LABELS:
            raise ValueError(f"{path}: model {m!r} is not one of the cover types {list(COVER_TYPE_LABELS)}")
        if ct in by_type:
            raise ValueError(f"{path}: more than one model for cover type {ct!r}")
        by_type[ct] = m
    missing = set(COVER_TYPE_LABELS) - set(by_type)
    if missing:
        raise ValueError(f"{path}: no model for cover type(s) {sorted(missing)}")
    return [by_type[ct] for ct in COVER_TYPE_ORDER]


MIX_ORDER = _models_from_thresholds()
MODEL_LABELS = {m: COVER_TYPE_LABELS[m.rsplit("_", 1)[0]] for m in MIX_ORDER}
MODEL_DISPLAY = {m: f"{COVER_TYPE_DISPLAY[m.rsplit('_', 1)[0]]} (>={m.rsplit('_', 1)[1]}%)" for m in MIX_ORDER}
OPEN_WATER_MODEL = next(m for m in MIX_ORDER if m.startswith("openwater_"))

NO_DATA = "no_data"
NO_PREDICTION = "No prediction"

# Colours from the WTP shiny app / plotting script
COVER_COLOURS = {
    "Bare": "#D4B483",
    "Bare and dry vegetation": "#B8956A",
    "Bare and green vegetation": "#8B9D5E",
    "Bare and vegetation": "#A8995A",
    "Bare and water": "#8BA8B5",
    "Bare, dry vegetation and water": "#7A8F96",
    "Bare, green vegetation and water": "#6B9E8A",
    "Bare, vegetation and water": "#7D9E82",
    "Bare, green and dry vegetation, and water": "#749C88",
    "Bare, and green and dry vegetation": "#9A9A5A",
    "Bare or dry vegetation": "#C9AC72",
    "Bare or dry vegetation, and green vegetation": "#8F9A5C",
    "Bare or dry vegetation, and vegetation": "#A39C5E",
    "Bare or dry vegetation, and water": "#839AA0",
    "Bare or dry vegetation, green vegetation, and water": "#6E9A86",
    "Bare or dry vegetation, vegetation, and water": "#7F9A84",
    "Green and dry vegetation": "#6E8F3C",
    "Green and dry vegetation, and water": "#4E9078",
    "Dry vegetation": "#C8A45A",
    "Dry vegetation and water": "#7B9EA8",
    "Green vegetation": "#2D6B2D",
    "Green vegetation and water": "#3A8C6E",
    "Vegetation": "#7AAF5A",
    "Vegetation and water": "#5A9E7A",
    "Water": "#1A4A8A",
    NO_PREDICTION: "#D9534F",
    NO_DATA: "#E6E6E6",
}

# display / stacking order of cover descriptions (water first)
COVER_ORDER = [
    "Water", "Green vegetation and water", "Green and dry vegetation, and water", "Vegetation and water",
    "Dry vegetation and water", "Bare or dry vegetation, and water", "Bare and water",
    "Bare, green vegetation and water", "Bare or dry vegetation, green vegetation, and water",
    "Bare, green and dry vegetation, and water", "Bare, vegetation and water",
    "Bare or dry vegetation, vegetation, and water", "Bare, dry vegetation and water",
    "Green vegetation", "Green and dry vegetation", "Vegetation", "Bare and green vegetation",
    "Bare or dry vegetation, and green vegetation", "Bare, and green and dry vegetation", "Bare and vegetation",
    "Bare or dry vegetation, and vegetation", "Dry vegetation", "Bare or dry vegetation",
    "Bare and dry vegetation", "Bare", NO_PREDICTION, NO_DATA,
]



def load_thresholds(path: str) -> dict[str, float]:
    df = pd.read_csv(path)
    return dict(zip(df["model"].astype(str), df["threshold"].astype(float)))


class CoverLookup:
    """Maps a 7-bit presence pattern to a cover description."""

    def __init__(self, combinations_csv: str):
        df = pd.read_csv(combinations_csv, keep_default_na=False)
        by_set: dict[frozenset, str] = {}
        for cmix, desc in zip(df["cmix"], df["cover_description"]):
            parts = frozenset(p.strip() for p in str(cmix).split(",") if p.strip())
            if NO_DATA in parts:
                continue
            by_set[parts] = desc
        self.by_set = by_set
        # pre-compute all 128 bit patterns (bit i = MIX_ORDER[i] present)
        table = []
        for code in range(128):
            labels = frozenset(MODEL_LABELS[m] for i, m in enumerate(MIX_ORDER) if code >> i & 1)
            if not labels:
                table.append(NO_PREDICTION)
            else:
                table.append(by_set.get(labels, "Unmatched combination"))
        self.table = np.array(table, dtype=object)

    def describe(self, binaries: dict[str, np.ndarray], valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (cover_description, cover_mix) arrays."""
        code = np.zeros(len(valid), dtype=np.int16)
        for i, m in enumerate(MIX_ORDER):
            code |= (np.nan_to_num(binaries[m]).astype(np.int16) << i)
        desc = self.table[code]
        desc = np.where(valid, desc, NO_DATA)
        mix_lookup = np.array([
            ", ".join(MODEL_LABELS[m] for i, m in enumerate(MIX_ORDER) if c >> i & 1) for c in range(128)
        ], dtype=object)
        mix = np.where(valid, mix_lookup[code], NO_DATA)
        return desc, mix


def default_paths(app_dir: str) -> tuple[str, str]:
    return (os.path.join(app_dir, "config", "thresholds.csv"),
            os.path.join(app_dir, "config", "cover_combinations.csv"))
