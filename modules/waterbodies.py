"""Loading and searching the waterbodies layer (MWregion_Waterbodies_v1.3).

Merged waterbodies: several polygons (e.g. a wetland and the dam inside it)
can be treated as one waterbody. Its ID is the members' IDs joined with "+"
(sorted, e.g. "70730+70731") and its polygon is the union of the members, so
overlapping or nested polygons are not counted twice. A merged waterbody is
added to the layer the first time its ID is asked for (get() / ensure()), so
the rest of the app - processing, saved results, batch lists, explore - works
with it exactly as with any other waterbody. Merged entries are not shown on
the selection map and are not returned by clicking it.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point

MERGE_SEP = "+"


def merged_id(ids) -> str:
    """ID for a merged waterbody: member IDs, de-duplicated and sorted, joined with '+'."""
    parts = sorted({p.strip() for i in ids for p in str(i).split(MERGE_SEP) if p.strip()}, key=lambda x: (len(x), x))
    return MERGE_SEP.join(parts)


def merge_members(wb_id: str) -> list[str]:
    return [p for p in str(wb_id).split(MERGE_SEP) if p]


def read_layer(path: str) -> gpd.GeoDataFrame:
    """A shapefile/GeoPackage, a GeoParquet file, or a folder of GeoParquet
    parts (the layer shipped in data/waterbodies is split in two to keep each
    file small)."""
    import os
    if os.path.isdir(path):
        parts = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".parquet"))
        if not parts:
            raise FileNotFoundError(f"No .parquet files in {path}")
        return pd.concat([gpd.read_parquet(p) for p in parts], ignore_index=True)
    if str(path).lower().endswith(".parquet"):
        return gpd.read_parquet(path)
    return gpd.read_file(path)


class WaterbodyLayer:
    def __init__(self, path: str, id_field: str = "Unique_ID", label_fields: list[str] | None = None):
        gdf = read_layer(path)
        if id_field not in gdf.columns:
            raise ValueError(f"'{id_field}' is not a column in {path}. Columns: {list(gdf.columns)}")
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf[id_field] = gdf[id_field].astype(str)
        self.id_field = id_field
        self.label_fields = [f for f in (label_fields or []) if f in gdf.columns]
        self.gdf_albers = gdf.to_crs(3577)
        self.gdf_wgs = gdf.to_crs(4326)
        self.gdf_wgs["area_m2"] = self.gdf_albers.geometry.area.round(1)
        self._sindex = self.gdf_wgs.sindex
        lab = self.gdf_wgs[id_field].copy()
        for f in self.label_fields:
            v = self.gdf_wgs[f].fillna("").astype(str)
            lab = lab + np.where(v != "", " | " + v, "")
        self.gdf_wgs["_label"] = lab
        self.gdf_wgs["merged_from"] = None
        self._search = self.gdf_wgs["_label"].str.lower()
        self._n_base = len(self.gdf_wgs)   # rows covered by the spatial index (merged rows are added after)
        self._known = set(self.gdf_wgs[id_field])

    def ensure(self, wb_id) -> bool:
        """True if wb_id is in the layer, adding it first if it is a merged ID
        whose members are all in the layer."""
        wb_id = str(wb_id)
        if wb_id in self._known:
            return True
        parts = merge_members(wb_id)
        if len(parts) < 2 or not all(p in self._known for p in parts):
            return False
        mid = merged_id(parts)
        if mid != wb_id:   # not in the standard form (sorted, no repeats) - use merged_id() first
            return False
        self._add_merged(parts, mid)
        return True

    def _add_merged(self, parts: list[str], mid: str):
        f = self.id_field
        rows_w = self.gdf_wgs[self.gdf_wgs[f].isin(parts)]
        albers = self.gdf_albers.loc[rows_w.index].geometry
        union = shapely.union_all([shapely.make_valid(g) for g in albers])
        rec = {c: None for c in self.gdf_wgs.columns if c != "geometry"}
        rec[f] = mid
        for c in self.label_fields:
            vals = [str(v) for v in rows_w[c] if isinstance(v, str) and v.strip()]
            rec[c] = " + ".join(dict.fromkeys(vals)) if vals else None
        rec["area_m2"] = round(union.area, 1)
        names = rec.get("WB_Name") or ""
        rec["_label"] = f"{mid} | Merged{': ' + names if names else ''}"
        rec["merged_from"] = ", ".join(parts)
        i = int(max(self.gdf_wgs.index.max(), self.gdf_albers.index.max())) + 1
        new_a = gpd.GeoDataFrame({f: [mid]}, geometry=[union], crs=self.gdf_albers.crs, index=[i])
        new_w = gpd.GeoDataFrame({k: [v] for k, v in rec.items()}, geometry=new_a.to_crs(self.gdf_wgs.crs).geometry.values,
                                 crs=self.gdf_wgs.crs, index=[i])
        self.gdf_albers = pd.concat([self.gdf_albers, new_a])
        self.gdf_wgs = pd.concat([self.gdf_wgs, new_w])
        self._search = self.gdf_wgs["_label"].str.lower()
        self._known.add(mid)

    def merged(self) -> gpd.GeoDataFrame:
        """The merged waterbodies added so far (WGS84)."""
        return self.gdf_wgs.iloc[self._n_base:]

    def __len__(self):
        return len(self.gdf_wgs)

    def ids(self) -> list[str]:
        return self.gdf_wgs[self.id_field].tolist()

    def search(self, text: str, limit: int = 200) -> pd.DataFrame:
        text = (text or "").strip().lower()
        df = self.gdf_wgs
        if not text:
            return df.iloc[0:0]
        exact = df[df[self.id_field].str.lower() == text]
        hits = df[self._search.str.contains(text, regex=False)]
        out = pd.concat([exact, hits]).drop_duplicates(self.id_field)
        return out.head(limit)

    def get(self, wb_id: str):
        if not self.ensure(wb_id):
            return None
        sel = self.gdf_wgs[self.gdf_wgs[self.id_field] == str(wb_id)]
        if sel.empty:
            return None
        i = sel.index[0]
        return dict(row=sel.iloc[0], wgs=sel.geometry.iloc[0], albers=self.gdf_albers.geometry.loc[i])

    def at_point(self, lng: float, lat: float, max_dist_m: float = 150.0) -> str | None:
        p = Point(lng, lat)
        idx = list(self._sindex.query(p, predicate="intersects"))
        if idx:
            cand = self.gdf_wgs.iloc[idx]
            # smallest polygon containing the click (nested polygons are common)
            best = cand.iloc[int(np.argmin(self.gdf_albers.geometry.iloc[idx].area.to_numpy()))]
            return best[self.id_field]
        deg = max_dist_m / 90_000
        idx = list(self._sindex.query(p.buffer(deg)))
        if not idx:
            return None
        cand = self.gdf_wgs.iloc[idx]
        d = shapely.distance(cand.geometry.to_numpy(), p)
        return cand.iloc[int(np.argmin(d))][self.id_field]

    def in_bounds(self, south, west, north, east, limit: int = 1500) -> gpd.GeoDataFrame:
        idx = list(self._sindex.query(shapely.box(west, south, east, north)))
        if len(idx) > limit:
            return self.gdf_wgs.iloc[0:0]
        return self.gdf_wgs.iloc[idx]
