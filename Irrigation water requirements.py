"""
Crop Water Use Analysis - Aligned with Pfister et al. (2011)
"Environmental Impacts of Water Use in Global Crop Production"

This script calculates:
1. Water Withdrawal (irrigation water withdrawn from surface/groundwater)
2. Water Consumption (evapotranspiration - water not returned to watershed)
3. Rainwater Contribution (effective precipitation)
4. RED water (water consumption weighted by Water Stress Index)

Key Concepts:
- Blue Water: Irrigation water from surface/groundwater sources
- Green Water: Precipitation and soil moisture
- Water Consumption: ETc (evapotranspiration) - water that doesn't return
- Water Withdrawal: Water taken from sources (higher than consumption due to inefficiency)
- RED Water: Blue water consumption × WSI (accounts for local water scarcity)
"""

import gzip
import os
import re
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION CLASS
# ============================================================

@dataclass
class DataPaths:
    """Configuration for data file paths"""
    koppen_tiff: str
    kc_excel: str
    et0_folder: str
    prec_folder: str
    mirca_unit_asc_gz: str
    mirca_irr_ccc: str
    mirca_raf_ccc: str
    crop_tiff_root: str
    gmia_irr_asc: str
    bws_folder: str

    @classmethod
    def from_config_file(cls, config_path: str):
        """Load paths from a configuration file"""
        import json
        with open(config_path, 'r') as f:
            config = json.load(f)
        return cls(**config['data_paths'])


# ============================================================
# CONSTANTS
# ============================================================

# Irrigation efficiency (typical range: 60-80%)
# This accounts for water lost to runoff, deep percolation, etc.
IRRIGATION_EFFICIENCY = 0.70

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

MONTH_DAYS = {
    1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31
}

# Köppen climate classification
KOPPEN_CODE_MAP = {
    1: "Af", 2: "Am", 3: "As", 4: "Aw",
    5: "BWk", 6: "BWh", 7: "BSh", 8: "BSk",
    9: "Csa", 10: "Csb", 11: "Csc",
    12: "Cwa", 13: "Cwb", 14: "Cwc",
    15: "Cfa", 16: "Cfb", 17: "Cfc",
    18: "Dsa", 19: "Dsb", 20: "Dsc", 21: "Dsd",
    22: "Dwa", 23: "Dwb", 24: "Dwc", 25: "Dwd",
    26: "Dfa", 27: "Dfb", 28: "Dfc", 29: "Dfd",
    30: "ET", 31: "EF"
}

KOPPEN_TO_KC_GROUP = {
    "Af": "tropics", "Am": "tropics", "As": "tropics", "Aw": "tropics",
    "BWk": "subtropics winter rainfall", "BSk": "subtropics winter rainfall",
    "BWh": "subtropics summer rainfall", "BSh": "subtropics summer rainfall",
    "Csa": "subtropics winter rainfall", "Csb": "subtropics winter rainfall",
    "Csc": "subtropics winter rainfall",
    "Cwa": "subtropics summer rainfall", "Cwb": "subtropics summer rainfall",
    "Cwc": "subtropics summer rainfall",
    "Cfa": "oceanic temperate", "Cfb": "oceanic temperate", "Cfc": "oceanic temperate",
    "Dsa": "sub-continental temperate and continental temperate",
    "Dsb": "sub-continental temperate and continental temperate",
    "Dwa": "sub-continental temperate and continental temperate",
    "Dwb": "sub-continental temperate and continental temperate",
    "Dfa": "sub-continental temperate and continental temperate",
    "Dfb": "sub-continental temperate and continental temperate",
    "Dsc": "sub-continental boreal, continental boreal and polar/arctic",
    "Dsd": "sub-continental boreal, continental boreal and polar/arctic",
    "Dwc": "sub-continental boreal, continental boreal and polar/arctic",
    "Dwd": "sub-continental boreal, continental boreal and polar/arctic",
    "Dfc": "sub-continental boreal, continental boreal and polar/arctic",
    "Dfd": "sub-continental boreal, continental boreal and polar/arctic",
    "ET": "sub-continental boreal, continental boreal and polar/arctic",
    "EF": "sub-continental boreal, continental boreal and polar/arctic"
}

# MIRCA crop mapping
MIRCA_TO_FAOSTAT_NAME = {
    1: "Wheat", 2: "Maize", 3: "Rice, Paddy", 4: "Barley", 5: "Rye",
    6: "Millet", 7: "Sorghum", 8: "Soybeans", 9: "Sunflower Seed",
    10: "Potatoes", 11: "Cassava", 12: "Sugar Cane", 13: "Sugar Beets",
    14: "Oil Palm Fruit", 15: "Rapeseed", 16: "Groundnuts in Shell",
    17: "Peas, Dry", 18: "Oranges", 19: "Dates", 20: "Grapes",
    21: "Seed Cotton", 22: "Cocoa Beans", 23: "Coffee, Green",
    24: "Fruit Fresh nes", 25: "Alfalfa for Forage+Silage",
    26: "Vegetables Fresh nes",
}

CROP_ALIAS = {
    "wheat": 1, "maize": 2, "corn": 2, "rice": 3, "rice, paddy": 3,
    "barley": 4, "rye": 5, "millet": 6, "sorghum": 7,
    "soybean": 8, "soybeans": 8, "sunflower": 9,
    "potato": 10, "potatoes": 10, "cassava": 11,
    "sugar cane": 12, "sugarcane": 12, "sugar beet": 13, "sugar beets": 13,
    "oil palm": 14, "palm oil": 14, "rapeseed": 15, "canola": 15,
    "groundnut": 16, "groundnuts": 16, "peanut": 16,
    "pulse": 17, "pea": 17, "lentil": 17, "chickpea": 17,
    "citrus": 18, "orange": 18, "date": 19, "grape": 20, "grapes": 20,
    "cotton": 21, "seed cotton": 21, "cocoa": 22, "coffee": 23, "alfalfa": 25,
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def norm_text(x):
    """Normalize text by removing extra whitespace"""
    if pd.isna(x):
        return ""
    x = str(x).replace("\n", " ").replace("\r", " ").strip()
    return re.sub(r"\s+", " ", x)


def norm_key(x):
    """Normalize text for use as a key"""
    x = norm_text(x).lower().replace("_", " ")
    return re.sub(r"\s+", " ", x).strip()


def safe_float(v, default=np.nan):
    """Safely convert to float"""
    try:
        return float(v)
    except Exception:
        return default


def safe_int(v, default=30):
    """Safely convert to int"""
    try:
        if pd.isna(v):
            return default
        return int(float(v))
    except Exception:
        return default


# ============================================================
# RASTER OPERATIONS
# ============================================================

def sample_raster(path: str, lon: float, lat: float) -> float:
    """Sample a raster file at a specific location"""
    import rasterio

    with rasterio.open(path) as ds:
        try:
            row, col = ds.index(lon, lat)
        except Exception:
            from rasterio.transform import rowcol
            row, col = rowcol(ds.transform, lon, lat)

        if row < 0 or col < 0 or row >= ds.height or col >= ds.width:
            raise ValueError(f"Location outside raster extent: {path}")

        val = ds.read(1)[row, col]
        nodata = ds.nodata

        if nodata is not None:
            try:
                if np.isclose(val, nodata, equal_nan=True):
                    raise ValueError(f"Nodata in raster: {path}")
            except TypeError:
                if val == nodata:
                    raise ValueError(f"Nodata in raster: {path}")

        try:
            if np.isnan(val):
                raise ValueError(f"Nodata in raster: {path}")
        except TypeError:
            pass

        return float(val)


class AsciiGridSampler:
    """Sample values from ASCII grid files"""
    _cache = {}

    @classmethod
    def _load(cls, path):
        if path in cls._cache:
            return cls._cache[path]

        print(f"  Loading ASCII grid: {Path(path).name} ...", end=" ", flush=True)

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            header = {}
            for _ in range(6):
                parts = f.readline().strip().split()
                if len(parts) < 2:
                    raise ValueError(f"Invalid ASCII header in {path}")
                header[parts[0].lower()] = float(parts[1])
            data = np.loadtxt(f)

        cls._cache[path] = (header, data)
        print(f"done ({data.shape[0]} x {data.shape[1]})")
        return cls._cache[path]

    @classmethod
    def sample(cls, path, lon, lat):
        header, data = cls._load(path)

        ncols = int(header["ncols"])
        nrows = int(header["nrows"])
        xll = header["xllcorner"]
        yll = header["yllcorner"]
        cellsize = header["cellsize"]
        nodata = header.get("nodata_value", -9999)

        yur = yll + nrows * cellsize
        col = int((lon - xll) / cellsize)
        row = int((yur - lat) / cellsize)

        if row < 0 or col < 0 or row >= nrows or col >= ncols:
            raise ValueError(f"Location outside ASCII grid extent: {path}")

        val = float(data[row, col])

        if np.isclose(val, nodata):
            return 0.0

        return val


# ============================================================
# CLIMATE AND KC PARAMETERS
# ============================================================

class ClimateData:
    """Handle climate-related data and Kc parameters"""

    def __init__(self, paths: DataPaths):
        self.paths = paths
        self._kc_cache = None

    def get_climate_group(self, lat: float, lon: float) -> Tuple[int, str, str]:
        """Get Köppen climate classification and FAO climate group"""
        val = sample_raster(self.paths.koppen_tiff, lon, lat)
        code = int(round(val))

        koppen = KOPPEN_CODE_MAP.get(code)
        if koppen is None:
            raise ValueError(f"Köppen numeric code not mapped: {code}")

        climate_group = KOPPEN_TO_KC_GROUP.get(koppen)
        if climate_group is None:
            raise ValueError(f"Köppen class not mapped to Kc climate group: {koppen}")

        return code, koppen, climate_group

    def load_kc_table(self):
        """Load and parse the FAO Kc Excel file"""
        if self._kc_cache is not None:
            return self._kc_cache

        raw = pd.read_excel(self.paths.kc_excel, sheet_name="Crop Kc Data", header=None)

        top = raw.iloc[0].fillna("")
        sub = raw.iloc[2].fillna("")

        columns = []
        current_group = ""

        for i in range(raw.shape[1]):
            top_val = norm_text(top.iloc[i])
            sub_val = norm_text(sub.iloc[i])

            if top_val:
                current_group = top_val

            if i == 0:
                columns.append("crop_code")
            elif i == 1:
                columns.append("crop")
            else:
                if current_group or sub_val:
                    columns.append(f"{current_group}__{sub_val}")
                else:
                    columns.append(f"col_{i}")

        df = raw.iloc[3:].copy()
        df.columns = columns
        df = df.dropna(how="all").reset_index(drop=True)
        df["crop"] = df["crop"].astype(str).str.strip()

        self._kc_cache = df
        return self._kc_cache

    def get_kc_params(self, crop_name: str, climate_group: str) -> Dict:
        """Get Kc parameters for a specific crop and climate"""
        kc_df = self.load_kc_table()

        # Find crop row
        row = kc_df[kc_df["crop"].str.lower() == crop_name.lower()]
        if row.empty:
            row = kc_df[kc_df["crop"].str.lower().str.contains(crop_name.lower(), na=False)]
        if row.empty:
            sample = kc_df["crop"].dropna().astype(str).unique().tolist()[:30]
            raise ValueError(f"Crop not found in Kc table: {crop_name}. Example crops: {sample}")

        row = row.iloc[0]

        # Find climate-specific columns
        cols = self._find_kc_columns(kc_df, climate_group)

        return {
            "kc_ini": safe_float(row[cols["kc_ini"]]),
            "kc_mid": safe_float(row[cols["kc_mid"]]),
            "kc_end": safe_float(row[cols["kc_end"]]),
            "L_ini": safe_int(row[cols["L_ini"]]),
            "L_dev": safe_int(row[cols["L_dev"]]),
            "L_mid": safe_int(row[cols["L_mid"]]),
            "L_late": safe_int(row[cols["L_late"]]),
            "planting_date": norm_text(row[cols["planting_date"]]) if cols["planting_date"] else "",
            "crop_name": str(row["crop"]).strip(),
            "crop_code": row["crop_code"],
        }

    def _find_kc_columns(self, df, climate_group):
        """Find the appropriate Kc columns for a climate group"""
        climate_norm = norm_key(climate_group)
        candidates = [c for c in df.columns if "__" in c]

        matched = []
        for c in candidates:
            left, right = c.split("__", 1)
            if norm_key(left) == climate_norm:
                matched.append((c, norm_key(right)))

        if not matched:
            available = sorted(set([norm_text(c.split("__", 1)[0]) for c in candidates]))
            raise ValueError(
                f"No Excel climate block matched: {climate_group}. "
                f"Available groups: {available}"
            )

        out = {
            "kc_ini": None, "kc_mid": None, "kc_end": None,
            "L_ini": None, "L_dev": None, "L_mid": None, "L_late": None,
            "planting_date": None,
        }

        for full_col, sub_norm in matched:
            if sub_norm == "kc ini":
                out["kc_ini"] = full_col
            elif sub_norm == "kc mid":
                out["kc_mid"] = full_col
            elif sub_norm == "kc end":
                out["kc_end"] = full_col
            elif sub_norm in ["initial stage", "initial stage "]:
                out["L_ini"] = full_col
            elif sub_norm in ["dev. stage", "dev stage", "development stage"]:
                out["L_dev"] = full_col
            elif sub_norm in ["mid. stage", "mid stage"]:
                out["L_mid"] = full_col
            elif sub_norm in ["late stage", "late-stage"]:
                out["L_late"] = full_col
            elif sub_norm in ["planting/ green up date", "planting/green up date", "planting date"]:
                out["planting_date"] = full_col

        missing = [k for k in ["kc_ini", "kc_mid", "kc_end", "L_ini", "L_dev", "L_mid", "L_late"]
                   if out[k] is None]
        if missing:
            raise ValueError(f"Missing required columns under climate block '{climate_group}': {missing}")

        return out


# ============================================================
# MIRCA CALENDAR DATA
# ============================================================

class MircaData:
    """Handle MIRCA growing season calendar data"""

    def __init__(self, paths: DataPaths):
        self.paths = paths
        self._unit_grid = None
        self._unit_header = None
        self._ccc_cache = {}

    def get_unit_code(self, lat: float, lon: float) -> int:
        """Get MIRCA unit code for a location"""
        if self._unit_grid is None:
            self._load_unit_grid()

        h = self._unit_header
        xll = h["xllcorner"]
        yll = h["yllcorner"]
        cs = h["cellsize"]
        nr = int(h["nrows"])
        yur = yll + nr * cs

        col = int((lon - xll) / cs)
        row = int((yur - lat) / cs)

        col = max(0, min(col, self._unit_grid.shape[1] - 1))
        row = max(0, min(row, self._unit_grid.shape[0] - 1))

        val = int(self._unit_grid[row, col])
        nodata = int(h.get("nodata_value", -9999))

        if val == nodata:
            raise ValueError(f"NODATA at lat={lat}, lon={lon} in unit grid")

        return val

    def _load_unit_grid(self):
        """Load MIRCA unit grid"""
        print(f"  Loading MIRCA unit grid ...", end=" ", flush=True)

        rows = []
        with gzip.open(self.paths.mirca_unit_asc_gz, "rt") as f:
            hdr = {}
            for _ in range(6):
                k, v = f.readline().split()
                hdr[k.lower()] = float(v)

            for line in f:
                line = line.strip()
                if line:
                    rows.append(line.split())

        self._unit_header = hdr
        self._unit_grid = np.array(rows, dtype=np.int32)
        print(f"done ({self._unit_grid.shape[0]} x {self._unit_grid.shape[1]})")

    def get_growing_months(self, unit_code: int, crop_name: str) -> List[int]:
        """Get growing season months for a crop"""
        mirca_class = self._crop_name_to_mirca_class(crop_name)

        best_area = -1.0
        best_start = None
        best_end = None

        for path in [self.paths.mirca_irr_ccc, self.paths.mirca_raf_ccc]:
            ccc = self._get_ccc(path)
            rows = ccc[(ccc["unit_code"] == unit_code) & (ccc["crop_class"] == mirca_class)]

            for _, row in rows.iterrows():
                n_sub = int(row["n_subcrops"]) if not pd.isna(row["n_subcrops"]) else 0

                for sc in range(1, n_sub + 1):
                    area = row.get(f"sc{sc}_area", 0.0) or 0.0
                    start = row.get(f"sc{sc}_start", None)
                    end = row.get(f"sc{sc}_end", None)

                    if start and end and area > best_area:
                        best_area = area
                        best_start = int(start)
                        best_end = int(end)

        if best_start is None:
            print("  [INFO] No MIRCA calendar found -> using full year")
            return list(range(1, 13))

        return self._months_between(best_start, best_end)

    def _crop_name_to_mirca_class(self, crop):
        """Convert crop name to MIRCA class number"""
        key = crop.lower().strip()
        if key in CROP_ALIAS:
            return CROP_ALIAS[key]

        for alias, cls in CROP_ALIAS.items():
            if key in alias or alias in key:
                return cls

        print(f"  [WARN] '{crop}' not mapped exactly to MIRCA class -> defaulting to Wheat (1)")
        return 1

    def _get_ccc(self, path):
        """Load MIRCA cropping calendar"""
        if path not in self._ccc_cache:
            print(f"  Loading MIRCA calendar: {Path(path).name} ...", end=" ", flush=True)
            self._ccc_cache[path] = self._parse_ccc(path)
            print(f"done ({len(self._ccc_cache[path])} records)")
        return self._ccc_cache[path]

    def _parse_ccc(self, filepath):
        """Parse MIRCA condensed cropping calendar file"""
        records = []

        with gzip.open(filepath, "rt") if filepath.endswith(".gz") else open(filepath, "r") as f:
            for _ in range(4):
                f.readline()

            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue

                try:
                    unit = int(parts[0])
                    crop = int(parts[1])
                    n_sc = int(parts[2])
                except ValueError:
                    continue

                rec = {
                    "unit_code": unit,
                    "crop_class": crop,
                    "n_subcrops": n_sc
                }

                for sc in range(1, 6):
                    base = 3 + (sc - 1) * 3
                    if base + 2 < len(parts):
                        try:
                            rec[f"sc{sc}_area"] = float(parts[base])
                            rec[f"sc{sc}_start"] = int(parts[base + 1])
                            rec[f"sc{sc}_end"] = int(parts[base + 2])
                        except Exception:
                            rec[f"sc{sc}_area"] = 0.0
                            rec[f"sc{sc}_start"] = None
                            rec[f"sc{sc}_end"] = None
                    else:
                        rec[f"sc{sc}_area"] = 0.0
                        rec[f"sc{sc}_start"] = None
                        rec[f"sc{sc}_end"] = None

                records.append(rec)

        return pd.DataFrame(records)

    @staticmethod
    def _months_between(start, end):
        """Get list of months between start and end"""
        months = []
        m = start

        while True:
            months.append(m)
            if m == end:
                break
            m = m % 12 + 1
            if len(months) > 12:
                break

        return months


# ============================================================
# MONTHLY ENVIRONMENTAL DATA
# ============================================================

class EnvironmentalData:
    """Handle ET0, precipitation, and water stress data"""

    def __init__(self, paths: DataPaths):
        self.paths = paths

    def read_et0(self, lon: float, lat: float) -> Dict[int, float]:
        """Read monthly reference evapotranspiration (ET0) in mm"""
        et0 = {}
        for m in range(1, 13):
            path = os.path.join(self.paths.et0_folder, f"et0_v3_{m:02d}.tif")
            if not os.path.exists(path):
                raise FileNotFoundError(f"ET0 file missing: {path}")
            et0[m] = sample_raster(path, lon, lat)
        return et0

    def read_precipitation(self, lon: float, lat: float) -> Dict[int, float]:
        """Read monthly precipitation in mm"""
        prec = {}
        prec_files = {
            1: "perc_01.tif", 2: "perc_02.tif", 3: "perc_03.tif", 4: "perc_04.tif",
            5: "perc_05.tif", 6: "perc_06.tif", 7: "perc_07.tif", 8: "perc_08.tif",
            9: "perc_09.tif", 10: "perc_10.tif", 11: "perc_11.tif", 12: "perc_12.tif",
        }
        for m in range(1, 13):
            path = os.path.join(self.paths.prec_folder, prec_files[m])
            if not os.path.exists(path):
                raise FileNotFoundError(f"Precipitation file missing: {path}")
            prec[m] = sample_raster(path, lon, lat)
        return prec

    def read_bws(self, lon: float, lat: float) -> Dict[int, float]:
        """Read monthly Blue Water Stress (WSI) values [0-1]"""
        bws = {}
        bws_files = {
            1: "bws_01.tif", 2: "bws_02.tif", 3: "bws_03.tif", 4: "bws_04.tif",
            5: "bws_05.tif", 6: "bws_06.tif", 7: "bws_07.tif", 8: "bws_08.tif",
            9: "bws_09.tif", 10: "bws_10.tif", 11: "bws_11.tif", 12: "bws_12.tif",
        }
        for m in range(1, 13):
            path = os.path.join(self.paths.bws_folder, bws_files[m])
            if not os.path.exists(path):
                raise FileNotFoundError(f"BWS file missing: {path}")

            raw_val = sample_raster(path, lon, lat)
            bws[m] = self._normalize_wsi_value(raw_val)

        return bws

    @staticmethod
    def _normalize_wsi_value(raw_val):
        """Normalize WSI to 0-1 range"""
        if raw_val < 0:
            return 0.0
        if raw_val <= 1.0:
            return float(raw_val)
        if raw_val <= 100.0:
            return float(raw_val) / 100.0
        raise ValueError(f"BWS/WSI value seems invalid (>100): {raw_val}")


# ============================================================
# CROPLAND AND IRRIGATION DATA
# ============================================================

class CroplandData:
    """Handle cropland fraction and irrigation data"""

    def __init__(self, paths: DataPaths):
        self.paths = paths

    def get_cropland_fraction(self, crop_name: str, lon: float, lat: float) -> Tuple[float, str]:
        """Get fraction of land used for this crop [0-1]"""
        tif_path = self._find_crop_fraction_tif(crop_name)
        val = sample_raster(tif_path, lon, lat)

        if val < 0:
            raise ValueError(f"Negative cropland fraction value found: {val} from {tif_path}")

        if val > 1.0:
            if val <= 100.0:
                val = val / 100.0
            else:
                raise ValueError(f"Cropland fraction value seems invalid (>100): {val} from {tif_path}")

        return float(val), tif_path

    def get_irrigation_fraction(self, lon: float, lat: float) -> float:
        """Get fraction of agricultural land that is irrigated [0-1]"""
        val = AsciiGridSampler.sample(self.paths.gmia_irr_asc, lon, lat)

        if val < 0:
            val = 0.0

        if val > 100.0:
            raise ValueError(f"GMIA irrigation percentage invalid (>100): {val}")

        return float(val) / 100.0

    def _find_crop_fraction_tif(self, crop_name):
        """Find the HarvestedAreaFraction TIFF for a crop"""
        crop_slug = self._slugify_crop_name(crop_name)
        crop_folder = os.path.join(self.paths.crop_tiff_root, crop_slug)

        if not os.path.isdir(crop_folder):
            raise FileNotFoundError(
                f"Crop folder not found for '{crop_name}'. Expected: {crop_folder}"
            )

        preferred = os.path.join(crop_folder, f"{crop_slug}_HarvestedAreaFraction.tif")
        if os.path.exists(preferred):
            return preferred

        candidates = []
        for fn in os.listdir(crop_folder):
            fn_low = fn.lower()
            if fn_low.endswith(".tif") and "harvestedareafraction" in fn_low:
                candidates.append(os.path.join(crop_folder, fn))

        if len(candidates) == 1:
            return candidates[0]

        if len(candidates) > 1:
            raise RuntimeError(
                f"Multiple HarvestedAreaFraction TIFFs found for '{crop_name}': {candidates}"
            )

        raise FileNotFoundError(
            f"No HarvestedAreaFraction TIFF found in crop folder: {crop_folder}"
        )

    @staticmethod
    def _slugify_crop_name(name):
        """Convert crop name to slug format for folder names"""
        s = norm_key(name)
        s = s.replace(",", "").replace("-", "").replace("/", "")
        s = s.replace("(", "").replace(")", "")
        s = re.sub(r"\s+", "", s)
        return s


# ============================================================
# WATER CALCULATION ENGINE
# ============================================================

class WaterCalculator:
    """Main water use calculation engine"""

    def __init__(self, paths: DataPaths):
        self.climate = ClimateData(paths)
        self.mirca = MircaData(paths)
        self.env = EnvironmentalData(paths)
        self.cropland = CroplandData(paths)

    def calculate_monthly_kc(self, growing_months: List[int], kc_par: Dict) -> Dict[int, float]:
        """
        Calculate monthly Kc values within growing season
        Based on Pfister et al. (2011) methodology
        """
        kc_ini = kc_par["kc_ini"]
        kc_mid = kc_par["kc_mid"]
        kc_end = kc_par["kc_end"]

        L_ini = kc_par["L_ini"]
        L_dev = kc_par["L_dev"]
        L_mid = kc_par["L_mid"]
        L_late = kc_par["L_late"]

        total_days = L_ini + L_dev + L_mid + L_late
        if total_days <= 0:
            raise ValueError("Invalid total crop stage length. Check Kc Excel values.")

        # Create daily Kc profile
        daily = np.zeros(total_days, dtype=float)
        daily[:L_ini] = kc_ini

        if L_dev > 0:
            daily[L_ini:L_ini + L_dev] = np.linspace(kc_ini, kc_mid, L_dev)

        daily[L_ini + L_dev:L_ini + L_dev + L_mid] = kc_mid

        if L_late > 0:
            daily[L_ini + L_dev + L_mid:] = np.linspace(kc_mid, kc_end, L_late)

        # Map to months
        season_days = sum(MONTH_DAYS[m] for m in growing_months)
        scale = total_days / season_days if season_days > 0 else 1.0

        monthly_kc = {}
        day_cursor = 0

        for month in growing_months:
            n_days = MONTH_DAYS[month]
            n_scaled = int(round(n_days * scale))

            s = min(day_cursor, total_days - 1)
            e = min(day_cursor + n_scaled, total_days)

            monthly_kc[month] = float(np.mean(daily[s:e])) if s < e else float(daily[s])
            day_cursor += n_scaled

        return monthly_kc

    def calculate_effective_precipitation(self, prec_mm: float, etc_mm: float) -> float:
        """
        Calculate effective precipitation using USDA SCS method
        Pfister et al. used average of two methods; we use one for simplicity
        """
        if prec_mm < 0:
            return 0.0

        # USDA SCS method
        if prec_mm <= 250:
            pe = prec_mm * (125 - 0.2 * prec_mm) / 125
        else:
            pe = 125 + 0.1 * prec_mm

        # Pe cannot exceed ETc
        return min(pe, etc_mm)

    def calculate(
            self,
            lat: float,
            lon: float,
            crop_name: str,
            yield_kg_per_ha: float,
            verbose: bool = True
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Calculate water withdrawal, consumption, and scarcity impacts

        Returns:
            (monthly_dataframe, summary_dict)
        """
        if yield_kg_per_ha <= 0:
            raise ValueError("Harvested yield must be greater than 0 kg/ha.")

        # Get climate and crop parameters
        kop_code, kop_str, climate_grp = self.climate.get_climate_group(lat, lon)
        kc_par = self.climate.get_kc_params(crop_name, climate_grp)

        # Get growing season
        unit_code = self.mirca.get_unit_code(lat, lon)
        growing_months = self.mirca.get_growing_months(unit_code, crop_name)
        monthly_kc = self.calculate_monthly_kc(growing_months, kc_par)

        # Get environmental data
        et0 = self.env.read_et0(lon, lat)
        prec = self.env.read_precipitation(lon, lat)
        bws = self.env.read_bws(lon, lat)

        # Get cropland and irrigation fractions
        cropland_fraction, cropland_tif_path = self.cropland.get_cropland_fraction(crop_name, lon, lat)
        irrigation_fraction = self.cropland.get_irrigation_fraction(lon, lat)
        irrcropland_fraction = cropland_fraction * irrigation_fraction

        # Calculate monthly values
        rows = []
        for m in range(1, 13):
            in_season = m in growing_months
            kc_val = monthly_kc.get(m, np.nan)

            et0_month = et0[m]
            p_month = prec[m]
            wsi_month = bws[m]

            # Crop evapotranspiration (mm/month)
            etc_month = kc_val * et0_month if in_season else 0.0

            # Effective precipitation (mm/month)
            pe_month = self.calculate_effective_precipitation(p_month, etc_month) if in_season else 0.0

            # Irrigation water requirement (mm/month)
            iwr_month = max(etc_month - pe_month, 0.0) if in_season else 0.0

            # === WATER CONSUMPTION (Pfister et al. 2011) ===

            # Full-irrigation blue water consumption (m3/ha/month)
            bw_cropwat_m3_ha = iwr_month * 10.0

            # Deficit irrigation blue water consumption (m3/ha/month)
            bw_deficit_m3_ha = bw_cropwat_m3_ha * irrcropland_fraction

            # Expected blue water consumption (arithmetic mean) (m3/ha/month)
            bw_expected_m3_ha = (bw_cropwat_m3_ha + bw_deficit_m3_ha) / 2.0

            # Total water consumption (ETc) (m3/ha/month)
            tw_consumption_m3_ha = etc_month * 10.0

            # Green water consumption (m3/ha/month)
            gw_consumption_m3_ha = pe_month * 10.0

            # === WATER WITHDRAWAL (estimated from consumption) ===
            # Withdrawal accounts for irrigation efficiency
            # Some withdrawn water returns as runoff/percolation

            bw_withdrawal_m3_ha = bw_expected_m3_ha / IRRIGATION_EFFICIENCY if IRRIGATION_EFFICIENCY > 0 else bw_expected_m3_ha

            # === RED WATER (Pfister et al. 2011) ===
            # Water consumption weighted by water stress
            red_water_m3eq_ha = bw_expected_m3_ha * wsi_month

            rows.append({
                "month": m,
                "month_name": MONTH_NAMES[m - 1],
                "in_season": in_season,
                "kc": round(kc_val, 4) if in_season else np.nan,

                # Environmental inputs
                "et0_mm": round(et0_month, 2),
                "precipitation_mm": round(p_month, 2),
                "effective_precipitation_mm": round(pe_month, 2),
                "wsi": round(wsi_month, 4),

                # Evapotranspiration (water consumption)
                "etc_mm": round(etc_month, 2),
                "iwr_mm": round(iwr_month, 2),

                # Water consumption breakdown (m3/ha/month)
                "total_water_consumption_m3_ha": round(tw_consumption_m3_ha, 3),
                "green_water_consumption_m3_ha": round(gw_consumption_m3_ha, 3),  # Rainwater
                "blue_water_consumption_cropwat_m3_ha": round(bw_cropwat_m3_ha, 3),  # Full irrigation
                "blue_water_consumption_deficit_m3_ha": round(bw_deficit_m3_ha, 3),  # Deficit irrigation
                "blue_water_consumption_expected_m3_ha": round(bw_expected_m3_ha, 3),  # Expected (mean)

                # Water withdrawal (m3/ha/month)
                "blue_water_withdrawal_m3_ha": round(bw_withdrawal_m3_ha, 3),

                # Scarcity-weighted impact
                "red_water_m3eq_ha": round(red_water_m3eq_ha, 3),
            })

        df = pd.DataFrame(rows)

        # Calculate seasonal totals
        seasonal_etc_mm = float(df["etc_mm"].sum())
        seasonal_iwr_mm = float(df["iwr_mm"].sum())
        seasonal_pe_mm = float(df["effective_precipitation_mm"].sum())

        tw_consumption_m3_ha = float(df["total_water_consumption_m3_ha"].sum())
        gw_consumption_m3_ha = float(df["green_water_consumption_m3_ha"].sum())
        bw_consumption_expected_m3_ha = float(df["blue_water_consumption_expected_m3_ha"].sum())
        bw_withdrawal_m3_ha = float(df["blue_water_withdrawal_m3_ha"].sum())
        red_water_m3eq_ha = float(df["red_water_m3eq_ha"].sum())

        # Per kg values
        tw_consumption_m3_kg = tw_consumption_m3_ha / yield_kg_per_ha
        gw_consumption_m3_kg = gw_consumption_m3_ha / yield_kg_per_ha
        bw_consumption_expected_m3_kg = bw_consumption_expected_m3_ha / yield_kg_per_ha
        bw_withdrawal_m3_kg = bw_withdrawal_m3_ha / yield_kg_per_ha
        red_water_m3eq_kg = red_water_m3eq_ha / yield_kg_per_ha

        # Store metadata
        df.attrs["koppen"] = kop_str
        df.attrs["climate_group"] = climate_grp
        df.attrs["unit_code"] = unit_code
        df.attrs["crop_name"] = kc_par["crop_name"]
        df.attrs["planting_date"] = kc_par["planting_date"]

        summary = {
            # Seasonal totals (mm)
            "seasonal_etc_mm": seasonal_etc_mm,
            "seasonal_iwr_mm": seasonal_iwr_mm,
            "seasonal_pe_mm": seasonal_pe_mm,

            # Yield
            "yield_kg_ha": yield_kg_per_ha,

            # Water consumption (m3/ha)
            "total_water_consumption_m3_ha": tw_consumption_m3_ha,
            "green_water_consumption_m3_ha": gw_consumption_m3_ha,
            "blue_water_consumption_m3_ha": bw_consumption_expected_m3_ha,

            # Water consumption (m3/kg)
            "total_water_consumption_m3_kg": tw_consumption_m3_kg,
            "green_water_consumption_m3_kg": gw_consumption_m3_kg,
            "blue_water_consumption_m3_kg": bw_consumption_expected_m3_kg,

            # Water withdrawal (m3/ha)
            "blue_water_withdrawal_m3_ha": bw_withdrawal_m3_ha,

            # Water withdrawal (m3/kg)
            "blue_water_withdrawal_m3_kg": bw_withdrawal_m3_kg,

            # Scarcity impact (m3-eq/ha)
            "red_water_m3eq_ha": red_water_m3eq_ha,

            # Scarcity impact (m3-eq/kg)
            "red_water_m3eq_kg": red_water_m3eq_kg,

            # Land fractions
            "cropland_fraction": cropland_fraction,
            "irrigation_fraction": irrigation_fraction,
            "irrigated_cropland_fraction": irrcropland_fraction,

            # Metadata
            "koppen_code": kop_code,
            "koppen_class": kop_str,
            "climate_group": climate_grp,
            "mirca_unit": unit_code,
            "crop_tif_path": cropland_tif_path,
        }

        if verbose:
            self._print_results(df, summary, lat, lon, crop_name, growing_months)

        return df, summary

    def _print_results(self, df, summary, lat, lon, crop_name, growing_months):
        """Print formatted results"""
        season_str = " → ".join(MONTH_NAMES[m - 1] for m in growing_months)

        print()
        print("=" * 140)
        print("  CROP WATER USE ANALYSIS (Pfister et al. 2011 methodology)")
        print("=" * 140)
        print(f"  Location                    : lat={lat:.4f}, lon={lon:.4f}")
        print(f"  Crop queried                : {crop_name}")
        print(f"  Crop in Kc table            : {df.attrs['crop_name']}")
        print(f"  Climate (Köppen)            : {summary['koppen_class']} (code {summary['koppen_code']})")
        print(f"  FAO climate group           : {summary['climate_group']}")
        print(f"  MIRCA unit                  : {summary['mirca_unit']}")
        print(f"  Growing season              : {season_str} ({len(growing_months)} months)")
        print()
        print(f"  Cropland fraction           : {summary['cropland_fraction']:.6f}")
        print(f"  Irrigation fraction         : {summary['irrigation_fraction']:.6f}")
        print(f"  Irrigated cropland fraction : {summary['irrigated_cropland_fraction']:.6f}")
        print(f"  Assumed irrigation efficiency: {IRRIGATION_EFFICIENCY:.2f}")
        print()
        print("  " + "-" * 136)
        print(
            f"  {'Month':<6} {'Season':>7} {'Kc':>8} {'ET0':>10} {'Prec':>10} {'Pe':>10} "
            f"{'ETc':>10} {'IWR':>10} {'WSI':>8} {'BW-cons':>12} {'BW-with':>12} {'RED':>12}"
        )
        print(
            f"  {'':6} {'':7} {'':8} {'(mm)':>10} {'(mm)':>10} {'(mm)':>10} "
            f"{'(mm)':>10} {'(mm)':>10} {'[0-1]':>8} {'(m³/ha)':>12} {'(m³/ha)':>12} {'(m³eq/ha)':>12}"
        )
        print("  " + "-" * 136)

        for _, r in df.iterrows():
            flag = "Y" if r["in_season"] else "-"
            kc_s = f"{r['kc']:.3f}" if r["in_season"] else "   -   "
            print(
                f"  {r['month_name']:<6} {flag:>7} {kc_s:>8} "
                f"{r['et0_mm']:>10.1f} {r['precipitation_mm']:>10.1f} {r['effective_precipitation_mm']:>10.1f} "
                f"{r['etc_mm']:>10.1f} {r['iwr_mm']:>10.1f} "
                f"{r['wsi']:>8.3f} {r['blue_water_consumption_expected_m3_ha']:>12.2f} "
                f"{r['blue_water_withdrawal_m3_ha']:>12.2f} {r['red_water_m3eq_ha']:>12.2f}"
            )

        print("  " + "-" * 136)
        print()
        print("  SEASONAL TOTALS AND AVERAGES:")
        print(f"    Crop evapotranspiration (ETc)   : {summary['seasonal_etc_mm']:.1f} mm")
        print(f"    Irrigation water requirement     : {summary['seasonal_iwr_mm']:.1f} mm")
        print(f"    Effective precipitation (Pe)     : {summary['seasonal_pe_mm']:.1f} mm")
        print()
        print("  WATER CONSUMPTION (per hectare):")
        print(f"    Total water consumption          : {summary['total_water_consumption_m3_ha']:.1f} m³/ha")
        print(f"    Green water (rainwater)          : {summary['green_water_consumption_m3_ha']:.1f} m³/ha")
        print(f"    Blue water (irrigation)          : {summary['blue_water_consumption_m3_ha']:.1f} m³/ha")
        print()
        print("  WATER WITHDRAWAL (per hectare):")
        print(f"    Blue water withdrawal            : {summary['blue_water_withdrawal_m3_ha']:.1f} m³/ha")
        print()
        print("  WATER USE INTENSITY (per kg of crop):")
        print(f"    Yield                            : {summary['yield_kg_ha']:.2f} kg/ha")
        print(f"    Total water consumption          : {summary['total_water_consumption_m3_kg']:.6f} m³/kg")
        print(f"    Green water consumption          : {summary['green_water_consumption_m3_kg']:.6f} m³/kg")
        print(f"    Blue water consumption           : {summary['blue_water_consumption_m3_kg']:.6f} m³/kg")
        print(f"    Blue water withdrawal            : {summary['blue_water_withdrawal_m3_kg']:.6f} m³/kg")
        print()
        print("  SCARCITY-WEIGHTED IMPACT:")
        print(f"    RED water (per ha)               : {summary['red_water_m3eq_ha']:.2f} m³-eq/ha")
        print(f"    RED water (per kg)               : {summary['red_water_m3eq_kg']:.6f} m³-eq/kg")
        print("=" * 140)


# ============================================================
# OUTPUT FUNCTIONS
# ============================================================

def save_results(df: pd.DataFrame, summary: Dict, lat: float, lon: float, crop: str, output_dir: str = "."):
    """Save results to CSV file"""
    slug = re.sub(r"[^\w]+", "_", crop.lower()).strip("_")
    prefix = f"{slug}_{lat:.4f}_{lon:.4f}"

    # Prepare output dataframe
    out_df = df.copy()

    # Add summary columns
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            out_df[f"summary_{key}"] = value

    # Save
    csv_path = os.path.join(output_dir, f"water_analysis_{prefix}.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved results to: {csv_path}")

    # Also save summary as separate JSON
    import json
    summary_path = os.path.join(output_dir, f"water_summary_{prefix}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved summary to: {summary_path}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main execution function"""

    # Example configuration - UPDATE THESE PATHS
    paths = DataPaths(
        koppen_tiff=r"F:\NP\Geo tiff\4326\koppen_geiger_0p00833333.tif",
        kc_excel=r"F:\NP\water use\Water use\ETo\FAO_Crop_Kc_Values.xlsx",
        et0_folder=r"F:\NP\water use\Water use\ETo\Global-ET0_monthly_v3\Global-ET0_v3_monthly",
        prec_folder=r"F:\NP\water use\Water use\Rainfall",
        mirca_unit_asc_gz=r"F:\NP\water use\Water use\Growing season calendar\unit_code_grid\unit_code_grid\unit_code.asc.gz",
        mirca_irr_ccc=r"F:\NP\water use\Water use\Growing season calendar\condensed_cropping_calendars\condensed_cropping_calendars\cropping_calendar_irrigated.txt.gz",
        mirca_raf_ccc=r"F:\NP\water use\Water use\Growing season calendar\condensed_cropping_calendars\condensed_cropping_calendars\cropping_calendar_rainfed.txt.gz",
        crop_tiff_root=r"F:\NP\water use\Water use\HarvestedAreaYield175Crops_Geotiff\HarvestedAreaYield175Crops_Geotiff\GeoTiff",
        gmia_irr_asc=r"F:\NP\water use\Water use\Irrigated Area\gmia_v5_aei_pct.asc",
        bws_folder=r"F:\NP\water use\Water use\Water stress_ monthly",
    )

    # Get user input or command line arguments
    if len(sys.argv) >= 5:
        lat = float(sys.argv[1])
        lon = float(sys.argv[2])
        crop = sys.argv[3]
        yield_kg_per_ha = float(sys.argv[4])
    else:
        print("\n" + "=" * 80)
        print("  CROP WATER USE ANALYSIS")
        print("=" * 80)

        while True:
            try:
                lat = float(input("  Latitude                  : ").strip())
                lon = float(input("  Longitude                 : ").strip())
                crop = input("  Crop name                 : ").strip()

                if crop == "":
                    raise ValueError("Crop name cannot be empty.")

                yield_kg_per_ha = float(input("  Harvested Yield (kg/ha)   : ").strip())
                if yield_kg_per_ha <= 0:
                    raise ValueError("Harvested yield must be greater than 0.")

                break

            except Exception as e:
                print(f"\n  Error: {e}. Try again.\n")

    # Create calculator and run analysis
    calculator = WaterCalculator(paths)
    df, summary = calculator.calculate(
        lat=lat,
        lon=lon,
        crop_name=crop,
        yield_kg_per_ha=yield_kg_per_ha,
        verbose=True,
    )

    # Save results
    save_results(df, summary, lat, lon, crop)

    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()