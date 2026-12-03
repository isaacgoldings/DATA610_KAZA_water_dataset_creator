# KAZA water classifier — data pipeline

Downloads the inputs for classifying **no water / ephemeral water / year-round water**
in the Kavango–Zambezi Transfrontier Conservation Area, for one configurable AOI and
study year. Labels are JRC Global Surface Water yearly classes for the study year, on
JRC's native ~27 m grid (EPSG:4326, 0.00025°).
The 10 m Sentinel and AlphaEarth pixels are averaged onto each label pixel.

| Set | File | Columns |
|---|---|---|
| Points + labels | `points.parquet` | `point_id, sample, row, col, label, label_reclass, x, y, lon, lat, block_id` |
| 1. Two-date S2 + S1 (wet + dry window) | `twodate.parquet` | `wet_B2 … wet_B12, wet_VV, wet_VH, wet_s2_count, wet_s1_count, dry_…` → 24 features + 4 counts |
| 2. Monthly S2 + S1 series (encoder input) | `monthly.parquet` | `m01_B2 … m12_VH`, plus `mXX_s2_count`, `mXX_s1_count` → 144 features + 24 counts |
| 3. AlphaEarth annual embedding | `alphaearth.parquet` | `A00 … A63` |

All tables join on `point_id`. Missing values are NaN. The design and its reasoning are
in [docs/data_download_plan.md](docs/data_download_plan.md).

> **Study year is 2021 because of Sentinel-1.** Earth Engine has no Sentinel-1 scenes
> over KAZA in 2022, 7 in 2023 and none in 2024: after S1B failed in Dec 2021, S1A stopped
> imaging southern Africa until S1C in 2025. 2019–2021 and 2025 are fine. For a year
> without S1, set `sentinel1.enabled: false` (S2-only: 20 two-date and 120 monthly
> features). `scripts/01_probe_inputs.py` shows the scene counts for any year.

## Setup

```bash
conda env create -f environment.yml
conda activate kaza-water
earthengine authenticate      # one-time; opens a browser
```

The Earth Engine cloud project is `earth_engine.project` in `config/config.yaml`.

## Configure

Everything is in `config/config.yaml`:

- `aoi` — `path` to a GeoJSON/shapefile **or** a WGS84 `bbox`, plus a `name` for filenames.
  The AOI is `data/KAZA_Hydro_full_aoi.kml`: 33 HydroBASINS basins covering the full KAZA
  region (~518,000 km²; Okavango Delta, Makgadikgadi, Linyanti–Chobe, upper Zambezi, Kafue).
- `study_year` — 2021.
- `labels` — ground truth is JRC `YearlyHistory` for the study year (codes 0 no water,
  1 seasonal = ephemeral, 2 permanent = year-round, 255 nodata), built by
  `scripts/00_make_jrc_labels.py` into `labels.path`. It uses the grid and valid area of
  `labels.template`, the team's `data/KAZA_water_reclass.tif`. **That grid is the grid for
  everything.** The template's own classes are long-term 1984–2021 (0 never water, 2 water
  in ≥ ~95% of observations, 1 any other ever-wet pixel) and are kept as `label_reclass`.
  Pixels with no 2021 JRC observation are nodata and never sampled.
- `seasons` — wet (Nov–Apr) and dry (May–Oct) windows: `center` date ± `window_days/2`.
  Defaults: 30-day windows centred on 8 March and 15 October. (15 March was avoided because
  2021 has a Sentinel-1 gap around 15–25 March over part of the AOI.)
- `sampling` — points per class (balanced), proportional points, spatial block size, seed.
- `demo.bbox` — small area for wall-to-wall rasters (prediction map).

## Run

```bash
python scripts/00_make_jrc_labels.py       # JRC yearly label raster on the template grid (once)
python scripts/01_probe_inputs.py          # scene counts + clear-view coverage per window
python scripts/02_make_points.py           # stratified points from the label raster (local)
python scripts/03_sample_features.py       # the three input sets at the points (Earth Engine)
python scripts/04_download_demo_tile.py    # optional: rasters for the demo tile
python scripts/05_qa.py                    # QA report
```

`03_sample_features.py --sets twodate alphaearth` runs a subset; `--limit 500` is a quick
test that writes `*_test500.parquet`. Sampling runs in chunks and resumes if interrupted.

Outputs (under `data/`, gitignored):

```
data/
├── KAZA_Hydro_full_aoi.kml        # AOI (tracked in git)
├── KAZA_water_reclass.tif        # label template: grid + AOI mask (not tracked)
├── labels/jrc_yearly_2021.tif    # labels from script 00
├── samples/<aoi>_<year>/         # points.parquet, twodate/monthly/alphaearth.parquet (+ .json provenance)
├── demo/<aoi>_<year>/            # twodate/monthly/alphaearth/labels.tif
└── qa/<aoi>_<year>/qa_report.md
```

Every output has a `.json` sidecar with the collection IDs, date windows, cloud
threshold, grid, label-file hash, Earth Engine client version, and run time.

## Using the tables

```python
import pandas as pd
d = "data/samples/<aoi>_<year>/"
pts = pd.read_parquet(d + "points.parquet")
X = pd.read_parquet(d + "twodate.parquet")          # or monthly / alphaearth
df = pts.merge(X, on="point_id")
train = df[df["sample"] == "balanced"]              # equal class counts
test_prop = df[df["sample"] == "proportional"]      # natural class frequencies
# Split train/test by block_id, not by random rows: neighbouring pixels are
# nearly identical, so random splits overstate accuracy.
```

`*_s2_count` / `*_s1_count` columns are the number of clear Sentinel-2 views and
Sentinel-1 scenes in each window (averaged over the label pixel); they are data-quality
columns, not features. Cloud gaps are left as NaN, never filled: January has no clear S2
view for roughly 15% of points and February about 10%.

## Changing the AOI or labels

1. Set `aoi.path` (or `bbox`) and `aoi.name`.
2. Set `labels.path` to a GeoTIFF; check `labels.classes` / `nodata` match it.
3. Re-pick `demo.bbox` inside the new AOI.
4. Run `01` to `05` again. Nothing else changes.

## Layout

```
config/config.yaml        all settings
src/config.py             config loading + season checks
src/aoi.py, src/grid.py   AOI and the canonical grid (from the label raster, or UTM fallback)
src/labels.py             label reading + stratified point sampling with spatial blocks
src/composites.py         S2 (Cloud Score+) and S1 window composites
src/features.py           the three input sets as Earth Engine images
src/sampling.py           chunked, resumable point sampling
src/download.py           tiled raster download (band-aware tile size)
src/provenance.py         JSON sidecars
scripts/00-05             the run steps above
```
