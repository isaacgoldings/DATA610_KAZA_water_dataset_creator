# Handoff: KAZA water dataset (2021, full KAZA AOI)

Final tables are in `data/samples/kaza_full_2021/`. There are four parquet files, each
with **40,000 rows**, and they join on `point_id`. The ids are unique but not
contiguous, so always join on them rather than relying on row order.

```python
import pandas as pd
d = "data/samples/kaza_full_2021/"
pts = pd.read_parquet(d + "points.parquet")
df = pts.merge(pd.read_parquet(d + "twodate.parquet"), on="point_id")   # or monthly / alphaearth
```

---

## 1. What is in each file

### `points.parquet`: points, labels and split groups

| column | meaning |
|---|---|
| `point_id` | key for joining to the feature tables |
| `sample` | `balanced` (10,000 per class, for training) or `proportional` (10,000 drawn uniformly, natural class mix, for honest accuracy) |
| `label` | **ground truth**: JRC 2021 yearly class. 0 no water, 1 ephemeral (JRC "seasonal"), 2 year-round (JRC "permanent") |
| `label_reclass` | the team's `KAZA_water_reclass.tif` long-term class (1984–2021). 0 never water, 1 ever water, 2 water in ≥ ~95% of observations. For reference only |
| `row`, `col` | pixel index in the label grid |
| `x`, `y` | pixel centre in the grid CRS. The grid is EPSG:4326, so these are the same as lon/lat |
| `lon`, `lat` | pixel centre, WGS84 |
| `block_id` | 5 × 5 km cell (EASE-Grid 2.0, EPSG:6933). **Split train/test by this**, not by random rows, because neighbouring pixels are nearly identical |

Class counts:

| | no water | ephemeral | year-round |
|---|---:|---:|---:|
| balanced | 10,000 | 10,000 | 10,000 |
| proportional | 9,799 | 124 | 77 |

### `twodate.parquet`: input set 1 (two dates, S2 + S1)

28 columns: one wet-season and one dry-season composite.

- **Window dates:**
  - `wet_*` covers 2021-02-21 to 2021-03-22 (30 days centred on 8 March).
  - `dry_*` covers 2021-09-30 to 2021-10-29 (30 days centred on 15 October).
- **Features (24):**
  - `{wet,dry}_{B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12}` is Sentinel-2 surface reflectance, 0–1.
  - `{wet,dry}_{VV,VH}` is Sentinel-1 backscatter in dB.
- **Quality columns, not features (4):** `{wet,dry}_s2_count` and `{wet,dry}_s1_count` are the number of clear S2 views and S1 scenes in the window.
- **NaN:** about 2% in the wet-season S2 bands, about 0% elsewhere.

### `monthly.parquet`: input set 2 (custom encoder input)

168 columns: the same composite for each calendar month of 2021.

- **Features (144):** `m01_…` to `m12_…`, each with the 10 S2 bands and VV, VH.
- **Quality columns (24):** `mXX_s2_count` and `mXX_s1_count`.
- **NaN:** cloud gaps are **left as NaN, not filled**. S2 is NaN for about 14% of points in January, 11% in February and under 2% in every other month. S1 has no gaps.

### `alphaearth.parquet`: input set 3 (Google AlphaEarth)

- **Columns:** 64 features, `A00` to `A63`, from the 2021 annual embedding.
- **Format:** each row is a unit-length vector.
- **NaN:** none.

### Other outputs

| path | what |
|---|---|
| `*.json` next to each parquet | provenance: collection IDs, date windows, cloud threshold, grid, label-file hash, run time |
| `pre_trim_44k/` | backup of the 44,218-point tables from before trimming to 40,000 |
| `data/demo/kaza_full_2021/*.tif` | wall-to-wall rasters of all three sets plus labels for a 10 × 10 km demo tile (Itezhi-Tezhi reservoir, Kafue, Zambia), for a prediction map |
| `data/qa/kaza_full_2021/qa_report.md` | QA: NaN rates, value ranges, MNDWI by class, thumbnails |
| `data/labels/jrc_yearly_2021.tif` | the label raster (from script 00) |

---

## 2. Processing pipeline

### Shared by all files: AOI, grid and labels

1. **AOI.** `data/KAZA_Hydro_full_aoi.kml` contains 33 HydroBASINS polygons covering
   KAZA, about 518,000 km².
2. **Grid.** This is the grid of `data/KAZA_water_reclass.tif`, which is JRC's native grid:
   EPSG:4326, 0.00025° per pixel (about 27 m), 43,732 × 33,723 px. Every value in every
   table belongs to one pixel of this grid, and labels are never resampled.
3. **Labels** (`scripts/00_make_jrc_labels.py`):
   - Source is JRC Global Surface Water v1.4 `YearlyHistory` for 2021, on that grid.
   - Recoding:
     - not water → 0
     - seasonal → 1
     - permanent → 2
     - masked (never water) → 0
     - no observation → nodata
   - Pixels outside the reclass file's valid area (the AOI) are nodata.

### `points.parquet` (local, no Earth Engine)

`scripts/02_make_points.py`, `src/labels.py`:

1. **Count.** Read the label raster in strips of 512 rows, because it is too big for
   memory. Count the pixels of each class in each strip, inside the AOI.
2. **Draw.** Split each class's quota across strips in proportion to its pixel count
   (multinomial draw), then sample pixels at random inside each strip. This gives a
   uniform random sample per class.
   - **Balanced:** 10,000 per class.
   - **Proportional:** 10,000 from all valid pixels.
   - Seed 42.
3. **Attach columns.** Add pixel-centre coordinates, `label_reclass` read from the template
   at the same pixel, and `block_id` (5 km cells in EPSG:6933).

> **How the current file was actually made.** The 40,000 points were drawn from the
> reclass labels before the team settled on 2021, and then:
> - **Relabelled** with JRC 2021.
> - **Topped up** with 4,218 new 2021-seasonal points from Earth Engine `stratifiedSample`,
>   uniform over 2021-seasonal pixels in the AOI, to reach 10,000 ephemeral.
> - **Trimmed** at random to 10,000 per class. The 3 points with no 2021 observation
>   were dropped, and one proportional point was redrawn.
>
> The result is statistically the same design as a fresh run of script 02 on the 2021
> labels: uniform within each class and uniform overall. It is not the identical draw.

### Shared by the three feature files: sampling from Earth Engine

`scripts/03_sample_features.py`, `src/sampling.py`:

1. **Chunks.** Points are ordered by 0.5° cell and sent to Earth Engine in chunks of 100
   nearby points, with 4 requests in parallel. Chunks are saved as they finish, so an
   interrupted run resumes where it stopped.
2. **10 m → ~27 m.** Each sensor's native pixels are 10 m. Each value in the table is the
   **area-weighted mean of the 10 m pixels inside the label pixel's footprint**
   (`reduceRegions` with a mean reducer at 10 m). Masked 10 m pixels are ignored. If
   all of them are masked, the value is NaN.
3. **Missing data** stays NaN, with no gap filling or imputation.

### Shared by `twodate` and `monthly`: one S2 + S1 composite per window

`src/composites.py`:

- **Sentinel-2:**
  - Source is `COPERNICUS/S2_SR_HARMONIZED`.
  - Each scene is cloud-masked with Cloud Score+ (`cs_cdf ≥ 0.6` counts as clear).
  - Each scene is set to bilinear resampling before compositing, so the 20 m bands are
    interpolated from their own grid.
  - Composite is the **median** of clear views, divided by 10,000 to give 0–1 reflectance.
  - Bands: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12.
- **Sentinel-1:**
  - Source is `COPERNICUS/S1_GRD`, IW mode, scenes with both VV and VH, both orbit
    directions.
  - Uses Earth Engine's standard preprocessing (calibrated, terrain-corrected, border
    noise removed). No extra dB floor, because it would mask calm open water.
  - Composite is the **mean in linear power**, converted back to dB.
- **Counts:** the number of clear S2 views and S1 scenes per window. In the tables they
  are averaged over the footprint, so they can be fractional.
- **Windows:**
  - `twodate`: two 30-day windows, wet centred on 8 March and dry on 15 October. 8 March
    was used instead of 15 March because of a 2021 S1 gap from 15 to 25 March.
  - `monthly`: the 12 calendar months of 2021.
- 2021 was chosen because Earth Engine has no Sentinel-1 over KAZA in 2022 or 2024.

### `alphaearth.parquet`

1. Source is `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2021, mosaicked over the AOI.
   Bands are A00–A63, native 10 m, unit-length vectors.
2. Values are footprint means, computed as for the other sets.
3. Averaging shortens the vectors, so each row is **rescaled to length 1** afterwards.

---

## 3. Things to know before modelling

- **Splits.** Group by `block_id` to keep spatially correlated pixels on one side (the encoder repo's `data/splits.parquet` already does this; see below).
  Year-round water is concentrated in a few large water bodies, so check the class mix
  per fold.
- **Count columns** (`*_s2_count`, `*_s1_count`) are data-quality columns. Leave them out
  of the feature set unless you mean to use them.
- **NaNs.** About 14% of points are NaN in January S2 and 11% in February. The MLP or
  encoder must handle them, with a mask or by imputing inside the model.
- **`label_reclass`** disagrees with `label` for many old "ephemeral" pixels by design.
  It is a long-term class, while `label` is 2021 only.
- **Splits and embeddings already exist** in the `DATA610_KAZA_water_encoder` repo, built
  from these 40,000-point tables:
  - `data/splits.parquet` is the shared block-grouped split (28,003 train, 6,003 val,
    5,994 test). Use it for the MLP too.
  - `data/embeddings/kaza_full_2021/` holds `encoder.parquet`, `pca.parquet`,
    `alphaearth_encoder.parquet` and `alphaearth_pca24.parquet`.
  - That repo's `docs/handoff.md` describes them.
- **Earth Engine project.** `deepssftest` is in Earth Engine's noncommercial "Restricted
  Mode", which has a low concurrency limit. Run Earth Engine jobs one at a time.

## 4. Re-running from scratch

```bash
python scripts/00_make_jrc_labels.py      # label raster (once)
python scripts/01_probe_inputs.py         # optional availability check
python scripts/02_make_points.py          # points
python scripts/03_sample_features.py      # three feature tables (~1.5 h)
python scripts/04_download_demo_tile.py   # demo rasters
python scripts/05_qa.py                   # QA report
```

All settings are in `config/config.yaml`.
