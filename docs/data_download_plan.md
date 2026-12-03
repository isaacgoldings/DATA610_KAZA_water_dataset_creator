# KAZA water classifier: data download plan

Plan for a small, config-driven pipeline that pulls every input the project needs for
**one parameterized AOI and one study year**:

| # | Input set | What the MLP sees per pixel |
|---|---|---|
| 1 | Sentinel-2 reflectance + Sentinel-1 amplitude, two dates (wet, dry) | 2 × (10 S2 bands + VV + VH) = **24 features** |
| 2 | Full-year S2/S1 time series → our encoder → embedding | ~20–24 dims (encoder output; the download only supplies the time series) |
| 3 | Google AlphaEarth annual embedding | **64 features** (A00–A63) |
| L | Labels: no water / ephemeral water / year-round water | 1 class code |

It reuses the structure of `deepssf_gsme_data` (one YAML config, a canonical grid, a
layer registry, tiled idempotent downloads, a QA script) and changes only what the KAZA
problem needs. Status: **plan only, nothing implemented yet.**

**Decided (2026-11-30):**
- Study year **2022**, grid **10 m**. The team has 10 m water maps for the region for 2022,
  which are the ground truth.
- The AOI is outside the Okavango Delta, so seasons follow rainfall: wet = Nov–Apr,
  dry = May–Oct.
- The encoder takes monthly composites.
- The AOI and the 2022 water maps will be supplied by the team later. Until then the
  pipeline runs on a placeholder bbox with a throwaway stand-in label so the code can be
  tested end to end.

**Implemented (2026-11-30)**, see the README. Where the build differs from this plan:
- **Study year changed to 2021.** Earth Engine has 0 S1 scenes over KAZA in 2022 (7 in
  2023, 0 in 2024, ~600/yr in 2019–2021, 470 in 2025): after S1B failed, S1A stopped imaging
  southern Africa until S1C. Isaac chose 2021 to keep S1. S1 can still be switched off with
  `sentinel1.enabled: false` for a year without it. Sections below that say 2022 are
  superseded on this point. The team will provide 2021 labels as well, so labels and
  imagery are the same year.
- **Sampling is interactive and chunked** (`sampleRegions` + `getInfo`, 250 points per
  request, 4 in parallel, resumable) instead of `Export.table.toDrive`. It is fast enough
  (~10 s per chunk) and avoids the manual Drive download step.
- **AOI and windows (2026-12-01).** The team AOI (`data/kaza_hydro05_aoi.kml`, ~154,000 km²)
  includes the Okavango Delta, whose flood peaks Jun–Aug, so the two-date input misses peak
  delta flooding (caveat for the report). Windows are 14 days; the wet centre moved to 8 March
  to avoid a 2021 Sentinel-1 gap. Point sampling reads the label raster in strips because the
  AOI is ~2.5 billion pixels at 10 m.
- **No layer registry.** The three input sets are three functions in `src/features.py`.
- **JRC labels at ~27 m (2026-12-03).** The team chose JRC as ground truth:
  `data/KAZA_water_reclass.tif` (EPSG:4326, 0.00025°, JRC's native grid) over the full KAZA
  AOI `data/KAZA_Hydro_full_aoi.kml` (~518,000 km²). It reproduces, on 97.8% of 12,000
  checked pixels, a rule on the long-term GSW1_4 layers: 0 = `max_extent` 0, 2 =
  `occurrence` ≥ ~95%, 1 = otherwise ever water (the 2021 YearlyHistory stand-in agreed on
  only 73%). The labels therefore describe 1984–2021 behaviour, not 2021: a pan that
  flooded once decades ago is "ephemeral". Pairing them with 2021 imagery adds label noise;
  note it in the report. The grid is now the label raster's own geographic grid (no
  resampling of labels); spatial blocks are 5 km cells in EPSG:6933. Each feature value is
  the area-weighted mean of the 10 m pixels inside the label pixel (`reduceRegions` over
  the pixel footprint; `reduceResolution` ran out of memory on the monthly stack).
  AlphaEarth means are rescaled to unit length. Chunks are 100 spatially compact points
  (0.5° cells). Windows are 30 days. January S2 gaps stay NaN (no gap filling). The demo
  tile is the Itezhi-Tezhi reservoir shore (Kafue, Zambia). Sections below that say 10 m
  or "team's 2022 maps" are superseded.
- **Labels switched to JRC 2021 yearly classes (2026-12-03, team decision).** `labels.path`
  is now JRC `YearlyHistory` 2021 (seasonal = ephemeral, permanent = year-round), built by
  `scripts/00_make_jrc_labels.py` on the reclass file's grid and valid area; the reclass
  file is `labels.template` and its classes are kept as `label_reclass`. This removes the
  label/imagery year mismatch. Of the reclass "ephemeral" points, ~58% are seasonal in
  2021, ~36% dry all year and ~6% permanent. The current `data/samples/kaza_full_2021`
  tables were made by relabelling the reclass-based run and topping up 2021 seasonal
  points (balanced 10k per class + 10k proportional = 40,000 points; the 44k pre-trim
  tables are in `pre_trim_44k/`). A fresh rerun of 02–03 gives an equivalent, not
  identical, sample.

---

## 1. Key recommendations (read this if nothing else)

1. **Make a sample table the primary output, not wall-to-wall rasters.** An MLP is a
   per-pixel model, so training only needs a table of points × features. Sample points in
   Earth Engine (stratified by label class) and export one row per point with all three
   input sets plus the label. 30k points × ~250 columns is about 30 MB, versus tens of GB
   for full-year rasters over even part of KAZA. Rasters are then only needed for one small
   demo tile to draw a prediction map for the presentation.
2. **Study year 2022 (decided).** What this means for each source:
   - **Labels:** the team's 10 m 2022 water maps. JRC yearly history ends in 2021, so it
     can't serve as 2022 ground truth.
   - **Sentinel-1:** S1B failed on 23 Dec 2021, so 2022 is **S1A only** (12-day repeat per
     orbit). A 30-day window or a calendar month holds about 2–3 acquisitions per orbit
     direction. That is enough, but the S1 composites will be noisier than with both
     satellites. Mix ascending and descending passes by default to keep counts up.
   - **Sentinel-2:** Processing Baseline 04.00 (from 25 Jan 2022) adds a +1000 DN offset
     to L2A reflectance. `COPERNICUS/S2_SR_HARMONIZED` removes it, so use only the
     harmonized collection and the year stays consistent. Never mix in the
     non-harmonized `S2_SR`.
   - **AlphaEarth:** the 2022 annual embedding is available.
3. **10 m grid (decided), snapped to the label raster.** The ground truth is 10 m, so the
   canonical grid should be *the label raster's own grid* (its CRS and transform), not one
   derived from the AOI. Then labels are never resampled, and every feature is reprojected
   onto exactly the pixels that were labelled. S2's 20 m bands (B5–B7, B8A, B11, B12) are
   bilinearly resampled to 10 m. S1 and AlphaEarth are native 10 m. Until the label raster
   arrives, the grid falls back to UTM-of-centroid at 10 m.
4. **Start with a pilot AOI, not all of KAZA.** KAZA is ~520,000 km² and spans UTM zones
   33S–35S. Point sampling makes a large AOI feasible, but the raster demo tile should be
   ~20 × 20 km somewhere with all three classes (10 m makes rasters 9× larger than 30 m;
   see section 8). The AOI comes from the team later (not in the delta); the pipeline
   accepts a bbox or a vector file.
5. **"Two dates" = two short-window composites, not literally two days.** A single date
   rarely gives a cloud-free S2 view across an AOI in the wet season, and S1/S2 orbits
   differ. Use a ±15-day window around each target date (configurable) and record the
   per-pixel observation count.

---

## 2. Data sources

| Product | Earth Engine ID | Native res | Notes |
|---|---|---|---|
| Sentinel-2 SR | `COPERNICUS/S2_SR_HARMONIZED` | 10/20 m | Bands B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12; scale ÷10000 |
| S2 cloud mask | `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | 10 m | `cs_cdf ≥ 0.6` = clear (replaces s2cloudless used in the reference repo) |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | 10 m | IW mode, VV+VH, already terrain-corrected, values in dB |
| AlphaEarth | `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` | 10 m | 64 bands `A00`–`A63`, unit-length vectors, tiled per UTM zone → `filterDate(year).filterBounds(aoi).mosaic()` |
| Labels | Team's 2022 water maps (local GeoTIFF) | 10 m | Ground truth; defines the grid |
| Stand-in label (testing only) | `JRC/GSW1_4/YearlyHistory`, 2021 | 30 m | Placeholder so the pipeline runs before the real labels arrive; never used for results |

---

## 3. Labels: team's 10 m 2022 water maps

**Expected format (to confirm when they arrive):** a GeoTIFF with one band of class codes
(0 = no water, 1 = ephemeral, 2 = year-round, plus a nodata value), at 10 m, in a
projected CRS. If the maps come as separate layers (for example, one water mask per season)
the pipeline adds one small step to combine them into those three codes.

**How labels are used:** the label raster stays local and is never uploaded:

1. Read the raster locally. Its CRS and transform become the canonical grid.
2. Draw stratified points locally from the raster (section 7) and give each one a
   `block_id`.
3. Send only the points to Earth Engine (a few tens of thousands of features is fine as an
   uploaded table or an in-memory `ee.FeatureCollection`). Sample every feature stack at
   those points with `sampleRegions(scale=10, projection=<label grid>)`.

This avoids uploading a large raster as an EE asset. For the demo-tile prediction map, the
feature rasters are downloaded onto the same grid and compared locally.

**Things to check once the maps arrive:**
- **CRS/transform:** confirm it is a 10 m projected grid. If it isn't, pick the nearest UTM
  zone and reproject the labels once with nearest neighbour.
- **How they were made:** if the maps were derived from Sentinel-1 or Sentinel-2, then
  input sets 1 and 2 share a sensor with the labels. The comparison is still valid, but
  the report should say so, because it favours those inputs.
- **Mixed edge pixels:** optionally drop label pixels within 1 pixel of a class boundary
  for training (`labels.erode_boundaries_px`), but keep them for evaluation.
- **AlphaEarth:** check its paper/model card for whether surface-water products were among
  its training targets before claiming a fair comparison.

**Stand-in until then:** JRC 2021 `YearlyHistory` (`1 → 0`, `2 → 1`, `3 → 2`), used only to
exercise the code. It is a different year at 30 m, so no results should be reported from it.

---

## 4. Input set 1: two-date S2 + S1

Per season (`wet`, `dry`), window = `[center − window_days/2, center + window_days/2)`:

- **S2:** filter AOI + window → mask with Cloud Score+ → median → ÷10000 → select the 10
  bands → `float32`. Also output `s2_count_<season>` (number of clear observations).
- **S1:** filter `instrumentMode == IW`, both VV and VH present, AOI + window. Mask border
  noise (`< −30 dB`). Convert dB → linear, take the mean, convert back to dB (averaging in
  dB is biased). Optional `s1.orbit_pass` filter (ASCENDING/DESCENDING) for consistent
  geometry; KAZA is flat so mixing passes is acceptable by default. Temporal averaging
  doubles as speckle reduction; no spatial filter by default.
- Output band names: `<season>_B2 … <season>_B12, <season>_VV, <season>_VH` → 24 features.

**Season dates (decided):** the AOI is outside the delta, so seasons follow rainfall:
wet = **Nov–Apr**, dry = **May–Oct**. Each "date" is a ±15-day window placed inside its
season. Defaults: wet centred on **15 March** (late rains, pans fullest), dry centred on
**15 October** (end of the dry season, least water). Both centres are config values and
must fall inside their season (the config loader checks this). If a wet window has too
few clear S2 views, move the centre earlier (Feb) or widen the window rather than leaving
the season.

---

## 5. Input set 2: full-year time series for the custom encoder

The encoder is trained outside this pipeline; the pipeline supplies its inputs.

- **Cadence:** monthly composites for the calendar study year (12 steps, Jan–Dec), reusing
  `periods.py`. Note the wet season wraps the year: Jan–Apr and Nov–Dec of the same year.
- **Per step:** same S2 (10 bands) and S1 (VV, VH) recipe as input set 1, plus a per-step
  valid-observation count. Cloudy wet-season months will have gaps; leave them as NaN with a
  mask rather than gap-filling, and let the encoder handle missing steps (or gap-fill in the
  training code where the choice is visible).
- **S1 in 2022:** S1A only, so expect about 2–3 S1 acquisitions per month. A month with 0
  acquisitions over part of the AOI is possible near swath edges; it gets a NaN plus a mask
  like an S2 gap.
- **Table columns:** `t01_B2 … t12_VH` → 12 × 12 = 144 features + 24 count/mask columns.
- **Size check:** 30k points × 168 columns is trivial. As a wall-to-wall raster at 10 m, a
  20 × 20 km tile is 4M px × 144 bands × 2 bytes (int16-scaled) ≈ 1.2 GB. A 50 × 50 km
  tile would be ~7 GB. Another reason to train from points.
- **Decided:** the encoder takes these monthly composites (not raw acquisitions).

---

## 6. Input set 3: AlphaEarth

`ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterDate(f"{year}-01-01", f"{year+1}-01-01").filterBounds(aoi).mosaic()`

- 64 float bands; vectors are unit length.
- Native 10 m, so sample with nearest neighbour onto the label grid; no aggregation.
  AlphaEarth tiles are in the local UTM zone. If the label grid is in a different zone,
  nearest-neighbour reprojection shifts pixels by up to half a pixel (5 m); acceptable.
- The mosaic loses the native per-zone projection; set the default projection explicitly
  before reprojection (same issue the reference repo's `compositing.py` documents).

---

## 7. Sampling and the training table (primary output)

1. **Points (local, from the label raster):** stratified random sample of `n` pixels per
   class (balanced; this answers the instructor's class-imbalance note). Also draw a
   smaller **proportional** sample so reported accuracy reflects true class frequencies.
   Keep pixel centres, the class, and a `block_id`.
2. **Spatial blocks:** `block_id` = a 5–10 km grid cell, so train/test splits can be done
   by block. At 10 m, neighbouring pixels are nearly identical, so random pixel splits
   leak even more than at 30 m. This matters for a fair comparison of the three input sets.
3. **Features (Earth Engine):** build one stacked `ee.Image` (set 1: 24, set 2: 144 + masks,
   set 3: 64) and call `stack.sampleRegions(collection=points, scale=10,
   projection=<label grid CRS>, geometries=False)`.
4. **Export:** `Export.table.toDrive` (a batch task, since interactive `getInfo` will time
   out on a year of monthly composites) as CSV, split into chunks of ~5k points if tasks
   time out. Convert to Parquet locally and join back to the points on `point_id`:
   `samples_<aoi_name>_<year>.parquet`.
5. **Provenance sidecar** (`samples_<…>.json`): label file name and hash, collection IDs,
   date windows, cloud threshold, S1 filters, reducers, scale, CRS, seed, points per class,
   task IDs, run date, `ee.__version__`.

## 8. Raster outputs (secondary, demo tile only)

Reuse `grid.py` + `download.py` from the reference repo for a small `demo_bbox`
(~20 × 20 km at 10 m, snapped to the label grid):

- `twodate_<year>.tif` (24 bands), `timeseries_<year>.tif` (144 bands, int16 scaled),
  `alphaearth_<year>.tif` (64 bands). Labels are already local.
- Sizes for a 20 × 20 km tile at 10 m (4M px): two-date ≈ 0.4 GB (float32), time series
  ≈ 1.2 GB (int16), AlphaEarth ≈ 1 GB (float32).
- **Tile size must scale with band count.** `getDownloadURL` rejects requests over ~48 MB.
  The reference uses 2048 px tiles for 1-band float32 (16 MB). For 64-band float32 the tile
  must be ≤ ~430 px. Compute `tile_px = floor(sqrt(32e6 / (bands × bytes)))` per image, or
  switch large stacks to `Export.image.toDrive` with `crsTransform`.

---

## 9. Changes relative to `deepssf_gsme_data`

| Reference | KAZA version |
|---|---|
| Fixed `crs: EPSG:32736`, grid from AOI bbox | Grid = the label raster's CRS and transform (10 m); fallback `crs: auto` → UTM zone of the AOI centroid |
| `aoi.bbox` only | `aoi.bbox` **or** `aoi.path` (GeoJSON/shapefile from the team), plus `aoi.name` for filenames |
| `start_date`/`end_date` | `study_year` drives everything; seasons are month-day offsets within it |
| s2cloudless join | Cloud Score+ `linkCollection` (simpler, current best practice) |
| `compositing.py` pins projection to the first scene's zone | Pin to the target grid projection (KAZA spans several UTM zones) |
| Rasters only | Sample table first (points drawn locally from labels); rasters for the demo tile |
| Fixed 2048 px tiles | Tile size derived from band count/dtype |

Kept as is: `config.py`, `ee_init.py`, `periods.py`, `grid.py` (grid from the label raster, or CRS auto), the
`Layer` registry, idempotent skip-if-exists downloads, and the QA preview script.

## 10. Proposed layout

```
DATA610_final_KAZA_water_classifier/
├── config/config.yaml
├── src/
│   ├── config.py  ee_init.py  aoi.py  grid.py  periods.py   # from reference, small edits
│   ├── s2.py          # Cloud Score+ mask, window composite
│   ├── s1.py          # IW VV/VH filter, border mask, linear-mean composite
│   ├── layers/        # twodate.py, timeseries.py, alphaearth.py, stand-in label
│   ├── labels.py      # read label raster, grid from it, stratified points + block_id
│   ├── sampling.py    # feature stack, sampleRegions at points, table export
│   ├── download.py    # tiled raster download (band-aware tile size)
│   └── provenance.py  # sidecar JSON
├── scripts/
│   ├── 00_make_points.py        # label raster → points.parquet (local)
│   ├── 01_export_samples.py     # points → EE → Drive CSV (batch task) + provenance
│   ├── 02_fetch_samples.py      # Drive CSV → data/samples/*.parquet, schema check
│   ├── 03_download_demo_tile.py # rasters for the map figure
│   └── 04_qa.py                 # class counts, NaN rates, value ranges, thumbnails
└── data/  (gitignored)
```

## 11. Config sketch

```yaml
earth_engine:
  project: <gcp-project>

aoi:
  name: placeholder                # replace when the team's AOI arrives
  path: null                       # GeoJSON/shapefile from the team, or…
  bbox: null                       # [min_lon, min_lat, max_lon, max_lat]
  demo_bbox: null                  # small tile for raster outputs (defaults to bbox)

study_year: 2022
resolution: 10
crs: auto                          # only used if no label raster yet; else taken from it

seasons:
  wet: {months: [11, 12, 1, 2, 3, 4], center: "03-15", window_days: 30}
  dry: {months: [5, 6, 7, 8, 9, 10], center: "10-15", window_days: 30}

timeseries:
  cadence: monthly                 # decided: monthly composites feed the encoder

sentinel2:
  bands: [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]
  cloud_score_threshold: 0.6
  reducer: median

sentinel1:
  polarizations: [VV, VH]
  orbit_pass: null                 # null | ASCENDING | DESCENDING
  border_noise_db: -30

labels:
  source: file                     # file | jrc_standin (testing only)
  path: null                       # team's 10 m 2022 water map GeoTIFF
  classes: {no_water: 0, ephemeral: 1, year_round: 2}
  nodata: 255
  erode_boundaries_px: 0

sampling:
  points_per_class: 10000
  proportional_points: 10000
  block_size_km: 5
  seed: 42

outputs:
  data_dir: data
  rasters: false                   # true → also run demo-tile raster download
```

## 12. Verification (per stage)

- **Probe before exporting:** band names, `projection().nominalScale()`, and image counts
  per window (`size()`) for S2/S1 in each season and month. A window with 0 S1 images or
  <2 clear S2 views over most of the AOI means the dates need moving.
- **Labels:** class pixel counts in the AOI, and a visual check of the label map against a
  Sentinel-2 true-colour composite at two zoom levels. Also overlay the label raster on an
  S2 image to confirm there's no pixel shift between the grids.
- **Table:** row counts per class and per block, NaN rate per column (expect wet-season
  S2 gaps), value ranges (S2 0–1, S1 roughly −30 to +5 dB, AlphaEarth row norms ≈ 1).
- **Raster vs table:** pick a few points, read the demo-tile rasters locally, confirm they
  match the table values (catches scale/projection mistakes).
- **Sanity baseline:** MNDWI from the dry-season composite should separate year-round
  water from no water almost perfectly; if not, something upstream is wrong. This also
  covers the instructor's suggestion to compare learned features to hand-coded ones.

## 13. Decisions

| Item | Status |
|---|---|
| Study year | **Decided:** 2022 |
| Resolution | **Decided:** 10 m, grid taken from the label raster |
| Seasons | **Decided:** wet Nov–Apr, dry May–Oct (AOI not in the delta) |
| Encoder input | **Decided:** monthly composites |
| AOI | Provided by the team later; placeholder bbox until then |
| Labels | **Decided:** team's 10 m 2022 water maps (arriving later); JRC 2021 stand-in for testing only |

## 14. Implementation order (fits the 12/2 checkpoint)

1. Config + AOI/grid/EE init (copy from reference, add grid-from-raster + CRS auto + AOI
   file) → probe S1/S2 image counts for 2022 windows and months.
2. Label reader + local point sampler with block ids, tested on the JRC stand-in. Swap in
   the team's maps as soon as they arrive.
3. Two-date layer + AlphaEarth layer → first sample table export (sets 1 and 3 + labels,
   unblocks Swostika's MLP).
4. Monthly time-series layer → second export with set 2 columns (unblocks the encoder).
5. Demo-tile rasters + QA script.
