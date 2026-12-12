# NOAA Storm Events Damage and Fatality Estimator

This project turns NOAA Storm Events records into three products:

1. **Expected reported dollar loss** (hurdle model)
2. **Expected reported deaths** (hurdle model)
3. **Probability a storm is high-damage** (`DAMAGE_TOTAL ≥ $10,000`)

The map tool (section 19) covers (1) and (2). Pick a location, a storm type, a month, and a strength when the type has one. Header tabs pick **Point events** or **Forecast zones**. Radio buttons pick dollars or fatalities. One map, one pin, result card on the side.

Models (1) and (2) train on **2009–2016** and test on **2017–2019**. The high-damage classifiers train on **2009–2019** and are scored on a true future window, **2020–2024** (section 14d).

The work lives in one notebook, `project.ipynb`. Raw NOAA files, Census ACS tables, zone centroids, and trained models sit in `dataSciProject/`. `train_high_damage.py` retrains the yes/no models and scores extra NOAA years.

**Defense:** [`CHEATSHEET.md`](CHEATSHEET.md) is the glance Q&A. Demo UI is **section 19**. Kernel `.venv`. Run **imports → section 15 → section 19**. High-damage future test: **imports → section 14d** (joblibs already on disk).

---


##Download Data From https://www.ncei.noaa.gov/access/storm-events-database/


## Start here: the basics

**In this README:** [basics](#start-here-the-basics) · [map readout](#what-the-predictor-output-means) · [fatalities](#what-the-fatality-predictor-output-means) · [high damage](#what-the-high-damage-classifier-output-means) · [research question](#research-question) · [how to run](#how-to-run-it) · [pipeline](#pipeline-section-by-section) · [quick answers](#quick-answers) · [demo](#talking-through-a-live-demo) · [counts](#counts-at-a-glance)

NOAA Storm Events is **not** a weather radar archive. It is the National Weather Service’s log of storms that met a warning, watch, or damage/casualty threshold. An office writes a row when something notable happened. Blank damage usually means “we did not enter a dollar figure,” which this project treats as **\$0 reported**.

**643,351** events (2009–2019, 19 types). **76%** report \$0. **0.56%** have a death. One regression would hug zero. The project estimates **whether** NOAA records a loss (or a death), **how large if so**, and **multiplies**. That product is expected damage or expected fatalities.

A third pair of models answers a yes/no: **is this storm high-damage** (`DAMAGE_TOTAL ≥ \$10,000`)? Those train on 2009–2019 and are scored on **2020–2024**, years they never saw.

### Three NOAA tables, one event

| Table | Grain | What is on it |
|---|---|---|
| `details` | one row per `EVENT_ID` | type, month, state, zone/county, magnitude / EF scale, property and crop damage strings, deaths, injuries |
| `fatalities` | one row per death | age, sex, date, direct vs indirect; several deaths can share one `EVENT_ID` |
| `locations` | one or more points per event | lat/lon; a flash flood can have many points |

Joins are **left** onto `details`. Modeling then **collapses to one row per `EVENT_ID`**. Training on the long join would overweight floods with many points.

### Two NOAA geographies

| | Point events | Forecast-zone events |
|---|---|---|
| NOAA `CZ_TYPE` | **C** (county) | **Z** (NWS zone) |
| Typical types | Tornado, hail, thunderstorm wind, flash flood | Heat, winter weather, drought, high wind |
| Coordinates | Usually yes (`BEGIN_LAT` / `BEGIN_LON`) | Usually **none** |
| Census grain | County (state fallback) | State |
| Model | `point_*.joblib` | `zone_*.joblib` |

Fake lat/lon on zone storms would invent geography. That is why there are two models per product.

### What the user types (map)

Place (click or lat/lon), storm type, month, and strength when NOAA has one. Census is looked up. Duration, deaths, and the narrative would leak the outcome or ask for things unknown before the event is documented.

| Strength control | Types | Units |
|---|---|---|
| EF0–5 dropdown | Tornado | Enhanced Fujita rating |
| Inch slider | Hail | Hail diameter |
| Knot slider | Thunderstorm Wind, Marine Thunderstorm Wind, High Wind, Strong Wind | Wind speed |
| “No strength for this type” | Heat, flood, winter, drought, fog, frost, … | `NaN` (trees accept missing values) |

A `2` is EF2, 2-inch hail, or 2 knots depending on type. `EVENT_TYPE` is always a feature, so mixed units are valid.

**Point dropdown:** Thunderstorm Wind, Hail, Flash Flood, Flood, Heavy Rain, Tornado, Marine Thunderstorm Wind.

**Zone dropdown:** Winter Weather, Winter Storm, High Wind, Drought, Heavy Snow, Strong Wind, Heat, Blizzard, Extreme Cold/Wind Chill, Excessive Heat, Dense Fog, Frost/Freeze.

The fitted models still contain all 19 kept types. The dropdowns are a product filter.

### The three numbers on the map

| Chip | Symbol | Trained on |
|---|---|---|
| Chance of damage / a death | \(\hat{P}(Y>0 \mid x)\) | every event |
| Amount / deaths if it occurs | \(\widehat{\mathbb{E}}[Y \mid Y>0, x]\) | **only** events with \(Y>0\) |
| **Expected** (headline) | product of those two | — |

Quote **expected**. It is \(\mathbb{E}[Y \mid x]\): the average across \$0 storms and damaging ones. It is not the most likely outcome (that is \$0 / 0 deaths), not an insurance quote, not one house. UI percents are rounded; the headline is the full-precision product.

**High-damage is a different number:** \(P(\text{DAMAGE_TOTAL} \ge \$10{,}000)\). Any damage (`DAMAGE_TOTAL > 0`) is ~24% of events. High damage is the \$10k+ tail (~11% in 2009–2019). Quote `p_high_damage`. The 0.5 yes/no is conservative (2020–2024 recall 0.23).

### Six models

| Product | Point | Zone | Train | Test |
|---|---|---|---|---|
| Expected \$ | `point_damage.joblib` | `zone_damage.joblib` | 2009–2016 | 2017–2019 |
| Expected deaths | `point_fatality.joblib` | `zone_fatality.joblib` | 2009–2016 | 2017–2019 |
| P(high damage) | `point_high_damage.joblib` | `zone_high_damage.joblib` | 2009–2019 | 2020–2024 |

### Words this project uses

| Term | Meaning here |
|---|---|
| **Event** | One NOAA `EVENT_ID` (one storm report) |
| **Episode** | A parent grouping on NOAA files; we do not model episodes |
| **Hurdle / two-part** | Classifier for “any \$ or any death,” then a regressor on the positives; expected = chance × amount-if |
| **High damage** | `DAMAGE_TOTAL ≥ \$10,000`, not “any dollars” |
| **ACS** | American Community Survey 2024 5-year: population, income, home value, housing units. Income is **display only** |
| **Exposure** | What is on the ground. Dollars: home value + housing. Deaths: population + housing |
| **AUC** | How well the classifier ranks positives above negatives. Right score for stage 1 |
| **MAE / MedAE** | Dollar or count error. Always-zero often wins these because most rows *are* zero. Do not treat that as a better expected-loss model |
| **log1p / expm1** | \(\log(1+y)\) and its inverse. Handles \$0 and right-skew |
| **Nearest centroid** | Clicked lat/lon is assigned the closest county (point) or NWS zone (zone), then that place’s ACS |

### Demo pins that are not NOAA storm rows

Type these into section 19 (Point events, Tornado, May, EF2). None match a NOAA begin lat/lon. The side panel is a model estimate.

| Place | Lat | Lon |
|---|---|---|
| Duchesne, UT | 40.1632 | −110.4027 |
| Death Valley, CA | 36.5054 | −117.0794 |
| Glacier NP, MT | 48.7596 | −113.7870 |

Water pins (Gulf 27.50, −90.00; Lake Superior 47.70, −87.50) still get a nearest-county ACS row. An EF2 there can show a high chance of damage because the model has no coastline feature. Use those pins to show the limit, not as a landstorm forecast.

Default map pin: Oklahoma City **35.47, −97.52**.

---

## What the predictor output means

This is the three-number hurdle readout. Section 19 shows it on a side-panel card (plus ACS chips for population, income, home value, and housing units). Income is **display only**; it is not a model feature. An earlier screenshot from section 16:

> **Duchesne County, UT · median home value $283,700**
>
> **Expected damage $5,218**
>
> Chance of any reported damage: **12%**
>
> Amount if damage occurs: **$43,977** *(loss given damage > 0, not counting $0 storms)*
>
> expected = 12% × $43,977

Those three numbers are not three competing guesses. They are the two stages of a **hurdle (two-part) model** and the product of those stages.

### 1. Chance of any reported damage — 12%

This is \(\hat{P}(Y > 0 \mid x)\): the classifier’s predicted probability that NOAA would record **any** property or crop damage for a storm with features \(x\).

Most Storm Events are logged as \$0. In the cleaned one-row-per-event table, **75.9% of 643,351 events have `DAMAGE_TOTAL = 0`**. A model that always predicted “some damage” would be wrong most of the time. The first stage answers a yes/no question: *does this storm look like the ones that produced a non-zero damage report?*

In the screenshot, that probability is about 12% (the UI rounds to a whole percent). The model is saying: storms like this one, in a place like Duchesne County, usually produce **no reported dollar loss**.

### 2. Amount if damage occurs — $43,977

This is \(\widehat{\mathbb{E}}[Y \mid Y > 0, x]\): the regressor’s predicted dollars **conditional on damage being reported**. It is trained **only on storms with `DAMAGE_TOTAL > 0`**. Zero-damage storms are excluded from that fit, so this number is not pulled down by the sea of zeros.

In the full dataset, the median loss among damaging storms is \$6,000, but the mean is about \$1.13 million because a few events (major floods, strong tornadoes, derechos) are enormous. The regressor predicts on the `log1p` scale and converts back with `expm1`, which keeps those tails from dominating every prediction while still allowing large losses when the features warrant them.

Read this line as: *if this storm is one of the minority that NOAA records as damaging, the typical reported loss is about \$44k.*

### 3. Expected damage — $5,218

This is the quantity the project is built to estimate:

\[
\widehat{\mathbb{E}}[Y \mid x] \;=\; \hat{P}(Y > 0 \mid x) \;\times\; \widehat{\mathbb{E}}[Y \mid Y > 0, x]
\]

The UI multiplies the **full-precision** probability and amount, then rounds each displayed piece separately. The on-screen “12%” is rounded, so `0.12 × 43,977` by hand can be a few dollars off `$5,218`. The headline number is the precise product, rounded to the nearest dollar.

**Expected damage is the average loss across both outcomes** — the 88% chance of \$0 and the 12% chance of about \$44k. It is the number to quote if the question is *“what loss should I expect from a storm like this, here?”*

It is **not**:

- the most likely outcome (that is \$0);
- a guarantee of \$5,218;
- an insurance payout;
- the loss on one specific house (the model uses county median home value and housing-unit count as *exposure*, not a parcel-level replacement cost).

### Why the county line is there

`lookup_place` maps the clicked lat/lon to the nearest county centroid (point mode) or nearest NWS zone centroid and then that zone’s state (zone mode). Duchesne County, Utah, is the county whose centroid is closest to the pin. Median home value \$283,700 comes from ACS 2024 5-year estimates and is fed to the model as `log1p(median_home_value)`, along with `log1p(housing_units)`. Richer, more built-up places historically report larger dollar losses for the same storm type, so those two census fields are the “what is on the ground” features.

---

## What the fatality predictor output means

On the section 19 map, the **Fatalities** radio is the same click-the-map UI as Damage, targeting **deaths** instead of dollars. The pin, storm type, month, and strength stay put when you switch radios.

A typical panel looks like:

> **Duchesne County, UT · population 20,185**
>
> **Expected fatalities 0.011**
>
> about 1 death per 90 such storms
>
> Chance of any reported fatality: **0.84%**
>
> Deaths if a fatality occurs: **1.32** *(count given deaths > 0, not counting zero-death storms)*
>
> expected = 0.84% × 1.32

Same hurdle factorization, different target \(D =\) `DEATHS` (direct + indirect on the event):

\[
\widehat{\mathbb{E}}[D \mid x] \;=\; \hat{P}(D > 0 \mid x) \;\times\; \widehat{\mathbb{E}}[D \mid D > 0, x]
\]

### Why the numbers are small

Deaths are much rarer than dollar damage. In the model table:

- **3,633 of 643,351 events (0.565%)** have `DEATHS > 0`
- Point storms: 0.35% fatal (1,465 events); mean 1.81 deaths given at least one
- Zone storms: 0.96% fatal (2,168 events); mean 1.55 deaths given at least one
- Most fatal events have **1 death**; a handful of tornadoes and heat waves reach tens or (once) 161

So **expected fatalities of 0.011** means: almost every such storm kills nobody, and the tiny chance of a 1–2 death event averages out to about one death per 90 storms of that recipe in that county.

### What each line is

1. **Chance of any reported fatality** — classifier \(\hat{P}(D > 0 \mid x)\). Heat, excessive heat, and strong tornadoes sit higher (several percent up to much higher in dense, historically deadly places). Hail, drought, and frost sit near 0%.
2. **Deaths if a fatality occurs** — regressor trained **only on the 3,633 fatal events**. It is usually close to 1–2 because that is the empirical conditional distribution. It is not “how many people live in the county.”
3. **Expected fatalities** — the product, and the number to quote. The extra line “about 1 death per \(N\) such storms” is just \(1 / \mathbb{E}[D]\).

The county line now shows **population**, not home value. People at risk are the exposure for deaths; home value is the exposure for dollars. Housing-unit count is still used as a second density feature.

An EF2 tornado in rural Duchesne County is ~0.8% chance of a death. The same EF2 on the Oklahoma County pin can score much higher because the training data include dense, historically deadly convective corridors and the model has lat/lon plus a large population. Overall test-set **calibration is good** (mean predicted ≈ mean actual deaths). Individual high-population cells can still look aggressive; that is a rare-event tree with location features, not a physics model of a single house.

---

## What the high-damage classifier output means

This is a **yes/no** model, not another dollar forecast. Label:

\[
\text{high damage} \;=\; \mathbf{1}\{\texttt{DAMAGE\_TOTAL} \ge \$10{,}000\}
\]

\$10,000 sits above the \$6,000 median of storms that reported any loss, so the class is the costly tail, not “any dollars at all.” In 2009–2019 that is **11.3%** of events (point 14.3%, zone 5.9%).

`p_high_damage` is \(\hat{P}(\text{DAMAGE\_TOTAL} \ge \$10{,}000 \mid x)\). Quote that probability when ranking storms. The 0.5 cutoff is a hard call; it is **conservative** (2020–2024 recall 0.23). Many true high-damage storms score 0.2–0.5.

| Window | What it tests | AUC |
|---|---|---|
| 2017–2019 | Same time split as the hurdle models (trained 2009–2016) | point **0.841**, zone **0.883** |
| 2020–2024 | Years the production models never saw (trained 2009–2019) | all **0.837**, point 0.810, zone 0.779 |

Predictions for the five later years are in `dataSciProject/high_damage_test_2020_2024.csv`.

This is **not** the same as the hurdle’s “chance of any damage.” Any damage is `DAMAGE_TOTAL > 0` (~24% of events). High damage is the \$10k+ tail (~11%).

---

## Research question

Given a location in the United States, a NOAA storm type, a month, and a strength measure when one exists:

1. What is the **expected reported property-plus-crop damage**?
2. What is the **expected reported death count**?
3. Will the storm report **high damage** (\(\ge \$10{,}000\))?

(1) and (2) are zero-inflated. Damage is also heavy-tailed in dollars; deaths are heavy-tailed in a weaker way (mostly 1, occasionally a mass-casualty tornado or heat wave). For both, the hurdle product is the right “typical outcome” because a single regression or a median would collapse toward zero. (3) is a separate classifier on the costly tail, scored on later years the other models never saw.

| Product | Point model | Zone model | Train | Test |
|---|---|---|---|---|
| Expected dollars | `point_damage.joblib` | `zone_damage.joblib` | 2009–2016 | 2017–2019 |
| Expected deaths | `point_fatality.joblib` | `zone_fatality.joblib` | 2009–2016 | 2017–2019 |
| P(high damage) | `point_high_damage.joblib` | `zone_high_damage.joblib` | 2009–2019 | 2020–2024 |

---

## Data sources

| Source | What it is | How it is used |
|---|---|---|
| [NOAA / NCEI Storm Events Database](https://www.ncei.noaa.gov/stormevents/) | Official NWS reports of storms that met warning, watch, or damage/casualty criteria. **2009–2019** trains every model. **2020–2024** is a held-out high-damage test only | Event type, time, location, magnitude / EF scale, reported property and crop damage, deaths, injuries |
| U.S. Census ACS 2024 5-year (via Census Reporter) | County and state population, median household income, median home value, housing units | Exposure: more people and more valuable housing → larger potential reported loss |
| NWS public forecast zone shapefile (`z_18mr25`) | Centroids of current NWS zones | Place lookup and the zone-mode map |
| U.S. county centroids | County lat/lon | Point-mode place lookup |

Storm Events is **not** a complete weather census. An event appears because an NWS office documented it. `DAMAGE_TOTAL = 0` means **no damage was reported in the database**, not that a physical process did zero harm. That reporting process is the data-generating mechanism the model learns.

---

## Repository layout

```
dat-sci-project/
  project.ipynb              # entire pipeline
  README.md                  # this file
  CHEATSHEET.md              # oral-defense Q&A
  dataSciProject/
    StormEvents_*.csv.gz     # NOAA dumps (details/locations 2009–2024; fatalities 2009–2019)
    StormEvents_*.csv        # unzipped copies
    storms_processed.csv     # cleaned 2009–2019 join (do not rebuild after adding 2020–2024 files)
    events_with_census.csv   # 2009–2019 one row per EVENT_ID + ACS (model table)
    census_county_acs.csv
    census_state_acs.csv
    county_centroids.csv
    nws_zone_centroids.csv
    nws_zones/               # shapefile extract
    high_damage_test_2020_2024.csv   # scored 2020–2024 events + p_high_damage
    high_damage_metrics.json         # holdout and future-test metrics
    models/
      point_damage.joblib         # hurdle classifier + regressor for storms with lat/lon
      zone_damage.joblib          # same, for forecast-zone storms without points
      point_fatality.joblib       # same hurdle, target = DEATHS, point storms
      zone_fatality.joblib        # same hurdle, target = DEATHS, zone storms
      point_high_damage.joblib    # P(DAMAGE_TOTAL >= $10k), point storms
      zone_high_damage.joblib     # same, forecast-zone storms
  train_high_damage.py       # train high-damage models and score extra NOAA years
```

---

## How to run it

Use the project virtual environment (`.venv`, Python 3.14) as the notebook kernel.

**First time / full rebuild** (sections 1–12, then 14, 14b, 14c, 14d, 15, 19). Section 13 is optional EDA maps. Sections 16–18 are earlier versions of the same map.

**After artifacts exist on disk**, skip the heavy cells:

1. Imports
2. Section 1 *or* just rely on the `DATA_DIR` fallback in section 15
3. Section 15 (loads the damage joblibs, census tables, and `lookup_place`)
4. Section 19 — presentation UI: **Point events / Forecast zones** in the header, **Damage / Fatalities** radios, labeled type / month / strength / lat / lon, map plus a **side-panel** result card

**High-damage yes/no on later years** (joblibs already on disk):

1. Imports
2. Section 14d — downloads 2020–2024 if needed, scores every event, writes `high_damage_test_2020_2024.csv`

Or from a terminal in the project folder: `python train_high_damage.py`. Change `HIGH_DAMAGE_TEST_YEARS` in 14d (or `TEST_YEARS` in the script) to add 2025+.

**Do not re-run sections 1–12 after the 2020–2024 files are in `dataSciProject/`.** `load_storm_table` globs every matching CSV, so a full rebuild would mix later years into `events_with_census.csv`. Section 14d / `train_high_damage.py` load 2020–2024 on their own. Keep the saved 2009–2019 `events_with_census.csv` as the training table.

Section 19 needs section 15 in memory (`lookup_place`, `POINT_TYPES`, `ZONE_TYPES`, `WIND_TYPES`). It loads fatality joblibs from disk if 14b was not run. Sections 16–18 are earlier skins of the same estimator. Do not demo those.

The map uses OpenStreetMap tiles (`basemaps.OpenStreetMap.Mapnik`). CartoDB Positron tiles require an API key and will watermark the map with “API KEY REQUIRED.”

---

## Pipeline, section by section

### Imports

`pandas` / `numpy` for tables; `sklearn.ensemble.HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` for the hurdle model; `joblib` to serialize fitted models; `matplotlib` and `ipywidgets` for the first predictor; `ipyleaflet` for the clickable map; `folium` is imported from an earlier map attempt and is unused in the final maps.

### 1. Unzip — `DATA_DIR`

NOAA ships each year as `.csv.gz`. The cell sets `DATA_DIR = Path("dataSciProject")`, finds every `*.csv.gz`, and writes the matching `.csv` next to it if that CSV is missing or empty.

`Path.with_suffix("")` on `file.csv.gz` drops only `.gz`, leaving `.csv`. Already-unzipped files are skipped so re-running the notebook is cheap.

### 2. `load_storm_table(prefix)`

```python
def load_storm_table(prefix: str) -> pd.DataFrame:
    files = sorted(DATA_DIR.glob(f"{prefix}*.csv"))
    frames = [pd.read_csv(path, low_memory=False) for path in files]
    return pd.concat(frames, ignore_index=True)
```

Storm Events is three **tables**, not one, split by year:

| Frame | Prefix | Grain | Loaded rows |
|---|---|---|---|
| `details` | `StormEvents_details-` | one row per storm event | 684,778 |
| `fatalities` | `StormEvents_fatalities-` | one row per storm-related death | 8,374 |
| `locations` | `StormEvents_locations-` | one or more geographic points per event | 714,412 |

`low_memory=False` stops pandas from guessing mixed dtypes year-by-year (FIPS codes and magnitudes would otherwise become objects).

The counts above are **2009–2019**. After section 14d, `dataSciProject/` also has details and locations for 2020–2024. Those later files are only for the high-damage future test. Re-running this glob would pull them in; keep the saved `events_with_census.csv` instead.

**Why three tables?** Damage, type, and time live on `details`. Deaths are a separate 1-to-many list. Points are a separate 1-to-many list (a flash flood can have many `LOCATION_INDEX` rows). Treating them as one CSV would either duplicate events or drop casualties and points.

### 3. Integrity checks

Confirms years 2009–2019 and that every `EVENT_ID` in `fatalities` and `locations` exists in `details` (both matches were 100%). That join key is safe.

### 4. `missing_summary(name, df)`

```python
def missing_summary(name, df):
    missing = df.isna().sum()
    # table of missing count and percent, sorted descending
```

Roughly 28% of *cells* in `details` are empty. That is not sloppy collection. Many columns are **structurally missing**: `TOR_F_SCALE` is blank unless the type is Tornado; `FLOOD_CAUSE` unless it is a flood; `BEGIN_LAT` / `BEGIN_LON` unless the office recorded a point (typical of county-based convective storms, rare for state-wide winter/heat/drought zone events).

`locations` is essentially complete. `fatalities` is missing age (~16%) and sex (~10%) on some rows, and date on 10 rows.

**Decision:** inspect missingness before imputing. Structural blanks stay `NaN`. Only fields that *should* exist for every fatality (date, age, sex) are treated as true missing.

### 5. Clean fatalities

**Drop 10 rows with missing `FATALITY_DATE`.** Those rows also have `FAT_DAY = 0`. They join to two multi-day July 2012 Excessive Heat events in Jackson County, Missouri. The event window cannot recover the *day of death*. Imputing a date would invent a fact. Ten rows on 8,374 is 0.12%; dropping them is the honest choice.

**Impute `FATALITY_AGE` with the median of the remaining rows (age 50).** Age is skewed by very young and very old victims; the median is robust. Mean imputation would be pulled by outliers. This is a single global median, not a model, because the missingness rate is modest and the later *damage* model does not use fatality age.

**Fill `FATALITY_SEX` in the observed M/F mix, shuffled.** After the date drop, observed sex is about 67.5% M / 32.5% F. Missing sexes (857) are assigned that same mix, then shuffled with `numpy.random.default_rng(42)` so the fill is not a block of all-M then all-F. “Evenly distribute” here means *match the empirical distribution*, not 50/50. Storm deaths are not 50/50; forcing balance would bias any later sex tabulation.

This cleaning is for a usable fatalities table. The damage model’s death count comes from `details.DEATHS_DIRECT + DEATHS_INDIRECT`, which is already complete. Fatality age/sex never enter the dollar model.

### 6. Clean details — `parse_damage`

```python
def parse_damage(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper()
    multiplier = text.str.extract(r"([KMB])$", expand=False).map(
        {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    )
    amount = pd.to_numeric(text.str.replace(r"[KMB]$", "", regex=True), errors="coerce")
    return (amount * multiplier.fillna(1)).fillna(0)
```

NOAA stores damage as strings such as `5.00K`, `1.2M`, `0.50B`. The last letter is a multiplier; a bare number is already dollars. Blanks and unparsable values become **\$0**.

**Why \$0 for unreported damage?** In Storm Events, offices leave the field empty when they have no damage figure. That is the standard treatment in this database and in most published uses of it. The alternative — leaving `NaN` and dropping those rows — would throw away the majority of events and train only on storms that someone bothered to cost out, which are systematically more severe. Treating blank as \$0 is a **reporting-process assumption**: “no reported dollars.” It is also why a hurdle model is required (see Modeling).

Other cleaning in this section:

- Parse `BEGIN_DATE_TIME` / `END_DATE_TIME` with `%d-%b-%y %H:%M:%S`.
- `DURATION_HOURS` from the difference.
- `DAMAGE_TOTAL = DAMAGE_PROPERTY + DAMAGE_CROPS` (the modeling target).
- `DEATHS` and `INJURIES` as direct + indirect.
- Collapse repeated whitespace in names.
- Drop `DATA_SOURCE` (every row is `CSV`).

**Decision: do not impute tornado scale, flood cause, magnitude, or lat/lon.** Those fields are undefined for most types. Filling them with a median would create fake hail sizes on heat waves. Histogram gradient boosting accepts `NaN` as a legitimate split, so structural missingness is left alone.

No inflation adjustment is applied. Damage stays in **nominal reported dollars**. See Limitations.

### 7. Event-type counts

`details["EVENT_TYPE"].value_counts()` plus a horizontal bar chart. This is the empirical distribution used as the cutoff in section 9. Thunderstorm Wind and Hail dominate; many NWS types are rare (seiche, dense smoke, and similar low-count types).

### 8. Combine into `storms`

```python
storms = details.merge(fatalities, on="EVENT_ID", how="left")
storms = storms.merge(locations.drop(columns=["EPISODE_ID"]), on="EVENT_ID", how="left")
```

**Left joins, details as the spine.** Every event survives, including those with no death and no point. Inner joins would drop the typical \$0 thunderstorm.

**Drop `EPISODE_ID` from `locations` before the join** so it is not duplicated (`_x` / `_y`). Episode ID already lives on `details`.

Grain after this join is **event × fatality × location**. A tornado with three deaths and two points becomes six rows. Unique `EVENT_ID` is unchanged. Combined frame is on the order of 930k rows. That duplication is acceptable for a fatality/location dump; it is **wrong for damage modeling**, which is why section 12 collapses back to one row per event.

### 9. Drop types rarer than Frost/Freeze

Using **section 7’s event counts** (not the duplicated `storms` rows):

```python
frost_count = event_type_counts.loc["Frost/Freeze", "count"]  # 7,069 events
keep_types = event_type_counts.loc[event_type_counts["count"] >= frost_count].index
storms = storms[storms["EVENT_TYPE"].isin(keep_types)]
```

Frost/Freeze is the 19th most common type. Everything below it on the bar chart is dropped (~35 types, ~41k events). **19 types remain; 643,351 unique events.**

**Why this cutoff?** Rare types do not have enough damaging examples for a tree to learn a stable type effect. They also clutter a user-facing dropdown. The cutoff is **data-driven and pre-specified from the count chart**, not from looking at model error. Combining the three tables *before* the drop (section 8 then 9) keeps fatality and location rows attached to the events that survive.

Recount after the filter uses `groupby(EVENT_TYPE)[EVENT_ID].nunique()` so a multi-point flood is still one event.

### 10–11. Save and reload `storms_processed.csv`

Checkpoint so later work does not repeat unzip/parse/join. Reload parses the three datetime columns. File is ~1 GB because of the duplicated grain.

### 12. One row per event + Census ACS

**Collapse:** `events = storms.drop_duplicates("EVENT_ID")`. Damage, deaths, type, and time are event-level. Training on the long `storms` table would overweight floods with many location points and storms with many fatalities.

**Point coordinates:** `BEGIN_LAT`/`BEGIN_LON`, falling back to the locations table’s `LATITUDE`/`LONGITUDE`. `has_point` is true when both lat and lon exist (**417,380** events, 65%).

**FIPS construction:**

- County events (`CZ_TYPE == "C"`): 2-digit `STATE_FIPS` + 3-digit `CZ_FIPS` → 5-digit county FIPS.
- Zone events (`CZ_TYPE == "Z"`): USPS state abbreviation + 3-digit `CZ_FIPS` → NWS `STATE_ZONE` (example `AL019`).

**Census join:**

- County ACS on `county_fips`.
- State ACS on `state_fips`.
- `census_level = "county"` when the county row matched, else `"state"`.

County match on C-type events is about **99.1%** (394,633 county / 3,391 state fallback). Unmatched C rows are mostly Connecticut planning regions (Census replaced CT counties) and some Puerto Rico FIPS. Zone events **always** use state ACS: a forecast zone is not a county, and forcing a county join would be a geographic lie.

**ACS 2024 5-year is a 2020–2024 snapshot applied to 2009–2019 storms.** It is not year-matched. That is deliberate given API access (the Census API required a key we did not have; Census Reporter’s latest ACS was used) and a conceptual choice: we want a *current* picture of exposure for the live predictor, not a historical reconstruction of 2011 housing stock. The cost is that a 2011 tornado is scored with 2024 home values. See Limitations.

Saved subset: `events_with_census.csv` (~130 MB, 643,351 rows).

### 13. Two maps (matplotlib, not Folium)

A Folium heatmap of ~25k points plus a choropleth of ~4k NWS polygons took on the order of 15 minutes to embed in Jupyter. The replacement:

- **`make_point_map`** — `hexbin` of events with coordinates, log count color, CONUS bounds.
- **`make_zone_map`** — scatter at NWS zone centroids, size and color = event count. Inner-join to current centroids; historical zone IDs that no longer exist are omitted (~82% of historical zone IDs match the 2025 shapefile).
- **`render_map`** — `ipywidgets.ToggleButtons` swaps the two figures.

These maps are EDA, not the predictor.

### 14. Train the damage models

This is the statistical core. Functions are defined next, then the design is defended.

#### Feature helpers

**`add_model_features(frame)`**

| Derived column | Definition | Why |
|---|---|---|
| `strength` | `MAGNITUDE` as float; for Tornado, overwrite with EF rating 0–5 from `TOR_F_SCALE` | One numeric “how bad is this storm” field. Units differ by type (knots, inches, EF). That is safe because `EVENT_TYPE` is also a feature; trees split on type first, then use strength on the comparable scale inside that type. |
| `log_home_value` | `log1p(median_home_value)` | Home values span tens of thousands to over a million; log compresses that and matches the log-damage target. |
| `log_housing` | `log1p(housing_units)` | Same idea for housing stock (exposure). |
| `any_damage` | `1` if `DAMAGE_TOTAL > 0` else `0` | Classifier label. |
| `log_damage` | `log1p(DAMAGE_TOTAL)` | Regressor label. `log1p` is defined at 0 and turns a right-skewed dollar amount into something closer to additive. |
| `EVENT_TYPE`, `MONTH_NAME` | pandas `category` (`MONTH_NAME` ordered January–December) | Lets `HistGradientBoosting*` treat them as categoricals via `categorical_features="from_dtype"`. Ordered months let nearby months share splits more naturally. |

**`time_split(frame)`** — train `YEAR <= 2016`, test `YEAR >= 2017`. A random row split would leak future storms of the same type into training and overstate skill. Weather reporting practices and the mix of types also drift; a later time window is the honest test.

**`align_categories(train, test, columns)`** — lock test categoricals to the **train** category set so unseen type labels do not silently expand the encoding.

**`expected_dollars(clf, reg, X)`**

```python
p_damage = clf.predict_proba(X)[:, 1]
amount = np.expm1(np.clip(reg.predict(X), 0, None))
return p_damage * amount
```

`expm1` inverts `log1p`. Predictions are clipped at 0 on the log scale so the model cannot emit negative dollars.

#### `train_hurdle(train, test, features, label)`

Fits two sklearn models with the same hyperparameters:

```text
HistGradientBoostingClassifier / Regressor
  max_depth=6, learning_rate=0.08, max_iter=200,
  l2_regularization=0.1, random_state=42,
  categorical_features="from_dtype"
```

1. Classifier on **all** training rows, label `any_damage`.
2. Regressor on **only** rows with `any_damage == 1`, label `log_damage`.

**Why a hurdle / two-part model?** Damage is a mixed distribution: a point mass at 0 and a continuous positive amount. Cragg’s hurdle (and the related two-part model in health econometrics) estimates those pieces separately. A single regressor on dollars has two failure modes here:

- 76% zeros pull every prediction toward 0;
- the remaining tail (mean \$1.1M among damaging events vs median \$6k) pulls predictions toward catastrophes.

The classifier’s job is the mass at zero. The regressor’s job is the shape of the positive part. Expected dollars is their product, which is \(\mathbb{E}[Y]\) under the hurdle factorization.

**Why histogram gradient boosting, not linear regression or a neural net?**

- Native **missing-value** handling: `strength` is `NaN` for floods, heat, drought, heavy rain. No imputation needed.
- Native **categoricals**: event type and month, no one-hot explosion.
- Fast on ~300k rows.
- Depth 6 and L2 keep individual trees from memorizing one billion-dollar flood.

**Why these features, and only these?** The product goal was 3–4 user inputs plus location. The user supplies type, month, strength, and a map click. Census fields are looked up, not typed. Adding event duration, deaths, or narrative text would either leak outcome information or ask the user for things they cannot know *before* the storm is fully documented.

Point vs zone feature lists:

```text
POINT_FEATURES = EVENT_TYPE, MONTH_NAME, strength, lat, lon, log_home_value, log_housing
ZONE_FEATURES  = EVENT_TYPE, MONTH_NAME, strength,             log_home_value, log_housing
```

Zone storms mostly have **no coordinates** (winter weather, drought, heat, high wind issued for NWS zones). Training a point model on imputed lat/lon would invent geography. Two models respect NOAA’s two location systems (`CZ_TYPE` C vs Z).

Point rows are further restricted to lat in \([15, 72]\) and lon in \([-180, -60]\) so a few Pacific / data-error points do not warp CONUS splits. That filter drops a few dozen rows (train 299,840 vs 299,876 raw point events).

#### Baseline and metrics (2017–2019 test)

The baseline is the **training-set median `DAMAGE_TOTAL` by `EVENT_TYPE`**, mapped onto the test set. For most types that median is \$0.

| Model | Train | Test | Test damage rate | AUC | Expected-dollar MAE | Type-median MAE | MedAE | Type-median MedAE |
|---|---|---|---|---|---|---|---|---|
| Point | 299,840 | 117,471 | 26.9% | **0.880** | \$676,734 | \$672,841 | \$1,761 | \$500 |
| Zone | 167,141 | 58,830 | 10.3% | **0.947** | \$39,313 | \$25,305 | \$563 | \$0 |

**How to read this, and how to defend it.**

- **AUC is the right score for stage 1.** 0.88 (point) and 0.95 (zone) mean the classifier ranks damaging vs non-damaging storms well. Zone AUC is higher because zone types separate cleanly: drought/heat/fog are almost always \$0, high wind/blizzard less so.
- **MAE on dollars is dominated by the tail.** One missed \$500M flood swamps thousands of \$2,000 thunderstorms. The hurdle model’s MAE is in the same ballpark as the type-median baseline (slightly worse on the mean, which is expected when you stop predicting 0 for everything).
- **Median AE of the baseline looks “better” because the baseline is often \$0**, and 73–90% of test rows *are* \$0. A model that always says \$0 has MedAE \$0 and is useless as an expected-loss tool. MedAE rewards the zero-inflated median, not \(\mathbb{E}[Y]\).
- The hexbin of `log1p(actual)` vs `log1p(expected)` (section 14 figure) is the visual check: expected values track the cloud on the log scale, with shrinkage toward the mean on the largest events (typical of tree ensembles with depth limits).

`bundle_for_save` writes classifier, regressor, feature list, train categories, month order, and EF map to `models/point_damage.joblib` and `models/zone_damage.joblib`.

**`predict_damage(kind, rows)`** reapplies those saved categories and returns `expected_dollars`. Used for a five-row demo on the point test set.

### 14b. Train the fatality models

Same hurdle, target `DEATHS` instead of `DAMAGE_TOTAL`. Functions: `add_fatality_features`, `fatality_time_split`, `fatality_align_categories`, `expected_deaths`, `train_fatality_hurdle`.

**Why a second pair of models instead of one multi-output model?** Dollars and deaths have different zero rates (24% vs 0.6%), different tails, and different exposure. Home value belongs in the dollar model; population belongs in the death model. Fitting them separately keeps each classifier calibrated to its own base rate.

**Features**

```text
FAT_POINT_FEATURES = EVENT_TYPE, MONTH_NAME, strength, lat, lon, log_population, log_housing
FAT_ZONE_FEATURES  = EVENT_TYPE, MONTH_NAME, strength,             log_population, log_housing
```

Population replaces median home value. A wealthy empty county is a damage problem; a dense poor county is a heat-death problem. Housing units stay as a density control.

**Regressor depth 4** (damage uses 6). Only 1,101 point and 1,484 zone fatal training rows. A deeper tree would memorize individual mass-casualty events.

**No `class_weight="balanced"`.** Balanced weights would push \(P(D>0)\) far above the true 0.6% rate and inflate expected deaths. The product needs **calibrated probabilities**. Test-set mean expected deaths matches mean actual deaths (point 0.0051 vs 0.0048; zone 0.0215 vs 0.0201).

| Model | Train (fatal) | Test | Test death rate | AUC | Expected-death MAE | Type-median MAE | Mean actual | Mean expected |
|---|---|---|---|---|---|---|---|---|
| Point | 299,840 (1,101) | 117,471 | 0.309% | **0.822** | 0.0094 | 0.0048 | 0.0048 | 0.0051 |
| Zone | 167,141 (1,484) | 58,830 | 1.163% | **0.861** | 0.0337 | 0.0201 | 0.0201 | 0.0215 |

AUC of 0.82–0.86 on a 0.3–1.2% event is strong: type (heat vs hail vs tornado) and strength do most of the ranking. MAE is again slightly worse than “always 0,” which is the type-median baseline for deaths. Always-zero has MedAE 0 and is useless as an expected-count tool. Calibration of the mean is the relevant check, and it holds.

Saved as `models/point_fatality.joblib` and `models/zone_fatality.joblib`.

### 14c. High-damage classifiers

A third pair of models answers a yes/no question: **will this storm report at least \$10,000 in property-plus-crop damage?**

\$10,000 is above the \$6,000 median of storms that reported any loss, so the label is the costly tail, not “any dollars.” In 2009–2019 that is **11.3%** of events (point 14.3%, zone 5.9%). Same features as the dollar hurdle. No `class_weight`, so \(P(\text{high damage})\) stays calibrated.

Train 2009–2016, score 2017–2019, then **refit on all 2009–2019** so 2020–2024 is a true future test.

| Model | 2017–2019 high rate | AUC | Average precision | Precision @ 0.5 | Recall @ 0.5 |
|---|---|---|---|---|---|
| Point | 11.8% | **0.841** | 0.447 | 0.550 | 0.319 |
| Zone | 4.6% | **0.883** | 0.315 | 0.331 | 0.305 |

Precision/recall use a 0.5 cutoff. AUC and AP are the ranking scores. Quote `p_high_damage` when you care about ordering storms; use the 0.5 call when you need a yes/no.

Saved as `models/point_high_damage.joblib` and `models/zone_high_damage.joblib`.

### 14d. Five-year future test (2020–2024)

Downloads NOAA details and locations for 2020–2024 (skipped if already unzipped), applies the same type filter, damage parse, and ACS join, then scores every event. **319,482** scored storms. The models never trained on these years.

| Slice | n | High rate | AUC | AP | Precision | Recall |
|---|---|---|---|---|---|---|
| All 2020–2024 | 319,482 | 7.5% | **0.837** | 0.333 | 0.461 | 0.231 |
| Point | 193,573 | 10.7% | 0.810 | 0.371 | 0.488 | 0.249 |
| Zone | 125,909 | 2.7% | 0.779 | 0.142 | 0.268 | 0.118 |
| 2020 | 57,441 | 8.5% | 0.834 | 0.350 | 0.483 | 0.204 |
| 2021 | 57,488 | 8.4% | 0.827 | 0.354 | 0.519 | 0.222 |
| 2022 | 65,731 | 6.1% | 0.838 | 0.306 | 0.453 | 0.201 |
| 2023 | 72,828 | 7.0% | 0.834 | 0.308 | 0.411 | 0.227 |
| 2024 | 65,994 | 7.8% | 0.849 | 0.355 | 0.460 | 0.293 |

Predictions are written to `dataSciProject/high_damage_test_2020_2024.csv`. To score other years, set `HIGH_DAMAGE_TEST_YEARS` in section 14d or run `python train_high_damage.py` after changing `TEST_YEARS`.

Future-year high-damage rates are a bit lower than 2009–2019 (7.5% vs 11.3%). Mean predicted probability tracks that drop (0.112 vs 0.075 actual). Ranking skill holds (AUC 0.84). The 0.5 cutoff is conservative (recall 0.23): many true high-damage storms score 0.2–0.5.

### 15. Matplotlib predictor

Loads the joblibs if section 14 was not run in this kernel. Rebuilds census and centroid tables.

**`nearest_row(frame, lat, lon, lat_col, lon_col)`** — squared equirectangular distance with `cos(lat)²` on longitude so a degree of longitude is not treated as equal to a degree of latitude.

**`lookup_place(kind, lat, lon)`** returns `(home_value, housing, label, population)`.

- Point mode: nearest county centroid → that county’s ACS row (state ACS if the county FIPS is missing).
- Zone mode: nearest NWS zone centroid → that zone’s state ACS. Label includes zone name and `STATE_ZONE`.

Nearest-centroid is an approximation of point-in-polygon. It is fast in a notebook, has no shapely dependency in the live cell, and is accurate enough at county/zone scale. It can be wrong near borders; that is a known limit.

**`current_strength` / `sync_strength`** — tornado shows an EF dropdown (0–5), hail an inch slider (0.25–5), wind types a knot slider (30–120). Other types show “No strength field” and pass `NaN`, matching training.

**`estimate_damage`** builds a one-row frame, casts categoricals to the bundle’s train categories, then:

```text
p_damage = clf.predict_proba(X)[:, 1]
amount   = expm1(clip(reg.predict(X), 0, None))
expected = p_damage * amount
```

`POINT_TYPES` and `ZONE_TYPES` in the UI are the types a user would actually pick in each mode (convective/flood vs winter/heat/drought). The fitted models still contain all 19 kept types; the dropdowns are a product filter.

- Point dropdown: Thunderstorm Wind, Hail, Flash Flood, Flood, Heavy Rain, Tornado, Marine Thunderstorm Wind
- Zone dropdown: Winter Weather, Winter Storm, High Wind, Drought, Heavy Snow, Strong Wind, Heat, Blizzard, Extreme Cold/Wind Chill, Excessive Heat, Dense Fog, Frost/Freeze

Default pin: 35.47, −97.52 (central Oklahoma), a region with dense thunderstorm and tornado training data.

### 16. Click-the-map predictor

One Leaflet map. An `ipywidgets.Tab` at the top switches the target without moving the pin:

- **Damage** — dollar hurdle (`point_bundle` / `zone_bundle`)
- **Fatalities** — death hurdle (`point_fatality_bundle` / `zone_fatality_bundle`)

`click_outcome()` reads `click_tabs.selected_index`. `click_estimate` builds the matching feature row (`log_home_value` for damage, `log_population` for deaths) and fills the result panel. Point vs zone is still `click_mode` under the tabs.

Requires section 15 in memory (`lookup_place`, damage bundles, type lists). Loads fatality joblibs from disk if section 14b was not run.

`ipyleaflet.Map` with **OpenStreetMap.Mapnik** (no API key). Click or drag the pin → `click_set_pin` writes lat/lon and calls `click_estimate`. A guard flag `click_updating` prevents the pin observer and the map click handler from recursing.

Lat/lon boxes are disabled in this older skin. Section 19 makes them editable. Basemap choice matters: CartoDB Positron currently serves “API KEY REQUIRED” tiles.

### 17. Map estimator

Same models as section 16. A `Tab` at the top picks geography (**Point events** / **Forecast zones**). The tab body is the control row — a horizontal `RadioButtons` for **Damage** / **Fatalities**, then type, month, and strength — so there is no empty caption pane under the titles. The map sits directly under the tabs. The estimate is a white card on the map (`WidgetControl`, bottom left) using the same wording as section 16: place, expected value, chance, amount-if, and the product.

Requires section 15. Skip 16 if this is the UI you want to show.

### 18. Modern map estimator

Same controls and models as section 17. A dark header shows the place and whether you are on dollars or deaths. The result card uses a large expected value, two chips (chance and amount-if), and the hurdle product as a caption. Teal accent for damage, red for fatalities. OpenStreetMap tiles, pin click/drag unchanged.

Requires section 15. Skip 16–17 if this is the UI you want to show.

### 19. Map estimator with typed coordinates

This is the UI to demo. Geography is **Point events / Forecast zones** underline tabs in the dark header. Outcome is **Damage / Fatalities** radios. Storm type, month, strength, lat, and lon are labeled columns. Type, lat, and lon can be typed; the pin also sets lat/lon. Lon range is −180 to −50 so an East Coast click is not clamped to −60.

The result card is a **side panel** (`app_card_shell` next to the map), not a Leaflet overlay, so the map stays fully clickable. Each chip has a one-line definition:

- **Chance of damage** — \(\hat{P}(Y>0)\), probability NOAA would record any property or crop damage
- **If damage occurs** — \(\widehat{\mathbb{E}}[Y \mid Y>0]\), typical reported dollars among non-zero storms
- **Chance of a death / Deaths if it occurs** — the same two stages for `DEATHS`
- **Population / median income / median home / housing units** — ACS 2024 for the nearest county (point mode) or the zone’s state (forecast-zone mode)

Income is shown on the card and is **not** a model feature. Damage uses home value and housing units. Fatalities use population and housing units.

**Strength:** tornado → EF0–5 dropdown; hail → inch slider; thunderstorm / marine / high / strong wind → knot slider; every other type → “No strength for this type” and `NaN`. OpenStreetMap Mapnik tiles (no API key). Default pin: 35.47, −97.52 (Oklahoma City).

Requires section 15. Skip 16–18 if this is the UI you want to show.

---

## Data decisions, collected for defense

These are the choices a reviewer will poke. Each one is intentional.

1. **Blank NOAA damage → \$0.** Matches the database’s reporting convention and keeps the 76% zero mass in the likelihood. Dropping blanks would select on severity.

2. **Do not impute structurally missing fields.** Magnitude, EF scale, flood cause, and coordinates are type-dependent. Trees handle `NaN`.

3. **Drop 10 undated fatalities; do not invent a day from a multi-day heat event.** Dates that cannot be recovered should not be fabricated.

4. **Median age; empirical (not 50/50) sex fill with seed 42.** Reproducible, distribution-preserving. Irrelevant to the dollar model; relevant if fatalities are tabulated later.

5. **Left-join, then filter types, then collapse to one row per `EVENT_ID` for modeling.** Preserves events with no death/point; avoids overweighting multi-point storms in the loss model.

6. **Frost/Freeze frequency cutoff.** Pre-specified from the count chart; rare types are statistically and product-wise unjustified.

7. **Two models for two NOAA geographies.** Point storms have lat/lon and county ACS. Zone storms have neither; they get state ACS and no coordinates. Mixing them would require fake lat/lon.

8. **County ACS for C, state ACS for Z.** Zones are not counties. CT/PR unmatched counties fall back to state rather than being dropped.

9. **ACS 2024 as current exposure, not a year-matched panel.** The live tool asks about a storm *now*. Using 2024 housing stock is consistent with that. It is inconsistent with a historical 2011 counterfactual; say so.

10. **Time-based train/test (2009–2016 / 2017–2019).** Prevents leakage from the same later-year reporting regime.

11. **Hurdle + `log1p` dollars, not raw-dollar MAE minimization.** The scientific target is \(\mathbb{E}[Y]\). Always-zero wins MedAE and is the wrong product.

12. **Strength units mixed, always paired with `EVENT_TYPE`.** A 2.0 is 2 inches of hail or EF2 or 2 knots, depending on type. The tree can (and does) split on type first.

13. **User-facing type lists are a subset of trained types.** The model can score a blizzard in point mode, but the UI does not offer it because blizzards are zone events in NOAA.

14. **Expected damage is not a property-level insurance quote.** It is the fitted mean of *NOAA-reported event damage* given type, month, strength, location, and coarse exposure.

15. **Fatalities get their own hurdle pair.** 0.6% positive rate vs 24% for damage; population as exposure instead of home value; shallower regressor; probabilities left unweighted so they stay calibrated.

16. **Event-level `DEATHS`, not the long fatalities table.** Age and sex were cleaned for the casualty dump. The count model uses the complete direct+indirect total on `details`, collapsed to one row per `EVENT_ID`, so a three-death tornado is one observation with `DEATHS = 3`.

17. **ACS income is display-only.** The side panel shows median household income because it is a useful place fact. The models never see it. Damage exposure is home value and housing units; fatality exposure is population and housing units.

18. **High damage = \$10,000+, trained on 2009–2019, tested on 2020–2024.** The yes/no models are a third product next to expected dollars and expected deaths. The five later years are a true future test, not a reshuffle of 2009–2019.

---

## Limitations (say these out loud)

- **Reporting, not physics.** Storm Events captures what NWS offices wrote down. Rural under-reporting, changing directives, and \$0-as-blank all flow into the predictions.
- **Nominal dollars, no CPI.** A 2009 \$1M flood and a 2019 \$1M flood are treated as equal. Combined with 2024 home values, this can inflate expected damage relative to historical reports or deflate it relative to today’s rebuild costs, depending on the comparison.
- **ACS timing mismatch.** 2024 5-year estimates on 2009–2019 events.
- **Coarse exposure.** County or state medians, not building-level replacement cost, construction type, or floodplain status.
- **Nearest-centroid lookup** can assign the wrong county/zone near a border.
- **NWS zone vintage.** Centroids are 2025; historical `STATE_ZONE` values match about 82% of them.
- **Heavy tails.** MAE will always look large. A depth-6 tree shrinks extreme predictions. The model is better at “will there be damage, and is it thousands vs tens of thousands?” than at pricing a billion-dollar hurricane remnant.
- **Type-median baseline can beat MAE/MedAE** by predicting \$0. That is a property of zero inflation, not evidence that type averages are a better expected-loss model.
- **No causal claim.** Lat/lon and census fields are correlates of reported loss, not a controlled estimate of “building more houses causes more damage” in the intervention sense (though exposure is the obvious mechanism).
- **Rare-event location splits.** With ~1,100 fatal point training rows, lat/lon can put a lot of weight on historically deadly metros. Test-set *average* expected deaths match actual deaths; a single urban tornado pin can look high. Quote the three-number breakdown, not just the headline.
- **sklearn pickle versions.** Reloading `joblib` files across sklearn 1.8 vs 1.9 can warn. Retrain in the same environment for a grade-critical demo.
- **Median income on the card is not a feature.** A reviewer who sees four ACS chips can assume all four enter the model. Only home value and housing (damage) or population and housing (fatalities) do.
- **High-damage 0.5 cutoff is conservative.** 2020–2024 recall is 0.23. Ranking skill is the result (AUC 0.84). Lower the threshold if you want more of the \$10k+ storms.
- **No land/water feature.** A pin in the Gulf still gets the nearest parish’s housing stock. An EF2 “over water” can show a high chance of damage because the model sees Gulf-Coast lat/lon plus county ACS, not coastline.
- **2020–2024 high-damage rate is lower than 2009–2019** (7.5% vs 11.3%). Mean predicted probability drops with it (0.112 vs 0.075 actual). Treat that as reporting/mix shift, not proof the cutoff is wrong.

---

## Quick answers

These are the basics a reviewer will ask. One-line versions live in [`CHEATSHEET.md`](CHEATSHEET.md).

**What is the target?**
Damage: `DAMAGE_TOTAL = DAMAGE_PROPERTY + DAMAGE_CROPS` in **nominal** NOAA dollars (no CPI). Fatalities: `DEATHS = DEATHS_DIRECT + DEATHS_INDIRECT` on `details`, one row per `EVENT_ID`. High damage: `DAMAGE_TOTAL >= 10000`.

**Why a hurdle instead of one regressor?**
Point mass at 0 plus a heavy positive tail. One regressor is pulled toward \$0 by the mass and toward catastrophes by the tail. Classifier gets the mass; log1p regressor gets the positives; product is \(\mathbb{E}[Y]\).

**Why not Tweedie / zero-inflated Poisson / one GLM?**
Hurdle is the same scientific idea, with trees that accept NaNs and categoricals. Tweedie still fights the 76% zero mass and the billion-dollar tail in one mean. ZIP is a count model; dollars are not counts.

**Why HistGradientBoosting?**
Native missing values (`strength` is NaN for heat/flood/winter). Native categoricals (type and month). Fast on ~300k rows. Depth 6 (damage and high-damage) / 4 (death count, because only ~1,100–1,500 fatal training rows). No `class_weight`: probabilities stay calibrated.

**Why does type-median / always-zero beat MAE or MedAE?**
Most rows *are* zero. Always-zero has MedAE \$0 and is useless as an expected-loss tool. Defend **AUC** (stage 1 ranking) and **mean calibration** (mean expected ≈ mean actual).

**Holdout 2017–2019 (hurdle)**
Damage AUC: point **0.880**, zone **0.947**. Fatality AUC: point **0.822**, zone **0.861**. Mean expected deaths ≈ mean actual (point 0.0051 vs 0.0048; zone 0.0215 vs 0.0201).

**Did the high-damage models see 2020–2024?**
No. They train on all 2009–2019. Section 14d scores 319,482 later events. Overall AUC **0.837**. High rate in that window is 7.5%; mean predicted \(P\) is 0.112. Recall at 0.5 is 0.23 because the cutoff is conservative.

**Why is 76% of damage \$0?**
Blank NOAA damage fields parse to **\$0**. Offices leave the field empty when they have no figure. Dropping blanks would train only on storms someone costed out (more severe). \$0 means “no dollars reported.”

**Why ACS 2024 on 2009–2019 storms?**
Census API needed a key. Census Reporter’s latest 5-year file is the exposure for a live “storm here, now” tool. It is not a 2011 housing reconstruction.

**Income is on the card. Is it a feature?**
No. Display only. Damage and high-damage use `log_home_value` + `log_housing`. Fatalities use `log_population` + `log_housing`.

**Why not put YEAR in the model?**
The live tool asks about a storm *now*. Year would become a trend the user cannot set, and a 2019 dummy would not apply to a 2026 click.

**Why not duration, injuries, or the narrative?**
Unknown before the event is documented, or they leak the outcome.

**Why not one model per storm type?**
Nineteen separate hurdle pairs would starve rare damaging types. Type is a categorical split inside one tree.

**Chance of damage over open water looks high. Why?**
The model does not know coastline. A Gulf pin still gets Plaquemines Parish housing plus Gulf-Coast lat/lon. An EF2 there is scored as a landstorm. **Marine Thunderstorm Wind** is the NOAA type over water (0.2% of those rows report damage).

**Is this causal?**
No. Census and lat/lon are correlates of *reported* loss. Exposure is the obvious mechanism; there is no intervention design.

**Can I re-run sections 1–12 after adding 2020–2024 files?**
No. `load_storm_table` globs every matching CSV and would mix later years into the 2009–2019 training table. Keep `events_with_census.csv`. Section 14d loads 2020–2024 on its own.

**What would you do next?**
Year-matched ACS, CPI, point-in-polygon, a land/water mask, a calibration plot, a lower high-damage decision threshold, and a shallower location effect so one metro cannot dominate fatal tornadoes.

---

## Talking through a live demo

For one-line answers, use [`CHEATSHEET.md`](CHEATSHEET.md). A clean story for a professor:

1. NOAA reports storms as events, optional deaths, and optional points. We keep that structure through the join, then model **events**.
2. Most events are \$0. We therefore estimate *whether* damage is reported and *how much if so*, then multiply. That product is expected damage.
3. Location is not one system: convective storms have points and counties; winter/heat/drought have forecast zones. Two models, two census grains.
4. The user supplies four things a person would actually know (place, type, month, strength). Everything else is looked up.
5. Holdout is future years, not a random shuffle.
6. On the damage screenshot: 12% chance of a report, about \$44k if there is one, so about \$5.2k on average in Duchesne County given that storm recipe and that county’s housing stock.
7. Switch the radio to **Fatalities** without moving the pin. Same storm, population as exposure. ~0.8% chance of any death, ~1.3 deaths if there is one, expected ~0.01 — about one death per 90 such storms. Switch Point → Forecast zones and pick Heat to show that deaths concentrate in different types than dollars (heat kills; hail rarely does).
8. If they ask about the ACS chips: population, home value, and housing units go into the model (log1p). Median income is on the card only.
9. High-damage yes/no is a third model. \$10k+ is the costly tail (11% of 2009–2019). Trained on all 2009–2019, scored on 2020–2024 (319k events, AUC 0.84). Quote `p_high_damage`; the 0.5 call misses many true positives.

If asked “why not just predict the average damage of tornadoes in Utah?”: a statewide type average ignores month, EF rating, and the county’s housing value, and it still has to decide whether to average in the zeros. The hurdle model is that average, conditioned on the features, with the zeros handled explicitly. The fatality tool is the same argument with a 0.6% base rate. The high-damage classifier is the same features aimed at the expensive tail, checked on five later years.

### Do not say

- “The model predicts this house will lose \$5,218.”
- “MAE is worse so the model failed.”
- “We imputed missing tornado scales / lat / lon.”
- “Zones are joined to counties.”
- “ACS is year-matched to each storm.”
- “Income is a model feature.”
- “class_weight balanced on deaths.”
- “Carto basemap” (it needs a key).
- “This is causal” or “this is an insurance quote.”
- “Chance of any damage is the same as high-damage.”
- “The 0.5 high-damage call catches most \$10k storms.”
- “An EF2 over the Gulf should have 89% chance of property damage.”
- “I rebuilt sections 1–12 after adding 2020–2024 files.”

---

## Function index

| Function | Section | Role |
|---|---|---|
| `load_storm_table` | 2 | Concatenate yearly CSVs for one NOAA table |
| `missing_summary` | 4 | Missing counts and percents |
| `parse_damage` | 6 | `5.00K` / `1.2M` / `0.50B` → dollars; blank → 0 |
| `_base_ax` / `make_point_map` / `make_zone_map` / `render_map` | 13 | Toggleable EDA maps |
| `add_model_features` | 14 | Strength, log census, labels, categoricals |
| `time_split` | 14 | 2009–2016 train, 2017–2019 test |
| `align_categories` | 14 | Freeze test categoricals to train |
| `expected_dollars` | 14 | \(P(Y>0) \times \mathbb{E}[Y \mid Y>0]\) |
| `train_hurdle` | 14 | Fit classifier + positive-part regressor; score vs type-median |
| `bundle_for_save` | 14 | Joblib payload |
| `predict_damage` | 14 | Batch expected dollars from a bundle |
| `nearest_row` | 15 | Equirectangular nearest centroid |
| `lookup_place` | 15 | Click → `(home_value, housing, label, population)` |
| `current_strength` / `sync_strength` / `current_kind` | 15 | UI → model inputs |
| `estimate_damage` | 15 | One-row hurdle prediction |
| `draw_background` / `draw_marker` / `on_map_click` / `on_mode_change` | 15 | Matplotlib click UI |
| `click_strength` / `click_kind` / `click_outcome` / `click_estimate` | 16 | Shared map: damage or fatality hurdle |
| `click_set_pin` / `click_on_map` / `click_on_pin` / `click_on_mode` / `click_sync_strength` | 16 | Pin / click / tab wiring |
| `ui_estimate` / `ui_card_html` / `ui_place_toolbar` | 17 | Tab + radio layout and result card |
| `ui_set_pin` / `ui_on_map` / `ui_on_pin` / `ui_on_tab` / `ui_sync_strength` | 17 | Shared pin and storm inputs |
| `mod_estimate` / `mod_card_html` / `mod_header_html` | 18 | Modern header and chip card |
| `mod_set_pin` / `mod_on_map` / `mod_on_pin` / `mod_on_tab` / `mod_sync_strength` | 18 | Same pin wiring, `mod_` prefix |
| `app_estimate` / `app_card_html` / `app_header_html` / `app_place_facts` | 19 | Side-panel card with ACS facts |
| `app_set_pin` / `app_on_coords` / `app_on_map` / `app_on_pin` / `app_on_tab` / `app_sync_strength` | 19 | Pin, typed lat/lon, EF/hail/wind strength |
| `add_fatality_features` | 14b | Strength, log population/housing, death labels |
| `expected_deaths` | 14b | \(P(D>0) \times \mathbb{E}[D \mid D>0]\) |
| `train_fatality_hurdle` | 14b | Fatality classifier + count regressor |
| `fatality_bundle_for_save` | 14b | Joblib payload |
| `add_high_damage_features` | 14c | Strength, log census, `high_damage` label |
| `train_high_damage_clf` / `predict_high_damage` | 14c | \(P(\text{DAMAGE_TOTAL} \ge \$10{,}000)\) |
| `download_year_files` / `prepare_noaa_years` / `score_frame` | 14d | Pull later NOAA years and score them |

---

## Counts at a glance

| Quantity | Value |
|---|---|
| Details / fatalities / locations loaded | 684,778 / 8,374 / 714,412 |
| Fatalities after dropping missing dates | 8,364 |
| Age / sex imputed | 1,320 ages (median 50); 857 sexes (~67.5% M) |
| Types kept (Frost/Freeze and above) | 19 |
| Unique events in the model table | 643,351 |
| With coordinates / without | 417,380 / 225,971 |
| `CZ_TYPE` C / Z | 398,024 / 245,327 |
| Census grain county / state | 394,633 / 248,718 |
| `DAMAGE_TOTAL = 0` | 75.9% |
| Any-damage rate (`DAMAGE_TOTAL > 0`) | 24.1% |
| Median / mean damage (all events) | \$0 / ~\$271,000 |
| Median / mean damage given > 0 | \$6,000 / ~\$1.13 million |
| Events with `DEATHS > 0` | 3,633 (0.565%) |
| Mean deaths given > 0 (point / zone) | 1.81 / 1.55 |
| High-damage cutoff | \$10,000 (11.3% of 2009–2019 events) |
| High-damage AUC 2017–2019 (point / zone) | 0.841 / 0.883 |
| High-damage AUC 2020–2024 (all / point / zone) | 0.837 / 0.810 / 0.779 |
| 2020–2024 scored events | 319,482 |
| 2020–2024 high-damage rate / mean \(P\) | 7.5% / 0.112 |
| Point-model test AUC (damage / death) | 0.880 / 0.822 |
| Zone-model test AUC (damage / death) | 0.947 / 0.861 |
