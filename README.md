# CS 506 Final Project: Predicting B Line Express Runs Near BU

## Problem

BU students living in West Campus and Allston sometimes have to get off a train at peak hours because it becomes an express train, running directly to Harvard Avenue after two trains bunch together.

On the B line around the BU stops (Kenmore to Harvard Ave), we want to predict **if, and when**, a B line train *t* arriving at stop *s1* will go express to a station *s2*. Or if this is impossible, we could do smth easier:

using certain feature parameters to predict the possibility of a train is going express. The potential features are:
- Period of the day, e.g., morning or afternoon is peak period for students go to or go from BU.
- How far away the train behind, in number of stops, or in time.
- Weather?

## Goals

1. On the B line around the BU stops, predict whether a B line train will run express, based on:
   - Time since the departure of the last train at the same station *s1* (seconds)
   - Historical travel time between stations *s1* and *s2* (seconds)
   - Absolute difference between the scheduled and actual time of train *t* at *s1* (seconds)
2. Identify when and where express runs happen most often (hour, day of week, stop).

### Fallback

Predict wait time at BU stops based on class schedules and weather. This is a regression on the minutes until the next B train at BU East, BU Central, or Amory St, using hour, day, and upstream headway.

## How to Measure the Goal

Successfully predict whether a train will become an express train based on the input parameters of our model:

- Time since the departure of the last train at the same station (seconds)
- Historical travel time between stations (seconds)
- Absolute difference between the scheduled and actual time of train *t* at *s1* (seconds)

## Timeline (~10 weeks, due 12/9)

| Weeks | Dates | Tasks |
|---|---|---|
| 1–2 | Oct 5 – Oct 18 | Download headways and travel-time data and the schedule. Confirm that B line surface stops are covered. Define and extract express labels (trips with no events at intermediate stops). |
| 3–4 | Oct 19 – Nov 1 | Clean the data to keep only B line trains at stops from Kenmore to Harvard Ave. Build features: previous-train headway, historical travel time *s1* → *s2*, and schedule deviation. *(October check-in)* |
| 5–6 | Nov 2 – Nov 15 | Visualize express trains against each parameter. |
| 7–8 | Nov 16 – Nov 29 | Build data models (pending). *(November check-in)* |
| 9–10 | Nov 30 – Dec 9 | Makefile, tests, GitHub workflow, final README, and recorded presentation. |

## Data Sources

| Data | Purpose | Link |
|---|---|---|
| MBTA Rapid Transit Headways | Time between the current and last train at a station | [ArcGIS](https://mbta-massdot.opendata.arcgis.com/datasets/fffd5e8ff7f042deb7834f3badf49e58/about) |
| MBTA Rapid Transit Travel Times | Travel time between stations, which captures pedestrian and road traffic effects | [ArcGIS](https://mbta-massdot.opendata.arcgis.com/datasets/5f71a5c035fc4a4dad1b7fa73ba27ef8/about) |
| MBTA B Line Schedule | The MBTA's proposed schedule | [PDF](https://cdn.mbta.com/sites/default/files/media/route_pdfs/SUB-S3-P4.pdf) |
| MBTA LAMP Subway Performance Data | Scheduled time of every trip at every stop (schedule-deviation feature) | [performancedata.mbta.com](https://performancedata.mbta.com) |
| MBTA LAMP alerts (`LAMP_RT_ALERTS`) | Archive of rider alerts (delay-alert feature, label check) | [performancedata.mbta.com](https://performancedata.mbta.com) |
| MLB Stats API | Red Sox home games at Fenway (tested as a feature, not kept) | [statsapi.mlb.com](https://statsapi.mlb.com) |
| Open-Meteo historical weather | Hourly rain, snowfall and temperature at BU (rain and temperature are features) | [open-meteo.com](https://open-meteo.com) |

None of these sources says when a train ran express (confirmed by the MBTA and by
`src/audit_new_data.py`), so express runs are labelled from dwell times. See `docs/november_checkin.md`.

## Setup

Requires Python 3 (tested on 3.14).

```bash
git clone <repo-url>
cd cs-506-final-project
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download the monthly CSVs (Jan–Sep 2026) from the two ArcGIS links above and put them in:

- `datasets/headway/`: files named `YYYY-MM_Headways.csv`
- `datasets/travelTime/`: the light-rail files, named `YYYY-MM_LR*TravelTimes.csv` (the `HR` heavy-rail files are not used)

For the November model, also download `LAMP_RT_ALERTS.parquet` and `LAMP_ALL_RT_fields.parquet`
from [performancedata.mbta.com](https://performancedata.mbta.com) into `datasets/lamp/`.
`download_schedule.py` fetches the daily Subway Performance files itself.

The raw data is about 15 GB and is gitignored.

## Running

### Final (December): one notebook

`notebooks/final_checkin.ipynb` holds all the code for the final version: it downloads LAMP
Jan 2022 – Nov 16, 2026, cleans, makes figs 1–8, builds features, trains and tunes the models, stacks
them, and scores the test months (Sep 1 – Nov 16, 2026). It also downloads the Red Sox schedule
and BU weather (cached in `datasets/external/`). Outputs go to `data_processed/final/` and
`figures/final/`; the write-up is `docs/final_checkin.md`. It needs
`datasets/lamp/LAMP_RT_ALERTS.parquet` (covering up to 2026-11-16), plus the ArcGIS 2024–2025 files
for the LAMP cross-check.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/final_checkin.ipynb
```

On macOS, LightGBM and XGBoost need OpenMP: `brew install libomp`. A full run takes about
1 hour 40 minutes on a 16 GB laptop (peak memory 3.8 GB).

**Result (test months):** the final model, a 3-layer stack of 7 models (including LightGBM, XGBoost,
CatBoost and a PyTorch neural net), flags 562 trains; 156 of them ran express (**27.8% precision**), out of 306
express runs (**51.0% recall**). Only 0.73% of trains go express.

### October / November: scripts in `src/`

Run the scripts in order from `src/`:

```bash
cd src
../.venv/bin/python extract.py            # raw CSVs → B line parquet files in data_processed/data_cleaned/
../.venv/bin/python process.py            # express labels → express_trains.parquet, GeneralStats.json
../.venv/bin/python visualize.py          # figures 1–7 + dwellTime.csv + figure_data/*.csv
../.venv/bin/python download_schedule.py  # LAMP Subway Performance Data (Jan–Sep 2026) → B line schedule
../.venv/bin/python features.py           # model table: features known when a train arrives, train/val/test split
../.venv/bin/python model.py              # logistic / tree / boosting / MLP → model_results.json
../.venv/bin/python visualize_model.py    # figures 8–12 + figure_data/*.csv
../.venv/bin/python audit_new_data.py     # what the LAMP files contain → new_data_audit.json
```

Settings such as the dwell threshold (25 s) and the 6:00–22:00 window are in `src/common.py`.

## Directory Tree

```
cs-506-final-project/
├── datasets/                     # raw MBTA data (not in git)
│   ├── headway/
│   ├── travelTime/
│   ├── performance/              # LAMP Subway Performance daily files (download_schedule.py)
│   ├── lamp/                     # LAMP_RT_ALERTS, LAMP_ALL_RT_fields
│   └── external/                 # Red Sox games + BU weather (downloaded by the final notebook)
├── notebooks/
│   └── final_checkin.ipynb       # final version: all code, cleaning → models → results
├── src/
│   ├── common.py                 # stop lists, thresholds, paths
│   ├── extract.py                # step 1: filter raw CSVs to the B line
│   ├── process.py                # step 2: label express runs, find trains in front/behind
│   ├── visualize.py              # step 3: figures and the data behind them
│   ├── download_schedule.py      # step 4: LAMP schedule for every B line trip-stop
│   ├── features.py               # step 5: model features + time split
│   ├── model.py                  # step 6: train, tune on July, test on Aug–Sep
│   ├── visualize_model.py        # step 7: model figures 8–12
│   └── audit_new_data.py         # do the LAMP files contain express ground truth?
├── docs/
│   ├── november_checkin.md       # November check-in write-up (models and results)
│   └── final_checkin.md          # final write-up
├── data_processed/
│   ├── final/                    # final notebook outputs (tables, figure_data/, data_cleaned/ not in git)
│   ├── express_trains.parquet    # one row per express departure
│   ├── dwellTime.csv             # data for fig1
│   ├── GeneralStats.json         # trip, departure and express departure counts
│   ├── data_quality.json         # cleaning counts
│   ├── model_results.json        # model metrics, settings, ablation
│   ├── new_data_audit.json       # LAMP dataset audit
│   ├── figure_data/              # data for fig2–fig7
│   └── data_cleaned/             # intermediate parquet files (not in git)
├── figures/                      # fig1–fig12 PNGs; final/ = final notebook figs 1–8
└── requirements.txt
```
