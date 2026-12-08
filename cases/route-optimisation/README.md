# Route optimisation

Carrying Lumoda's Monday store deliveries more cheaply with the same goods, the same day and the same windows
(stage "Warehousing and logistics", series Route optimisation, 6 articles). The case stands on the logistics layer
(`data/output/en/logistics/`, relabelled from the generator's `perakende_veri.lojistik`) and does not change it.
The six arms are a ladder; every step adds one decision to the one before:

- `K0` Lumoda: the published plan (`lumoda_route`); the baseline.
- `K1` Sequence: Lumoda's trips, within each trip the order with the fewest km.
- `K2` Window: the same trips; the departure is the latest time at which, in the plan, every stop's handover is at
  least the safety margin before its delivery window closes; a stop that breaks the margin is moved forward.
- `K3` Consolidation: the savings method (Clarke-Wright) from one-stop trips; the merge conditions are the load,
  the plan's risk (late stops at margin 0), the weekly driving limit and the planned TRY.
- `K4` Vehicle: K3 + Lumoda's part-load deliveries become merge candidates + the vehicle type and the own/hired
  fleet choice.
- `K5` Combined: a local search on top of K4's day (move, swap, intra-trip 2-opt; at most `LOCAL_ROUNDS` rounds).

The scope is Monday deliveries and the DC only; outside Mondays Lumoda's rule stays. The arms do not see the
hidden truth (`ArmInput`); the plans are measured on five paths (path 0 = the published world) by the generator's
measurement engine. The safety margin is chosen on the 2023 Mondays (52) only, on path 0 only; the headline is the
2024–2025 Mondays (105), five paths, settings unchanged. **Condition:** an arm passes if on each of the five paths
its late count does not exceed Lumoda's on the same path; no TRY price is put on lateness. The headline is the
median of the matched per-path TRY gap of the cheapest arm that passes. The cast (Levent, Deniz) keep their names.

Ported from the Turkish edition's `vakalar/rota-optimizasyonu` (package `rota_opt`, series "Rota Optimizasyonu").
Design: the Turkish edition's `docs/superpowers/specs/2026-12-07-rota-optimizasyonu-design.md` (`docs/` is a
separate repository; the rulings R1–R43 are cited in the code). This file gives no numbers: the results are in
the report, by section.

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English full run** (the
Turkish one took 3 hours wall-clock, ~30 hours CPU). Instead:

1. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\rota-optimizasyonu\cikti\rapor.txt`. `number_check.py` checks the
   English articles against it by default (Turkish number format); `--english` checks against this repo's
   `output/report.txt` instead:

       ..\..\.venv\Scripts\python number_check.py
       ..\..\.venv\Scripts\python number_check.py --english

   The articles' directory is `site/src/content/article/warehousing/route-optimisation` (stage `depo-lojistik`
   → `warehousing`, series slug `rota-optimizasyonu` → `route-optimisation`, the series and its six articles in
   `glossary/site.tsv`).
2. **The site's demo map is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/rota-optimizasyonu.json` and writes `site/src/data/scenarios/route-optimisation.json`
   (names through `glossary/library.tsv`, kinds `ro_scenario`, `ro_value`, `measure`; numbers untouched).
   `scenarios.py` (the port of `senaryolar.py`) writes the same file in the same form from an English run.
3. **The code is shown equal to the Turkish code** on single days (below, "Parity"). The owner decided this
   series gets no new tests (2026-12-08): the Turkish `tests/` are not ported.

## Reading order

1. **The report** (`report.py`; under rule B the Turkish `cikti/rapor.txt`): the series' one source of truth.
   Sections: DISCOVERY, LUMODA, COST, PARAMETERS, CALIBRATION, MAIN TABLE, PATHS, HEADLINE, YEARS, COST LINES,
   K1–K5 (each arm's method line and its article's facts), BINDING DIMENSION, CURVE, DISTANCE TO OPTIMUM, SCENE,
   DEMO, 157 DAYS, LIMITS, CONSERVATION. Headline numbers are path medians; path-0 numbers are labelled "in the
   published data".
2. **The articles** (`site/src/content/article/warehousing/route-optimisation/`), in order: `levents-monday`,
   `what-a-trip-costs`, `sequence-and-window`, `combining-cities`, `vehicle-and-load`, `who-makes-the-decision`.
3. **The code**, in the order of the data flow (`route_optimisation/`):
   1. `constants.py`, `settings.py`: the parameters (the report's PARAMETERS section) and an arm's settings.
   2. `ordering.py`: the Turkish order of the labels (below, "English differences").
   3. `inputs.py`: `ArmInput`; the arms' one door to the data.
   4. `timing.py`: the planned schedule (the engine's algorithm, every multiplier 1), the latest departure, the
      plan's TRY.
   5. `sequence.py` (K1), `window.py` (K2), `consolidation.py` (K3), `vehicle.py` (K4), `local_search.py` (K5);
      `arms.py` registers them.
   6. `plan_check.py`: the plan check (`InvalidPlan`); capacity and driver breaches are caught before measuring.
   7. `engine.py`: the one door to the measurement engine (below); `measure.py`: measurement on five paths and
      the late count (window breach ∪ day slip ∪ pushed to part load).
   8. `calibration.py`: 2023, path 0; it takes the measurer as an argument and cannot see the headline days.
   9. `exact.py`: the PuLP/CBC exact model, on small samples only (distance to optimum).
   10. `runner.py`: the cache, the process pool and the run blocks; `story.py`: the articles' facts.
   11. `report.py`, `scenarios.py` (demo), `number_check.py`, `site_demo.py` (rule B).

## The engine adapter and rule R4

The measurement engine is the Turkish generator's (`perakende_veri.lojistik`, pinned with `data/`), and it speaks
Turkish. **All contact with `perakende_veri` is in `route_optimisation/engine.py`**:

- the arms read the English layer (`data/output/en/logistics/`, `LUMODA_LOGISTICS` overrides it);
- the engine measures on the Turkish build's route tables (`LUMODA_TR_LOGISTICS`, default
  `..\perakendeanalitigi\veri\cikti\v4_lojistik` next to this repo; seed and layer version from its
  `meta.json`). `engine.read` checks that the two editions have the same rows, delivery id by delivery id;
- `engine_plan` turns an English plan into the engine's: columns back through `glossary/columns.tsv` (table
  `lumoda_rota`), `vehicle_type` back through `values.tsv` (`part_load` → `parsiyel`), ids back through
  `codes.tsv` (`D…` → `T…`, `DC` → `DEPO`); a value without a Turkish twin is a `KeyError`;
- the engine's measurement (`RotaOlcumu`) comes back as `RouteMeasurement(trips, stops, part_load, summary)`,
  columns through the glossary (`lumoda_route_cost`, `lumoda_route_stop`) and `library.tsv` (kinds
  `ro_engine_column`, `ro_summary`), values and ids forward; no number changes;
- the generator's rule constants are re-exported under English names (`DC_READY_MIN`, `HIRE_PREMIUM`,
  `LUMODA_FIRST_ARRIVAL_MIN`, `PART_LOAD_THRESHOLD_KM`).

**Rule R4** (the Turkish `tests/test_sizinti.py`): the arm modules (`constants.ARM_MODULES`) do not see the hidden
truth or the measurement. Here they import no `perakende_veri` at all and take only the rule constants from
`engine`; they do not use the names of `constants.FORBIDDEN_NAMES` (the actual tables and columns, the hidden
truth). The measuring side is `constants.MEASUREMENT_MODULES` (`engine`, `measure`, `calibration`, `runner`,
`story`).

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library
(`retail-analytics`, `cases/shared`), the pinned generator (`perakende-veri`) and the glossary
(`retail-lab-data`) from `data/`. Then:

    ..\..\.venv\Scripts\python -m pip install pulp==3.3.2
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

The English layer is built by `data/` (`data/output/en/logistics/`); the engine also needs the Turkish build
(`veri/cikti/v4_lojistik/` in the Turkish repo, seed 2027, layer version 1).

## Running (optional under rule B)

    ..\..\.venv\Scripts\python -m route_optimisation.runner calibrate headline all157 curve exact measure
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py      # site/src/data/scenarios/route-optimisation.json
    ..\..\.venv\Scripts\python number_check.py --english

The order binds. `calibrate` writes the settings to `output/calibration.json`, `headline`, `all157` and `curve`
read them; `exact` writes `output/exact.json`; `measure` runs no arm, it measures the cached plans, builds the
scene, the articles' facts and the demo and writes `output/run.json`. `report.py` and `scenarios.py` read only
`run.json`. The long run belongs in a separate process with about 10 workers (R31; processes only, not threads:
`exact.solve_exact` changes the working folder); the log is `output/run.log`. `--first N` runs the first N days
of every day set (development).

**Cache** (`output/` is outside git). A plan is per day:
`output/plans/<plan key>/{arm}_{settings.identity}_{YYYYMMDD}.parquet`; the plan key is the code identity of the
arm modules and of the generator's rule constants with the sha256 of the Turkish build's `meta.json`. A
measurement is `output/measurements/{sha}_p{path}.json`. `run.json` and `calibration.json` carry the identities
of the arm, measurement, runner and calibration code and of the data; `report.py` exits 1 on an old one and
prints nothing.

## Names

| English | Turkish |
|---|---|
| package `route_optimisation` | `rota_opt` |
| `constants`, `settings`, `ordering` (new), `inputs`, `timing`, `plan_check`, `arms` | `sabitler`, `ayar`, —, `girdi`, `zaman`, `denetim`, `kollar` |
| `sequence` (K1), `window` (K2), `consolidation` (K3), `vehicle` (K4), `local_search` (K5), `exact` | `sira`, `pencere`, `birlestirme`, `arac`, `yerel`, `tam` |
| `engine` (new), `measure`, `calibration`, `runner`, `story` | —, `olcu`, `kalibrasyon`, `kosucu`, `hikaye` |
| `report.py`, `scenarios.py`, `number_check.py`, `site_demo.py` (new) | `rapor.py`, `senaryolar.py`, `sayi_denetimi.py`, — |
| arms K0 Lumoda, K1 Sequence, K2 Window, K3 Consolidation, K4 Vehicle, K5 Combined | K0 Lumoda, K1 Sıra, K2 Pencere, K3 Birleştirme, K4 Araç, K5 Birleşik |
| `Settings` (`margin_min`, `driving_margin`, `full_enumeration_limit`, `savings_lambda`, `local_rounds`, `departure_step_min`, `identity`) | `Ayar` (`guvenlik_dk`, `surus_payi`, `tam_sayim_esigi`, `tasarruf_lambda`, `yerel_tur`, `kalkis_adim_dk`, `kimlik`) |
| `ArmInput`, `Arm`, `FunctionArm`, `ARMS`, `InvalidPlan`, `Condition`, `CalibrationSetup`, `CalibrationResult`, `ExactResult`, `Runner`, `CachedArm`, `Stop` | `KolGirdisi`, `Kol`, `FonksiyonKol`, `KOLLAR`, `GecersizPlan`, `Kosul`, `KalibrasyonOrtami`, `KalibrasyonSonucu`, `TamSonuc`, `Kosucu`, `OnbellekKol`, `Durdur` |
| blocks `calibrate`, `headline`, `all157`, `curve`, `exact`, `measure`; CLI `--workers`, `--folder`, `--log`, `--first` | `kalibre`, `manset`, `tum157`, `egri`, `tam`, `olc`; `--isci`, `--dizin`, `--gunluk`, `--ilk` |
| `output/` (`plans/`, `measurements/`, `calibration.json`, `exact.json`, `run.json`, `run.log`, `report.txt`) | `cikti/` (`planlar/`, `olcum/`, `kalibrasyon.json`, `tam.json`, `kosu.json`, `kosu.log`, `rapor.txt`) |
| report sections DISCOVERY, LUMODA, COST, PARAMETERS, CALIBRATION, MAIN TABLE, PATHS, HEADLINE, YEARS, COST LINES, K1–K5, BINDING DIMENSION, CURVE, DISTANCE TO OPTIMUM, SCENE, DEMO, 157 DAYS, LIMITS, CONSERVATION | KEŞİF, LUMODA, MALİYET, PARAMETRELER, KALİBRASYON, ANA TABLO, YOLLAR, MANŞET, YILLAR, KALEMLER, K1–K5, BAĞLAYICI BOYUT, EĞRİ, OPTİMUMA UZAKLIK, SAHNE, DEMO, 157 GÜN, SINIRLAR, KORUNUM |
| demo axis `arm` (`lumoda`, `k2`, `k5`) | `kol` (`lumoda`, `k2`, `k5`) |

Terms: part load (`parsiyel`), trip (`sefer`), delivery window (`teslim penceresi`), safety margin (`güvenlik
payı`), path (`yol`), headline (`manşet`). Every name the case gives its modules, functions, classes, fields,
constants, keys, columns, report sections, blocks, CLI and files is in `glossary/library.tsv`, kinds `ro_*`;
published columns are in `glossary/columns.tsv` (the logistics layer), values in `values.tsv`, ids in
`codes.tsv`. Money is TRY (the report's TRY m).

## English differences

The port changes no rule and no number; these differences are deliberate.

- **Canonical order** (`ordering.py`). The Turkish case sorts some labels as text and a few results depend on that
  order: the exact model's column order and the names of its hired variables (PuLP hands its variables to CBC in
  name order), the samples' (date, region) order before the seeded shuffle and the sample label, the exact
  block's per-region counts, the demo's part-load cities, and in the story and the report the cities at the
  limit, the latest city, the city pair, the tours, the shared cities and the vehicle counts (ties by name).
  English labels sort differently (`Akdeniz` first in Turkish, `Mediterranean` not; `kamyon` before `tir`,
  `rigid` after `artic`), so every such sort ranks the English labels in the order of their Turkish labels
  (cities by the shared `retail_analytics.order`). Ids keep their order (only their prefix changes). In the
  exact model the hired variable of a type is `hired_<rank>_<type>`, the rank of its Turkish label, so the
  variables reach CBC in the Turkish model's order.
- **The engine adapter** (`engine.py`, above): the arms read English tables, the engine measures on the Turkish
  build's route tables, and plans and measurements are translated at that door.
- **`Settings.identity`** hashes the English field names, so it differs from the Turkish `Ayar.kimlik`; it only
  names cache files and calibration rows, it is not a number of the report.
- **`FORBIDDEN_NAMES`** leaves out the Turkish `varis_gunu`: its English name, `arrival_date`, is also the
  published arrival date of the `delivery` table, which the arms read.
- **`Schedule.handover_start_min`** (Turkish `teslim_bas_dk`): `handover_min` is the published actual column
  the arms must not name.

## Parity

No test files (owner, 2026-12-08). The port was checked by hand on single days, both editions in the English
venv with the same pinned engine, the Turkish package run in-process read-only (nothing written in the Turkish
repo):

- the first headline Monday (2024-01-01), every arm K0–K5 with `Settings()`, path 0: the plans are equal row for
  row after relabelling through the glossary, and every summary value (TRY, late count, km, trips, fills, …) is
  equal to the last bit;
- the exact model on three one-region samples of that kind (2024-01-01, -08, -15): routes, exact TRY, lower bound,
  optimality and K5's TRY equal.

## Limits

- Only Monday deliveries are measured; outside Mondays Lumoda's rule stays. The source is the DC only; the
  delivery day, the frequency and the DC's ready time do not change.
- Part load has no time model: whether a part-load delivery is late is not measured; pushing what Lumoda routes to
  part load counts as late.
- No TRY price was put on lateness; the late count is a separate condition.
- A vehicle's identity does not carry across Mondays: every Monday is one wave; the weekly driving limit is checked
  per trip.
- Calibration on the safety margin only (R30), in 2023 only, on path 0; the headline is out of sample. CURVE is
  measured on the headline days and picks no setting.
- The distance to optimum is with the planned cost, at safety margin 0, on small samples of the distant regions;
  not the measured TRY. No OR-Tools and no ready VRP solver; PuLP/CBC only on these samples.
