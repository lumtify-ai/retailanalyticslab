# Network design

Should Lumoda open a second facility beside its DC in Gebze: what would it cost, how many days sooner would the goods arrive, and
how much would those days add to sales (stage "Warehousing and logistics", series Network Design, 5 articles)? The case stands on
the logistics layer (`data/output/en/logistics/`) and on the sales simulation of the generator (`perakende_veri.v4`); the route
methods come from the sister case (`route_optimisation`, `cases/route-optimisation`). None of them is changed.

The arms are a ladder:

| arm | what |
|---|---|
| `A0` Lumoda | a single DC; by lorry up to 830 km by road, by part load beyond. The published record, exactly |
| `A1` Limit | a single DC; the limit is 500 km (chosen in 2023) |
| `A2` By load | a single DC; the cheaper of the two before every trip |
| `A3` Izmir cross-dock, `A4` Ankara cross-dock, `A5` Ankara DC, `A6` Adana DC | a second facility under A2's rule. `_fast`: a store is tied to the facility that delivers soonest; `_cheap`: a city to the one that serves it most cheaply |

The cross-dock in Ankara is not in the data; it is our assumption. Controls that are not candidates: a facility under today's rule
(`A3x` … `A6x`), several facilities together, the choice with hindsight, every store in 1 and in 3 days, part load that comes late,
grids of the tariff and of the volume, and the Mondays with the method of Route Optimisation.

Ported from the Turkish edition's `vakalar/ag-tasarimi` (package `ag_opt`, series "Ağ Tasarımı").

## Measured result

2024–2025, TRY million a year, the median of ten paths. The gain from part load has two conditions: the carrier delivers on the
day it promises, and its tariff stays as it is today.

- **Correcting the rule without a facility** (A2) takes the bill from 55.7 to 39.0 (−30.0%). This is the headline; it was chosen in
  2023.
- **All eight networks with a second facility** have a larger bill than A2 (+5.0 … +23.4), on all ten paths. Under the data set's
  day rule (one day up to 300 km in a straight line) Izmir gains no days at all: its facility is at 314 km, Ankara's at 281. Adana
  gains the most, 0.42 days on average.
- **With sales counted**, the six networks of Ankara and Adana are a **tie** with A2 in the measurement that was written down in
  advance: the gap changes direction from path to path. In the two readings added after the result was seen (the year 2023 of the same
  run; "same goods", which holds the continuous orders fixed) all six are dearer. These two may show the return of speed in a
  cross-dock as smaller than it is; for the DCs the direction of the bias is not known. They do not replace the verdict written down in
  advance. In none of the three is any network cheaper than A2.
- **If the goods always reach the 23 stores that move to part load a day late**, what is left of the gain of 16.7 is, in the same
  order, 7.55, 13.89 and 15.13. In the first, nothing is left on three of the ten paths.

A tie means that the measurement could not tell the two apart (under 2% of A2's cost, or not the same direction on every path). It
does not mean equal, and it does not mean "no effect".

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"); the Turkish one took about four and a
half hours for the headline and three for "same goods". Instead:

1. **The Turkish full run's outputs are put in English.** `turkish_run.py` reads the Turkish case's `cikti/` and writes it again with
   English keys, arm names, cities and store ids (glossary `library.tsv`, kinds `nd_key` and `nd_value`); no number is touched, and a
   name with no English stops it.
2. **`report.py` and `scenarios.py` read that run as they would read their own**, conservation checks included. The English report
   has the numbers of the Turkish `rapor.txt` line by line (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, map, cards,
   and numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run/run.json`.
2. **The articles** (`site/src/content/article/warehousing/network-design/`), in order: `a-dc-in-ankara`, `what-a-network-costs`,
   `todays-network-first` (A1, A2, the two conditions), `where-should-a-second-facility-go` (A3–A6, the weak rival),
   `what-does-a-day-cost` (sales, the three measurements, the order).
3. **The code**, in the order of the data flow (`network_design/`):
   1. `constants.py`: windows, grids, thresholds. `engine.py`: the one door to the Turkish layer. `inputs.py`.
   2. `transport.py`: the rules that choose between lorry and part load. `assignment.py`: which facility serves a store.
   3. `arms.py`: the ladder and the controls. `measure.py`: a network measured on one path. `choice.py`: every choice and the tie.
   4. `sales_engine.py`: the one door to the sales simulation. `sales.py`, `sales_job.py`, `same_goods.py`: its runs.
   5. `mondays.py`: the Mondays with the route methods. `details.py`, `aggregate.py`, `story.py`.
   6. `jobs.py`, `infrastructure.py`, `runner.py`, `same_goods_runner.py`.
4. **Scripts:** `report.py`, `day_line.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## What the arms see

The transport rule and the assignment see what is known that morning: the load, the distance, the planned time, the tariffs. They see
neither the traffic, nor the record of what happened, nor sales. `tests/test_leakage.py` locks their imports and the forbidden names.
The limit, the assignment, the late stores and the headline network are chosen in 2023 only.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator and the
glossary from `data/`. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install pulp==3.3.2
    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\warehouse-picking
    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\route-optimisation
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish case too (LUMODA_TR_ND_CASE, LUMODA_TR_RO_CASE); about ten minutes

The parity tests run both editions in one process and compare with no tolerance after putting the Turkish names in English: every table
of a toy network; all five blocks of the runner, the story and the same-goods runs, file by file; the report line by line; the sales
simulation of a small world with other delivery days, an unannounced delay and replayed orders; and the Turkish full run's report. The
Turkish case's own unit tests are not ported, apart from the rules of choice: equality with the code they test is what is shown here.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run/run.json
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full run of its own, about seven and a half hours:

    ..\..\.venv\Scripts\python -m network_design.runner calibrate headline mondays sensitivity collect
    ..\..\.venv\Scripts\python -m network_design.story
    ..\..\.venv\Scripts\python -m network_design.same_goods_runner
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py output\demo-site.json

The order of the blocks binds. A sales run takes close to three minutes and 7 GB; the number of workers follows the free memory. Do not
start a second runner at the same time. A run that was stopped goes on from where it was.

## Names

| English | Turkish |
|---|---|
| package `network_design` | `ag_opt` |
| `constants`, `inputs`, `transport`, `assignment`, `arms`, `measure`, `choice` | `sabitler`, `girdi`, `tasima`, `atama`, `kollar`, `olcu`, `secim` |
| `sales`, `sales_job`, `same_goods`, `mondays`, `details`, `aggregate`, `story` | `satis`, `satis_isi`, `ayni_mal`, `pazartesi`, `ayrinti`, `topla`, `hikaye` |
| `jobs`, `infrastructure`, `runner`, `same_goods_runner` | `isler`, `altyapi`, `kosucu`, `ayni_mal_kosucu` |
| `engine` (new), `sales_engine` (new, holds `gecikme`'s copy of the loop) | —, `gecikme` |
| arms `A0`–`A6`, `_fast`, `_cheap` | `A0`–`A6`, `_hiz`, `_maliyet` |

The names of the run's files are in `glossary/library.tsv`, kinds `nd_*`. The code says "truck" for a vehicle Lumoda sends (the
engine's word); the articles and the demo say "lorry", as in the rest of the site.

## Assumptions and limits

- **Both tariffs are the data set's assumption.** Take the method, not the ratio. When part load arrives, what it damages and what it
  loses are not in the data.
- **The simulation counts the stock of two DCs as one pool.** The sales effect of a DC is an upper bound in the two measurements in
  which the engine places the orders.
- **Whether a cross-dock gains days hangs on the 300 km line.** The report's section WHAT DOES A DAY COST has "The day line". If Izmir
  counted as one day, its sales would have to be measured; they were not.
- **Lumoda allocates once a week to a target of four weeks.** In a chain with less stock a day may be worth more.
- **A lorry that does not work costs nothing here.** If 63.1% of the cost that comes off cannot be cut, the gain is gone.
- The rest is in the report's section LIMITS.
