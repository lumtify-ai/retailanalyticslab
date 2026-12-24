# Warehouse picking

Picking Lumoda's store orders and online orders in fewer picker hours, with no more of them late than today (stage
"Warehousing and logistics", series Warehouse picking, 6 articles). The case stands on the logistics layer
(`data/output/en/logistics/`, relabelled from the generator's `perakende_veri.lojistik`). Three optional inputs were
added to the layer's picking engine for this case (below); without them the engine behaves as before. The six arms are
a ladder; every step adds one decision to the one before:

| arm | the decision it adds | the setting chosen |
|---|---|---|
| `K0` Lumoda | order by order (the baseline) | |
| `K1` Sequence | the same tours, the shortest walk within each tour | |
| `K2` Batching | online orders in batches of N, in the sequence they arrive | N = 3 |
| `K3` Proximity | among the orders waiting in a wave, the batches that shorten the time most (savings method) | 15-minute wave |
| `K4` Cutoff | wave calendar and queue priority set by the carrier's cutoff | 60-minute wave; an order released in the last 60 minutes before the cutoff does not wait; 120-minute wave after the cutoff; nothing deferred to the next day |
| `K5` Combined | a local search on K4's batches (move an order, swap two) | K4's setting, at most 10 rounds |

Store orders are not batched in any arm; from K1 on only the sequence within their tours changes. A tour has at most 20
online orders. In K4 and K5 a picker who comes free takes, of the jobs that are ready, the one with the earliest latest
start (cutoff − planned time).

Ported from the Turkish edition's `vakalar/depo-toplama` (package `toplama_opt`, series "Depo Toplama"). Design and
rulings: the Turkish edition's `docs/superpowers/specs/2026-12-22-depo-toplama-design.md` (`docs/` is a separate
repository).

## Measure and condition

- **Hours:** `picker_hours`, the time of all tours. On a tour with more than one order, 10 sec of sorting time are
  added per line.
- **Condition:** an arm passes if on each of the five paths neither its late store orders nor its late online orders
  exceed Lumoda's on the same path. More of one is not made up by less of the other.
- **Headline:** of the arms that pass, the one with the fewest hours. The gap is matched path by path, then the median
  is taken.
- **Window:** orders are cut by picking day (an online order released after the last shift is the next day's work).
  Every day is measured. Settings are chosen in 2023 only, on path 0 only (the published world); the headline is
  2024–2025 (729 days), five paths, settings unchanged.
- **Choosing a setting:** of the settings with both late counts at most 80% of Lumoda's, the one with the lowest cost
  (cost: hours, with the hours of tours started after the last shift counted 1.5 times). If there is none, the one whose
  larger ratio is smallest. None of K2–K5 kept the 80% margin. The hours in the cost are those of tours that *start*
  after the last shift has ended; a tour that starts before the end and runs over is not in them (below, "Work after the
  last shift").
- **Waiting and congestion:** the engine does not count waiting as hours; delaying tours can lower the congestion, and
  with it the hours, without any less work. So the report splits the gap into work and congestion and prints the idle
  hours separately.

The arms do not see the hidden truth (`ArmInput`). The arms that batch build a tour only from orders released by then.
The plans do not depend on the path; the generator's `perakende_veri.lojistik.olc` measures them on five paths.

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"; the Turkish run takes
about three hours). Instead:

1. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\depo-toplama\cikti\rapor.txt`. `number_check.py` checks the English articles
   against it; `tests/test_articles.py` also checks that each article has exactly the numbers of its Turkish twin.
   `--english` checks against this repo's own `output/report.txt`.
2. **The demo is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/depo-toplama.json` and writes `site/src/data/scenarios/warehouse-picking.json`; names go
   through `glossary/library.tsv`, numbers are untouched. `scenarios.py` writes the same file from an English run.
3. **The code is shown equal to the Turkish code** on a toy warehouse (below, "Parity").

The tables below are the Turkish report's, in English format.

## Measured result

Headline period, path median:

| arm | picker hours | gap | late store | late online | paths on which the condition holds |
|---|---:|---:|---:|---:|---:|
| K0 Lumoda | 136,365 | | 561 | 19,443 | |
| K1 Sequence | 135,078 | −0.94% | 538 | 17,873 | 5/5 |
| K2 Batching | 116,186 | −14.80% | 410 | 14,024 | 5/5 |
| K3 Proximity | 79,012 | −42.06% | 152 | 43,899 | 0/5 |
| K4 Cutoff | 79,469 | −41.72% | 148 | 14,790 | 5/5 |
| **K5 Combined (headline)** | **78,742** | **−42.26%** | **142** | **14,189** | **5/5** |

- K5 takes 57,623 hours fewer than Lumoda (79.0 hours a day). 76.9% of the gap is less work, the rest less congestion.
- The years are not alike: taken alone, K5 keeps the condition on 1/5 paths in 2024 and on 5/5 in 2025.
- Sensitivity to sorting time (same plans): K5's condition holds on 3/5 paths at 15 sec and on 0/5 at 20 sec; the gap in
  hours vanishes at 45.5 sec per line.
- With at most 10 orders on a tour K5's condition holds on 3/5 paths, with 5 orders on 0/5.
- Distance to the exact solution (200 small pools, planned time): K3 2.95% on average, 15.92% at worst; K5 0.82% on
  average, 10.69% at worst.

## Where the saving comes from

The decomposition arm (`full_cart`, `arrival.py`) has K5's setting, waves, calendar and queue priority; only, within a wave
the orders are dealt to carts of at most 20 in the sequence they arrived, without looking at proximity. **Its setting was
not chosen and it is not the headline; it shows where the saving comes from.** Headline period, path median:

| plan | hours | gap | late store | late online | paths kept | paths kept in 2024 |
|---|---:|---:|---:|---:|---:|---:|
| Lumoda | 136,365 | | 561 | 19,443 | | |
| full cart (arrival sequence) | 87,503 | −35.83% | 204 | 17,278 | 5/5 | 0/5 |
| full cart, plain cutoff | 85,765 | −37.11% | 248 | 2,781 | 5/5 | 5/5 |
| K5 Combined | 78,742 | −42.26% | 142 | 14,189 | 5/5 | 1/5 |

| step | hours | share of the saving | work | congestion |
|---|---:|---:|---:|---:|
| full cart and cutoff schedule (full cart − Lumoda) | −48,862 | 84.8% | −37,465 | −11,397 |
| proximity and local search (K5 − full cart) | −8,761 | 15.2% | −6,767 | −1,995 |

"Full cart, plain cutoff" is the combination the sixth article recommends (`combination.py`): the full cart's tours, with the
job of the earliest cutoff first in the queue. Its setting was not chosen either; it was measured after the headline had been
seen and is not the headline. It also keeps the condition on 5/5 paths in 2025.

The calibration tables of 2023 say the same: batches of 20 in the sequence of arrival take 36,656 hours, the 15-minute
proximity wave 35,557 (−3.0%). A warehouse that already batches its orders will not save this much.

## Work after the last shift

Three measures, three names; they do not move together.

- **Hours of tours started after the last shift:** tours that start at or after the end of the last shift (22:00). The last
  evening wave of K4 and K5 closes at 21:59; its tours start at that moment, run on past 22:00 and do not show here.
- **Hours worked after the last shift:** the part of all tours that falls after 22:00.
- **Hours past the picker's own shift:** the part that falls after the end of that picker's shift.

Headline period, path median:

| plan | started after | worked after | 2024 | 2025 | past own shift | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lumoda | 5,698 | 5,891 | 1,761 | 4,129 | 12,198 | 3,912 | 8,279 |
| K4 Cutoff | 4,224 | 7,688 | 3,635 | 4,053 | 9,596 | 4,255 | 5,341 |
| K5 Combined | 4,060 | 7,562 | 3,574 | 3,988 | 9,462 | 4,175 | 5,288 |
| K5, plain cutoff | 5,194 | 7,617 | 3,596 | 4,021 | 10,251 | 4,451 | 5,820 |
| full cart (arrival sequence) | 6,049 | 9,434 | 4,493 | 4,941 | 11,565 | 5,194 | 6,371 |
| full cart, plain cutoff | 6,430 | 9,490 | 4,526 | 4,964 | 12,640 | 5,571 | 7,058 |

The hours worked after the last shift do not fall by themselves, they rise; in K5 97.3% of them are the last wave's tours. The
hours past the picker's own shift fall in K5 over the two years together and rise a little in 2024; with the full cart and
plain cutoff they rise over the two years as well.

The settings and the rule added later were chosen with a cost that counts the first measure 1.5 times. The two other
measures give the same choices (2023, path 0; the report's WORK AFTER THE LAST SHIFT).

## The rule added later

After the headline had been seen, it turned out that on busy Mondays K5 leaves the online orders waiting from the night behind
the store work. With the same tours, three rules for the next job of a picker who comes free were compared. **This section
is not the headline and does not change it.**

- **today's:** earliest (cutoff − planned time) first (K5 itself).
- **overnight pool first:** the online orders waiting when the first shift opens go before every other job, the rest as
  today.
- **plain cutoff:** earliest cutoff first (online 16:00, store 18:00).

The rule was chosen in 2023, on path 0, by the rule for settings above:

| rule | hours | started after | cost | late store | late online |
|---|---:|---:|---:|---:|---:|
| Lumoda | 60,754 | 1,798.7 | | 166 | 5,886 |
| today's | 35,539 | 1,645.1 | 36,362 | 32 | 4,971 |
| overnight pool first | 35,436 | 1,637.2 | 36,254 | 43 | 2,137 |
| **plain cutoff (chosen)** | 34,537 | 2,128.7 | 35,601 | 68 | 1,138 |

Measured on the two years of the headline period (path median):

| rule | hours | gap | started after | late store | late online | late online 2024 | late online 2025 | paths kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lumoda | 136,365 | | 5,698 | 561 | 19,443 | 4,368 | 15,075 | |
| today's | 78,742 | −42.26% | 4,060 | 142 | 14,189 | 4,581 | 9,674 | 5/5 |
| overnight pool first | 78,746 | −42.25% | 4,050 | 127 | 4,937 | 1,697 | 3,085 | 5/5 |
| plain cutoff | 76,820 | −43.67% | 5,194 | 213 | 2,644 | 1,210 | 1,441 | 5/5 |

The overnight pool rule was not chosen in 2023, but it had been measured once on the two headline years before the choice; that
is why its row is here. The plain cutoff lowers late online orders and raises late store orders and the hours of tours started
after the last shift.

## Reading order

1. **The report** (`report.py`; here the Turkish `cikti/rapor.txt`): the series' one source of truth. Sections:
   DISCOVERY, LUMODA, PARTS OF THE DURATION, PARAMETERS, CALIBRATION, MAIN TABLE, PATHS, HEADLINE, YEARS, LATE ORDERS,
   K1–K5, SENSITIVITY, HOW FULL THE CART IS, LIMIT, OPTIMALITY GAP, SCENE, DEMO, THREE YEARS, ADDED LATER, WHERE THE SAVING
   COMES FROM, WORK AFTER THE LAST SHIFT, LIMITS, CONSERVATION.
2. **The articles** (`site/src/content/article/warehousing/warehouse-picking/`), in order: `denizs-morning`,
   `how-long-a-tour-takes`, `sequence-and-batching` (K1, K2), `nearby-slots` (K3), `the-cutoff-time` (K4 and the queue
   priority), `how-many-orders-to-wait-for` (K5, the result, sorting time, hours and money).
3. **The code**, in the order of the data flow (`warehouse_picking/`):
   1. `constants.py`, `setting.py`: scope, assumptions, grids and an arm's setting.
   2. `inputs.py`: the picking day and `ArmInput`; the arms' one door to the data.
   3. `plan.py`: Lumoda's tours, and the plan table from a line order.
   4. `walking.py`: the shortest picking tour (Ratliff–Rosenthal), for all tours together.
   5. `sequence.py` (K1), `batching.py` (K2 and the step that turns batches into a plan), `proximity.py` (K3: wave
      calendar, pools, savings method), `cutoff.py` (K4), `local_search.py` (K5); `arms.py` holds K0 and registers them.
   6. `exact.py`: the exact solution of pools of at most 10 orders (PuLP/CBC).
   7. `engine.py`: the one door to the measurement engine (below).
   8. `measure.py`: reading a window, measuring, the additive breakdown, the late condition and the headline arm;
      `chunk.py`: planning and measuring in half-month chunks, equal to the whole window.
   9. `calibration.py`: the rule for choosing a setting. `runner.py`: the blocks, the process pool, the cache.
   10. `story.py`: the story's scene, the demo and the days of the late orders.
   11. `priority.py`, `added_later.py`: the three priority rules. `arrival.py`, `decomposition.py`: the decomposition arm
       and the hours worked after the shift. `combination.py`: the full cart's tours with the plain cutoff.
4. **Scripts:** `report.py`, `number_check.py`, `scenarios.py`, `site_demo.py`.

The arm modules (`constants.ARM_MODULES`) do not see the hidden truth or the measurement; `tests/test_leakage.py` locks
their imports and the forbidden names. They import only the rule constants from `engine`.

## The engine adapter

The measurement engine is the Turkish generator's (pinned with `data/` at 86699f3), and it speaks Turkish. **All contact with
`perakende_veri` is in `warehouse_picking/engine.py`**: the arms read the English layer (`LUMODA_LOGISTICS` overrides
`data/output/en/logistics/`), the layer's version and seed come from the Turkish build's `meta.json`
(`LUMODA_TR_LOGISTICS`, default `..\perakendeanalitigi\veri\cikti\v4_lojistik` next to this repo). Tables and plans go to the
engine with their Turkish names, values and ids, and its measurement comes back in English; a name without a twin is a
`KeyError`. No number changes.

Three optional inputs were added to the engine (`perakende_veri.lojistik.toplama`) for this case:

| input (engine's name) | where | what it does |
|---|---|---|
| sorting time (`ayirma_sn`) | the picking settings, one row | sorting time per line on a tour with more than one order; an input of the measurement, not of the plan |
| release moment (`serbest_dk`) | plan column | the tour cannot start before this minute; keeps a batch from being picked before its wave closes |
| priority (`oncelik`) | plan column | a picker who comes free takes the ready job with the smallest value (K4, K5) |

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library (`cases/shared`), the
pinned generator and the glossary from `data/`. Then:

    ..\..\.venv\Scripts\python -m pip install pulp==3.3.2
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q             # seconds
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish case too (LUMODA_TR_WP_CASE)

The parity tests run both editions in one process on the same toy warehouse and the same pinned engine, and compare after
translating names through the glossary, with no tolerance: the toy tables; the plan of every arm with every setting of its
grid; the measurements on two paths; every JSON file of the whole runner; both reports line by line, on the toy run and on
invented runs; and the demo file. The Turkish case's own unit tests are not ported: equality with the code they test is what
is shown here.

## Running (optional)

    ..\..\.venv\Scripts\python -m warehouse_picking.runner calibrate headline sensitivity limit threeyear exact added_later decomposition measure
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py
    ..\..\.venv\Scripts\python number_check.py --english

The order binds: `calibrate` (2023, path 0) writes the settings the later blocks read; `measure` collects the results and writes
`output/run.json` and `output/demo.json`, the only files `report.py` reads. `--workers` sets the number of processes (default 6;
the Turkish run needed 6–7 GB of free memory), `--folder` the output folder. A run that was stopped goes on from where it was.
The cache keys carry the digests of the code and the layer; `report.py` prints nothing and exits 1 if one of them is old.

## English differences

- **Order of ids** (`inputs.id_rank`). Orders released at the same minute are queued by id. Turkish ids put stores first (`M-`
  before `O-`), the English prefixes sort the other way round; the arms rank store orders first, so the queues are the
  engine's.
- **The engine adapter** (above).
- **`Setting.identity`** hashes English field names; it names cache files and is not a number of the report.

## Names

| English | Turkish |
|---|---|
| package `warehouse_picking` | `toplama_opt` |
| `constants`, `setting`, `inputs`, `plan`, `walking`, `arms` | `sabitler`, `ayar`, `girdi`, `plan`, `yurume`, `kollar` |
| `sequence` (K1), `batching` (K2), `proximity` (K3), `cutoff` (K4), `local_search` (K5), `exact` | `sira`, `gruplama`, `yakinlik`, `kesim`, `yerel`, `tam` |
| `engine` (new), `measure`, `chunk`, `calibration`, `runner`, `story` | —, `olcu`, `parca`, `kalibrasyon`, `kosucu`, `hikaye` |
| `priority`, `added_later`, `arrival`, `decomposition`, `combination` | `oncelik`, `sonradan`, `gelis`, `ayristir`, `birlesim` |
| `report.py`, `scenarios.py`, `number_check.py`, `site_demo.py` (new) | `rapor.py`, `senaryolar.py`, `sayi_denetimi.py`, — |

Terms: pick tour (`toplama turu`), batch (`grup`), wave (`dalga`), cutoff time (`kesim saati`), slot (`göz`), sorting time
(`ayırma süresi`), path (`yol`; "world" in the articles). Every name of the case is in `glossary/library.tsv`, kinds `wp_*`; the
terms are in `terms.tsv`.

## Assumptions and limits

- **Sorting time** (10 sec per line on a tour with more than one order) is this case's assumption, not a measurement; the
  sensitivity covers 0–60 sec but does not rebuild the plans.
- **At most 20 online orders on a tour** is an assumption; the report measures smaller limits too.
- **Walking speed, 1 m/sec,** is the engine's and the planner's; the search and picking times are the layer's.
- **The planned time** counts 35 sec per line besides walking (the rounded mean of 2023's actual tours). It is only the queue
  priority's estimate and does not enter the measured hours.
- **Overtime:** in choosing a setting the hours of tours started after the last shift count 1.5 times; the headline is plain
  hours.
- **Shifts and roster are fixed.** The hours saved were not taken off the roster; they are not money by themselves.
- Only picking is measured: packing, dispatch, returns, slotting and lorry departures are out of scope.
- The tours of the store orders are Lumoda's.
- **Congestion is not per aisle.** The engine works it out from the number of people on a tour in the whole warehouse; carts
  gathered in the same aisle do not slow each other down any further.
- **K4's chosen 60-minute wave and 60-minute cutoff margin** are the largest values of the grid; longer ones were not tried.
- The values of the settings were chosen in 2023 only, on path 0; at design time four weeks of 2024 were looked at, and the first
  priority rule (cutoff − planned time) was written looking at two of them.
- The distance to the exact solution is for pools of 6–10 orders, at most 4 orders on a tour, with the planned time; it is not the
  distance of tours of 20.
