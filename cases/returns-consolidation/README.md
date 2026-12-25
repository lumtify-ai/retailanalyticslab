# Returns consolidation

Which carton should a returned product go into, and how should the carton get to the shelves, so that the same returns get
back to their places in fewer hours (stage "Warehousing and logistics", series Returns consolidation, 5 articles)? Lumoda
fills cartons with returns in the order they arrive and takes every full carton to reserve; later each carton is distributed
to the shelves on its own. The case stands on the logistics layer (`data/output/en/logistics/`); another slotting comes from
the sister case (`warehouse_slotting`, `cases/warehouse-slotting`). Neither is changed.

The arms are a ladder:

| arm | what goes into a carton | how the carton gets to the shelf | extra time |
|---|---|---|---|
| `R0` Lumoda | arrival order, one open carton, closed at the end of the day | one at a time to reserve, then one at a time to the shelves | |
| `R1` Cart | R0's cartons | on a cart to reserve, from there on a cart to the shelves, carton by carton | |
| `R2` Straight to shelf | arrival order, closed when the delivery ends | on a cart from the desk, carton by carton | |
| `R3` Search at the shelf | R2's cartons | all the cartons on the cart open, a single walk | searching at the shelf |
| `R4` Sort at the desk | by the zone of the product's slot, K open cartons | as R2 | sorting at the desk |

Thirteen arms are for comparison only and cannot be the headline:

| control | what it separates |
|---|---|
| `R2_day`, `R4_day` | closing a carton at the end of the day, not of the delivery |
| `R2_no_cart`, `R4_no_cart` | going straight to the shelf and sorting without a cart |
| `R0_large` … `R4_large` | the ladder with the Large carton (96 dm³; Medium is 60 dm³) |
| `R0_extra_large` | Lumoda's rule with the Extra Large carton (160 dm³) |
| `both` | sorting at the desk and searching at the shelf |
| `density` | zone borders by the returns of the 28 days before, not by equal numbers of aisles |
| `in_order` | the whole delivery laid out in slot order; its time is not known, so its hours are not in a total |

Ported from the Turkish edition's `vakalar/iade-kolileme` (package `iade_opt`, series "İade Kolileme").

## Measure and tie

- **Total hours** = checking and putting into the carton + closing + walking + sorting at the desk + searching at the shelf.
  Checking, closing (45 seconds per carton) and the limits of a carton are the engine's; the walk of a cart is worked out by
  the case with the engine's distance. With one carton on the cart the two walks are equal on every carton.
- **The two extra times are assumptions, not measurements:** 10 seconds per product, over doing the same with a single open
  carton. Sorting stops paying (against R2) at 12.3 extra seconds, searching at 11.7; so close to the assumption that "sort
  your returns" cannot be a general recommendation.
- **Tie:** there is no winner if the best two of R2, R3 and R4 are less than 2% of the total apart, or if a sensitivity
  changes their order.
- **Two baselines:** the gap to R0 is for a warehouse that carries its cartons one at a time; one that already fills its cart
  reads the gap to R1.
- **Windows:** calibration 13 February–31 December 2023 (path 0 only), headline 1 January 2024–29 December 2025 (729 days).
  The number of zones (K = 12) and the headline arm were chosen in the calibration window.
- **The five paths say nothing about the saving.** They change only the speed of the checking, which is the same in every arm:
  the hours saved are the same on all five, only the percentage moves. The evidence of steadiness is in the 104 full weeks.

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"). Instead:

1. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\iade-kolileme\cikti\rapor.txt`. `number_check.py` checks the English articles
   against it; `tests/test_articles.py` also checks that each article has exactly the numbers of its Turkish twin.
2. **The demo is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/iade-kolileme.json` and writes `site/src/data/scenarios/returns-consolidation.json`; numbers are
   untouched, and a Turkish sentence it does not know stops it. `scenarios.py` holds the English texts and builds the same
   file from an English run.
3. **The code is shown equal to the Turkish code** on a toy warehouse (below, "Tests and parity").

The table below is the Turkish report's, in English format.

## Measured result

Headline window; hours of the published path (path 0), percentages the median of the five paths. Ten extra seconds each for
sorting and searching; longer finding in a large carton is **not** counted.

| arm | closing | walking | extra time | total (path 0) | against R0 | against R1 |
|---|---:|---:|---:|---:|---:|---:|
| R0 Lumoda | 868 | 9,533 | | 25,587 | | |
| R1 Cart | 868 | 5,929 | | 21,983 | −14.8% | |
| R2 Straight to shelf | 877 | 5,696 | | 21,758 | −15.8% | −1.1% |
| R3 Search at the shelf | 877 | 1,406 | 3,680 | 21,148 | −18.3% | −4.0% |
| **R4 Sort at the desk (headline, tie with R3)** | **1,012** | **1,027** | **3,688** | **20,912** | **−19.2%** | **−5.2%** |
| R1 Large carton (control) | 537 | 4,582 | | 20,306 | −21.7% | −8.1% |
| R2 Large carton (control) | 546 | 4,339 | | 20,071 | −22.7% | −9.2% |
| R4 Large carton (control) | 690 | 891 | 3,688 | 20,455 | −21.1% | −7.4% |

Checking and putting into the carton is 15,186 hours in every arm, 59.3% of Lumoda's total.

- **What the articles suggest was not a candidate.** R2 with the Large carton was a control: it was not on the list written
  before the measurement and was not added after the result was seen. It takes fewer hours than all five arms, on one
  condition: its lead over R2 ends if finding a product in the large carton takes 4.6 seconds longer, over R4 at 2.3.
- **The order.** Filling the cart −3,605, a larger carton −1,677, skipping reserve −234 hours. Sorting at the desk last, at ten
  extra seconds, +384: it saves there only under 9.0 seconds.
- **Cart first is not a law.** Without a cart, sorting (`R4_no_cart`) beats R1 if its extra time is under 6.5 seconds.

## Reading order

1. **The report** (`report.py`; here the Turkish `cikti/rapor.txt`): the series' one source of truth.
2. **The articles** (`site/src/content/article/warehousing/returns-consolidation/`), in order: `full-carton-empty-cart`,
   `a-returns-way-back`, `filling-the-cart` (R1, R2, carton size), `at-the-desk-or-at-the-shelf` (R3, R4, the limits of the
   extra time), `cart-first-then-carton` (the order, your own measurement, the limits).
3. **The code**, in the order of the data flow (`returns_consolidation/`):
   1. `constants.py`: windows, the grid of K, the assumed times. `inputs.py`: returns with the slot and the size of the day.
   2. `filling.py`: Lumoda's filling rule per open carton. `zoning.py`: the zones of sorting at the desk.
   3. `walking.py`: distance, aisle order, the tour of a cart. `arms.py`: the carton plan and the trips of the eighteen arms.
   4. `measure.py`: the measure, break-evens, the grid of the two extra times.
   5. `selection.py`: the choice of K and of the headline arm, sensitivities, the tie rule.
   6. `slotting_s2.py`: the season start slotting of Warehouse Slotting (S2), built with that case's functions.
   7. `jobs.py`, `story.py`, `runner.py`; `engine.py`: the constants and the one door to the Turkish layer.
4. **Scripts:** `report.py`, `number_check.py`, `scenarios.py`, `site_demo.py`.

## What the arms see

- The carton of a return depends only on the returns that came before it. `density` draws its borders from the 28 days before
  only. **The one exception is `in_order`,** which sees the whole delivery on the desk.
- The arms see neither the hidden truth, nor the record of processed returns, nor the measurement. `tests/test_leakage.py`
  locks their imports and the forbidden names.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator
and the glossary from `data/`. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\warehouse-picking
    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\warehouse-slotting
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish cases too (LUMODA_TR_RC_CASE and the sister cases')

The parity tests run both editions in one process on the same toy warehouse and the same pinned engine, and compare after
translating names through the glossary, with no tolerance: the carton plan, the trips and the measure of every arm and K; every
JSON file of the runner; the report; and the demo file. The Turkish case's own unit tests are not ported: equality with the
code they test is what is shown here.

## Running (optional)

    ..\..\.venv\Scripts\python -m returns_consolidation.runner calibrate headline slotting measure
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py output\demo-site.json
    ..\..\.venv\Scripts\python number_check.py --english

The order of the blocks binds. The Turkish run took about 9 minutes with 4 workers, its largest worker 2.7 GB. A run that was
stopped goes on from where it was; the cache keys carry the digests of the code and the layer.

## Names

| English | Turkish |
|---|---|
| package `returns_consolidation` | `iade_opt` |
| `constants`, `inputs`, `filling`, `zoning`, `walking`, `arms` | `sabitler`, `girdi`, `doldur`, `bolge`, `yuruyus`, `kollar` |
| `measure`, `selection`, `slotting_s2`, `jobs`, `story`, `runner`, `engine` (new) | `olcu`, `secim`, `yerlesim_y2`, `isler`, `hikaye`, `kosucu`, — |
| arms `R0`–`R4`, `_day`, `_no_cart`, `_large`, `_extra_large` | `I0`–`I4`, `_gun`, `_arabasiz`, `_buyuk`, `_cok_buyuk` |
| `both`, `density`, `in_order` | `ikisi`, `yogunluk`, `sirali` |

Every name of the case is in `glossary/library.tsv`, kinds `rc_*`.

## Assumptions and limits

- **Carrying the cartons one at a time is the engine's rule.** A real warehouse that takes two or three at once is between the
  two baselines.
- **The order depends on this warehouse.** Lumoda's stock stands in 12 aisles on most days and an unsorted Medium carton visits
  8.4 of them on average. With many more aisles the large carton may count for less and the limit for sorting may be higher;
  not measured.
- **Longer finding in a large carton and tiredness from a heavy one are not in the hours.** The report gives only the limit of
  the first. The median Large carton weighs 11.8 kg, the Medium 7.3.
- **`R0_extra_large` takes the fewest hours measured (19,826) and is not suggested:** its median carton weighs 19.9 kg. That
  one person should not work with it between the shelves is our decision, not a measurement.
- **Finding the slot and placing the product are not counted** in any arm; R0 and R1 are counted slightly short, because the
  walk to the carton in reserve and back is not in the engine.
- **The best K depends on how sorting time grows with open cartons.** With 3 seconds + 0.5 per carton the calibration would
  choose K = 4.
- **Not measured:** goods going back on sale sooner, queues, shifts, meeting pickers in the aisle. Hours saved are not money by
  themselves.
