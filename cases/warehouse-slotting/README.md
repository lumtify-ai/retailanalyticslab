# Warehouse slotting

Which product should stand in which slot so that the same orders are picked in fewer hours, with no more of them late than
today (stage "Warehousing and logistics", series Warehouse slotting, 6 articles)? Lumoda lays its products out at the start of
every season by category and product code and does not look at demand. The case stands on the logistics layer
(`data/output/en/logistics/`); the plans that pick the orders are the sister case's (`warehouse_picking`,
`cases/warehouse-picking`). Neither is changed.

Every slotting is measured with two picking methods: **O** one by one (Lumoda's rule today) and **F** full cart (carts of at
most 20 orders in the sequence they arrive, earliest cutoff first; the arrangement the sister case recommends). The arms are a
ladder:

| arm | the slotting | when it changes |
|---|---|---|
| `S0` Lumoda | category, then product code (the published `slotting`) | season start, all products |
| `S1` Near | the product with most expected lines in the slot nearest dispatch | season start, all |
| `S2` Near and low | the product with most expected lines in the slot of lowest cost (walking + search) | season start, all |
| `S3` Worth moving | S2's cost; a product that stays on the list moves only if its gain is larger than its move | season start |
| `S4` In-season moves | S3, and the same rule once a week during the season | season start and in season |
| `S5` Together | S4, and products wanted on the same tour close to each other on the same level | as S4 |

Three arms are for comparison only and cannot be the headline: `no_moves` (products stay where they are, new ones go to empty
slots in Lumoda's sequence), `level_only` (a product stays in its bay, the wanted ones go down), `foresight` (S2 knowing the
period's real lines).

Ported from the Turkish edition's `vakalar/depo-yerlesimi` (package `yerlesim_opt`, series "Depo Yerleşimi").

## Measure and condition

- **Total hours** = picker hours (measured by the layer's engine) + moving hours (`moving.py`). A move takes 2 minutes plus the
  walk between the two slots; every closed loop among occupied slots (such as two products swapping) takes 2 minutes more.
- **The price of changing over is in it.** Every arm starts from Lumoda's slotting and pays for the moves of its first night.
- **Gap:** against S0 with the same picking method, path by path; then the median of the five paths.
- **Condition:** an arm passes if on each of the five paths neither its late store orders nor its late online orders exceed
  S0's. More of one is not made up by less of the other.
- **Headline:** of S1–S5, the arm that passes with the fewest total hours, separately for the two methods.
- **Windows:** history (2 January–20 August 2023) is only read; settings are chosen in the calibration window (21 August–31
  December 2023, path 0); the headline is 1 January 2024–29 December 2025 (729 days, five paths), settings unchanged.
- **Settings chosen:** rate window W = 2 weeks (all arms); alpha, the weight of walking in the cost, 0.5 for O and 0.2 for F;
  in-season moves once a week with a horizon of 28 days (both methods).

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"). Instead:

1. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\depo-yerlesimi\cikti\rapor.txt`. `number_check.py` checks the English articles
   against it; `tests/test_articles.py` also checks that each article has exactly the numbers of its Turkish twin.
2. **The demo is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/depo-yerlesimi.json` and writes `site/src/data/scenarios/warehouse-slotting.json`; numbers are
   untouched, and a Turkish sentence it does not know stops it. `scenarios.py` holds the English texts and builds the same
   file from an English run.
3. **The code is shown equal to the Turkish code** on a toy warehouse (below, "Tests and parity").

The tables below are the Turkish report's, in English format.

## Measured result

Headline window, path median. The two tables are read separately; the two methods are two states of a warehouse, and their
savings are not added.

**O, one by one**

| arm | picking | moving | total | gap | late store | late online | paths on which the condition holds |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 Lumoda | 136,365 | 200.0 | 136,565 | | 561 | 19,443 | |
| S1 Near | 97,210 | 316.1 | 97,526 | −28.6% | 260 | 3,930 | 5/5 |
| S2 Near and low | 94,254 | 316.1 | 94,571 | −30.8% | 210 | 3,261 | 5/5 |
| S3 Worth moving | 94,409 | 239.3 | 94,649 | −30.7% | 213 | 3,282 | 5/5 |
| **S4 In-season moves (headline)** | **92,138** | **959.8** | **93,098** | **−31.9%** | **198** | **2,397** | **5/5** |
| S5 Together | 91,300 | 1,807.7 | 93,107 | −31.8% | 196 | 2,290 | 5/5 |
| no moves | 133,762 | 0.0 | 133,762 | −2.0% | 520 | 16,276 | 5/5 |
| level only | 132,021 | 272.9 | 132,294 | −3.1% | 455 | 15,589 | 5/5 |
| foresight | 91,935 | 316.2 | 92,251 | −32.5% | 203 | 2,599 | 5/5 |

**F, full cart**

| arm | picking | moving | total | gap | late store | late online | paths on which the condition holds |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 Lumoda | 85,765 | 200.0 | 85,965 | | 248 | 2,781 | |
| S1 Near | 79,722 | 316.1 | 80,038 | −6.9% | 197 | 1,146 | 5/5 |
| S2 Near and low | 74,011 | 318.6 | 74,330 | −13.5% | 120 | 1,223 | 5/5 |
| S3 Worth moving | 74,045 | 205.9 | 74,251 | −13.6% | 124 | 1,232 | 5/5 |
| **S4 In-season moves (headline)** | **73,323** | **616.9** | **73,940** | **−14.0%** | **121** | **1,174** | **5/5** |
| S5 Together | 72,655 | 1,800.8 | 74,455 | −13.4% | 119 | 1,153 | 5/5 |
| no moves | 86,404 | 0.0 | 86,404 | +0.5% | 237 | 2,715 | 1/5 |
| level only | 81,618 | 272.9 | 81,891 | −4.7% | 202 | 2,540 | 5/5 |
| foresight | 72,932 | 318.1 | 73,250 | −14.7% | 119 | 1,153 | 5/5 |

- **Distance or height?** One by one it is almost all distance: near (S1) saves 39,039 hours, looking at the level as well (S2)
  another 2,956. With a full cart it is half and half: 5,927 and 5,708 hours.
- **The last steps are small.** S3 is not a saving of its own over S2. One by one, S4 and S5 are level (9 hours, the sign
  changes with the path); with a full cart S5 is behind S4.
- **Recommendation:** S2 first, S4 once the records can be trusted. In-season moves stop paying once a move takes more than 6.8
  minutes (O) or 3.7 minutes (F).
- **Which first?** From Lumoda's state today (one by one), fixing only the picking gives −37.1%, only the slotting −31.9%, both
  −45.9%. The first two do not add up.

## Reading order

1. **The report** (`report.py`; here the Turkish `cikti/rapor.txt`): the series' one source of truth.
2. **The articles** (`site/src/content/article/warehousing/warehouse-slotting/`), in order: `the-t-shirt-on-the-top-shelf`,
   `what-a-slot-costs`, `best-sellers-to-the-door` (S1), `the-low-shelf` (S2, level only), `is-it-worth-moving` (S3, S4, no
   moves, foresight), `which-first` (S5, the recommendation, picking or slotting).
3. **The code**, in the order of the data flow (`warehouse_slotting/`):
   1. `constants.py`: windows, methods, the moving assumption, grids, the lists of the leakage lock.
   2. `slotting.py`: the slotting table (`product_id, valid_from, valid_to, location_id`) and its checks.
   3. `distance.py`: the walk from dispatch to a slot and between two slots.
   4. `moving.py`: moved products, closed loops and hours, from the difference of two slottings.
   5. `history.py`: the arms' one door to demand; `before(day)` gives only the days before the decision.
   6. `search.py`: search time per level, from the tour records of the history window.
   7. `expected.py`: the lines expected of a product, and the rate window W.
   8. `cost.py`: a slot's cost per line and the ranking from cheap to dear.
   9. `arms.py` (S0–S2, the comparison arms, the register), `worthwhile.py` (S3, S4), `together.py` (S5).
   10. `chunk.py`: writes a slotting onto half a month's lines, has `warehouse_picking` build the plan, measures it.
   11. `measure.py`, `calibration.py`, `side.py` (aisle shares, refills: not in the hours), `story.py`, `runner.py`.
   12. `engine.py`: the constants and the one door to the Turkish layer.
4. **Scripts:** `report.py`, `number_check.py`, `scenarios.py`, `site_demo.py`.

## What the arms see

- The slotting valid on day D is built only from the lines of the days **before** D. **The one exception is the product list:**
  a period's products count as known at the start of the season. Lumoda uses the same list.
- The picked tours (`picking_actual`) are read only by `search.py`, only in the history window.
- The slotting modules see neither the hidden truth, nor the return tables, nor the measurement. `tests/test_leakage.py` locks
  their imports and the forbidden names. `foresight` reads the future on purpose, so it is no candidate.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator
and the glossary from `data/`. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\warehouse-picking
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q             # seconds
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish cases too (LUMODA_TR_WS_CASE, LUMODA_TR_WP_CASE)

The parity tests run both editions in one process on the same toy warehouse and the same pinned engine, and compare after
translating names through the glossary, with no tolerance: the toy tables; every slotting of the run; expected lines and past
tours; moving hours; every JSON file of the whole runner; both reports, also with invented late counts; and the demo file. The
Turkish case's own unit tests are not ported: equality with the code they test is what is shown here.

## Running (optional)

    ..\..\.venv\Scripts\python -m warehouse_slotting.runner search calibrate headline measure
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py output\demo-site.json
    ..\..\.venv\Scripts\python number_check.py --english

The order binds: `search` estimates the search times and chooses W; `calibrate` chooses the settings; `headline` measures every
arm; `measure` collects the results and writes `output/run.json` and `output/demo.json`, the only files `report.py` reads. The
Turkish run took about 42 minutes with 9 workers. A run that was stopped goes on from where it was. The cache keys carry the
digests of the code and the layer; `report.py` prints nothing and exits 1 if one of them is old.

## English differences

- **Ties go by the Turkish order of product codes** (`slotting.product_order`, on `retail_analytics.order`). Products with equal
  expected lines are placed by code, and the English colour codes sort differently from the Turkish ones. The toy warehouse
  cannot show this (one colour, one size), so `tests/test_canonical_order.py` tests it on its own. Lumoda's own order (S0's
  rule for new products in `no_moves`) uses the canonical order of subcategories too.
- **`engine.py`** holds what the Turkish modules import from the layer directly.

## Names

| English | Turkish |
|---|---|
| package `warehouse_slotting` | `yerlesim_opt` |
| `constants`, `slotting`, `distance`, `moving`, `history`, `search` | `sabitler`, `dizilis`, `mesafe`, `tasima`, `gecmis`, `arama` |
| `expected`, `cost`, `arms`, `worthwhile`, `together` | `beklenen`, `bedel`, `kollar`, `degeni`, `birlikte` |
| `chunk`, `measure`, `calibration`, `side`, `story`, `runner`, `engine` (new) | `parca`, `olcu`, `kalibrasyon`, `yan`, `hikaye`, `kosucu`, — |
| arms `S0`–`S5`, `no_moves`, `level_only`, `foresight`; methods `O`, `F` | `Y0`–`Y5`, `tasimasiz`, `yalniz_seviye`, `bilen`; `T`, `D` |

Every name of the case is in `glossary/library.tsv`, kinds `ws_*`; the terms slot and slotting are in `terms.tsv`.

## Assumptions and limits

- **The 2 minutes of a move are an assumption,** not a measurement. The report gives 0–10 minutes too, without rebuilding the
  plans.
- **Moving is done at night** and does not slow the pickers; how many people do it is not modelled.
- **The slot of a product whose stock has not arrived changes for free.** The stock is assumed to arrive 3 days before launch;
  in the data most of it comes a little earlier.
- **The search times are this generated warehouse's;** in a real one they have to be measured from its own records.
- **Congestion is not per aisle.** The busiest aisle takes 14.1% of the lines at Lumoda, 17.1% (O) and 15.0% (F) under S4.
- **The walking of refills from reserve is not in the hours.** With it, S4's saving would be 1.2% (O) and 4.2% (F) larger.
- **One product, one slot;** splitting a best seller over two was not measured. Moving more often than weekly was not tried.
- **W was chosen on a four-week forecast;** at the start of a season a longer window had a smaller error.
- **The arms that price a move (S3–S5) count it as dearer than it is,** so S3 − S2 is not exactly the value of leaving out moves
  that are not worth it.
- **Shifts and roster are fixed.** Hours saved are not money by themselves.
