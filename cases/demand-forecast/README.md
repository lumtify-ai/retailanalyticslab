# Mid-range demand forecast

Should we just buy what we sold last year (stage "Assortment", series Demand forecast, 6 articles)? The case forecasts the demand of
the seasonal categories and the monthly sales budget from the published tables of Lumoda v4, turns the forecast into an initial buy
and plays the same seasons again; the generator is not changed.

**The decision.** The day a season's initial order is placed (four seasons, `constants.DECISION`). A forecast sees only the sales,
stock and order records before that day (`tests/test_forecast.py`, the leakage test). The promotion calendar and the store openings
and closures already decided count as known.

**Rebuilding demand** (`demand.py`). sales = the product's weekly rate × the store's strength × the size's share × the days on the
shelf; demand = had every place that carries the product been on the shelf.

**Arms** (`forecast.py`). The baseline is `lumoda`, the headline is `bias` (Lumoda's plan × the one bias measured in the closed
seasons), and the cheap fix is `x110` (a flat 10% more). The buy is 93% of the forecast (Lumoda's house rule); only the `last_*` arms
buy the sales figure itself. The headline and the measure (net revenue − purchases, the three closed seasons, the median of five
streams of customers) were written before the runs. `x150` and `oracle_x120` were added after the results of the first stream were
seen. The referee's true demand was moved from the ticket price to the promotion price after the first full run, and the `oracle*`
arms were run again; the money measure and the headline did not change.

**The hidden record.** `referee.py` holds the generator's true expected demand at that day's promotion price (column `ticket`: had
there been no promotion at all); it is used only in the measurement and in the `oracle*` arms. `engine.py` reads it from the
generator and is the only module that imports the generator.

**Limits.** The five streams change only the daily luck; the season's true demand is the same in all five. The decisions are taken
from the past Lumoda lived; an arm's mistake spoiling the next year's record is not modelled. Lumoda's plan knows the level of each
store and category from the generator and may be better than a real plan; it does not count promotions. The `rebuilt` arm does not
take out last year's promotions. The cost of storing, moving and financing extra goods is not in the sums. An increase of the buy is
limited by the supplier's season capacity; the repeat order is not.

Ported from the Turkish edition's `vakalar/talep-tahmini` (package `talep_tahmini`, series "Talep Tahmini").

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"): the Turkish one is seventy-five runs of
the chain at four to ten minutes each. Instead:

1. **The Turkish full run's output is put in English.** `turkish_run.py` reads the Turkish case's `cikti/analiz.json` and writes it
   again with English keys, arm names, categories and option ids (glossary `library.tsv`, kinds `df_key`, `df_budget_key` and
   `df_value`, and the published data's own value lists); no number is touched, and a name with no English stops it.
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line, all 458 lines (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/assortment/demand-forecast/`), in order: `what-did-we-sell-last-year`,
   `sales-are-not-demand`, `cleaning-up-last-year`, `who-can-know-the-growth`, `from-forecast-to-buy`, `how-success-is-measured`.
3. **The code**, in the order of the data flow (`demand_forecast/`):
   1. `constants.py`: the decision days, the seasons, the house rule. `ordering.py`: the order of ids and labels. `data.py`: the
      reads of the published tables, each cut at the decision day.
   2. `demand.py`: rebuilding demand from sales and days on the shelf.
   3. `monthly.py`: the monthly budget, step by step (the same week of last year, promotions, stores, growth), and its tree model.
   4. `forecast.py`: what is on the table on a decision day and every arm's category forecast and buy.
   5. `engine.py`: the case's one door to the generator; a run of the chain with multiplied initial buys, and the hidden demand.
      `referee.py`: the hidden record, kept in a file.
   6. `game.py`: arms × streams. `analysis.py`: the measurement.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator, the
glossary from `data/`, scikit-learn and the Initial allocation case (`engine.py` uses its English view of the generator's options).
Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q                       # small examples; under a minute
    ..\..\.venv\Scripts\python -m pytest -q -m data               # the leakage test on the published tables (LUMODA_V4_DB)
    ..\..\.venv\Scripts\python -m pytest -q -m parity             # runs the Turkish case too (LUMODA_TR_DF_CASE); about 25 minutes

The Turkish case's unit tests are all ported. The parity tests build the SMALL world once with the generator (`tests/small_world.py`:
20 stores and the online channel), publish it in Turkish and relabel it into English. Both editions then run the whole case, each on
its own tables: every read of the published tables on each of the four decision days, the rebuilt demand and everything learnt on a
decision day, every arm's category forecast (the tree model included), the monthly budget with its promotion effect, growth and tree
model, the hidden demand, every arm's buy and the multiplier of every option, every run of the chain (15 arms on two paths) and the
whole analysis. The two results are the same record with no tolerance after the Turkish names are put in English; so are the two
reports, line by line by their numbers. The Turkish full run's report is compared the same way.

With `LUMODA_DF_PARITY_WORK` set to a folder the runs of the chain are kept there, and an interrupted parity run goes on from them.

Three things about that comparison:

- **One thread.** With its own threads DuckDB adds up rows in an order that changes from run to run. Both editions therefore read
  their tables on a connection with one thread, where the order is fixed and the two are equal exactly.
- **The order of ids and labels.** English ids and labels sort differently from Turkish ones (`ONL` sorts after `M084` and before
  `S001`; Skirt after Shirt, Etek before Gömlek). Wherever an order reaches a number, this edition follows the Turkish order
  (`ordering.py`, `retail_analytics.order`; `tests/test_ordering.py` proves the lists against the glossary): the rows of every read,
  the options and store cells of the rebuilt demand, the categories of every sum, and the codes the tree model is given for a
  subcategory, a line, a price segment, a colour, a fabric, a fit, a pattern and a gender.
- **The SMALL world.** The Turkish case builds the full world wherever it builds one; in the test both editions are given the SMALL
  one. On it growth is measured at two of the four decisions and taken from the target at the other two, as on the full world.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full English run would be `python -m demand_forecast.game assign`, `python -m demand_forecast.game run` (15 arms × 5 streams) and
`python -m demand_forecast.analysis`; it is not needed for anything published.
