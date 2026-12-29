# Product ranking

Should the best seller go to the top (stage "CRM", series Product Ranking, 6 articles)? The case learns the daily order of the
category lists (13) and the search lists (17) of Lumoda's online shop from the click record and plays two years again under every
rule; the generator is not changed.

**The limit of the data.** In the generator an online sale is settled before the click: the ranking does **not** move sales. So the
measure is clicks and there is no claim about money. The probability of a click is the position's share × the product's interest;
the correction assumes exactly that, so it is tried here on the ground that suits it best.

**The position's share** (`position.py`). The same product stands in a category list and in a search list on the same day, at
different positions; the difference is the position's. It is learnt once, from the record of the year before the measured two.

**Arms** (`methods.py`). The baseline is `lumoda` (sales of the last 7 days), the headline is `corrected` (clicks ÷ (impressions ×
the position's share), the last 28 days; a product seen little leans on the average of its category), the cheap fixes are `reserved`
and `lumoda_sized`, and the ceiling is `oracle` (the hidden interest; only `referee.py`). The headline and the measure (expected
clicks per 100 list views, the median of five click streams, four half-years) were written before the runs. `zip`, `multiplied` and
the measure "share of units sold from the first 10 positions" were added after a two-month trial and before the final runs;
`zip_clicks` and `zip_sized` after every arm had been tried. The **recommendation** (the zip) is not the headline arm.

**The engine** (`engine.py`). The generator's click code, with the hidden record that `world_build` extracts once. `engine.verify`
checks that with Lumoda's ranking it rebuilds the published `online_list_daily` table row by row; if it does not, the runs and the
analysis stop. `engine.py` and `world_build.py` are the case's two doors to the generator: the generator's own names stop there.

**Leakage.** The methods import neither the hidden record nor the generator; the ranking of the morning of day d looks only at the
record up to day d−1 (`tests/test_methods.py`).

**Limits.** The five streams change only the luck of the clicks; the products' interest is the same in all five. The traffic of
every list is fixed at Lumoda's. That holds for the measure only: in a method's own record the traffic of the lists shifts by a few
per cent with the sales of the listed products. Interest does not differ by customer; a personal ranking cannot be tried on this
data.

Ported from the Turkish edition's `vakalar/urun-siralama` (package `urun_siralama`, series "Ürün Sıralama").

## Where the numbers come from

There is **no English full run behind the published numbers** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"). Instead:

1. **The Turkish full run's output is put in English.** `turkish_run.py` reads the Turkish case's `cikti/analiz.json` and writes it
   again with English keys, arm names, list names, product names and option ids (glossary `library.tsv`, kinds `pr_key`,
   `pr_scene_key` and `pr_value`, and the published data's own value lists); no number is touched, and a name with no English stops
   it. The Turkish run's output is not committed; where the Turkish main checkout holds none, the worktree the run was made in
   (`../pa-siralama`) is read (`LUMODA_TR_PR_CASE` overrides both).
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line, all 305 lines (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/crm/product-ranking/`), in order: `how-far-down-is-the-skirt`, `position-or-product`,
   `correcting-the-clicks`, `where-does-a-new-product-go`, `most-clicked-best-selling`, `how-success-is-measured`.
3. **The code**, in the order of the data flow (`product_ranking/`):
   1. `constants.py`: the folders, the windows, the arms. `ordering.py`: the order of ids and list names. `data.py`: the reads of the
      published tables.
   2. `position.py`: the position's share, from the same product in two lists on the same day.
   3. `methods.py`: every ranking rule.
   4. `engine.py`: the generator's click engine under this case's names, and the record a method builds up. `referee.py`: the ranking
      that knows the hidden interest. `world_build.py`: the hidden world record.
   5. `game.py`: a method played day by day. `runs.py`: arms × streams. `analysis.py`: the measurement.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator, the
glossary from `data/` and scikit-learn. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q                       # small examples, the demo and the article numbers; seconds
    ..\..\.venv\Scripts\python -m pytest -q -m data               # the engine on the published English tables (needs output\world.pkl)
    ..\..\.venv\Scripts\python -m pytest -q -m parity             # runs the Turkish case too (LUMODA_TR_PR_CASE)

The Turkish case's unit tests are all ported. The `data` tests need the hidden world record: `turkish_run.py --world` writes it from
the Turkish run's record in seconds (keys, option ids and list names put in English; no array touched), `python -m
product_ranking.world_build` extracts it from scratch (the whole CRM simulation: most of an hour and about 6 GB of memory, with
`OMP_NUM_THREADS` unset).

The parity tests build the SMALL world once with the generator (`tests/small_world.py`: 20 stores and the online channel, 357
options), publish it in Turkish and relabel it into English, and extract the hidden world record twice from one run of the CRM
simulation, once by each edition's own code. Both editions then run the whole case, each on its own tables: the world record, every
read of the published tables, the engine's rebuilding of the published list, the learnt share of the position, every run (16 arms ×
5 click streams, every kept array) and the whole analysis. The two results are the same record with no tolerance after the Turkish
names are put in English. The report is compared line by line by its numbers on the Turkish full run (305 lines); on the SMALL run
only as far as it goes (below).

With `LUMODA_PR_PARITY_WORK` set to a folder the SMALL world and the runs are kept there, and a second session goes on from them.

Three things about that comparison:

- **One thread.** With its own threads DuckDB adds up rows in an order that changes from run to run. This case reads through one
  connection with one thread (`data.connection`); in the test the Turkish case's connection is set to one thread too.
- **The order of ids and list names.** English ids and names sort differently from Turkish ones (`category:` before `search:`,
  `kategori:` after `arama:`; Women after Men and before Unisex only because the list says so; BLK before BUR, SYH after BRD). Wherever
  an order reaches a number or the order of the report's lines and the demo's choices, this edition follows the Turkish order
  (`ordering.py`, `retail_analytics.order`; `tests/test_ordering.py` proves it against the glossary).
- **The SMALL world has no story.** Its range is shorter and the story's skirt is not in it. In the test both editions are given the
  same scene: the Collection product launched inside the measured two years that was clicked most in its first fortnight.
- **The SMALL lists are 15 positions long.** The report prints the share of positions 33 and 48 and divides by it: on the SMALL run
  the Turkish report stops there with a division by zero, and so does this one, after the same 24 lines with the same numbers. The
  analysis behind the rest of the report is compared whole, and so are the cells of the demo.

**A full English run, once, by hand** (not a test: it takes the hidden record of the Turkish run and the full tables). With the
world record converted by `turkish_run.py --world`, `runs` and `analysis` on the published English tables gave the Turkish full
run's `analiz.json` number for number, except six numbers of the experiment table that follow from one sum of money, the mean
basket (962.3224585978652 in the Turkish run, 962.3224586003975 here, a difference of 3 in 10¹²; nothing printed changes). The
cause is not the port: the Turkish full run added that sum up with DuckDB's own threads, and with several threads the same query
on the same table gives other last digits from run to run (…5978668, …5978458), with one thread always the same. The two English
reports are the same file.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full English run is `turkish_run.py --world` (or `python -m product_ranking.world_build`), `python -m product_ranking.runs` (16
arms × 5 streams, seconds each; the tree arm about a minute) and `python -m product_ranking.analysis`; it is not needed for anything
published.
