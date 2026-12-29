# Lifetime value

What is a new customer worth, and when do we know (stage "CRM", series Lifetime Value, 6 articles)? The case estimates the
contribution a customer who comes to Lumoda for the first time will leave in the year after the first basket, and compares lists
that pick a fifth of each week's newcomers. Only the published CRM tables are used; the generator is not changed.

**Definitions** (`data.py`). Contribution = net sales − units × cost price, returns taken off. **Remaining value** = the contribution
of days 1 to 364 after the first purchase. The first basket is not in the remaining value; its returns are (as a minus; the report's
sensitivity line gives the result without them): when the decision is made that money is in the till, and left in the target it
makes the big basket look good because it forecasts itself (the report's FALLACY section).

**Arms** (`methods.py`). The baseline is `basket` (the amount of the first basket), the headline is `table` (price segment ×
discount, the mean of the six cells in the learning period), the cheap fix is `dearest` (the dearest item in the basket), then
`tree` (boosted trees) and `premium` (premium baskets first, then the amount). On a tie the amount decides. `hidden` and `knowing`
are the referee, not methods. The pick is made within each week. The learning and measurement windows are in `constants.py`; the
outcomes of the learning period close before the first customer of the measurement period arrives.

**The second year.** The classic model (`pareto.py`, from the Customer Churn case) is expected visits × contribution per visit; next
to it stand carrying the first year over as it is and multiplying it by the retention rate.

**Honesty.** A preliminary measurement was made on the same customers and the headline was chosen after seeing it. `dearest`, the
weekly pick, days 7 and 60 and `hidden` were not in that preliminary measurement. Following the first month's arrivals for close on
three years (`three_years`) came after the first run; the `premium` arm, the first year less the first basket × retention
(`retained_less_basket`), the calendar-year definition of retention, the returns sensitivity and the half-widths that count the week
as a cluster were added after the independent review. Quarters 2 and 3 are the measurement window itself; the only new evidence is
quarter 1 (the arrivals of April to June). The list is drawn up on Monday but the remaining value is counted from the customer's
next day: about 1% of the total comes before the decision, the same in every arm.

**Limits.** The data has no advertising spend and no welcome gift: the list measures whom it reaches, not what the gift changes. The
amounts in the cost table are assumptions. In the generator a customer's value comes from a hidden type, and the first basket is
filled in the trace of that type; the strength of the premium signal may differ in another chain. Purchases without a card are not
seen.

**The referee** (`referee.py`). The hidden record is extracted by the Customer Churn case (`customer_churn.referee_build`).
`referee.verify` checks that the identified receipts equal the published ones exactly; if they do not, the analysis stops.

**Leakage.** The methods import neither the referee nor the generator, and a feature never looks past the decision day
(`tests/test_methods.py`, `tests/test_data.py`).

Ported from the Turkish edition's `vakalar/ltv` (package `ltv`, series "Yaşam Boyu Değer").

## Where the numbers come from

There is **no English full run behind the published numbers** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"). Instead:

1. **The Turkish full run's output is put in English.** `turkish_run.py` reads the Turkish case's `cikti/analiz.json` and writes it
   again with English keys and English names of arms, cells, archetypes and states (glossary `library.tsv`, kind `ltv_key`); no
   number is touched, and a name with no English stops it. The Turkish run's output is not committed; where the Turkish main
   checkout holds none, the worktree the run was made in (`../pa-ltv`) is read (`LUMODA_TR_LTV_CASE` overrides both).
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line, all 265 lines (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/crm/lifetime-value/`), in order: `the-big-bag`, `what-is-a-customer-worth`,
   `what-the-first-basket-says`, `how-long-to-wait`, `the-second-year`, `how-success-is-measured`.
3. **The code**, in the order of the data flow (`lifetime_value/`):
   1. `constants.py`: the folders, the windows, the share of the list. `ordering.py`: the order of labels.
   2. `data.py`: the newcomer table (first basket, behaviour up to day n, remaining value).
   3. `methods.py`: every list. `pareto.py`: the classic model.
   4. `referee.py`: the hidden record. `analysis.py`: the measurement.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator, the
glossary from `data/`, the Customer Churn case, scipy and scikit-learn. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q                       # small examples, the demo and the article numbers; about 5 minutes
    ..\..\.venv\Scripts\python -m pytest -q -m data               # this code on the published English tables against the Turkish run
    ..\..\.venv\Scripts\python -m pytest -q -m parity             # runs the Turkish case too (LUMODA_TR_LTV_CASE)

The Turkish case's unit tests are all ported (most of the five minutes is the classic model's simulation). The `data` tests run
what needs no hidden record on the published English tables (`data/output/en`): the two windows, the value of a year's arrivals over
two years, the fallacy's correlations and the cells of the first basket are the Turkish full run's, counts exactly and means to the
nine digits the run is written with.

The parity tests build the SMALL world once with the generator (`tests/small_world.py`: 20 stores and the online channel), publish
it in Turkish and relabel it into English, and extract the hidden record twice from one run of the CRM simulation, once by each
edition's Customer Churn case. Both editions then run the whole case, each on its own tables. The newcomer table on four windows and
decision days, the scores and weekly picks of every method (the tree model among them) and the whole analysis are the same with no
tolerance after the Turkish names are put in English; the two reports have the same numbers on every line, and the two demos the
same cards. The report is also compared line by line by its numbers on the Turkish full run (265 lines).

With `LUMODA_LTV_PARITY_WORK` set to a folder the SMALL world is kept there, and a second session goes on from it.

Two things about that comparison:

- **One thread.** With its own six threads DuckDB adds up a customer's lines in an order that changes from run to run. In the test
  both editions get a connection with one thread and build their tables on it with their own code (`veri.kur`, `data.build_tables`).
- **The order of labels.** English labels sort differently from Turkish ones (Tops is not last as Üst Giyim is; `ONL` comes before
  `S001` where it came after `M084`; Female before Male where Erkek comes before Kadın; the archetypes' names). Wherever an order
  reaches a number (the part that names a first basket on a tie, the store of a first day with two receipts, the codes the tree
  model sees for a text column, the order of a sum over archetypes) this edition follows the Turkish order (`ordering.py`,
  `retail_analytics.order`; `tests/test_ordering.py` proves it against the glossary).

**A full English run, once, by hand** (not a test: it takes the hidden record of the Turkish run). The Turkish hidden record
(`musteri.parquet`, `fis.parquet` of the Turkish Customer Churn case) was written again with the English column and archetype names
(glossary `library.tsv`, kind `cc_referee`; no value touched) and `python -m lifetime_value.analysis` was run on the published
English tables with `LUMODA_LTV_REFEREE` pointing at it (three minutes). The result is the Turkish full run's `analiz.json` number
for number, with no difference at all, and the report printed from it is the same file as the one printed from `turkish_run.py`.
Nothing of that run is kept: the published numbers still come from the Turkish run.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full English run is `python -m lifetime_value.analysis` (about 3 minutes and 8 GB of memory); it needs the hidden record of a full
CRM simulation (`python -m customer_churn.referee_build`, in `cases/customer-churn/output/referee`, or `LUMODA_LTV_REFEREE`) and is
not needed for anything published. The tables are read from `data/output/en` (`LUMODA_CRM`, `LUMODA_RETAIL`); the output folder is
`output/` (`LUMODA_LTV_OUTPUT`).
