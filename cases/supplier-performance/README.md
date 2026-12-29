# Supplier performance and selection

Is the cheap supplier really cheap (stage "Sourcing and production", series Supplier performance, 6 articles)? The case draws up a
scorecard from the published tables of Lumoda v4, chooses the supplier of 750 seasonal options again and runs the choice in the same
chain; the generator is not changed.

**The decision.** Once, on 2024-01-01. The scorecard, the like-for-like price and the speed table see only the orders, the quality
control records and the sales before that day (`tests/test_leakage.py`). The suppliers of the continuity products and of the earlier
seasons do not change.

**Arms.** The baseline is `lumoda`, the headline is `total` (like-for-like price + defective goods + delay − what the repeat order
earned in the past), and the cheap fix is `lumoda_no_far_repeat` (the same suppliers, no repeat order to the Far East). The other arms
are there to separate where the gain comes from; the list is in `game.py`. The headline and the measure (net revenue − purchases, the
two completed seasons, the median of five paths) were written in the design before the case was run. `total_no_far_repeat` (the two
steps of the recommendation together) and the row that values leftover stock at cost were added after the first results were seen;
the headline did not change.

**Why its own runner?** Two habits of the generator would spoil the comparison. Delivery delays are drawn one after another from a
single stream: when one option's origin changes, everyone after it gets a new delay. Here each option's luck depends on (path, option)
and is the same in every arm. The list price is derived from the cost price: a cheaper buy would lower the ticket too. Here the ticket
stays Lumoda's (`engine.py`).

**The hidden record.** `referee.py` reads a supplier's true cost, defect rate and tendency to be late from the generator; it is used
only in the measurement and in the `oracle_*` arms.

**Limits.** Capacity is not in the published data; the planner is assumed to know it, and in the main runs it limits only the initial
order. When the repeat order takes capacity too (`capacity.py`, added later) the headline falls by more than half and
`wide_no_far_repeat` moves ahead. The money for defective goods counts as paid, and stock left at the end of the season as worth
nothing. The speed table comes from a single closed season; the two seasons after it were looked at when its shape was chosen. The
daily cost of a delay is an upper bound. Negotiation, quotes, payment terms, short deliveries and social compliance are not in the
data; what ordering later from a nearby supplier adds to the forecast is not modelled.

Ported from the Turkish edition's `vakalar/tedarikci-performans` (package `tedarikci_performans`, series "Tedarikçi Performansı").

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"): the Turkish one is ninety runs of the
chain at four to eight minutes each. Instead:

1. **The Turkish full run's output is put in English.** `turkish_run.py` reads the Turkish case's `cikti/analiz.json` and writes it
   again with English keys, arm, origin, supplier and category names (glossary `library.tsv`, kinds `sup_key` and `sup_value`, and the
   published data's own value lists); no number is touched, and a name with no English stops it.
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/sourcing/supplier-performance/`), in order: `we-bought-it-cheap`,
   `how-a-scorecard-is-kept`, `who-is-really-cheap`, `the-value-of-speed`, `how-the-sourcing-decision-is-made`,
   `how-success-is-measured`.
3. **The code**, in the order of the data flow (`supplier_performance/`):
   1. `constants.py`: the decision day, the seasons, the paths. `ordering.py`: the order of origins and fabrics. `data.py`: deliveries,
      models, repeat history and the cost of a markdown, from the records before the decision day.
   2. `scorecard.py`: the scorecard, the like-for-like price, the bridges between suppliers, the score out of a hundred.
   3. `selection.py`: the value of speed, what is learnt on the decision day, the cost of each arm, the assignment under capacity.
   4. `engine.py`: the case's one door to the generator; the world an assignment builds and a run of the chain. `referee.py`: the
      hidden record.
   5. `game.py`: the 13 arms. `capacity.py`: the sensitivity in which the repeat order takes capacity. `analysis.py`: the measurement.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator, the
glossary from `data/` and the Initial allocation case (`engine.py` uses its English view of the generator's world). Then, in this
folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q                       # small examples and the SMALL world's luck; under a minute
    ..\..\.venv\Scripts\python -m pytest -q -m data               # the leakage test on the published tables (LUMODA_RETAIL)
    ..\..\.venv\Scripts\python -m pytest -q -m parity             # runs the Turkish case too (LUMODA_TR_SUP_CASE); about 35 minutes

The Turkish case's unit tests are all ported. The parity tests build the SMALL world once with the generator (`tests/small_world.py`:
20 stores and the online channel), publish it in Turkish and relabel it into English. Both editions then run the whole case, each on
its own tables: what is learnt on the decision day, every rule's assignment, the world an assignment builds, every run of the chain
(13 arms and the 5 arms of the capacity sensitivity, on two paths) and the whole analysis. The two results are the same record with
no tolerance after the Turkish names are put in English; so are the two reports, line by line by their numbers. The Turkish full
run's report is compared the same way.

With `LUMODA_SUP_PARITY_WORK` set to a folder the runs of the chain are kept there, and an interrupted parity run goes on from them.

Four things about that comparison:

- **One thread.** With its own threads DuckDB adds up the sales in an order that changes from run to run: the Turkish edition's loss
  per day late differs from itself in the last digits between two fresh connections. Both editions therefore read their tables on a
  connection with one thread, where the order is fixed and the two are equal exactly.
- **The order of labels.** English labels sort differently from Turkish ones. Wherever an order reaches a number (the columns of the
  price model, the groups of the speed table, the rows of a report) the English code follows the Turkish order (`ordering.py`,
  `retail_analytics.order`; `tests/test_ordering.py` proves the lists against the glossary). The price model's design matrix is also
  laid out column by column in memory, as pandas lays out the Turkish one: a row-by-row matrix gives product levels that differ in
  the last digit, which is enough to move an assignment between two near-equal answers.
- **Full machines.** On the SMALL world no supplier reaches its season capacity, so the capacity runs equal the main runs and the
  rule that cuts the repeat order never cuts. One more test leaves every supplier room for 1,500 units a season in both editions
  and compares that run: the repeat order is cut, what falls under the minimum order is dropped, and the two runs are the same.
- **The story's dresses.** On the SMALL world no dress moves from Ege Tekstil to Ningbo, so the Turkish analysis itself stops there.
  Both editions are given the measured dresses as that set; the function that picks the story's dresses is compared by its own test.

On the SMALL world the `score` and `narrow` rules change no supplier at all. So the decision was also compared once, by hand, on the
**full** published tables (no run of the chain, one thread): everything learnt on the decision day, the cost every rule gives every
candidate and the assignments are equal between the two editions, option for option, for all nine rules. Against the assignments the
Turkish full run saved, seven rules are the same to the last option; `wide` differs in 4 options of 750 and `domestic` in 112, in both
editions alike. The Turkish code does not repeat those two itself from one run to the next (with its own threads it gave 6 other
options under `total` and 103 under `domestic`): where two answers are near-equal, the last digits that the threads move decide
between them. The articles' numbers are those of the saved run.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full run of its own (`LUMODA_RETAIL` points at the English tables if they are elsewhere):

    ..\..\.venv\Scripts\python -m supplier_performance.game assign             # the choices (about 12 minutes)
    ..\..\.venv\Scripts\python -m supplier_performance.game run                # 13 arms × 5 paths; 4–8 minutes a run
    ..\..\.venv\Scripts\python -m supplier_performance.capacity                # the sensitivity: 5 arms × 5 paths
    ..\..\.venv\Scripts\python -m supplier_performance.analysis                # output/analysis.json
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py

## Names

| English | Turkish |
|---|---|
| package `supplier_performance` | `tedarikci_performans` |
| `constants`, `data`, `scorecard`, `selection` | `sabitler`, `veri`, `karne`, `secim` |
| `engine`, `referee`, `game`, `capacity`, `analysis` | `simulasyon`, `hakem`, `oyun`, `kapasite`, `analiz` |
| `ordering` | new in this edition |
| arms `lumoda`, `lumoda_no_far_repeat`, `raw`, `score`, `narrow`, `wide`, `total`, `total_narrow`, `domestic` | `lumoda`, `lumoda_rptsiz`, `ham`, `puan`, `dar`, `genis`, `toplam`, `toplam_dar`, `yerli` |
| arms `wide_no_far_repeat`, `total_no_far_repeat`, `oracle_price`, `oracle_total`, `total_reserved` | `genis_rptsiz`, `toplam_rptsiz`, `kahin_fiyat`, `kahin_toplam`, `toplam_pay` |
| like-for-like price | adil fiyat |
| origins `Domestic`, `Nearshore`, `Far East` | `Yerli`, `Yakın`, `Uzak Doğu` |

All the names of the run's file, the frames and the code are in `glossary/library.tsv`, kinds `sup_*`. The articles call the Nearshore
origin "Egypt", as the Turkish articles do ("Mısır"): both of its suppliers are there.
