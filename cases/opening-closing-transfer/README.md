# Opening and closing transfers

Who should give its stock to a store that opens in the middle of the season, and where should a closing store's stock go (stage
"Transfer", series Opening and Closing Transfers, 6 articles)? The case uses the simulator of the generator (`perakende_veri.v4`)
through one door, the English engine of `cases/initial-allocation`; the generator and the other cases are not changed.

**The comparison.** In every run the opening or closure decision of one store changes and nothing else. The customer stream is the
same; Lumoda's RPT, markdown and manual transfer decisions are recorded from the base run and replayed, so the seasonal stock and
the markdowns are the same to the unit. A decision reads only the open fields known on its day (`tests/test_leakage.py`). Five
demand paths; the numbers are medians, measured over the whole chain.

| arm | what |
|---|---|
| Lumoda | at an opening only what the DC has; at a closure replenishment goes on and what is left returns to the DC |
| `similar_dc` | the need from a similar store, the stock from the DC only |
| `reserve` | from the opening decision on, the new store's 56-day share is set aside at the DC (`similar_dc` sends 28 days, so two things change at once) |
| `rule` | the DC first, the rest from deep stores; a 56-day need, at least 50 units |
| `season_rule` | the same rule, to the end of the season in place of 56 days |
| `valued_rule` | an expected sales value on every unit, by ranking |
| `capped_value`, `capped_56` | the same; the new store cannot open fuller than the chain's median store (28 or 56 days from the DC) |
| `opt` | the same values, an integer programme (HiGHS) |
| `cut` / `reduce` | send nothing after the decision / send what will sell before the closure |
| `distribute`, `reduce_distribute` | the seasonal stock to stores by the rule, the odd units to the outlet, the rest to the DC |
| `reduce_valued`, `reduce_opt` | by unit value: ranking / integer programme |

**The measure.** At an opening net = Δ seasonal revenue − Δ transport; the profit on the continuity products is a line of its own,
because a few options whose order shifts spread noise over the whole chain. At a closure net = Δ seasonal revenue + Δ that profit −
Δ transport, because the decision is directly about them. The report prints both measures for every arm. The profit left out at an
opening is not only noise: in most arms that take stock from stores it falls on all five paths, which is why the table TOTAL gives
the two side by side. `season_rule`, `valued_rule`, `reduce_valued` and `capped_value` were added after the first results had been
seen, to separate where the gain comes from and whether it can be applied. The headline arms (`rule` at an opening,
`reduce_distribute` at a closure) were written down beforehand (`game.HEADLINE`).

**Limits.** Shelf capacity, labour, and opening and clearance markdowns are not in the model. Carriage is fixed per route and does
not look at distance. Adana's season does not close in the data; the totals are printed without it as well. There are four
openings and four closures.

**The opening day.** In the simulator stock leaving a store within 150 km arrives the next day; if the decision is two days before
the opening, the stock reaches a closed door and returns to the DC. `delivery.py` does not let stock from a store arrive before the
opening day, and it hides from the decision the closures and refits that have not yet been announced (`tests/test_delivery.py`,
`tests/test_leakage.py`). The closure arms do not use this second correction: it was looked at during the review, and at most 9
units a run go to those stores (the report has no line for it).

**A known simplification.** The arms with the fill cap take the most valuable units from stores; more than half of them are in SKUs
the DC holds as well (the report's section OTHER END). The sum does not know that those units could come with replenishment in the
following weeks; no arm was run that separates how much of the gain comes from them.

Ported from the Turkish edition's `vakalar/acma-kapama` (package `acma_kapama`, series "Açma-Kapama Transferi").

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"); the Turkish one takes about five hours
in three processes. Instead:

1. **The Turkish full run's outputs are put in English.** `turkish_run.py` reads the Turkish case's `cikti/` (`sonuc.json`,
   `analiz.json`, `adres.json`, `lumoda.json`) and writes it again with English keys, arm names, cities and store ids (glossary
   `library.tsv`, kinds `oc_key` and `oc_value`); no number is touched, and a name with no English stops it. The files carry this
   code's digest as `code` and keep the Turkish one as `turkish_code`, which the report prints.
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/transfer/opening-closing-transfer/`), in order: `one-opens-one-closes`,
   `what-a-new-store-needs`, `who-gives-the-stock`, `before-it-closes`, `the-closing-stores-stock`, `how-success-is-measured`.
3. **The code**, in the order of the data flow (`opening_closing/`):
   1. `constants.py`: events, windows, thresholds. `engine.py`: the one door to the simulator.
   2. `forecast.py`: a store's need from a similar store. `optimiser.py`: the value of a unit, the ranking and the integer programme.
   3. `opening.py`, `closure.py`: the decisions. `fill.py`: how full a store is. `delivery.py`: the opening day.
   4. `replay.py`, `simulation.py`: the base run, its recorded decisions and a run with one decision changed. `controls.py`.
   5. `metrics.py`: the measure and the conservation checks. `game.py`: the grid of runs and the headline arms.
   6. `analysis.py`: the decision moment. `other_end.py`: who gave the stock and where it went.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator and the
glossary from `data/`. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation
    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q             # a small world; about five minutes
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish case too (LUMODA_TR_OC_CASE); well over an hour

The Turkish case's unit tests are all ported. The parity tests run both editions in one process on the SMALL world and compare with no
tolerance after putting the Turkish names in English: the grid of runs, the events and their windows; the base run on two demand
paths (every table, the demand, the recorded decisions); each of the 92 arms of the main and sensitivity grids once, the path
alternating (tables, closing stock, the digest of the days before the decision, the measured row, the other end of the transfer);
the decision moments and Lumoda's levels; and the Turkish full run's report, line by line.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full run of its own, about five hours in three processes:

    ..\..\.venv\Scripts\python -m opening_closing.game run
    ..\..\.venv\Scripts\python -m opening_closing.analysis
    ..\..\.venv\Scripts\python -m opening_closing.game measure
    ..\..\.venv\Scripts\python -m opening_closing.other_end
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py

## Names

| English | Turkish |
|---|---|
| package `opening_closing` | `acma_kapama` |
| `constants`, `forecast`, `optimiser`, `opening`, `closure`, `fill` | `sabitler`, `tahmin`, `eniyi`, `acilis`, `kapanis`, `doluluk` |
| `replay`, `simulation`, `delivery`, `controls`, `metrics`, `game` | `oynat`, `simulasyon`, `teslim`, `kontrol`, `olcutler`, `oyun` |
| `analysis`, `other_end` | `analiz`, `adres` |
| `engine` (new) | — |
| arms `similar_dc`, `reserve`, `rule`, `season_rule`, `valued_rule`, `capped_56`, `capped_value`, `opt` | `benzer_depo`, `rezerv`, `kural`, `sezonluk_kural`, `degerli_kural`, `sinirli_56`, `sinirli_deger`, `opt` |
| arms `cut`, `reduce`, `distribute`, `reduce_distribute`, `reduce_valued`, `reduce_opt` | `kes`, `azalt`, `dagit`, `azalt_dagit`, `azalt_degerli`, `azalt_opt` |

The names of the run's files are in `glossary/library.tsv`, kinds `oc_*`. The code and the report say "DC" (the engine's word); the
articles and the demo say "warehouse", as the merchandising series of the site do.
