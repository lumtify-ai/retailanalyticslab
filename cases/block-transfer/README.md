# Block Transfer — model layer

Ported from the Turkish edition's `vakalar/blok-transfer` (package `blok_transfer`; its
design: `docs/superpowers/specs/2026-10-07-blok-transfer-v4-design.md` in the Turkish
repository, deviations in §12). This package solves Block Transfer on the English
Lumoda v4 data with two methods (SQL scoring + greedy matching, a MIP with PuLP),
measures what the plan recovered in the 8 weeks after the decision (`measure`), and
writes the two demo JSONs and every number of the series (`report.py`).

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies to this case: there is
**no English full run**. Instead:

1. **The code is proven equal on the SMALL world.** `tests/test_parity_small.py` runs the
   Turkish case (in its own venv) and this case on the generator's SMALL world and compares
   everything they write, exactly, through the glossary (below, "SMALL-world parity").
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\blok-transfer\cikti\rapor.txt` (it is in `cikti\`, not
   in the case root). The shared number check, in its Turkish-report mode, checks every number
   of the English articles against it (the report's `1.234,5` is matched to the article's
   `1,234.5` digit for digit):

       cd cases\shared
       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\transfer\block-transfer --report C:\Claude\perakendeanalitigi\vakalar\blok-transfer\cikti\rapor.txt --report-format tr

   A Turkish article figure the report does not back is stale: the report wins, and the
   difference goes into `docs/STATUS.md`.
   `tests/test_articles.py` (`LUMODA_TR_BT_CASE`, the Turkish case folder) runs the same
   check and also proves each English article prints the same numbers as its Turkish
   article, as many times (none of the seven Turkish articles has a stale figure).
3. **The site's demos are the Turkish run's demos, translated.** `site_demos.py` reads the
   Turkish site's `site/src/data/senaryolar/blok-transfer.json` and `transfer-getirisi.json`
   and writes `site/src/data/scenarios/block-transfer.json` and `transfer-profit.json`:
   names through the glossary (`library.tsv`: parameter names as `key`, measures as
   `measure`, cost packages and statuses as `value`; the keys `Demo.astro` reads: `version`,
   `parameters[].name/label/values/value_labels`, `results[key].summary/rows`), labels from
   this case's own code (`scenarios.PARAMETERS`, `profit.parameters`), numbers untouched,
   the Turkish solve times included. `tests/test_site_demos.py` checks that every numeric
   leaf of each English file equals the Turkish file's (value, type and order), the names
   through the glossary, the labels, and that the files are what `site_demos.py` writes now.
   The series' flag is on (`demo: true` in `site/src/content/series/transfer/block-transfer.md`,
   the site's phase-4 handover: its tripwire test wants the flag and the file together); the
   demo page builds as a draft (noindex) until an article is published. `transfer-profit.json`
   is not a series: an article embeds it (Turkish `<Demo dizi="transfer-getirisi" />`).

       ..\..\.venv\Scripts\python site_demos.py

### SMALL-world parity

    ..\..\.venv\Scripts\python -m pytest -q -m parity tests\test_parity_small.py

The world is the generator's SMALL scale (`Olcek.KUCUK`: 20 physical stores and the online
store, 15% of the options; the published seed and calendar). Each side runs, in one
process, the whole pipeline as on the full data: generate the world and the referee tables
of the same simulation; publish the tables (Turkish: Parquet and a DuckDB built from the
frames, ids as ENUMs, as `disa_aktar.yaz` does; English: the Turkish Parquet relabelled by
`retail_lab_data.relabel`, as the English dataset is made); prep; the 16 demo cells × greedy
and MIP (PuLP/CBC) through the plan cache; the profit demo; the report; then every plan of
`tests/parity/cells.py` by its own cache key and every MIP model as CBC receives it.
`tests/parity/small_tr.py` runs in `vakalar\blok-transfer\.venv` (from the Turkish case
directory; nothing is installed into it and nothing is written in the Turkish repository),
`tests/parity/small_en.py` in this repo's venv; outputs in `output\parity\small\{tr,en}`.

Compared, exactly (`tests/parity/compare.py`): the 18 Turkish tables both generators made
(row for row); the Simple loss table (bit for bit) and the prep row counts; all 34 plans
(status, objective, CBC bound, greedy counters, every move, `units` and `w` bit for bit);
the 17 MIP models byte for byte; the report line by line (every number with its printed
decimals and sign, every store and option id); both demo JSONs (every summary value,
status, gap, measured point, the dead-step check); the decision date and the story scene.
Left out: solve times (measured, not computed), the JSONs' `version`, labels.

The scene: the owner's scene (`story.USER_CHOICE`) is not in the SMALL world, so both sides
pass `--story` with the block both reference plans move with the highest greedy `w` (ties by
option, receiver, donor in canonical order).

Result on 2026-12-04: equal everywhere, first time, no fix needed (59 tests; 720 report
numbers on 209 lines, 527 demo values, 379 moves in 34 plans, 17 models). The SMALL world's
decision date is 2025-11-03 (16 universe stores, 357 options, 78 broken pairs); every MIP
stops "optimal" within the 0.5% gap in under 1.3 s, several with a bound above the
objective, so CBC's gap stop is exercised but its node limit is not (the full run's node
limit is covered by the byte-identical models and the smoke check under "Canonical order").
Cold run, one side after the other, with another case's run on the machine: Turkish side
155 s, English side 144 s (world ~30–40 s, prep ~24 s, demo cells 56–75 s, profit ~5 s,
report ~20 s), peak working set 835 MB and 843 MB (CBC runs as its own small process);
the whole test 6 min 21 s.

## Setup

    cd cases\block-transfer
    ..\..\.venv\Scripts\python -m pip install -e ..\shared        # the shared library (source, estimators, referee)
    ..\..\.venv\Scripts\python -m pip install -e ..\..\data       # the pinned generator + glossary: for the referee only (report.py)
    ..\..\.venv\Scripts\python -m pip install -e ".[dev]"         # this package + pytest (PuLP 3.3.2 pinned)

`retail_analytics.referee` imports the generator at module level, so `report.py` (and
`test_report`) cannot be imported without it. The `block_transfer` package never sees it
(`tests/test_leak.py`).

Data: the English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`); see
`cases/shared/README.md`.

## Names

| English | Turkish |
|---|---|
| `block_transfer.core.parameters` (`Parameters`) | `cekirdek.parametreler` |
| `core.data` (`connect`, `decision_date`, `views`) | `cekirdek.veri` |
| `core.metrics` (`rates`, `stock_snapshot`, `broken`, `covers`, `sell_through`) | `cekirdek.metrikler` |
| `core.candidates` (`generate`, `capacity_gap`, `store_categories`) | `cekirdek.adaylar` |
| `core.weighting` (`weigh`, value `revenue` / `margin`) | `cekirdek.terazi` (`ciro` / `kar`) |
| `solvers.plan` (`Plan`), `solvers.greedy`, `solvers.mip` (`build`, `solve`) | `cozuculer.tip`, `greedy`, `mip` (`kur`, `cozumle`) |
| `evaluation` (`pipeline`, `summarise`, `cache_key`) | `degerlendirme` (`boru_hatti`, `ozetle`, `onbellek_anahtari`) |
| `measure` (`moved`, `loss_table`, `donor_sales`, `measure`) | `olcum` |
| `prep` | `hazirla` |
| `story` (`USER_CHOICE` = MDL0673-KHK, S018, S071) | `hikaye_sec` (MDL0673-HAK, M018, M071) |
| `ordering` | — (new, below) |
| `scenarios.py`, `profit.py`, `report.py` | `senaryolar.py`, `getiri.py`, `rapor.py` |
| `site_demos.py` (the site demos from the Turkish ones, rule B) | — (new) |

Every name the case gives its own columns, values, keys and demo measures is in
`glossary/library.tsv` (notes start with "block transfer"). Donor = the sending store,
receiver = the receiving store. Outputs live in `output/` (git-ignored): `daily.parquet`,
`multipliers.pkl`, `lost_sales_simple.parquet`, `source.json`, `timing.json`, `plans/`,
`report.txt`. The demos are written to `site/src/data/scenarios/block-transfer.json` and
`transfer-profit.json` (Turkish `blok-transfer.json`, `transfer-getirisi.json`).

## Optional: a full English run

Not part of rule B (above) and not needed for the articles or the site. Kept because the
code supports it and `tests/test_parity.py` can then compare it with the Turkish full run.
All from `cases\block-transfer`, one at a time, with nothing else heavy on the machine.
Times are the Turkish edition's measurements on this machine (single run); memory was not
measured in either edition. Steps 3 and 4 write the site's demo JSONs with this run's
numbers (and its own solve times); under rule B write them back from the Turkish ones
afterwards (`python site_demos.py`; `test_site_demos` reports them stale until then).

| Step | Command | Time |
|---|---|---|
| 1. preparation | `..\..\.venv\Scripts\python -m block_transfer.prep` | ~7 min |
| 2. referee (shared) | `cd ..\shared && ..\..\.venv\Scripts\python -m retail_analytics.referee` | ~4 min, ~5 GB; already cached in `cases/shared/output/referee` |
| 3. demo scenarios | `..\..\.venv\Scripts\python scenarios.py` | cold 2–3 h (MIP cells 0.9 s – 17.7 min; ~82 min of pure CBC time), warm minutes |
| 4. profit demo | `..\..\.venv\Scripts\python profit.py` | ~1 min |
| 5. report | `..\..\.venv\Scripts\python report.py > output\report.txt` | ~9 min the first time (it solves the two margin-weighted plans), ~7 min warm |
| 6. parity with the Turkish full run | `..\..\.venv\Scripts\python -m pytest -q -m parity tests\test_parity.py` | ~15 min (both sides build the 17 MIP models; no solve) |

Optional: `..\..\.venv\Scripts\python -m block_transfer.story` (~40 s) prints the scene and
the side roles; the default scene is the owner's choice (`USER_CHOICE`).

Rules:

- **Never run two solvers at once** (two `scenarios.py`, or `scenarios.py` with
  `report.py`/`profit.py`/`story`): the plan cache's temporary file names are fixed and
  concurrent writes to one key are unsafe; CPU sharing also distorts the solve times.
- **Plan cache** `output/plans`. Key: decision date, every parameter, method, value
  weighting, the v4 file's identity and a digest of the code that enters the solver
  (`core/`, `solvers/`, `evaluation.py`, `ordering.py`, the shared `source.py` and
  `order.py`). When code or data change old plans are not read; still empty the directory
  after changing a solver input (no stale files, and a cold time is measured).
- **The time limit is CBC CPU time** (3,600 s, never reached in the Turkish run; the node
  limit of 10,000 binds first), so a loaded machine lengthens the wall clock but does not
  change a plan. It does change the measured solve time (see Parity).
- `report.py` is reproducible byte for byte from the cache (it prints the cached times,
  never a time measured while it runs); if conservation fails it writes no line to
  stdout and exits 1.

## Tests

    ..\..\.venv\Scripts\python -m pytest -q -m "not data and not parity"
                                                             # unit tests on a v4-shaped fixture (~2–4 min),
                                                             #   and the site demos against the Turkish ones
                                                             #   (a bare `-m "not data"` replaces the default
                                                             #   `not parity` and runs the SMALL parity too)
    ..\..\.venv\Scripts\python -m pytest -q                  # + `data` tests: real v4, prep output, cache;
                                                             #   they skip without outputs and never solve a MIP
    ..\..\.venv\Scripts\python -m pytest -q -m parity        # the SMALL-world parity (required, rule B) and the
                                                             #   full-run parity (optional; skips without a full run)

| Test file | What | Needs | Time, memory |
|---|---|---|---|
| `test_site_demos.py` | site demo JSONs = the Turkish ones, translated | the Turkish site's scenario files | seconds |
| `test_articles.py` | every article number is in the Turkish `rapor.txt`; each article prints its Turkish article's numbers | the Turkish case's report and articles | under a second |
| `test_parity_small.py` (`-m parity`) | the ported code = the Turkish code on the SMALL world | the Turkish case and its venv | ~6.5 min cold, ~10 s with `LUMODA_PARITY_REUSE=1`; < 0.9 GB per side |
| `test_parity.py` (`-m parity`) | an English full run = the Turkish full run | both full runs' outputs; skips otherwise | ~15 min |

## Canonical order

The Turkish case sorts and groups ids as text, or by DuckDB ENUM code (its `stock`,
`sales` and `shipment` store and SKU ids are ENUMs, in text order). English ids sort
differently (colour codes inside option and SKU ids, ONL against S001), and the numbers
depend on order: greedy breaks ties in `w` by (donor, receiver, option_id); the MIP's
columns, rows and CBC's search follow the candidate rows and the group order; float sums
run in row order. Every sort and group in this case goes through `block_transfer.ordering`,
which uses the shared keys (`retail_analytics.order`, proved against the glossary).

One more thing the Turkish model inherits from the ENUMs: its candidate frame carries
the store ids as categoricals with every store of the `store` table as a category, and
grouping by one categorical key yields every category, observed or not. So the Turkish
MIP has a capacity row for every store, an empty one for each store that receives
nothing (5 in the reference scenario: 8,970 rows, 8,965 non-empty). `candidates` restores
those categories (`store_categories`) and `mip.build` keeps the empty rows; without them
the model, and a node-limited plan, could differ.

Smoke check (2026-12-04, before the pipeline): the reference MIP model written as CBC
receives it (`writeMPS(rename=1)`) is byte-identical on both sides (3.1 MB); the English
greedy plans of cells 6|0, 6|6 and the margin-weighted 6|0 equal the Turkish cached ones
move by move, `w` and the objective bit for bit, counters equal; and the reference MIP,
solved once by accident under load, gave the Turkish plan exactly (661 moves, objective
and bound bit for bit) in 66.2 s against the Turkish 54.7 s (that plan was deleted).

## Parity with the Turkish full run (optional)

Under rule B the required parity is the SMALL-world one (above). `tests/test_parity.py`
(`-m parity`; every test skips without an English full run, "optional, rule B") compares
an English full run, if one is ever made, with the Turkish run's outputs, which it only
reads:

- **preparation**: `lost_sales_simple.parquet` = `kayip_basit.parquet` row for row, floats
  bit for bit (through the shared parity's glossary translation); `timing.json` row counts =
  `sure.json`'s.
- **plans**: `tests/parity/tr_job.py` runs in the Turkish venv and finds every Turkish plan by
  its own cache key (Turkish code, Turkish v4 file), so it is exactly the plan the Turkish
  report and demo read (all 34 found on 2026-12-04); `en_job.py` does the same here. Every
  plan (16 cells × 2 methods + the margin-weighted pair) must match move by move (ids
  through the glossary), `units` and `w` bit for bit, status, objective, CBC bound, greedy
  counters.
- **models**: every MIP model CBC receives, byte for byte.
- **report**: `report.txt` against `rapor.txt` line by line: same line count, and on every
  line the same numbers in the same order (Turkish `1.234,5`, English `1,234.5`, signs kept)
  and the same store and option ids (Turkish ids through the glossary). The English report
  keeps the Turkish line structure for this reason.
- **demos**: both site JSONs against the Turkish ones: parameter names and values, result
  keys, every summary value, status, gap. Under rule B the site files are the Turkish ones
  translated (`site_demos.py`), so these two tests pass by construction until a full English
  run's `scenarios.py`/`profit.py` overwrite them.

### Parity: solve times (settled by rule B)

Solve times are measured, not computed; a rerun does not reproduce them (Turkish README:
a cold rerun moved the reference MIP from 37.8 s to 54.7 s; the English smoke solve took
66.2 s under load). They appear in the report (`solve time` lines, the "MIP … s / greedy …
ms = … times" ratio, 1,378 in the Turkish run) and in the demo (`solve_time_s`).

Rule B settles it: there is no English full run, so the articles and the demo print the
**Turkish run's measured times** (39.7 ms, 54.7 s, the demo's `solve_time_s`, all from
`rapor.txt` and the Turkish scenario files through `site_demos.py`), and the series says so
once, where the first time appears (`sql-and-greedy.mdx`: the times are those measured in
the Turkish edition's run; the plans are proven identical, and a rerun never repeats a
time). Reason: a solve time is a property of the solver run on that machine, not of the
labels; the English code is proven to make the same solves (SMALL-world parity: same models
byte for byte, same plans, objectives and bounds), so the Turkish times describe them, and
both editions print the same numbers.

If an English full run is ever made (optional), its own times stay in `output/plans` for
the record; `tests/test_parity.py` leaves the time numbers out of its comparison
(`TIMES_FROM_TURKISH_RUN = False`, `test_solve_times` skips), and `python site_demos.py`
writes the Turkish times back into the site's demo files.
