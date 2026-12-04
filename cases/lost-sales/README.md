# Lost sales — the lost sales of stock-out days

The lost-sales case on the English Lumoda v4 data: the demand of stock-out days
(`out_of_stock`, `sold_out`) is estimated with three estimators (Naive, Simple, ML), the
lost sales are written and split by the cause tree (logistics, store, allocation,
supply, planning). The estimators and the measurement live in the shared library
(`cases/shared`, package `retail_analytics`); this directory is the case's run and
report layer. Every number of the series `/business-intelligence/lost-sales/` comes from
here, from `output/report.txt`.

Ported from the Turkish edition's `vakalar/yok-satma` (package `yok_satma`); every number
must equal the Turkish run's, and `tests/test_parity.py` shows it (below).

## Setup

```powershell
cd cases\lost-sales
..\..\.venv\Scripts\python -m pip install -e ..\shared        # retail_analytics (estimators, referee, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data       # the pinned generator + glossary: for the referee (report.py) only
..\..\.venv\Scripts\python -m pip install -e ".[dev]"         # this package (stockout) + psutil + pytest
```

`retail_analytics.referee` imports the generator at module level, so `report.py` (and
`tests/test_report.py`) cannot be imported without it. The `stockout` package never sees
it (`tests/test_leak.py`); `prep` does not use it.

Data: the English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`, or `--db`); see
`cases/shared/README.md`.

## Names

| English | Turkish |
|---|---|
| package `stockout` | `yok_satma` |
| `stockout.prep` | `yok_satma.hazirla` |
| `stockout.story` (`candidates`, `search`, `check`, `choice`, `choice_and_candidates`, `by_line`) | `yok_satma.hikaye_sec` (`adaylar`, `ara`, `denetle`, `secim`, `secim_ve_adaylar`, `hatta_gore`) |
| `stockout.ordering` | — (new, see Canonical order) |
| `report.py`, `number_check.py` | `rapor.py`, `sayi_denetimi.py` |
| `output/` (`daily.parquet`, `multipliers.pkl`, `lost_sales_{naive,simple,ml}.parquet`, `timing.json`, `source.json`, `report.txt`) | `cikti/` (`gunluk.parquet`, `carpanlar.pkl`, `kayip_{naif,basit,ml}.parquet`, `sure.json`, `kaynak.json`, `rapor.txt`) |

Every name the case gives its own modules, files, columns, keys, criteria, values,
report labels, functions and constants is in `glossary/library.tsv`, kinds `ls_*`
(`ls_module`, `ls_file`, `ls_cli`, `ls_key`, `ls_column`, `ls_criterion`, `ls_value`,
`ls_report`, `ls_function`, `ls_constant`); the shared library's names are under the
plain kinds; published columns in `glossary/columns.tsv`; the hidden truth in
`glossary/hidden.tsv`. Ali and Veli keep their names (`glossary/names.tsv`). Money is TRY.

## Intermediate outputs: `prep`

    ..\..\.venv\Scripts\python -m stockout.prep            # into output/

| File | Content |
|---|---|
| `daily.parquet` | every eligible store and online cell-day of 2023–2025 (`stock.daily_store` + `stock.daily_online`, in-stock included) |
| `multipliers.pkl` | `multipliers.learn`, from the in-stock days of 2023–2024 (Simple's day profile) |
| `lost_sales_naive.parquet`, `lost_sales_simple.parquet`, `lost_sales_ml.parquet` | for each estimator only the `out_of_stock` and `sold_out` rows: the daily table + `estimated_demand`, `sales`, `lost_sales`, `lost_sales_plain`, `cause`, `opportunity` |
| `timing.json` | seconds, peak memory and row counts per step |

The estimators' `fit` sees the in-stock days of the whole window (ML still draws its
training sample from 2023–2024 only); the prediction is for the stock-out days of the
whole window.

    --output DIR    output directory (default cases/lost-sales/output)
    --db PATH       v4 DuckDB file
    --rebuild       recompute existing outputs too
    --step NAME     rerun only this step (daily, multipliers, naive, simple, ml;
                    repeatable; the files of dependants left out of the choice are deleted)

### Cache

| Layer | File | Key | When it changes |
|---|---|---|---|
| v4 fingerprint | `output/source.json` | the v4 file's absolute path, size, mtime (ns) | another `--db` (or a changed file) deletes every output in the directory |
| daily table | `output/daily.parquet` | the file exists | `--step daily` / `--rebuild`; then every dependant runs again (or is deleted if left out of a `--step` choice) |
| multipliers | `output/multipliers.pkl` | exists; built after `daily` in this call | as above; it invalidates `simple` only |
| loss tables | `output/lost_sales_{naive,simple,ml}.parquet` | exist; `naive`, `ml` ← `daily`; `simple` ← `daily` + `multipliers` | as above |
| timing | `output/timing.json` | — | a skipped step keeps its earlier record |
| referee | `cases/shared/output/referee/` | the shared library's rule | `python -m retail_analytics.referee` (cached already) |

A step whose file exists is skipped. A step that runs makes its dependants run too, so
an output left over from an old input never sits beside a new one. `report.py` stops
(exit code 2) if `source.json` does not match the DuckDB it reports on.

## Story product: `story`

    ..\..\.venv\Scripts\python -m stockout.story          # first 10 candidates + the chosen one

From the `prep` outputs (`daily.parquet`, `lost_sales_simple.parquet`) it chooses the
product of article 1's opening story: Men/Unisex, a physical store in Veli's region
(outside Istanbul), two sizes `out_of_stock` on the same day, the goods reached the DC
the night before with a late order, the loss put down to `supply`, the option's chain
loss in this stock-out period (from the last DC in-stock day to `date - 1`) at least 1
unit; period loss descending. The CLI also prints the best 3 options of each `line`. With
no candidate a single criterion is relaxed (6, 5, 4, 3, 2, 1), then pairs; the relaxed
criteria are printed. Details in the module docstring.

The report's default story is the owner's choice (`report.STORY_CHOICE` = MDL0047-IND,
S022 Ankara 4, 2023-12-17; Turkish MDL0047-IND, M022); `--story OPTION,STORE,YYYY-MM-DD`
prints another candidate, `--story search` the search's first.

## Report and number check

    set PYTHONIOENCODING=utf-8
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python number_check.py

`report.py` prints every number the articles may quote in English format (thousands
`,`, decimal `.`, `12.3%`, `−3.2%`); sections `=== DATA ===`, `=== STORY ===`,
`=== MULTIPLIERS ===`, `=== ESTIMATION ===`, `=== DECOMPOSITION ===`, `=== LUMODA ===`,
`=== CAUSE TREE ===`. It needs the `prep` outputs and the referee cache; if one is
missing it names the command to run (exit code 2). Every breakdown's total is compared
with the whole's; if it does not hold the report stops (`ConservationError`).

`number_check.py` checks that every number in
`site/src/content/article/business-intelligence/lost-sales/*.mdx` (except the
frontmatter `order`, code blocks and integers not above 10) appears in the report (the
shared `retail_analytics.number_check`); a missing one: exit code 1. Under rule B
(docs/STATUS.md, 2026-12-04) the default report is the Turkish full run's
`cikti/rapor.txt` in Turkish number format (`LUMODA_TR_LS_CASE`, default
`../perakendeanalitigi/vakalar/yok-satma` next to this repo); `--english` checks
against this repo's `output/report.txt` instead. Without the article directory it passes
with a warning.

`tests/test_articles.py` checks the five articles against the Turkish report, against
`output/report.txt` if there is one, and that each prints the same numbers, as many
times, as its Turkish article (`STALE` lists Turkish figures found stale; none).

## Running: order, time, memory

All from `cases\lost-sales`, one at a time, with nothing else heavy on the machine. The
times and peaks are the Turkish edition's measurements on this machine (real v4, 12
cores); the English run does the same work through the same shared steps.

| Step | Command | Time | Peak memory |
|---|---|---|---|
| 1. prep | `..\..\.venv\Scripts\python -m stockout.prep` | ~17 min (daily 564 s, multipliers 44, naive 67, simple 81, ml 283) | ~12.3 GB (the ML step; daily ~9 GB) |
| 2. referee | `cd ..\shared && ..\..\.venv\Scripts\python -m retail_analytics.referee` | ~4 min | ~5 GB; already cached in `cases/shared/output/referee` |
| 3. story (optional) | `..\..\.venv\Scripts\python -m stockout.story` | ~1 min | ~2 GB |
| 4. report | `..\..\.venv\Scripts\python report.py > output\report.txt` | ~2.5 min | ~4 GB |
| 5. number check | `..\..\.venv\Scripts\python number_check.py` | seconds | — |
| 6. parity | `..\..\.venv\Scripts\python -m pytest -q -m parity` | ~10–15 min (daily 69 M rows and three 12.6 M-row loss tables compared in batches; the toy run ~25 s) | ~1–2 GB (row groups and batches of ~1 M rows; one whole categorical column of a loss table per side at a time) |

Budget as in the Turkish edition: a full prep ≤ 45 min, peak ≤ 20 GB (a 32 GB machine).
`prep` will not fit while another case's full run holds ~10 GB.

## Tests

    ..\..\.venv\Scripts\python -m pytest -q          # unit tests on toy worlds (~1 min)
    ..\..\.venv\Scripts\python -m pytest -q -m parity

The unit tests build the shared library's toy v4 world (`cases/shared/tests/conftest.py`)
in a temporary DuckDB file and run `prep` and `report.py` on it with a fake referee;
`test_story.py` builds a small world by hand with one known candidate and one miss per
criterion.

## Canonical order

The Turkish case sorts ids and labels as text. English ids and labels sort differently
(colour codes inside option and SKU ids, `ONL` against `S001`; the shared library's own
values `long`/`short`, `hit`/`other`, `online`/`store`), and some numbers and every
printed row order depend on it. Where:

- `story`: the SKU, store and option codes (stores and SKUs read in
  `retail_analytics.order.sql` order, options through `order.sort`), so every sort on
  codes (the two smallest sizes per group, the late-order tie-break, the running loss
  per option) and the candidate order (period loss, then option, day, store, Ali's
  SKU, on the codes) are the Turkish ones; the candidate table's categoricals take the
  canonical category order (`order.categorical`). Order ids share one prefix (Turkish
  `SP`, English `PO`), so their text order is the Turkish one.
- `story.by_line` and the report's per-line tables: `LINES` first, then the other lines
  in canonical order (`ordering.lines`).
- report, ESTIMATION: the breakdown values in the Turkish order
  (`ordering.breakdown_values`: day state, duration, hit, channel by explicit tuples,
  line by the shared key).
- report, MULTIPLIERS: channels in the Turkish order (`ordering.channels`), categories by
  `order.sort("category")`.
- report, LUMODA: the year × channel table comes from an outer merge, which sorts its
  keys as text; `ordering.by_year_channel` restores the Turkish (year, store, online)
  order, so the float sums over its rows (the "all" rows, the revenue denominators) add
  in the Turkish order.
- report, STORY: the late orders print by SKU in canonical order; the first arrival per
  SKU after the story day sorts by (arrival date, SKU in canonical order).

The shared summaries (`lost_sales.summary`, `evaluate`) and the prep steps already sort
through `retail_analytics.order`. `tests/test_ordering.py` proves every tuple against
the glossary; `tests/test_story.py` checks the codes and a tie broken in canonical
order.

## Parity

`tests/test_parity.py` (`pytest -m parity`; skips without outputs, naming what is
missing) compares this case's outputs with the Turkish run's
(`vakalar/yok-satma/cikti`), translating the Turkish side through the glossary
(`retail_lab_data.glossary`, the shared parity's `translate.py`): exact equality, no
tolerance.

- `daily.parquet` = `gunluk.parquet` row group by row group (categories and codes too);
- `lost_sales_{naive,simple,ml}.parquet` = `kayip_{naif,basit,ml}.parquet` row for row
  (batches of 1 M rows), every float bit for bit, every categorical's categories in order
  and codes over the whole file;
- `multipliers.pkl` = `carpanlar.pkl` (dumped by `tests/parity/tr_dump_multipliers.py`
  in the Turkish case venv): weekday, special days, both elasticities, the life-cycle and
  size-share tables;
- `timing.json` = `sure.json`: every row count and Σ lost sales (seconds and memory are
  measured, not compared);
- `report.txt` against `rapor.txt` line by line: the same line count; on each line the
  same numbers in the same order, with the decimals printed (`59.0` is not `59`), and the
  same store, option, order and DC ids. The English report keeps the Turkish line
  structure for this.
- the toy run: both cases on their toy worlds (`tests/parity/toy_tr.py`, `toy_en.py`),
  the two reports line by line. It needs no full run (passed on 2026-12-04: 306 + 256
  lines, 1,762 numbers).

Environment: `LUMODA_TR_LS_CASE`, `LUMODA_TR_LS_OUTPUT`, `LUMODA_TR_LS_PYTHON`,
`LUMODA_PARITY_DIR`, `LUMODA_PARITY_REUSE=1`.

## Not one-to-one

- `rapor.bulunma` (the Turkish locative suffix, `62'sinde`) has no English counterpart;
  the English lines say "empty in 62 of them", keeping the numbers in the same order. Its
  test is dropped.
- The per-line revenue query in LUMODA gets `ORDER BY year, line`; the Turkish query had
  none, so its rows (and the order of the three yearly sums per line) came in DuckDB's
  group order. The printed numbers are rounded to whole TRY.
- DuckDB 2: a result read with `fetchone()` blocks `register` on the same connection, so
  the case reads single rows with `fetchall()[0]`.
- `number_check.py` (the Turkish `sayi_denetimi.py`) points at the English article
  directory; its test patches the directory, which does not exist yet.
- The Turkish unused helper `rapor._kanal` is not ported.
