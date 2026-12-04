# Warehouse to store — replenishment

The warehouse-to-store replenishment case on the English Lumoda v4 data and the v4 engine.
Ported from the Turkish edition's `vakalar/replenishment` (package `replenishment`); the series
`/replenishment/warehouse-to-store/` (6 articles) and its demo dial are built on it.

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies to this case: there is
**no English full run** (it takes ~7.5 h). Instead:

1. **The code is proven equal on the SMALL world.** `tests/test_parity_small.py` runs the
   Turkish case (in its own venv, from its own directory; nothing installed into it) and this
   case side by side on the generator's SMALL world, the same slice of the pipeline, and
   compares everything both write, exactly, through the glossary (below, "SMALL-world
   parity"):

       ..\..\.venv\Scripts\python -m pytest -q -m parity tests\test_parity_small.py

   ~20 min cold (both sides at once: 1,174 s English, 1,154 s Turkish), peak 1.44 GB
   English, 1.24 GB Turkish; the run caches stay in
   `output\parity\small_en\` and `small_tr\`, so a rerun after a change only runs what the
   change touched (with nothing changed: ~1.5 min); `LUMODA_PARITY_REUSE=1` compares the last
   outputs without running.
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\replenishment\cikti\rapor.txt` (the run behind the six
   Turkish articles). The shared number check, in its Turkish-report mode, checks every number
   of the English articles against it (the report's `1.234,5` is matched to the article's
   `1,234.5` digit for digit):

       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\replenishment\warehouse-to-store --report C:\Claude\perakendeanalitigi\vakalar\replenishment\cikti\rapor.txt --report-format tr

   A Turkish article figure the report does not back is stale: the report wins, and the
   difference goes into `docs/STATUS.md`.
3. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish
   site's `site/src/data/senaryolar/depodan-magazaya.json` and writes
   `site/src/data/scenarios/warehouse-to-store.json` in the form `scenarios.py` writes: names
   through the glossary (`library.tsv`: parameter names `wts_scenario`, values `wts_value`,
   measures `measure`, the names `Demo.astro` labels), labels from this case's code
   (`scenarios.PARAMETERS`), numbers untouched, `version` = "Turkish edition <surum>".
   `tests/test_site_demo.py` checks every numeric leaf against the Turkish file's (value, type,
   order), the form `scenarios.build` would write, the names, and that the file is what
   `site_demo.py` writes now. The series' `demo: true` is set with the articles.

       ..\..\.venv\Scripts\python site_demo.py

The pipeline below ("Running") stays: it is how an English full run would be made, and
`tests/test_parity.py` (optional under rule B) compares such a run with the Turkish one.

Replenishment here is **distributing the DC's stock to the stores every Monday**: putting
back what sold. It is not a repeat order to the supplier (RPT; `cases/rpt/`). The season's
initial buy and the initial allocation of new waves are Lumoda's and the same in every arm;
the arms change only the replenishment decision inside the game window.

## Setup

```powershell
cd cases\warehouse-to-store
..\..\.venv\Scripts\python -m pip install -e ..\shared            # retail_analytics (Simple, source, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data           # retail_lab_data + the pinned generator perakende_veri
..\..\.venv\Scripts\python -m pip install -e ".[dev]"
```

Data: the English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`). No referee cache is
needed: the true demand is measured from every run's own hidden truth (`Run.truth`); the
published world is the `lumoda_unconstrained` run itself.

`lightgbm` < 4.6 and `scikit-learn` < 1.8 are pinned (a Windows crash and
`force_all_finite`; the note in `pyproject.toml`).

## Running

Every command from `cases\warehouse-to-store`, with the repo venv.

- **Console:** `set PYTHONIOENCODING=utf-8` on Windows.
- **Sequential:** the run cache is not safe for concurrent writes. Do not run two of the
  commands below (report and tests included) at the same time, and not at the same time as
  the RPT case's runs (memory).
- **Keep the machine awake:** the game and the paths take hours. `game` itself stops the
  machine sleeping (`SetThreadExecutionState`, `keep_awake`); a half-done job resumes
  where it stopped, a half-done run starts again.
- **Resources:** a FULL run peaks at ~7.2–8.0 GB; over a long process the lifetime peak
  is ~11 GB (10.97 GB measured in the Turkish edition: the grid's buy-0.4 block, training +
  runs on the paths). DuckDB connections are capped at 6 GB (`game.DUCKDB_MEMORY`; beyond it
  they spill to `output/duckdb_temp`). Disk ~15 GB (`output/runs` 14 GB, ~160 MB a run;
  `output/paths` 0.8 GB; the daily table 240 MB). Heavy applications in front can stretch a
  run from ~220 s to ~600 s (memory compression).

Order and measured times (from scratch ~7.5 h, as in the Turkish edition; the English
cache keys hash English names and code, so nothing comes from the Turkish cache):

    # 1. Preparation (~15 min): path 0's lumoda_unconstrained run (~3 min the first time),
    #    LightGBM (~6 min, 1,651,315 rows; output/forecast/path0.json), the case's own daily
    #    table (~8 min, 69.4 M rows; output/daily.parquet, R19) and rule_simple's multipliers
    ..\..\.venv\Scripts\python -m warehouse_to_store.game preparation

    # 2. Calibration (18 FULL runs ~80 min; a few minutes from the cache): the AW24 window;
    #    output/calibration.json (target availability, family, pack rule, reference cap)
    ..\..\.venv\Scripts\python -m warehouse_to_store.game calibration

    # 3. The game grid (48 FULL runs ~4 h; median ~220 s a new run, 169–619):
    #    equivalence 1 + demo 27 + sweep 20; output/game.json (piece by piece with --block demo|sweep|...)
    ..\..\.venv\Scripts\python -m warehouse_to_store.game grid

    # 4. Equality check (~6.5 min): offline ↔ view LightGBM features; output/equality.json
    ..\..\.venv\Scripts\python -m warehouse_to_store.game equality

    # 5. Paths (~2 h): for paths 1–4 the Lumoda run, the path's DuckDB, LightGBM (5–27 min a
    #    path) and 4 arms; path 0 from the grid (from the cache); output/paths.json
    ..\..\.venv\Scripts\python -m warehouse_to_store.paths

    # 6. Story input (~40 s) and the scene (~50 s): output/story_input/, output/story.json
    ..\..\.venv\Scripts\python -m warehouse_to_store.game story-input
    ..\..\.venv\Scripts\python -m warehouse_to_store.story          # --candidates, --story OPTION:SKU

    # 7. The demo dial (under a second; only from the cache): site/src/data/scenarios/warehouse-to-store.json
    #    (under rule B site_demo.py writes that file from the Turkish one; this step would replace it)
    ..\..\.venv\Scripts\python scenarios.py

    # 8. Report (~2 min; the engine does not run, 33 runs from the cache; if conservation
    #    fails stdout is empty, exit 1)
    ..\..\.venv\Scripts\python report.py > output\report.txt

    # 9. Every number of the articles is in the report (exit 0; a few seconds)
    ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\replenishment\warehouse-to-store --report output\report.txt

The report also checks the demo file (the site's JSON = the report's combinations), so
`scenarios.py` runs before the report. `scenarios.py` writes HEAD's short SHA into the JSON
as `version`; run after a commit it changes only that field even if nothing else changed.
Two reports with the same input are byte for byte the same. Every finished engine run and
preparation step is written to `output/progress.jsonl`.

Tests:

- `..\..\.venv\Scripts\python -m pytest -q -m "not data and not parity"` (~10 min: toy
  fixtures and engine runs in the SMALL world, the demo file against the Turkish one; no full
  data). Plain `pytest -q` (the `addopts` default) also leaves out the parity tests; a bare
  `-m "not data"` replaces that default and runs the SMALL-world parity too.
- `-m data` needs the real English v4 file (3 tests, ~8 min, peak ~10 GB: the equivalence
  test runs `lumoda_unconstrained` FULL or reads it from the cache and compares it with
  the published tables; path 0's LightGBM is trained again in a temporary folder).
- `-m parity tests\test_parity_small.py`: the SMALL-world parity (required, rule B; below).
- `-m parity tests\test_parity.py`: an English full run against the Turkish run (optional
  under rule B; below); every test skips without its outputs and names the missing file.

`tests/conftest.py`'s `TEMP_V2` (the temporary skip list left from v2) is empty and may
only shrink (`tests/test_skeleton.py`).

## The engine boundary

The generator speaks Turkish. `warehouse_to_store/engine.py` is its only door (a copy of the
RPT case's `repeat_order/engine.py`, Ruling R1): it relabels the generator's world, the
decision-morning view it shows a policy and the tables of a run into English through the
glossary. An English policy is wrapped so the engine calls it with its Turkish view and the
policy sees the English `View` and `World`; Lumoda's own rules (`engine.lumoda`) are wrapped
the other way. The engine's field names are the RPT port's (`glossary/library.tsv`, kind
`rpt_engine`); this case adds the outlet transfer request (`engine.Transfers`: `source`,
`destination`, `sku`, `units`; the generator's `Transferler`, field by field, the same
arrays) and the recorder (`engine.Recorder`: the log entry `day`, `args`, `output`; the log
table `day`, `arg0`…, `index`, `value`), kind `wts_engine`. The recorders of Lumoda's
initial allocation and outlet transfer are given to the policy with `attach` (Turkish
`baglan`); the run's logs are keyed `initial_allocation`, `outlet_transfer`,
`replenishment`.

## Canonical order

Some of the case's numbers depend on sort order: LightGBM bins its categorical features
(`line`, `category`, `store_type`) by their codes; the decision-time Simple estimate
(`snapshot`) sorts its daily table by (day, store, SKU); the story ladder breaks ties by
SKU; the report prints groups in sorted order and sums contributions over them. The
Turkish case sorts ids and labels as text; English ids and labels sort differently
(`ONL` against `S001`, colour codes inside option and SKU ids, `DC` against `DEPO`,
category labels, the report's group labels). Every such sort goes through
`retail_analytics.order` and `warehouse_to_store/ordering.py` (the RPT port's: `location`,
`store_name` and the pandas helpers); where a label is the case's own (priorities, the
report's diagnosis groups and slices, size classes) the module spells out the Turkish order
next to the key. `tests/test_ordering.py` proves the generic keys against the glossary.

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Engine runs | `output/runs/<name>_<key[:20]>` | `name`, `parameters` (canonical JSON), `initial_buy_ratio`, the `record` flag, the policy type and identity (the arm's `Settings`, the Lumoda rule it wraps, the LightGBM model's `model_to_string` digest, the Simple multipliers' content digest), demand and operations seeds, scale, number of days, `engine.code_digest` (`RUN_MODULES` + their shared closure + `perakende_veri/v4/**/*.py` + the relabelling glossary files), the v4 file's fingerprint (name, size, mtime), numpy / pandas / pyarrow / lightgbm / scikit-learn versions | a new key, a new run (the old one stays on disk) |
| LightGBM | `output/forecast/path<p>.json` + `path<p>_summary.json` | data identity (path 0: the published file's fingerprint; path p: the Lumoda run's key), `engine.code_digest`, `TRAINING_END`, parameters, scale | trained again (path 0 ~6 min, path p 5–27 min). Identity from content |
| Daily table | `output/daily.parquet` + `daily.source` | data identity, `snapshot.WINDOW`, the shared `prepare.py` + `stock.py` digest | built again (~8 min); only `rule_simple`'s multipliers read it (their content digest is in the run key) |
| Path DuckDB | `output/paths/path<p>/lumoda-v4.duckdb` + `.run` | the key of the path's Lumoda run | written again (~10–15 s) |
| Calibration | `output/calibration.json` | none (every `game calibration` rewrites it; runs from the cache) | the chosen values enter the arms' `Settings`, from there every run key |
| Game measurements | `output/game.json` | per record the run key + `measure_code` (the digest of `metrics.py` at import, `MEASURE_VERSION`, the reference cap, the window) | `game grid` re-measures a record that does not match (the run from the cache, ~20 s); the report refuses an old measurement |
| Paths | `output/paths.json` | per path `paths.code_digest` (run code digest, v4 fingerprint, `metrics.py` + `game.py` + `paths.py` digest) + the run keys | `paths` recomputes a path that does not match (25 runs from the cache, ~6.5 min) |
| Story input | `output/story_input/` (Parquet + `source.json`) | role → run name and key (must match `game.json`), window | `game story-input` rewrites it; `story` and the report refuse a key mismatch |
| Equality | `output/equality.json` | none | `game equality` rewrites it |

**What enters the run key is deliberately narrow.** `RUN_MODULES` = `engine`, `constants`,
`source`, `ledger`, `need`, `allocation`, `forecast`, `snapshot`, `policy`, `ordering`;
`RUN_EXCLUDED` = `metrics`, `game`, `paths`, `story`, `scenarios`, `calibration`. The case
root's `report*.py`, `scenarios.py` and the tests are outside too. Every module of
`warehouse_to_store/` is in one of the two lists (`tests/test_engine.py`). A measurement's
result enters a policy only through `parameters` / `Settings` (calibration, R5).

## Modules

| Module | Turkish | Job |
|---|---|---|
| `constants` | `sabitler` | Windows (`GAME_START`…`GAME_END`, `CAL_START`…`CAL_END`, `TRAINING_END`), loose share, picking costs, cap ratio, buy levels, cap multiples, number of paths, seed base |
| `engine` | `motor` | The generator's only door and the relabelling: `world(scale, initial_buy_ratio)`, `run(...)` → `Run` / lazy `RunRecord`, `Recorder` (initial allocation, outlet transfer), the run cache, `published_form`, `lumoda(...)` |
| `source` | `kaynak` | Reading the published v4 (the shared clean views), physical stores (Ali / Veli), daily sales and in-stock matrices; `CellMap` (cell ↔ store, option, SKU, line, size share) only from the world's public fields |
| `ledger` | `defter` | The shadow ledger: closed cartons per option, loose units per SKU; weekly `reconcile` with the gross flows, the invariant check, the reconciliation items |
| `need` | `ihtiyac` | Special-day factors, safety stock families (fixed, ros, statistical), the rule forecast (7 days over in-stock days × the week factor), store size shares, the split to sizes |
| `allocation` | `dagitim` | Constrained allocation: the mask, the loose stage (cap), the carton stage (A / B / C or none), priority (cover, need, equal, proportional) |
| `forecast` | `tahmin` | LightGBM: one global Poisson model, the offline and view paths with the same feature function, identity from content |
| `snapshot` | `anlik` | The in-engine decision-time Simple for `rule_simple` (a copy of RPT's `snapshot` / `censoring` parts) |
| `policy` | `politika` | `ARMS`: `lumoda`, `rule`, `rule_simple`, `forecast`, `forecast_floor`; `Settings`; `compare_with_shipments` |
| `calibration` | `kalibrasyon` | Family, pack rule and reference cap in the AW24 window; the run is injected (it does not see the engine) |
| `metrics` | `olcutler` | Run metrics (availability, loss, picking cost, fill, broken pairs, size deviation, days to sale, STR, DC-empty loss share), line breakdown, conservation checks |
| `game` | `oyun` | CLI: `preparation`, `calibration`, `grid`, `equality`, `story-input`; `GRID`, the reference point, `run_one` |
| `paths` | `yollar` | 5 demand paths, decomposition (forecast / policy effect), "on how many paths ahead"; `output/paths.json` |
| `story` | `hikaye_sec` | The scene ladder, the store table, the empty-shelf example; `output/story.json` |
| `ordering` | — | The case's canonical sort keys and helpers (above) |
| `report.py`, `report_b.py` | `rapor.py`, `rapor_b.py` | Every published number; `report_b` reads its inputs from the cache |
| `scenarios.py` | `senaryolar.py` | The demo dial's JSON (27 combinations, only from the cache) |
| `site_demo.py` | — (new) | Rule B: the site's demo dial from the Turkish site's file, translated |

Names follow the glossary: the case's own columns, keys, values, criteria, story and report
fields, demo measures and file names are in `glossary/library.tsv` (kinds `wts_*`, and
`measure` for the demo dial's measures); published columns in `glossary/columns.tsv`; the
hidden truth in `glossary/hidden.tsv`. Money is TRY.

## SMALL-world parity (rule B)

`tests/test_parity_small.py` (`-m parity`) starts `tests/parity/small_tr.py` with the Turkish
case's venv (`vakalar\replenishment\.venv`, from the Turkish case directory, so `rapor.py`,
`rapor_b.py` and `senaryolar.py` import; the Turkish `cikti\` is not touched) and
`tests/parity/small_en.py` with this repo's, side by side. Both run the same slice on the
generator's SMALL world (21 stores, 1,553 SKUs, the calendar to 2026-01-01, the game window
AW25's 18 Mondays as in the FULL run):

| Step | What runs |
|---|---|
| preparation | path 0's `lumoda_unconstrained` (Lumoda + recorders), its published form as the path's DuckDB, LightGBM with the real parameters, the daily table, `rule_simple`'s multipliers |
| calibration | the reference cap from that DuckDB, `calibrate` (18 runs in the AW24 window) |
| grid | equivalence, the 9 rule arms of the demo block (3 buy levels × 3 caps), the whole sweep (20 runs), the scarcity decision |
| paths | `paths.run(n=2)`: path 0 from the grid, path 1 (Lumoda, DuckDB, LightGBM, 4 arms) |
| equality, story | the offline ↔ view check; `write_story_input`; `story.main` (the ladder's first place: the default choice is a FULL-world SKU) |
| report | `report_b.prepare` on the SMALL world, then every section of `report.py` one by one (DEMO has no input: the demo block's 18 forecast runs are not in the slice) |

Compared exactly, through the glossary: every JSON output (calibration, game: every metric
and line breakdown of the 30 grid runs, paths, equality, story, story input source, both
forecasters' summaries); both LightGBM model texts line by line; the story input and path 0's
daily table row by row; for all 35 runs every log (Lumoda's recorders, Lumoda's requests or
the arm's decisions, targets and shadow ledger) and the shipment table (rows, kinds, the
English of every string value, a SHA-256 of the content); and the report sections line by
line (the same numbers in the same order; the same sections stop; the conservation checks
hold or fail alike). ~20 min cold, peak ~1.4 GB per side; environment variables
`LUMODA_TR_WTS_CASE`, `LUMODA_TR_WTS_PYTHON`, `LUMODA_PARITY_DIR`, `LUMODA_PARITY_REUSE`.

## Parity with the Turkish full run (optional)

Under rule B the required parity is the SMALL-world one (above). `tests/test_parity.py`
(`pytest -m parity`) compares an English full run's outputs, if one is ever made, with the
Turkish run's (`vakalar/replenishment/cikti`, the run behind the six Turkish articles and the demo
dial): the report line by line (the same numbers in the same order in every line);
`game.json`, `calibration.json`, `paths.json`, `equality.json`, `story.json`, the story
input's `source.json`, the five forecaster summaries and the demo file against their
Turkish twins, key by key and value by value (run keys, code digests, file fingerprints and
a run's seconds skipped: identities and timings, not numbers of the case); each path's
LightGBM model text line by line (feature names and category labels through the glossary);
the story input and the daily table (69.4 M rows) row by row. Exact equality, no tolerance.
Environment variables: `LUMODA_TR_WTS_CASE`, `LUMODA_TR_WTS_OUTPUT`, `LUMODA_TR_SITE`.

## Principles, decisions, scenes, known limits

As in the Turkish README (`vakalar/replenishment/README.md`), unchanged by the port: no
leak (the decision modules `source`, `ledger`, `need`, `allocation`, `forecast`,
`snapshot`, `policy`, `calibration`, `story` import neither the generator, the engine nor
the referee and read only the `View` and the world's public fields; `tests/test_leak.py`);
no noise between arms; `lumoda_unconstrained` (Lumoda + recorders) reproduces the
published v4 exactly (`tests/test_equivalence.py`); the engine does not cut a constrained
arm's request (`compare_with_shipments` empty). Cartons are not opened at the store; the
ledger works from gross flows (R8, R10, R11); unconstrained calibration (R23, R25–R27); the
Lumoda baseline at the same constraint (R33); availability (R22) and the broken pair (R29)
as defined there; the scene ladder (R31, R32): MDL0639-BGE-XL Ruffle Blouse Beige XL on
the game's 4th Monday (alternative MDL0646-KHK-L, Blazer Khaki L, on the 10th:
`python -m warehouse_to_store.story --story MDL0646-KHK:MDL0646-KHK-L`, then 8–9).
