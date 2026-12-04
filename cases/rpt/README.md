# RPT — repeat orders

The repeat-order (RPT) case on the English Lumoda v4 data and the v4 engine. Every number
of the series `/rpt/repeat-order/` (6 articles) comes from here, from `output/report.txt`.
Ported from the Turkish edition's `vakalar/rpt` (package `rpt`); every number equals the
Turkish run's, and `tests/test_parity.py` proves it.

RPT here is **a repeat production order to the supplier**; it is not replenishment from
the DC to the stores. The season's initial buy and initial allocation are taken from the
data as they are; they are not the subject of this case.

## Setup

```powershell
cd cases\rpt
..\..\.venv\Scripts\python -m pip install -e ..\shared            # retail_analytics (Simple, referee, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data           # retail_lab_data + the pinned generator perakende_veri
..\..\.venv\Scripts\python -m pip install -e ".[dev]"
```

Data: the English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`). The referee
cache is the shared library's (`cases/shared/output/referee/`, `python -m
retail_analytics.referee`).

## Running

Every command from `cases\rpt`, with the repo venv.

- **Console:** `set PYTHONIOENCODING=utf-8` on Windows.
- **Sequential:** the run cache is not safe for concurrent writes. Do not run two of the
  commands below (report and tests included) at the same time.
- **Keep the machine awake:** the game and the paths take hours; sleep interrupts a run (it
  resumes from the cache, but a half-done run starts again).
- **Resources:** peak memory ~10 GB (a FULL run 7–10 GB), disk ~15 GB (`output/`: ~150 MB
  per run in the run cache; per path a DuckDB + daily table ~0.5 GB; the daily table
  250 MB).

Order and times:

    # 1. The shared daily table (~4–7 min; curve, layers, candidates and learning read it)
    ..\..\.venv\Scripts\python -m repeat_order.prepare           # output/daily.parquet

    # 2. The referee cache (for the report only: the published world's true demand)
    cd ..\shared && ..\..\.venv\Scripts\python -m retail_analytics.referee && cd ..\rpt

    # 3. Game and paths (together ~4.5 h; 42 FULL runs, ~3–5 min a run, learning
    #    7–11 min per path; paths p > 0 build their own DuckDB and daily table)
    ..\..\.venv\Scripts\python -m repeat_order.game              # path 0: preparation, SS24 choice, 14 arms; output/game.json
    ..\..\.venv\Scripts\python -m repeat_order.paths             # 5 demand paths, 5 arms each (Banu a and b); output/paths.json

    # 4. Report (~7 min; 18 game runs from the cache; stderr must say "18/18 runs read from the cache")
    ..\..\.venv\Scripts\python report.py > output\report.txt

    # 5. Every number of the articles is in the report (exit 0)
    ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\rpt\repeat-order --report output\report.txt

If the report's conservation checks fail it prints nothing to stdout (exit 1). Two runs
with the same input are byte for byte the same. Every finished engine run is written to
`output/progress.jsonl`.

Tests: `..\..\.venv\Scripts\python -m pytest -q -m "not data"` (~4 min); `-m data` needs
the real v4 file, the daily table and the run cache; `-m parity` compares this case's
outputs with the Turkish run's (below).

## The engine boundary

The generator speaks Turkish. `repeat_order/engine.py` is its only door: it relabels the
generator's world, the decision-morning view it shows a policy and the tables of a run
into English through the glossary (`glossary/columns.tsv`, `values.tsv`,
`value_columns.tsv`, `codes.tsv`, `names.tsv`, `hidden.tsv`). An English policy is wrapped
so the engine calls it with its Turkish view and the policy sees the English `View`
(`engine.VIEW_FIELDS`, open orders `ORDER_FIELDS`) and `World` (`WORLD_FIELDS`,
`OPTION_FIELDS`, `CALENDAR_FIELDS`); Lumoda's own rules (`engine.lumoda`) are wrapped the
other way. The engine's own field names are recorded in `glossary/library.tsv` (kind
`rpt_engine`). A translated categorical keeps its codes and category order; the Turkish
categories are sorted, so the English ones come in canonical order. The publishing step
that dirties a path's tables (`published_form`) works on the generator's names: the three
tables it touches go back to Turkish and come out relabelled again.

## Canonical order

The case's numbers depend on sort order in places: LightGBM bags the candidate rows by
position, season totals are float sums over option rows, first alarms and store rankings
break ties by id or name. The Turkish case sorts ids and labels as text; English ids sort
differently (colour codes, `S…` against `ONL`, the DC against store ids, `Istanbul`
against `İstanbul`). Every such sort goes through `retail_analytics.order` and this
case's `repeat_order/ordering.py` (`location`: the DC first, then store ids;
`store_name`: by city in canonical order). `tests/test_ordering.py` proves each key
reproduces the Turkish order.

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Daily table | `output/daily.parquet` + `source.json` (also in every path's folder) | the v4 file (path, size, mtime), window, `prepare.code_digest` (prepare.py + its shared import closure) | `prepare` deletes the multipliers, rebuilds the table beside it; if the content is byte for byte the same the old file and its mtime are kept (`daily_sha256`) |
| Decision-time multipliers | `output/multipliers_<closed seasons>.pkl` | the set of closed seasons; newer than the daily table | deleted when the daily table is rebuilt |
| Engine runs | `output/runs/<name>_<key>` | name, parameters, policy identity (the content digests of what is learnt included), seeds, scale, `engine.code_digest` (`RUN_MODULES` + their shared closure + `perakende_veri/v4` + the relabelling glossary files), v4 fingerprint, library versions | a new key, a new run (the old one stays on disk) |
| Learning | `output/paths/path<p>/learning.pkl` | the path, size, mtime of the DuckDB and the daily table, `engine.code_digest`, the prepare.py digest, the Lumoda run's key | learnt again (7–11 min); learn in a clean process (see the Turkish README on pickle identity) |
| Path DuckDB | `output/paths/path<p>/lumoda-v4.duckdb` + `.run` | the Lumoda run's key | written again |
| Candidate validation | `output/paths/path0/no_rpt/validation.parquet` + `.key` | the no_rpt run's key, the learnt identity, `engine.code_digest` | built again |
| Paths | `output/paths.json` | per path `paths.code_digest` + the keys of the runs used | a path whose code does not match is computed again (runs from the cache) |
| Game summary | `output/game.json` | none (every `repeat_order.game` writes it) | the report compares the chosen rule with it |
| Referee | `cases/shared/output/referee/` | the shared library's rule | `retail_analytics.referee` |

**What enters the run key is deliberately narrow (Ruling R3):** `report*.py`, `metrics`,
`story*`, `paths`, `prepare` and the tests are not in the run code digest; changing them
does not invalidate the 4.5-hour grid. Every module of `repeat_order/` is in one of two
lists (`engine.RUN_MODULES` / `engine.RUN_EXCLUDED`; `tests/test_engine.py`). Every
parameter that changes a policy's behaviour and that the object does not declare must go
into `parameters`.

## Scenes

`story_select` picks two scenes with a ladder (spec §6; the report's STORY section prints
the funnel):

- **Hit (articles 1–5):** MDL0548-NVY Suede Jacket Navy (Corlu Giyim, Domestic, RPT 5
  weeks, MOQ 300; the third wave of spring-summer). The ladder's first candidate, nothing
  relaxed.
- **Late (articles 5–6):** MDL0579-BLK Woven Belt Black (Tiruppur Ganga Textiles, India,
  RPT 14 weeks, MOQ 600). Ruling R9: Banu's RPT must be worse on that option than no RPT;
  the only criterion relaxed is Banu's trigger week (Monday 4).

Alternatives: `report.py --story MDL0560-BGE:MDL0579-BLK` (hit: Midi Skirt Beige) or
`--story MDL0548-NVY:MDL0609-NVY` (late: Backpack Navy).

## Modules

| Module | Turkish | Job |
|---|---|---|
| `source` | `kaynak` | the v4 DuckDB tables through the shared views (clean sales, phantom-free assortment); cell-week and option-week panels (online sales enter the STR, DC stock filtered to Mondays); `before_date` cuts to the decision morning; `past_seasons` |
| `engine` | `motor` | the generator's only door and the relabelling (above). `world()`, `policy_view(world)` (the plan, initial buy, supplier fields Lumoda sees), `run(...)` → `Run` / `RunRecord` (the 18 clean tables + the cell-day hidden truth; `lazy=True` reads tables from disk on demand); the run cache. The decision modules do not import it (`tests/test_leak.py`) |
| `policy_info` | `bilgi` | the `PolicyInfo` data type |
| `prepare` | `hazirla` | `output/daily.parquet` (2023–2025 daily table); `pool_daily`; `multipliers` (decision-time, cached per set of closed seasons); `code_digest` |
| `curve` | `egri` | the life-cycle curve's shape (cumulative share) from past seasons: raw, adjusted (sales + decision-time Simple loss), true (comparison only) |
| `censoring` | `sansur` | `decision_demand(daily, t, multipliers, pool)`: cell-day demand with the decision-time Simple (pure; the same on the table path and inside the engine); the four layers a–d; error tables |
| `story`, `story_select` | `hikaye`, `hikaye_sec` | store tables, RPT fate (FIFO); the scene ladder (`--story` forces it) |
| `snapshot` | `anlik` | the in-engine twin: the shared daily table and the decision-morning state from the engine's view (R5) |
| `allocation` | `dagitim` | `RULES` a/b/c/d: the v4 replenishment hook (a Lumoda · b in-stock-day rate · c relaunch · d c + 30% hold-back); it touches only game options whose RPT has arrived |
| `quantity` | `miktar` | Banu 50% · FRR · newsvendor (MOQ gate); uncertainty (μ, σ) against the demand filled with Simple in past seasons; the markdown price expectation from past seasons |
| `candidate` | `aday` | decision rows, features, two labels ((i) true demand, (ii) filled with Simple), rule / logistic / LightGBM (past seasons only), TRY evaluation |
| `policy` | `politika` | `ARMS`: `no_rpt`, `current` (v4 `LumodaRPT`), `frr`, `recommend`; the offline learning `Learnt` (identity from content) |
| `oracle` | `kahin` | `Oracle`: the arm that knows the run's demand (R7); `policy` does not import it |
| `game` | `oyun` | `preparation(path)` (realised history + learning), `allocation_choice` (SS24), `all_arms`, `summary_table`, `validation_rows` |
| `metrics` | `olcutler` | option-level metrics: profit, recovered loss (permanent / substituted), wasted RPT, false alarm; `true_daily` |
| `paths` | `yollar` | 5 demand paths (path 0 published), learning + arms on each; `output/paths.json` |
| `ordering` | — | the case's canonical sort keys and helpers (above) |
| `report.py`, `report_b.py` | `rapor.py`, `rapor_b.py` | every published number (STORY · DECISION · CENSORING · CANDIDATE · QUANTITY · RESULT · PATHS · NARRATIVE ASSUMPTIONS · CONSERVATION); the referee only here |

Names follow the glossary: the case's own columns, keys, values, criteria, modules and
engine fields are in `glossary/library.tsv` (kinds `rpt_*`); published columns in
`glossary/columns.tsv`; the hidden truth in `glossary/hidden.tsv`. The formula symbols
(x, D, L, Q1, W, B, p, c, ip, h) are the same in both editions. Money is TRY.

## Parity

`tests/test_parity.py` (`pytest -m parity`) compares this case's outputs with the Turkish
run's (`vakalar/rpt/cikti`, the run behind the six Turkish articles): the report line by
line (the same numbers in the same order in every line), `game.json` against
`oyun.json` and `paths.json` against `yollar.json` value by value, the daily table row by
row against `gunluk.parquet`, path 0's learning against `ogrenme.pkl`. Exact equality, no
tolerance. Environment variables: `LUMODA_TR_RPT_CASE`, `LUMODA_TR_RPT_OUTPUT`,
`LUMODA_TR_RPT_PYTHON`, `LUMODA_PARITY_DIR`.

## Principles, game set-up, definitions, known limits

As in the Turkish README (`vakalar/rpt/README.md`), unchanged by the port: the information
comes from this season; no leak (game seasons AW24 and SS25, learning only from seasons
closed before them, the decision date `t` reads nothing after `t`); the estimate is the
input, the hidden truth the measure; the plan is not hidden; the arms touch only the game
seasons' Collection options; no noise between arms; `current` + rule a is the run that
produces the published v4; the allocation rule is chosen once in SS24 (b); valuation =
realised revenue − (initial buy + RPT − quality rejection) × cost, stock left at the end
0 TRY; hit = true / plan ≥ 1.5; RPT fate by FIFO.
