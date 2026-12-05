# Broken-size transfer (consolidation)

The broken-size transfer case on the English Lumoda v4 data and the v4 engine (stage "Store-to-store
transfers", series Broken-size transfer): towards the end of the season, gather the sizes left in broken size
runs before the markdown and measure, with the same goods and the same markdown, how far that cuts broken
sizes, how much of what moves turns into sales, and whether it earns its cost; compare the expert's rule, a
free and a set-bound optimisation and an oracle fed the true demand against the path's Lumoda run. Ported from
the Turkish edition's `vakalar/kiriklik` (package `kiriklik`). Design: the Turkish edition's
`docs/superpowers/specs/2026-10-25-kiriklik-transferi-design.md` (`docs/` is a separate repository; the
departures made in implementation are in spec §8 and in the Rulings of the SDD log, R-PF1–R-PF4 and R1–R38).

Every number of the site's two series (Transfer: `/transfer/broken-size-transfer/`, 6 articles; Business
intelligence: `/business-intelligence/broken-sizes-and-slow-moving-stock/`, 2 concept articles) and of the
demo dial (`site/src/data/scenarios/broken-size-transfer.json`) comes from the case's report; under rule B
that is the Turkish full run's `rapor.txt` (below). This file gives no numbers: the results are in the report
and are referred to below by the section they sit in. Reading order: Rule B → Setup → Tests → Running →
Simulation and caches → Definitions → Arms → Results → Lock → Limits → Files → Names → English differences →
Parity.

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English full run**
(47 FULL runs, hours). Instead:

1. **The code is proven equal on the SMALL world and on the fake report** (below, "Parity"): the Turkish case
   and this one run the whole pipeline on the generator's SMALL world and their reports on the same fake
   inputs, and the parity tests (`pytest -m parity`) compare what both write, exactly, through the glossary.
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\kiriklik\cikti\rapor.txt`. It is there: the Turkish `cikti\` on this
   machine is a backup of the run's outputs (2026-12-03: the report, `oyun.json`, `analiz.json`,
   `hikaye.json`, the plans and the logs; not the run cache), and its `YEDEK-NOTU.md` records the Turkish number
   check passing both series against it. Once the English articles are written, the shared number check in its
   Turkish-report mode checks them (the report's `1.234,5` is matched to the article's `1,234.5` digit for
   digit; both must exit 0):

       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\transfer\broken-size-transfer --report C:\Claude\perakendeanalitigi\vakalar\kiriklik\cikti\rapor.txt --report-format tr
       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\business-intelligence\broken-sizes-and-slow-moving-stock --report C:\Claude\perakendeanalitigi\vakalar\kiriklik\cikti\rapor.txt --report-format tr

   A Turkish article figure the report does not back is stale: the report wins, and the difference goes into
   `docs/STATUS.md`.
3. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/kiriklik-transferi.json` (`LUMODA_TR_SCENARIOS` overrides the folder) and writes
   `site/src/data/scenarios/broken-size-transfer.json` in the form `scenarios.py` writes: names through the
   glossary (parameters kind `bs_scenario`: `arm`, `cost_package`, `season`; values `bs_value`; cards
   `measure`: `net_gap_mtry`, `broken_size_gap`, `received_sold_pct`, `incremental_sales_pct`), labels from
   this case's code (`scenarios.PARAMETERS`), run names as `scenarios.run_name` writes them (`kural_AW24` →
   `rule_AW24`), numbers untouched, `version` the Turkish file's, marked as the Turkish edition's.
   `tests/test_site_demo.py` checks every numeric leaf against the Turkish file's (value, type, order: 27
   combinations × 4 cards), the form, the names and that the file is fresh. The series' `demo` flag
   (`site/src/content/series/transfer/broken-size-transfer.md`, now `false`) is the owner's to set.

       ..\..\.venv\Scripts\python site_demo.py

## Setup

Python 3.12 (the pinned `numpy` and `scipy` versions, `report.py`'s f-strings); the repo venv is 3.12.

```powershell
cd cases\broken-sizes
..\..\.venv\Scripts\python -m pip install -e ..\shared                         # retail_analytics (source, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data                        # retail_lab_data + the pinned generator (referee and simulation only)
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation   # Initial allocation's engine and helpers
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\store-clustering
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\markdown-calendar    # forecast: the Markdown calendar's learning module
..\..\.venv\Scripts\python -m pip install -e ".[dev]"                          # this package, PuLP 3.3.2, pytest
```

The library versions are the repo venv's, shared with the Markdown calendar case (and so with Initial
allocation); the caps are in `pyproject.toml` (lightgbm < 4.6, scikit-learn < 1.8). They are in the run cache
key (numpy, pandas, pyarrow, duckdb, lightgbm, scikit-learn): change one and every run is simulated again.
`pulp` is for the optimisation arms only (the same version as the Block transfer case) and is in the plan key
(CBC's solution depends on the version). `initial-allocation`, `store-clustering` and `markdown-calendar` go in
with `--no-deps`; no version may change. The repo venv does not carry the Turkish pins (DuckDB 2.0.1 against
1.5.6, numpy 2.5.5 against 2.5.4, pyarrow 26.0.1 against 26.0.0): that changes the cache keys, and parity is
what shows it changes no number.

**Data.** The English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`). If it is missing, build it from
`data/` (`retail_lab_data.build_tr`, then `retail_lab_data.relabel`; `data/README.md`). A `git worktree` has no
`data/output`: point `LUMODA_V4_DB` at the file in the main working copy. The grid runs from start to finish
with the same `LUMODA_V4_DB`. Tests marked `data` skip without the file.

## Tests

Commands from `cases\broken-sizes` with the repo venv; in a Windows console `set PYTHONIOENCODING=utf-8`.

    ..\..\.venv\Scripts\python -m pytest tests -q                                 # default: everything but parity
    ..\..\.venv\Scripts\python -m pytest tests -q -m "not data and not parity"    # quick suite: toy fixtures
    ..\..\.venv\Scripts\python -m pytest tests -q -m data                         # needs the English v4
    ..\..\.venv\Scripts\python -m pytest tests -q -m "data and slow"              # FULL equivalence
    ..\..\.venv\Scripts\python -m pytest tests -q -m parity                       # parity (rule B; below)

A `-m` on the command line replaces the default `-m 'not parity'` (`pyproject.toml`), hence `and not parity`
in the quick suite. `test_equivalence_full` (`tests/test_simulation.py`) is marked `data` and `slow`: it runs
path 0's Lumoda run at FULL scale (~4 min, ~8 GB) and compares it with the published v4 table by table (the
row counts of the 18 tables and Σ sales units); it is skipped by default and runs only if the `-m` expression
names `slow` (`tests/conftest.py`). The lock on the decision modules is in `tests/test_leak.py` (below, Lock).

## Running

**Under rule B these FULL steps are optional** (owner's decision, 2026-12-04: full runs cost hours per
series): the articles' numbers come from the Turkish run's report, the site's demo file from `site_demo.py`,
and the code is shown equal by parity. The commands stand for an English full run, should one be made. Times,
memory and disk are the Turkish edition's, measured on this machine; the English cache keys hash English
names and code, so nothing comes from the Turkish cache.

Commands from `cases\broken-sizes`, in this order; in a Windows console `set PYTHONIOENCODING=utf-8`. FULL
runs go one after another in the background; an interrupted grid resumes from the cache. The grid is 47 FULL
runs (Lumoda 5, eight arm runs on path 0, ablation 2, 32 for paths 1–4).

    # 1. grid: Lumoda, the plans and the arm runs (no measurement)
    ..\..\.venv\Scripts\python -m broken_sizes.game grid --block path0       # Lumoda + {rule, opt, opt_set, oracle} × 2 seasons
    ..\..\.venv\Scripts\python -m broken_sizes.game grid --block ablation    # rule_28 × 2 seasons (path 0)
    ..\..\.venv\Scripts\python -m broken_sizes.game grid --block paths       # paths 1–4: Lumoda + 8 arm runs; --path P for one path
    # 2. measurement: every cached run measured with today's measurement code; no runs, no plans
    ..\..\.venv\Scripts\python -m broken_sizes.game measure                  # --force: measure again even with the same code
    # 3. the run-free data analysis (DATA, BROKEN SIZES, SLOW STOCK, ELIGIBILITY): output/analysis.json
    ..\..\.venv\Scripts\python analysis.py
    # 4. the story scene: output/story.json
    ..\..\.venv\Scripts\python -m broken_sizes.story
    # 5. demo file: site/src/data/scenarios/broken-size-transfer.json (under rule B site_demo.py writes it)
    ..\..\.venv\Scripts\python scenarios.py
    # 6. report: every number of the articles
    ..\..\.venv\Scripts\python report.py > output\report.txt

To build the plans in a separate process from the grid (no simulation; the path's Lumoda run must be in the
cache, so after the grid's Lumoda step; otherwise `ValueError`):

    ..\..\.venv\Scripts\python -m broken_sizes.game plans --block path0
    ..\..\.venv\Scripts\python -m broken_sizes.game plans --block paths --path 2    # --path P for one path

`--block all` runs the three blocks in turn. A path's plans are built first (`opt`, `opt_set` and `oracle`
each solve an optimisation), then its arm runs go one after another; a plan already in the plan cache is not
built again. Path p > 0's plan depends on that path's Lumoda run, so the Lumoda run is in the cache before the
plans (`grid` runs it too).

**Memory and disk (measured on this machine, Turkish edition).** A FULL run ~7.4 GB; building the plans (path
p's learning step included) peaks at ~12.5 GB for the process (`process_peak_gb` in `output/progress.jsonl`).
Path p's plan reads the published form of that path's Lumoda run from a temporary DuckDB file (in `%TEMP%`; a
process killed hard may leave it behind). Disk: with 46 runs done `output/runs/` ~6.6 GB, the learning cache
`output/learning/` ~1.8 GB.

**Two processes never write to the same cache.** Every `game` run deletes the `.writing-*` folders in
`output/runs/` left from before its own process (Initial allocation's engine, `_delete_leftovers`: every
`*.writing-*` folder older than the process start). Parallel processes are therefore started at the same
moment; while another run is being written no new `game` process (measurement or a SMALL grid included) is
started, as it could delete the run being written. Run SMALL trials with a separate `cache`
(`game.Setup(cache=...)`) or after the grid has finished.

**SMALL scale** (development): `game plans|grid|measure --scale SMALL`, `python -m broken_sizes.story --scale
SMALL`, `scenarios.py --small`, `report.py --small` (outputs in `output/small/`; the report is always a draft
and can be no article's source). `analysis.py` has no SMALL form: it reads the published v4 and depends on no
run; in a SMALL report the analysis sections are missing.

**The report** (`report.py`) reads no data and runs no simulation: it prints `game.json`, `analysis.json`,
`story.json` and the demo file. If an input is missing or stale, or a conservation check fails, stdout stays
empty, the message goes to stderr, exit 1. Stale means: a grid run is not in `game.json`, is invalid, or was
not measured with today's measurement code; the run's cache was not run with today's case and Initial
allocation code, the v4 fingerprint, the library versions; its plan was not built with today's decision code;
`analysis.json` or `story.json` was not written with today's code; the demo file is not equal to
`scenarios.build()`. `report.py --draft` skips the sections that rely on a missing input (exit 2; it can be no
article's source). `analysis.py`, `report.py`, `scenarios.py` and `site_demo.py` stay at the case root, outside
the package: inside it, the classification and lock tests would require them to be measurement modules.

Number check of an English full run (after the articles are written; both must exit 0):

    ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\transfer\broken-size-transfer --report output\report.txt
    ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\business-intelligence\broken-sizes-and-slow-moving-stock --report output\report.txt

The check tests that a number appears in the report, not what it means: if the same figure appears in the
report in another context, the check passes. Numbers that appear in more than one place (such as the
decomposition's components) are compared by hand with the report's section.

## Simulation and caches

**Run** (`broken_sizes.simulation.run`): Initial allocation's engine steps with this case's hooks.

- **The plan is made at the decision moment, offline.** Up to the decision day every arm's world is exactly
  the path's Lumoda run; the plan is computed from that run's tables in published form, cut before the
  decision day (the decision day's Monday stock snapshot included, that day's sales excluded). On path 0 that
  is the published v4, on path p > 0 the published form of that path's Lumoda run (a temporary DuckDB). The
  plan is injected into the `manual_transfer` hook (`policy.BrokenTransfer`): on the decision day first the
  plan's rows, then Lumoda's manual transfers.
- **The same goods.** In every arm the RPT and markdown hooks replay the recorded decisions of the same path's
  Lumoda run (`initial_allocation.policy.ScheduledRPT`, `ScheduledMarkdown`). Replenishment and Lumoda's
  manual transfer stay reactive. Conservation (`metrics.conservation`: `before_identical`, `rpt_identical`,
  `price_identical`, `orders_identical`, `plan_not_cut`) checks this on the outcome; a run that fails it is
  `valid: false`, is not measured, and the report refuses it.
- **One test season per run.** An arm run decides in AW24 or SS25, and the other season is Lumoda's; the
  two-season total is the sum of two runs. At the end of winter the two seasons leak into each other in the
  same groups through substitution and manual transfers; changing both in one run would blur the season
  difference.
- **Continuous supply.** The Basic/NOS continuous supply orders arise inside the engine from the chain's sales
  and no hook can replay them: they stay reactive and their difference is printed under SIDE EFFECTS; the
  supply of the test scope (Collection) stays identical (R25).

**Run cache** `output/runs/<name>_<key[:20]>`. The key (`simulation.prepare`): name, parameters (`season`,
`arm`, `path`), the type and identity of the injected hooks, seeds, scale, Initial allocation's code digest,
the v4 fingerprint, library versions and `case`: the content digest of this package's `SIMULATION_MODULES`
(`__init__`, `policy`, `simulation`) and their shared package closure. **The plan's identity is in the key**
(`BrokenTransfer.parameters()`: `plan` and `decision_day`). The bytes of the decision modules (`constants`,
`ordering`, `source`, `measures`, `eligibility`, `forecast`, `rule`, `model`, `plan`) are not in the key: a
code change re-keys a run only if it changes the plan's content. Arms whose plan comes out the same (e.g.
`rule`) come from the cache; those whose plan changes are simulated again.

**Plan cache** `output/plans/<arm>_<season>_p<path>_<key[:20]>.{parquet,json}`. The key: arm, season, path,
scale, the key of the path's Lumoda run, **the code digest of the decision closure** (the case's decision
modules, the `markdown_calendar` package's `learning` / `source` / `constants` / `ordering` modules, the shared
modules they import; for `oracle` also `referee.py`), the PuLP version and the source of the `game.py`
functions that shape the plan, **`DECISION_FUNCTIONS`** (`_compute_plan`, `build_plan`, `_input`,
`oracle_price_check`, `decision_database`, `PathInputs._connection`, `PathInputs.decision_input`,
`PathInputs.learnt`, `PathInputs.demand`). The decision closure covers every piece of code that could change a
decision; code that changes only the measurement or the report is outside it.

**`game.py` does not change while a process is running.** The source of `DECISION_FUNCTIONS` is read with
`inspect.getsource`, that is from the file on disk while the process runs. A single line added to or deleted
from `game.py` shifts the function source seen by a running process that read the file at the start and
computes a plan key later: the plans the same process builds at its start and at its end are written under
different keys, and a partial grid splits across two keys. While the grid is running, a measurement or report
fix therefore goes into `metrics.py`, `story.py` or `report.py`, not `game.py` (R38).

**Measurement cache.** The measurement is recomputed from the run cache; a `game.json` record is not measured
again if the run key, the Lumoda key, the plan identity and the measurement code (`game.MEASURE_DIGEST`:
`metrics.py` and the case modules it imports, `MEASURE_FUNCTIONS`, `MEASURE_VERSION`) are the same. A fix that
changes the measurement does not re-simulate the runs; it needs `game measure`; for a fix outside this scope
that changes the measurement, `MEASURE_VERSION` goes up by one. A skipped run's old record is replaced with
`valid: false`, so an old measurement never looks valid (R24). On re-measurement the last bits of TRY totals
may move with DuckDB's parallel sum (R26); the report prints two decimals. `analysis.json` and `story.json`
carry their own code digests.

**Learning cache** `output/learning/`: the Markdown calendar's tested learning module
(`markdown_calendar.learning`, R8) learns once per path and season, keyed by the source identity (path 0 the
published file, path p that path's Lumoda run) and the code digest.

## Definitions

The detail is in the module notes (`broken_sizes/measures.py`, `metrics.py`, `eligibility.py`, `analysis.py`);
here, the names the report uses.

- **Size ratio.** The single standard pack of every five-size set is 1-2-2-1-1; One Size (accessories) is a
  single size, has no broken-size rate and is out of scope.
- **Broken size.** A size in the ratio with zero stock in the store. The word "broken" is kept for this
  alone.
- **Net broken-size rate** (the main measure): broken sizes ÷ number of sizes. **Broken pair**: a (store,
  option) pair with a net broken-size rate above zero.
- **Gross rate**: Σ max(0, ratio − stock) ÷ Σ ratio. The articles call this "missing units", not "broken"; a
  size below its ratio but not at zero enters the gross rate and leaves the net rate untouched. **Narrow
  broken** is Block transfer's definition: a middle size (size order 2–4) at zero.
- **Aggregate rates** are computed in aggregate over stocked pairs; a pair with zero stock enters no
  denominator. Emptying the donor can improve a rate artificially, so the broken pairs and broken sizes are
  printed as absolute counts beside the rates; the headline measure is the broken-size count.
- **Decomposition of the broken-size gap** (arm − Lumoda; the three components must add up to the gap):
  **common** the gap on pairs stocked in both runs; **sold out in the arm** the contribution of pairs stocked
  only in Lumoda (sold out in the arm), negative; **sold out in Lumoda** the contribution of pairs stocked only
  in the arm, positive.
- **Non-selling stock**: no sales in the last 28 days; **slow-moving stock**: between 1 and x sales in 28 days
  (x = 2 at option × store level, 1 at SKU level; the report prints x ∈ {1, 2, 3}). The two are separate
  classes and are defined only for a pair or cell on the shelf for at least 28 days (a shorter time on the
  shelf counts as `new`). The measure is units and cost value (R31). A pair's sales count every size of the
  option, a size that sold out within the window included; at SKU level the cell's own sales. The rate on the
  remaining sizes' sales alone is a separate, plainly named line of the report; broken and full pairs are not
  compared on it (R39).
- **Unfillable size and eligible receiver.** A SKU with zero DC stock and zero open orders due before the
  markdown at the decision moment is unfillable (replenishment cannot close it). A pair is an eligible receiver
  candidate if it is broken, all its broken sizes are unfillable, the option is Collection, and the store is
  physical (Mall/High Street), open and has no closure decided.
- **Snapshots** (four Monday stock snapshots, morning, before sales): `decision` (the decision morning),
  `after_arrival` (the first Monday from decision + 7), `before_markdown` (the last Monday before the markdown
  day), `before_exit` (exit − 7). **Scopes**: the receiver, donor and combined pairs of the transferred options
  (`transferred_receiver`, `transferred_donor`, `transferred`); the season's whole Collection stock (`all`).
- **Windows** (half-open): `full_price` [decision, markdown), `markdown` [markdown, exit), `outlet` [exit,
  exit + 84), `total` the union of the three. The two runs are identical before the decision, so the
  measurement starts on the decision day; a window or snapshot the run does not cover is `None`.
- **Route.** A distinct (donor, receiver) store pair, over all options: one carriage is paid even if the same
  pair carries many options. The decision (the optimisation's route variable) and the measurement use the same
  definition.
- **Field measure.** The share of the units received at the receiver that turn into sales: Σ min(the cell's
  sales after arrival, received) ÷ Σ received, to the markdown day (`field_to_markdown`) and to the exit
  (`field_to_exit`). It is the only measure visible in the field; it does not see the donor.
- **True effect** (in simulation only): the net units sold gap (arm − Lumoda) of the transferred options in
  every store and channel ÷ units moved; the units lost at the donor and gained at the receiver are separate
  lines. The gap between the field measure and the effect is that the field does not see the donor.
- **Money.** Revenue gap per window (full price, markdown, outlet); gross profit gap; transfer cost in three
  packages (low, medium, high: picking per unit, carriage per route, wear as a share of cost value); **net** =
  revenue gap (total) − cost. With the same goods the revenue gap is the contribution gap. The `opt` family
  decides with the medium package; the measurement prints all three.
- **Stock.** Left at exit (store and DC; units, list and cost value), sent to outlet, dead stock.
- **Plan.** Moves, units, routes, numbers of receivers and donors, completed sets, median units per route;
  where the goods come from (units taken from full sets, donor cells, cells emptied by giving); solver status
  and gap.
- **Side effects.** The replenishment and manual-transfer gaps, the unmet-demand gap, the off-test options'
  revenue gap, the continuous-order gap.
- **Forecast accuracy.** The forecast the arms see (`forecast.horizon_demand`) against the oracle's true
  demand: Σ demand, WAPE and bias; all cells and the optimisation's receiver cells separately.
- **Path.** Initial allocation's 5 demand paths: path 0 the published world, paths 1–4 another customer flow
  in the same world; on every path the plan is built from the published form of that path's Lumoda run.
- **The gap rule.** Gaps are taken from the printed two-decimal values; every one-decimal gap is the
  two-decimal one rounded half up, once. "Ahead on k/5 paths" is the sign of the gap per path.

## Arms

All decide on the same eligible set; cost enters only the optimisation's objective, and the measurement
applies it the same way to every arm.

| Arm | What | Paths |
|---|---|---|
| `lumoda` | no broken-size transfer (the baseline; path 0 = the published v4) | 0–4 |
| `rule` | the expert's rule: receiver = the eligible store that sold the option best in the season (score = the equal-weight mean of the ranks on season-to-date (STD), last 7, 14 and 28 days); donors are stores whose set of that option is already broken, the lowest score first; a receiver is either completed or left alone; a donor gives once per option; cost is not considered | 0–4 |
| `rule_28` | the same rule, scored on the last 28 days only (to separate out the censoring trap) | 0 |
| `opt` | every option in one integer program: the expected extra revenue of each unit moved − the sales lost at the donor − cost (medium package); no set condition, any store may donate | 0–4 |
| `opt_set` | `opt` + the rule's two conditions: the receiver's set is completed (every size ≥ 1), donors only broken pairs | 0–4 |
| `oracle` | `opt` fed the true base demand, the cell elasticity and the realised price path (`referee.oracle_input`) | 0–4 |

Solver: first the LP relaxation of the full program (a valid upper bound), then the integer program narrowed
to the routes the LP opens (CBC, serial, node limit, no time limit); under the set condition also a root-node
bound with cuts. The plan record carries the gap and the solver status, and the report prints them (R16, R18,
R19).

## Results

The numbers are in the report; this file gives none. The sections in order: DATA, BROKEN SIZES, SLOW STOCK,
ELIGIBILITY (run-free, `analysis.py`); PLAN; PATH 0; PATHS; DECOMPOSITION; SELL-THROUGH; MONEY; FORECAST; SIDE
EFFECTS; STORY; DEMO; CONSERVATION. Each headline question is a single report line (`QUESTION n · …`):
QUESTION 1, 5, 6 in SELL-THROUGH; QUESTION 2 in MONEY; QUESTION 3, 4, 7 in DECOMPOSITION; QUESTION 8 in STORY.
The causal expectations are `expectation (K13) …: HOLDS | DOES NOT HOLD` lines; only "a lower sell-through
than Block transfer" is not a report line, because the two series do not measure the same thing, so the
comparison is in the article. PATHS prints the sign and the median of the gap over the five paths. The
expectations that do not hold are stated in spec §8 and in the articles.

## Lock

The decision modules (`constants`, `ordering`, `source`, `measures`, `eligibility`, `forecast`, `rule`, `model`,
`plan`) import neither `perakende_veri`, nor `initial_allocation.engine` or `initial_allocation.policy`, nor
the measurement modules; they read neither the generator's hidden names (`lam`, `esneklik*`, `gercek*`,
`gizli_*`) nor their English faces (`truth*`, `elasticity*`, `cell_elasticity`, `hidden_*`), nor the `native`
door to the generator's objects, and use no dynamic import (`import_module`, `__import__`). Only the
measurement side touches the hidden truth: `referee` (the oracle's input) and `simulation`; `metrics` reads
only `unmet_demand` from the run's `truth` table. `policy` takes only the hook's type (`Transfers`) from
Initial allocation's English engine. Every module is in exactly one set (decision, simulation, measurement); a
closure lock also checks, in a fresh process, that importing every decision module loads neither the generator,
nor Initial allocation beyond its canonical order, nor the simulation and measurement modules. The AST lock,
the closure lock and the classification are in `tests/test_leak.py`.

## Limits

- **No display effect in this world.** Demand is per cell (store × SKU); a broken set does not lower the sales
  of the remaining sizes. The only harm of a broken size is the missing size's unmet demand (substitution to a
  neighbouring size, substitution within the subcategory). The argument that a broken set spoils the display is
  not measured; in a real chain the cost of broken sizes may be larger.
- **The forecast's substitution and life-cycle bias.** Published sales include sales that came through
  substitution; as sister products sell out, the demand shifting to the rest builds up in the life cycle and
  the curve falls more slowly than it should. Open data cannot separate this out, so it is not corrected; the
  FORECAST section prints the bias against the oracle's true demand. Cleaning promotion sales out of the base
  window was a separate error, not this limit, and was fixed (R33).
- **Solver.** The bound is the full program's LP relaxation (under the set condition also the root-node bound
  with cuts); the plan is the solution of a narrowed integer program. The articles say "at most x% from the
  optimum", not "optimal"; the narrowing can miss a route the LP did not open (the gap covers this).
- **The rule's donor gives once and the rule stops at the first skip.** A donor gives once per option (R6);
  once a receiver of an option cannot be completed, no later receiver can be, because the sizes that would
  complete it are used up at the donors (R5, B1). This is how the rule reads and where it naturally stops; do
  not say "a skipped receiver becomes a donor".
- **Continuous supply is reactive.** The Basic/NOS continuous supply orders arise inside the engine and cannot
  be replayed; the transfer's effect on these goods through substitution is printed under SIDE EFFECTS, and the
  Collection supply is kept identical (R25).
- **One decision per season.** The plan is built and applied once, on the decision day; no re-planning in the
  following weeks and no planned refill of the donor later (replenishment works reactively).
- **General redistribution.** The free optimisation need not complete a set and may take goods from full sets;
  it drifts away from broken-size transfer (R36). The comparison faithful to the user's definition is `rule` ↔
  `opt_set`.
- **One synthetic chain.** One chain, two test seasons, five paths; whether the results carry to another chain
  was not measured. A real chain has no referee: the oracle and the measures that rest on the hidden truth (the
  true effect, the loss at the donor) exist only in this case; in the field only a control group shows the
  donor's loss.

## Files

`broken_sizes/`: `constants`, `ordering` (canonical order; English only, below), `source` (the decision input
from the published tables), `measures` (broken-size and slow-stock measures), `eligibility` (unfillable size,
eligible receiver, need), `forecast` (cell horizon demand, learning), `rule`, `model` (optimisation), `plan`
(plain data), `policy` (the `BrokenTransfer` hook), `simulation` (run, cache, schedule), `referee` (the oracle's
input), `metrics` (measurement and conservation), `game` (plan cache, grid, measurement), `story` (the scene).
At the case root: `analysis.py` (run-free data analysis), `scenarios.py` (demo), `site_demo.py` (the demo under
rule B), `report.py`, `glossary_rows.tsv` (the case's names, staged until they are merged into
`glossary/library.tsv`). Tests in `tests/`; the fake report inputs in `tests/fake_report.py`; the parity
scripts and helpers in `tests/parity/`.

## Names

| English | Turkish |
|---|---|
| package `broken_sizes` | `kiriklik` |
| `constants`, `ordering`, `source`, `measures`, `eligibility`, `forecast`, `rule`, `model`, `plan` | `sabitler`, — (new, below), `kaynak`, `olcu`, `uygunluk`, `tahmin`, `kural`, `model`, `plan` |
| `policy`, `simulation`, `referee`, `metrics`, `game`, `story` | `politika`, `simulasyon`, `hakem`, `olcutler`, `oyun`, `hikaye` |
| `analysis.py`, `report.py`, `scenarios.py`, `site_demo.py` (new), `tests/fake_report.py`, `tests/test_leak.py` | `analiz.py`, `rapor.py`, `senaryolar.py`, —, `tests/sahte_rapor.py`, `tests/test_sizinti.py` |
| `output/` (`runs/`, `plans/`, `learning/`, `game.json`, `analysis.json`, `story.json`, `progress.jsonl`, `report.txt`, `small/`) | `cikti/` (`kosular/`, `planlar/`, `ogrenme/`, `oyun.json`, `analiz.json`, `hikaye.json`, `ilerleme.jsonl`, `rapor.txt`, `kucuk/`) |
| CLI `plans`, `grid`, `measure --force`, `--block`, `--path`, `--scale FULL\|SMALL`; `report.py --draft --small`; `scenarios.py --small` | `planlar`, `izgara`, `olc --zorla`, `--blok`, `--yol`, `--olcek TAM\|KUCUK`; `--taslak --kucuk`; `--kucuk` |
| blocks `path0`, `ablation`, `paths`, `all` | `yol0`, `ablasyon`, `yollar`, `hepsi` |
| arms `lumoda`, `rule`, `rule_28`, `opt`, `opt_set`, `oracle` | `lumoda`, `kural`, `kural_28`, `opt`, `opt_set`, `kahin` |
| runs `lumoda`, `rule_AW24`, `p2_oracle_SS25`, `p3_lumoda` | `lumoda`, `kural_AW24`, `y2_kahin_SS25`, `y3_lumoda` |
| snapshots `decision`, `after_arrival`, `before_markdown`, `before_exit`; scopes `transferred_receiver`, `transferred_donor`, `transferred`, `all`; windows `full_price`, `markdown`, `outlet`, `total` | `karar`, `varis_sonrasi`, `indirim_oncesi`, `cikis_oncesi`; `transfer_edilen_alici`, `transfer_edilen_verici`, `transfer_edilen`, `butun`; `tam`, `indirim`, `outlet`, `toplam` |
| conservation `before_identical`, `rpt_identical`, `price_identical`, `orders_identical`, `plan_not_cut`; `valid` | `oncesi_birebir`, `rpt_birebir`, `fiyat_birebir`, `siparis_birebir`, `plan_kesilmedi`; `gecerli` |
| `BrokenTransfer`, `TransferPlan`, `PathInputs`, `Setup`, `RunSpec`, `Prepared`, `DecisionInput`, `CostPackage`, `Missing` | `KirikTransfer`, `TransferPlani`, `Yol`, `Ortam`, `Is`, `Hazirlik`, `KararGirdisi`, `Paket`, `Eksik` |
| `SIMULATION_MODULES`, `RUN_EXCLUDED`, `DECISION_FUNCTIONS`, `MEASURE_DIGEST`, `MEASURE_FUNCTIONS`, `MEASURE_VERSION` | `SIMULASYON_MODULLERI`, `KOSU_DISI`, `KARAR_FONKSIYONLARI`, `OLCUM_OZETI`, `OLCUM_FONKSIYONLARI`, `OLCUM_SURUMU` |
| report sections DATA, BROKEN SIZES, SLOW STOCK, ELIGIBILITY, PLAN, PATH 0, PATHS, DECOMPOSITION, SELL-THROUGH, MONEY, FORECAST, SIDE EFFECTS, STORY, DEMO, CONSERVATION; `QUESTION n`, `HOLDS \| DOES NOT HOLD` | VERİ, KIRIKLIK, ATIL, UYGUNLUK, PLAN, YOL 0, YOLLAR, AYRIŞIM, SATIŞA DÖNÜŞ, PARA, TAHMİN, YAN ETKİ, HİKÂYE, DEMO, KORUNUM; `SORU n`, `TUTUYOR \| TUTMUYOR` |
| demo dial `arm` × `cost_package` (`low`, `medium`, `high`) × `season` (`winter`, `summer`, `total`); cards `net_gap_mtry`, `broken_size_gap`, `received_sold_pct`, `incremental_sales_pct` | `kol` × `paket` (`dusuk`, `orta`, `yuksek`) × `sezon` (`kis`, `yaz`, `toplam`); `net_fark_mtl`, `kirik_beden_farki`, `saha_donus_yuzde`, `etki_donus_yuzde` |
| test markers `data`, `slow`, `parity` (new); `test_equivalence_full` | `veri`, `yavas`, —; `test_esdegerlik_tam` |

Every name the case gives its own modules, files, CLI, blocks, runs, arms, keys, columns, report sections,
classes, functions and constants is in the glossary, kinds `bs_*` (and the four demo cards under `measure`),
staged in `glossary_rows.tsv` until they are merged into `glossary/library.tsv`. Published columns are in
`glossary/columns.tsv`, values in `values.tsv`, the hidden truth in `hidden.tsv`. The business terms are the
glossary's (broken size set, size ratio, slow-moving stock, consolidation transfer, substitution, option,
replenishment). Money is TRY (the report's million TRY).

## English differences

The port changes no rule and no number; these differences are deliberate.

- **Run names** on path p > 0 are `p<path>_<arm>_<season>` and `p<path>_lumoda` (Turkish `y<path>_`); path 0
  keeps `<arm>_<season>` and `lumoda`.
- **Plan cache files** are `<arm>_<season>_p<path>_<key[:20]>` (Turkish `<kol>_<sezon>_y<yol>_…`).
- **Canonical order.** The Turkish case sorts ids and labels as text, and many numbers depend on that order:
  the row order of the decision input's cells (the forecast's sums run over it), the order of the program's
  arcs (it names the integer program's variables; PuLP passes them to CBC sorted by name, and the column order
  steers CBC's search), the order in which the rule tries receivers and donors (score ties by store id), the
  plan's row order (the engine cuts a source's rows in turn) and the order of the lists in the plan cache and
  `game.json`. English ids and labels sort differently (colour codes inside option and product ids, `S001 …
  ONL` against the Turkish ids, English labels), so every such sort goes through `broken_sizes.ordering` (on
  the shared `retail_analytics.order` and `initial_allocation.ordering`), with the label tuples `reason`,
  `slow_class` and `arm` listed in the order of their Turkish labels (glossary kind `bs_value`). `ordering` is
  a decision module and is in the decision closure of the plan key.
- **DuckDB 2.** A result read with `fetchone()` blocks `register` on the same connection, so the case reads
  single rows with `fetchall()[0]`.
- **The `policy` hook type** comes from Initial allocation's English engine (`initial_allocation.engine.Transfers`);
  the Turkish `politika` took it from `perakende_veri.v4.politika`. The leak test adds the closure lock and the
  rule that only the referee reads the world's hidden fields.

## Parity

The parity tests (`pytest -m parity`; they skip without the parity outputs) compare this case with the Turkish
code through the glossary (`tests/parity/translate.py`: keys and names through the glossary, run names
`kural_AW24` → `rule_AW24`, `y2_kahin_SS25` → `p2_oracle_SS25`; every number equal exactly; strings with the
same digits; identities and timings skipped).

- **Fake report** (seconds): the Turkish report of its fake inputs (`tests/sahte_rapor.py`) against this
  case's report of `tests/fake_report.py`, line by line (`tests/parity/lines.py`: on every line the numbers
  with their printed decimals and signs, and the ids, in order).
- **SMALL world**: each side runs its pipeline on the generator's SMALL world: the whole grid (47 runs) with its
  plans, the measurement (`game.json` with the forecast accuracy), the story (the SMALL fallback level), the
  demo file and the report (always a draft). `analysis.py` has no SMALL form, so each side copies in its FULL
  analysis (the Turkish `cikti/analiz.json`; the English `output/parity/analysis_full_en.json`) and the two
  analysis files are compared on their own. Compared: every run's logs (a digest per log), the plans, every
  JSON output and the report line by line.
- **Full run** (optional under rule B): none is made.

```powershell
# Turkish side (its own venv; nothing installed into it; the Turkish cikti/ is not touched)
cd C:\Claude\perakendeanalitigi\vakalar\kiriklik
set PYTHONIOENCODING=utf-8
set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kiriklik;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\ortak;<a folder with PuLP 3.3.2 only>
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\broken-sizes\tests\parity\tr_fake_report.py C:\Claude\retailanalyticslab\cases\broken-sizes\output\parity\tr_fake_report.txt
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\broken-sizes\tests\parity\small_tr.py C:\Claude\retailanalyticslab\cases\broken-sizes\output\parity\small_tr
# English side
set PYTHONPATH=
cd C:\Claude\retailanalyticslab\cases\broken-sizes
..\..\.venv\Scripts\python tests\parity\en_fake_report.py output\parity\en_fake_report.txt
..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
..\..\.venv\Scripts\python -m pytest -q -m parity
```

The Turkish venv `vakalar/replenishment/.venv` has the library versions the Turkish README pins; the case
packages come from `PYTHONPATH` and PuLP, which that venv lacks, from a folder holding only PuLP 3.3.2 (`pip
install --target`). The plan cache's `pulp` field is the version both sides see: 3.3.2. Run the two SMALL sides
one after the other, on a quiet machine.
