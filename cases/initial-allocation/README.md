# Initial allocation

The initial-allocation case on the English Lumoda v4 data and the v4 engine: when a new
season's wave goes out to the stores for the first time, how much of it stays in the DC and
which store gets the rest, in which packs. The code behind the series
`/allocation/initial-allocation/` (6 articles) and its demo dial; under rule B (below) their
numbers are the Turkish full run's. Ported from the Turkish edition's `vakalar/allocation` (package
`allocation`); every number must equal the Turkish run's, and `tests/test_parity.py` shows
it (below). Design: the Turkish spec `2026-10-19-ilk-sevkiyat-design` (§12: Rulings R1–R53).

Initial allocation here is **a wave's first distribution**: how much of the goods that
reached the DC goes to the stores, pack by pack, before any sale is seen. The decision is
taken once per wave; the arms change only that decision. Lumoda's current rule is the
baseline: 70% of the option's initial buy, by the store's share of the plan's sales target
(season × category), largest remainder. The arms compared: equal split, lookalike (rule
based), LightGBM, the oracle (the scale that knows the true early demand); the coverage cap,
the hold-back in the DC and the hold-back by uncertainty are settings added to the arms. The
game season is SS25, line Collection, 210 options, three waves.

## Rule B: where the published numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English
full run** (~3.4 h). The code is proven equal by the parity tests (below, "Parity"), and:

1. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\allocation\cikti\rapor.txt` (made on this machine,
   2026-12-05; docs/STATUS.md). The shared number check, in its Turkish-report mode, checks
   every number of the English articles against it:

       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\allocation\initial-allocation --report C:\Claude\perakendeanalitigi\vakalar\allocation\cikti\rapor.txt --report-format tr

   `tests/test_articles.py` runs the same check and also checks that each English article
   prints the same numbers as its Turkish one, as many times (`LUMODA_TR_IA_CASE`; a Turkish
   figure the report does not back would go into its `STALE` map and `docs/STATUS.md`).
2. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish
   site's `site/src/data/senaryolar/ilk-sevkiyat.json` and writes
   `site/src/data/scenarios/initial-allocation.json` in the form `scenarios.py` writes: names
   through the glossary (`library.tsv`: parameter names `ia_key`, values `ia_arm` and, for
   `lumoda`, `ia_run`; measures `measure`, the names `Demo.astro` labels), labels from this
   case's code (`scenarios.PARAMETERS`), numbers untouched, `version` = "Turkish edition
   <surum>". `tests/test_site_demo.py` checks every numeric leaf against the Turkish file's
   (value, type, order), the form `scenarios.build` would write, the names, and that the file
   is what `site_demo.py` writes now.

       ..\..\.venv\Scripts\python site_demo.py

The pipeline below ("Running") stays: it is how an English full run would be made.

## Setup

```powershell
cd cases\initial-allocation
..\..\.venv\Scripts\python -m pip install -e ..\shared        # retail_analytics (source, stock, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data       # retail_lab_data + the pinned generator perakende_veri (engine.py only)
..\..\.venv\Scripts\python -m pip install -e ".[dev]"
```

Library caps as in the Turkish edition (`pyproject.toml`): lightgbm < 4.6 (a Windows
crash), scikit-learn < 1.8 (`force_all_finite`). Installed here: lightgbm 4.5.0,
scikit-learn 1.7.2, numpy 2.5.5, pandas 2.3.3, duckdb 2.0.1, pyarrow 26.0.1. The versions
are in the run cache key.

**Data.** The English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`); the
equivalence tests compare with the English Parquet tables `data/output/en/retail/`
(`LUMODA_V4_PARQUET`). No referee cache is needed: the hidden truth is read from each run
itself.

**Store clustering.** The cluster arms (the grid's `cluster` block, the paths' cluster arms,
the report's CLUSTER section and CLUSTER QUESTION 7, which the series' article 6 quotes)
use the Store Clustering case's package. Its English port (`store_clustering`, from the
Turkish `vakalar/kumeleme`) does not exist yet. This case imports it only inside the
functions that need it, under the names in `glossary/library.tsv` kind `ia_clustering`; the
rest of the case and its tests run without it (the tests that need it skip, naming it).
Port `vakalar/kumeleme` with those names before the cluster steps (2b, 3) and the report.

## Running

Every command from `cases\initial-allocation`, with the repo venv.

- **Console:** `set PYTHONIOENCODING=utf-8` on Windows.
- **Sequential:** the run cache is not safe for concurrent writes. Do not run two of the
  commands below (report and tests included) at the same time, nor beside another case's
  heavy run (memory).
- **Keep the machine awake:** `game` keeps the machine awake itself (`keep_awake`); an
  interrupted grid resumes with the same command (`output/progress.jsonl`).
- **Resources** (the Turkish run's measurements; the English engine adds the relabelling of
  every run's tables, ~10% time and up to ~2 GB, as in warehouse to store): a FULL run peaks
  at ~8–10 GB; `output/runs/` ~70 folders, ~11 GB. A FULL run's engine ~150–200 s.

Order and times (the Turkish run's measured times):

    # 1. Calibration (~1,150–1,413 s; SS24, never looks at the game season): the choices without
    #    runs ~1 min (69.2 s), 7 FULL arm runs + the cached lumoda; output/calibration.json
    ..\..\.venv\Scripts\python -m initial_allocation.game calibration

    # 2. The game grid (4,575 s + R46's two uncapped fixed-schedule runs 646 s):
    #    37 names, 34 FULL runs for path 0; output/game.json, output/choice.json
    ..\..\.venv\Scripts\python -m initial_allocation.game grid --block equivalence
    ..\..\.venv\Scripts\python -m initial_allocation.game grid --block share
    #    then record the five keys of game.EXISTING_KEY_RUNS from output/game.json
    #    (runs.<name>.key) into game.EXISTING_KEYS (see below), and run the rest:
    ..\..\.venv\Scripts\python -m initial_allocation.game grid       # the other blocks (cluster needs store_clustering)

    # 2b. Cluster arms (needs store_clustering): the calibration without runs (~2.5 min, SS24;
    #     output/cluster_calibration.json), then the cluster block (5 FULL runs; output/cluster_shares.json)
    ..\..\.venv\Scripts\python -m initial_allocation.game cluster_calibration
    ..\..\.venv\Scripts\python -m initial_allocation.game grid --block cluster

    # 3. Paths (5,809 s; with the cluster arms 2 more FULL runs per path): Lumoda's run, the index and
    #    LightGBM learnt again, lookalike / forecast uncapped and equal, oracle on paths 1–4; path 0
    #    from the grid; output/paths.json
    ..\..\.venv\Scripts\python -m initial_allocation.paths

    # 4. The story scene (reads the cache only): output/story.json
    ..\..\.venv\Scripts\python -m initial_allocation.story          # --story OPTION, --candidates

    # 5. The demo dial (cache only): site/src/data/scenarios/initial-allocation.json
    #    (under rule B site_demo.py writes that file from the Turkish one; this step would replace it)
    ..\..\.venv\Scripts\python scenarios.py

    # 6. Report (~51 s; no engine runs, from the cache; if the conservation checks fail stdout
    #    is empty, exit 1)
    ..\..\.venv\Scripts\python report.py > output\report.txt       # --draft: a format check with missing runs, exit 2

    # 7. Every number of the articles is in the report (exit 0; a few seconds)
    ..\..\.venv\Scripts\python -m retail_analytics.number_check ^
        --articles ..\..\site\src\content\article\allocation\initial-allocation --report output\report.txt

From scratch about 12,200 s (~3.4 h) in the Turkish run. The block order matters:
`equivalence` → `share` → `matched` → `fixed_schedule` → `hold` → `strategy` → `demo` →
`cluster`; the later blocks read the "best" arm the share block chose (`output/choice.json`).
Two names with the same resolution run once (Ruling R30; the second is an alias, `same_as`).
The paths run after the grid's share block. The report checks the demo file too, so
`scenarios.py` runs before it; the JSON carries HEAD's short SHA as `version`. Two reports
from the same input are byte for byte the same.

**`EXISTING_KEYS`.** The Turkish case fixed the cache keys of five runs made before the
cluster arms existed (`MEVCUT_ANAHTARLAR`) and checks that the cluster block leaves them
alone (`tests/test_game.py::test_existing_runs_from_cache`, the report's CONSERVATION
section). Those Turkish keys cannot hold here (the English keys hash English names and
code), so `game.EXISTING_KEYS` starts empty: record the English keys of
`game.EXISTING_KEY_RUNS` after the share block, before the cluster block. Until then the
test skips and the report leaves those five checks out (its "checks held" count is five
lower than the Turkish report's, which the report parity test would catch).

Tests: `..\..\.venv\Scripts\python -m pytest -q -m "not data"` (~7 min; 333 run, 9 skip
without `store_clustering`; the SMALL-world engine runs need ~1–2 GB). `-m data` needs the
real v4 file and builds the FULL world (the two equivalence tests ~10 min from the cache, a
FULL run's memory); `-m parity` compares with the Turkish run (below).

## Names

| English | Turkish |
|---|---|
| package `initial_allocation` | `allocation` |
| `engine`, `constants`, `source`, `learning`, `lookalike`, `forecast`, `apportion`, `policy` | `motor`, `sabitler`, `kaynak`, `ogrenme`, `benzer`, `tahmin`, `paylastir`, `politika` |
| `calibration`, `metrics`, `game`, `paths`, `story` | `kalibrasyon`, `olcutler`, `oyun`, `yollar`, `hikaye_sec` |
| `ordering` | — (new, see Canonical order) |
| `report.py`, `report_b.py`, `scenarios.py`, `tests/fake_report.py` | `rapor.py`, `rapor_b.py`, `senaryolar.py`, `tests/sahte_rapor.py` |
| `site_demo.py`, `tests/test_site_demo.py`, `tests/test_articles.py` | — (new: rule B) |
| `output/` (`runs/`, `calibration.json`, `game.json`, `choice.json`, `paths.json`, `story.json`, `progress.jsonl`, `cluster_calibration.json`, `cluster_shares.json`, `report.txt`) | `cikti/` (`kosular/`, `kalibrasyon.json`, `oyun.json`, `secim.json`, `yollar.json`, `hikaye.json`, `ilerleme.jsonl`, `kume_kalibrasyon.json`, `kume_paylari.json`, `rapor.txt`) |
| CLI `calibration`, `grid --block --name`, `cluster_calibration`; `story --story --candidates`; `report.py --draft` | `kalibrasyon`, `izgara --blok --ad`, `kume_kalibrasyon`; `--hikaye --adaylar`; `--taslak` |
| arms `lumoda`, `lumoda_hold`, `equal`, `lookalike`, `forecast`, `oracle`, `uncertainty`, `best`, `cluster`; replenishment `ros` | `lumoda`, `lumoda_tut`, `esit`, `benzer`, `tahmin`, `kahin`, `belirsizlik`, `eniyi`, `kume`; `hiz` |
| blocks `equivalence`, `share`, `matched`, `fixed_schedule`, `hold`, `strategy`, `demo`, `cluster` | `esdegerlik`, `pay`, `eslesik`, `sabit_takvim`, `tutma`, `strateji`, `demo`, `kume` |
| runs `share_equal`, `share_lookalike_capped`, `share_forecast_uncapped`, `share_oracle`, `matched_forecast`, `fixed_equal`, `lumoda_scheduled`, `hold_best_t15_ros`, `demo_equal_t15`, `cluster_ml`, `cluster_hidden`, path runs `p1_lumoda`, calibration runs `cal_*` | `pay_esit`, `pay_benzer_tavanli`, `pay_tahmin_tavansiz`, `pay_kahin`, `es_tahmin`, `sabit_esit`, `lumoda_takvimli`, `tut_eniyi_t15_hiz`, `demo_esit_t15`, `kume_ml`, `kume_gizli`, `y1_lumoda`, `kal_*` |
| `Run`, `RunRecord`, `Recorder`, `Schedule`, `CellMap`, `Scope`, `LookalikeIndex`, `Forecaster`, `Settings`, `RunSpec`, `Setup`, `Inputs` | `Kosu`, `KosuKaydi`, `Kaydedici`, `Takvim`, `Harita`, `Kapsam`, `Endeks`, `Tahminci`, `Ayar`, `Kosum`, `Ortam`, `Girdi` |

Every name the case gives its own modules, files, CLI, runs, arms, blocks, keys, columns,
engine fields, report labels, classes, functions and constants is in
`glossary/library.tsv`, kinds `ia_*` (and three demo measures under `measure`); the names
expected from the Store Clustering port under `ia_clustering`. Published columns in
`glossary/columns.tsv`, values in `values.tsv`, the hidden truth in `hidden.tsv`. The
business terms are the glossary's (initial allocation, hold-back, lookalike, cluster, rate
of sale). Ali and Veli keep their names. Money is TRY.

## The engine boundary

The generator speaks Turkish. `initial_allocation/engine.py` is its only door (a copy of
warehouse to store's English engine, which copies RPT's): it relabels the generator's
world, the decision-morning view and the tables of a run into English through the glossary.
Four hooks can be injected (`run(initial_allocation=..., replenishment=..., rpt=...,
markdown=...)`); Lumoda's initial allocation, RPT and markdown decisions are always recorded
(`Recorder`, Ruling R2). An English policy is wrapped (`_Hook`) so the engine calls it with
its Turkish view and the policy sees the English `View`; Lumoda's own rules
(`engine.lumoda`) are wrapped the other way. Policies return indexes and arrays, numbers
only, so nothing else crosses. `schedule(run)` rebuilds a run's RPT and markdown decisions
for the fixed-schedule arms; `clip_table(run)` compares the logged pack decisions with the
initial-allocation shipments.

## Canonical order

The case's numbers depend on sort order in places: LightGBM codes and bins its categorical
features by category order, a store's sales-mix shares are float sums over sorted labels,
the early primary demand table feeds the oracle in id order, the story's pairs break ties by
option and store id, and the report prints its tables in id and label order. The Turkish
case sorts ids and labels as text; English ids and labels sort differently (colour codes,
`S…` against `ONL`, fit, fabric, pattern, size sets, run names). Every such sort goes
through `retail_analytics.order` and this case's `initial_allocation/ordering.py`, which
adds explicit Turkish-order tuples for fit, fabric, colour, pattern, gender, region and size
set (proven against `glossary/values.tsv`) and a run-name key (a run sorts by its Turkish
name). `tests/test_ordering.py`, `test_forecast.py` and `test_report.py` prove them.

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Engine runs | `output/runs/<name>_<key[:20]>` | `name`, `parameters` (canonical JSON), each injected hook's policy type and identity (the arm's `Settings`, the Lumoda rule it wraps, the index / LightGBM identity), demand and operations seed, scale, number of days, `engine.code_digest` (`RUN_MODULES`, their shared closure, `perakende_veri/v4/**/*.py`, the relabelling glossary files and module), the v4 file's fingerprint (name, size, mtime), library versions | a new key, a new run (the old one stays on disk) |
| Calibration | `output/calibration.json` | none (every `game calibration` writes it; the runs come from the cache) | the chosen values enter the arms' `Settings`, and from there every run key |
| Game measurements | `output/game.json`, `output/choice.json` | per record the run key + `measure_code` (the digest of `metrics.py` and `calibration.py`, `MEASURE_VERSION`) | `game grid` measures again a record that does not match (the run from the cache); the report rejects an old measurement |
| Paths | `output/paths.json` | per path `paths.code_digest` (the run digest, the v4 fingerprint, `metrics` + `game` + `calibration` + `paths`, the clustering package's digest) + the run keys | `paths` measures again a path that does not match |
| Cluster shares | `output/cluster_calibration.json`, `output/cluster_shares.json` | calibration: none (`game cluster_calibration` writes it again); the dictionaries by run name, their content identity in the run's key (`OracleArm`) | the choice enters the arm's dictionary, from there the cluster runs' keys; the report checks the dictionary against the run's identity |
| Story | `output/story.json` | the run keys in game.json | `story` writes it again; the report rejects a key mismatch |

**What enters the run key is deliberately narrow.** `engine.RUN_MODULES` = `engine`,
`constants`, `source`, `learning`, `lookalike`, `forecast`, `apportion`, `policy`,
`ordering`; `RUN_EXCLUDED` = `metrics`, `game`, `paths`, `story`, `scenarios`,
`calibration`. The case root's `report*.py` and the tests are outside too. Every module of
`initial_allocation/` is in one of the two lists (`tests/test_engine.py`). A measurement's
result enters a policy only through `parameters` / `Settings` (calibration, R22–R23).

**When code changes, what to delete by hand:** nothing for a change in `RUN_MODULES`, the
shared closure, the generator or the glossary: every key changes by itself and the grid
runs again (so fixes to the decision modules come BEFORE the grid). The v4 file's mtime is in
the key: downloading, copying or touching it again invalidates every run. `metrics.py` or
`calibration.py`: `game grid` (measured again, no runs), `paths`, then 4–7. `game.py` or
`paths.py`: only the paths are measured again, then 6–7. `story.py`: step 4, then 6–7;
`scenarios.py`: 5–7; `report*.py`: only 6–7.

## Parity

`tests/test_parity.py` (`pytest -m parity`) compares this case's outputs with the Turkish
run's (`vakalar/allocation/cikti`, the run behind the six Turkish articles): the report
line by line (the same numbers and ids in the same order in every line,
`tests/parity/lines.py`), every JSON output and the demo file key by key through the
glossary (`tests/parity/translate.py`), and a SMALL-world piece of the grid run by both
editions. Exact equality, no tolerance. Environment variables: `LUMODA_TR_IA_CASE`,
`LUMODA_TR_IA_OUTPUT`, `LUMODA_TR_SITE`.

**The Turkish outputs** (`vakalar/allocation/cikti/`, git-ignored there) were produced on
this machine on 2026-12-05 by the Turkish README's steps in the Turkish
`vakalar/replenishment` venv (it has exactly the versions the Turkish README lists), with
`PYTHONPATH=vakalar\allocation;vakalar\kumeleme` (~3.4 h, ~8 GB peak, ~11 GB disk). Two
things the Turkish README does not say: `oyun kume_kalibrasyon` must run before the full
`oyun izgara`, and the report checks five run keys pinned in `allocation/oyun.py`
(`MEVCUT_ANAHTARLAR`) that hash the v4 file's fingerprint, so on another machine the
report has to be built with those keys set to that run's own keys (docs/STATUS.md,
2026-12-05). The Turkish number check finds every figure of the six Turkish articles in
the resulting `rapor.txt`.

Two toy-sized parities need no full run (seconds to minutes, ~1–2 GB):

    # the report layer: the Turkish report of its fake inputs vs tests/fake_report.py
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    C:\Claude\perakendeanalitigi\vakalar\ortak\.venv\Scripts\python tests\parity\tr_fake_report.py output\parity\tr_fake_report.txt
    # the decision layer: the same SMALL-world grid piece in both editions
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py output\parity\small_tr.json
    set PYTHONPATH=
    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en.json
    ..\..\.venv\Scripts\python -m pytest -q -m parity

## Principles, definitions, the scene, known limits

As in the Turkish README (`vakalar/allocation/README.md`), unchanged by the port: no leak
(the decision modules import neither the generator, nor the engine, nor the referee;
`tests/test_leak.py`); no noise between arms; `lumoda` reproduces the published v4 exactly
(`tests/test_equivalence.py`); the definitions of availability, the early window, `U` and
`t`, season-end leftover, full-price STR, markdown TRY and gross profit, the size metrics
and the conservation checks; the lookalike hierarchy and the calibration's choices; the
scene of article 1 (MDL0553-IND Bodycon Dress Indigo; Izmir 4 S029 and Erzurum 2 S069) and
its alternative (MDL0564-TER); and the known limits (the lookalike arm is in practice the
store's past share; γ calibrated on the capped base; no in-season reading; no transfers;
one season; paths change only the customer flow; Lumoda clipped by the engine).
