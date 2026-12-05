# Life-cycle curve

The product life-cycle curve case on the English Lumoda v4 data and the v4 engine (stage "Range plan",
series `/range-plan/life-cycle-curve/`): learn a product life-cycle curve from the published sales and
measure it on the same goods in the v4 engine. Five curve arms (`E0` raw sales, `E1` the site's method today,
`E2a` the stratified link, `E2b` regression cleaning that extends exposure to zero, `E3` the hidden truth's
trend = the oracle) are run side by side for **accuracy** in two seasons and five demand paths; four of them
are run for **money** (`E0` is not a money arm: the naive route, not a recommendation to publish). The curve
enters the money chain by being injected into Markdown calendar's `opt` arm; the decision rule is unchanged.
Ported from the Turkish edition's `vakalar/yasam-egrisi` (package `yasam_egrisi`).

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English full run** (the
Turkish one took ~6 h: accuracy grid 2 h 6 min, money grid ~4 h). Instead:

1. **The code is proven equal on the SMALL world** (below, "Parity"): the Turkish case and this one run the
   whole pipeline on the generator's SMALL world, and `tests/test_parity.py` compares everything both write
   through the glossary. A fake-report parity checks the report layer in seconds.
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi\cikti\rapor.txt` (701 lines). The Turkish articles
   match it: the Turkish number check (`sayi_denetimi.py`) finds every article number in it (2026-12-05).
   `number_check.py` checks the English articles against it (Turkish number format) by default; a draft
   report (`TASLAK` / `DRAFT`) is refused:

       ..\..\.venv\Scripts\python number_check.py               # rule B: the Turkish rapor.txt
       ..\..\.venv\Scripts\python number_check.py --english     # this repo's output/report.txt, if one is ever made

   `LUMODA_TR_LCC_CASE` overrides the Turkish case folder. With no English article directory yet the check
   passes with a warning.
3. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/yasam-egrisi.json` (reproducible byte for byte from the Turkish `rapor.txt`) and
   writes `site/src/data/scenarios/life-cycle-curve.json` in the form `scenarios.py` writes: names through
   the glossary (`library.tsv`: parameters `lc_scenario`, season values `lc_value`, cards `measure`, the names
   `Demo.astro` labels), labels from this case's code (`scenarios.PARAMETERS`), numbers untouched, `version` =
   "Turkish edition <surum>". `tests/test_site_demo.py` checks every numeric leaf against the Turkish file's
   (value, type, order), the form, the names, the report's finding (the oracle has no error but earns less
   than E1), the site's no-season-code rule, that every value is printed in the Turkish `rapor.txt`, and that
   the file is fresh. The series' `demo: true` is the owner's to set.

       ..\..\.venv\Scripts\python site_demo.py

## Setup

```powershell
cd cases\life-cycle-curve
..\..\.venv\Scripts\python -m pip install -e ..\shared                       # retail_analytics
..\..\.venv\Scripts\python -m pip install -e ..\..\data                      # retail_lab_data + the pinned generator
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation  # the engine
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\store-clustering
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\markdown-calendar   # learning, game, the `opt` arm
..\..\.venv\Scripts\python -m pip install --no-deps -e .
```

Library caps as Markdown calendar's (the versions are in the run key). Data: the English
`data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`).

## Running

Every command from `cases\life-cycle-curve`, with the repo venv and `set PYTHONIOENCODING=utf-8`, in this
order (the report reads no data, only the JSON files the earlier steps write). Times are the Turkish
edition's on this machine, with an empty cache.

    # 1. accuracy grid: 5 paths × 2 seasons × 11 curve arms, no simulation; output/game.json (~2 h; builds the learning cache)
    ..\..\.venv\Scripts\python -m life_cycle_curve.game accuracy
    # 2. money grid: 55 FULL runs = 5 paths × (Lumoda + 2 seasons × (4 `opt` curve arms + `rule`)); first the
    #    control arm's calibration (18 runs) if output/calibration.json is missing (~4 h)
    ..\..\.venv\Scripts\python -m life_cycle_curve.game money
    # 3. discovery and the exposure distribution: output/analysis.json (minutes)
    ..\..\.venv\Scripts\python analysis.py
    # 4. the story's scene: output/scene.json (minutes; reads the hidden truth)
    ..\..\.venv\Scripts\python -m life_cycle_curve.story
    # 5. the report: output/report.txt (seconds; 3,309 conservation checks in the Turkish run)
    ..\..\.venv\Scripts\python report.py
    # 6. the demo file from the report (under rule B site_demo.py writes the site's file)
    ..\..\.venv\Scripts\python scenarios.py
    # 7. every article number in the report
    ..\..\.venv\Scripts\python number_check.py --english

`game` takes `--path`, `--season`, `--arm`, `--scale FULL|SMALL`; `money` also `--no-control`,
`--cache-only`, `--force`; `all` runs accuracy then money. **SMALL scale** (development): `game --scale
SMALL` writes to `output/small/` and `report.py --small` reads from there (always a draft, no article's
source). `analysis.py --scale SMALL` and the story, as in the Turkish edition, write to `output/` itself;
`tests/parity/small_en.py` runs the whole SMALL pipeline into a folder of its own. It takes ~50 min at
~1.4 GB.

**Cache inheritance.** If Markdown calendar's grid has run, `life_cycle_curve.environment.inherit_cache`
copies its path Lumoda runs, learning cache and `calibration.json` ("skip if present"); otherwise the runs
are simulated from scratch. The inherited key carries Markdown calendar's **code** digest.

Tests: `..\..\.venv\Scripts\python -m pytest -q -m "not data and not slow"` (the fast suite; the default
leaves out `parity`); `-m data` needs the real English v4 file; `-m slow` builds the SMALL world; `-m parity`
the parity tests (below).

## Names

| English | Turkish |
|---|---|
| package `life_cycle_curve` | `yasam_egrisi` |
| `constants`, `datatypes`, `environment`, `records`, `exposure`, `curve`, `referee`, `metrics`, `game`, `story`, `ordering` | `sabitler`, `tipler`, `ortam`, `kayit`, `maruziyet`, `egri`, `hakem`, `olcutler`, `oyun`, `hikaye`, — (new, see Canonical order) |
| `analysis.py`, `report.py`, `scenarios.py`, `number_check.py`, `site_demo.py` (new), `tests/fake_report.py` | `analiz.py`, `rapor.py`, `senaryolar.py`, `sayi_denetimi.py`, —, `tests/sahte_rapor.py` |
| `output/` (`runs/`, `learning/`, `curves/`, `referee/`, `game.json`, `calibration.json`, `analysis.json`, `scene.json`, `report.txt`, `report-draft.txt`, `small/`) | `cikti/` (`kosular/`, `ogrenme/`, `egriler/`, `hakem/`, `oyun.json`, `kalibrasyon.json`, `analiz.json`, `sahne.json`, `rapor.txt`, `rapor-taslak.txt`, `kucuk/`) |
| CLI `accuracy`, `money`, `all`, `--path --season --arm --scale FULL\|SMALL --no-control --cache-only --force`; `report.py --draft --small`; `story --candidates` | `dogruluk`, `para`, `hepsi`, `--yol --sezon --kol --olcek TAM\|KUCUK --kontrolsuz --sadece-onbellek --zorla`; `--taslak --kucuk`; `--aday` |
| curve arms `E0`…`E3`; ablations `E2b_diff`, `E2b_level`; sweep cells `E2a_b4_t200` (bins, threshold) | the same; `E2b_fark`, `E2b_duzey`; `E2a_d4_e200` (dilim, eşik) |
| runs `E1_opt_AW24`, `p1_E2a_opt_SS25`, `rule_AW24`, `p2_rule_SS25`, `p3_lumoda`, `cal_rule_a060_AW23` | `E1_opt_AW24`, `y1_E2a_opt_SS25`, `kural_AW24`, `y2_kural_SS25`, `y3_lumoda`, `kal_kural_a060_AW23` |
| exposure table `exposure`, `siblings`, `continuity_siblings`; trend `lam0_trend`, components `static`, `life`, `drift`, `seasonal`, `store_day`, `cannibalisation`, `calendar_day` | `maruziyet`, `kardes_sayisi`, `devamli_kardes`; `lam0_egilim`, `statik`, `yasam`, `suruklenme`, `mevsim`, `magaza_gun`, `kanibalizasyon`, `takvim_gunu` |
| `Records`, `Trend`, `Phases`, `MoneyRun`, `CurvePath`, `PathInput`, `ReportData`, `Missing` | `Kayit`, `Egilim`, `Evre`, `ParaKosumu`, `EgriYol`, `YolGirdisi`, `Veri`, `Eksik` |
| report sections DISCOVERY, ACCURACY, SCENE, DECOMPOSITION, MONEY, CONTROL, LIMITS | KEŞİF, DOĞRULUK, SAHNE, AYRIŞTIRMA, PARA, KONTROL, SINIRLAR |
| demo cards `wape`, `symmetric_wape`, `phase2_bias`, `tail_mean`, `contribution_mtry`; dial `arm` (`E1`, `E2a`, `E2b`, `E3`) × `season` (`winter`, `summer`) | `wape`, `simetrik_wape`, `evre2_yanlilik`, `kuyruk_ort`, `katki_mtl`; `kol` × `sezon` (`kis`, `yaz`) |

Every name the case gives its own modules, files, CLI, keys, columns, report labels, classes, fields,
functions and constants is in `glossary/library.tsv`, kinds `lc_*` (five demo cards under `measure`). The
business terms are the glossary's (product life cycle curve, censored demand, substitution, sell-through
rate, markdown). Money is TRY (the report's `TRY m`).

The Turkish `araclar/` (seven mutation runners for the notebook's mutation demonstrations, several of whose
anchors no longer hold in today's code, per their own README) is not ported; the report's mutation tests
(`tests/test_report.py`, 142 mutations) are.

## Canonical order

Some numbers depend on sort order. The Turkish case sorts ids and labels as text; English ids and labels
sort differently (`ONL` against `S…`, subcategory and category labels). Every order-dependent spot goes
through `life_cycle_curve/ordering.py` (Markdown calendar's canonical keys) and is tested in
`tests/test_ordering.py`:

- `records._cell_maps`: the stores that number the cells (the Turkish `order by 1`);
- `curve._build_curve` (group rows), `curve._binned_links` (slope order), `curve._diff_links` /
  `curve._level_links` (coefficient order; they reach `game.json` through `curve_info`);
- `referee.true_curve` (group rows);
- `metrics._groups` (the float summation order of WAPE, the pooled ratios and the weekly errors) and the
  `sub` dicts of `accuracy` / `decompose`; `game._window_weight` (its sum order);
- `story.scene_chart` (cell order) and `story.sort_candidates` (option and store tie-breaks);
- `analysis.measure_records` (the subcategory breakdown) and the report's subcategory tables (DISCOVERY,
  ACCURACY, DECOMPOSITION).

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Engine runs | `output/runs/<name>_<key[:20]>` | Markdown calendar's run key; the curve enters through `Learnt.identity()` (the injected life-cycle table) | a new curve or Markdown calendar code: new runs |
| Curves | `output/curves/<arm>_<season>_p<path>_<digest>.parquet` | `curve_code_digest()` (`CURVE_MODULES`: constants, datatypes, ordering, records, exposure, curve, referee), the path's Lumoda key (`_source_key`), scale, path, season, arm, non-default options | recomputed (minutes per path) |
| Referee trends | `output/referee/trend_<season>_<key>.parquet/.json` | Initial allocation's code digest, `referee.py`, Markdown calendar's `oracle_cells` and `season_options`, season, scale (not the path: the truth is path-free) | recomputed (the world is loaded) |
| Learning | `output/learning/` | source identity, test season, end, `records.py` code | learnt again |
| Analysis, scene, calibration | `output/analysis.json`, `scene.json`, `calibration.json` | their own code digests | rewritten by their command; the report refuses a stale one |

## Parity

Rule B: the English code is shown equal to the Turkish code on the generator's SMALL world and on a fake
report; the article numbers come from the Turkish full run's `rapor.txt` (`number_check.py`). Results
(2026-12-05, `pytest -m parity`: 12 passed):

| Comparison | What | Result |
|---|---|---|
| Fake report | `tests/fake_report.py` against the Turkish `tests/sahte_rapor.py`, line by line | 591 = 591 lines, 2,232 numbers, 0 differences |
| SMALL draft report | `report-draft.txt` against `rapor-taslak.txt`, line by line | 2,994 numbers, 0 differences |
| Conservation checks | every check the report makes, in order | 3,305 = 3,305, the same outcomes (10 fail on both sides: SMALL is too small for those limits) |
| Curves | every curve table of the accuracy grid (11 arms × 2 seasons × 5 paths), in full | 87 of 110 bit for bit; the other 23 are all `E2b`, `E2b_diff`, `E2b_level`, at most a relative 1.3e-15 apart |
| Referee trends | per-column digests and text values, both seasons | equal (16,881 + 18,807 rows) |
| Engine runs | the 18 calibration and 55 money runs, every log's digest | 68 of 73 digest for digest; the other 5 are `E2b_opt` runs fed with an E2b curve that differs in its last bit (their metrics are compared in `game.json`) |
| JSON outputs | `game.json` (62,754 numbers), `calibration.json` (38), `analysis.json` (164), `scene.json` (161) | `calibration`, `analysis`, `scene`: exact. `game.json`: 61,912 exact; 842 inside the tolerances below |
| Demo | the scenario file built from each SMALL report | equal |

The tolerances, each shown to be run-to-run noise of one edition's own code:

- **DuckDB float sums.** A `group by` sum adds in a thread-dependent order, so its last bit moves from run to
  run. Markdown calendar's side-effect revenue gaps (106 values, at most 4.5e-8 lira apart) are compared to
  1e-6 absolute, and a side effect's `direction` read from such a gap around zero is skipped.
- **The exposure table** is such a sum (`exposure._QUERY`). `tests/parity/exposure_repeat.py` ran the English
  code five times on SMALL: 56–136 exposure rows differed per season, E2b curves differed by up to a relative
  2.5e-15, and the E2b regression clipped 73–77 links. So the values fed by exposure as a continuous variable
  (the E2b family's curves, accuracy numbers and `curve_info`, and `exposure_mean`) are compared to a relative
  1e-11 (the largest gap against the Turkish run: 1.8e-13), and `clipped_links` to within 4 links (the
  spread of the repeats; 3 against the Turkish run). `E1`, `E2a`, `E3` and the control arm stay exact.

Each SMALL run takes about an hour (the Turkish one longer when it must first calibrate Markdown calendar)
and peaks at 1.4 GB.

```powershell
# Turkish side (its own venv; nothing installed into it; the Turkish cikti/ is not touched)
cd C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "C:\Claude\perakendeanalitigi\vakalar\yasam-egrisi;C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme"
$tr = "C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python"
$here = "C:\Claude\retailanalyticslab\cases\life-cycle-curve"
& $tr $here\tests\parity\tr_fake_report.py $here\output\parity\tr_fake_report.txt
& $tr $here\tests\parity\small_tr.py $here\output\parity\small_tr
# English side
$env:PYTHONPATH = ""
cd $here
..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
..\..\.venv\Scripts\python tests\parity\exposure_repeat.py output\parity\exposure_repeat.json SMALL 5
..\..\.venv\Scripts\python -m pytest -q -m parity tests\test_parity.py
```
