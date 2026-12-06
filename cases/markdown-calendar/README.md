# Markdown calendar

The markdown case on the English Lumoda v4 data and the v4 engine (stage "Markdown, promotion and
campaign", series 1): from how demand responds to a markdown, choose each option's weekly markdown path;
compare a free optimisation, a calendar-bound control, a coverage rule and an oracle with the true inputs
against Lumoda's own rule, with the same goods, in the v4 engine. Ported from the Turkish edition's
`vakalar/markdown` (package `markdown`); the series `/markdown/markdown-calendar/` (6 articles) and its
demo dial are built on it. Its learning module (`markdown_calendar.learning`, Turkish `ogrenme`) is
imported by the later broken-size and life-cycle cases.

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English full run**
(~6 h). Instead:

1. **The code is proven equal on the SMALL world** (below, "Parity"): the Turkish case and this one run
   the whole pipeline on the generator's SMALL world, and `tests/test_parity.py` compares everything both
   write, exactly, through the glossary. A fake-report parity checks the report layer in seconds.
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\markdown\cikti\rapor.txt`. **It does not exist yet**: the
   Turkish `cikti/` is git-ignored and absent on this machine (commands under "The Turkish full run").
   Once it exists, the shared number check in its Turkish-report mode checks the English articles:

       ..\..\.venv\Scripts\python -m retail_analytics.number_check --articles ..\..\site\src\content\article\markdown\markdown-calendar --report C:\Claude\perakendeanalitigi\vakalar\markdown\cikti\rapor.txt --report-format tr

   `tests/test_articles.py` runs the same check (it skips until the report exists; `LUMODA_TR_MD_CASE`
   points it at another Turkish case folder), checks the Turkish articles' own figures against the report,
   and checks now that each English article prints exactly the numbers of its Turkish article.

3. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/indirim-takvimi.json` and writes `site/src/data/scenarios/markdown-calendar.json`
   in the form `scenarios.py` writes: names through the glossary (`library.tsv`: parameters `md_scenario`,
   values `md_value`, cards `measure`, the names `Demo.astro` labels), labels from this case's code
   (`scenarios.PARAMETERS`), run names as `scenarios.run_name` writes them, numbers untouched, `version` =
   "Turkish edition <surum>". `tests/test_site_demo.py` checks every numeric leaf against the Turkish file's
   (value, type, order), the form, the names and that the file is fresh. The series' `demo: true` was set
   with the articles (2026-12-05); the dial is embedded in the fifth article, `building-the-calendar`.

       ..\..\.venv\Scripts\python site_demo.py

## Setup

```powershell
cd cases\markdown-calendar
..\..\.venv\Scripts\python -m pip install -e ..\shared                    # retail_analytics
..\..\.venv\Scripts\python -m pip install -e ..\..\data                   # retail_lab_data + the pinned generator
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation  # the engine boundary and its helpers
..\..\.venv\Scripts\python -m pip install --no-deps -e .
```

The engine is Initial allocation's (`initial_allocation.engine`: the run, the recorder, the RPT schedule,
the relabelling of the generator's world and view through the glossary). Library caps and versions as there
(lightgbm < 4.6, scikit-learn < 1.8; the versions are in the run key). Data: the English
`data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`); its fingerprint is in the run key.

## Running

Every command from `cases\markdown-calendar`, with the repo venv, `set PYTHONIOENCODING=utf-8`, in this
order, one at a time (the run cache is not safe for concurrent writes: a second `game` in the same cache
deletes the first one's half-written run). Times and memory are the Turkish edition's, measured on this
machine; the English cache keys hash English names and code, so nothing comes from the Turkish cache.

    # 0. equivalence: path 0 Lumoda = the published v4 (~3.5 min; the run enters the cache; peak ~7.2 GB)
    ..\..\.venv\Scripts\python -m pytest tests -q -m data -k equivalence_full
    # 1. calibration: 18 runs (rule α 6 values, uniform 3 rates × AW23, SS24); output/calibration.json (~45 min)
    ..\..\.venv\Scripts\python -m markdown_calendar.game calibration
    # 2. grid: path 0 (lumoda + 8 arms × 2 seasons; ~40 min), ablation (R24, 4 runs; ~10 min),
    #    paths 1–4 (each lumoda + 6 arms × 2 seasons = 52 runs; learning ~10–15 min a path; ~3.5–4 h)
    ..\..\.venv\Scripts\python -m markdown_calendar.game grid --block path0
    ..\..\.venv\Scripts\python -m markdown_calendar.game grid --block ablation
    ..\..\.venv\Scripts\python -m markdown_calendar.game grid --block paths      # --path P: one path
    # 3. measure: every cached run measured again with today's measure code, no runs (30–60 min)
    ..\..\.venv\Scripts\python -m markdown_calendar.game measure                 # --force: even with the same code
    # 4. the run-free data analysis (DATA section): output/analysis.json (~1 min)
    ..\..\.venv\Scripts\python analysis.py
    # 5. story: the two jumpsuits, the shirt, the decision moment, the Monday list; output/story.json
    ..\..\.venv\Scripts\python -m markdown_calendar.story
    # 6. demo file: site/src/data/scenarios/markdown-calendar.json (under rule B site_demo.py writes it)
    ..\..\.venv\Scripts\python scenarios.py
    # 7. report: every number of the articles
    ..\..\.venv\Scripts\python report.py > output\report.txt

**Memory and disk.** A FULL run ~8 GB; the process peak is in path p > 0's learning step (building the
published form of the path's Lumoda run and learning from it) ~13 GB (`surec_tepe_gb` / `process_peak_gb`
on the `p<p>_learning_*` lines of `output/progress.jsonl`). That learning reads the path's published form
from a temporary DuckDB file (R19; ~1–2 GB in `%TEMP%`, deleted afterwards). Disk: the FULL run cache
(`output/runs/`) ~15 GB for 91 runs.

**SMALL scale** (development): `game calibration|grid|measure --scale SMALL`, `analysis.py --scale SMALL`,
`python -m markdown_calendar.story --scale SMALL`, `scenarios.py --small`, `report.py --small` (outputs in
`output/small/`; the report is always a draft and can be no article's source). The whole SMALL pipeline
takes ~25 min at 1.4 GB.

**The report** reads no data and runs no simulation: it prints `game.json`, `calibration.json`,
`analysis.json`, `story.json` and the demo file. If an input is missing or stale, or a conservation check
fails, stdout stays empty, the message goes to stderr, exit 1; `--draft` skips the sections whose inputs are
missing (exit 2). `analysis.py`, `report.py`, `scenarios.py` and `site_demo.py` stay at the case root,
outside the package (inside it the classification and leak tests would require them to be measurement
modules).

Tests:

- `..\..\.venv\Scripts\python -m pytest -q` (the default leaves out `parity`): toy fixtures and the SMALL
  world, ~10 min; add `-m "not data"` to leave out the real-data tests too (that replaces the default, so
  add `and not parity`).
- `-m data`: the real English v4 file (`test_equivalence_full`: path 0 Lumoda FULL, ~3.5 min, ~7.2 GB).
- `-m parity`: the parity tests (below).

## Names

| English | Turkish |
|---|---|
| package `markdown_calendar` | `markdown` |
| `constants`, `source`, `learning`, `forecast`, `model`, `policy`, `policy_ablation`, `simulation`, `ordering` | `sabitler`, `kaynak`, `ogrenme`, `tahmin`, `model`, `politika`, `politika_ablasyon`, `simulasyon`, — (new, see Canonical order) |
| `referee`, `metrics`, `game`, `story` | `hakem`, `olcutler`, `oyun`, `hikaye` |
| `analysis.py`, `report.py`, `scenarios.py`, `site_demo.py` (new), `tests/fake_report.py` | `analiz.py`, `rapor.py`, `senaryolar.py`, —, `tests/sahte_rapor.py` |
| `output/` (`runs/`, `learning/`, `measure/`, `game.json`, `calibration.json`, `analysis.json`, `story.json`, `progress.jsonl`, `report.txt`, `small/`) | `cikti/` (`kosular/`, `ogrenme/`, `olcum/`, `oyun.json`, `kalibrasyon.json`, `analiz.json`, `hikaye.json`, `ilerleme.jsonl`, `rapor.txt`, `kucuk/`) |
| CLI `calibration`, `grid --block --path --name`, `measure --force`, `--scale FULL\|SMALL`; `report.py --draft --small` | `kalibrasyon`, `izgara --blok --yol --ad`, `olc --zorla`, `--olcek TAM\|KUCUK`; `--taslak --kucuk` |
| arms `lumoda`, `uniform`, `rule`, `opt_trap`, `opt`, `opt_calendar`, `opt_no_early`, `opt_floor`, `oracle`; ablation `rule_calendar`, `rule_no_dc` | `lumoda`, `tekduze`, `kural`, `opt_tuzak`, `opt`, `opt_takvim`, `opt_erken_yok`, `opt_taban`, `kahin`; `kural_takvim`, `kural_deposuz` |
| modes `free`, `calendar`, `no_early`, `floor`; ε sources `promotion`, `markdown` | `serbest`, `takvim`, `erken_yok`, `taban`; `kampanya`, `markdown` |
| blocks `calibration`, `path0`, `paths`, `ablation`, `all` | `kalibrasyon`, `yol0`, `yollar`, `ablasyon`, `hepsi` |
| runs `cal_rule_a125_AW23`, `cal_uniform_30_SS24`, `uniform_SS25`, path runs `p1_lumoda`, `p1_opt_AW24` | `kal_kural_a125_AW23`, `kal_tekduze_30_SS24`, `tekduze_SS25`, `y1_lumoda`, `y1_opt_AW24` |
| log columns `day`, `option`, `rate`, `forecast_sales`, `sellable`, `expected_left` | `gun`, `option`, `oran`, `tahmini_satis`, `satilabilir`, `beklenen_kalan` |
| `Solution`, `Learnt`, `Forecaster`, `Wrapper`, `Uniform`, `Rule`, `Optimisation`, `OracleInput`, `Oracle`, `RuleCalendar`, `RuleNoDc`, `Prepared`, `Arm`, `RunSpec`, `Setup`, `GamePath`, `Scope`, `Missing` | `Cozum`, `Ogrenilen`, `Tahminci`, `Sarmalayici`, `Tekduze`, `Kural`, `Optimizasyon`, `KahinGirdisi`, `Kahin`, `KuralTakvim`, `KuralDeposuz`, `Hazirlik`, `Kol`, `Kosum`, `Ortam`, `Yol`, `Kapsam`, `Eksik` |
| demo cards `contribution_gap_mtry`, `dead_stock_k`, `markdown_mtry`, `fp_str`, `end_str`; dial `arm` × `season` (`summer`, `winter`, `total`) | `katki_farki_mtl`, `olu_stok_bin`, `markdown_mtl`, `tf_str`, `son_str`; `kol` × `sezon` (`yaz`, `kis`, `toplam`) |

Every name the case gives its own modules, files, CLI, blocks, runs, arms, modes, keys, columns, report
sections, classes, functions and constants is in `glossary/library.tsv`, kinds `md_*` (and five demo cards
under `measure`). Published columns in `glossary/columns.tsv`, values in `values.tsv`, the hidden truth in
`hidden.tsv`. The business terms are the glossary's (markdown, price elasticity, sell-through rate, dead
stock, substitution, cover). Money is TRY (the report's `TRY m`).

## The engine boundary

`markdown_calendar.simulation.run` is Initial allocation's engine run with this case's slots: the markdown
slot gets the arm, the other slots are Lumoda's; the arm holds the mainline and online rate of the test
options and leaves the outlet lane and the other options to Lumoda's rule (`policy.Wrapper`). Every arm's
RPT slot replays the same path's Lumoda RPT decisions (`engine.Recorder(ScheduledRPT(...))`, R4), so supply
is identical across arms (checked by `metrics.conservation`). The engine relabels the generator's world and
the decision-morning view into English; the referee (`referee.py`) is the only module that reads the
generator's hidden fields (`world.native`: the daily demand and the cell elasticity). One structural
difference: the case's code digest rides in the run's `parameters["case"]` (the Turkish `vaka` sat at the
top of the run's metadata); the report's run-identity check reads it from there.

## Canonical order

Some numbers depend on sort order. The learning builds its life-cycle records over (store, product)
codes taken in sorted id order and sums the week-to-week links as floats in that order; the plain-regression
ε̂ is a least-squares fit over rows sorted by (week, option, store, lane); the life-cycle table follows the
sorted subcategory and category labels (it enters the learnt object's identity); the quartiles, the scene
choice and the Monday list break ties by option id; the story's largest stores break ties by store id; the
report lists the elasticity table's categories in sorted order. The Turkish case sorts ids and labels as
text; English ids and labels sort differently (colour codes inside option ids, `ONL` against `S…`,
category labels). Every such sort goes through `retail_analytics.order` and `markdown_calendar/ordering.py`
(which adds `price_lane`: `mainline`, `online`, `outlet`, the order of `normal`, `online`, `outlet`);
`tests/test_ordering.py` proves the keys against the glossary. Order-free spots (integer sums, dict
comparisons, group sums over the same row order) are left as they are.

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Engine runs | `output/runs/<name>_<key[:20]>` | name, parameters (the arm's `parameters()`: mode, window, floor, ε source, α, uniform rate, test options, `Learnt.identity()`, the oracle input's content identity; the RPT schedule's identity; `case`: the digest of `SIMULATION_MODULES` + their shared closure), path, seeds, scale, Initial allocation's code digest, the v4 fingerprint, library versions | a new key, a new run (~6 h for all 91) |
| Ablation arms (R24) | as engine runs | as above, plus `parameters["code"]` = `policy_ablation.CODE` (`policy_ablation.py`, `policy.py`, `model.py`, `forecast.py`); `policy_ablation` is deliberately outside `SIMULATION_MODULES` | only the two ablation runs per season |
| Measurement | `output/game.json`, `output/measure/<run>.parquet` | per record the run key, the Lumoda key and `measure_code` (`game.MEASURE_DIGEST`: `metrics.py`, `referee.py`, `MEASURE_FUNCTIONS`, `ARMS`, `MEASURE_VERSION`) | `game measure` re-measures (no runs); the report refuses an old measurement |
| Learning | `output/learning/` (`daily.parquet`, `multipliers.pkl`, `identity.json`) | source identity (path 0: the published file; path p: the path's Lumoda run key), season, end, the digest of `learning.py` and the shared modules it imports (R14) | learnt again (~10–15 min a path) |
| Analysis, story, calibration | `output/analysis.json`, `story.json`, `calibration.json` | their own code digests | rewritten by their command; the report refuses a stale one |

**One byte** in a `SIMULATION_MODULES` file (`__init__`, `constants`, `source`, `learning`, `forecast`,
`model`, `policy`, `ordering`, `simulation`; docstrings and comments included, CRLF/LF not) re-keys the whole
grid. `RUN_EXCLUDED` = `referee`, `metrics`, `game`, `story`; `policy_ablation` is the third set
(`tests/test_leak.py`).

## Parity

All exact (`tests/test_parity.py`, `pytest -m parity`), with one exception: the side-effect revenue gaps
and the analysis supply cost are DuckDB `group by` sums whose addition order changes from run to run in
either edition (the same code), so they are compared to a millionth of a lira.

- **Fake report** (seconds): the Turkish report of its fake inputs against this case's report of
  `tests/fake_report.py`, line by line (`tests/parity/lines.py`: the numbers with their printed decimals and
  signs, and the ids, in order on every line). 610 lines, 3,703 numbers: equal.
- **SMALL world** (~25 min and ~1.4 GB per edition on a quiet machine; run one after the other): calibration, grid (all 91 runs),
  ablation, analysis, story, demo file and report. Compared: every run's logs (the markdown, RPT and
  initial-allocation logs, digest of the float64 bytes column by column), everything learnt per path and
  test season, every JSON output (`tests/parity/translate.py`: keys through the glossary, numbers equal,
  strings with the same digits; identities and timings skipped), every per-option measurement table (frame
  equality after the glossary) and the report line by line.
- **Full run** (optional under rule B): the same comparisons against the Turkish `cikti/`; skipped without
  an English full run.

```powershell
# Turkish side (its own venv; nothing installed into it; the Turkish cikti/ is not touched)
cd C:\Claude\perakendeanalitigi\vakalar\markdown
set PYTHONIOENCODING=utf-8
set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\markdown-calendar\tests\parity\tr_fake_report.py C:\Claude\retailanalyticslab\cases\markdown-calendar\output\parity\tr_fake_report.txt
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\markdown-calendar\tests\parity\small_tr.py C:\Claude\retailanalyticslab\cases\markdown-calendar\output\parity\small_tr
# English side
set PYTHONPATH=
cd C:\Claude\retailanalyticslab\cases\markdown-calendar
..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
..\..\.venv\Scripts\python -m pytest -q -m parity tests\test_parity.py
```

## The Turkish full run

The articles need the Turkish full run's report, which does not exist yet. It needs no other case's
outputs (only the Initial allocation and Store clustering packages' code, on `PYTHONPATH`), but its report
checks the Turkish site's demo file, so step 6 rewrites the Turkish repo's tracked
`site/src/data/senaryolar/indirim-takvimi.json`. ~6 h, ~8 GB per run with a ~13 GB process peak in the paths'
learning, ~15 GB disk; data `veri/cikti/v4/perakende.duckdb` (or `PERAKENDE_V4_DB`).

```powershell
cd C:\Claude\perakendeanalitigi\vakalar\markdown
set PYTHONIOENCODING=utf-8
set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\markdown;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
set PY=C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python
%PY% -m pytest tests -q -m veri -k esdegerlik_tam     &:: ~3.5 min, ~7.2 GB
%PY% -m markdown.oyun kalibrasyon                       &:: ~45 min
%PY% -m markdown.oyun izgara --blok yol0                &:: ~40 min
%PY% -m markdown.oyun izgara --blok ablasyon            &:: ~10 min
%PY% -m markdown.oyun izgara --blok yollar              &:: ~3.5–4 h, peak ~13 GB
%PY% -m markdown.oyun olc                               &:: 30–60 min
%PY% analiz.py                                          &:: ~1 min
%PY% -m markdown.hikaye
%PY% senaryolar.py                                      &:: rewrites the Turkish site's demo file
%PY% rapor.py > cikti\rapor.txt
```

## Principles, definitions, the scene, known limits

As in the Turkish README (`vakalar/markdown/README.md`), unchanged by the port: one test season per run
(R5); the same goods in every arm (RPT replay, R4); open orders in sellable stock (R28); no leak (the
decision modules import neither the generator, nor the referee, nor the engine, and read no hidden name;
`tests/test_leak.py`); the definitions (season contribution, markdown TRY, full-price and end-of-season
STR, dead stock, availability, lost-sales rate); the scene (the two navy jumpsuits MDL0606-NVY and
MDL0605-NVY, the shirt MDL0563-GRN); and the known limits (no strategic waiting or reference price; chain
prices; the substitution side effect, R31; RPT fixed; an optimistic stock model; the oracle diagnosis, R29;
`opt_trap` wrong in two of three places; zero demand for cells with no sales, R13; AW24's Thursday markdown,
R17; calibration and learning from the published data; one chain).
