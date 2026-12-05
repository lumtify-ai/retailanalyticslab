# Size and pack

The size and pack (prepack) case on the English Lumoda v4 data (Assortment Planning, series 1):
read each store's size curve from sales and stock, design the 7-unit pack as a single pattern
(Lumoda's 1-2-2-1-1) and as K shared patterns (K = 1..4), move to a 12-unit pack, and compare the
same goods arm by arm in the Initial allocation simulator. It feeds the series
`/assortment/size-and-pack/` (glossary/site.tsv; 6 articles, the Turkish site's
`yazi/assortment/beden-koli/`) and its demo dial (10 combinations,
`site/src/data/scenarios/size-and-pack.json`). Ported from the Turkish edition's
`vakalar/beden-paket` (package `beden_paket`). Design: the Turkish spec
`2026-10-22-beden-paket-design` (Rulings R1–R29).

Under rule B (CLAUDE.md, docs/STATUS.md) the article numbers come from the **Turkish** full run's
report (`vakalar/beden-paket/cikti/rapor.txt`); this code is proven equal to the Turkish code by
exact parity tests on the SMALL world and on the report's fake inputs (below). An English full run
is optional.

The site's term is "pack" (Turkish site "koli", Ruling R25); the code says `pack` too.

## Setup

```powershell
cd cases\size-and-pack
..\..\.venv\Scripts\python -m pip install -e ..\shared                       # retail_analytics (source, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data                      # retail_lab_data + the pinned generator perakende_veri
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation  # the engine and the metrics
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\store-clustering    # the scope (the same 69 stores), k-means, new-store assignment
..\..\.venv\Scripts\python -m pip install --no-deps -e ".[dev]"
```

Library versions as in the Initial allocation case (`pyproject.toml`: lightgbm < 4.6,
scikit-learn < 1.8); they are in the run cache key. **Data:** the English
`data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`).

## Tests

From `cases\size-and-pack`, with `set PYTHONIOENCODING=utf-8` on Windows:

    ..\..\.venv\Scripts\python -m pytest -q -m "not data"     # toy tables + SMALL-world engine runs (~8 min, peak ~1.2 GB)
    ..\..\.venv\Scripts\python -m pytest -q -m data           # the real English v4 data (FULL world, ~8 GB)
    ..\..\.venv\Scripts\python -m pytest -q -m parity         # rule B parity (needs output/parity/, below)

`test_runner.py` and `test_game.py` run the engine on the SMALL world in a temporary cache (one
process at a time). `test_leak.py` is the AST lock (below).

## Names

| English | Turkish |
|---|---|
| package `size_and_pack`, folder `cases/size-and-pack` | `beden_paket`, `vakalar/beden-paket` |
| `constants`, `source`, `curve`, `pack_design`, `policy`, `simulation`, `runner`, `game`, `referee`, `curve_metrics`, `story`, `story_run` | `sabitler`, `kaynak`, `egri`, `paket_tasarim`, `politika`, `simulasyon`, `kosucu`, `oyun`, `hakem`, `olcutler_egri`, `hikaye_sec`, `hikaye_kos` |
| `ordering` | — (new, see Canonical order) |
| `analysis.py`, `scenarios.py`, `report.py`, `tests/fake_report.py` | `analiz.py`, `senaryolar.py`, `rapor.py`, `tests/sahte_rapor.py` |
| `site_demos.py` | — (new: rule B demo file) |
| `output/` (`runs/`, `game.json`, `analysis.json`, `story.json`, `progress.jsonl`, `report.txt`, `small/`) | `cikti/` (`kosular/`, `oyun.json`, `analiz.json`, `hikaye.json`, `ilerleme.jsonl`, `rapor.txt`, `kucuk/`) |
| CLI `runner validation --path --scale`, `game grid --block --scale --name`, `story_run --no-referee --output`, `analysis.py --scale`, `report.py --draft --small` | `kosucu dogrulama --yol --olcek`, `oyun izgara --blok --olcek --ad`, `hikaye_kos --gizlisiz --cikti`, `analiz.py --olcek`, `rapor.py --taslak --kucuk` |
| arms `validation`, `p1`, `p2`, `p1_12`, `p3_12`, `pm_12`, `p2_12`, `p1_14`, `p2_raw`; not run `p3`, `p4`, `pm`, `po` | `dogrulama`, … , `p2_ham`; `p3`, `p4`, `pm`, `pk` |
| blocks `main`, `ablation`, `paths`, `all`; path runs `path<p>_<arm>` | `ana`, `ablasyon`, `yol`, `hepsi`; `y<p>_<kol>` |
| K `store` (store-specific), `fixed` (p1_14); methods `full`, `alternating`, `mip`, `fixed` | `magaza`, `sabit`; `tam`, `donusumlu`, `mip`, `sabit` |
| profiles `small`, `medium`, `large`; curve sources `store`, `profile`, `chain`; curves `corrected`, `raw`, `shrunk` | `kucuk`, `orta`, `buyuk`; `magaza`, `profil`, `zincir`; `duzeltilmis`, `ham`, `daraltilmis` |
| size-share columns `s1`…`s5`; hidden `size_shift` | `b1`…`b5`; `beden_kayma` |
| designed pack ids `PK01_00` (standard id, `_`, pattern index) | `PKD00-PKT01` |
| `Curve`, `Design`, `PackChoice`, `ShippedInitialAllocation`, `Preparation`, `PackRecorder`, `Arm`, `Setup`, `PathInputs`, `Step`, `Story` | `Egri`, `Tasarim`, `PaketSecimi`, `GidenIlkDagitim`, `Hazirlik`, `PaketKaydi`, `Kol`, `Ortam`, `YolGirdisi`, `Kademe`, `Hikaye` |
| report sections DATA, PACK, CURVE, DESIGN, ARMS, PATHS, K CURVE, ABLATION, CLUSTERING CROSSTAB, STORY, DEMO, NARRATIVE ASSUMPTIONS, CONSERVATION; `QUESTION n ·` | VERİ, PAKET, EĞRİ, TASARIM, KOLLAR, YOLLAR, K EĞRİSİ, ABLASYON, KÜMELEME ÇAPRAZI, HİKÂYE, DEMO, ANLATI VARSAYIMLARI, KORUNUM; `SORU n ·` |

Every name the case gives its own modules, files, CLI, arms, blocks, classes, functions,
constants, JSON keys, columns, values and report labels is in `glossary/library.tsv`, kinds
`sp_*` (959 rows with the four demo measures under `measure`); the hidden store table and the
size shift under `sp_hidden` (in library.tsv, not hidden.tsv, as Store clustering does: the
leak tests of other cases treat every hidden.tsv name as hidden). The business terms are the
glossary's (size curve, size ratio, pack, censored demand, broken size set, initial
allocation). Ali and Veli keep their names. Money is TRY.

**Designed pack ids.** The simulation adds the designed packs to the generator's (Turkish-side)
pack table with ids `PKT01_00`, which the glossary's pack-id rule (codes.tsv `PKT` → `PK`, digits
and underscores) relabels to `PK01_00`; so the Initial allocation engine's English `World`, its
table relabelling and its clip table work unchanged. The id text changes no number (a pack's
index is its first appearance in the table, after the standard packs).

## The engine and the doors

The simulation runs on the Initial allocation case's English engine
(`initial_allocation.engine`): `simulation.world_copy` appends the designed packs to the
generator's world (`dataclasses.replace`) and wraps it in the engine's English `World`;
`simulation.run` replays the Turkish `kos` step by step with the engine's pieces (recorders,
`_Hook`, `truth_table`, table relabelling, the cache writer and readers). `simulation.py` and
`referee.py` are the case's only doors to the generator (`perakende_veri`; the referee reads the
hidden `size_shift` and the true size shares); the decision modules (`constants`, `source`,
`curve`, `pack_design`, `policy`, `story`, `ordering`) import neither them nor the glossary nor
any referee, directly or transitively, and read no hidden field (`tests/test_leak.py`). The
curve does not read the published `shipment` table (spec §0/13).

## Canonical order

The Turkish case sorts ids and labels as text; its numbers depend on that order in places
(float sums of the size shares run option by option in sorted option order; the
largest-remainder tie-break of the 12- and 14-unit `ns` conversion runs in store order; the
story's scene order breaks ties by option and store id) and the report prints counts and
crosstabs in label order. English labels sort differently (colour codes in option ids;
`small / medium / large` against `kucuk / orta / buyuk`; `store / profile / chain` against
`magaza / profil / zincir`). Every such sort goes through `size_and_pack/ordering.py`: the shared
keys of `retail_analytics.order` and `initial_allocation.ordering` (ids, size sets) plus three
Turkish-order tuples (`profile`, `curve_source`, `line_group`), proven against the glossary in
`tests/test_ordering.py`. Metric-name lists sort by their Turkish names (`runner.metric_key`).

## Running

Every command from `cases\size-and-pack`, with the repo venv, in this order (the Turkish run's
measured times; the English engine adds the relabelling of every run, about twice the time on the
SMALL world). FULL runs peak at ~8 GB; run nothing else heavy beside them.

    # 1. validation arm: does it reproduce Initial allocation's lumoda run exactly (path 0 FULL 508 s, peak 7.18 GB)?
    #    Needs Initial allocation's cached lumoda run and its game.json / paths.json, else exit 1
    ..\..\.venv\Scripts\python -m size_and_pack.runner validation            # --path P for path P
    # 2. the game grid: 23 simulations, 25 records; output/game.json (the first 21 simulations ~3–3.3 h)
    ..\..\.venv\Scripts\python -m size_and_pack.game grid --block main       # path 0: validation … p1_14
    ..\..\.venv\Scripts\python -m size_and_pack.game grid --block ablation   # path 0: p2_raw
    ..\..\.venv\Scripts\python -m size_and_pack.game grid --block paths      # paths 1–4
    # 3. run-free diagnostics: curve, design, K curve, oracle, DC; output/analysis.json (no simulation)
    ..\..\.venv\Scripts\python analysis.py
    # 4. the story scene (measurement side; the referee only checks); output/story.json
    ..\..\.venv\Scripts\python -m size_and_pack.story_run
    # 5. the demo file: under rule B, the Turkish site file translated (site_demos.py, below);
    #    after an English full run: ..\..\.venv\Scripts\python scenarios.py
    # 6. report: every number of the articles
    ..\..\.venv\Scripts\python report.py > output\report.txt                # --draft: stale or missing inputs, exit 2

`--scale SMALL` (grid, analysis) writes to `output/small/`; `report.py --small` reads it (always a
draft). The report reads no data and runs nothing; a stale input, a demo file that differs from
`scenarios.build_content()` or a broken conservation check leaves stdout empty (exit 1).

Number check (after the articles are written; rule B: against the Turkish report):

    ..\..\.venv\Scripts\python -m retail_analytics.number_check ^
        --articles ..\..\site\src\content\article\assortment\size-and-pack --report <Turkish rapor.txt>

## Cache layers

| Layer | Where | Key | When it changes |
|---|---|---|---|
| Simulations | `output/runs/<name>_<key[:20]>` | the Initial allocation engine's `key_content` (name, parameters = path, season, patterns, digest of the added pack rows; the injected policies' types and `parameters()` identities: the assignment, the pack map, the `ns` digest; seeds, scale, days, the engine's code digest, the v4 fingerprint, library versions) + `case` = the digest of `SIMULATION_MODULES` (`__init__`, `constants`, `ordering`, `policy`, `simulation`) | a new key, a new run |
| Measurements | `output/game.json` | per record the run key + `measure_code` (`game.MEASURE_DIGEST`: `runner.py`, Initial allocation's `metrics.py`, `game.MEASURE_FUNCTIONS`, `MEASURE_VERSION`) | `game grid` measures again from the cache (~40 min FULL) |
| Diagnostics | `output/analysis.json` | `code` (every package module but `story*`, and `analysis.py`) | `analysis.py` again |
| Story | `output/story.json` | `code` (`story_run.CODE_MODULES`) | `story_run` again |
| Demo | `site/src/data/scenarios/size-and-pack.json` | `version` (content digest; rule B: the Turkish file's) | `site_demos.py` / `scenarios.py` |

`constants.py` is in the simulation key: change it and everything runs again; measurement and
report constants live in their own modules (Ruling R18). Initial allocation's cache is opened
read-only (`runner.read_only_record`) and never written.

## Rule B: parity and the demo file

`tests/test_parity.py` (`pytest -m parity`) compares this code with the Turkish code, exactly,
through the glossary (`tests/parity/compare.py`, `lines.py`):

- **SMALL world** (`tests/parity/small_tr.py` in a Turkish venv, `small_en.py` here): the whole
  grid (25 records, every metric, conservation, conversion, design, pre-check, path info) and per
  path every curve field, every arm's design under both DC definitions, ns, weights, DC tables,
  Lumoda's initial allocation table, the K curve and the oracle check: 51,135 values, equal.
  `analysis_tr.py` / `analysis_en.py`: `analysis.json` at SMALL, 863 values, equal.
- **Report**: the Turkish report of its fake inputs (`tests/parity/tr_fake_report.py`) against
  the English report of `tests/fake_report.py`, line by line (every number with its printed
  decimals and sign, every id in order): 435 lines, 3,246 numbers, 16 ids, equal. The SMALL draft
  reports on the outputs above (`small_report_tr.py` / `small_report_en.py`, each with its SMALL
  demo file and Store clustering's tracked clusters): 430 lines, 3,227 numbers, 20 ids, equal.

Reproduce (one engine process at a time; Turkish side ~7 min, English ~15 min, ~1.2 GB each):

    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\beden-paket;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\ortak
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py output\parity\small_tr.json
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\analysis_tr.py output\parity\analysis_tr.json
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_report_tr.py output\parity\small_report_tr.txt
    C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\tr_fake_report.py output\parity\tr_fake_report.txt
    set PYTHONPATH=
    ..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en.json
    ..\..\.venv\Scripts\python tests\parity\analysis_en.py output\parity\analysis_en.json
    ..\..\.venv\Scripts\python -m pytest -q -m parity

`site_demos.py` writes `site/src/data/scenarios/size-and-pack.json` from the Turkish site's
`beden-koli.json` (`LUMODA_TR_SCENARIOS` overrides its folder): names through the glossary
(`sp_demo`, `sp_key`, `sp_arm`, `measure`), labels from `scenarios.PARAMETERS`, every number
untouched (`tests/test_site_demos.py`). The series' `demo: true` comes with the articles.

## The Turkish full run (for the articles)

The Turkish outputs (`vakalar/beden-paket/cikti/`, `rapor.txt`) are not on this machine. The
Turkish report needs the Turkish Initial allocation run's outputs (its cached `lumoda` and
`y1…y4_lumoda` runs, `cikti/oyun.json`, `cikti/yollar.json`; its validation and the KORUNUM key
checks compare with them) and Store clustering's tracked `kumeler.json`; so it runs after the
Turkish allocation full run, in the same venv (the library versions are in the cache keys):

    cd C:\Claude\perakendeanalitigi\vakalar\beden-paket
    set PYTHONIOENCODING=utf-8
    set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\beden-paket;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme
    set PY=C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python
    %PY% -m beden_paket.kosucu dogrulama                 & rem ~8.5 min, peak ~7.2 GB
    %PY% -m beden_paket.oyun izgara --blok ana           & rem the grid: ~3–3.5 h in all, ~8 GB, ~4 GB disk
    %PY% -m beden_paket.oyun izgara --blok ablasyon
    %PY% -m beden_paket.oyun izgara --blok yol
    %PY% analiz.py                                       & rem a few minutes, no simulation
    %PY% -m beden_paket.hikaye_kos                       & rem ~1 min (builds the FULL world once)
    %PY% -c "import json, senaryolar; print(senaryolar.uret() == json.loads(senaryolar.HEDEF.read_text(encoding='utf-8')))"
    %PY% rapor.py > cikti\rapor.txt

`senaryolar.py` would rewrite the Turkish site's tracked `beden-koli.json`; check equality
instead (the line above must print True, else the published demo is stale and the report refuses).

## Principles, definitions, the scene, known limits

As in the Turkish README (`vakalar/beden-paket/README.md`), unchanged by the port: readable
curves (≥ 500 units), censoring correction, shrinkage and κ, the profiles and the fallback curve,
the mismatch measure, the arms (Rulings R10–R23), the DC definitions (R16), the first-four-weeks
headline metrics (R19), the story ladder (step 4 scene; the alternative), and the known limits
(the answer key exists only in simulation; small censoring; shrinkage has no effect; κ at the grid
edge; the replenishment knows the curve; 12- and 14-unit arms approximately the same goods; one
chain, one decision day).
