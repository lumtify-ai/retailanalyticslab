# SKU rationalisation (narrowing the collection)

The SKU rationalisation case on the English Lumoda v4 data and the v4 engine (stage "Collection
development", series SKU rationalisation): on the decision day, the day the season's first initial order goes
to the supplier, decide which of the season's 210 Collection options get no goods at all, and measure what
cutting them does to the chain's contribution in the same engine, on the same demand paths. Five arms in two
game seasons (AW24, SS25) and on five demand paths:

- `lumoda`: cuts nothing; the baseline.
- `rule`: cuts the bottom 10% of the season's Collection options by planned units (depth sweep 5% and 20%:
  `rule_d05`, `rule_d20`).
- `model`: for each option the carry-or-cut sum, **net = m·S − a·(q − S) − p·m·S**; cuts the options with
  net < 0.
- `oracle_demand`: the model's sum with the true demand.
- `oracle_share`: the model's sum with the true share of demand that moves to a neighbour.

Ported from the Turkish edition's `vakalar/rasyonalizasyon` (package `rasyonalizasyon`, series "Koleksiyonu
Daraltmak"). Design: the Turkish edition's `docs/superpowers/specs/2026-12-05-sku-rasyonalizasyonu-design.md`
(`docs/` is a separate repository; the rulings R1–R25 are cited in the code).

Every number of the series' articles and of the demo dial (`site/src/data/scenarios/sku-rationalisation.json`)
comes from the case's report; under rule B that is the Turkish full run's `rapor.txt` (below). This file gives
no numbers: the results are in the report, by section.

## Rule B: where the numbers come from

The owner's rule B (2026-12-04; CLAUDE.md "Source of truth") applies: there is **no English full run** (65
FULL runs, hours). Instead:

1. **The code is proven equal on the SMALL world and on the fake report** (below, "Parity").
2. **The articles' numbers come from the Turkish full run's report**,
   `C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon\cikti\rapor.txt` (a final report, no `TASLAK`
   mark). `number_check.py` checks the English articles against it by default (Turkish number format; a draft
   is rejected); `--english` checks against this repo's `output/report.txt` instead:

       ..\..\.venv\Scripts\python number_check.py
       ..\..\.venv\Scripts\python number_check.py --english

   The articles' directory is `site/src/content/article/collection/sku-rationalisation` (stage `koleksiyon` →
   `collection`, algorithm slug `sku-rasyonalizasyonu` → `sku-rationalisation`, the series and its six
   articles in `glossary/site.tsv`). `tests/test_articles.py` makes the same check and also that each English
   article prints the same numbers, as many times, as its Turkish one. A Turkish article figure the report does
   not back is stale: the report wins (none was found).
3. **The site's demo dial is the Turkish run's, translated.** `site_demo.py` reads the Turkish site's
   `site/src/data/senaryolar/sku-rasyonalizasyonu.json` (`LUMODA_TR_SCENARIOS` overrides the folder) and
   writes `site/src/data/scenarios/sku-rationalisation.json` in the form `scenarios.py` writes: parameter names
   through the glossary (kind `sr_scenario`: `arm`, `season`), values (`sr_value`: `rule`, `oracle_demand`,
   `oracle_share`, `winter`, `summer`), cards (`measure`: `cut_options`, `carried_options`, `cut_plan_units`,
   `cut_demand_units`, `moved_to_neighbour_units`, `lost_demand_units`, `subcategory_gap_mtry`), labels from
   `scenarios.parameters` (the arm axis names the demo subcategory, translated through the glossary's
   subcategory domain), numbers untouched, `version` the Turkish file's. `tests/test_site_demo.py` checks every
   number (value, type, order: 5 arms × 2 seasons × 7 cards), the form, the names, the slug and that the file
   is fresh. The series has `demo: true` (owner's policy: a series with a dial shows it); the dial
   is embedded in the last article.

       ..\..\.venv\Scripts\python site_demo.py

## Setup

Python 3.12, the repo venv.

```powershell
cd cases\sku-rationalisation
..\..\.venv\Scripts\python -m pip install -e ..\shared                         # retail_analytics (source, order, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data                        # retail_lab_data + the pinned generator (with ilk_alim_carpani)
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\initial-allocation   # the v4 engine, recorder and run cache
..\..\.venv\Scripts\python -m pip install --no-deps -e ..\markdown-calendar    # the markdown TRY measure
..\..\.venv\Scripts\python -m pip install --no-deps -e ".[dev]"
```

**Data.** The English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`). Tests marked `data` skip without
it.

## Tests

Commands from `cases\sku-rationalisation`; in a Windows console `set PYTHONIOENCODING=utf-8`.

    ..\..\.venv\Scripts\python -m pytest -q                                 # default: everything but parity
    ..\..\.venv\Scripts\python -m pytest -q -m "not data and not parity"    # quick suite: toy fixtures
    ..\..\.venv\Scripts\python -m pytest -q -m "data and slow"              # FULL equivalence (~4 min, ~8 GB)
    ..\..\.venv\Scripts\python -m pytest -q -m parity                       # parity (rule B; below)

The unit tests are the Turkish tests ported one for one (same assertions, same numbers) on the toy worlds
`tests/toy.py` (decision moment) and `tests/toy_run.py` (metrics), the SMALL world (`tests/conftest.py`) and the
fake report inputs (`tests/fake_report.py`). The default suite takes about 30 minutes (the SMALL runs and the
transfer estimate's `data` tests on the full v4). Added here: `test_ordering.py` (the canonical order, proved
against the glossary), `test_glossary_names.py` (every ported name is a glossary row), `test_site_demo.py`,
`test_number_check.py`, `test_parity.py`. The lock on the decision modules is `test_leak.py`.

## Running (optional under rule B)

The commands stand for an English full run, should one be made; under rule B the articles' numbers come from
the Turkish report. In this order:

    ..\..\.venv\Scripts\python -m sku_rationalisation.game grid --block path0 --block paths --block depth
    ..\..\.venv\Scripts\python -m sku_rationalisation.game measure          # --force: measure again
    ..\..\.venv\Scripts\python analysis.py
    ..\..\.venv\Scripts\python -m sku_rationalisation.story
    ..\..\.venv\Scripts\python scenarios.py                                 # under rule B site_demo.py writes the dial
    ..\..\.venv\Scripts\python report.py > output\report.txt

`--scale SMALL` (outputs in `output/small/`) and `report.py --small` are for development: the SMALL report is
always a draft. `report.py --draft` skips the sections resting on a missing input. The report reads no data
and runs no simulation; a missing or stale input or a failed conservation check empties stdout (exit 1).

## Names

| English | Turkish |
|---|---|
| package `sku_rationalisation` | `rasyonalizasyon` |
| `constants`, `ordering` (new), `source`, `demand_transfer`, `rule`, `model` (decision modules) | `sabitler`, —, `kaynak`, `gecis`, `kural`, `model` |
| `referee`, `wrapper`, `simulation`, `metrics`, `game`, `story` | `hakem`, `sarmalayici`, `simulasyon`, `olcutler`, `oyun`, `hikaye` |
| `analysis.py`, `report.py`, `scenarios.py`, `number_check.py`, `site_demo.py` (new) | `analiz.py`, `rapor.py`, `senaryolar.py`, `sayi_denetimi.py`, — |
| `tests/toy.py`, `tests/toy_run.py`, `tests/fake_report.py`, `tests/test_leak.py`, `tests/test_decision_moment.py` | `oyuncak.py`, `oyuncak_kosu.py`, `sahte_rapor.py`, `test_sizinti.py`, `test_karar_ani.py` |
| `output/` (`runs/`, `decisions/`, `inputs/`, `published/`, `game.json`, `analysis.json`, `story.json`, `progress.jsonl`, `report.txt`, `small/`) | `cikti/` (`kosular/`, `kararlar/`, `girdiler/`, `yayimlanan/`, `oyun.json`, `analiz.json`, `hikaye.json`, `ilerleme.jsonl`, `rapor.txt`, `kucuk/`) |
| CLI `grid`, `measure --force`, `--block`, `--path`, `--no-stop`, `--scale FULL\|SMALL`; `report.py --draft --small`; `scenarios.py --from-story` | `izgara`, `olc --zorla`, `--blok`, `--yol`, `--durmadan`, `--olcek TAM\|KUCUK`; `--taslak --kucuk`; `--hikayeden` |
| blocks `path0`, `paths`, `depth` | `yol0`, `yollar`, `derinlik` |
| arms `lumoda`, `rule`, `rule_d05`, `rule_d20`, `model`, `oracle_demand`, `oracle_share` | `lumoda`, `kural`, `kural_d05`, `kural_d20`, `model`, `kahin_talep`, `kahin_pay` |
| runs `lumoda`, `rule_AW24`, `p2_oracle_demand_SS25`, `p3_lumoda` | `lumoda`, `kural_AW24`, `y2_kahin_talep_SS25`, `y3_lumoda` |
| `Cut`, `Prepared`, `RunSpec`, `Setup`, `GamePath`, `Stop`, `Inputs`, `Panel`, `Source`, `ReportData`, `Missing` | `Kesme`, `Hazirlik`, `Kosum`, `Ortam`, `Yol`, `Durdur`, `Girdi`, `Panel`, `Kaynak`, `Veri`, `Eksik` |
| report sections DISCOVERY, TRANSFER, CUTS, HEADLINE, ORACLES, DIAGNOSIS, DEPTH, SCENE, DEMO, LIMITS, CONSERVATION; mark DRAFT | KEŞİF, GEÇİŞ, KESME, MANŞET, KÂHİNLER, TEŞHİS, DERİNLİK, SAHNE, DEMO, SINIRLAR, KORUNUM; TASLAK |
| demo dial `arm` × `season` (`winter`, `summer`) | `kol` × `sezon` (`kis`, `yaz`) |

Every name the case gives its modules, files, CLI, blocks, runs, arms, keys, columns, report sections,
classes, functions and constants is in `glossary/library.tsv`, kinds `sr_*` (constants, functions, private
helpers, methods, fields, classes, game keys, story keys, analysis keys, columns, values, scenario keys, report
sections, blocks, CLI, files, test helpers) and the seven demo cards under `measure`. Published columns are in
`glossary/columns.tsv`, values in `values.tsv`, the hidden truth in `hidden.tsv`. Money is TRY (the report's
million TRY).

## English differences

The port changes no rule and no number; these differences are deliberate.

- **Run names** on path p > 0 are `p<path>_<arm>…` (Turkish `y<path>_`).
- **Canonical order.** The Turkish case sorts ids and labels as text, and numbers depend on that order (the
  history's and daily sales' row order under the margin's and the demand ratio's float sums, the transfer
  panel's stores, groups and pairs, rule ties by option id, the leftover sum over SKUs, the neighbours' margin
  sums, candidate ties, the cost table's arm order). English ids and labels sort differently, so every such
  sort goes through `sku_rationalisation.ordering` (on the shared `retail_analytics.order`), with the arm tuple
  in the order of the Turkish arm names (proved in `tests/test_ordering.py`). `ordering` is a decision module.
- **The multiplier identity speaks Turkish.** The pinned generator's world builder (`ilk_alim_carpani`) and
  its identity (`ilk_alim_carpani_kimligi`) take the generator's option ids, so `simulation` maps the English
  option ids back through the glossary (`turkish_option_id`, `turkish_multipliers`, `multiplier_identity`)
  before building a cut world; an id that does not translate back raises `KeyError`.
- **DuckDB 2.** `source.daily_sales` orders by the canonical option key in an outer query (the binder rejects
  that expression beside the `group by`).
- **Two helper names** differ from a word-for-word reading to keep the glossary one-to-one:
  `demand_transfer.pool_shares` (Turkish `havuzla`; `story.pool` is `havuz`) and `report.spec_for` (Turkish
  `kosum`; `game.run_spec` is `kos_kosum`).

## Parity

The parity tests (`tests/test_parity.py`, `pytest -m parity`; they skip without the parity outputs) compare
this case with the Turkish code through the glossary (`tests/parity/translate.py`: keys and names through the
glossary, run names `kural_d05_AW24` → `rule_d05_AW24`, `y2_kahin_pay_SS25` → `p2_oracle_share_SS25`; numbers
equal; strings with the same digits, digit-free strings their glossary names; identities, timings and sizes
skipped).

- **Fake report** (seconds): the Turkish report of `tests/sahte_rapor.py` against this case's report of
  `tests/fake_report.py`, line by line (`tests/parity/lines.py`).
- **SMALL world** (about 40 minutes a side): each side runs the whole pipeline on the generator's SMALL world:
  the grid (65 runs, 35 distinct run folders: an arm that cuts nothing is its path's Lumoda run), the
  measurement, the analysis, the story, the demo file and the report (`--small`, always a draft). Compared: per
  run the digest of every decision log, of every numeric column of every table and of the hidden truth, the
  row counts and truth totals; the transfer-share inputs and the valuation tables as frames; the game record,
  the decision records, the analysis and the story parts as JSON; the report line by line.
- **The SMALL world has no scene.** No game season there has candidates in both directions, so the Turkish
  `hikaye.sahne_sezonu` raises `ValueError` and so does the English `story.scene_season`; neither side writes
  the story or the demo file. Both runners record the error and write the story's measurement without the
  scene (`hikaye_parcalari.json` / `story_parts.json`: per season the rule's option table, the Collection
  base, the pool and the candidates, and the demo measurement), which is compared instead.
- **One tolerance, proven in the Turkish code.** Money summed in DuckDB without a fixed order of the additions
  changes in its last bits from run to run in either edition: the measurement's revenue, cost of goods sold
  and contribution (`sum(revenue)` in the sales total) with the gaps and cost-table figures computed from them,
  and the model's and oracles' valuation (through the history's `sum(revenue)`, which sets the margin's price
  realisation) with the analysis's oracle minimum. Three fresh Turkish valuations of path 0 differ from each
  other in most of their numbers and three fresh Turkish measurements of one Lumoda run in exactly these
  contribution fields, while every cut and count stays the same. These fields are compared to a millionth of a
  lira (`test_parity.TOLERANT`); `test_only_the_duckdb_sums_need_the_tolerance` shows that nothing else
  differs. The report's printed values are exact.

```powershell
# Turkish side (its own venv; nothing installed into it; the Turkish cikti/ is not touched)
cd C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\rasyonalizasyon;C:\Claude\perakendeanalitigi\vakalar\allocation;C:\Claude\perakendeanalitigi\vakalar\kumeleme;C:\Claude\perakendeanalitigi\vakalar\markdown
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\sku-rationalisation\tests\parity\tr_fake_report.py C:\Claude\retailanalyticslab\cases\sku-rationalisation\output\parity\tr_fake_report.txt
C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python C:\Claude\retailanalyticslab\cases\sku-rationalisation\tests\parity\small_tr.py C:\Claude\retailanalyticslab\cases\sku-rationalisation\output\parity\small_tr
# English side
set PYTHONPATH=
cd C:\Claude\retailanalyticslab\cases\sku-rationalisation
..\..\.venv\Scripts\python tests\parity\en_fake_report.py output\parity\en_fake_report.txt
..\..\.venv\Scripts\python tests\parity\small_en.py output\parity\small_en
..\..\.venv\Scripts\python -m pytest -q -m parity
```

Run the two SMALL sides one after the other, on a quiet machine. On Windows the Turkish run can stop on a
transient `PermissionError` while it renames a finished run folder; delete the partial `.yaziliyor` folder and
start it again (the cached runs are reused).
