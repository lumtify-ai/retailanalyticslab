# retail-analytics

The shared library of the cases: lost-sales estimators and their evaluation on the
English Lumoda v4 data. Ported from the Turkish edition's `vakalar/ortak`
(`perakende_analitik`); every number it gives equals the Turkish library's, and
`tests/test_parity.py` proves it.

## Setup

```powershell
cd cases\shared
..\..\.venv\Scripts\python -m pip install -e ".[dev]"
..\..\.venv\Scripts\python -m pytest -q              # unit tests + real-data tests (~2 min)
..\..\.venv\Scripts\python -m pytest -q -m parity    # parity with the Turkish library (~1 h)
```

Data: the English `data/output/en/lumoda-v4.duckdb` (`cd data`, then
`python -m retail_lab_data.build_tr` and `python -m retail_lab_data.relabel`), or
any English `lumoda-v4.duckdb` named by the `LUMODA_V4_DB` environment variable.
Without it, tests marked `data` are skipped. The referee also needs the pinned
generator `perakende-veri` and the glossary package `retail-lab-data`; both come with
`data/` (`pip install -e ../../data`).

## Modules

| Module | Turkish | What it does |
|---|---|---|
| `source` | `kaynak` | read-only connection to v4; `clean_sales` (duplicated sales rows dropped), `assortment_cells` (store × SKU assortment; phantom stock dropped) |
| `stock` | `stok` | daily stock and day state (`in_stock` / `sold_out` / `out_of_stock`): `daily_store` (rebuilt from the Monday snapshot), `daily_online` (from DC stock); eligible cell-days only |
| `features` | `ozellikler` | observable features per cell-day (`add`): calendar, special days, markdown and promotion rate, product age, product and store attributes, channel; `transit_days` |
| `multipliers` | `carpanlar` | Simple's day profile, from the in-stock days of 2023–2024: weekday (per channel), special day, promotion ε̂ (difference in differences; in the profile) and markdown ε̂ (report only), life cycle, size share |
| `demand` | `talep` | the estimators (`fit(observations)`, `predict(cell_days)`): `Naive` (last 28 days), `Simple` (±14 days, with the day profile; `decision_date=t`: nothing on or after `t` is seen), `ML` (LightGBM, Poisson, 4 M in-stock SKU-days of 2023–2024); `neighbour_rates` |
| `lost_sales` | `kayip` | the lost-sales write-up (`write_losses`: λ̂ on `out_of_stock`, the Poisson conditional excess on `sold_out`, `lost_sales_plain` for comparison) and totals (`summary`: units, TRY at ticket price, gross margin) |
| `cause_tree` | `agac` | the cause tree (`assign_causes`): one branch per lost cell-day (logistics, store, allocation, supply, planning, unknown) |
| `referee` | `hakem` | the only door to the hidden truth: reruns v4, takes the unmet demand per cell-day (`own_sales`, `unmet_demand`, `substituted`, `permanent_loss`), relabels the generator's Turkish ids through the glossary, checks the run against the published data, writes `output/referee/`. `python -m retail_analytics.referee` (minutes, ~5 GB); `referee.read()` |
| `evaluate` | `degerlendir` | estimate ↔ referee (2025): `match`, `metrics` (WAPE, bias), `breakdowns`, `decomposition`, `outside_assortment`; takes the referee table as an argument, does not import `referee` |
| `prepare` | `hazirlik` | the preparation steps the cases call: `write_daily`, `write_multipliers`, `multipliers_closed` (decision-date multipliers: closed seasons only), `estimator` (naive / simple / ml), `write_lost_sales`. Writes are atomic |
| `number_check` | `sayi_denetimi` | every number in the articles appears in the report file (threshold 10, English format: `1,234.5`; fenced code and the frontmatter `order` line skipped). `python -m retail_analytics.number_check --articles DIR --report FILE [--command "..."]` |
| `order` | — | the canonical order of ids and labels (below) |

Names follow the glossary: the library's own columns, values and keys are in
`glossary/library.tsv`, the hidden truth in `glossary/hidden.tsv`, published columns
in `glossary/columns.tsv`. Money is TRY.

## Leak rule

The estimators read only the published tables and never see the hidden truth.
`perakende_veri` (the package that makes the hidden truth) and `retail_lab_data` (its
glossary) are imported in `referee.py` alone; no module of the package imports
`referee`. `evaluate` takes the referee table as an argument; the case's report reads
it with `referee.read()` and hands it over. `tests/test_leak.py` scans every file of
the package with `ast` and locks the rule.

Decision-date rule: `Simple(decision_date=t)` sees no row on or after `t` (sales,
stock state, the row's existence); `prepare.multipliers_closed(con, daily, t)` gives
its multipliers. `tests/test_decision_date.py` corrupts the rows after `t` every way
and checks the estimates before `t` stay exactly the same.

## Canonical order

Some numbers depend on the order of ids and labels: the daily table is sorted by
(date, store, SKU) and ML draws its training sample by row position; categorical
codes follow the sorted labels and floating-point sums run in code order; ties break
by id; LightGBM bins categoricals by code. The Turkish edition sorts its ids and
labels as text, and the English ones sort differently (colour codes, `ONL` against
`S001`, the promotion prefixes, category names). Every sort in this library therefore
goes through `order`, whose keys put English ids and labels in the Turkish edition's
order. They hold English codes only; `tests/test_order.py` proves against the glossary
that each reproduces the Turkish order.

## Parity

`tests/test_parity.py` runs the Turkish library in its own venv on the Turkish data
and this library on the English data through one plan (`tests/parity/plan.py`),
translates the Turkish output through the glossary and compares: every count,
integer and float exactly (no tolerance anywhere), rows in the same order, categories
in the same order. The daily table is compared in full (2023–2025); the rest runs on
seven stores and online chosen to cover every code path. See the test's docstring for
the environment variables (`LUMODA_TR_SHARED_PYTHON`, `LUMODA_TR_V4_DB`,
`LUMODA_PARITY_DIR`, `LUMODA_PARITY_REUSE`).
