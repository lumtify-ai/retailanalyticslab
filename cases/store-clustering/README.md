# Store clustering: store groups

The store clustering case on the English Lumoda v4 data: Lumoda's current rule-based groups (region,
sales volume grade, the two crossed, location) against the clusters machine learning finds in the sales
data, on the same stores; how well they fit the hidden segment, how stable they are, how a new store is
assigned, and above all the decision quality (Initial Allocation's cluster arms). Every number of the series
`/store-clustering/store-grouping/` (6 articles) and of its demo dial (15 combinations) comes from here, from
`output/report.txt`. Ported from the Turkish edition's `vakalar/kumeleme` (package `kumeleme`); every number
must equal the Turkish run's, and `tests/test_parity.py` shows it (below). Design: the Turkish spec
`2026-10-20-magaza-kumeleme-design` (Rulings R1–R10).

The cluster arms' Initial Allocation results are in the CLUSTER section of
`cases/initial-allocation/output/report.txt`; this case gives it only its input (`clusters.json`,
`store_clustering.cluster_share`). Reading order: Setup → Running → Names → Canonical order → Parity →
Definitions and limits.

## Setup

```powershell
cd cases\store-clustering
..\..\.venv\Scripts\python -m pip install -e ..\shared              # retail_analytics (source, number check)
..\..\.venv\Scripts\python -m pip install -e ..\..\data             # retail_lab_data + the pinned generator (referee and tests)
..\..\.venv\Scripts\python -m pip install --no-deps -e ".[dev]"
```

Library versions in the same band as Initial Allocation, which imports this package (`pyproject.toml`):
scikit-learn 1.7.2, numpy 2.5.5, pandas 2.3.3, duckdb 2.0.1, scipy 1.18.1, threadpoolctl. The Turkish run
used scikit-learn 1.7.2, numpy 2.5.4, pandas 2.3.3, duckdb 1.5.6; the SMALL-world parity (below) is
bit-identical across that difference.

**Data.** The English `data/output/en/lumoda-v4.duckdb` (or `LUMODA_V4_DB`). The referee rebuilds the
published FULL world with the pinned generator (no simulation).

## Running

Every command from `cases\store-clustering`, with the repo venv; on Windows `set PYTHONIOENCODING=utf-8`.

```powershell
# 1. The run (the Turkish run: ~3–4 min): output/result.json, output/story.json and clusters.json (in git)
..\..\.venv\Scripts\python -m store_clustering.game

# 2. The demo dial (from result.json only): site/src/data/scenarios/store-grouping.json
..\..\.venv\Scripts\python scenarios.py

# 3. The report (seconds; reads no data; stdout empty and exit 1 if an input is stale or a conservation
#    check breaks; --draft prints a stale run, exit 2)
..\..\.venv\Scripts\python report.py > output\report.txt

# optional: choose the story scene again on its own (output/story.json; --no-hidden, --force A,B,C,D)
..\..\.venv\Scripts\python -m store_clustering.story_run

# 4. Every number of the articles is in the report (after the articles are written)
..\..\.venv\Scripts\python -m retail_analytics.number_check ^
    --articles ..\..\site\src\content\article\store-clustering\store-grouping --report output\report.txt
```

**Time and memory.** The Turkish run measured ~3–4 min for step 1 (the report seconds); peak memory was not
recorded. The run holds one year of raw sales in pandas three times over (the decision day's revenue window
and the two periods of the stability block, one at a time, ~0.5–1 GB each), the feature tables are summed in
DuckDB in 13-week slices (the S4 family's process peak ~0.6 GB in the Turkish measurement) and the referee
builds the FULL world once (~20–35 s, ~1–2 GB): expect a peak of ~2–3 GB. It does not build the daily table
and runs no simulation. `scenarios.py` runs before the report (the report checks the demo file). Initial
Allocation reads `clusters.json` (path 0) and calls `store_clustering` on the other paths: rerun its cluster
steps (2b, 3 of its README) after any change here (the package's code digest is in its paths' record).

**`clusters.json` now.** Until step 1 runs, `clusters.json` is the Turkish `kumeler.json` relabelled through
the glossary (`python -m tests.parity.seed_clusters`; the partition identities recomputed from the English
labels, the code digest and the feature identity marked "relabelled"). Initial Allocation can use it as it
is; the report refuses it (not produced from an English `result.json`), and step 1 overwrites it with the
English run's file, which the parity test then proves equal to it.

| Output | Written by | Read by |
|---|---|---|
| `output/result.json` | `store_clustering.game` | `report.py`, `scenarios.py`; carries the code digest and the v4 file's fingerprint |
| `output/story.json` | `store_clustering.game`, `store_clustering.story_run` | (the story's record) |
| `clusters.json` (git) | `store_clustering.game` (or the seed) | Initial Allocation path 0 (`game.read_clusters`) |
| `site/src/data/scenarios/store-grouping.json` | `scenarios.py` | the site's demo; the report checks it |
| `output/report.txt` | `report.py` | the number check, the parity test |

No cache: a run recomputes everything from the published data; two runs give byte-identical outputs.

Tests: `..\..\.venv\Scripts\python -m pytest -q -m "not data"` (~4 min; toy fixtures, no real data). `-m data`
needs the English v4 file (and the FULL world for the referee test); `-m parity` compares with the Turkish run
(below).

## Names

Every name the case gives its own modules, functions, constants, keys, columns and values is in
`glossary/library.tsv`, kinds `sc_*` (542 rows), the hidden store table's names and the hidden segment and
climate values included (kinds `sc_hidden`, `sc_segment`, `sc_climate`): not in `glossary/hidden.tsv`, because
the RPT and warehouse-to-store leak tests treat every English name there as a hidden field of their worlds
(`outlet` is a plain store flag in their snapshots). The names Initial Allocation imports are its kind
`ia_clustering`.

| Turkish | English |
|---|---|
| `kumeleme` (package) | `store_clustering` |
| `sabitler`, `kaynak`, `ozellikler`, `kural`, `ogren` | `constants`, `source`, `features`, `rules`, `learn` |
| `hakem`, `olcutler`, `yeni_magaza`, `kume_payi` | `referee`, `metrics`, `new_store`, `cluster_share` |
| `hikaye_sec`, `hikaye_kos`, `oyun` | `story`, `story_run`, `game` |
| `rapor.py`, `senaryolar.py`, `kumeler.json` | `report.py`, `scenarios.py`, `clusters.json` |
| `cikti/sonuc.json`, `cikti/hikaye.json` | `output/result.json`, `output/story.json` |
| K1 `bolge`, K2 `ciro_sinifi`, K3 `bolge_ciro`, K4 `konum` | `region`, `volume_grade`, `region_grade`, `location` |
| K4 labels `metropol`, `soguk`, `sicak_sahil`, `ılıman`, `karasal` | `metro`, `cold`, `warm_coast`, `temperate`, `continental` |
| blocks `karisim`, `beden`, `mevsim`, `olcek`, `*_stoklu` | `mix`, `size`, `season`, `scale`, `*_in_stock` |
| ablation families `S1+olcek`, `S1_stoklu` | `S1+scale`, `S1_in_stock` |
| hidden segments `anadolu_aile`, `metropol_genc`, `metropol_premium`, `sicak_sahil`, `soguk_iklim` | `anatolian_family`, `metro_young`, `metro_premium`, `warm_coast`, `cold_climate` |
| `oneri`, `bolme_kimligi`, `k_sec`, `kararlilik`, `bos_siluet`, `yorum` | `recommend`, `partition_identity`, `choose_k`, `stability`, `null_silhouette`, `profile` |
| `birakbir`, `ata`, `merkez` | `leave_one_out`, `assign`, `centroid` |
| `kumeler_oku`, `kod_ozeti`, `GIZLI_ALAN` (`olcum_gizli_segment`) | `read_clusters`, `code_digest`, `HIDDEN_FIELD` (`measured_hidden_segment`) |

The cast keep their names (Ali, Veli, Pelin, Pars); cities in ASCII (Istanbul, Izmir, Eskisehir, Diyarbakir).

## The boundary

The referee (`referee.py`) is the only module that imports the generator (`perakende_veri`) and the glossary
package (`retail_lab_data`): it builds the world and reads its hidden store table, which crosses into English
there, row by row: store ids through `codes.tsv`, segments and climates through `library.tsv` (the generator's
two spellings of the temperate class, `ilıman` and `ılıman`, are one English value, so the Turkish
`.replace("ilıman", "ılıman")` has no English counterpart). It also reads an English case world that keeps
the generator's as `native` (Initial Allocation's `engine.World`). `tests/test_leak.py` locks the rest: no
decision module reaches the generator, the glossary package, `retail_analytics.referee` or a measurement
module, directly or through another module.

## Canonical order

Clustering is order-sensitive, and English names sort differently from Turkish ones (`ONL` before `S001`;
`fit` before `price_segment` before `subcategory`; `mix` after `size`; High Street before Mall; the K4 and
segment labels). Every sort, crosstab, pivot, unique, groupby order and tie-break that depends on an id, a
label or a feature column name goes through `store_clustering.ordering`, whose keys rank the English values
in the order of the Turkish ones; `tests/test_ordering.py` proves each key against the glossary (the feature
key on every column name the blocks can produce, the K3 key on every region × grade cell). The places:

| Where | Turkish sort | English key |
|---|---|---|
| `features`: a block's columns, a pivot's and a rate union's columns (row sums of rates), the size sets (the curve's sum over sets), the store list, the weekly SQL order | `sorted`, `pivot_table`, `Index.union`, `ORDER BY m` | `feature_key`, attribute value keys, `size_set`, `store_id` |
| `learn`: the table's rows and columns before k-means / Ward (distance sums, k-means++ init), the null silhouette's column order (one permutation per column), canonical labels, partition identity, the profile's tie | `sort_index`, `groupby().min()`, `sorted` | `store_id`, `feature_key` |
| `rules`: equal revenues in the volume grade | `sort_values([ciro, kimlik])` | `store_id` |
| `metrics`: the labels given to sklearn (AMI sums over the contingency table in label order), the crosstab's rows and columns, the purity's tie (the first cluster with the most stores) | `np.unique`, `pd.crosstab`, `argmax` | `ordering.codes`, `ordering.crosstab` (the label kind recognised from the set) |
| `new_store`: the one-hot columns (region, climate, type), the neighbours' tie, the clusters | `sorted`, `lexsort` by id | `region`, `location`, `store_type`, `store_id`, `label_sort` |
| `cluster_share`: the past options and stores (the index's sum over options), the clusters, the label | `sort_values`, `sorted`, `searchsorted` | `option_id`, `store_id` (looked up by position, not a sorted search), `label_sort` |
| `story`: the stores, the items' tie, the scene key | `sorted`, tuples of ids | `store_id`, `feature_key` |
| `referee`: the hidden segment's index (`ONL` among the stores) | `sort_index` | `store_id` |
| `game`, `report`: type counts, excluded stores, segment counts, the K4 ↔ ML crosstab, cities and climates, counts at equal size, regions, the most volatile stores | `sort_index`, `sorted` | `store_type`, `store_id`, `segment`, `location`, `city`, `climate`, `label_sort`, `region` |

Initial Allocation's `report_b.cluster_agreement` takes the majority segment from the crosstab of ML clusters ×
hidden segments by `idxmax`; its columns now stand in the Turkish order of the segments
(`store_clustering.ordering.crosstab`), so a tie breaks as in the Turkish edition.

## Parity

`pytest -m parity` (`tests/test_parity.py`; each test skips without its files, naming them):

- **The full run** (the report line by line; `result.json`, `story.json`, `clusters.json` and the demo file
  through the glossary, exactly; digests of names dropped). Needs the Turkish run's outputs, which this
  machine does not have yet (no `vakalar/kumeleme/cikti/`), and the English run's.
- **The fake report**: the English report of `tests/fake_result.py` against the Turkish report of
  `tests/sahte_sonuc.py`, line by line (272 lines). Turkish side:

  ```powershell
  set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kumeleme
  C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\tr_fake_report.py output\parity\tr_fake_report.txt
  ```

- **The SMALL world**: every block of the run (scope, the four raw feature tables cell by cell, the
  recommendation's candidate table, rules, referee, stability, new store, ablation, story, demo with k 2–5) on
  the generator's SMALL world (10 clustered stores), the Turkish case on the Turkish tables and this case on
  the relabelled ones; equal exactly (a 1-ulp change, a swapped column and a reordered crosstab are caught).

  ```powershell
  ..\..\.venv\Scripts\python -m tests.parity.small_world                       # ~30 s, ~1 GB
  set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kumeleme
  C:\Claude\perakendeanalitigi\vakalar\replenishment\.venv\Scripts\python tests\parity\small_tr.py output\parity\small\tr\retail output\parity\small_tr.json
  set PYTHONPATH=
  ..\..\.venv\Scripts\python -m tests.parity.small_en output\parity\small\en\lumoda-v4.duckdb output\parity\small_en.json
  ..\..\.venv\Scripts\python -m pytest -m parity tests\test_parity.py
  ```

**The Turkish full run** (to make the full parity possible): with the Turkish published data
(`veri/cikti/v4/perakende.duckdb`, present on this machine) and a Turkish venv, from the Turkish case's folder:

```powershell
cd C:\Claude\perakendeanalitigi\vakalar\kumeleme
set PYTHONPATH=C:\Claude\perakendeanalitigi\vakalar\kumeleme
set PYTHONIOENCODING=utf-8
..\replenishment\.venv\Scripts\python -m kumeleme.oyun           # ~3–4 min, ~2–3 GB: cikti\sonuc.json, cikti\hikaye.json, kumeler.json
..\replenishment\.venv\Scripts\python senaryolar.py              # the Turkish site's demo file
..\replenishment\.venv\Scripts\python rapor.py > cikti\rapor.txt
```

It rewrites the Turkish `kumeler.json` in git (the same content if the run reproduces itself).

## Definitions and limits

The Turkish README's definitions, results and limits hold here unchanged (the numbers are the same); the
English article series will carry them. In short: candidate = a physical, non-outlet store open by the launch
(SS25: 69); clustered = one with at least 26 selling weeks (67); new = the rest (S027, S041). K1 region, K2
sales volume grade (A the first 20%, B the next 30%, C the rest; a narrative assumption), K3 region × grade
(cells below 3 merged), K4 location. S1 sales mix, S2 + size curve + season, S4 assortment-adjusted S2, S5 +
scale. The recommendation (Ruling R9): silhouette first, partition stability among the tied, then the smaller
k, S1, k-means. The new store: 5-NN on the statics (Ruling R10). The answer key (the hidden segment) does not
exist in real life; the city → climate table agrees with the simulator's in 24 of 25 cities (Izmir); the
choice rules were finalised after the referee's result was seen (the Turkish README says so, and so does the
English report).

What is not one-to-one with the Turkish code: the report's `iyelik` (the Turkish possessive suffix) has no
English counterpart (the QUESTION 6 line says "of the N real new stores M right on the segment", keeping the
Turkish order of the numbers); the generator's `ilıman` / `ılıman` normalisation is not needed (one English
value); `HIDDEN_TABLE_PREFIX` is `hidden_`, the English name of the hidden tables (`gizli_` in Turkish); the
feature block's column count is keyed `column_count` (Turkish `sutun`, which also names the column weighting).
