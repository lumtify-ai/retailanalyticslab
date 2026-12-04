# Status — 2026-12-04

## Where we are

Phases 0 and 1 done on branch `phase-0-glossary`, not committed. The owner approved
the glossary on 2026-12-04. Phase 0: the owner answered the six open decisions of
`docs/PLAN.md`, three more raised by the survey of the generator, the English
dialect, and ten values that had no certain English (see the decisions log).

Phase 1 (data):

- `data/src/retail_lab_data/relabel.py` writes the English tables:
  `data/output/en/<layer>/<table>.parquet`, `data/output/en/lumoda-v4.duckdb` and
  `data/output/en/lumoda-v4-crm.duckdb`. Labels go through `Glossary.value`; ids through
  SQL built from `codes.tsv`, checked against `Glossary.id`.
- `data/tests/test_relabel.py`: per table, same rows, same columns under glossary
  names, same types; every non-string column identical row by row; every string
  column equal row by row to the glossary's English; DuckDB equals Parquet. A planted
  change of 1e-7 in one markdown rate and one swapped price lane were both caught.
- Full test run: 159 passed (66 glossary, 93 relabel incl. 18 reference tables and
  the 6 CRM tables), 58 min with `LUMODA_TR_CRM` and `LUMODA_TR_REFERENCE` set; the
  retail-only run takes ~6 min.
- This repo's Turkish retail build equals the Turkish site's published dataset
  (`veri/cikti/lumoda-v4.duckdb`, release veri-v4): all 18 tables, every row, both
  directions of EXCEPT ALL empty. So numpy 2.5.5 here versus 2.5.2 in the Turkish venv
  makes no difference to the retail layer, and numpy stays unpinned.
- CRM: the English CRM tables are relabelled from the published Turkish CRM DuckDB,
  not from a run in this repo, because a full CRM run needs ~22 GB free memory and the
  machine had ~10.7 GB. No article uses the CRM layer yet; the run from the pinned
  commit (`build_tr --crm`) and its reference check are owed before one does.

- `glossary/columns.tsv`: 24 tables, 188 columns; `table_en` and `column_en` filled.
  116 distinct Turkish column names → 116 distinct English names, the same in every
  table.
- `glossary/values.tsv` (new): 284 category values in 38 domains, taken from the
  generator (`v4/sabitler.py`, `v4/tablolar.py`, `v4/crm/`) and its output.
- `glossary/value_columns.tsv` (new): how each of the 103 string columns is
  translated (value, list, id, name, template, verbatim, free text) and from which
  domain.
- `glossary/codes.tsv` (new): id prefixes and word codes per id kind.
- `glossary/names.tsv`: cast (with `role_en`), brand, 18 suppliers.
- `glossary/terms.tsv`: `slug_en` for all 33 terms; `term_en` for replenishment and
  safety stock; Cannibalization → Cannibalisation.
- `data/src/retail_lab_data/glossary.py` reads the glossary and translates any Turkish
  table, column or value, raising `MissingEnglish` on a gap.
- `data/src/retail_lab_data/build_tr.py` runs the pinned generator and writes the
  Turkish tables unchanged to `data/output/tr/<layer>/*.parquet`.
- `data/tests/test_glossary.py`: 66 tests pass. Files one-to-one; schema equals the
  pinned generator's Kaggle column list; every generator constant has English; every
  table, column and string value of the output translates and stays distinct.
  Checked against (a) a full retail-layer run with the pinned commit in this repo
  (495 s; row counts equal the Turkish README's, e.g. `satis` 17,960,852) and (b) the
  published CRM DuckDB (`veri/cikti/lumoda-v4-crm.duckdb`, release veri-v4), because a
  full CRM run needs ~22 GB free memory and the machine had 8.6 GB.
- `data/pyproject.toml` pins the generator to Turkish origin/main
  632d0ca682b6686776c30212d6f377a514b5cc0f. The Turkish checkout has four unpushed
  commits on top of it (Kaggle cover, Hugging Face package); none touches
  `veri/src/perakende_veri/v4`, which last changed on 2026-10-19.

## Next

1. Owner decides whether to commit phases 0 and 1.
2. Full CRM run from the pinned commit when ~22 GB of memory is free
   (`build_tr --crm`), then `relabel --layer crm` and the tests with
   `LUMODA_TR_REFERENCE` set to the published CRM DuckDB.
3. Phase 2: the site skeleton.
4. Create the GitHub remote once the owner approves creating it.
5. Later additions to the glossary: the hidden truth (phase 3); names that appear
   only in prose, such as Coşkun Abi in the cast pages (when those pages are ported).

## Decisions log

- 2026-12-04: separate repository rather than an `/en/` section of the Turkish site,
  because code, identifiers and data are translated too; the generator stays single
  source in the Turkish repo and is consumed pinned.
- 2026-12-04 (owner, PLAN 1): **Lumoda stays a Turkish retailer** — Turkish cities,
  TRY, the Turkish calendar and climate. Only labels are translated; every number stays
  equal to the Turkish site's.
- 2026-12-04 (owner, PLAN 2): **the cast keep their Turkish names** (Ali, Veli, Pelin,
  Banu, Pars); only their roles are translated.
- 2026-12-04 (owner, PLAN 3): **column naming mirrors the Turkish structure** in English
  snake_case: one English name per Turkish name, same columns in the same order
  (`magaza_id` → `store_id`).
- 2026-12-04 (owner, PLAN 4): **English slugs, no language prefix**
  (`/glossary/sell-through-rate/`); Turkish ↔ English pages pair through the slugs in
  `glossary/terms.tsv`.
- 2026-12-04 (owner, PLAN 5): **series order**: foundations, then RPT, then the Turkish
  publication order (block transfer, warehouse to store, lost sales, initial
  allocation, store clustering, size and pack, markdown calendar, broken sizes and
  slow-moving stock, broken-size transfer, life-cycle curve).
- 2026-12-04 (owner, PLAN 6): **GitHub `lumtify-ai/retailanalyticslab`, private** until
  the first series is ready, then public. Creating it and pushing still need the
  owner's go-ahead.
- 2026-12-04 (owner): **review text is not translated now.** `yorum.metin` comes from a
  7,000-text labelled Turkish library; translating it would change any text-model
  result. It is exempt from the glossary coverage test; the library is translated text
  by text when the review-classification series is ported, and the equality rule for
  that series' text-model numbers is settled then.
- 2026-12-04 (owner): **identifier codes are translated too**, keeping their format:
  colour codes inside SKU and option ids, id prefixes (orders, packs, suppliers,
  stores, promotions, customers, receipts, reviews) and the word values `DEPO` and
  `DEVAMLI`. Mapping in `glossary/codes.tsv`. Colour codes sort differently in
  English; any code that depends on id order is caught by the phase 1 and phase 4
  equality tests.
- 2026-12-04 (owner): **place names**: cities in ASCII as the English press writes them
  (Istanbul, Izmir, Diyarbakir, Eskisehir); Turkish suppliers keep their trade names
  in ASCII (Ege Tekstil, Corlu Giyim); foreign suppliers whose Turkish names use a
  Turkish exonym get English names (Kahire → Cairo, İskenderiye → Alexandria).
  Regions take their standard English names (Aegean, Black Sea, Central Anatolia …).
- 2026-12-04 (owner): **British English** for spelling and trade terms (colour,
  jumper, trousers, high street, add to basket, new in).
- 2026-12-04 (owner): values without a certain English: AVM → Mall; Kiremit →
  Terracotta (TER); Pudra → Blush (BLS); hakim yaka → grandad collar; price lane
  normal → mainline; outlet_akisi → outlet_transfer; stok_devri → recall; Türkiye →
  Türkiye; store and supplier ids S001 and SUP01; ikinci_urun → second_item with ids
  SI2024_01; Şişme Mont → Padded Coat (Puffer Mont → Puffer Coat).
- 2026-12-04: column names: one English name per Turkish column name across all
  tables. Where two Turkish names would have met in one English name, the rarer one
  is qualified: `magaza_olay.bitis_tarihi` → `event_end_date` (`kampanya.bitis` →
  `end_date`).
- 2026-12-04: product names are rebuilt from their parts:
  "Kadın Collection Örgü Desenli Kazak Gri Melanj XS" → "Women's Collection Cable Knit
  Jumper Grey Marl XS". Store names: "İstanbul 4" → "Istanbul 4".
- 2026-12-04: money is written TRY in English (the Turkish docs write TL).
- 2026-12-04: the English dataset keeps the Turkish file names
  (`lumoda-v4.duckdb`, `lumoda-v4-crm.duckdb`) under `data/output/en/`; package names
  for Kaggle and Hugging Face are settled in phase 5.
- 2026-12-04: numpy is not pinned: the retail build here equals the published Turkish
  dataset row for row with numpy 2.5.5. Revisit if the CRM reference check fails.
- 2026-12-04: until the full CRM run, the English CRM tables come from the published
  Turkish CRM DuckDB (release veri-v4).
- 2026-12-04: the glossary covers the 24 published tables. The hidden truth
  (`gizli_gercek`: lost sales, segments, elasticities …) is added when phase 3 ports
  the shared case library, which is the first code to read it.
- 2026-12-04: `description_en` in `glossary/columns.tsv` stays as published on Kaggle
  (it names Turkish values); the English dataset's own descriptions are written in
  phase 5.
