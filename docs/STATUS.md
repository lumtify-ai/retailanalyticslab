# Status — 2026-12-04

## Where we are

Phases 0 and 1 committed on branch `phase-0-glossary`; phase 2 committed on
`phase-2-site` (branched from it); phase 3 in progress. Nothing pushed or merged. The
owner approved the glossary on 2026-12-04 and asked for the phases to run back to
back. Phase 0: the owner answered the six open decisions of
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
- CRM: built here from the pinned commit on 2026-12-06 (`build_tr --crm`, 37 min, then
  `relabel --layer crm`), so the English CRM tables now come from this repo's own run.
  Full data test run with `LUMODA_TR_REFERENCE` set to both published Turkish
  DuckDBs (retail and CRM): 177 passed, none skipped, 2 h 37 min (other runs shared the
  machine). This repo's Turkish build equals the published dataset in both layers, every
  row. The pinned install lacks the generator's review library (the generator declares
  no package data), so `build_tr --crm` reads it from the Turkish repo at the pinned
  commit and checks its SHA-256 (fixed on the Turkish side too, not yet pushed).

Phase 3 (shared case library), `cases/shared/` (package `retail_analytics`):

- Ported from the Turkish `vakalar/ortak` (`perakende_analitik`): source, stock,
  features, multipliers, demand, lost_sales, cause_tree, referee, evaluate, prepare,
  number_check, plus `order` (new, see the decisions log). Reads the English DuckDB
  (`LUMODA_V4_DB`). Only `referee` imports the generator; `test_leak` enforces it.
- Tests: 187 unit tests (~35 s); with real-data tests 199 (~9 min); `pytest -m parity`
  26 tests (~25 min) run the Turkish library on Turkish data (Turkish venv) and the
  English library on English data and compare after translating through the glossary.
  Every number is bit-identical, no tolerance: the full 2023–2025 daily table
  (69,380,499 rows), both referee reruns (3,899,351 unmet-demand rows, 1,668,471
  substitute-sales rows) and, on a fixed subset of 7 stores plus online, features,
  multipliers, Naive/Simple/ML lost sales with the cause tree, summaries, prepare and
  evaluate. A planted 1-ulp change, a category reorder and a row swap were caught.
- Glossary: `hidden.tsv` (8 hidden-truth names), `library.tsv` (122 names the library
  gives its own columns, values, keys and modules), both tested one-to-one.

Phase 4 (series), started with Foundations:

- `site/src/content/article/foundations/`: "What is retail analytics?" and "Product
  hierarchy — model, option, SKU", adapted from the two Turkish Foundations articles.
- `cases/foundations/report.py` computes every figure in them from the English
  dataset; `tests/test_report.py` (48 tests) checks each equals the Turkish article's
  number and the same query on the Turkish dataset, and that every number in the two
  English articles is a report figure.
- The Turkish product hierarchy article's 528 broken (store, option) pairs is stale:
  it came from the v2 dataset. The same query on v4 gives 2,991 on both datasets; the
  English article prints 2,991. The Turkish article still says 528.
- Site: 34 pages, 358 tests pass, 32 skipped (series, stories, demos).

Phase 2 (site), `site/`:

- Astro 7 site ported from the Turkish `site/` with its design, build-time checks
  (`npm run validate`), sitemap, noindex rules and the JS-free visit counter
  (`/counter.gif`, Worker `retailanalyticslab`, dataset `retaillab_counter`). Every
  file, identifier, comment and UI string is English; naming map in
  `docs/site-port.md`; phases, stages, algorithms, series and pages in
  `glossary/site.tsv` (79 rows, checked one-to-one by `test_glossary.py`).
- Content: 10 areas, 11 series (all `demo: false`), 33 glossary entries (10 with their
  own page, each 493–600 words), 5 cast pages. No articles: every stage is inactive,
  every series a draft (built, noindex, out of the sitemap).
- `npm run build`: 39 pages. `npx vitest run`: 337 passed, 45 skipped. The skipped
  checks need a published article or a demo scenario (phase 4); each says so.
- Checked in the browser: home, phase, series, glossary, term, cast and dataset pages.
- Found and fixed a bug the Turkish site shares: Astro's HTML compression drops a line
  break that touches an inline element in a template ("dataset:Lumoda"). A build test
  now fails on any word glued to a link or inline element. The Turkish site shows
  "üzerinde çalışır:Lumoda" on its home page.
- Deployed 2026-12-06 (see Next, 4). Not done (owner): the domain and Search Console.

Phase 0 (glossary):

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

1. Phase 4: every Turkish series is ported and committed (2026-12-06), the last being
   SKU rationalisation, published on the Turkish site on 2026-12-06 after PLAN was written.
   - **SKU rationalisation series done** ("Narrowing the Collection",
     `/collection/sku-rationalisation/`, 6 articles, with its demo and bridge; new area
     `collection`). Code in `cases/sku-rationalisation/` (package `sku_rationalisation`,
     from `vakalar/rasyonalizasyon`; kinds `sr_*`, 665 rows). Rule B parity: the fake
     report (417 lines) is equal line by line; on the SMALL world the runs are equal
     digest for digest (decision logs, every numeric column, hidden truth), and so are the
     transfer-share inputs, the valuation tables, 60 decision records (1,800 numbers),
     `game.json` (3,947 numbers), `analysis.json` (187), the story parts (318; the SMALL
     world has no scene season in either edition) and the SMALL report (372 lines).
     Money summed in DuckDB without a fixed order is compared to a millionth of a lira,
     and a test shows nothing else needs the tolerance. No English full run. Tests:
     268 unit (27 min) and 12 parity passed; articles 11 passed; site 430 passed. Every number
     of the English and of the Turkish articles is in the Turkish `cikti/rapor.txt`
     (final, no draft mark); no stale figure. Demo JSON translated from the Turkish
     site's dial (5 arms x 2 seasons x 7 cards). Wording for the owner: the series title
     "Narrowing the Collection"; the six titles ("Which one do we cut?", "Cutting the
     tail", "Where does the demand go?", "Carry or cut", "How the decision to cut is
     made", "How the success of a cut is measured"); "cut" and "carry", the carry-or-cut
     sum; transfer share and chain share; the demand oracle and the share oracle;
     "range review" named once as the trade's synonym. Algorithm Success still says "the
     site's ten series", as the Turkish edition does.
   - **Algorithm Success series done** (`/business-intelligence/algorithm-success/`, 3
     articles, with its bridge), published on the Turkish site 2026-12-05 after PLAN was
     written. No case code: it sets the other series' published results side by side.
     The Turkish rule is kept and made stricter: every number in the series appears
     whole in another *published* English article (`site/tests/algorithmSuccess.test.ts`;
     a planted 0.347 fails). All 63 figures were found in the English article of the
     series they come from; every link points to the English counterpart. Wording: the
     three titles ("Everyone won", "Successful by what measure?", "Without a referee");
     "Full marks"; "report cards".
   - **RPT series done** (`/rpt/repeat-order/`, 6 articles, published). Code in
     `cases/rpt/` (package `repeat_order`; kinds `rpt_*`, 514 rows). The English full run
     was finished (begun before rule B) and equals the Turkish run exactly: report 4,596
     numbers line by line, `game.json` 748 values, `paths.json` 2,112 values, the daily
     table 69,380,499 rows, path 0's learning (and path 1's by hand). Tests: 214 unit and
     data, 7 parity, 10 article tests (every article number is in the Turkish
     `vakalar/rpt/cikti/rapor.txt` and in the English `output/report.txt`; each English
     article prints the same numbers, as many times, as its Turkish one). No stale
     Turkish figure. Term pages switched on: minimum-order-quantity, sell-through-rate.
     The site build test's foundations-only checks were retired and 14 skipped checks now
     run (374 pass). Wording for the owner to review: the six titles; hit/miss for
     tutan/tutmayan; "filled-in demand"; Mısır in prose as Egypt (the data value is
     Nearshore; both reports say Nearshore = Egypt).
   - **Block transfer series done** (`/transfer/block-transfer/`, 7 articles, published,
     with the block-transfer and transfer-profit demos). Code in `cases/block-transfer/`
     (package `block_transfer`). Rule B parity: a SMALL world (20 stores, 357 options)
     where all 34 plans, the 17 MIP models (byte for byte), the report's 720 numbers and
     both demos' 527 values equal the Turkish run's, on two cold runs. Demo JSONs are the
     Turkish ones translated through the glossary (`site_demos.py`, tested number for
     number). Every article number is in the Turkish `vakalar/blok-transfer/cikti/rapor.txt`;
     no stale figure. Solve times are the Turkish run's, said once in `sql-and-greedy`.
     The site's demo tests now use the glossary names (`transfer-profit`, `off`). Wording
     for the owner: the seven titles; donor/receiver; "minimum shipment"; "cooling";
     "the scales"; "dial"; "lost sales capture"; code snippets show plain sorts, not the
     package's canonical `ordering.sort`.
   - **Lost sales series done** (`/business-intelligence/lost-sales/`, 5 articles,
     published). Code in `cases/lost-sales/` (package `stockout`, so it does not clash
     with `retail_analytics.lost_sales`; kinds `ls_*`, 235 rows). Parity (rule B): the
     toy-world reports equal the Turkish ones line by line (1,762 numbers). Every article
     number is in the Turkish `vakalar/yok-satma/cikti/rapor.txt`; each English article
     prints the same numbers as its Turkish one; no stale figure. `number_check.py`
     defaults to the Turkish report (`--english` for this repo's run). Term page switched
     on: cannibalisation. The cause tree's branch is "supply" (library.tsv), so the
     series page's "sourcing" became "supply". Wording for the owner: the five titles;
     Naive/Simple/Machine learning; unmet demand, permanent loss, final stockout;
     "an address, not a culprit"; stockroom; continuity line.
   - **Warehouse to store series done** (`/replenishment/warehouse-to-store/`, 6
     articles, published, with its demo). Code in `cases/warehouse-to-store/` (package
     `warehouse_to_store`, from `vakalar/replenishment`; kinds `wts_*`). Rule B parity on
     a SMALL world (21 stores, 1,553 SKUs, the AW25 game window): 3,429 JSON numbers,
     both paths' LightGBM model text, 35 runs' logs (5,147,282 rows), path 0's daily
     table and 4,394 report numbers equal the Turkish code's, no code fix needed; ~20 min
     cold, 94 s warm. Demo JSON translated from the Turkish one (`site_demo.py`, 165
     numbers tested). Every article number is in the Turkish
     `vakalar/replenishment/cikti/rapor.txt`; no stale figure. Term pages switched on:
     safety-stock, rate-of-sale. Wording for the owner: the six titles ("How the
     replenishment decision is made", since titles must be unique); pack/eaches; pick
     list; cut rule; rationing priority; core/edge sizes; rail; Bayram as Eid.
   - **Initial allocation series done** (`/allocation/initial-allocation/`, 6 articles,
     published, with its demo). Code in `cases/initial-allocation/` (package
     `initial_allocation`, from `vakalar/allocation`; kinds `ia_*`). Rule B parity: the
     fake report (5,338 numbers) and a SMALL world (lumoda + 11 arms, 612 metrics
     bit-identical, allocation logs same SHA-256) equal the Turkish code's. Every article
     number is in the Turkish `vakalar/allocation/cikti/rapor.txt`, made here on
     2026-12-05 (see the decisions log); no stale figure. Demo JSON translated
     (`site_demo.py`, 63 numbers). Wording for the owner: the six titles; "share error"
     (WAPE); "the store's past share" for benzer; matched arm; fixed schedule; the dial's
     "DC" against "warehouse" in prose; article 3 shows the generator's own rule
     (`perakende_veri` v4) in English names, which the owner should confirm.
   - **Store clustering series done** (`/store-clustering/store-grouping/`, 6 articles,
     published, with its demo). Code in `cases/store-clustering/` (package
     `store_clustering`; kinds `sc_*`). Rule B parity: SMALL world bit-identical block by
     block; fake report equal line by line (272 lines). Every article number is in the
     Turkish clustering report (made here, 2.5 min) or the allocation report's KÜME
     section; no stale figure. Demo JSON translated (`site_demo.py`; its version is a
     content digest, as the case's schema test requires). Wording for the owner: the six
     titles; answer key; referee; the hidden profiles (Anatolian family, metro young,
     metro premium, warm coast, cold climate); "You two are siblings".
   - **Size and pack series done** (`/assortment/size-and-pack/`, 6 articles, with its
     demo and bridge). Code in `cases/size-and-pack/` (package `size_and_pack`, from
     `vakalar/beden-paket`; kinds `sp_*`, 959 rows). Rule B parity: SMALL grid 51,135
     values, `analysis.json` 863, the fake report (3,246 numbers) and the SMALL report
     (3,227 numbers) equal the Turkish code's line by line; no code fix needed. The
     Turkish full run was made here on 2026-12-05/06 (5.5 h; see the decisions log);
     its `senaryolar.uret()` equals the Turkish site's tracked demo file. Every number
     of the English and of the Turkish articles is in its `cikti/rapor.txt` (485
     lines); no stale figure. Demo JSON translated (67 numbers). Wording for the owner:
     the six titles; "size-loss share" for beden kaybı payı; "the rail" for raf; arm
     names P1, P2, P1-12, P2-12, P3-12, P1-14; "With / Without the referee"; Pars's
     "You're on the same side; there's nothing to fight about" (the Turkish "Siz
     kardeşsiniz" would be gendered or imply a relationship the cast pages don't state).
   - **Markdown calendar series done** (`/markdown/markdown-calendar/`, 6 articles, with
     its demo and bridge). Code in `cases/markdown-calendar/` (package
     `markdown_calendar`, from `vakalar/markdown`; kinds `md_*`, 818 rows). Rule B
     parity: the fake report (3,703 numbers) is equal; the SMALL world's 91 runs (273
     log digests), everything learnt on 5 paths × 2 seasons, 98 measurement tables,
     23,013 JSON numbers and the SMALL report (4,139 numbers) are equal. A parity run
     found that the category → elasticity dicts came out in English alphabetical
     order. The values were equal; the dicts are now keyed canonically. The Turkish
     full run was made here on 2026-12-06 (10 h 10 min, peak ~12.6 GB); its
     `senaryolar.uret()` equals the Turkish site's tracked demo file, and its report
     (636 lines) printed without the pinned-key step. Every number of the English and
     of the Turkish articles is in it; no stale figure. Demo JSON translated. Wording
     for the owner: the six titles; Dungarees (Salopet Tulum, "jumpsuits" in prose)
     and Lumberjack Shirt; markdown cost (the life-cycle series now says the same);
     coverage rule with "cover, or weeks of supply"; oracle; salvage value; the exit;
     sale day; "the world behind the data".
   - **Broken sizes series done**: broken-size transfer (`/transfer/broken-size-transfer/`,
     6 articles, with its demo and bridge) and broken sizes and slow-moving stock
     (`/business-intelligence/broken-sizes-and-slow-moving-stock/`, 2 concept articles).
     Code in `cases/broken-sizes/` (package `broken_sizes`, from `vakalar/kiriklik`;
     kinds `bs_*`, 649 rows). Rule B parity on SMALL: 13.46 M cells, 42 plans, the
     report (6,992 numbers) and the game outputs (26,147 numbers) equal the Turkish
     code's; the DuckDB tolerance holds only for money sums (largest gap 3e-8). Every
     article number is in the Turkish `vakalar/kiriklik/cikti/rapor.txt` (the README's
     report; `rapor_taslak.txt` beside it is a draft printed with 31 inputs missing and
     is not a source); no stale figure. Term pages switched on: size ratio, slow-moving
     stock. The block-transfer article's narrow-definition note now links to "What is a
     broken size?", as the Turkish article does. FULL real-data decision tests are
     written but need more than 7 GB and were not run here. "Kaşe Kaban"/"Kaban" have no
     glossary row; they appear only in the fake story fixture. Wording for the owner:
     the eight titles; net and gross broken-size rate; core and edge sizes; field
     measure against true effect; days in stock; non-selling against slow-moving stock;
     phantom stock; funnel; exit; "blush bomber jacket".
   - **Life-cycle curve series done** (`/range-plan/life-cycle-curve/`, 6 articles, with
     its demo and bridge). Code in `cases/life-cycle-curve/` (package
     `life_cycle_curve`, from `vakalar/yasam-egrisi`; kinds `lc_*`, 736 rows). Rule B
     parity, clean Turkish SMALL run against the English one: fake report (2,232
     numbers) and SMALL draft report (2,994 numbers) equal line by line; 3,305 report
     checks equal; `calibration`, `analysis` and `scene` JSON exact; `game.json` 61,912
     of 62,754 numbers exact. The other 842 are run-to-run noise of the Turkish code
     itself, shown by five English SMALL repeats: the E2b curve family (largest gap
     1.8e-13 relative, compared to 1e-11), DuckDB side-effect revenue gaps (4.5e-8 TRY,
     the markdown tolerance), `clipped_links` (3 links, compared to 4) and
     `exposure_mean` (2.9e-16). E1, E2a, E3 and the control arm are exact. Every article
     number is in the Turkish `vakalar/yasam-egrisi/cikti/rapor.txt`, and each English
     article prints the same numbers as its Turkish one; no stale figure. The demo's 40
     values equal the Turkish `yasam-egrisi.json`. Wording for the owner: the six titles
     ("Pelin's cardigan": the product is Cardigan Navy in the English data); arm names
     (raw sales, today's method, stratified link, regression cleaning, oracle); hidden
     truth; phase 1 / phase 2; window; tail; excess; exposure; median across paths;
     matched chain; fallback levels; "dividing out the week's character"; season
     contribution; markdown cost (as in markdown calendar); level with.
3. Full CRM run: done 2026-12-06 (see above).
4. GitHub `lumtify-ai/retailanalyticslab` is public since 2026-12-06 (owner), homepage
   set to https://retailanalyticslab.com. Before the switch the whole history was
   scanned for secrets (none) and for machine-local paths (one test default, removed).
   The Worker `retailanalyticslab` is live at https://retailanalyticslab.com (124 pages,
   the counter's Analytics Engine dataset `retaillab_counter`), since 2026-12-06:
   - zone retailanalyticslab.com added to the Cloudflare account (Free plan); the owner
     switched the name servers at Natro to brenna/venkat.ns.cloudflare.com. Natro's
     parking A record and www CNAME were deleted; the SPF TXT record is kept (no MX: the
     domain receives no mail).
   - apex and www attached as Worker custom domains with
     `npx wrangler deploy --domain retailanalyticslab.com --domain www.retailanalyticslab.com`;
     a plain `npx wrangler deploy` (from `site/`) keeps them. `wrangler.jsonc` sets
     `workers_dev` and `preview_urls` to false, so the workers.dev copy is off.
   - as on the Turkish site: Always Use HTTPS on (http → https, 301) and a redirect rule
     from the template "Redirect from WWW to root" (301, query string kept). robots.txt
     is served unchanged (Cloudflare's managed robots.txt is off).
   - Search Console: the owner opened the domain property sc-domain:retailanalyticslab.com;
     `https://retailanalyticslab.com/sitemap-index.xml` was submitted on 2026-12-06 (it
     lists `sitemap-0.xml`, 123 URLs, served 200 application/xml to a Googlebot user
     agent). Google's first read, minutes after the name-server switch, said "Couldn't
     fetch"; check again once DNS has settled and resubmit if it still says so.
   - Search Console, looked at on 2026-12-30 (through the owner's Chrome): the sitemap is
     read ("Success", last read 2026-12-29) but with 162 URLs, while the live
     `sitemap-0.xml` has 225; resubmitted the same day. Pages report (last updated
     2026-12-25): 136 indexed, 7 not (3 "Page with redirect", 3 "Discovered – currently
     not indexed", 1 "Crawled – currently not indexed"). Sitemap minus the indexed list is
     89 URLs: the 14 term pages of the second and third wave, the CRM and sourcing areas
     with their four series, demand forecast, opening and closing transfer, network
     design, and the later articles of markdown calendar, returns consolidation,
     warehouse picking and warehouse slotting. Indexing was requested by URL inspection
     for `/glossary/open-to-buy/`; the second request (`/glossary/like-for-like-growth/`)
     answered "Quota exceeded", so the other 88 wait for the sitemap or for the next
     day's quota (term pages first, then the area and series pages). The 88 are queued in
     `docs/search-console-queue.md`, which also keeps a dated log; a daily scheduled
     task (`gsc-indexing-retailanalyticslab`, 15:45, from 2026-12-31) goes on from the
     top of it until the quota is full, and pauses itself when the queue is empty. The
     Turkish property's daily task runs at 14:00 and the quota looks shared, so the
     English run takes what that one leaves.
5. Wording review done (2026-12-06; see the decisions log).
6. Keeping the two editions together (2026-12-07):
   - **Port report.** `npm run port-status` (from `site/`) pairs every Turkish content
     file (articles, series, areas, terms, cast, demo files) with its English file
     through the glossary and lists what is not ported, English files whose Turkish
     source is gone, and Turkish files committed after their English file last changed.
     `npm run build` runs it with `--warn` (it never blocks a deploy). The Turkish repo is
     `TR_EDITION_REPO` or `../perakendeanalitigi`. First run: 145 pairs, nothing missing,
     nothing edited later. Demo file names are glossary rows now (`site.tsv`, kind `demo`).
     It covers the site only: the generator (`veri/`) and the case code (`vakalar/`) are
     not in it. The Turkish `main` moved to d08d615 on 2026-12-06/07 (logistics layer,
     "veri v4 C"); this repo's data stays pinned at 4514351 until that is looked at.
   - **hreflang, English side: live.** Every indexed page links itself (`en`,
     `x-default`) and its Turkish page (`tr`), from `src/lib/editions.ts` (glossary
     pairs); noindex pages and the 404 link none. 123 pages; every Turkish URL answers
     200 live and none is noindex. Tests: `tests/editions.test.ts` and the hreflang block
     of `tests/build.test.ts` (site 437 passed).
   - **hreflang, Turkish side: live (2026-12-07).** Owner approved; e31a704
     fast-forwarded into Turkish `main` and pushed, the Turkish site rebuilt from GitHub
     and serves `tr` (self), `en` and `x-default` (the English page) on every paired
     page, from `site/src/data/ingilizce.json`. This repo writes that file: after a new
     English series is built, run `npm run export-pairs` (from `site/`) and commit the
     JSON in the Turkish repo. Turkish site tests 424 passed before the merge.
   - **Turkish repo's CLAUDE.md (2026-12-07, owner asked).** The Turkish repo had no
     CLAUDE.md; it now has one (5b13ebf on Turkish `main`, pushed) carrying only
     the working notes for this edition: `ingilizce.json` is never edited by hand, new
     Turkish pages need nothing, renaming or unpublishing a paired page breaks the
     Turkish build test and is fixed here (glossary, export-pairs) plus a redirect there,
     and the data pin is raised here on purpose.
7. **Logistics layer and Route Optimisation (2026-12-08, branch `logistics-layer`).** The
   Turkish edition published its first Warehousing and Logistics series; `port-status`
   lists 14 items (6 articles, series, demo, area page, 3 terms, 2 cast). Plan in
   `docs/PLAN.md`. Owner: dataset first, then the series; no new tests for this work.
   - **Done:** data pin raised 4514351 → ace799d (v4 code untouched in between, so retail
     and CRM numbers stand; not re-run). Glossary: 27 tables, 208 columns, 13 value
     domains, new id kinds (delivery `D`, store flow `F`, pick/reserve location `P`/`R`,
     picker `P`, vehicles `VAN`/`RGD`/`ART`; ids built on other ids are `join` rows of
     `codes.tsv`: `S-D000123`, `O-R…`, `O-RL…`, `CS-<store>-<yyyymmdd>-<product>`).
     `relabel --layer logistics` from the Turkish build: all 27 tables, row counts equal,
     `data/output/en/lumoda-v4-logistics.duckdb`. `/dataset/` shows layer C (no download
     links: no release carries the files in either edition).
   - **Series ported (site):** "Route Optimisation" under the new Warehousing and
     logistics area (`/warehousing/route-optimisation/`): 6 articles (Levent's Monday;
     What a trip costs; Sequence and window; Combining cities; Vehicle and load; Who
     makes the decision), 3 terms (trip, part load, delivery window), cast Deniz and
     Levent (no pronouns, as for the whole cast). Every article number is the Turkish
     article's; article 6 checked number by number. The demo is a map
     (`DemoMap.astro`, `lib/demoMap.ts`, Turkey's outline in `lib/turkeyBorder.ts`):
     `cases/route-optimisation/site_demo.py` translates the Turkish demo file (version
     56568d7) through `library.tsv` (`ro_scenario`, `ro_value`, `measure`) and the
     `vehicle_type` domain, and refuses to write if any number differs. Build clean;
     checked in the preview (demo arms switch, map draws, cast page, series page).
     `port-status`: everything ported. `export-pairs` wrote the Turkish repo's
     `site/src/data/ingilizce.json` (132 pairs); owner approved, committed and pushed
     on Turkish `main` as cc8be4d after the Turkish site tests passed (439).
   - **Case code:** `cases/route-optimisation/` (package `route_optimisation`, 19
     modules plus `report.py`, `scenarios.py`, `number_check.py`) ported from
     `vakalar/rota-optimizasyonu`; no tests ported (owner). Only `engine.py` touches the
     Turkish engine (`perakende_veri.lojistik`); the arms read the English layer. Smoke
     parity on path 0, 2024-01-01: every arm K0–K5 gives the same plans and the same
     summary as the Turkish code after translation (K0 TRY 619,963.31 / 4 late … K5
     560,051.39 / 9), and the exact model agrees on three 5-delivery Mediterranean
     samples. No full run (rule B: the articles' numbers are the Turkish report's).
   - **Live (2026-12-08, owner approved):** `logistics-layer` fast-forwarded into
     `main` (3ec09c7), deployed to Cloudflare Workers, pushed. The new pages answer 200
     on retailanalyticslab.com.

8. **Warehouse Picking (2026-12-24, branch `warehouse-picking`).** The Turkish edition
   published the second Warehousing and Logistics series (main 86699f3); `port-status`
   listed 8 items: 6 articles, series page, demo.
   - **Pin raised ace799d → 86699f3.** In the installed generator only
     `lojistik/toplama.py` differs: three optional inputs of the picking engine (sorting
     time, a tour's release moment, priority). The published tables did not change: the
     new engine, given Lumoda's plan on path 0, gives all 3,710,322 published tours
     exactly (198,443.73 hours). `test_relabel.py -k logistics`: 81 passed, 1 skipped.
     Retail and CRM not re-run (their code is untouched).
   - **Case code:** `cases/warehouse-picking/` (package `warehouse_picking`, 22 modules
     ported plus `engine.py`, the only one that imports the Turkish engine; `report.py`,
     `scenarios.py`, `number_check.py`, `site_demo.py`). No full English run.
   - **Parity, exact, no tolerance** (`pytest -m parity`, 19 passed, about a minute): toy
     tables, the plan of every arm with every setting of its grid, measurements on two
     paths, every JSON file of the whole runner, both reports line by line, the demo.
   - **Series:** `/warehousing/warehouse-picking/`: Deniz's morning; How long a tour
     takes; Sequence and batching; Nearby slots; The cutoff time; How many orders to wait
     for. `tests/test_articles.py`: every number of every article is in the Turkish
     `rapor.txt`, and each article has exactly the numbers of its Turkish twin. No stale
     Turkish figure was found.
   - **Demo:** the warehouse plan (`WarehousePlan.astro`, `lib/warehousePlan.ts`);
     `site_demo.py` translates the Turkish file and refuses to write if a number differs.
   - Site: 141 pages, 446 tests passed, 1 skipped. Demo, an article and the series page
     checked in the preview (dark and light, desktop and mobile). `export-pairs`: 140
     pairs, 8 of them new; the Turkish site's tests pass with the file (448).
   - **Live (2026-12-24, owner approved):** `warehouse-picking` fast-forwarded into `main`
     (e0f6f49), pushed, deployed to Cloudflare Workers; then the Turkish `main` pushed
     (aa2a5dd), which its Workers Build published. The eight new pages answer 200 and
     each links to its Turkish page and back.
   - **Deploying this site:** a push does not publish it; run `npx wrangler deploy` from
     `site/`. Run `npx wrangler deployments list` first: if it fails with an
     authentication error, wrangler is signed in to another Cloudflare account and the
     owner has to run `npx wrangler login`.

9. **Warehouse Slotting (2026-12-24, branch `warehouse-slotting`).** The Turkish edition
   published the third Warehousing and Logistics series (main 6247cfc); `port-status`
   listed 10 items: 6 articles, series page, demo, and the glossary pages "göz" and
   "slotting". It also listed one page as newer in Turkish (below).
   - **Pin unchanged (86699f3).** Nothing under the Turkish `veri/` differs between it and
     6247cfc.
   - **Case code:** `cases/warehouse-slotting/` (package `warehouse_slotting`, 17 modules
     ported plus `engine.py`; `report.py`, `scenarios.py`, `number_check.py`,
     `site_demo.py`). It uses `warehouse_picking` as it is. No full English run.
   - **Parity, exact, no tolerance** (`pytest -m parity`, 13 passed, a little over a minute):
     toy tables, every slotting of the run, expected lines and past tours, moving hours,
     every JSON file of the runner, both reports, the demo.
   - **On the full layer, once, by hand:** the search times, W, and all 62 slottings
     of the Turkish run (48 of the calibration, 14 of the headline) were built with the
     English arms on `data/output/en/logistics/`: every row, every moving night and every
     decision is equal. The picking hours were not measured again.
   - **Series:** `/warehousing/warehouse-slotting/`: The T-shirt on the top shelf; What a
     slot costs; Best sellers to the door; The low shelf; Is it worth moving?; Which first?
     `tests/test_articles.py`: every number of every article is in the Turkish `rapor.txt`,
     and each article has exactly the numbers of its Turkish twin. No stale Turkish figure
     was found.
   - **Demo:** four small plans, one per shelf level, above the plan of the tours
     (`ShelfLevels.astro`, `lib/shelfLevels.ts`). The HTML of the Warehouse Picking demo did
     not change; a test holds its digest.
   - **Warehouse Picking, second article:** the search on the highest level is about
     14 seconds, not 19 (Turkish fix 827c4eb).
   - Site: 149 pages, 459 tests passed, 1 skipped. Demo, an article and the series page
     checked in the preview (desktop and mobile). `export-pairs`: 148 pairs, 8 of them new.
   - **Live (2026-12-24, owner approved):** `warehouse-slotting` fast-forwarded into `main`
     (e07d446), pushed, deployed to Cloudflare Workers; then the Turkish `main` pushed
     (94961a4), which its Workers Build published. The eight new pages answer 200 and each
     links to its Turkish page and back. For a few minutes after the deploy some of them
     answered 404 and older pages showed their old text; wait before reading that as a
     failed deploy.

10. **Returns Consolidation (2026-12-25, branch `returns-consolidation`).** The Turkish
   edition published the fourth Warehousing and Logistics series (main 7fa743f);
   `port-status` listed 7 items: 5 articles, series page, demo.
   - **Pin unchanged (86699f3).** Nothing under the Turkish `veri/` differs since.
   - **Case code:** `cases/returns-consolidation/` (package `returns_consolidation`, 12
     modules ported plus `engine.py`; `report.py`, `scenarios.py`, `number_check.py`,
     `site_demo.py`). It uses `warehouse_picking` and `warehouse_slotting` as they are. No
     full English run.
   - **Parity, exact, no tolerance** (`pytest -m parity`, 15 passed, about a minute): carton
     plans, trips and measures of every arm and K, every JSON file of the runner, the
     report, the demo.
   - **On the full layer, once, by hand:** R0, R1, R2, R4 (K = 12) and R2 with the Large
     carton measured with the English code on `data/output/en/logistics/` give the hours of
     the Turkish report (25,587; 21,983; 21,758; 20,912; 20,071), and R0 equals the
     published record.
   - **Series:** `/warehousing/returns-consolidation/`: Full carton, empty cart; A return's
     way back; Filling the cart; At the desk or at the shelf?; Cart first, then carton.
     `tests/test_articles.py`: every number of every article is in the Turkish `rapor.txt`,
     and each article has exactly the numbers of its Turkish twin. No stale Turkish figure
     was found.
   - **Demo:** 32 results (two extra times and the carton), a verdict in words above the
     cards, opens on 10 s, 10 s and Medium (`start` in the scenario file); the plan starts at
     the returns desk. The HTML of the 13 earlier demos did not change; a test holds their
     digests.
   - Site: 156 pages, 467 tests passed, 1 skipped. Demo, two articles and the series page
     checked in the preview (demo and an article on mobile too). `export-pairs`: 155 pairs,
     7 of them new; the Turkish site's 470 tests pass with the new `ingilizce.json`.
   - **Live (2026-12-25, owner approved):** `returns-consolidation` fast-forwarded into `main`
     (efa3396), pushed, deployed to Cloudflare Workers; then the Turkish `main` pushed
     (2d5b118), which its Workers Build published. The seven new pages answer 200 and each
     links to its Turkish page and back.

11. **Network Design (2026-12-26, branch `network-design`).** The Turkish edition published
   the fifth and last Warehousing and Logistics series (main a4d2d95), and corrected two
   articles of Route Optimisation with it.
   - **Pin unchanged (86699f3).** Nothing under the Turkish `veri/` differs since.
   - **Case code:** `cases/network-design/` (package `network_design`: 18 modules ported,
     `engine.py` and `sales_engine.py` as the doors to the generator; `report.py`,
     `day_line.py`, `scenarios.py`, `number_check.py`, `site_demo.py`, `turkish_run.py`). It
     uses `route_optimisation` as it is. No full English run.
   - **The Turkish full run in English:** `turkish_run.py` translates the names in the Turkish
     run's JSON (glossary kinds `nd_key`, `nd_value`) and no number; the English `report.py`
     and `scenarios.py` read it as their own. The report has the numbers of the Turkish
     `rapor.txt`, line by line (822 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 12 passed, 7 min): every table of a
     toy network, the five result files, the report line by line, three sales runs on a small
     world, a same-goods replay, the full run's report.
   - **Series:** `/warehousing/network-design/`: A DC in Ankara; What a network costs; Today's
     network first; Where should a second facility go?; What does a day cost?
     `tests/test_articles.py`: every number is in the Turkish `rapor.txt`, and each article
     has exactly the numbers of its Turkish twin. No stale Turkish figure was found.
   - **Demo:** 20 results (network, transport rule, which facility serves a store), three
     measurements of sales side by side, a map. The other 14 demos did not change; a test
     holds their digests.
   - **Route Optimisation corrected:** "Vehicle and load" no longer says that there is no big
     money left in part load (only one direction had been tried) and links to "Today's network
     first"; "Who makes the decision?" says that the model does not give lorry goods to part
     load either. Levent's page speaks of distant stores only.
   - Site: 163 pages, 482 tests passed, 1 skipped. Demo, two articles and the series page
     checked in the preview (demo and an article on mobile too). `export-pairs`: 162 pairs, 7
     of them new; the Turkish site's 484 tests pass with the new `ingilizce.json`.
   - **Live (2026-12-26, owner approved):** `network-design` fast-forwarded into `main`
     (fb044d5), pushed, deployed to Cloudflare Workers after the owner signed wrangler in to
     this site's account again; then the Turkish `main` pushed (80f2013), which its Workers
     Build published. The seven new pages answer 200 and each links to its Turkish page and
     back.

12. **Opening and Closing Transfers (2026-12-27, branch `opening-closing-transfer`).** The
   Turkish edition published the third and last Transfer series and, after it, its first CRM
   series (main 08259bb); `port-status` listed 20 items: 12 articles, 2 series pages, 2 demos,
   the CRM area page, 2 terms and a cast member. This entry is the first series; the second
   (Customer Churn) follows on its own branch.
   - **Pin unchanged (86699f3).** Nothing under the Turkish `veri/` differs since.
   - **Case code:** `cases/opening-closing-transfer/` (package `opening_closing`: 14 modules
     ported from `vakalar/acma-kapama`, `engine.py` as the one door to the simulator through
     `initial_allocation.engine`; `report.py`, `scenarios.py`, `number_check.py`,
     `site_demo.py`, `turkish_run.py`). All ten Turkish unit-test files are ported. No full
     English run.
   - **The Turkish full run in English:** `turkish_run.py` translates the names in the Turkish
     run's four JSON files (glossary kinds `oc_key`, `oc_value`) and no number; the English
     `report.py` and `scenarios.py` read it as their own. The report has the numbers of the
     Turkish `rapor.txt`, line by line (500 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 101 passed, 22 min on the final code): on the SMALL world,
     the grid of 332 runs, the events and their windows; the base run on two demand paths
     (every table, the demand, the recorded decisions); each of the 92 arms of the main and
     sensitivity grids once, the path alternating (tables, closing stock, the digest of the
     days before the decision, the measured row, the other end of the transfer); the decision
     moments and Lumoda's levels; the full run's report.
   - **Series:** `/transfer/opening-closing-transfer/`: One opens, one closes; What a new
     store needs; Who gives the stock?; Before it closes; The closing store's stock; How
     success is measured when a store opens or closes. `tests/test_articles.py`: every number
     is in the Turkish `rapor.txt`, and each article has exactly the numbers of its Turkish
     twin. No stale Turkish figure was found.
   - **Demo:** 32 results (8 stores, 4 decisions), built from the Turkish run and compared
     with the Turkish site's file before it is written. The other 15 demos did not change; the
     digest test now holds Network Design's and this one's too.
   - Site: 171 pages, 487 tests passed, 1 skipped. Demo (desktop and mobile) and an article checked in the
     preview. `port-status`: 12 items left, all of the Customer Churn series.
   - **Live (2026-12-27, owner approved):** together with Customer Churn, see entry 13.

13. **Customer Churn Prediction (2026-12-27, branch `customer-churn`, from
   `opening-closing-transfer`).** The second of the two series of main 08259bb and the first
   CRM series: 6 articles, the series page, the demo, the CRM area page, two glossary terms
   and a cast member (Ece).
   - **Pin unchanged (86699f3).**
   - **Case code:** `cases/customer-churn/` (package `customer_churn`: the nine modules of
     `vakalar/musteri-terk`; `report.py`, `scenarios.py`, `number_check.py`, `site_demo.py`,
     `turkish_run.py`). The four Turkish unit-test files are ported. No full English run.
   - **The Turkish full run in English:** `turkish_run.py` translates the names in
     `analiz.json` (glossary kinds `cc_key`, `cc_value`) and no number. The English report has
     the numbers of the Turkish `rapor.txt`, line by line (314 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 7 passed, 53 min): the SMALL world is
     built once with the generator (20 stores and online; it has Kars and the two Istanbul
     stores that close), published in Turkish and relabelled; the hidden record of one
     simulation goes through both editions' extractors. Both editions run the whole analysis
     (score, stability on five decision days, measure), each on its own tables: the two
     referee extracts, the customer table on two decision days, the whole result and the two
     reports are equal; so is the full run's report. Both runs use a DuckDB connection with
     **one thread** (see the decisions log: with six threads neither edition repeats itself
     to the last digit).
   - **Series:** `/crm/customer-churn/`: No one came from Kars; Who counts as gone?; The
     probability of leaving; Who to call?; Why they leave; How a churn list's success is
     measured. `tests/test_articles.py`: every number is in the Turkish `rapor.txt`, and each
     article has exactly the numbers of its Turkish twin. No stale Turkish figure was found.
   - **Demo:** 20 results (5 list rules, 4 list sizes), built from the Turkish run and
     compared with the Turkish site's file before it is written. The other 16 demos did not
     change; the digest test now holds this one's too.
   - **New pages besides the series:** `/crm/` has its definition and text (search title);
     Ece on the cast page; glossary terms "Customer churn" and "Control group".
   - Site: 180 pages, 493 tests passed, 1 skipped. Case: 28 unit tests, 7 parity; glossary 78.
     Demo (desktop and mobile), the CRM page and an article checked in the preview.
     `port-status`: 213 pages paired, nothing left to port.
   - **Live (2026-12-27, owner approved):** `customer-churn`, which holds both series,
     fast-forwarded into `main` (54f18b2), pushed, deployed to Cloudflare Workers.
     `export-pairs`: 179 pairs, 17 of them new; the Turkish site's 492 tests pass with the
     new `ingilizce.json`, and the Turkish `main` was pushed (95983a0), which its Workers
     Build published. The 17 new pages answer 200 on both sites and each links to its
     page in the other language and back.

14. **Supplier Performance (2026-12-29, branch `supplier-performance`, from `main` cb6216b).**
   The first of the two series of the Turkish main b52bfe1 and the first series of the
   sourcing stage: 6 articles, the series page, the demo, the Sourcing area page and one
   glossary term.
   - **Pin unchanged (86699f3):** `git diff --stat 86699f3..b52bfe1 -- veri` is empty.
   - **Case code:** `cases/supplier-performance/` (package `supplier_performance`: the nine
     modules of `vakalar/tedarikci-performans` and a new `ordering`; `report.py`,
     `scenarios.py`, `number_check.py`, `site_demo.py`, `turkish_run.py`). `engine.py` is the
     one door to the generator and reuses Initial allocation's English view of the world. The
     five Turkish unit-test files are ported. No full English run (ninety runs of the chain).
   - **The Turkish full run in English:** `turkish_run.py` translates the names in
     `analiz.json` (glossary kinds `sup_key`, `sup_value` and the published value lists) and
     no number. The English report has the numbers of the Turkish `rapor.txt`, line by line
     (622 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 10 passed): the SMALL world is built
     once with the generator, published in Turkish and relabelled. Both editions run the whole
     case, each on its own tables: what is learnt on the decision day (scorecard, models,
     price model, repeat history, speed table, loss per day late), every rule's assignment,
     the world an assignment builds, the referee's truth, all 36 runs of the chain per edition
     (13 arms and the 5 capacity arms on two paths), `analysis.json` and the two reports. On SMALL no
     supplier's machines fill up, so one more test leaves every supplier room for 1,500 units
     a season in both editions and compares the run in which the repeat order is cut. Both
     use a DuckDB connection with **one thread**. See the decisions log for the design-matrix
     layout, the story's dresses on SMALL and the comparison on the full tables.
   - **Series:** `/sourcing/supplier-performance/`: We bought it cheap; How a scorecard is
     kept; Who is really cheap?; The value of speed; How the sourcing decision is made; How
     the success of a supplier choice is measured. `tests/test_articles.py`: every number is
     in the Turkish `rapor.txt`, and each article has exactly the numbers of its Turkish twin.
     **No stale Turkish figure was found.**
   - **Demo:** 68 results (17 categories, 4 selection rules; opens on Dress and the total
     cost), built from the Turkish run and compared with the Turkish site's file before it is
     written. Four new card measures in `Demo.astro` and `demoFormat.ts` (gaps in million TRY
     to one decimal, the repeat order in units, all signed). The other 17 demos did not
     change; the digest test now holds this one's too.
   - **New pages besides the series:** `/sourcing/` has its definition and text (search
     title); glossary term "Supplier scorecard".
   - **Independent reading** of all English texts against the Turkish (one reader): no
     omission, no addition beyond the allowed glosses, no wrong number, the four protected
     claims equally strong. Four findings on meaning and about forty smaller ones applied
     (decisions log).
   - Site: 189 pages, 499 tests passed, 1 skipped. Case: 36 unit tests, 1 on the published
     tables, 10 parity; glossary 78. `port-status`: 223 pages paired, 9 left, all of the
     Demand Forecast series.
   - **Live (2026-12-29):** on `main` and pushed (dc68c3b); published with the deploy of
     entry 16, which also ran `export-pairs`.

15. **Demand Forecast (2026-12-29, branch `demand-forecast`, from `supplier-performance`
   a21020b).** The second of the two series of the Turkish main b52bfe1: 6 articles, the
   series page, the demo and one glossary term, in the assortment stage.
   - **Pin unchanged (86699f3):** `git diff --stat 86699f3..b52bfe1 -- veri` is empty (and
     still empty against the Turkish main of the day, 7b00844).
   - **Case code:** `cases/demand-forecast/` (package `demand_forecast`: the nine modules of
     `vakalar/talep-tahmini` and a new `ordering`; `report.py`, `scenarios.py`,
     `number_check.py`, `site_demo.py`, `turkish_run.py`). `engine.py` is the one door to the
     generator; it also reads the hidden demand, which the Turkish `hakem` reads itself, so
     that `referee.py` and the forecast modules import no generator. The three Turkish
     unit-test files are ported. No full English run (seventy-five runs of the chain).
   - **The Turkish full run in English:** `turkish_run.py` translates the names in
     `analiz.json` (glossary kinds `df_key`, `df_budget_key`, `df_value` and the published
     value lists) and no number. The English report has the numbers of the Turkish
     `rapor.txt`, line by line (458 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 9 passed, 16 minutes): the SMALL
     world is built once with the generator, published in Turkish and relabelled. Both
     editions run the whole case, each on its own tables: every read of the published tables
     on each of the four decision days, the rebuilt demand and everything learnt on a decision
     day, every arm's category forecast (the tree model included), the monthly budget (the
     promotion effect, growth, the four steps, its tree model, the actual sales and Lumoda's
     plan), the hidden demand, every arm's buy and the multiplier of every option, all 30 runs
     of the chain per edition (15 arms on two paths), `analysis.json` and the two reports.
     Both use a DuckDB connection with **one thread**. The parity tests held at the first
     complete run; the only failures on the way were three SQL aliases of mine that DuckDB
     reads as interval units and two guards of my own tests.
   - **Series:** `/assortment/demand-forecast/`: What did we sell last year?; Sales are not
     demand; Cleaning up last year; Who can know the growth?; From forecast to buy; How a
     demand forecast's success is measured. `tests/test_articles.py`: every number is in the
     Turkish `rapor.txt`, and each article has exactly the numbers of its Turkish twin. **No
     stale Turkish figure was found.**
   - **Demo:** 68 results (17 categories, 4 methods; opens on Skirt and last year's sales),
     built from the Turkish run and compared with the Turkish site's file before it is
     written. Three new card measures in `Demo.astro` and `demoFormat.ts` (the forecast gap in
     whole per cent, the initial order in units, leftover goods in million TRY to one decimal,
     all signed). The other 18 demos did not change; the digest test now holds this one's too.
   - **New page besides the series:** glossary term "Like-for-like growth".
   - **Independent reading** of all English texts against the Turkish (one reader): no
     omission, no addition, no wrong number, no gendered pronoun, dash, date or season code;
     the five protected claims equally strong. Six findings on meaning and about thirty
     smaller ones, applied (decisions log).
   - Site: 197 pages, 505 tests passed, 1 skipped. Case: 30 unit tests, 1 on the published
     tables, 9 parity; glossary 78. `port-status`: 232 pages paired; the 9 pages of this
     series are done. It now lists 8 more, all of **a series the Turkish edition published
     while this one was being ported** (Ürün Sıralama, CRM stage, Turkish main 7b00844: 6
     articles, the series page and a demo). It was not part of this request and is not
     started; none of the sources of the two series ported here changed between b52bfe1 and
     7b00844.
   - **Live (2026-12-29):** on `main` and pushed (dc68c3b); published with the deploy of
     entry 16, which also ran `export-pairs`.

16. **Product Ranking (2026-12-29, branch `product-ranking`, from `demand-forecast`
   dc68c3b).** The series the Turkish edition published while Demand Forecast was being
   ported (Ürün Sıralama, Turkish main 7b00844): 6 articles, the series page and the demo, in
   the CRM stage. No new glossary term.
   - **Pin unchanged (86699f3):** `git diff --stat 86699f3..HEAD -- veri` in the Turkish
     repository is empty. The series reads the CRM layer (`online_list_daily`,
     `online_event`, `receipt_line`) and two retail tables (`product`, `dc_stock`), all
     already published in English.
   - **Case code:** `cases/product-ranking/` (package `product_ranking`: the ten modules
     of `vakalar/urun-siralama` and a new `ordering`; `report.py`, `scenarios.py`,
     `number_check.py`, `site_demo.py`, `turkish_run.py`). `engine.py` and `world_build.py`
     are the two doors to the generator's click engine; its own names stop there. The two
     Turkish unit-test files are ported (seven tests of the methods, two of the engine on the
     published tables).
   - **Where the Turkish run is.** The Turkish main checkout holds the case code but no
     output; the full run (`analiz.json`, `rapor.txt`, the hidden world record `dunya.pkl`
     and the 80 kept runs) is in the worktree it was made in, `C:\Claude\pa-siralama`.
     `turkish_run.py` reads the main checkout and falls back to that worktree
     (`LUMODA_TR_PR_CASE` overrides). Nothing is written to either.
   - **The Turkish full run in English:** `turkish_run.py` translates the names in
     `analiz.json` (glossary kinds `pr_key`, `pr_scene_key`, `pr_value` and the published
     value lists) and no number. The English report has the numbers of the Turkish
     `rapor.txt`, line by line (305 lines). `turkish_run.py --world` puts the hidden world
     record in English the same way (keys, option ids, list names; no array).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 8 passed, 13 minutes from an empty
     work folder): the SMALL world (20
     stores and the online channel, 357 options) is built once with the generator, published
     in Turkish and relabelled; the hidden world record is extracted twice from one CRM
     simulation, once by each edition's code. Both editions run the whole case, each on its
     own tables: the world record, every read of the published tables, the engine's
     rebuilding of the published list, the learnt share of the position, the constants and
     arms, all 80 runs per edition (16 arms × 5 click streams, every kept array), and
     `analysis.json`. Both use a DuckDB connection with **one thread**. No number
     disagreed at any point; the failures on the way were an SQL alias of mine that DuckDB
     reads as a keyword (`days`), wrong guesses at Turkish constant names in the test, two
     guards of my own tests set for the full world, and the report on SMALL (decisions log:
     what SMALL does not exercise).
   - **A full English run, once, by hand** (optional under rule B; cheap here because the
     hidden record came from the Turkish run and a run takes seconds): on the published
     English tables,
     with the converted world record, the engine rebuilds the learning year of the published
     list with 0 differences in 186,486 rows, and `runs` and `analysis` give the Turkish full
     run's `analiz.json` number for number, except six numbers that follow from one sum of
     money, at 3 in 10¹² (decisions log: the cause is the Turkish run's threads, not the
     port). The English report printed from this run is the same file as the one printed from
     the Turkish run.
   - **Series:** `/crm/product-ranking/`: How far down is the skirt?; The position or the
     product?; Correcting the clicks; Where does a new product go?; Most clicked, best
     selling; How a ranking's success is measured. `tests/test_articles.py`: every number is
     in the Turkish `rapor.txt`, and each article has exactly the numbers of its Turkish twin.
     **No stale Turkish figure was found.**
   - **Demo:** 66 results (11 category lists, 6 rules; opens on Women's Bottoms and Lumoda's
     rule), built from the Turkish run and compared with the Turkish site's file before it is
     written. Four new card measures in `Demo.astro` and `demoFormat.ts` (clicks per 100 list
     views and clicks on a size in stock to one decimal, the click difference in whole per
     cent and signed, the share of units sold from the first 10 positions in whole per cent).
     No card shows money. The other 19 demos did not change; the digest test now holds this
     one's too.
   - **Independent reading** of all English texts against the Turkish (one reader): no
     sentence missing or added, every number, table cell and speaker the same, no gendered
     pronoun, em dash, date or product id, every hedge and every confession of what was added
     after the trials as strong as in the Turkish. Two added words that changed a claim and
     about fifty findings on wording and terms, applied (decisions log).
   - Site: 205 pages, 510 tests passed, 1 skipped. Case: 28 unit tests (the article numbers
     and the demo among them), 2 on the published tables, 8 parity; glossary 78.
     `port-status`: 240 pages paired; nothing in the Turkish edition is left unported.
   - **Live (2026-12-29, owner approved):** `product-ranking` fast-forwarded into `main`
     (bfc7ff8), pushed, deployed to Cloudflare Workers (`npx wrangler deploy` from `site/`,
     205 pages). The same deploy published Supplier Performance and Demand Forecast, which
     were on `main` but answered 404 until then. `export-pairs`: 204 pairs, 25 of them new
     (eight for each of the three series and the Sourcing area page); all 25 answer 200 on
     both sites. The Turkish site's 504 tests pass with the new `ingilizce.json`, and the
     Turkish `main` was pushed (101f810), which its Workers Build published. Each of the 25
     new pages links to its page in the other language and back, checked live.
17. **Lifetime Value (2026-12-29, branch `lifetime-value`, from `main` 715286e).** The series
   the Turkish edition published the same day (Yaşam Boyu Değer, Turkish main 9893e0a): 6
   articles, the series page, the demo and one glossary term, in the CRM stage.
   - **Pin unchanged (86699f3):** `git diff --stat 86699f3..9893e0a -- veri` in the Turkish
     repository is empty. The series reads three CRM tables (`receipt`, `receipt_line`,
     `customer`) and one retail table (`product`), all already published in English, and the
     hidden record the Customer Churn case extracts.
   - **Glossary first:** `site.tsv` (the series, six articles, the demo), `terms.tsv`
     (`lifetime-value`, "Lifetime value (LTV)") and 302 rows of `library.tsv` (kinds `ltv_*`).
   - **Case code:** `cases/lifetime-value/` (package `lifetime_value`: the six modules of
     `vakalar/ltv` and a new `ordering`; `report.py`, `scenarios.py`, `number_check.py`,
     `site_demo.py`, `turkish_run.py`). The three Turkish unit-test files are ported (16
     tests); `tests/test_ordering.py` is new.
   - **Where the Turkish run is.** `cikti/analiz.json` and `cikti/rapor.txt` are in the
     Turkish main checkout and, byte for byte the same, in the worktree `C:\Claude\pa-ltv`.
     `turkish_run.py` reads the main checkout and falls back to the worktree
     (`LUMODA_TR_LTV_CASE` overrides). Nothing is written to either.
   - **The Turkish full run in English:** `turkish_run.py` translates the names in
     `analiz.json` (kind `ltv_key`) and no number. The English report has the numbers of the
     Turkish `rapor.txt`, line by line (265 lines).
   - **Parity, exact, no tolerance** (`pytest -m parity`, 8 passed; 7 minutes on the first run
     and 15 on the last, on a busier machine): the SMALL world is built once with the generator, published in Turkish and
     relabelled; the hidden record is extracted twice from one CRM simulation, by each
     edition's Customer Churn case. Both editions run the whole case, each on its own tables
     and a DuckDB connection with **one thread**: the newcomer table on four windows and
     decision days, the scores and the weekly picks of every method (the tree model among
     them), the whole `analysis.json`, the two reports line by line and the two demos. No
     number disagreed at any point, on the first run.
   - **The published English tables** (`pytest -m data`, 4 passed, 30 s): what needs no hidden
     record (the two windows, the value of a year's arrivals over two years, the fallacy's
     correlations, the cells of the first basket) is the Turkish full run's, counts exactly
     and means to the nine digits the run is written with.
   - **A full English run, once, by hand** (optional under rule B; cheap here, three
     minutes): the Turkish hidden record written again with the English column and archetype
     names, and `python -m lifetime_value.analysis` on the published English tables. The
     result is the Turkish `analiz.json` with **no difference at all**, and the report
     printed from it is the same file as the one printed from the Turkish run. Nothing of
     that run is kept.
   - **Series:** `/crm/lifetime-value/`: The big bag; What is a customer worth?; What the
     first basket says; How long to wait?; The second year; How a value estimate's success is
     measured. `tests/test_articles.py`: every number is in the Turkish `rapor.txt`, and each
     article has exactly the numbers of its Turkish twin. **No stale Turkish figure was
     found.**
   - **Demo:** 36 results (6 first baskets × 2 channels × 3 states on day 90; opens on a
     mid-price basket at full price, bought in a store, by a customer who came yesterday),
     built from the Turkish run and compared with the Turkish site's file before it is
     written. Four new card measures in `Demo.astro` and `demoFormat.ts`, all whole numbers
     (remaining value as mean and for the median customer, the share who did not come again,
     the share in the most valuable fifth). The other 20 demos did not change; the digest
     test now holds this one's too.
   - **Independent reading** of all English texts against the Turkish (one reader): no
     number attached to the wrong thing, no sentence missing or added, no gendered pronoun,
     em dash or date, every hedge and every confession as strong as in the Turkish. One
     definition that had slipped back to what the Turkish edition's own review corrected,
     six sentences that said something else in English, two words that changed a claim and
     about twenty findings on wording, applied (decisions log).
   - Site: 213 pages, 515 tests passed, 1 skipped. Case: 31 unit tests (the article
     numbers and the demo among them), 4 on the published tables, 8 parity; glossary 78.
     `port-status`: 249 pages paired; nothing in the Turkish edition is left unported.
   - **Live (2026-12-29, owner approved):** `lifetime-value` fast-forwarded into `main`
     (8b900b6), pushed, deployed to Cloudflare Workers (`npx wrangler deploy` from `site/`,
     213 pages). The series page, the six articles and the demo answer 200 on
     retailanalyticslab.com and carry the link to their Turkish page; the term is on the
     glossary page (it has no page of its own in either edition). `export-pairs`: 212 pairs,
     8 of them new (the series, its demo and the six articles), written to the Turkish
     repository's `site/src/data/ingilizce.json`. The Turkish site's 508 tests pass with
     it, and the Turkish `main` was pushed (766a8a1), which its Workers Build published.
     Each of the 8 new pages links to its page in the other language and back, checked
     live. The Turkish checkout was on another session's branch at the time, so the file
     was tested and committed in a temporary worktree of `main`, since removed; that
     checkout and its branch were left as they were.

18. **Glossary second and third wave, search fixes (2026-12-30, branch `glossary-wave-2-seo`,
   from `main` e6c776a).** Three jobs from the owner: port the two term pages the Turkish
   edition added, do the English counterpart of the Turkish search fixes, and close the
   English site's own search gaps from the volume data. The plan is `docs/SEO.md`.
   - **Port status at the start:** two terms not ported (`stok-devir-hizi`, `otb`) and 26
     pages edited later: the two articles, twenty series covers and three stage pages the
     owner listed, **and one not on the list:** `sozluk/str.md` (the Turkish STR page now
     links its stock-turn paragraph to the new page; done here too).
   - **Glossary first:** `terms.tsv` rows `inventory-turnover` ("Inventory turnover") and
     `open-to-buy` ("Open to buy"), and a new column `page_tr` (below).
   - **Two term pages ported:** `/glossary/inventory-turnover/` ("Inventory turnover ratio:
     formula and how to calculate it"; aliases stock turn, stock turnover, inventory turnover
     ratio) and `/glossary/open-to-buy/` ("What is open to buy? The OTB formula in retail";
     aliases OTB, buying budget). The sections are the Turkish page's. The illustrative
     round numbers are the same, in TRY. The Lumoda numbers are those of the English
     articles and link to them: 164 pairs, 5,036 units, TRY 1,657 thousand (What is
     slow-moving stock?); 24%–37% and 29% (Cleaning up last year); ninety-three and seven
     (From forecast to buy). No date, year or season code. Term links added in What is
     slow-moving stock? and The third Monday; the STR page's paragraph links the new page.
   - **Independent reading** of the two pages against the Turkish pages and the cited English
     articles (one reader): no meaning error, no number error, nothing missing or added, no
     broken link. About twenty findings on wording, applied (decisions log).
   - **Turkish search fixes, one by one:**
     - *Article titles carry the series name* (Turkish 9d8e637): **looked, not needed.** The
       built English site had no two pages with the same `<title>`. The test "no two pages
       carry the same `<title>`" is added all the same, and one for descriptions.
     - *Demo descriptions* (9d8e637): needed. The twenty demo pages printed one template
       with the series name in it. Each series now has a `demoDescription` (question, what
       you choose, what you see), written from that demo's English parameter labels, not
       translated; the demo page refuses to build without one.
     - *Stage titles and the three /rpt/ subheadings* (ea1ef51): **not ported, by the owner's
       instruction.** The English stage titles were reviewed with English volume data
       instead (below).
     - *Glossary shelf* (ef37b05): done. The home page has a Glossary section listing the
       term pages by search title, and the glossary page opens with an index of the same
       terms; both are generated from the entries with `page: true`.
     - *A word glued to a link* (8ba25f1): **looked, not needed.** No built page has it, and
       the all-pages test has been there since 2026-12-04.
     - *WebSite markup on the home page* (c006861): **looked, not needed**; already there.
   - **Search plan** (`docs/SEO.md`): volume is in definition questions, as in Turkish, but
     some series topics are searched in English and the definition results are held by
     Wikipedia, NetSuite and Investopedia; this site is on none of forty first pages. First
     page of US results for 40 keywords fetched with the Turkish repository's script
     (USD 0.16; ledger total USD 0.836 of the 0.85 ceiling); no volume or expansion call.
     The list and a summary are in `docs/seo/`; the raw answers are in the Turkish
     repository's `docs/seo/veri/`, the only place written there.
   - **Third wave, five short entries promoted** (the top five of the owner's candidates by
     volume): `/glossary/lead-time/`, `/glossary/cross-dock/`, `/glossary/lifetime-value/`,
     `/glossary/linehaul/`, `/glossary/customer-churn/`. 649 to 736 words; every Lumoda
     number is from a published article and links to it; each is cited with a term link
     from at least one published article. The cross-dock and linehaul links on the Network
     Design cover now go to the pages. Not written: dead stock, stockout day, price
     elasticity (in that order in the plan).
   - **Titles:** five of the ten older term pages and three stage pages reworded to the
     searched form; five stage pages given a search title for the first time. The list is in
     `docs/SEO.md`. Title and H1 stay equal.
   - **Spelling:** unchanged (British). "Also spelled SKU rationalization" added once on the
     SKU page and on the collection stage page; cannibalisation already had the alias and
     the sentence. The cost is written in `docs/SEO.md`.
   - **hreflang for terms.** Every row of `terms.tsv` used to give a Turkish path, so a term
     page here would have named a Turkish URL that is only an anchor there. `terms.tsv` has
     a new column, `page_tr` (`yes` when the Turkish edition has a page for the term; 17
     rows). `editions.ts` gives each pair `trPage`, and `turkishPage()` is what the layout
     and `export-pairs` use: cross-dock and linehaul print no hreflang. `export-pairs`
     checks the column against the Turkish checkout before it writes and stops on a
     difference; `port-status` reports the same difference (exit code 1) and lists the terms
     that are a page in Turkish and a short entry here.
   - **The Turkish third wave arrived during the session.** Another session committed
     de479a4 on the Turkish branch `sozluk-ucuncu-dalga` (not merged, not pushed): five term
     pages (lead time, like-for-like growth, part load, customer churn, lifetime value) and
     term links in eleven articles. Done here: the same eleven term links (three were
     already in). **Not done:** like-for-like growth and part load stay short entries
     (`port-status` lists them under "A page in Turkish, a short entry here"). The English
     lead-time, customer-churn and lifetime-value pages were written before the Turkish
     ones existed, from the English articles; read against the Turkish pages afterwards,
     no number disagrees, but they are not ports: the Turkish pages have sections these do
     not (the three decisions before the LTV sum; the fifty-thousand list on the churn
     page; cycle time and production time on the lead-time page). To align when the
     Turkish branch is merged.
   - **`page_tr` is `yes` for the five terms of that unmerged Turkish branch.** If this
     branch goes live before the Turkish third wave, three English pages (lead time,
     customer churn, lifetime value) name Turkish pages that are not live yet, and
     `export-pairs` must be run with the Turkish checkout on the branch that is published.
   - Site: 220 pages, 521 tests passed, 1 skipped. Glossary: 78 tests passed; the article-number tests of the eight cases whose articles got a term link pass. `port-status`: 251 pages paired,
     nothing unported; the two terms above are the only pages edited later in Turkish.
   - **Merged (2026-12-30, owner approved):** fast-forwarded into `main` (85fe21b);
     published with entry 20.

19. **The Turkish third wave in English (2026-12-30, branch `glossary-third-wave`, from `main`
   85fe21b).** The Turkish edition made five glossary entries pages of their own (Turkish
   main eab8e10, commit de479a4); the owner asked for the English entries to be brought to
   the same level.
   - **Preconditions.** `glossary-wave-2-seo` was not merged when the job arrived; the
     owner approved a local fast-forward of `main` to 85fe21b (**not pushed**), and this
     branch starts there. Turkish `main` shows the third-wave commit for `parsiyel.md`.
   - **Port status at the start** was shorter than the owner's list, because entry 18 had
     already done part of it on the branch that was then unmerged: the eleven term links
     were in, and lead time, customer churn and lifetime value were pages. Listed: two
     terms only, `ayni-magaza-buyumesi` and `parsiyel`, both short entries here. The part
     load link on the Network Design cover was still an anchor.
   - **Glossary:** nothing to change. `terms.tsv` had the five rows, the English names and
     `page_tr` = `yes` for all five since entry 18.
   - **Two short entries became pages:** `/glossary/like-for-like-growth/` ("What are
     like-for-like sales? LFL and same-store sales growth") and `/glossary/part-load/`
     ("What is less than truckload (LTL)? Part load and groupage explained").
   - **Three pages brought level, not rewritten:** lead time, customer churn, lifetime
     value were read against the Turkish pages section by section. Added from the Turkish:
     the parts of a lead time and the five-week example, production time and cycle time,
     the 39,380 units and the note that the sum is hard on the repeat order, the cost of
     waiting a week, the scorecard and the MOQ; the churn formula with its example, the
     table of two customers silent for the same time, churn analysis, customers against
     revenue, two records for one person, the season, the fifty-thousand list (TRY 53.8
     against 60.6 million) and the control group; the worked LTV example and the
     multiplication form, the till-to-contribution table, TRY 832 / 2,748 / 4,114, the
     section "There is no average customer", past spend (TRY 2,810 against 1,375), CAC,
     the 63% of visits that show in the record, and rising prices. What the English pages
     had and the Turkish do not was kept where an English article backs it.
   - **No number disagreed** between a Turkish page and the English article it comes from.
     One scope is stated more exactly in English: the Turkish lead-time page says 39,380
     units of repeat orders went to the Far East; the article's table has that figure for
     the first wave of the collection (the Far East got no repeat order in the other two),
     and the English page says "for the first wave".
   - **Left out as Turkish-only:** "the word is also used in medicine" (part load) and the
     "Termin" item (lead time). **Kept:** loan to value on the LTV page, because the
     abbreviation is ambiguous in English too.
   - **Links:** the Network Design cover and the cross-dock and linehaul pages now link to
     `/glossary/part-load/`. No page links to the anchor of an entry that has a page; a
     test checks every built page.
   - **Tests:** the paged-entry list has a fourth group (`TURKISH_THIRD_WAVE`); a new test
     holds eleven Lumoda figures of the five pages and that the Turkish-only sentence is
     not there. The home-page shelf and the glossary index grew by themselves (19 terms).
   - **Independent reading** of the five pages against the Turkish pages and the English
     articles (one reader): no number or scope
     differs from the English articles, nothing of the Turkish pages is missing but the
     two deliberate omissions, every link resolves. Three small errors, seven points of
     strength or scope and a dozen wording findings, applied (decisions log).
   - Site: 222 pages, 522 tests passed, 1 skipped; glossary 78. `port-status`: 251 pages paired; none of the five terms, the eleven articles or the
     cover is listed any more.
   - **What `port-status` does list at the end of the session is not this job's.** The
     Turkish checkout moved to the branch `sozluk-ucuncu-dalga-2` while this ran, with
     uncommitted work of another session: a new term (`abc-analizi`, no glossary row here)
     and four entries that have become pages there (`cover`, `fiyat-esnekligi`, `aktarma`,
     `kontrol-grubu`), which `port-status` reports as `page_tr` wrong (exit code 1). Nothing
     was done about them: they are not committed in Turkish and can still change. When that
     branch is merged, `page_tr` gets `yes` for the four, the cross-dock page gets its
     hreflang link, and the hreflang test's list of pages without a Turkish page shrinks to
     linehaul.
   - **Merged (2026-12-30, owner asked):** fast-forwarded into `main` (0377615) before
     entry 20 started; published with it.

20. **The rest of the Turkish third wave in English (2026-12-30, branch
   `glossary-third-wave-2`, from `main` 0377615).** The Turkish edition made five more
   glossary entries pages of their own (Turkish main dd4ebdd, commit a779500, pushed);
   the owner pointed at the brief in the Turkish repository
   (`docs/ingilizce-istem.md`, section 1) and asked for it to be done, then merged and
   published.
   - **Preconditions.** The owner's message asked for the merge, so `glossary-third-wave`
     was fast-forwarded into `main` first (0377615). Turkish `main` shows the commit for
     `abc-analizi.md`.
   - **Port status at the start** was the owner's list exactly: one new term
     (`abc-analizi`), four term pages (`aktarma`, `cover`, `fiyat-esnekligi`,
     `kontrol-grubu`), six glossary entries with one link each, five articles and the
     Network Design cover.
   - **Earlier briefs checked against what was done** (sections 3 and 2 of the same file):
     nothing found undone or done against the brief.
   - **Glossary:** `abc-analizi` → ABC analysis (`abc-analysis`) is a new row; `page_tr` is
     `yes` for the four entries that became pages in Turkish.
   - **Four new pages:** `/glossary/abc-analysis/` ("What is ABC analysis? How to do it,
     with an example and the Pareto rule"), `/glossary/cover/` ("What is weeks of supply?
     Weeks of cover, stock cover and the formula"), `/glossary/price-elasticity/` ("What
     is price elasticity of demand? The formula and how to measure it"),
     `/glossary/control-group/` ("What is a control group? Control and treatment groups,
     with a retail example"). Sales volume grade stays a short entry and names the ABC
     analysis page.
   - **Cross-dock brought level, not rewritten.** Added from the Turkish page: the
     supplier-side sense of the word, the four lines a facility brings, the TRY 5.0 million
     of the cheapest assignment, "in all eight networks the bill grows", the Ankara
     cross-dock and DC (0.31 days, TRY 9.0 and 17.7 million, the article's own
     assumption), store-to-store transfer, the linehaul paid whole (TRY 24,938), the
     number of stores served (9.0 against 5.2 million), no stock no buffer. Kept though
     the Turkish page does not have them: the carrier's two conditions and the ceiling of
     350 pallets a week, both from the article.
   - **No number disagreed** between a Turkish page and the English article it comes from.
   - **Left out as Turkish-only:** the parcel-hub item on the cross-dock page (it answers
     a Turkish parcel-tracking search). **Replaced, not dropped:** the psychology sentence
     on the ABC page, because English has the same collision (the ABC of behaviour
     analysis) and one more (activity-based costing).
   - **Links:** `<T k>` in five articles at the Turkish places (two to `abc-analysis`,
     three to `control-group`); page links to cover from open to buy and inventory
     turnover, and to control group from customer churn. The cross-dock links on the
     linehaul and part-load pages and the Network Design cover were page links already.
   - **Tests:** the paged-entry list has a fifth group (`TURKISH_THIRD_WAVE_REST`); the
     figure test holds nineteen more strings on the five pages; the hreflang test expects
     linehaul alone to be without a Turkish page; the `termUrl` unit test uses a term that
     is still a short entry.
   - **Independent reading** of the five pages against the Turkish pages and the English
     articles (one reader): no wrong number, scope or link, the arithmetic of the
     illustrative examples holds, no date or season code. Six points of strength or
     precision and some twenty of wording, applied (decisions log).
   - Site: 226 pages, 522 tests passed, 1 skipped; glossary 78; the article-number tests
     of the three cases whose articles got a term link pass. `port-status`: 252 pages
     paired, nothing unported, exit code 0. It still lists the linehaul and part-load
     entries and the Network Design cover as edited later in Turkish: **checked, nothing
     needed**, the Turkish change turned a cross-dock anchor into the page link these
     three already had.
   - **Live (2026-12-30, owner asked for merge and publication):** fast-forwarded into
     `main` (3d6fa1f), pushed, deployed to Cloudflare Workers (`npx wrangler deploy` from
     `site/`, 226 pages). The same deploy published entries 18 and 19, which were on
     `main` or its branch but not live. The ten new or changed term pages answer 200 on
     retailanalyticslab.com. `export-pairs`: 224 pairs, 12 of them new (the twelve term
     pages of the second wave and of both halves of the third), written to the Turkish
     repository's `site/src/data/ingilizce.json`; the Turkish checkout was on `main` and
     clean, so no temporary worktree was needed. The Turkish site's 513 tests pass with
     it, and the Turkish `main` was pushed (d0fb5c9), which its Workers Build publishes.

21. **Gross margin and three Foundations articles (2026-12-30, branch
   `foundations-and-margin`, from `main` cf34aff).** The Turkish edition added a term
   page (kâr marjı) and three articles to the Foundations shelf (Turkish main 7a4f6a0,
   commit ffa34dd, pushed). This was the last of the four briefs in the Turkish
   repository's `docs/ingilizce-istem.md`.
   - **Preconditions.** This repository was clean but for `docs/search-console-queue.md`,
     which the daily Search Console task writes and does not commit; it is not part of
     this branch. The rest of the third wave is on `main`. Turkish `main` shows the commit
     for `kar-marji.md`.
   - **Port status at the start** was the owner's list: one new term, three new articles,
     and five pages edited later (the inventory turnover entry, two series articles, the
     two older Foundations articles). **Three more lines were not on the list** and are
     old: the Network Design cover and the linehaul and part-load entries, listed since
     entry 20 and checked there (the Turkish commit a779500 only turned a cross-dock anchor
     into the page link these three already had). Nothing new was found.
   - **Glossary first:** `terms.tsv` row `kar-marji` → Gross margin (`gross-margin`,
     `page_tr` yes); three article rows in `site.tsv`.
   - **`/glossary/gross-margin/`**, "Markup vs margin: the difference, the formulas and a
     conversion table". The sections are the Turkish page's. The Lumoda table is the one in
     What is a customer worth? (8,104; −1,146; 6,958; −2,844; 4,114), with the same
     population (customers who came for the first time within one year, followed for two
     years); margin (about 59%) and markup (about 145%) are worked out from those rows, and
     a test does the division again.
   - **`/foundations/what-does-a-merchandiser-do/`**, "What does a merchandiser do? Buyer,
     merchandise planner and allocator". The first part is written anew on the English
     uses of the word (in America mostly the person who sets shelves in a store, or visual
     merchandising, with the head-office work under buyer, planner and allocator; in
     British fashion retail the planner beside the buyer). The cast, the table, the Monday
     scene and the nine series links are the Turkish article's.
   - **`/foundations/retail-math/`**, "Retail math formulas: the retail KPIs and how to
     calculate them". Fifteen measures link to their term pages and four to their short
     entries; every formula is the one on the term's page, and a test compares them. The
     example is the Turkish one (100 units, 40 sold in four weeks).
   - **`/foundations/what-is-retail/`**, "What is retail? Retail vs wholesale, and how a
     retailer makes money": a short English article, not a port (decisions log).
   - **Shelf order** as in Turkish: what is retail, what is retail analytics, product
     hierarchy, merchandiser, retail math (`order` 1 to 5).
   - **The two older Foundations articles.** What is retail analytics? said four series
     were written, "published in the Turkish edition and … being written in English", and
     named them without links. It now says more than twenty (24 series are published
     here) and links the four, and the test that waited for those series runs. The product
     hierarchy's last sentence links to the first article of Block Transfer instead of
     saying "the next article".
   - **Term links** at the Turkish places: "Gross profit" in Initial Allocation's How
     success is measured, Veli's "let's look at gross profit" in Markdown Calendar's How
     the markdown decision is made; the inventory turnover page links "profit margin" to
     the new page.
   - **Tests:** the paged-entry list has a sixth group (`WITH_FOUNDATIONS`); one test for
     the margin page (the table, the two ratios, the conversion table, the kept notes) and
     one block for the three articles (titles, sitemap, summaries, shelf order on the
     shelf and on the home page, formulas against the term pages, cross links, the
     American and British uses, the scene without a number, Lumoda's figures against the
     dataset page, no date). The published-URL list has the three addresses.
   - **Independent reading** of the four pages against the Turkish pages and the English
     sources (one reader): every number, formula, name and link agrees; no gendered
     pronoun, date, season code or dash. Eleven findings and some fifteen of wording,
     applied (decisions log).
   - Site: 230 pages, 532 tests passed, none skipped; glossary 78; Foundations case 48;
     the article-number tests of Initial Allocation and Markdown Calendar pass. The margin
     page, the shelf, the merchandiser article (desktop and mobile) and the retail math
     article (mobile) checked in the preview. `port-status`: 256 pages paired, nothing
     unported, exit code 0; the three old lines above remain.
   - **Live (2026-12-30, owner asked for merge and publication):** fast-forwarded into
     `main` (74751f7), pushed, deployed to Cloudflare Workers (`npx wrangler deploy` from
     `site/`, 230 pages). The four new pages answer 200 on retailanalyticslab.com with
     their titles and their Turkish `hreflang` pair, and are in the sitemap.
     `export-pairs`: 228 pairs, 4 of them new, written to the Turkish repository's
     `site/src/data/ingilizce.json`; the Turkish checkout was on `main`.
     The Turkish site's 519 tests pass with it, and the Turkish `main` was pushed
     (80eb9c8, owner asked), which its Workers Build published: the four Turkish pages
     carry their English `hreflang` pair.
   - **Indexing (2026-12-31, owner asked):** the four new addresses were added to
     `docs/search-console-queue.md`, at the top (92 pending), so the daily scheduled task
     `gsc-indexing-retailanalyticslab` requests them first; no new task was needed. They
     are ahead of the file's usual order because they were written for the searches with
     the largest volumes. The four Turkish pages were added the same way to the top of the
     Turkish queue (`docs/search-console-kuyruk.md` in the Turkish repository's `docs/`
     repository, 10 pending), not committed: that queue's own task commits and pushes it
     on its next run.

22. **The second year, one sentence (2026-12-31, branch `second-year-formula-sentence`,
   from `main` ae3e470).** The Turkish edition corrected the formula sentence of "İkinci
   Yıl" (Turkish main 135098d, commit eef7771): 2,399 ÷ 0.46 is not 5,239, because the
   report divides by the rate before it is rounded.
   - **Report lines compared first:** line 183 of the Turkish `rapor.txt` and of this
     repo's `output/report.txt` carry the same numbers (2,399; 46%; 5,239; 2.2 years;
     4,114; 79%).
   - **The sentence:** "By calendar year, about 46% of those who come in one year do not
     come in the next. Divide by the rate before it is rounded and you get TRY 5,239." No
     number changed and none was added. This closes the note of 2026-12-30 in the
     decisions log (the bare 46% in the article).
   - **`/glossary/lifetime-value/`: not changed.** It has said "about 46%" since entry 19.
   - `number_check.py`: every number is in `rapor.txt`; `tests/test_articles.py` 9 passed;
     site build 230 pages, 532 tests passed.
   - **Live (2026-12-31, owner approved):** fast-forwarded into `main` (003591e), pushed,
     deployed to Cloudflare Workers (`npx wrangler deploy` from `site/`; one changed
     file). The page answers 200 on retailanalyticslab.com with the new sentence.
     `export-pairs` was not needed: no page was added or renamed.
   - **`port-status` on the day:** the Turkish edition has a new series this one does not
     (Kampanya Planı, markdown stage, Turkish main 63b787b: six articles and the series
     page, no glossary rows yet). Not started.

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
- 2026-12-04 (owner): phases run back to back without waiting for approval; each
  finished phase is committed on its own branch. Pushing, merging, publishing and
  PLAN's open decisions still go to the owner.
- 2026-12-04: site naming in `glossary/site.tsv`. Stage slugs: `indirim` → `markdown`,
  `is-zekasi` → `business-intelligence`, `magaza-kumeleme` → `store-clustering`,
  `depo-lojistik` → `warehousing`, `tedarik` → `sourcing`; `rpt` stays `rpt` (named
  "Repeat orders (RPT)") because `/repeat-orders/repeat-order/` would repeat itself.
  Pages `/glossary/`, `/cast/`, `/dataset/`, phases `/pre-season/`, `/in-season/`,
  `/other-processes/`. Article types story, explainer, technical, results; status
  `draft` shown as "coming soon".
- 2026-12-04: the Turkish site's rule that a glossary page term must appear in a
  published article applies once the first English article is published.
  `TERM_PAGE_MIN_WORDS` is 450 (Turkish 350; English runs about 1.3 times longer).
- 2026-12-04: the visit counter keeps counting days on Istanbul time (UTC+3), so the
  two editions' daily figures line up; share links keep the `?k=` tag.
- 2026-12-04: a series page without articles says its articles are being written and
  links to the Turkish edition; the footer links to the Turkish edition.
- 2026-12-04: the Turkish cast pages give no gender for Ali, Veli, Pelin, Banu or Pars
  (Turkish has no gendered pronouns). The English cast pages avoid pronouns for now;
  the owner decides which pronouns each character takes before articles are ported.
- 2026-12-04: glossary term names: SKU and MOQ as the term; sell-through rate (STR),
  rate of sale (ROS), repeat order (RPT), season to date (STD) with the acronym as an
  alias; kırıklık as a measure → "broken-size rate"; koli as an outer box → "carton".
  Coşkun Abi added to `glossary/names.tsv`.
- 2026-12-04: phases 3 and 4 share the branch `phases-3-4` (from `phase-2-site`):
  Foundations does not need the shared library and was finished first.
- 2026-12-04: a first-wave glossary page (ten terms with their own page on the
  Turkish site) is switched on when a published English article cites the term; until
  then its entry is written in full with `page: false` and a comment. On with
  Foundations: option, SKU, broken size set. Waiting: cannibalisation, MOQ, rate of
  sale, safety stock, sell-through rate, size ratio, slow-moving stock.
- 2026-12-04: when a Turkish article's number is stale (the Turkish run on v4 gives
  another), the English article prints the Turkish run's number and the test records
  both; the stale Turkish sentence is reported to the owner.
- 2026-12-04: canonical order (`cases/shared/retail_analytics/order.py`). English ids
  and labels sort differently from Turkish ones (SYH→BLK, M→S against ONL, IKI→SI
  against KAT, Üst Giyim→Tops), and the library's numbers depend on sort order (row
  position of the ML sample, categorical codes, float sums, LightGBM bins, tie-breaks).
  Every sort goes through keys that rank the English codes and labels in the Turkish
  order; they hold English codes only, and `test_order.py` proves against the glossary
  that each reproduces the Turkish order. Every case port uses them.
- 2026-12-04: names the case code gives its own outputs (columns, values, keys) live
  in `glossary/library.tsv`; hidden-truth names in `glossary/hidden.tsv`.
- 2026-12-04: `number_check` checks English number format (comma thousands, point
  decimals); articles' frontmatter key is `order`.
- 2026-12-04: warehouse to store: the engine is a copy of RPT's English engine (the
  Turkish Ruling R1), plus `Recorder` and `Transfers` (the generator's `Transferler`
  crosses the boundary field by field, the same arrays); the case's names are in
  `glossary/library.tsv` kinds `wts_*` (472 rows, `measure` included for the demo
  measures). `ordering` joins `RUN_MODULES`; `bilgi` (listed in the Turkish run list, no
  file) is dropped. Report labels the shared keys do not know (diagnosis groups and slices,
  size classes, size sets) sort by explicit tuples in the Turkish text order.
- 2026-12-04: the demo measure `store_stock_end` is mapped to the site's existing
  `closing_store_stock` in `scenarios.py`; renaming the run metric would remove the map.
- 2026-12-04 (owner): **rule B for series numbers.** Full English runs cost hours per
  series, so: the ported code is proven equal to the Turkish code by an exact parity
  test on a toy or SMALL world; article numbers come from the Turkish full run's report
  and a test checks each one against it. Full English runs are optional. CLAUDE.md and
  PLAN step 4 say so. RPT's English full run, already near its end, is finished and
  kept as extra evidence; block transfer, warehouse to store and lost sales get no
  English full run.
- 2026-12-04: Turkish full-run reports on this machine: rpt, replenishment
  (warehouse to store), yok-satma (lost sales), blok-transfer, kiriklik (broken sizes),
  yasam-egrisi (life-cycle curve). Missing (outputs gitignored, never kept): allocation,
  kumeleme, beden-paket, markdown. For these four the Turkish full run is run once here,
  in the Turkish repo's own venv, so the article numbers can still be checked against a
  report and stale Turkish figures caught; that is one run per series, not two.
- 2026-12-04: `number_check` gains a Turkish-report mode: article numbers in English
  format are matched against a report printed in Turkish format (`.` thousands, `,`
  decimals) by value as printed, digit for digit.
- 2026-12-05: **one tolerance in parity, for DuckDB parallel sums.** In markdown
  calendar, 111 side-effect revenue-gap values and one `supply_cost` are DuckDB
  parallel `GROUP BY` sums whose addition order changes from run to run within one
  edition (shown with DuckDB 2.0.1), so their last bits differ between any two runs.
  The parity test compares them to a millionth of a lira (`translate.DUCKDB_SUMS`);
  every other value is exact, and the reports are equal line for line. Later ports may
  use the same tolerance only for values shown to be non-deterministic this way.
- 2026-12-05: the Turkish allocation full run failed on its first pass: the full grid
  reads `kume_kalibrasyon.json`, so `oyun kume_kalibrasyon` must run before `oyun
  izgara`. The Turkish README lists them the other way round (a Turkish-side bug to
  tell the owner). The second pass resumed from the run cache.
- 2026-12-05: the Turkish allocation full run made here finished, but its report refused
  to print: five run keys are pinned in `allocation/oyun.py` (`MEVCUT_ANAHTARLAR`), and a
  run key hashes the v4 file's fingerprint (incl. mtime), so the pinned keys only hold on
  the machine that made them. The report was built by a wrapper that sets those five
  keys, in memory only, to this run's own keys (nothing in the Turkish repo edited). The
  run reproduced the published numbers: the Turkish number check finds every figure of
  the six Turkish allocation articles in the new `rapor.txt`, and every figure of the six
  store-clustering articles in the clustering and allocation reports together. Turkish
  side note for the owner: the pinned keys make the published report unreproducible on
  another machine without that step.
- 2026-12-06: the Turkish size-and-pack full run made here hit the same pinned key: its
  report checks that path 0's allocation run key equals `allocation.oyun.MEVCUT_ANAHTARLAR`,
  through `analiz.py`'s `anahtar_ayni`. `analiz.py` and `rapor.py` were rerun with that
  constant set, in memory only, to this machine's allocation keys (nothing in the Turkish
  repo edited); the grid and story outputs are the run's own.
- 2026-12-06 (owner): **the cast take they/them.** Ali, Veli, Pelin, Banu and Pars keep
  the Turkish edition's ungendered presentation; prose may use they/them where a pronoun
  is needed (the ported articles so far use the name or role and need no change).
- 2026-12-06 (owner): `phases-3-4` fast-forwards into `main`; the phase branches, all
  contained in it, are deleted. The repository goes to GitHub private now and public
  later; deployment waits for the public switch.
- 2026-12-06 (owner): the three Turkish-side bugs are fixed in the Turkish repo on branch
  `fix/yeniden-uretilebilirlik` (not pushed): the allocation README's step order,
  machine-independent identities for the pinned runs (`allocation/tasinabilir.py`; the
  key minus the v4 file's mtime), and package data in `veri/pyproject.toml`.
- 2026-12-06: the Turkish `main` merged `sku-rasyonalizasyonu` at 11:22, which changes
  the generator's `v4/dunya.py` and `v4/plan.py`. Every Turkish case's run key includes
  the v4 code, so the runs made here on 2026-12-05/06 no longer open on today's Turkish
  `main`; their reports stay valid (they were printed before the merge). The English
  edition pins the generator at 632d0ca and is not affected.
- 2026-12-06 (owner): **wording review.** The owner approved RPT's titles and terms and
  the lost-sales terms, then asked for the recommended option on the rest. Decided:
  - **sending store / receiving store** for the two sides of a store-to-store transfer in
    prose ("From store / To store" where a short column label is needed). "Donor" has no
    standing in the literature (lateral transshipment and rebalancing papers say
    sender/receiver; ERP systems write from/to store). Code names (`donors`,
    `receivers`) stay; prose names them once where code is quoted. A site test fails on
    "donor" anywhere outside code.
  - initial allocation's dial says "Share held back in the warehouse", as its prose and
    titles do ("DC" stays only in data and code names: `dc_stock`).
  - store clustering's story: Pars's "You two are siblings" is "You two are on the same
    side", as in size and pack (the cast pages state no relationship).
  - every other "Wording for the owner" item above is kept as written, including all
    titles; initial allocation's article 3 showing the generator's own rule is kept.
- 2026-12-06: **generator re-pinned** from 632d0ca to Turkish origin/main 4514351, which
  adds `dunya_kur(..., ilk_alim_carpani=...)` for the SKU rationalisation case (the only
  other source changes are the Kaggle/HF packaging tools). Default output unchanged: a
  retail build with the new pin equals the old one in all 18 tables, every row (EXCEPT
  ALL both ways); `test_glossary` 78 passed. CRM is built from the same world code and
  is not rebuilt. The review library's SHA-256 is the same at both commits.
- 2026-12-06: SKU rationalisation ported on the recommended options (owner: take the
  recommended option and report at the end): series title "Narrowing the Collection",
  the six article titles above, `demo: true` as for every series with a dial, and the
  Algorithm Success "ten series" line left as the Turkish edition has it.
- 2026-12-06 (owner): repository made public, and the site deployed to Cloudflare
  Workers on the public switch, as decided earlier the same day. The custom domain and
  Search Console need the owner's registrar and Google accounts.
- 2026-12-07: hreflang `x-default` points at the English page on both sites (the
  international reader's version); `tr` and `en` as usual. Recommended option, taken
  under the owner's standing instruction.
- 2026-12-08: logistics names. Vehicles van / rigid / artic (UK haulage), `part_load` for
  parsiyel; cartons Small/Medium/Large/Extra Large; zones goods_in, reserve, pick,
  returns, dispatch, dock; location parts aisle / bay / level / slot; money columns
  end in `_try`; measured tables keep the Turkish split (`*_actual`, `lumoda_*`).
  Routine naming, decided here.
- 2026-12-08: the logistics layer is relabelled from the Turkish build rather than
  rebuilt (relabelling never changes a number); `build_tr` does not build it.
- 2026-12-08: Route Optimisation names, routine: area "Warehousing and logistics"
  (`warehousing`), series "Route Optimisation" (`route-optimisation`), the six article
  titles above; terms "trip", "part load" ("part-load carrier" for the haulier),
  "delivery window"; demo arms "Lumoda's plan", "Window method", "Local search" (keys
  `lumoda`, `k2`, `k5` kept), axis "Plan built by"; demo cards Trips, Trips on a hired
  vehicle, Transport cost (TRY 000), Lorries' pallet fill (%), Deliveries by part-load
  carrier, Late deliveries. Prose says "lorry" for the vehicle in general and "van /
  rigid / artic" for the types.
- 2026-12-08: logistics column names made consistent (found by `test_glossary`):
  `lumoda_route_stop.varis_gunu` → `actual_arrival_date` (it had taken
  `arrival_date`, the delivery table's published date), `dc_location.goz` → `slot`
  (CRM's `sira` is already `position`), `returns_processing_actual.agirlik` →
  `weight` (`weight_kg` is `agirlik_kg`). The logistics layer was relabelled again.
  Four Turkish column names keep two English names because they mean two things
  (`bolge` region/zone, `sira` position/sequence, `agirlik_kg` weight_kg/payload_kg,
  `km` km/road_km); the test lists them. The Kaggle schema test compares retail and
  CRM only, as the logistics layer is not on Kaggle.
- 2026-12-08 (owner): no new tests for the logistics layer and Route Optimisation;
  `site_demo.py` checks its own numbers against the Turkish file on every write.
- 2026-12-24: Warehouse Picking names, routine: series "Warehouse Picking"
  (`warehouse-picking`), the six article titles above. Terms: pick tour ("tour"),
  sorting time, wave, cutoff time, slot, batching ("batch"). They are rows of `terms.tsv`
  with **no glossary page**, as the Turkish edition has none for them; the articles
  define them where they first appear. Prose says "world" where the code and report say
  "path", and "calibration year" for the year the settings were chosen in.
- 2026-12-24: three measures that sound alike get three names, in `terms.tsv`: "hours of
  tours started after the last shift" (falls), "hours worked after the last shift"
  (rises), "hours past the picker's own shift". They are never shortened to one
  "overtime" figure.
- 2026-12-24: Warehouse Picking claims kept as strong as the Turkish ones and no
  stronger: most of the saving (84.8%) is the full cart and the cutoff schedule, not
  proximity; the recommended simple arrangement (−37.1%) and the earliest-cutoff rule are
  said to have been measured after the two years' result was seen; the 10 sec of sorting
  time is called an assumption. Site tests hold the first two sentences in place.
- 2026-12-24: the arms rank orders released at the same minute with stores first
  (`inputs.id_rank`). The Turkish ids sort that way (`M-` before `O-`), the English
  prefixes the other way round, and the queue would have differed.
- 2026-12-24: this series does get tests (the owner asked for parity and a check of every
  number); the Turkish case's own unit tests are not ported, as parity covers the code.
- 2026-12-24: `build.test.ts`: the lists of Lumtify bridge pages and of search titles
  lacked Route Optimisation and the warehousing area (two tests failing since
  that port); both added.
- 2026-12-24: Warehouse Slotting names, routine: series "Warehouse Slotting"
  (`warehouse-slotting`), the six article titles above. The map's algorithm keeps its name
  "Warehouse layout optimisation" (`warehouse-layout`). "Slotting" is both the decision and
  one arrangement of the warehouse ("the near slotting"); "slot" and "slotting" now have
  glossary entries, without pages of their own, as in Turkish. Levels: floor, second,
  third, top. Arms S0–S5 and methods O (one by one) and F (full cart) in code and report
  only.
- 2026-12-24: products with equal expected lines are placed by product code in the Turkish
  edition's order (`slotting.product_order`); in the order of the English codes other
  products would have got the slot. The toy warehouse cannot show it, so
  `tests/test_canonical_order.py` does.
- 2026-12-24: the demo's captions put a space after the level's name, which the Turkish
  component lacks ("Yer katıbu saatte" to a screen reader; the margin hides it on screen).
- 2026-12-25: Returns Consolidation names: series "Returns Consolidation"
  (`returns-consolidation`, the owner's suggestion), the five article titles above. The
  map's algorithm keeps its name "Returns packing optimisation" (`returns-packing`). Prose
  terms: returns desk, reserve, full cart, delivery (Turkish "kargo partisi"), sorting at
  the desk, searching at the shelf, carrying unsorted; cartons Medium, Large, Extra Large.
  No new glossary term, as in Turkish. Arms R0-R4 in code and report only.
- 2026-12-25: Returns Consolidation claims kept as strong as the Turkish ones and no
  stronger: the suggested arrangement was a control, not on the list written beforehand;
  the extra 10 seconds for sorting and for searching are assumptions and the two are a tie;
  cart first depends on Lumoda's small warehouse; longer finding in a large carton and
  tiredness were not measured. A site test holds these sentences in place.
- 2026-12-25: returns that arrive in the same minute are filled in the Turkish order of
  their ids (`inputs.return_rank`), because the order decides which carton a return goes into.
- 2026-12-26: Turkish "ana hat" is **linehaul** everywhere. The table `trunk_tariff` became
  `linehaul_tariff` (glossary, dataset page); it had not been published as a file. The local,
  git-ignored English outputs were renamed by hand, without a new relabel run.
- 2026-12-26: Network Design wording. A **tie** means "we could not tell them apart"; so that
  the word does no second job, stores are *assigned to* a facility, never "tied to" it. Every
  sales figure says whether its measurement was planned before the result was seen or added
  later. The part-load gain always comes with its conditions, and Izmir's day with the data
  set's 300 km rule. A site test holds these sentences in place.
- 2026-12-26: the site says "lorry"; "truck" stays in code, the engine's word.
- 2026-12-26: glossary kinds `nd_key` and `nd_value` hold literal strings of a run's JSON, not
  identifiers; the glossary test lets them have capitals and spaces, and lets two `nd_key` rows
  share an English name (`turkish_run.translate` stops if they meet in one object). A module's
  name goes in front where two modules use one name differently (`nd_function pazartesi.olc`, `mondays_measure`).
- 2026-12-26: an independent reading of the English texts against the Turkish found no lost
  caveat and no reversed comparison; its 14 wording findings were applied.
- 2026-12-27: Opening and Closing Transfers names: series "Opening and Closing Transfers"
  (`opening-closing-transfer`, the map's algorithm id), the six article titles above; the
  last one is "How success is measured when a store opens or closes", as every series words
  that title for itself. Package `opening_closing`; arms `similar_dc`, `reserve`, `rule`,
  `season_rule`, `valued_rule`, `capped_56`, `capped_value`, `opt`; `cut`, `reduce`,
  `distribute`, `reduce_distribute`, `reduce_valued`, `reduce_opt` (glossary kinds `oc_*`,
  297 rows). No new glossary term, as in Turkish.
- 2026-12-27: prose terms of the series. The articles and the demo say **warehouse** (the
  merchandising series' word); the code and the report say DC, the engine's word. Turkish
  "ağabey mağaza" is the **sister store**, "her sezon satılan ürün" **the products that sell
  every season**, "depoda pay ayırmak" **setting a share aside at the warehouse**, "adet adet
  değer" **unit-by-unit value**, "doluluk sınırı" the **fill cap**, "musluğu kapatmak"
  **turning off the tap**, "deponun hakkı" **the warehouse's due**, "kazanç" **gain**,
  "mağaza kartı" the **store record** (a "store card" is a retailer's credit card in the UK).
  "Hesap" is "sum" where the site already says so ("in our sum") and "calculation" or
  "estimate" where a total stands nearby and "sum" would be read as one. The optimisation
  "programme" keeps Block Transfer's spelling (a mathematical programme, not software). The
  cast and the store managers take no pronoun, as decided on 2026-12-06.
- 2026-12-27: Opening and Closing Transfers claims kept as strong as the Turkish ones and no
  stronger: the measurement was written before the results and touched afterwards in two
  places (the measure at a closure; the trials added to take the programme's gain apart and
  the fill cap); the three expectations written beforehand, with the one that did not hold;
  four openings and four closures, and Adana's season not ending in the data; how full the
  new store opens with and without the cap, and that the cap leaves the shelf emptier in the
  first weeks than the first rule; the small store's plus is not counted as a finding; four
  closures give no firm threshold. A site test holds these sentences in place.
- 2026-12-27: the engine's shipment type `baslangic` (opening stock) is not in the published
  `shipment_type` domain; `opening_closing.engine` names it `opening_stock`, as
  `initial_allocation` does for its order kinds. The translated run carries this code's digest
  as `code` and keeps the Turkish one as `turkish_code`, which the report prints, so that the
  report's last line stays that of `rapor.txt`.
- 2026-12-27: two helpers exist only in the English engine, for the tests: `engine.frozen`
  (a copy of a decision morning) and `engine.changed` (a view with English field names
  replaced); `analysis.analyse(w, t)` is split from `main` so that the parity test can run it
  on the SMALL world. Parity runs each arm once and not on both paths: the base run is shown
  equal on both, and 92 arms twice would double a run of well over half an hour.
- 2026-12-27: an independent reading of the English texts against the Turkish (two readers,
  three articles each, with the series page and the demo) found no sentence missing or added,
  no number attached to the wrong thing and no hedge dropped. Its wording findings were
  applied (121 edits), among them three that could mislead: "Not only that" for "yalnız ondan
  değil" (now "It isn't only that"), "the sending store gets the same sum" (now "the same
  calculation is made for the sending store"), and "the gain covers it". The last is Turkish
  "kazanç bunu çıkarıyor", which can be read as "recoups" or "deducts"; the English says "the
  gain is what is left after it is paid", which the report's definition of the gain backs
  under either reading. Not taken: "in all five of the five scenarios" stays, as in the other
  series; "the online store" stays; the demo's notes keep "the profit on the other products",
  as in Turkish. The demo's first card says "on the opening or closing day" for "olay günü".
- 2026-12-27: Customer Churn names: series "Customer Churn Prediction"
  (`crm/customer-churn`); articles `no-one-came-from-kars`, `who-counts-as-gone`,
  `the-probability-of-leaving`, `who-to-call`, `why-they-leave`, `how-success-is-measured`;
  demo "Customer churn dial"; cast **Ece, CRM manager**; terms **Customer churn** (aliases
  churn, customer attrition) and **Control group**.
- 2026-12-27: Customer Churn wording. Turkish "kupon" is a **voucher** (the UK retail word;
  code and report say `voucher` too), the customer card is the **loyalty card** (the data
  set's wording). **"Did not come"** (`absent`, measured from the receipts) and **"left"**
  (`churned`, the hidden record) are kept apart everywhere, as in the Turkish "gelmedi" and
  "bıraktı". No page says a list or a message saved, rescued or won back a customer as a
  finding: the data has no message or voucher addressed to a customer, and a site test holds
  the sentences that say so, the denominators of the shares, the points-versus-per-cent
  distinction and the admission that the example customer was chosen knowing the outcome.
  The story's "in April" stays: it is a month, not a date.
- 2026-12-27: glossary kinds `cc_*` (305 rows) for the churn case. Each Turkish key has its
  own English name: `gelmedi` → `absent`, `gelmeyen` → `absentees`, `musteri` → `customers`,
  `kisi` → `people`, `T` → `decision_day`, methods `olasilik` → `classic`, `agac` → `tree`,
  `bilgili` → `informed`, lists `kural_harcama` → `rule_spend`, `sessizlik_x` → `silence_x`,
  `agac_x` → `tree_x`, `bilen_x` → `knowing_x`; referee columns `h_*` → `r_*`. The feature
  `ilk` is `since_first`, because `first` is a pandas method. The group order of the report
  follows the Turkish alphabetical order (same city, closed, other cities) so that the lines
  pair.
- 2026-12-27: the SMALL parity of the churn case runs the generator's CRM simulation once
  and extracts its hidden record twice, by the Turkish `hakem_uret` and by the English
  `referee_build`, each with its own names; the simulation itself is the pinned generator in
  both. A first try on the SMALL world found a porting slip before any comparison: the
  English referee check aliased a column as `day` without `AS`, which DuckDB does not parse
  (the Turkish `gun` is no keyword). Fixed; the unit tests had not reached that query.
- 2026-12-27: **the first churn parity run failed, and the cause is not the port.** The
  customer tables differed in the last digit of the money columns (`sales`, `returns`,
  `sales180`, `later_net`, `net`; at most 3e-11 lira). Both editions open DuckDB with six
  threads, and DuckDB then adds a customer's receipts in an order that changes from run to
  run: two fresh connections of the *Turkish* code differ from each other in the same columns
  (about one customer in nine on the SMALL world). On one thread the Turkish code repeats
  itself and the English code equals it exactly, so the parity test gives both editions a
  one-thread connection built with their own code, and a second test holds the six-thread
  tables to a millionth of a lira. No article was written or changed while this was open.
- 2026-12-27: **for the Turkish edition (not changed from here):** that last digit decides
  ties in a list's order. Four fresh runs of the Turkish `listeler.sec` on the SMALL world
  put about 120 of 50,000 places differently, and the control-group band of
  `listeler.kontrol` moved with them (group of 1,000: upper bound 3.18 against 3.08 points);
  the members of the list stayed the same. The full run's report is rounded, so its
  sentences very probably stand, but the control bands (about three points; −1.3 and +1.5;
  one point) are not guaranteed to repeat to the last printed digit on a rerun. A fixed
  order would need ties broken on money rounded to the kuruş, or one thread.
- 2026-12-27: an independent reading of the English churn texts against the Turkish (one
  reader, all 12 pairs, every figure against `rapor.txt`) found no omission, no addition and
  no wrong number; 7 findings on meaning and 7 smaller ones were applied, and most of the
  style notes. The ones that matter: (1) "the money all of them left last year is TRY 53.8
  million" said the whole list where the report's figure is the spend of those who did not
  come; the English now says so. **The Turkish sentence ("hepsinin geçen yıl bıraktığı
  para") had the same looseness**; the report wins, and the number itself is not stale.
  The owner had it fixed in the Turkish article on 2026-12-28 ("gelmeyenlerin geçen yıl
  bıraktığı para", Turkish commit a8d2984); the English sentence lost the "only" the
  Turkish does not have.
  (2) "left" is kept for the hidden record: the loose Turkish "gitti" is "gone/went" in the
  body, and the promise in the second article reads 'that a customer "had left" on a given
  day is written only in the simulation's hidden record'. The titles "The probability of
  leaving" and "Why they leave" stay, as the Turkish titles use the loose word too. (3)
  hedges restored in the story ("perhaps", "will have come"). (4) "those who returned
  nothing" for the second group everywhere, after "36% of those who did not fail to come"
  read backwards. (5) "return" is used only for goods: "the same share had come back",
  "bringing back 1.6% of those who would not come". (6) "narrow down to those who have given
  consent", since "set aside" means the control group in this series. (7) "management" for
  "yönetim", not "the board".
- 2026-12-29: Supplier Performance names: series "Supplier Performance"
  (`sourcing/supplier-performance`); articles `we-bought-it-cheap`, `how-a-scorecard-is-kept`,
  `who-is-really-cheap`, `the-value-of-speed`, `how-the-sourcing-decision-is-made`,
  `how-success-is-measured` (named "How the success of a supplier choice is measured" in
  `site.tsv`, where names are one-to-one); demo "Supplier performance dial"; term **Supplier
  scorecard** (aliases vendor scorecard, supplier performance). Case folder
  `cases/supplier-performance`, package `supplier_performance`, glossary kinds `sup_*` (358
  rows; `sp_` is Size and Pack's).
- 2026-12-29: Supplier Performance wording. "Adil fiyat" is the **like-for-like price** (not
  "fair price", which in English is a moral word); "toplam bedel" is the **total cost**, and
  where it is the rule that acts ("gained", "is behind") **the total-cost rule**, so that a
  gain is not read as a cost going up; "tekrar sipariş" is the **repeat order (RPT)**; "ilk
  alım" the initial buy; "hatalı mal" defective goods; "dar/geniş liste" the narrow/wide list;
  "bedava çözüm" **the free fix**; "basit birleşik kural" the simple combined rule; "dolu
  makine" full machines; a product that "tutar" **takes off**; "denenmiş" proven. A supplier
  **makes** a product ("sews" only where the machine is the point) and **delivers** late or on
  the day; the wrong "bölen" is the wrong **denominator**; a "sıra" of suppliers is a
  **ranking** (an "order" is a purchase order in this series). The Nearshore origin is
  **Egypt** in the prose, as the Turkish says "Mısır"; suppliers carry the published data
  set's names (Denizli Orme, Corlu Giyim, Kayseri Iplik, Cairo Nile, Alexandria Delta). Money
  is "TRY 65.5 million" in narration and "lira" in speech. The proverb opens as "Cheap meat
  makes a thin stew, as the Turkish saying has it"; baklava stays, and boyoz gets a gloss
  ("the pastry Izmir eats for breakfast"). Arm names: `raw`, `score`, `narrow`, `wide`,
  `total`, `total_narrow`, `domestic`, `lumoda_no_far_repeat`, `wide_no_far_repeat`,
  `total_no_far_repeat`, `oracle_price`, `oracle_total`, `total_reserved`.
- 2026-12-29: a site test holds the sentences of the Supplier Performance series that must be
  no stronger and no weaker than the Turkish: the gain falling by more than half when the
  repeat order takes capacity too (65.5 → 29.0) and the simple combined rule moving ahead
  (50.2; 46.7 with room reserved, ahead only with leftover goods at cost); leftover stock at
  cost (the free fix 27.1 → a loss of 1.0, the combined rule 23.2, the total-cost rule 68.2);
  the story's loss coming from a single linen dress in two colours; the scorecard's 0.89 by
  origin alone (0.26 and 0.66 inside the Far East); what was added after the first results,
  what had been seen beforehand, and the unfinished third season.
- 2026-12-29: `supplier_performance.ordering` is new in this edition: the origins and fabrics
  in the order of their Turkish labels, and a group-by that walks its groups in that order.
  The columns of the price model's design matrix, the groups of the speed table and the rows
  of the report follow it; `tests/test_ordering.py` proves the lists against the glossary.
- 2026-12-29: **a last-digit difference found on the full tables, and fixed in the port.** On
  the SMALL world every assignment was equal from the first try, but on the full published
  tables four rules differed from the assignments the Turkish full run saved (`raw` 29 options,
  `wide` 4, `total` 16, `domestic` 128). Everything learnt was bit-equal; the product levels `X @ b` of the price model
  were not (1e-15). The Turkish design matrix comes out of pandas laid out column by column;
  the English one, built explicitly in `ordering` order, was laid out row by row, and the
  matrix product adds up in the order of the layout. The English matrix is now column-major
  (`order="F"`), the product levels are bit-equal and every assignment is equal between the
  editions on the full tables too. No article had been written when this was found.
- 2026-12-29: the comparison on the full tables is a one-off by hand, not a test (it needs the
  Turkish full DuckDB): with one thread, what is learnt, every
  rule's cost matrix and every assignment are equal between the editions. **For the Turkish
  edition (not changed from here):** against the assignments its full run saved
  (`cikti/atamalar`), seven of the nine rules repeat to the last option, but `genis` gives 4 other
  options and `yerli` 112 on one thread (in both editions alike), and with its own threads
  the Turkish code gave 6 other options under `toplam` and 103 under `yerli`. The loss per
  day late differs in its last digits between two connections (DuckDB's threads), and where
  two answers of the integer programme are near-equal that digit decides. The articles'
  numbers are those of the saved run; a rerun of the Turkish case would not be guaranteed to
  print the same last decimals for those arms.
- 2026-12-29: the SMALL parity of Supplier Performance runs two paths (0 and 1), not five (72 runs of the chain in all). On SMALL no dress moves from Ege Tekstil to
  Ningbo, so the Turkish `analiz.main()` itself fails there (the largest of an empty set);
  both editions are given the measured dresses as the story's set, and a separate test shows
  the two pickers themselves agree (both pick nothing). `LUMODA_SUP_PARITY_WORK` keeps the
  runs in a folder so that an interrupted parity run can go on (the first full run was cut
  off by the session ending, six runs short, and was resumed).
- 2026-12-29: independent reading of the English Supplier Performance texts against the
  Turkish. No high finding. Applied: (1) "toplam bedel" as an agent is "the total-cost rule"
  (above); (2) the look-ahead confession names the rough rule as it was, "one that went to
  domestic suppliers first" (the Turkish "önce yerli" is the rule's name, not a sequence
  word); (3) "their worst delivery was three days late", not "the worst of them" (the report's
  figure is a delivery, not a supplier); (4) "ranking" for "sıra"; and smaller ones: "proper
  test" for "tam bir sınav", "only halfway there", "shoulder pads" for "vatka", "a phone call
  not made", "some of them nobody will buy", lira in speech, "current" for "bugünkü", and the
  sentences made clumsy by avoiding a pronoun for Banu.
- 2026-12-29: **what the SMALL world does not exercise in Supplier Performance.** (1) No
  supplier reaches its season capacity, so the five capacity runs equal the main runs there
  and the rule that cuts the repeat order was compared without ever cutting. A parity test
  now tightens the room left to 1,500 units per supplier and season in both editions; the
  repeat order falls by more than a fifth and the two runs are still equal. (2) The narrow
  list has no second proven supplier on SMALL: `score`, `narrow` and `total_narrow` assign as
  Lumoda does. Their costs are still compared (the cost matrices are equal), and on the full
  tables their assignments are equal between the editions.
- 2026-12-29: Demand Forecast names: series "Demand Forecast" (`assortment/demand-forecast`);
  articles What did we sell last year?, Sales are not demand, Cleaning up last year, Who can
  know the growth?, From forecast to buy, How a demand forecast's success is measured (the
  Turkish last title is the bare "Başarı Nasıl Ölçülür"; the English one names its subject,
  as in every series); demo "Demand forecast dial"; term "Like-for-like growth" (aliases
  like-for-like, LFL, same-store growth, the last for "birebir büyüme"). Arms: `last_sales`,
  `last_growth`, `rebuilt` (temiz), `tree`, `bias` (sapma, the headline), `bias_category`,
  `x090`…`x150`, `oracle_total`, `oracle`, `oracle_x120` (kahin). Glossary kinds `df_*`
  (279 rows); `df_budget_key` holds the one key that takes another English name inside the
  budget section (`gercek` is the hidden true demand everywhere else and the actual sales
  there).
- 2026-12-29: Demand Forecast wording. "Geri kurmak / geri saymak" is **to rebuild demand**
  and, for the act on an empty shelf, **to count back in**; the number is always "rebuilt
  demand". "Raf" is shelf and "askı" rail, as in the Turkish. "Etiket fiyatı" is the
  **ticket price** (the plan's assumption that nothing sells in a promotion); "full price"
  stays the period before the markdown. "Sapma" is the plan's **bias**; "manşet" the headline
  method; "ucuz çözüm" the cheap fix; "pay" an allowance; "akış" a stream of customers.
  "Model" (a garment) is **style** in this series, because the same articles speak of the
  tree model. "Bayram" is "the religious holidays". Pelin's "yeğen" is a niece: English has
  to choose, and no pronoun follows.
- 2026-12-29: one dialogue line of the Turkish story is merged. The Turkish has two
  consecutive lines ("Bu yaz bu kadar etek mi alacağız?" / "Neden geçen yaz?") with no reply
  between them; in English they are one turn of Banu's. Nothing is added. The Turkish
  probably dropped a reply of Pelin's there; that is for the Turkish edition to decide.
- 2026-12-29: a site test holds the sentences of the Demand Forecast series that must be
  neither stronger nor weaker than the Turkish: that asking for 10% more without measuring
  beat the headline (21.3 against 15.5); that asking for more is not buying more (the order
  grew 4.9%, the correction's 3.0%); that the rebuilt demand itself falls short (91%, "a
  cautious estimate"); that true demand was first counted at the ticket price and moved to
  demand with promotions, with the perfect forecast played again, and that 50% more and the
  scaled-up perfect forecast were added after the first results; and that the calculation
  does not say on its own how much more to buy.
- 2026-12-29: **the order of ids and labels in Demand Forecast.** English ids and labels sort
  differently (`ONL` between `M…` and `S…`; Skirt after Shirt). The reads of the published
  tables, the options and store cells of the rebuilt demand, every sum by category and the
  category codes of the tree model follow the Turkish order (`ordering.py`; five new lists
  for colour, fabric, fit, pattern and gender, proven against the glossary by a test). The
  rebuilt demand groups with `sort=False` and arranges explicitly, so its result does not
  depend on the order of its input rows (a test shuffles them).
- 2026-12-29: the SMALL parity of Demand Forecast runs two paths (0 and 1), not five (60 runs
  of the chain in all), and on the SMALL world for every place the Turkish case builds the
  full one. **What SMALL does not exercise:** supplier capacity hardly binds there (asking
  for 10% more grows the order 10.3%, for 50% more 50.1%), so the cut that separates asking
  from buying is not seen. That cut is made inside the pinned generator, which both editions
  call; no ported code takes part in it.
- 2026-12-29: independent reading of the English Demand Forecast texts against the Turkish.
  Applied: (1) "some online when they belonged in the stores" (the direction was reversed);
  (2) "positive" for "artıda" where "ahead" could be read as ahead of the flat increases;
  (3) "ranking" for "sıra" where "order" means the purchase order; (4) "left the
  ninety-three rule alone from the start" ("at the outset" implied a later change);
  (5) "Nothing about them is new" (the year-round products, not the whole collection);
  (6) "style" for a garment model; and smaller ones (the bottom of the pot, "in our runs" for
  "bizde", "hindsight", "came out too high", "the same proportion less"). Kept on purpose:
  ticket price, the two verbs for rebuilding, the niece, the merged line.
- 2026-12-29: Product Ranking names: series "Product Ranking" (`crm/product-ranking`);
  articles `how-far-down-is-the-skirt`, `position-or-product`, `correcting-the-clicks`,
  `where-does-a-new-product-go`, `most-clicked-best-selling`, `how-success-is-measured`; demo
  "Product ranking dial". Case folder `cases/product-ranking`, package `product_ranking`,
  glossary kinds `pr_*` (355 rows of `library.tsv`). Arms: `lumoda`, `random`, `clicks`,
  `rate`, `corrected`, `exploration`, `tree`, `reserved`, `lumoda_sized`, `corrected_sized`,
  `zip`, `zip_clicks`, `zip_sized`, `multiplied`, `oracle`, `oracle_sized`. Environment
  variables `LUMODA_TR_PR_CASE`, `LUMODA_PR_OUTPUT`, `LUMODA_PR_TRIAL`,
  `LUMODA_PR_PARITY_WORK` (and the shared `LUMODA_CRM`, `LUMODA_RETAIL`,
  `LUMODA_TR_SCENARIOS`).
- 2026-12-29: Product Ranking wording. "Sıra" is a **position** (and "sıralama" the
  ranking); "sıranın payı" **the position's share**; "ilgi" **interest**, "düzeltilmiş ilgi"
  corrected interest; "gösterim" impressions; "liste açılışı" a list view; "fermuar" **the
  zip**; "çarpım" **interest × sales** wherever it names the method (the verb "multiply" is
  kept for the sums themselves); "yer ayırmak" reserving
  places; "keşif" exploration; "bedeni bulunan tıklama" clicks on a size in stock; "zar" the
  dice; "kura" by lot / the draw; "yeni gelenler" the New in page; "yarıyıl" a half-year;
  "akış" a click stream; "yüz tıklamaya satış" purchases to a hundred clicks; "manşet" the
  headline; the report's verdict HELD / DID NOT HOLD. "Börek" stays börek (cheese and
  spinach); Veli's mother takes no pronoun. "Yönetim" is the board.
- 2026-12-29: a site test holds the sentences of the Product Ranking series that must be
  neither stronger nor weaker than the Turkish (its design spec's section on decisions and
  the Turkish commit 22a5fdc, the corrections after its independent review): no claim about
  money, on the series page, in the articles and on every demo card (the ranking does not
  move sales in this data); the headline with what the five runs were (only the luck of the
  clicks changed, "we cannot count it as five separate shops"); that most of the gain does
  not come from the correction and that the expectation about raw clicks did not hold
  (+52.1%); the price of reserving places (the other products lose 1.2% while the total
  rises 0.9%; "what it takes from the others is small", never "harms nobody"); Basic's 11.5
  given with NOS's 5.2 and "do not derive a rule"; that the sales and the click rule both
  start from the product's appeal; the experiment table with both columns and "twice as long
  again" for revenue per visit; that the zip, interest × sales and the second
  measure were added after a two-month trial, and the zip with raw clicks and the zip with
  sizes later still, after the trial results of all arms; that interest × sales is one step
  ahead in the table and the zip is recommended for ease of explaining and for new products;
  and that the recommendation is not the headline method.
- 2026-12-29: **the order of ids and list names in Product Ranking.** English names sort
  differently (`category:` before `search:` where `kategori:` comes after `arama:`; Women
  between Men and Unisex only because the list says so; colour codes such as BUR and BRD).
  The reads of the published tables, the cells of a list, the report's rows and the demo's
  choices follow the Turkish order (`ordering.py`; a test proves it against the glossary and
  the generator's own constants). The generator's click engine is called with its own list
  names (`engine.PREPARED`); the case's names are put on at that door.
- 2026-12-29: **what the SMALL world does not exercise in Product Ranking.** (1) Its lists
  are 15 positions long, not 48, so positions 16 to 48 of the position's share are nil in
  both editions and the report, which divides by the share of positions 33 and 48, stops
  there in both (the Turkish `rapor.py` with a division by zero, this one the same, after the
  same 24 lines with the same numbers). The analysis behind the rest of the report and the
  cells of the demo are compared whole on SMALL; the report as a whole is compared on the
  Turkish full run (305 lines). (2) The story's skirt is not in the SMALL range; the test
  gives both editions the same scene (the Collection product launched in the measured two
  years with most clicks in its category list in its first fortnight). (3) The demo has two lists on SMALL (Women's Bottoms and Tops; eleven on the full
  world). **For the Turkish edition (not changed from here):** `rapor.py` assumes lists of
  at least 48 positions.
- 2026-12-29: **the full tables, by hand: one sum of money differs in its last digits, and
  the port is not the cause.** With one thread the English `analysis` on the full English
  tables repeats itself exactly and equals the Turkish full run's `analiz.json` everywhere
  except the mean basket of the experiment table (962.3224586003975 against the Turkish
  run's 962.3224585978652) and the five numbers worked out from it (the revenue factor and
  the four revenue-per-visit day counts; 151.82565891089516 against 151.82565891172388).
  The same query on the same English table with eight threads gave …5978668 and then
  …5978458: DuckDB adds the receipts up in an order that changes with its threads, and the
  Turkish case reads through the default connection with its own threads. Nothing printed
  changes (the report rounds to one decimal). **For the Turkish edition (not changed from
  here):** a rerun of `analiz.py` is not guaranteed to repeat the last digits of `deney`;
  `SET threads=1` would make it so. The comparison is a one-off, not a test: it needs the
  Turkish run's hidden record and the full tables.
- 2026-12-29: independent reading of the English Product Ranking texts against the Turkish.
  **Two words that changed a claim, removed:** "about" in "revenue needs about twice as long
  again" (the Turkish gives no hedge: "iki katı daha lazım") and "exactly" in the last
  article's "our calculation assumes the same". Applied on meaning: the searchers, not the
  people looking at trousers, click more (the order of two sentences); "moves it again" for
  "yine taşır"; "today as well"; "This many for position one" ("So much for" dismisses in
  English); "every position" counted as equal in the first round; "marked down" for
  "indirime giren" (the glossary's markdown; "promotion" stays for "kampanya"); "click rate"
  where "pay" is clicks per hundred impressions and not the position's share; "the
  position's share" also where the Turkish says "yerin payı"; **interest × sales** as the
  one name of the method (the article had "multiplying" beside it); best sellers in the
  plural; the confession about the two later versions of the zip rewritten so that it cannot
  be misread; "ninety thousand list views"; a product's attributes for "künye"; "if it were
  up to us"; "personalised list"; "the manager"; "sibling" for "kardeş"; bots. On the demo:
  "What should the list be ordered by?", "one with most interest", "in both rankings", "one
  position". And some thirty plainer phrasings. **Kept on purpose:** "We asked the coin" for
  "Kuraya sorduk" (Ece tosses a coin; "the draw" is not said of a coin); the article title
  "How a ranking's success is measured" (the pattern of the other series); one "said Pars",
  past in the Turkish too; "record" for "kayıt" and "stands at a position" throughout.
- 2026-12-29: the black trousers are seventh in one Product Ranking article and eighth in
  another, in both editions, and the report backs both: their median position over the
  skirt's first fortnight is 7.0, and in Lumoda's list of the day the articles show they are
  8th (44th under corrected interest, 13th in the zip). Left as in the Turkish. **For the
  Turkish edition (not changed from here):** "yedinci sıradan 44. sıraya" joins a fortnight's
  median to one day's position.
- 2026-12-29: Lifetime Value names: series "Lifetime Value" (`crm/lifetime-value`, map id
  `ltv`); articles `the-big-bag`, `what-is-a-customer-worth`, `what-the-first-basket-says`,
  `how-long-to-wait`, `the-second-year`, `how-success-is-measured` ("How a value estimate's
  success is measured"); demo "Lifetime value dial"; term `lifetime-value`. Case folder
  `cases/lifetime-value`, package `lifetime_value`, glossary kinds `ltv_*` (302 rows of
  `library.tsv`). Arms: `dice`, `basket`, `basket_contribution`, `pieces`, `dearest`,
  `premium`, `table`, `tree`, `spend`, `table_came`, `hidden`, `knowing`. Environment
  variables `LUMODA_TR_LTV_CASE`, `LUMODA_LTV_OUTPUT`, `LUMODA_LTV_REFEREE`,
  `LUMODA_LTV_PARITY_WORK` (and the shared `LUMODA_CRM`, `LUMODA_RETAIL`,
  `LUMODA_TR_SCENARIOS`).
- 2026-12-29: Lifetime Value wording. "Kalan değer" is **remaining value**; "katkı"
  **contribution**, as everywhere on the site; "kasadan geçen" what went through the till;
  "ortadaki müşteri" the customer in the middle (the median customer on the demo card);
  "kutu" a **box** in the prose (the code and the report say cell); "huy" the customer's
  **temperament** (the report's hidden type); "elde tutma payı" the retention rate, "yıllık
  kayıp payı" the annual churn rate; "klasik model" the classic model (Pareto/NBD); "kura"
  by lot / the draw; "zar" the dice; "hoş geldin hediyesi" the welcome gift; "esnaf
  lokantası" a small café that feeds the local tradespeople, and "Usta" **the cook**, as in
  Demand Forecast, with no form of address and no pronoun. "Parça" is an **item** in the
  prose and `pieces` in the code: a column called `items` would hide behind pandas'
  `DataFrame.items` (as `since_first` in Customer Churn).
- 2026-12-29: a site test holds the sentences of the Lifetime Value series that must be
  neither stronger nor weaker than the Turkish (its design spec's sections on decisions and
  the Turkish commit 5528f76, the corrections after its independent review): no gain claimed
  for the gift, on the series page, in the articles and on every demo card ("these customers
  left that money of their own accord"; "the table shows whom the gift goes to"); the costs
  as assumptions; the expectation that failed (first year × retention against the classic
  model, +34% and −12%), the explanation that was wrong (newcomers and old customers come
  back at almost the same rate) and the fix that depends on the ruler (−6%, and −22% with
  calendar-year retention; "do not hand it first prize"); that one question does nearly all
  of it and that its row was added after the results; that the tree model cannot be told
  from chance; that two of the three quarters are the customers of the main test; the guess
  called a guess; the returns of the first basket in the target and the lead without them
  (22.6%); the discount as a sign of who came, not a cause, and "not worthless"; that a week
  and a month cannot be told apart; "may be" for whom the gift moves; the formula coming out
  low; what was added afterwards; "these expectations were not blind" and "it does not count
  as a clean test"; the recommendation as one question.
- 2026-12-29: **the order of labels in Lifetime Value.** English labels sort differently
  from Turkish ones, and the Turkish code lets labels sort as text in four places that reach
  a number: the part that names a first basket when two parts are equally large (the later
  label wins), the store of a first day with two receipts (the smaller id; `ONL` after every
  store in Turkish), the codes the tree model sees for a text column (store, gender,
  category, line, segment), and the order of a sum over archetypes. `lifetime_value.ordering`
  (new in this edition) and `retail_analytics.order` put the English labels in the Turkish
  order; `tests/test_ordering.py` proves each against the glossary, and the parity tests
  compare the scores of the tree model exactly.
- 2026-12-29: `-m data` in Lifetime Value means "this code on the published English tables
  against the Turkish full run" (`tests/test_published.py`), not a run of the whole case: the
  whole case needs the hidden record of a full CRM simulation, which this repository does
  not extract at full scale. The full run by hand used the Turkish record under English
  names, in a temporary folder, and is not a test.
- 2026-12-29: in Lifetime Value the two editions agreed exactly even on six threads on the
  full tables (the run is written with nine significant digits, which hides the last digits
  of a parallel sum). **For the Turkish edition (not changed from here):** in `bedel` the sum
  over the six cells of a month runs in the order DuckDB returns a `GROUP BY ALL` over text
  keys, which is not fixed; nothing printed can change by it, but a rerun is not guaranteed
  to repeat a number that sits exactly on the ninth digit's rounding edge.
- 2026-12-29: independent reading of the English Lifetime Value texts against the Turkish.
  **One definition restored:** the segment of a first basket is the one that took the most
  money ("en çok para"), which with three segments need not be most of it. The Turkish
  edition's own review had changed "paranın çoğu" for this reason, and the English had
  "most of the money" in three places, the series' one recommended question among them. It
  now reads "Which price segment took the most money" and "did premium take the biggest
  share of the money?", and the site test forbids the old wording. **Two words that changed
  a claim:** "only" in "only about a fifth of the newcomers" (the Turkish says premium
  buyers are about as many as the list, not that they are few), and the term's definition,
  which had lost "kazanç" (now "the profit a customer will leave", "over what period and
  which profit", in the article, the term page and `terms.tsv`). **Applied on meaning:**
  "to leave" for "bırakmak" in three places, as in Customer Churn ("give up" read as
  persistence); "barely there to begin with" ("hardly ever" means seldom); "four fifths of
  your new customers get nothing" (the pronoun pointed at the good customers on the list);
  "you wait a year for each of them" ("waited on" means served); "a year on", not "within a
  year"; "even that gets a little more than halfway". **On wording:** "remaining value" in
  full in the demo's notes; the cook's lines in the story in the cook's own clipped voice
  instead of passives; "spent the most" and "the biggest first shop" ("shop the most" reads
  as most often); "your cash", not "your till", for "kasa" that cannot wait; "a clean test";
  "when the table was built" for "learnt the table"; and a dozen plainer sentences. **Kept on
  purpose:** "amount of the first basket" and "the dearest item", which follow the glossary
  keys `amount` and `dearest`; the cook is not addressed by name in one line of the last
  article ("Your regular hasn't come."); "in that top box", which settles what the Turkish
  leaves to the reader; "20–30%" with an en dash, as number ranges are written in the other
  series.
- 2026-12-30 (glossary second and third wave, search fixes; all decided here, none asked):
  **Names.** "Inventory turnover" is the term and the word used in prose on the site,
  because it is what is searched (12,100 US for "inventory turnover ratio" against 50 for
  "stock turn"); the page says once that British retailers say stock turn, and stock turn
  is an alias. "Open to buy" without hyphens, as searched. **Visible words in the two
  articles:** "inventory turnover" in What is slow-moving stock? (one sentence added, as in
  the Turkish) and "buying budget" in The third Monday (the Turkish links "alım bütçesi");
  "buying budget" is therefore an alias of open to buy, though the owner named only OTB.
  **Titles** follow the most searched form: "ratio" and "formula" for inventory turnover,
  the question for open to buy. **Kept level with the Turkish on purpose:** "the ratio is
  inflated by the profit margin" (strictly it is the mark-up; the Turkish says "kâr marjı
  kadar", to correct there first) and "stock that is not selling" used loosely on both
  pages, where the cited article keeps "non-selling stock" for pairs with no sale at all.
  **The reader's wording findings applied:** "valued at cost" and "on the same basis" for
  "written at"; "that month" in the OTB example (the Turkish says "bu ay" after "gelecek
  ay"); "the order is placed"; "what it costs" for "its price"; "budget" for "money" where
  it is the budget; "That stock is also what pulls…" (the pronoun pointed at the money);
  "loosely, it is also just called the buying budget". **Demo descriptions:** one field on
  the series, at most 220 characters, in the form "question? Choose …; see …"; a test holds
  the form and that no page prints the old template. **Stage titles:** the question form
  ("What is … in retail?") where the stage name is itself searched; CRM and warehousing
  left long until Search Console says which half is found. **Third wave:** the five with
  the most searches among the owner's candidates; aliases added for the searched forms
  (order lead time, cross dock, line haul, CLTV, churn rate). No gain is claimed on the
  lifetime-value and customer-churn pages that the articles do not claim; the Ankara
  cross-dock is called the series' own assumption. **hreflang** is decided by a column in
  `terms.tsv` and not by reading the Turkish repository at build time, so the deployed
  build does not depend on a sibling checkout; the two scripts that do have the Turkish
  checkout (`port-status`, `export-pairs`) check the column against it. **Not ported from
  the unmerged Turkish branch:** the like-for-like growth and part load pages, because
  that branch can still change before it is merged; the eleven term links are ported
  because they change no text. **Spelling:** the site stays British; the American form
  goes into aliases and one "also spelled" mention, and the price of that is in
  `docs/SEO.md`.
- 2026-12-30 (the Turkish third wave in English; all decided here, none asked): **Titles**
  are built for English search, not translated. Like-for-like: the term stays "Like-for-like
  growth" and the title carries the two searched names, British and American ("like-for-like
  sales" 110 UK, "same-store sales" 480 US). Part load: the volume files have no row for LTL
  or groupage and no call was made, so the title leads with "less than truckload (LTL)" as
  the owner suggested, and the first paragraph says that Britain says part load or groupage
  and that this site says part load; the term's name and slug do not change. Customer churn:
  "What is churn rate? …", since churn rate is searched more than customer churn. Lead time
  and lifetime value keep the titles of entry 18. **Aliases** added for the searched forms:
  like-for-like sales, same-store sales, comparable sales; less than truckload, LTL.
  **Turkish-only material left out:** the medical sense of "parsiyel", the "Termin" item,
  and the sentences that give the Turkish name of an English term. **Kept though
  Turkish-specific in origin:** loan to value. **"Kargo"** is "parcel carriers". **One
  sentence added on part load that neither the Turkish page nor an article has:** American
  LTL is mostly rated by weight and freight class, because the page opens with the American
  name and then describes a per-pallet tariff, which is the British and European way.
  **The reader's three errors, corrected:** "the days an order waits for approval do not
  show on the supplier's scorecard" said the opposite of How a scorecard is kept (your own
  late approval does go on the supplier's scorecard), rewritten from the article; "46%"
  is "about 46%", as on the Turkish page, since 2,399 ÷ 0.46 is not 5,239 (**the English
  article The second year has the bare 46% too; not changed here, to correct in both
  editions' articles together**); the TRY 4,114 / 2,227 / 69% / 42% of "There is no average
  customer" are said of "the same customers" (those who first came within one year), not
  of Lumoda's customers at large (**the Turkish page has the same looseness**). **Strength
  and scope:** "usually" and "mostly" for "çoğu zaman" where the first draft had "nearly
  always"; "the pattern and often the fabric" in the lead-time definition; lateness is
  measured against the agreed day, lead time is how long the order took; the 39,380 units
  are the first wave's, "the only wave in which the Far East got one"; the churn
  probability is read "chiefly" from three facts (two of the five methods see more); the
  39%–42% and 61% are those of the test in The second year; "will look high" without
  "always". **Kept against the reader's suggestion:** "the profit a customer will leave",
  the series' own wording of the definition (decision of 2026-12-29).
- 2026-12-30 (rest of the Turkish third wave, entry 20): **titles** from the English
  volumes the brief gave, no new call. Cover leads with the American "weeks of supply"
  (the larger volume) and carries the two British names; the term stays "Cover", with
  "weeks of stock" and "coverage" added as aliases. Control group says "treatment group"
  in the title, the name English readers search with it; "experimental group" is in the
  first paragraph. Cross-dock keeps its title. **Illustrative examples** are in TRY and
  were recomputed (ABC cumulative shares; 10% off with 15% more units is +3.5% revenue,
  with 5% more is -5.5%). **General-knowledge additions that neither the Turkish pages
  nor the articles have,** each one sentence or one item and each read by the independent
  reader: activity-based costing and the ABC of behaviour analysis; transloading;
  coverage, days of supply and forward cover; elastic and inelastic; price sensitivity;
  holdout group and universal holdout; that British retailers say weeks of cover and
  American ones weeks of supply. **Words follow the articles:** "promotion" in the
  markdown series, "campaign" and "voucher" in CRM, "artic", "rail". **The reader's
  points, applied:** the 28.6% is of "the hours spent picking and moving", not of "the
  warehouse's hours" (**the Turkish page says "deponun saatinin"; the same looseness**);
  the Ankara figures say "more than the corrected network"; "In retail it usually works
  like this" restores the Turkish page's hedge; availability is glossed with the
  article's own definition; "a little more than 11%" (the threshold is 11.1%; **the
  Turkish page rounds the same way**); "often in every store at once", as the article
  has it. **Kept against the reader's suggestion:** the heading "What does it gain, and
  what does it cost?" (speed is a gain too, not a saving), "the profit they leave" (the
  series' wording), "treatment group" where one article says "test group".
- 2026-12-30 (gross margin and the Foundations articles, entry 21; all decided here, none
  asked): **"What is retail?" is written, short, and is not a port.** The volume files
  (`ozet-us.csv`, `ozet-uk.csv`) have no row for the question in either country, and no
  call was made, so nothing measured speaks for the page. It was written all the same:
  the shelf opens with it in Turkish and the two shelves stay in the same order, the page
  pairs with the Turkish one, and the alternative had a cost. `port-status` has no way to
  leave a Turkish page out on purpose; an article without a glossary row stays under "Not
  ported yet" and the script exits 1 on every run. Dropped as belonging to the Turkish
  word: its Persian origin, the section on the electricity bill, the bank and the fuel
  station, and the closing joke about the electricity retailer. Kept: the definition,
  wholesale, the types, the retail price, how a retailer earns, why fashion is harder,
  Lumoda (8,506 SKUs "over all its seasons"; gross profit after the tax is taken out).
  **Titles** follow the English searches the brief gave. "Retail math" is the name of the
  subject in the title and once in the text, with "the British [say] retail maths"; the
  rest of the site stays British. "Markup" is written as one word, as searched and as
  "markdown" is. **Names:** the term is "Gross margin" (aliases gross profit margin, profit
  margin, margin); "çarpan" is "multiplier" (the reader: in Britain a "multiple" is first
  of all a chain); "etiket marjı" is intake margin, "gerçekleşen marj" achieved margin.
  **The Turkish sentence that a buyer is also called "ürün müdürü" or "satın almacı"** is
  left out; "A British retailer would call Pelin the merchandiser" stands in its place.
  **General-knowledge additions that neither the Turkish pages nor an article has,** each
  a sentence or two and each read by the independent reader: keystone; VAT on the ticket
  in Britain and Europe and sales tax added at the till in the United States; initial
  markup (IMU) and maintained markup, which American buyers work out on the selling
  price, so that an American reader of "markup vs margin" is not misled by this page's
  cost-based markup; landed cost; the Old French origin of "retail"; retail banking and
  retail investor; multichannel against omnichannel; that Britain has field merchandisers
  too; that a head-office title with "merchandiser" or "merchant" in it in America sits
  nearer the buyer; weeks of supply and same-store sales as the American names. **One
  sentence made more exact than the Turkish:** an empty shelf lowers the rate of sale "if
  the week's sales are still divided by seven", because the formula four paragraphs above
  it divides by the days on the shelf. **The reader's points, applied:** the retail price
  "with the tax in it" contradicted the margin page for an American reader; "in most
  places" for "çoğu yerde" (the draft had "almost everywhere"); "rather than with
  experience" (the draft had "not with experience alone"); "The product is on the shelf"
  (the draft said it "looks as if" it is); "will sell well"; the last line of What is
  retail? no longer says "half"; "in British fashion retail it usually means" in the
  merchandiser summary; and the wording points (planogram, signs off, weekly snapshot,
  "It is a lost sale", "that is replenishment", the table's row labels). **In What is
  retail analytics?** "more than twenty of these decisions …, a series for each" gives
  "them" something to point at; the Turkish "bunların" has the same looseness.
  **For the Turkish edition (not changed from here):** nothing wrong was found in the four
  Turkish pages.
