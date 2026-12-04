# Plan — English edition of perakendeanalitigi.com

## What there is to port (Turkish repo, origin/main 632d0ca, 2026-12-04)

| Piece                                   | Size                                     |
|-----------------------------------------|------------------------------------------|
| Articles (`site/src/content/yazi`)      | 64 articles, ~109k words, 10 areas       |
| Glossary, areas, cast (`sozluk`, `alan`, `kadro`) | 33 terms, 10 areas, 5 people, ~7k words |
| Series pages (`dizi`)                   | 11                                        |
| Case code (`vakalar/`, 11 folders)      | ~108k lines of Python incl. tests        |
| Data generator (`veri/`, Lumoda v4)     | ~28k lines; **not ported, used pinned**  |
| Site (`site/`, Astro 7, Cloudflare)     | ~8.7k lines of TS/Astro                   |
| Data tables                             | 24 tables (retail + CRM), 188 columns    |

Case folders: ortak (shared library), rpt, replenishment, allocation, beden-paket,
kumeleme, markdown, blok-transfer, kiriklik, yasam-egrisi, yok-satma.

## Phases

0. **Decisions and glossary.** Settle the open decisions below; fill `table_en` and
   `column_en` in `glossary/columns.tsv`, category values, store and product names,
   and the empty rows of `glossary/terms.tsv` and `glossary/names.tsv`.
1. **Data.** `data/` builds Lumoda v4 with the pinned Turkish generator, relabels every
   table through the glossary and writes an English DuckDB/Parquet set. Tests: every
   Turkish column and category value has an English name; row counts and every numeric
   column are identical before and after relabelling.
2. **Site skeleton.** Port the Astro site with its design, glossary pages, build-time
   checks, sitemap and the JS-free visit counter, English code throughout, on
   retailanalyticslab.com (own Cloudflare Worker, own analytics dataset, own Search
   Console property). Empty of articles at first.
3. **Shared case library.** Port `vakalar/ortak` (source connection, clean views) to
   read the English dataset.
4. **Series, one at a time.** For each: port the case code, show with a parity test on
   a toy or SMALL world that it gives the Turkish code's numbers exactly, then write the
   English articles from the Turkish full run's report, with a test that every article
   number is in that report. A full English run is optional (owner, 2026-12-04). Adapt, do not transliterate: an English reader gets the same story
   and the same numbers in natural English.
5. **Data packages.** Decide whether the Kaggle and Hugging Face packages switch to the
   English dataset (they already carry English descriptions over Turkish columns).

## Open decisions (owner)

Recommendation listed first in each.

1. **Setting.** Keep Lumoda a Turkish retailer (Turkish cities, TRY, Turkish holidays),
   translating only labels. The generator encodes the Turkish calendar and climate;
   moving the story to another country would mean a different generator and different
   numbers. Alternative: relocate to a fictional or real English-speaking market (new
   generator work, numbers no longer shared with the Turkish site).
2. **Cast.** Give the five people English names that keep their initials and roles
   (Ali/Veli allocators, Pelin planner, Banu buyer, Pars analyst), or keep the Turkish
   names as they are, which also fits the Turkish setting.
3. **Column naming.** English snake_case mirroring the Turkish structure
   (`magaza_id` → `store_id`, `urun` → `product`).
4. **URLs.** English slugs throughout (`/glossary/sell-through-rate/`), no
   language prefix, since the domain itself is the English edition.
5. **Series order.** Start with RPT (the Turkish site's only non-brand search demand is
   for RPT definitions) after the foundations series, then follow the Turkish
   publication order.
6. **Repository.** GitHub `lumtify-ai/retailanalyticslab`, private until the first
   series is ready, then public like the Turkish repo.
