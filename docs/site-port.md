# Porting the site (phase 2)

The Turkish site lives in `C:\Claude\perakendeanalitigi\site` (Astro 7, static, one
Cloudflare Worker for the visit counter). The English site lives in `site/` here. Same
design, same build-time checks, same tests, English everywhere: file names,
identifiers, comments, content, URLs. Empty of articles at first.

Names of phases, stages, algorithms, series, pages, collections, article types and
statuses come from `glossary/site.tsv`; glossary term slugs from `glossary/terms.tsv`
(`slug_en`). Do not invent another name; add it to the glossary first.

## Site facts

| Turkish                         | English                                   |
|---------------------------------|-------------------------------------------|
| `https://perakendeanalitigi.com` | `https://retailanalyticslab.com`          |
| Worker `perakendeanalitigi`      | `retailanalyticslab`                      |
| Analytics dataset `perakende_sayac`, binding `SAYAC` | `retaillab_counter`, binding `COUNTER` |
| `/sayac.gif`                     | `/counter.gif`                            |
| `npm run dogrula`, `npm run sayac` | `npm run validate`, `npm run counter`   |
| Footer "Bir Lumtify projesi"     | "A Lumtify project", plus a link to the Turkish edition |
| Demo scenarios `src/data/senaryolar/*.json` | not ported in phase 2 (they are numbers; phase 4) |

Every series has `demo: false` until its scenario is ported in phase 4.

## Files

| Turkish                          | English                         |
|----------------------------------|---------------------------------|
| `src/data/harita.ts`             | `src/data/map.ts`               |
| `src/lib/yol.ts`                 | `src/lib/path.ts`               |
| `src/lib/agac.ts`                | `src/lib/tree.ts`               |
| `src/lib/agacSekli.ts`           | `src/lib/treeShape.ts`          |
| `src/lib/alanBasligi.ts`         | `src/lib/areaTitle.ts`          |
| `src/lib/basliklar.ts`           | `src/lib/headings.ts`           |
| `src/lib/demoBicim.ts`           | `src/lib/demoFormat.ts`         |
| `src/lib/dogrula.ts`             | `src/lib/validate.ts`           |
| `src/lib/haritaDurumu.ts`        | `src/lib/mapStatus.ts`          |
| `src/lib/haritaGirdisi.ts`       | `src/lib/mapInput.ts`           |
| `src/lib/sozlukSayfasi.ts`       | `src/lib/glossaryPage.ts`       |
| `src/lib/yayinDurumu.mjs`        | `src/lib/publication.mjs`       |
| `src/lib/zorunlu.ts`             | `src/lib/required.ts`           |
| `scripts/dogrula.ts`             | `scripts/validate.ts`           |
| `scripts/sayac-oku.ts`           | `scripts/read-counter.ts`       |
| `scripts/sayacOzeti.ts`          | `scripts/counterSummary.ts`     |
| `tests/yardimci/icerikDurumu.ts` | `tests/helpers/contentState.ts` |
| `tests/<x>.test.ts`              | `tests/<English module name>.test.ts` |
| `tests/fixtures/bos-icerik`, `bozuk-icerik`, `yanlis-uzanti`, `yetim-dizi` | `empty-content`, `broken-content`, `wrong-extension`, `orphan-series` |
| `src/layouts/Temel.astro`, `Yazi.astro` | `Base.astro`, `Article.astro` |
| `src/styles/site.css`            | `src/styles/site.css`           |

Components: AlgoritmaSatiri → AlgorithmRow, BuYazida → InThisArticle, Demo → Demo,
DiziEtiketi → SeriesLabel, DiziGezinme → SeriesNav, DiziKarti → SeriesCard,
DiziYanListesi → SeriesSideList, DiziYanMenu → SeriesSideMenu, DurumNoktasi →
StatusDot, FazHaritasi → PhaseMap, FazKarti → PhaseCard, FazSayfasi → PhasePage,
Kadro → Cast, KirintiYolu → Breadcrumbs, Lumtify → Lumtify, Rozet → Badge,
SurecHatti → ProcessLine, T → T (prop `k`, a glossary slug).

Pages: `[alan]` → `[area]`, `[dizi]` → `[series]`, `[yazi]` → `[article]`,
`sozluk.astro` and `sozluk/[terim].astro` → `glossary.astro` and
`glossary/[term].astro`, `kadro` → `cast`, `veri-seti` → `dataset`, `sezon-oncesi`,
`sezon-ici`, `diger-surecler` → `pre-season`, `in-season`, `other-processes`, `404`.

## Content collections

Folders `src/content/{area,series,article,glossary,cast}`.

| Collection | Turkish field → English field |
|------------|-------------------------------|
| area       | baslik → title, aramaBasligi → searchTitle, tanim → definition |
| series     | baslik → title, alan → area, ozet → summary, algoritmalar → algorithms, demo → demo, kavram → concept |
| article    | baslik → title, tip → type (story, explainer, technical, results), sira → order, ozet → summary, yazar → author, durum → status (published, draft) |
| glossary   | terim → term, kisa → short, ingilizce → dropped, esanlam → aliases, sayfa → page, aramaBasligi → searchTitle |
| cast       | ad → name, rol → role, tanitim → intro |

Article ids still come from the path: `article/<area>/<series>/<slug>.mdx` or
`article/<area>/<slug>.mdx` (foundations only).

## Exported identifiers

`src/data/map.ts`: types `Algorithm {id, name}`, `Stage {no, slug, name, algorithms}`,
`PhaseSlug`, `Phase {slug, name, stages}`; `MAP`, `RESERVED_ROOT_NAMES`, `FOUNDATIONS`,
`findStage(slug) → {phase, stage}`, `findAlgorithm(id) → {phase, stage, algorithm}`,
`SEASON_AXIS`, `axisContinues(phase, next)`.

`path.ts`: `ArticlePath {area, series, slug}`, `parseArticlePath(id)`, `articleUrl(path)`.

`tree.ts`: `ArticleSummary {id, slug, title, type, order, status, summary, url}`,
`seriesArticles(articles, area, series)`, `areaArticles(articles, area)`,
`neighbours(sorted, slug) → {previous, next}`.

`treeShape.ts`: `DEFINITION_MIN_LENGTH`, `Collection`, `TreeFile`,
`validateTreeShape(files)`.

`areaTitle.ts`: `areaTitle(areaId, data)`. `headings.ts`: `articleHeadings(headings)`.
`demoFormat.ts`: `demoValue(measure, value)`. `required.ts`: `required(entry,
collection, id)`.

`validate.ts`: `ArticleInput`, `SeriesInput`, `AreaInput`, `validateAll(...)`.

`mapStatus.ts`: `SeriesLink {id, title, url, algorithms, published, articleCount}`,
`SeriesRef {title, url, articleCount}`, `AlgorithmStatus = {kind: 'active', series} |
{kind: 'faded'}`, `Progress {active, total}`, `algorithmStatus`, `isStageActive`,
`stageProgress`, `phaseProgress`.

`mapInput.ts`: `seriesLinks(series, articles)`, `phaseCrumb(areaId)`, `getPhase(slug)`.

`glossaryPage.ts`: `TERM_PAGE_MIN_WORDS`, `TermInput`, `TermArticle`,
`termUrl(id, page)`, `countWords(body)`, `articlesMentioningTerm(articles, term)`,
`validateGlossaryPages(terms, articles)`.

`publication.mjs`: `articleUrlFromId(id)`, `draftArticleUrls(articleRoot)`,
`FOUNDATIONS`, `inactiveStageUrls(areaRoot, articleRoot)`,
`draftSeriesUrls(seriesRoot, articleRoot)`, `sitemapFilter(excluded)`.

`counterSummary.ts`: `Row`, `Reason` ('no page' | 'not an image' | 'bot' |
'old Chrome' | 'data centre'), `exclusionReason(row)`, `summarise(rows)`, `query(days)`.
`worker/index.ts`: `counterResponse(request, env, now)`.

Anything else: translate the Turkish name into the English a TypeScript developer
would choose, camelCase for values, PascalCase for types and components.

## Rules of the port

- Behaviour is the same; only language changes. Where a rule depends on Turkish
  (word counts, character classes, sorting, `tr-TR` locale, Turkish quotation marks),
  make it right for English and say so in a comment.
- Comments are translated, keeping the reason they give. A comment that records an
  incident on the Turkish site keeps it, said as an incident there
  ("on the Turkish site, 2026-09-03, …").
- British English in prose and UI text; code identifiers in ordinary programming
  English.
- No Turkish identifier, file name, route or UI string survives. Proper nouns stay:
  Lumoda, Lumtify, the cast's names.
