# Search plan for retailanalyticslab.com

Written 2026-12-30. The Turkish edition's plan is in its own repository
(`docs/seo/2026-12-29-seo-plani.md`); this one covers the English site only.

## What the data is

- **Search volume.** Monthly Google searches for 153 English keywords, United
  States and United Kingdom, fetched for the Turkish plan (Turkish repository,
  `docs/seo/veri/ozet-us.csv` and `ozet-uk.csv`). No new volume call was made.
- **Search results.** The first page of US results for 40 of those keywords,
  fetched on 2026-12-30 (`docs/seo/serp-us.txt` is the list,
  `docs/seo/serp-us-summary.txt` the domains per keyword; the raw answers are in
  the Turkish repository under `docs/seo/veri/serp-us-*.json`). Cost: USD 0.16.
- **Not looked at:** Search Console. What is needed from it is listed at the end.

## Finding 1: the searches are definition questions here too

The Turkish plan found that people search for what a term means, not for the
topic of a series. The same holds in English, with larger numbers. Monthly
searches, US | UK:

| Keyword | US | UK | Page on this site |
|---|---:|---:|---|
| price elasticity of demand | 33,100 | 8,100 | /glossary/price-elasticity/ (page since the rest of the Turkish third wave) |
| sku meaning | 18,100 | 6,600 | /glossary/stock-keeping-unit/ |
| cannibalization | 14,800 | 720 | /glossary/cannibalisation/ |
| moq meaning | 12,100 | 2,900 | /glossary/minimum-order-quantity/ |
| inventory turnover ratio | 12,100 | 720 | /glossary/inventory-turnover/ (new) |
| lead time | 12,100 | 3,600 | /glossary/lead-time/ (new) |
| cross docking | 12,100 | 480 | /glossary/cross-dock/ (new) |
| sell through rate | 6,600 | 170 | /glossary/sell-through-rate/ |
| markup vs margin | 5,400 | 1,300 | none |
| linehaul | 3,600 | 390 | /glossary/linehaul/ (new) |
| customer lifetime value | 3,600 | 880 | /glossary/lifetime-value/ (new) |
| churn rate | 2,900 | 590 | /glossary/customer-churn/ (new) |
| safety stock | 2,400 | 170 | /glossary/safety-stock/ |
| dead stock | 2,400 | 320 | short entry |
| open to buy | 480 | 70 | /glossary/open-to-buy/ (new) |
| rate of sale | 390 | 110 | /glossary/rate-of-sale/ |

Against that, the topics of the series: demand forecasting 1,300 | 260, route
optimization 1,600 | 140, order picking 880 | 110, merchandise planning 480 | 50,
retail analytics 390 | 70, assortment planning 260 | 20, warehouse slotting
170 | 20, repeat order 110 | 50.

## Finding 2: it differs from Turkish in two ways

1. **Some series topics are searched in English.** Demand forecasting, route
   optimization and order picking have real volume, which their Turkish
   counterparts do not. Their first pages belong to software vendors and tool
   pages, so a series cover will not get there soon, but the series are not
   invisible by nature as they are in Turkish.
2. **The definition results are held by large sites.** This site appears on none
   of the forty first pages. Wikipedia is on 21 of them, NetSuite on 17,
   Investopedia on 12, the Cambridge dictionary on 8. The head terms (sku
   meaning, lead time, churn rate, customer lifetime value, inventory turnover
   ratio, cross docking, safety stock, price elasticity) are theirs. In Turkish
   the same questions were answered by small sites or by nobody.

Where the first page is thin (small specialist sites, a forum thread on top):
sell through rate, rate of sale, open to buy, weeks of supply, retail math,
linehaul, moq meaning (after the first result), supplier scorecard, gmroi.
These are retail's own mid-volume terms, and they are where a page with a worked
example and real numbers can be on the first page.

Where the query means something else to most searchers: lead time (also software
delivery), markdown meaning (the markup language), repeat order and
replenishment meaning (dictionary pages), dead stock (unworn vintage trainers),
churn rate (subscriptions).

## What was done in this session

- **Two term pages ported from Turkish:** inventory turnover, open to buy.
- **Five short entries promoted to pages,** the top five by volume among the
  candidates: lead time, cross-dock, lifetime value, linehaul, customer churn.
  The rules are the ones of the first wave: at least 450 words, cited from a
  published article with a term link, every Lumoda number from a published
  article.
- **Titles of the ten older term pages reviewed.** The title carries the most
  searched form and stays equal to the H1. Changed: stock-keeping unit ("SKU
  meaning: what is a stock keeping unit?"), minimum order quantity ("MOQ meaning:
  what is minimum order quantity?"), safety stock ("Safety stock formula: how to
  calculate safety stock"), sell-through rate and rate of sale (the "what it is
  and how to calculate it" form). Left as they were: cannibalisation, option,
  broken size set, size ratio, slow-moving stock.
- **Stage page titles.** Three reworded to the question searched (repeat order,
  replenishment, markdown) and five given a search title for the first time
  (allocation, assortment, range plan, store clustering, transfer). The CRM and
  warehousing titles are long (78 and 82 characters before the site suffix) and
  wait for Search Console data.
- **A home-page shelf and a glossary index** that link straight to every term
  page, generated from the entries with a page.
- **A description of its own for each of the twenty demo pages.**
- **hreflang.** A term page names its Turkish page only where the Turkish
  edition has one (`glossary/terms.tsv`, column `page_tr`). Cross-dock and
  linehaul have no Turkish page, so they print no hreflang link.

## Added with the Turkish edition's third wave (same day, branch `glossary-third-wave`)

- **Two more term pages:** like-for-like growth ("What are like-for-like sales?
  LFL and same-store sales growth"; same store sales 480 | 20, like for like
  sales 70 | 110) and part load ("What is less than truckload (LTL)? Part load
  and groupage explained"). The volume files have no row for LTL or groupage
  and no new volume call was made; the title leads with the name used most
  widely and the page says in its first lines that the site says part load.
- **Three pages brought level with the Turkish pages:** lead time, customer
  churn, lifetime value. The customer churn title now opens with the form
  searched most ("What is churn rate? Customer churn and how to measure it in
  retail"; churn rate 2,900 | 590 against customer churn 1,900 | 390).
- The site has 19 term pages and 222 pages in all.

## Added with the rest of the Turkish third wave (same day, branch `glossary-third-wave-2`)

- **Four more term pages**, titles built on the English searches (US | UK a
  month), not on the Turkish titles:
  - ABC analysis, a new entry: "What is ABC analysis? How to do it, with an
    example and the Pareto rule" (abc analysis 1,300 | 260). It stood under
    "pages the site does not have".
  - Cover: "What is weeks of supply? Weeks of cover, stock cover and the
    formula" (weeks of supply formula 260 | 10, weeks of supply 90 | 10, weeks
    of cover 10 | 10). The title carries the American name first and both
    British names; the term stays "Cover", the word the articles use.
  - Price elasticity: "What is price elasticity of demand? The formula and how
    to measure it" (33,100 | 8,100). The first page is textbooks and
    Investopedia; what this page has that they do not is four measurements of
    the same elasticity next to the true one.
  - Control group: "What is a control group? Control and treatment groups, with
    a retail example" (22,200 | 590). Most of that volume is school science;
    the page answers the definition first and then stays in retail.
- **Cross-dock brought level with the Turkish page.** Title unchanged ("What is
  cross-docking? How a cross-dock differs from a DC"; cross docking 12,100 |
  480). It now has a Turkish page to pair with and prints hreflang.
- No new volume call. The site has 23 term pages and 226 pages in all.

## Added with the Turkish gross margin page and Foundations articles (same day, branch `foundations-and-margin`)

Three of the four "pages the site does not have" (US | UK a month):

- **Gross margin**, a new term and a page: "Markup vs margin: the difference,
  the formulas and a conversion table" (markup vs margin 5,400 | 1,300). The
  term stays "Gross margin"; the title and the second heading carry the
  searched phrase.
- **"What does a merchandiser do? Buyer, merchandise planner and allocator"**
  (what does a merchandiser do 1,600 | 260; merchandise planner 480 | 50). The
  first part is written for the English uses of the word, American and British,
  not translated.
- **"Retail math formulas: the retail KPIs and how to calculate them"** (retail
  math 1,900 | 20; retail kpis 480 | 390; retail math formulas 110 | 10). The
  searched name is American, so the title says "math"; the text says once that
  the British say retail maths. Every measure links to its term page.
- **"What is retail? Retail vs wholesale, and how a retailer makes money"**, a
  short article, not a port. The volume files have no row for this question in
  either country and no call was made; the page is there to open the shelf and
  to keep the two editions paired, not for a volume that was measured.
- No new volume call. The site has 24 term pages and 230 pages in all.

## Technical audit of the built site (220 pages at the time)

| Check | Result |
|---|---|
| Two pages with the same `<title>` | none; a test now guards it |
| Two pages with the same description | none; a test now guards it |
| A word glued to a link (`word<a`) | none; the test existed |
| Term pages in the sitemap | all of them; 219 URLs, every indexed page except the 404 |
| hreflang to a page that does not exist | found and fixed (above) |
| Demo pages sharing one description template | found and fixed |
| Longest titles | warehousing 107 and CRM 103 characters with the suffix; not changed yet |

## Next, in order

1. **Term pages by chance, not by volume alone.** Supplier scorecard, dead
   stock, stockout day. (Like-for-like growth, part load, cover and price
   elasticity, which stood here, became pages with the Turkish edition's third
   wave; see above.)
2. **Pages the site does not have.** Planned in Turkish first, then ported:
   gmroi (880 | 50), which has a thin first page. (ABC analysis, markup vs
   margin, retail math and what does a merchandiser do are pages now; see
   above.)
3. **Series covers for the three searched topics** (demand forecasting, route
   optimization, order picking): check that the cover's title and first
   paragraph use the searched phrase. No rewrite before Search Console shows
   whether they are indexed.
4. **Links from outside.** The definition results are won by authority. The
   dataset on Kaggle and the case code are the two things other sites can link
   to; nothing was done about this in the session.

## The spelling decision and what it costs

The site is written in British English and that was not changed. Where the
American spelling is searched, it is added to the entry's aliases and used once
in the first paragraphs ("also spelled …"): cannibalization, SKU
rationalization.

| British (the site) | US | UK | American | US | UK |
|---|---:|---:|---|---:|---:|
| cannibalisation | 880 | 1,300 | cannibalization | 14,800 | 720 |
| SKU rationalisation | 10 | 20 | SKU rationalization | 480 | 30 |
| route optimisation | not measured | | route optimization | 1,600 | 140 |

The cost: on the three terms where the two spellings differ, the title, the H1
and the URL carry the form that is searched seventeen times less in the United
States (cannibalisation) or hardly at all (SKU rationalisation). Google treats
the two spellings as the same word when it matches a page to a query, so the
page can still be shown; what is lost is the exact match in the title a US
searcher sees, and with it some clicks. How much cannot be read from this data.
Search Console will show it: impressions and position for "cannibalization"
against "cannibalisation" on the same page. If the American form gets
impressions at a poor position, the choice to revisit is the title of that one
page, not the spelling of the site.

## What is needed from Search Console (English property)

1. **Pages > Indexing:** the count of indexed pages, and the URL lists under
   "Crawled – currently not indexed", "Discovered – currently not indexed" and
   "Duplicate without user-selected canonical".
2. **Performance > Queries and Pages,** last 28 days and last 3 months, with
   impressions, clicks, CTR and average position; exported, not a screenshot.
   The term pages and the stage pages are the rows that matter.
3. **Performance filtered by country** (United States, United Kingdom, Turkey),
   to see which market the site is shown in.
4. **Sitemaps:** whether `sitemap-index.xml` was read and how many URLs were
   discovered from it.
5. **URL inspection** of two term pages (one old, one new) after the new pages
   are live, and of one page with hreflang, to see that the Turkish alternate is
   recognised.

## How to tell whether it worked

Four weeks after the pages are live: the new term pages are indexed; they get
impressions for the query in their title; the thin-first-page terms (sell
through rate, open to buy, rate of sale, linehaul) show an average position
inside the first twenty. If the head terms show nothing, that is expected and
not a reason to rewrite them.
