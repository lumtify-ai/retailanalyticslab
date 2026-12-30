// site/tests/build.test.ts
//
// Builds the site and checks the output. Ported from the Turkish site's build
// test. The first articles are the two Foundations articles, which sit off the
// map, and the Repeat Order (RPT) series, the first published series (with a
// story and an article with maths). Every generic check runs now, and so does
// every check that needs a published article, series, story or maths; checks
// that still need more (a demo scenario, the four series the "What is retail
// analytics?" article names) are written but skipped, each with its reason.
// Un-skip them as the series are ported.
import { execSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import matter from 'gray-matter'
import { beforeAll, describe, expect, it } from 'vitest'
import { findAlgorithm, findStage, MAP } from '../src/data/map'
import { TURKISH_SITE, turkishPage, turkishPath } from '../src/lib/editions'
import {
  activeAlgorithms,
  AREA_ROOT,
  ARTICLE_ROOT,
  expectedNoindex,
  publishedArticleCount,
  seriesList,
  seriesOrder,
  stages,
} from './helpers/contentState'

const ROOT = fileURLToPath(new URL('../', import.meta.url))
const DIST = fileURLToPath(new URL('../dist/', import.meta.url))
/** `site` in astro.config.mjs; the sitemap prints absolute URLs. */
const SITE = 'https://retailanalyticslab.com'
/** The tag src/layouts/Base.astro prints for `noindex`. */
const NOINDEX = '<meta name="robots" content="noindex">'
/** The skip reason for checks that need a demo scenario file. */
const NEEDS_DEMO = 'needs a demo scenario; phase 4'
const REPO = 'https://github.com/lumtify-ai/retailanalyticslab'
/** The Foundations articles, by slug (glossary/site.tsv · article). */
const WHAT_IS = 'what-is-retail-analytics'
const PRODUCT_HIERARCHY = 'product-hierarchy'

function read(path: string): string {
  return readFileSync(DIST + path, 'utf-8')
}

/** "1 article", "7 articles" — as SeriesLabel and SeriesCard print it. */
function articles(n: number): string {
  return `${n} ${n === 1 ? 'article' : 'articles'}`
}

/** Escapes text the way Astro escapes an expression in markup. */
function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

/**
 * Every HTML file under dist, with slash-separated paths relative to DIST.
 *
 * Promises that must hold site-wide (no JavaScript, no dates) would let a new
 * template quietly break them if they were tested on one or two sample pages.
 * This helper spreads the check over the whole tree.
 */
function allPages(): { path: string; html: string }[] {
  const result: { path: string; html: string }[] = []
  function walk(dir: string) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const fullPath = join(dir, entry.name)
      if (entry.isDirectory()) walk(fullPath)
      else if (entry.name.endsWith('.html')) {
        result.push({
          path: relative(DIST, fullPath).split(sep).join('/'),
          html: readFileSync(fullPath, 'utf-8'),
        })
      }
    }
  }
  walk(DIST)
  return result
}

// Every <script> other than JSON-LD. AI crawlers do not run JS; anything that
// depends on JavaScript does not exist for them.
const SCRIPT_PATTERN = /<script(?![^>]*type="application\/ld\+json")/

/** Glossary entries in the content, with their frontmatter. */
const GLOSSARY_ROOT = fileURLToPath(new URL('../src/content/glossary/', import.meta.url))
function glossaryEntries(): { id: string; data: Record<string, unknown> }[] {
  return readdirSync(GLOSSARY_ROOT)
    .filter((name) => name.endsWith('.md'))
    .map((name) => ({ id: name.slice(0, -3), data: matter(readFileSync(GLOSSARY_ROOT + name, 'utf-8')).data }))
}
const pagedEntries = () => glossaryEntries().filter((e) => e.data.page === true)

/** Area entries in the content, with their frontmatter. */
function areaEntries(): { id: string; data: Record<string, unknown> }[] {
  return readdirSync(AREA_ROOT)
    .filter((name) => name.endsWith('.md'))
    .map((name) => ({ id: name.slice(0, -3), data: matter(readFileSync(join(AREA_ROOT, name), 'utf-8')).data }))
}

/** The `.mdx` article sources, relative to ARTICLE_ROOT with forward slashes. */
function articleSources(): string[] {
  if (!existsSync(ARTICLE_ROOT)) return []
  return (readdirSync(ARTICLE_ROOT, { recursive: true }) as string[])
    .map((name) => name.split(sep).join('/'))
    .filter((name) => name.endsWith('.mdx'))
}

/** An article's frontmatter, by its source path relative to ARTICLE_ROOT. */
function articleData(source: string): Record<string, unknown> {
  return matter(readFileSync(join(ARTICLE_ROOT, source), 'utf-8')).data
}

/** A scenario file, read without importing it (none exist in phase 2). */
function readScenario(series: string): {
  parameters: { name: string; label: string; values: unknown[] }[]
  results: Record<string, { summary: Record<string, number> }>
} {
  return JSON.parse(readFileSync(join(ROOT, 'src/data/scenarios', `${series}.json`), 'utf-8'))
}

/** The first published series with at least `n` articles, for the article-page checks. */
function sampleSeries(n: number): { area: string; series: string; order: string[] } {
  const found = seriesList()
    .filter((s) => s.published)
    .map((s) => ({ area: s.area, series: s.series, order: seriesOrder(s.area, s.series) }))
    .find((s) => s.order.length >= n)
  if (!found) throw new Error(`No published series with ${n} articles yet.`)
  return found
}

/** The built page of the first article of a given type, e.g. 'story'. */
function firstArticleOfType(type: string): string {
  const source = articleSources().find((s) => articleData(s).type === type)
  if (!source) throw new Error(`No article of type "${type}" yet.`)
  return `${source.slice(0, -'.mdx'.length)}/index.html`
}

beforeAll(() => {
  execSync('npm run build', { cwd: ROOT, stdio: 'inherit' })
}, 300_000)

describe('build output', () => {
  it('the home page is built at the root, with no language prefix', () => {
    expect(existsSync(DIST + 'index.html')).toBe(true)
    expect(existsSync(DIST + 'en')).toBe(false)
    expect(existsSync(DIST + 'tr')).toBe(false)
  })

  it('every redirect rule is a well-formed permanent move', () => {
    // The Turkish site's rules (/tr/ and /planlama/) move addresses it once
    // published; this site never published them, so its _redirects starts with
    // no rules. When a published address moves, its rule is a 301.
    const rules = read('_redirects')
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line !== '' && !line.startsWith('#'))
    for (const rule of rules) expect(rule).toMatch(/^\/\S*\s+\/\S*\s+301$/)
  })

  it('robots.txt is open to every crawler and says so explicitly', () => {
    // The site's whole strategy is to be quoted; no crawler is blocked. If no
    // Content-Signal is written, the site owner counts as "neither allowing nor
    // forbidding", so all four signals are written out (on the Turkish site,
    // 2026-09-03).
    const robots = read('robots.txt')
    expect(robots).toMatch(/^User-agent: \*$/m)
    expect(robots).toMatch(/^Allow: \/$/m)
    expect(robots).toMatch(/^Content-Signal: search=yes,ai-input=yes,ai-train=yes,use=full$/m)
    expect(robots).not.toMatch(/^Disallow:\s*\/\s*$/m)
    expect(robots).toContain(`Sitemap: ${SITE}/sitemap-index.xml`)
  })

  it('pages are marked British English', () => {
    expect(read('index.html')).toContain('<html lang="en-GB"')
  })
})

describe('deployment configuration', () => {
  it('the wrangler configuration points at the dist directory', () => {
    // The file's existence matters as much as its contents: when wrangler finds
    // no configuration it runs its own auto-config flow, installs the
    // @astrojs/cloudflare adapter and breaks the build. On the Turkish site,
    // 2026-09-03, two deployments in a row failed this way.
    const config = readFileSync(ROOT + 'wrangler.jsonc', 'utf-8')
    expect(config).toMatch(/"directory":\s*"\.\/dist"/)
  })

  it('a missing address serves the custom 404 page', () => {
    // The default `none` returns a 404 with no body; measured live on the
    // Turkish site (2026-09-03), 0 bytes came back and the built 404.html was
    // never served.
    const config = readFileSync(ROOT + 'wrangler.jsonc', 'utf-8')
    expect(config).toMatch(/"not_found_handling":\s*"404-page"/)
    expect(existsSync(DIST + '404.html')).toBe(true)
  })

  it('the cloudflare adapter is not a dependency', () => {
    // The site is fully static; it needs no SSR adapter, and the adapter does
    // not work with Astro 7. If a tool quietly adds it, this test fails.
    const pkg = JSON.parse(readFileSync(ROOT + 'package.json', 'utf-8'))
    const all = { ...pkg.dependencies, ...pkg.devDependencies }
    expect(Object.keys(all)).not.toContain('@astrojs/cloudflare')
  })

  it('the Worker runs first only on the counter address', () => {
    // Pages must stay static: if the Worker stepped into every request, its
    // time, quota and failure surface would spread over the whole site. The file
    // is JSONC, so the text is checked.
    const config = readFileSync(ROOT + 'wrangler.jsonc', 'utf-8')
    expect(config).toMatch(/"run_worker_first":\s*\[\s*"\/counter\.gif"\s*\]/)
    expect(config).toMatch(/"main":\s*"worker\/index\.ts"/)
  })

  it('the counter is not shadowed by a real file', () => {
    expect(existsSync(DIST + 'counter.gif')).toBe(false)
  })

  it('the wrangler version is pinned', () => {
    // Without it, `npx wrangler deploy` downloads the latest; that is exactly
    // how the auto-config behaviour of 4.128.0 arrived on the Turkish site
    // without anyone changing anything.
    const pkg = JSON.parse(readFileSync(ROOT + 'package.json', 'utf-8'))
    expect(pkg.devDependencies.wrangler).toMatch(/^\d+\.\d+\.\d+$/)
  })
})

describe('content collections', () => {
  const content = fileURLToPath(new URL('../src/content/', import.meta.url))
  const entries = (name: string) =>
    (readdirSync(content + name, { recursive: true }) as string[]).filter((f) => /\.mdx?$/.test(f))

  it('area, series, glossary and cast are filled', () => {
    for (const name of ['area', 'series', 'glossary', 'cast']) {
      expect(entries(name).length, name).toBeGreaterThan(0)
    }
  })

  it('the article collection is filled', () => {
    expect(entries('article').length).toBeGreaterThan(0)
  })
})

describe('base layout', () => {
  it('the top menu is on the page', () => {
    const html = read('index.html')
    expect(html).toContain('href="/dataset/"')
    expect(html).toContain('href="/glossary/"')
  })

  it('the page description is printed as a meta tag', () => {
    expect(read('index.html')).toContain('name="description"')
  })

  it('the footer names Lumtify and links to the Turkish edition', () => {
    for (const { path, html } of allPages()) {
      const footer = html.slice(html.indexOf('<footer>', html.indexOf('</main>')))
      expect(footer, path).toContain('href="https://lumtify.com"')
      expect(footer, path).toContain('Lumtify</a> project')
      expect(footer, path).toContain('href="https://perakendeanalitigi.com"')
    }
  })
})

describe('glossary term pages', () => {
  // On the Turkish site the glossary was one page; the terms people search for
  // got their own pages (src/lib/glossaryPage.ts). The first wave was chosen
  // from Search Console and search suggestions; RPT, replenishment and markdown
  // are deliberately not among them, as their stage pages answer the same
  // search.
  // The English edition switches each of the ten on as a published article
  // cites it (the term-page rule); until then the entry is written and kept with
  // `page: false` and a comment saying so.
  const FIRST_WAVE = [
    'broken-size-set',
    'cannibalisation',
    'minimum-order-quantity',
    'option',
    'rate-of-sale',
    'safety-stock',
    'sell-through-rate',
    'size-ratio',
    'slow-moving-stock',
    'stock-keeping-unit',
  ]

  // Second wave: two searched terms the site had no entry for, written in the
  // Turkish edition first and ported (inventory turnover, open to buy).
  const SECOND_WAVE = ['inventory-turnover', 'open-to-buy']
  // Third wave: short entries of this edition raised to a page, ranked by the
  // US and UK search volume of their question (docs/SEO.md). A new page joins
  // one of these lists on purpose.
  const THIRD_WAVE = ['lead-time', 'cross-dock', 'lifetime-value', 'linehaul', 'customer-churn']
  // The Turkish edition's third wave: five pages there. Three were pages here
  // already (lead time, customer churn, lifetime value) and were brought level
  // with the Turkish pages; these two were short entries and became pages.
  const TURKISH_THIRD_WAVE = ['like-for-like-growth', 'part-load']
  // The rest of the Turkish third wave: five more pages there. Cross-dock was a
  // page here already and was brought level; ABC analysis is a new entry; the
  // other three were short entries and became pages.
  const TURKISH_THIRD_WAVE_REST = ['abc-analysis', 'cover', 'price-elasticity', 'control-group']
  // Gross margin: a new entry and a page from the start, written in the Turkish
  // edition together with three Foundations articles and ported with them.
  const WITH_FOUNDATIONS = ['gross-margin']
  const LATER_WAVES = [
    ...SECOND_WAVE,
    ...THIRD_WAVE,
    ...TURKISH_THIRD_WAVE,
    ...TURKISH_THIRD_WAVE_REST,
    ...WITH_FOUNDATIONS,
  ]

  it('only the entries of the waves have their own page, and every wave after the first is complete', () => {
    const paged = pagedEntries().map((e) => e.id)
    for (const id of paged) expect([...FIRST_WAVE, ...LATER_WAVES]).toContain(id)
    for (const id of LATER_WAVES) expect(paged).toContain(id)
  })

  it('no page links to the anchor of an entry that has a page; the ten terms of the Turkish third wave carry their Lumoda figures', () => {
    const anchors: string[] = []
    const paged = pagedEntries().map((e) => e.id)
    for (const { path, html } of allPages()) {
      for (const id of paged) if (html.includes(`/glossary/#${id}"`)) anchors.push(`${path} → #${id}`)
    }
    expect(anchors).toEqual([])
    const page = (id: string) =>
      read(`glossary/${id}/index.html`)
        .replace(/<[^>]+>/g, ' ')
        .replace(/&#39;/g, "'")
        .replace(/\s+/g, ' ')
    // Each figure is the published article's (cases/*/tests/test_articles.py hold those against the report).
    expect(page('lead-time')).toContain('39,380 units of repeat orders went to the Far East. Of those, 43% were sold, and the orders lost TRY 7.6 million')
    expect(page('lead-time')).toContain('25% of the initial orders from the Far East arrived after the day the product was due in the stores')
    expect(page('like-for-like-growth')).toContain('The result was 2.9%')
    expect(page('like-for-like-growth')).toContain('The number that should have been written was 16.9%')
    expect(page('like-for-like-growth')).toContain('the result was 8.1%, and what should have been written was 11.7%')
    expect(page('part-load')).toContain('The annual bill falls to TRY 39.0 million. That gain depends on two conditions')
    expect(page('part-load')).toContain('is 3.82 times part load at the median delivery')
    expect(page('customer-churn')).toContain('adds up to TRY 53.8 million')
    expect(page('customer-churn')).toContain('it would have been TRY 60.6 million')
    expect(page('lifetime-value')).toContain('gave TRY 2,810 a head. What happened was TRY 1,375')
    expect(page('lifetime-value')).toContain('only 63% show in the record')
    // The rest of the wave. Each figure keeps the condition its article gives it.
    expect(page('abc-analysis')).toContain('13 are A, 20 are B and 34 are C')
    expect(page('abc-analysis')).toContain('came out at 0.035')
    expect(page('abc-analysis')).toContain('saved 28.6% of the hours spent picking and moving when orders were picked one by one')
    expect(page('abc-analysis')).toContain('With up to twenty orders picked on the same tour the saving stayed at 6.9%')
    expect(page('abc-analysis')).toContain('contribution by TRY 14.53 million over two seasons')
    expect(page('cross-dock')).toContain('The annual bill ends up TRY 5.4 million larger')
    expect(page('cross-dock')).toContain('it is still TRY 5.0 million larger')
    expect(page('cross-dock')).toContain('there 0.31 days sooner on average, and costs TRY 9.0 million a year more than the corrected network')
    expect(page('cross-dock')).toContain('TRY 5.2 million more with each city assigned to the cheapest')
    expect(page('cover')).toContain('sells 9.60 a week. Its cover is 10.7 weeks')
    expect(page('cover')).toContain('the gap between the three stayed under half a point')
    expect(page('cover')).toContain('on paper earned 2.3% more')
    expect(page('price-elasticity')).toContain('leaves TRY 15.26 million less contribution')
    expect(page('price-elasticity')).toContain('is 284,001 units instead of 145,028')
    expect(page('price-elasticity')).toContain('in one season, 127 of the 210 products instead of 208')
    for (const n of ['0.159', '1.207', '1.768', '1.891']) expect(page('price-elasticity')).toContain(n)
    expect(page('control-group')).toContain('19,794 of them came on their own and spent TRY 192 million')
    expect(page('control-group')).toContain('for nineteen draws out of twenty')
    expect(page('control-group')).toContain('about ten thousand people in each group, twenty thousand in all')
    // The short entry that stays names the page of the general method.
    expect(read('glossary/index.html')).toMatch(/id="sales-volume-grade"[\s\S]*?href="\/glossary\/abc-analysis\/"/)
    // Turkish-only disambiguations are not carried over.
    expect(page('part-load')).not.toMatch(/medicine|medical/i)
    expect(page('cross-dock')).not.toMatch(/parcel/i)
  })

  it('the gross margin page takes its Lumoda example from "What is a customer worth?" and works the two ratios out from it', () => {
    const text = (path: string) =>
      read(path)
        .replace(/<[^>]+>/g, ' ')
        .replace(/&#39;/g, "'")
        .replace(/\s+/g, ' ')
    const html = read('glossary/gross-margin/index.html')
    const page = text('glossary/gross-margin/index.html')
    const article = text('crm/lifetime-value/what-is-a-customer-worth/index.html')
    expect(html).toContain('<title>Markup vs margin: the difference, the formulas and a conversion table · retailanalyticslab.com</title>')
    expect(html).toContain('href="/crm/lifetime-value/what-is-a-customer-worth/"')
    // The five rows of the article's table, digit for digit.
    for (const figure of ['8,104', '−1,146', '6,958', '−2,844', '4,114']) {
      expect(page, figure).toContain(figure)
      expect(article, figure).toContain(figure)
    }
    // Margin on net sales, markup on cost; both recomputed here from the article's rows.
    const [net, cost, left] = [6958, 2844, 4114]
    expect(net - cost).toBe(left)
    expect(Math.round((left / net) * 100)).toBe(59)
    expect(Math.round((left / cost) * 100)).toBe(145)
    expect(page).toContain('The gross margin is 4,114 ÷ 6,958, which is about 59%')
    expect(page).toContain('The markup is 4,114 ÷ 2,844, which is about 145%')
    // The population is the article's: first-time customers of one year, followed for two.
    expect(page).toContain('the customers who came for the first time within one year were followed for two years')
    // The conversion table: margin = markup ÷ (1 + markup).
    for (const [markup, multiple, margin] of [
      ['25%', '1.25', '20%'], ['50%', '1.5', '33.3%'], ['100%', '2', '50%'], ['150%', '2.5', '60%'], ['300%', '4', '75%'],
    ]) {
      const m = Number(markup.slice(0, -1)) / 100
      expect(Number(multiple)).toBeCloseTo(1 + m, 10)
      expect((m / (1 + m)) * 100).toBeCloseTo(Number(margin.slice(0, -1)), 1)
      expect(html.replace(/\s+/g, ' '), markup).toMatch(
        new RegExp(`<td[^>]*>${markup}</td>\\s*<td[^>]*>${multiple.replace('.', '\\.')}</td>\\s*<td[^>]*>${margin.replace('.', '\\.')}</td>`),
      )
    }
    // What the Turkish page says on purpose: markdown against markup, intake against achieved
    // margin, tax on both sides or neither, and that some series use another measure of profit.
    expect(html).toContain('href="/glossary/#markdown"')
    expect(page).toContain('Intake margin and achieved margin.')
    // An American buyer's initial and maintained markup are worked out on the selling price.
    expect(page).toContain('Both are worked out on the selling price, so in this page')
    expect(page).toMatch(/VAT/)
    expect(page).toMatch(/sales tax/)
    expect(page).toContain('Some series use another measure of profit')
    expect(page).toContain('looks at season contribution instead')
    // The entry is reached from the two series articles and from the inventory turnover page.
    for (const path of [
      'allocation/initial-allocation/how-success-is-measured/index.html',
      'markdown/markdown-calendar/how-the-decision-is-made/index.html',
      'glossary/inventory-turnover/index.html',
    ]) {
      expect(read(path), path).toContain('href="/glossary/gross-margin/"')
    }
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('a first-wave entry waiting for its article is written but switched off, and says so', () => {
    const paged = new Set(pagedEntries().map((e) => e.id))
    for (const id of FIRST_WAVE.filter((t) => !paged.has(t))) {
      const text = readFileSync(join(ROOT, 'src/content/glossary', `${id}.md`), 'utf-8')
      expect(text, id).toMatch(/^page: false$/m)
      expect(text, id).toMatch(/switched on when a published English article/)
    }
  })

  it('every term page carries the search title, the definition and the markup', () => {
    for (const { id, data } of pagedEntries()) {
      const html = read(`glossary/${id}/index.html`)
      const searchTitle = escapeHtml(String(data.searchTitle))
      expect(html, id).toContain(`<title>${searchTitle} · retailanalyticslab.com</title>`)
      expect(html, id).toContain(`<h1>${searchTitle}</h1>`)
      expect(html, id).toContain(`<link rel="canonical" href="${SITE}/glossary/${id}/">`)
      expect(html, id).toContain('"@type":"DefinedTerm"')
      expect(html, id).toContain('href="/glossary/"')
      expect(html, id).toContain('id="on-this-site"')
      expect(html, id).not.toContain('noindex')
    }
  })

  it('every term page lists the published articles that use it', () => {
    for (const { id } of pagedEntries()) {
      const html = read(`glossary/${id}/index.html`)
      const section = html.slice(html.indexOf('id="on-this-site"'))
      expect(section.match(/<li><a href="\/[a-z-]+\/[a-z0-9/-]+\/">/g)?.length ?? 0, id).toBeGreaterThan(0)
    }
  })

  it('the glossary page leaves a paged entry at its short definition and links to its page', () => {
    const html = read('glossary/index.html')
    for (const { id } of pagedEntries()) {
      const start = html.indexOf(`id="${id}"`)
      expect(start, id).toBeGreaterThan(-1)
      const section = html.slice(start, html.indexOf('</section>', start))
      expect(section, id).toContain(`href="/glossary/${id}/"`)
      expect(section, id).toContain('class="detail"')
    }
  })

  it('no page links to a paged entry by anchor, and every glossary link resolves', () => {
    const paged = new Set(pagedEntries().map((e) => e.id))
    const glossary = read('glossary/index.html')
    for (const { path, html } of allPages()) {
      for (const [, entry] of html.matchAll(/href="\/glossary\/#([^"]+)"/g)) {
        expect(paged.has(entry), `${path} → #${entry}`).toBe(false)
        expect(glossary, `${path} → #${entry}`).toContain(`id="${entry}"`)
      }
      for (const [, entry] of html.matchAll(/href="\/glossary\/([a-z0-9-]+)\/"/g)) {
        expect(existsSync(DIST + `glossary/${entry}/index.html`), `${path} → ${entry}`).toBe(true)
      }
    }
  })

  it('a term link in an article goes to the term page when the term has one', () => {
    const paged = new Set(pagedEntries().map((e) => e.id))
    let checked = 0
    for (const source of articleSources()) {
      const html = read(`${source.slice(0, -'.mdx'.length)}/index.html`)
      for (const [, href] of html.matchAll(/<span class="term">\s*<a href="([^"]+)"/g)) {
        const id = href.match(/^\/glossary\/(?:#)?([a-z0-9-]+)\/?$/)?.[1]
        expect(id, href).toBeDefined()
        expect(href, href).toBe(paged.has(id!) ? `/glossary/${id}/` : `/glossary/#${id}`)
        checked++
      }
    }
    expect(checked).toBeGreaterThan(0)
    // As on the Turkish site: the product hierarchy article links option and SKU
    // to their pages.
    const html = read(`foundations/${PRODUCT_HIERARCHY}/index.html`)
    expect(html).toContain('href="/glossary/option/"')
    expect(html).toContain('href="/glossary/stock-keeping-unit/"')
  })

  it('term pages are in the sitemap', () => {
    const sitemap = read('sitemap-0.xml')
    for (const { id } of pagedEntries()) {
      expect(sitemap, id).toContain(`<loc>${SITE}/glossary/${id}/</loc>`)
    }
  })

  it('no two pages carry the same <title>', () => {
    // On the Turkish site thirteen articles were all called "Başarı Nasıl
    // Ölçülür" and printed the same <title>; Search Console left most of them
    // at "Crawled – currently not indexed" (2026-12-29). Here every series
    // words that title for itself ("How a ranking's success is measured"), so
    // the titles already differ; this test keeps it so.
    const pages = new Map<string, string[]>()
    for (const { path, html } of allPages()) {
      const title = html.match(/<title>([^<]*)<\/title>/)![1]
      pages.set(title, [...(pages.get(title) ?? []), path])
    }
    expect([...pages].filter(([, paths]) => paths.length > 1)).toEqual([])
  })

  it('no two pages carry the same description', () => {
    const pages = new Map<string, string[]>()
    for (const { path, html } of allPages()) {
      const description = html.match(/<meta name="description" content="([^"]*)"/)?.[1]
      expect(description, path).toBeTruthy()
      pages.set(description!, [...(pages.get(description!) ?? []), path])
    }
    expect([...pages].filter(([, paths]) => paths.length > 1)).toEqual([])
  })

  it('the home page and the glossary link straight to every term page', () => {
    // The term pages are the pages closest to what people search for; the home
    // page takes most of the links from outside. One click should join them.
    const home = read('index.html')
    const glossary = read('glossary/index.html')
    const start = glossary.indexOf('class="term-pages"')
    expect(start).toBeGreaterThan(-1)
    const index = glossary.slice(start, glossary.indexOf('</nav>', start))
    const shelfStart = home.indexOf('class="term-shelf')
    const shelf = home.slice(shelfStart, home.indexOf('</section>', shelfStart))
    const paged = pagedEntries()
    expect(paged.length).toBeGreaterThanOrEqual(12)
    for (const { id, data } of paged) {
      expect(shelf, id).toContain(`<a href="/glossary/${id}/">${escapeHtml(String(data.searchTitle))}</a>`)
      expect(index, id).toContain(`<a href="/glossary/${id}/">${escapeHtml(String(data.term))}</a>`)
    }
    // Only paged entries are on the shelf and in the index.
    expect(shelf.match(/<li>/g)?.length).toBe(paged.length)
    expect(index.match(/<li>/g)?.length).toBe(paged.length)
  })

  it("every demo page prints its own series' description, not a shared template", () => {
    // Twenty demo pages printed "… demo: change the parameters and see how the
    // recommendation changes."; only the series' name differed.
    const withDemo = seriesList().filter((s) => s.demo)
    expect(withDemo.length).toBeGreaterThanOrEqual(20)
    const root = fileURLToPath(new URL('../src/content/series/', import.meta.url))
    for (const { area, series } of withDemo) {
      const id = `${area}/${series}`
      const { data } = matter(readFileSync(join(root, area, `${series}.md`), 'utf-8'))
      const description = String(data.demoDescription ?? '').replace(/\s+/g, ' ').trim()
      expect(description.length, id).toBeGreaterThan(80)
      expect(description, id).toMatch(/\? .*; see /)
      const html = read(`${id}/demo/index.html`)
      // an attribute value keeps its apostrophes; only & and " are escaped there
      const attribute = description.replace(/&/g, '&amp;').replace(/"/g, '&quot;')
      expect(html, id).toContain(`<meta name="description" content="${attribute}">`)
      expect(html, id).not.toContain('change the parameters')
    }
  })

  it('a stage page with a search title carries it in <title>; its H1 stays the name on the map', () => {
    // On the Turkish site: RPT, replenishment, markdown, collection, warehousing, CRM and sourcing. The rule
    // is generic: any area whose frontmatter has `searchTitle`.
    const withSearchTitle = areaEntries().filter((a) => typeof a.data.searchTitle === 'string')
    expect(withSearchTitle.map((a) => a.id).sort()).toEqual([
      'allocation', 'assortment', 'collection', 'crm', 'markdown', 'range-plan', 'replenishment', 'rpt', 'sourcing',
      'store-clustering', 'transfer', 'warehousing',
    ])
    for (const { id, data } of withSearchTitle) {
      const html = read(`${id}/index.html`)
      expect(html, id).toContain(`<title>${escapeHtml(String(data.searchTitle))} · retailanalyticslab.com</title>`)
      expect(html, id).toContain(`<h1>${escapeHtml(findStage(id)!.stage.name)}</h1>`)
    }
  })
})

describe('glossary', () => {
  it('the glossary page prints every entry with an anchor', () => {
    const html = read('glossary/index.html')
    for (const { id, data } of glossaryEntries()) {
      expect(html, id).toContain(`id="${id}"`)
      expect(html, id).toContain(escapeHtml(String(data.term)))
    }
    expect(html).toContain('Sell-through rate')
  })

  it('the broken-size terms are in the glossary, and broken size set carries both definitions', () => {
    const html = read('glossary/index.html')
    for (const entry of ['slow-moving-stock', 'consolidation-transfer', 'size-ratio', 'season-to-date']) {
      expect(html, entry).toContain(`id="${entry}"`)
    }
    // The body of broken size set lives on its own page (glossary term pages).
    const page = read('glossary/broken-size-set/index.html')
    expect(page).toContain('net broken-size rate')
    expect(page).toContain('gross broken-size rate')
  })

  it('the warehouse terms are in the glossary: slot and slotting, without pages of their own', () => {
    const html = read('glossary/index.html')
    for (const term of ['slot', 'slotting']) {
      expect(html, term).toContain(`id="${term}"`)
      expect(existsSync(DIST + `glossary/${term}/index.html`), term).toBe(false)
    }
  })

  it('the glossary is marked as a DefinedTermSet', () => {
    expect(read('glossary/index.html')).toContain('DefinedTermSet')
  })

  it('glossary cross-references run both ways: life cycle curve ↔ substitution and censored demand', () => {
    const glossary = read('glossary/index.html')
    const entry = (id: string) => {
      const start = glossary.indexOf(`id="${id}"`)
      expect(start, id).toBeGreaterThan(-1)
      const end = glossary.indexOf('</section>', start)
      return glossary.slice(start, end).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
    }
    const curve = entry('life-cycle-curve')
    expect(curve).toContain('see substitution')
    expect(curve).toContain('see censored demand')
    expect(entry('substitution')).toContain('see product life cycle curve')
    expect(entry('censored-demand')).toContain('see product life cycle curve')
  })

  it("a term's definition sits in the HTML, with no script", () => {
    // AI crawlers do not run JS; the definition must be in the DOM.
    const pages = articleSources().map((s) => read(`${s.slice(0, -'.mdx'.length)}/index.html`))
    const withTerm = pages.filter((html) => html.includes('class="term"'))
    expect(withTerm.length).toBeGreaterThan(0)
    for (const html of withTerm) {
      expect(html).toMatch(/<span class="definition" role="note">[^<]+<\/span>/)
      expect(html).not.toMatch(SCRIPT_PATTERN)
    }
  })
})

describe('cast', () => {
  it('the cast page introduces the characters', () => {
    const html = read('cast/index.html')
    expect(html).toContain('Ali')
    expect(html).toContain('Veli')
    expect(html).toContain('Pelin')
    expect(html).toContain('Allocator')
    expect(html).toContain('Planner')
  })
})

describe('article page', () => {
  it('a standalone article is built, with badge and breadcrumbs', () => {
    const source = articleSources().find((s) => s.split('/').length === 2)
    expect(source).toBeDefined()
    const html = read(`${source!.slice(0, -'.mdx'.length)}/index.html`)
    expect(html).toContain(`class="badge badge-${articleData(source!).type}"`)
    expect(html).toContain('BreadcrumbList')
    expect(html).toContain(`href="/${source!.split('/')[0]}/"`)
  })

  it('an explainer is marked Article', () => {
    expect(read(firstArticleOfType('explainer'))).toContain('"@type":"Article"')
  })

  it('a standalone article in Foundations has no series navigation and a two-step breadcrumb trail', () => {
    const source = articleSources().find((s) => s.split('/').length === 2)
    expect(source).toBeDefined()
    const html = read(`${source!.slice(0, -'.mdx'.length)}/index.html`)
    expect(html).not.toContain('series-nav')
    expect(html).not.toContain('rel="prev"')
    expect(html).not.toContain('rel="next"')
    expect(html).toContain('href="/foundations/"')
    expect(html).toContain('"position":2')
    expect(html).not.toContain('"position":3')
  })

  it('every glossary link in an article resolves to an anchor in the glossary', () => {
    const glossary = read('glossary/index.html')
    for (const source of articleSources()) {
      const html = read(`${source.slice(0, -'.mdx'.length)}/index.html`)
      for (const [, entry] of html.matchAll(/href="\/glossary\/#([^"]+)"/g)) {
        expect(glossary, `${source} → ${entry}`).toContain(`id="${entry}"`)
      }
    }
  })
})

describe('"What is retail analytics?" article', () => {
  // Ported from the Turkish site's checks on its first article.
  const PATH = `foundations/${WHAT_IS}/index.html`

  it('carries the search query in its title and its address', () => {
    const html = read(PATH)
    expect(html).toContain('<title>What is retail analytics? · retailanalyticslab.com</title>')
    expect(html).toMatch(/<h1>What is retail analytics\?<\/h1>/)
    expect(html).toContain('"@type":"Article"')
  })

  it('opens with the definition right under the title', () => {
    // The summary is printed under the title; it is the paragraph Google quotes.
    expect(read(PATH)).toMatch(/<p class="summary">Retail analytics is the work of /)
  })

  it('is in the sitemap', () => {
    expect(read('sitemap-0.xml')).toContain(`<loc>${SITE}/foundations/${WHAT_IS}/</loc>`)
  })

  it('comes before the product hierarchy on the Foundations shelf', () => {
    const html = read('foundations/index.html')
    const whatIs = html.indexOf(`href="/foundations/${WHAT_IS}/"`)
    expect(whatIs).toBeGreaterThan(-1)
    expect(whatIs).toBeLessThan(html.indexOf(`href="/foundations/${PRODUCT_HIERARCHY}/"`))
  })

  it('links to the four series it names, and counts the series in words that hold', () => {
    // The article used to say four series were written and being ported; all of
    // them are published here now. "More than twenty" has to stay true.
    const html = read(PATH)
    expect(html.replace(/\s+/g, ' ')).toContain('I have written more than twenty of these decisions up end to end, a series for each')
    expect(html).not.toMatch(/being written in English/)
    expect(seriesList().length).toBeGreaterThan(20)
    for (const series of [
      '/transfer/block-transfer/',
      '/replenishment/warehouse-to-store/',
      '/rpt/repeat-order/',
      '/business-intelligence/lost-sales/',
    ]) {
      expect(html, series).toContain(`href="${series}"`)
    }
  })
})

// The three Foundations articles written for search (the Turkish edition's SEO
// plan C): they bring in readers from outside the trade and tie the cast and
// the term pages together in one place. The first is a short English article,
// not a port: the Turkish one answers a question about a Turkish word.
describe('Foundations: what is retail, merchandiser, retail math', () => {
  const ARTICLES: [string, string][] = [
    ['what-is-retail', 'What is retail? Retail vs wholesale, and how a retailer makes money'],
    ['what-does-a-merchandiser-do', 'What does a merchandiser do? Buyer, merchandise planner and allocator'],
    ['retail-math', 'Retail math formulas: the retail KPIs and how to calculate them'],
  ]
  // Visible text with straight quotes: the build sets typographic ones.
  const text = (slug: string) =>
    read(`foundations/${slug}/index.html`)
      .replace(/<[^>]+>/g, ' ')
      .replace(/&#39;|[\u2018\u2019]/g, "'")
      .replace(/&quot;|[\u201C\u201D]/g, '"')
      .replace(/\s+/g, ' ')

  it('all three are built, carry the query in the title and are in the sitemap', () => {
    const sitemap = read('sitemap-0.xml')
    for (const [slug, title] of ARTICLES) {
      const html = read(`foundations/${slug}/index.html`)
      expect(html, slug).toContain(`<title>${title} · retailanalyticslab.com</title>`)
      expect(html, slug).toContain(`<h1>${title}</h1>`)
      expect(html, slug).toContain('"@type":"Article"')
      expect(sitemap, slug).toContain(`<loc>${SITE}/foundations/${slug}/</loc>`)
    }
    // The searched forms: "what does a merchandiser do", "merchandise planner",
    // "retail math", "retail math formulas", "retail kpis" (any case).
    expect(ARTICLES[1][1].toLowerCase()).toContain('what does a merchandiser do')
    expect(ARTICLES[1][1].toLowerCase()).toContain('merchandise planner')
    expect(ARTICLES[2][1].toLowerCase()).toContain('retail math formulas')
    expect(ARTICLES[2][1].toLowerCase()).toContain('retail kpis')
  })

  it('the summary opens with the definition', () => {
    expect(read('foundations/what-is-retail/index.html')).toMatch(/<p class="summary">Retail is /)
    expect(read('foundations/what-does-a-merchandiser-do/index.html')).toMatch(/<p class="summary">A merchandiser is /)
    expect(read('foundations/retail-math/index.html')).toMatch(/<p class="summary">Retail math is /)
  })

  it('shelf order: what is retail, what is retail analytics, product hierarchy, merchandiser, retail math', () => {
    const order = ['what-is-retail', WHAT_IS, PRODUCT_HIERARCHY, 'what-does-a-merchandiser-do', 'retail-math']
    for (const path of ['foundations/index.html', 'index.html']) {
      const html = read(path)
      // On the home page the shelf is one section; "What is retail analytics?" is also linked above it.
      const from = path === 'index.html' ? html.indexOf('class="foundations-shelf') : html.indexOf('<main')
      expect(from, path).toBeGreaterThan(-1)
      const places = order.map((slug) => html.indexOf(`href="/foundations/${slug}/"`, from))
      expect(places.every((p) => p > -1), path).toBe(true)
      expect([...places].sort((a, b) => a - b), path).toEqual(places)
    }
    // The product hierarchy no longer says "the next article": the next one on the shelf is not the story it means.
    const hierarchy = read(`foundations/${PRODUCT_HIERARCHY}/index.html`)
    expect(hierarchy).not.toMatch(/In the next article/)
    expect(hierarchy).toContain('href="/transfer/block-transfer/the-stores-problem/"')
  })

  it('the retail math article links every measure that has a page to that page, with the page\'s formula', () => {
    const html = read('foundations/retail-math/index.html')
    const article = text('retail-math')
    const paged = new Set(pagedEntries().map((e) => e.id))
    const linked = [
      'sell-through-rate', 'rate-of-sale', 'cover', 'inventory-turnover', 'broken-size-set', 'slow-moving-stock',
      'safety-stock', 'gross-margin', 'price-elasticity', 'open-to-buy', 'lead-time', 'minimum-order-quantity',
      'like-for-like-growth', 'customer-churn', 'lifetime-value',
    ]
    for (const id of linked) {
      expect(paged.has(id), id).toBe(true)
      expect(html, id).toContain(`href="/glossary/${id}/"`)
    }
    // Terms without a page go to their short entry.
    for (const id of ['season-to-date', 'markdown', 'lost-sales', 'censored-demand']) {
      expect(paged.has(id), id).toBe(false)
      expect(html, id).toContain(`href="/glossary/#${id}"`)
    }
    // Each formula is the one printed on the term's own page, word for word
    // after the equals sign.
    const term = (id: string) =>
      read(`glossary/${id}/index.html`)
        .replace(/<[^>]+>/g, ' ')
        .replace(/\s+/g, ' ')
    const FORMULAS: [string, string][] = [
      ['sell-through-rate', '= units sold ÷ units received'],
      ['rate-of-sale', '= units sold in the period ÷ days the product was on the shelf'],
      ['cover', '= stock on hand ÷ weekly sales'],
      ['inventory-turnover', '= cost of goods sold ÷ average inventory'],
      ['gross-margin', '= gross profit ÷ selling price'],
      ['price-elasticity', '= percentage change in demand ÷ percentage change in price'],
      ['open-to-buy', '= planned sales + planned markdowns + planned closing stock − opening stock − stock on order'],
      ['lead-time', '= the day the goods enter the warehouse − the day the order was placed'],
      ['like-for-like-growth', "= (this period's sales of the same stores ÷ last period's sales of the same stores) − 1"],
      ['customer-churn', '= customers who left during the period ÷ customers at the start of the period'],
      ['lifetime-value', '= annual contribution per customer ÷ annual churn rate'],
    ]
    for (const [id, formula] of FORMULAS) {
      expect(article, id).toContain(formula)
      expect(term(id).replace(/&#39;|[\u2018\u2019]/g, "'"), id).toContain(formula)
    }
    // The broken-size rate is stated in words on its page.
    expect(article).toContain('= number of broken sizes ÷ number of sizes')
    expect(term('broken-size-set')).toContain('the number of broken sizes divided by the number of sizes')
    // The example stays the Turkish one: 100 units, 40 sold in four weeks.
    expect(article).toContain('a store receives 100 units of a jumper and sells 40 of them in four weeks. The STR is 40%')
    expect(article).toContain('the ROS is 10 units a week')
    expect(article).toContain('has 60 jumpers left; its cover is 6 weeks')
    // Read from a record, estimated from it, or not recorded at all.
    expect(article).toContain('Most of the measures above are read straight from a record')
    expect(article).toContain('A few are estimated from the record. One measures something no record is kept of.')
  })

  it('the three link to each other and to "What is retail analytics?"', () => {
    const retail = read('foundations/what-is-retail/index.html')
    expect(retail).toContain(`href="/foundations/${WHAT_IS}/"`)
    expect(retail).toContain('href="/foundations/what-does-a-merchandiser-do/"')
    const merchandiser = read('foundations/what-does-a-merchandiser-do/index.html')
    expect(merchandiser).toContain('href="/foundations/retail-math/"')
    expect(merchandiser).toContain(`href="/foundations/${WHAT_IS}/"`)
    expect(read('foundations/retail-math/index.html')).toContain('href="/foundations/what-does-a-merchandiser-do/"')
  })

  it('the merchandiser article separates the American and the British use, and keeps the cast as it is', () => {
    const article = text('what-does-a-merchandiser-do')
    expect(article).toContain('In an American job advert this is what the word most often means')
    expect(article).toContain('In a British fashion retailer "merchandiser" is the title of one job on that team')
    // The split into three jobs is said of most places, as in the Turkish, not of all.
    expect(article).toContain('the work is split in most places into three: buyer, planner and allocator')
    // The Turkish senses of the word are not carried over.
    expect(article).not.toMatch(/textile|garment|customer representative|account manager/i)
    // The region split holds in season only; the repeat order is a joint decision; the scene has no number.
    expect(article).toContain("In season the Istanbul stores are Ali's and the Anatolian stores are Veli's")
    expect(article).toContain('Whether the stock is ordered again is a decision Banu and Pelin make together')
    const start = article.indexOf('One Monday morning')
    const scene = article.slice(start, article.indexOf('Where does analytics come in?'))
    expect(start).toBeGreaterThan(-1)
    expect(scene.length).toBeGreaterThan(500)
    expect(scene).not.toMatch(/\d/)
    const html = read('foundations/what-does-a-merchandiser-do/index.html')
    for (const series of [
      '/sourcing/supplier-performance/', '/collection/sku-rationalisation/', '/rpt/repeat-order/',
      '/assortment/demand-forecast/', '/assortment/size-and-pack/', '/markdown/markdown-calendar/',
      '/allocation/initial-allocation/', '/replenishment/warehouse-to-store/', '/transfer/block-transfer/',
    ]) {
      expect(html, series).toContain(`href="${series}"`)
    }
  })

  it('"What is retail?" gives the dataset page\'s Lumoda and works gross profit out after tax', () => {
    const article = text('what-is-retail')
    expect(article).toContain('84 stores, an online channel, 18 suppliers, a single warehouse and, over all its seasons, 8,506 separate SKUs')
    const dataset = read('dataset/index.html').replace(/<[^>]+>/g, ' ')
    for (const figure of ['84 stores', '8,506', '18 suppliers']) expect(dataset, figure).toContain(figure)
    expect(article).toContain("Once the tax is taken out of the retail price, the difference between the two is the retailer's gross profit")
    // The ticket carries the tax in Britain and Europe, not in the United States; the margin page says the same.
    expect(article).toContain('with VAT in it; in the United States sales tax is added at the till')
    expect(read('foundations/what-is-retail/index.html')).toContain('href="/glossary/gross-margin/"')
    // What belongs to the Turkish word only is not carried over.
    expect(article).not.toMatch(/Persian|electricity|petrol station/i)
  })

  it('none of them carries a date, a year or a season code', () => {
    for (const [slug] of ARTICLES) {
      const source = readFileSync(join(ARTICLE_ROOT, 'foundations', `${slug}.mdx`), 'utf-8')
      expect(source.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g), slug).toBeNull()
    }
  })
})

describe('article page in a series', () => {
  it('an article in a series is built, with badge and breadcrumbs', () => {
    const { area, series, order } = sampleSeries(1)
    const html = read(`${area}/${series}/${order[0]}/index.html`)
    expect(html).toContain('class="badge badge-')
    expect(html).toContain('BreadcrumbList')
    expect(html).toContain(`href="/${area}/${series}/"`)
  })

  it('technical and results articles are marked TechArticle, a story Article', () => {
    // The explainer half of this check runs above (article page).
    expect(read(firstArticleOfType('technical'))).toContain('"@type":"TechArticle"')
    expect(read(firstArticleOfType('results'))).toContain('"@type":"TechArticle"')
    expect(read(firstArticleOfType('story'))).toContain('"@type":"Article"')
  })

  it('series navigation gives the previous and the next article', () => {
    const { area, series, order } = sampleSeries(3)
    const html = read(`${area}/${series}/${order[1]}/index.html`)
    expect(html).toContain(`href="/${area}/${series}/${order[0]}/"`)
    expect(html).toContain(`href="/${area}/${series}/${order[2]}/"`)
  })

  it('a story opens with the cast box, before the first h2', () => {
    const html = read(firstArticleOfType('story'))
    expect(html).toContain('cast-box')
    expect(html).toContain('Allocator')
    const heading = html.indexOf('<h2', html.indexOf('<article'))
    if (heading > -1) expect(html.indexOf('cast-box')).toBeLessThan(heading)
  })

})

describe('maths', () => {
  it('KaTeX is compiled at build time, inline and display', () => {
    const pages = articleSources().map((s) => read(`${s.slice(0, -'.mdx'.length)}/index.html`))
    const maths = pages.find((html) => html.includes('katex-display'))
    expect(maths).toBeDefined()
    expect(maths).toContain('class="katex"')
    // The MathML body sits inside the HTML; no browser JS is needed.
    expect(maths).toContain('katex-mathml')
  })
})

describe('series pages', () => {
  it('the overview says the shortcut plainly once the series has articles', () => {
    for (const { area, series } of seriesList()) {
      const html = read(`${area}/${series}/index.html`)
      if (seriesOrder(area, series).length === 0) {
        // No reading order to promise yet: the cover says so and points at the
        // Turkish edition instead.
        expect(html, `${area}/${series}`).toMatch(/are being written/)
        expect(html, `${area}/${series}`).not.toMatch(/the story and results articles/)
      } else {
        expect(html, `${area}/${series}`).toMatch(/the story and results articles/)
      }
    }
  })

  it('the overview is marked as a CreativeWorkSeries', () => {
    expect(read('transfer/block-transfer/index.html')).toContain('CreativeWorkSeries')
  })

  it('the overview lists every article of the series, in reading order, with type badge and summary', () => {
    for (const { area, series } of seriesList()) {
      const html = read(`${area}/${series}/index.html`)
      const start = html.indexOf('<ol class="series-article-list">')
      if (seriesOrder(area, series).length === 0) {
        expect(start, `${area}/${series}: an empty list is not rendered`).toBe(-1)
        continue
      }
      expect(start, `${area}/${series}`).toBeGreaterThan(-1)
      const list = html.slice(start, html.indexOf('</ol>', start))
      const items = [...list.matchAll(/<li>([\s\S]*?)<\/li>/g)].map(([, item]) => item)
      const order = seriesOrder(area, series)
      expect(items.length, `${area}/${series}`).toBe(order.length)
      items.forEach((item, i) => {
        expect(item).toContain(`href="/${area}/${series}/${order[i]}/"`)
        expect(item).toContain('class="badge')
        expect(item).toContain('<p class="summary">')
      })
    }
  })

  it('demo flag handover: a series with a scenario file must have demo: true, and the other way round', () => {
    // Tripwire: if a data file is added and the flag left false, the demo page
    // is silently never built; a flag set to true without a file breaks the
    // build in Demo.astro.
    for (const s of seriesList()) {
      const file = existsSync(join(ROOT, 'src/data/scenarios', `${s.series}.json`))
      expect(s.demo, `${s.url}: scenario file ${file ? 'present' : 'missing'}`).toBe(file)
    }
  })

  it('a series with a demo links to it below its article list', () => {
    const s = seriesList().find((x) => x.demo)!
    const html = read(`${s.area}/${s.series}/index.html`)
    const listEnd = html.indexOf('</ol>', html.indexOf('<ol class="series-article-list">'))
    const demoStart = html.indexOf('class="demo-link"')
    expect(listEnd).toBeGreaterThan(-1)
    expect(demoStart).toBeGreaterThan(listEnd)
    expect(html).toContain(`href="${s.url}demo/"`)
  })
})

describe('Life-cycle curve series', () => {
  // The Turkish site's checks for yasam-egrisi, beyond what every published
  // series gets elsewhere in this file.
  const ROOT_PATH = 'range-plan/life-cycle-curve/'
  const ARTICLES = [
    'pelins-cardigan',
    'how-the-decision-is-made',
    'reading-the-curve-from-sales',
    'why-we-misread-the-curve',
    'correcting-the-curve',
    'how-success-is-measured',
  ]

  it('the area and the series overview are built, and the area lists the series', () => {
    expect(read('range-plan/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(ROOT_PATH + 'index.html')).toContain('Life-Cycle Curve')
  })

  it('the range plan stage follows the content: the area exists, being active comes from a published article', () => {
    // The state is not written by hand: once an article goes live the stage
    // becomes active by itself, and this expectation follows it
    // (tests/helpers/contentState.ts).
    const stage = stages().find((s) => s.slug === 'range-plan')
    expect(stage?.hasArea).toBe(true)
    const published = publishedArticleCount('range-plan', 'life-cycle-curve') > 0
    expect(stage?.active).toBe(published)
    expect(read('pre-season/index.html').includes('href="/range-plan/"')).toBe(published)
    expect(read('range-plan/index.html').includes(NOINDEX)).toBe(!published)
  })

  it('no article source names a season code', () => {
    // Writing rule, every series: published text does not name a calendar
    // date, a year or a season code — the seasons measured are called by their
    // season name (the report prints `AW24 (winter)` so that the prose can use
    // the season word). On the Turkish site branch review C1 measured that the
    // rule was not visible when read per task. The gate enforces only the
    // season-code part; years and dates are not in it (each deserves its own
    // review). One `expect` names the file that slips.
    const codes = articleSources().flatMap((name) => {
      const text = readFileSync(join(ARTICLE_ROOT, name), 'utf-8')
      return [...text.matchAll(/\b(?:AW|SS)\d{2}\b/g)].map(([code]) => `${name}: ${code}`)
    })
    expect(codes).toEqual([])
  })

  it('the demo page is built, its cards are labelled and no raw key leaks', () => {
    // The cards (two WAPEs, phase 2 bias, tail mean, season contribution) get
    // their labels from LABELS in Demo.astro and their decimals from
    // demoFormat.ts; without a label the reader would see 'phase2_bias'.
    const data = readScenario('life-cycle-curve')
    const first = Object.keys(data.results)[0]
    const measures = Object.keys(data.results[first].summary)
    expect([...measures].sort()).toEqual(['contribution_mtry', 'phase2_bias', 'symmetric_wape', 'tail_mean', 'wape'])
    const html = read(ROOT_PATH + 'demo/index.html')
    for (const label of [
      'Curve error, WAPE',
      'Curve error, symmetric WAPE',
      'Bias in the markdown phase (forecast ÷ actual)',
      'Mean deviation in the tail',
      'Season contribution (TRY m)',
    ]) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    expect(html).toContain('winter season')
    expect(html).not.toContain('AW24')
    expect(read(ROOT_PATH + 'index.html')).toContain(`href="/${ROOT_PATH}demo/"`)
  })

  it('the life-cycle scenario keeps the contract; ratio cards print three decimals', () => {
    const data = readScenario('life-cycle-curve')
    const expected = data.parameters.reduce((product, p) => product * p.values.length, 1)
    expect(Object.keys(data.results).length).toBe(expected)
    const html = read(ROOT_PATH + 'demo/index.html')
    for (const [label, decimals] of [
      ['Curve error, WAPE', 3],
      ['Season contribution (TRY m)', 2],
    ] as [string, number][]) {
      const values = html
        .split(`<dt>${label}</dt><dd>`)
        .slice(1)
        .map((part) => part.slice(0, part.indexOf('</dd>')))
      expect(values.length, label).toBe(expected)
      // en-GB: thousands with commas, decimals with a point (the Turkish site
      // printed tr-TR, 1.234,567).
      for (const value of values) expect(value, label).toMatch(new RegExp(`^-?\\d{1,3}(,\\d{3})*\\.\\d{${decimals}}$`))
    }
  })

  it('every combination is ready, the dial is labelled and the cards print the report on path 0', () => {
    // The dial: curve method × season, 8 combinations (the Turkish yasam-egrisi
    // scenario, names through glossary/library.tsv: lc_scenario, lc_value,
    // measure). The report has no DEMO section; the cards are path 0 of its
    // ACCURACY block (kol × ölçüt, yol 0) and its MONEY block (`opt` katkısı,
    // yol 0): today's method in winter prints WAPE 0.260 | 0.195, phase 2 bias
    // 1.501, tail 1.111 and TRY 417.87m; the oracle in summer 0.000, 1.000 and
    // TRY 470.62m.
    const data = readScenario('life-cycle-curve')
    expect(Object.keys(data.results).length).toBe(8)
    const html = read(ROOT_PATH + 'demo/index.html')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const legend of ['Curve method', 'Season']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ["today's method", 'stratified link', 'regression cleaning', 'oracle: the true curve', 'summer season']) {
      expect(html, value).toContain(`<span>${escapeHtml(value)}</span>`)
    }
    const today = excerpt(html, 'class="demo-result" data-key="E1|winter"', '</dl>')
    for (const value of ['0.260', '0.195', '1.501', '1.111', '417.87']) {
      expect(today, value).toContain(`<dd>${value}</dd>`)
    }
    const oracle = excerpt(html, 'class="demo-result" data-key="E3|summer"', '</dl>')
    for (const value of ['0.000', '1.000', '470.62']) {
      expect(oracle, value).toContain(`<dd>${value}</dd>`)
    }
  })

  it('the overview lists its six articles in order', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all six').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
  })

  it('the story opens with the cast, the demo is in the last article, the bridge only at the end', () => {
    // As on the Turkish site: the story (pelinin-kazagi) carries the cast box,
    // the results article (basari-nasil-olculur) embeds the series demo and the
    // Lumtify bridge with the series' own paragraphs.
    expect(read(ROOT_PATH + 'pelins-cardigan/index.html')).toContain('cast-box')
    const last = read(ROOT_PATH + 'how-success-is-measured/index.html')
    expect(last).toContain('data-key="E1|winter"')
    expect(last.split('lumtify-bridge').length - 1, 'the bridge exactly once').toBe(1)
    const start = last.indexOf('lumtify-bridge')
    const bridge = last.slice(start, last.indexOf('</aside>', start))
    expect(bridge).toContain('the trend of the hidden truth can be')
    expect(bridge).toContain('It builds the life-cycle curve from your own sales records')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    for (const slug of ARTICLES.slice(0, -1)) {
      const html = read(`${ROOT_PATH}${slug}/index.html`)
      expect(html, slug).not.toContain('lumtify-bridge')
      expect(html, slug).not.toContain('demo-results')
    }
  })

  it('the articles link to the markdown calendar and repeat order series, and cite their terms', () => {
    const decision = read(ROOT_PATH + 'how-the-decision-is-made/index.html')
    expect(decision).toContain('href="/markdown/markdown-calendar/"')
    expect(decision).toContain('href="/rpt/repeat-order/"')
    const all = ARTICLES.map((slug) => read(`${ROOT_PATH}${slug}/index.html`)).join('')
    for (const term of [
      'life-cycle-curve',
      'markdown',
      'option',
      'repeat-order',
      'censored-demand',
      'stockout-day',
      'substitution',
      'cannibalisation',
      'dead-stock',
    ]) {
      // A term with its own page links there, the others to their glossary entry.
      const linked = all.includes(`href="/glossary/#${term}"`) || all.includes(`href="/glossary/${term}/"`)
      expect(linked, term).toBe(true)
    }
  })
})

describe('Size and Pack series', () => {
  // The Turkish site's checks for beden-koli, beyond what every published
  // series gets elsewhere in this file.
  const ROOT_PATH = 'assortment/size-and-pack/'
  const ARTICLES = [
    'sold-out-of-l-again',
    'how-the-decision-is-made',
    'reading-the-size-curve',
    'designing-the-pack',
    'testing-in-the-initial-allocation',
    'how-success-is-measured',
  ]

  it('the story opens with the cast box, before its first heading', () => {
    const html = read(ROOT_PATH + 'sold-out-of-l-again/index.html')
    expect(html).toContain('cast-box')
    expect(html.indexOf('cast-box')).toBeLessThan(html.indexOf('<h2'))
  })

  it('the overview lists its six articles in order and links to the demo', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all six').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
  })

  it('the first two articles cite size curve, pack and eaches', () => {
    // A term with its own page links there, the others to their glossary entry.
    const two = read(ROOT_PATH + 'sold-out-of-l-again/index.html') + read(ROOT_PATH + 'how-the-decision-is-made/index.html')
    for (const term of ['size-curve', 'pack', 'eaches']) {
      const linked = two.includes(`href="/glossary/#${term}"`) || two.includes(`href="/glossary/${term}/"`)
      expect(linked, term).toBe(true)
    }
  })

  it('the assortment stage links to the series on the pre-season map', () => {
    const html = read('pre-season/index.html')
    expect(html).toContain('href="/assortment/"')
    expect(html).toContain(`href="/${ROOT_PATH}"`)
  })

  it("the demo is in the last article only, and the bridge prints the series' own paragraphs once", () => {
    // As on the Turkish site: basari-nasil-olculur embeds the series demo and
    // the Lumtify bridge with the series' own opening and closing paragraphs;
    // the canonical sentence stays, the block-transfer defaults do not appear.
    const last = read(ROOT_PATH + 'how-success-is-measured/index.html')
    expect(last).toContain('data-key="2|7"')
    expect(last.split('lumtify-bridge').length - 1, 'the bridge exactly once').toBe(1)
    const start = last.indexOf('lumtify-bridge')
    const bridge = last.slice(start, last.indexOf('</aside>', start))
    expect(bridge).toContain('In a real chain the record of')
    expect(bridge).toContain('the supplier will accept is settled by')
    expect(bridge).toContain('there is no referee to say whether the pack was right')
    expect(bridge).toContain('business intelligence and optimisation')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    expect(bridge).toContain('the same stock as your current pack')
    expect(bridge).toContain('how many pack types are worth paying for, by measurement')
    expect(bridge).not.toContain("carrier's tariff")
    expect(bridge).not.toContain('break-even threshold')
    for (const slug of ARTICLES.slice(0, -1)) {
      const html = read(`${ROOT_PATH}${slug}/index.html`)
      expect(html, slug).not.toContain('lumtify-bridge')
      expect(html, slug).not.toContain('demo-results')
    }
  })

  it('the articles link to the series they build on, and cite their terms', () => {
    const all = ARTICLES.map((slug) => read(`${ROOT_PATH}${slug}/index.html`)).join('')
    for (const href of [
      '/allocation/initial-allocation/',
      '/foundations/product-hierarchy/',
      '/replenishment/warehouse-to-store/packs-or-eaches/',
      '/store-clustering/store-grouping/',
      '/store-clustering/store-grouping/grouping-with-machine-learning/',
    ]) {
      expect(all, href).toContain(`href="${href}"`)
    }
    for (const term of ['size-curve', 'pack', 'eaches', 'censored-demand', 'stockout-day', 'broken-size-set']) {
      const linked = all.includes(`href="/glossary/#${term}"`) || all.includes(`href="/glossary/${term}/"`)
      expect(linked, term).toBe(true)
    }
  })
})

describe('Markdown Calendar series', () => {
  // The Turkish site's checks for indirim-takvimi, beyond what every published
  // series gets elsewhere in this file.
  const ROOT_PATH = 'markdown/markdown-calendar/'
  const ARTICLES = [
    'two-navy-jumpsuits',
    'how-the-decision-is-made',
    'the-coverage-rule',
    'how-much-a-markdown-lifts-sales',
    'building-the-calendar',
    'how-success-is-measured',
  ]
  const linksTo = (html: string, term: string) =>
    html.includes(`href="/glossary/#${term}"`) || html.includes(`href="/glossary/${term}/"`)

  it('the story opens with the cast box, before its first heading', () => {
    const html = read(ROOT_PATH + 'two-navy-jumpsuits/index.html')
    expect(html).toContain('cast-box')
    expect(html.indexOf('cast-box')).toBeLessThan(html.indexOf('<h2'))
  })

  it('the overview lists its six articles in order and links to the demo', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all six').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
  })

  it("the glossary has the series' three terms, and the first two articles cite them", () => {
    // On the Turkish site: markdown, fiyat-esnekligi and olu-stok, the three
    // entries the series brought to the glossary.
    const glossary = read('glossary/index.html')
    const two = read(ROOT_PATH + 'two-navy-jumpsuits/index.html') + read(ROOT_PATH + 'how-the-decision-is-made/index.html')
    for (const term of ['markdown', 'price-elasticity', 'dead-stock']) {
      expect(glossary, term).toContain(`id="${term}"`)
      expect(linksTo(two, term), term).toBe(true)
    }
  })

  it('the markdown stage links to the series on the in-season map, and its page is indexed', () => {
    const map = read('in-season/index.html')
    expect(map).toContain('href="/markdown/"')
    expect(map).toContain(`href="/${ROOT_PATH}"`)
    const stage = read('markdown/index.html')
    expect(stage).toContain(`href="/${ROOT_PATH}"`)
    expect(stage).not.toContain(NOINDEX)
  })

  it('the dial is in the fifth article only, the bridge in the last, with the series\' own paragraphs', () => {
    // As on the Turkish site: takvimi-kurmak embeds the series demo, and
    // basari-nasil-olculur carries the Lumtify bridge with the series' own
    // opening and closing paragraphs; the canonical sentence stays, the
    // block-transfer defaults do not appear.
    expect(read(ROOT_PATH + 'building-the-calendar/index.html')).toContain('demo-results')
    const last = read(ROOT_PATH + 'how-success-is-measured/index.html')
    expect(last.split('lumtify-bridge').length - 1, 'the bridge exactly once').toBe(1)
    const start = last.indexOf('lumtify-bridge')
    const bridge = last.slice(start, last.indexOf('</aside>', start))
    expect(bridge).toContain('customers do not wait for the sale')
    expect(bridge).toContain('promotions and markdowns are tangled up on the same')
    expect(bridge).toContain('there is no referee to say whether a markdown calendar was good')
    expect(bridge).toContain('every Monday for hundreds of options')
    expect(bridge).toContain('business intelligence and optimisation')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    expect(bridge).toContain('your current markdown rule')
    expect(bridge).toContain('season contribution, by measurement rather than by intuition')
    expect(bridge).not.toContain("carrier's tariff")
    expect(bridge).not.toContain('break-even threshold')
    for (const slug of ARTICLES.filter((s) => s !== 'building-the-calendar')) {
      expect(read(`${ROOT_PATH}${slug}/index.html`), slug).not.toContain('demo-results')
    }
    for (const slug of ARTICLES.slice(0, -1)) {
      expect(read(`${ROOT_PATH}${slug}/index.html`), slug).not.toContain('lumtify-bridge')
    }
  })

  it('the articles link to the series they build on, and cite their terms', () => {
    const all = ARTICLES.map((slug) => read(`${ROOT_PATH}${slug}/index.html`)).join('')
    for (const href of [
      '/transfer/block-transfer/',
      '/rpt/repeat-order/',
      '/business-intelligence/lost-sales/',
      '/business-intelligence/lost-sales/three-methods-one-referee/',
      '/replenishment/warehouse-to-store/',
      `/${ROOT_PATH}building-the-calendar/`,
    ]) {
      expect(all, href).toContain(`href="${href}"`)
    }
    for (const term of [
      'markdown',
      'dead-stock',
      'price-elasticity',
      'sell-through-rate',
      'repeat-order',
      'substitution',
      'cover',
      'life-cycle-curve',
      'replenishment',
    ]) {
      expect(linksTo(all, term), term).toBe(true)
    }
  })

  it('the series that point to the markdown calendar reach a built overview', () => {
    // The life-cycle curve and broken-size transfer articles link here.
    expect(existsSync(DIST + ROOT_PATH + 'index.html')).toBe(true)
    expect(read('range-plan/life-cycle-curve/how-the-decision-is-made/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read('transfer/broken-size-transfer/how-the-decision-is-made/index.html')).toContain(`href="/${ROOT_PATH}"`)
  })
})

describe('Narrowing the Collection series', () => {
  // The Turkish site's checks for koleksiyon/sku-rasyonalizasyonu, beyond what
  // every published series gets elsewhere in this file. All six articles are
  // published; the bridge is in the last one only (EXPECTED_BRIDGE_PAGES).
  const ROOT_PATH = 'collection/sku-rationalisation/'
  const CONTENT = join(ROOT, 'src', 'content')
  const ARTICLES = [
    'which-one-do-we-cut',
    'cutting-the-tail',
    'where-does-the-demand-go',
    'carry-or-cut',
    'how-the-decision-is-made',
    'how-success-is-measured',
  ]

  it('the area and series pages are built, and the area page lists the series', () => {
    const area = read('collection/index.html')
    expect(area).toContain(`href="/${ROOT_PATH}"`)
    expect(area).toContain('Collection development')
    expect(area).not.toContain(NOINDEX)
    expect(read(ROOT_PATH + 'index.html')).toContain('Narrowing the Collection')
  })

  it("the series frontmatter is tied to the map's ids", () => {
    const series = seriesList().find((s) => s.area === 'collection' && s.series === 'sku-rationalisation')
    expect(series).toBeDefined()
    const data = matter(readFileSync(join(CONTENT, 'series', 'collection', 'sku-rationalisation.md'), 'utf-8')).data
    expect(data.title).toBe('Narrowing the Collection')
    expect(data.algorithms).toEqual(['sku-rationalisation'])
    expect(findAlgorithm('sku-rationalisation')?.stage.slug).toBe('collection')
  })

  it('the area and series text has no year, calendar date or season code', () => {
    for (const path of [join('area', 'collection.md'), join('series', 'collection', 'sku-rationalisation.md')]) {
      const text = readFileSync(join(CONTENT, path), 'utf-8')
      expect(text, path).not.toMatch(/(?:AW|SS)\d{2}/)
      expect(text, path).not.toMatch(/(?:19|20)\d{2}/)
    }
  })

  it('the overview lists its six articles in order and links to the demo', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all six').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
  })

  it('glossary links: substitution, cannibalisation, option and SKU point to the series', () => {
    // Entries with their own page (page: true) stand on the glossary index with
    // their short definition only; the body and its links are on
    // /glossary/<term>/.
    const glossary = read('glossary/index.html')
    const start = glossary.indexOf('id="substitution"')
    expect(start).toBeGreaterThan(-1)
    expect(glossary.slice(start, glossary.indexOf('</section>', start))).toContain(`href="/${ROOT_PATH}"`)
    for (const id of ['cannibalisation', 'option', 'stock-keeping-unit']) {
      expect(read(`glossary/${id}/index.html`), id).toContain(`href="/${ROOT_PATH}"`)
    }
  })

  it('the story opens with the cast box; the dial and the bridge are in the last article only', () => {
    const story = read(ROOT_PATH + 'which-one-do-we-cut/index.html')
    expect(story).toContain('cast-box')
    expect(story.indexOf('cast-box')).toBeLessThan(story.indexOf('<h2'))
    const last = read(ROOT_PATH + 'how-success-is-measured/index.html')
    expect(last).toContain('demo-results')
    expect(last).toContain('data-key="rule|summer"')
    expect(last.split('lumtify-bridge').length - 1, 'the bridge exactly once').toBe(1)
    for (const slug of ARTICLES.slice(0, -1)) {
      const html = read(`${ROOT_PATH}${slug}/index.html`)
      expect(html, slug).not.toContain('demo-results')
      expect(html, slug).not.toContain('lumtify-bridge')
    }
  })

  it("the bridge prints the series' own opening and closing paragraphs, and the canonical sentence", () => {
    const html = read(ROOT_PATH + 'how-success-is-measured/index.html')
    const start = html.indexOf('lumtify-bridge')
    const bridge = html.slice(start, html.indexOf('</aside>', start))
    expect(bridge).toContain('option leaves no record at all')
    expect(bridge).toContain('there is no referee to confirm the transfer')
    expect(bridge).toContain('business intelligence and optimisation')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    expect(bridge).toContain('carry-or-cut sum')
    expect(bridge).toContain('a figure in TRY per')
    expect(bridge).toContain('measurement rather than by intuition')
    expect(bridge).not.toContain("carrier's tariff")
    expect(bridge).not.toContain('break-even threshold')
  })

  it('the articles cite their terms, and the cast take no gendered pronoun', () => {
    const linksTo = (html: string, term: string) =>
      html.includes(`href="/glossary/#${term}"`) || html.includes(`href="/glossary/${term}/"`)
    const all = ARTICLES.map((slug) => read(`${ROOT_PATH}${slug}/index.html`)).join('')
    for (const term of ['option', 'stock-keeping-unit', 'substitution', 'repeat-order', 'lost-sales']) {
      expect(linksTo(all, term), term).toBe(true)
    }
    // Owner's decision, 2026-12-06: the cast take they/them; these articles
    // need no pronoun for Banu, Pelin or Pars.
    for (const slug of ARTICLES) {
      const text = readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
      expect(text.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
    }
  })
})

describe('the Warehouse Picking series', () => {
  const ROOT_PATH = 'warehousing/warehouse-picking/'
  const ARTICLES = [
    'denizs-morning',
    'how-long-a-tour-takes',
    'sequence-and-batching',
    'nearby-slots',
    'the-cutoff-time',
    'how-many-orders-to-wait-for',
  ]
  const demo = () => read(`${ROOT_PATH}demo/index.html`)
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'")

  /** The HTML of one demo result. */
  function result(html: string, key: string): string {
    const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
    expect(start, key).toBeGreaterThan(-1)
    const next = html.indexOf('<div class="demo-result"', start + 1)
    return html.slice(start, next > -1 ? next : html.indexOf('<p class="plan-note">', start))
  }

  it('the overview lists the six articles in order and links to the demo; the stage lists the series', () => {
    const overview = read(`${ROOT_PATH}index.html`)
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((place) => place > -1)).toBe(true)
    expect([...places].sort((a, b) => a - b)).toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(read('warehousing/index.html')).toContain(`href="/${ROOT_PATH}"`)
  })

  it('demo: the cards and texts of the three methods come from the scenario file; no script, no raw key', async () => {
    const { default: data } = await import('../src/data/scenarios/warehouse-picking.json')
    const html = demo()
    const [parameter] = data.parameters
    expect(Object.keys(data.results)).toEqual(parameter.values)
    expect(parameter.values.length).toBe(3)
    for (const label of Object.values(parameter.value_labels)) expect(html).toContain(`<span>${label}</span>`)
    const fixed = (x: number, n: number) => x.toLocaleString('en-GB', { minimumFractionDigits: n, maximumFractionDigits: n })
    for (const [key, { summary, plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      for (const [label, value] of [
        ['Tours', fixed(summary.tour_count, 0)],
        ['Orders picked', fixed(summary.orders_picked, 0)],
        ['Distance walked (m)', fixed(summary.metres_walked, 1)],
        ['Picking time (min)', fixed(summary.picking_minutes, 1)],
        ['Walking per order (m)', fixed(summary.metres_per_order, 1)],
        ['Time per order (min)', fixed(summary.minutes_per_order, 2)],
        ['Late orders', fixed(summary.late_orders, 0)],
      ]) {
        expect(part, `${key}: ${label}`).toContain(`<dt>${label}</dt><dd>${value}</dd>`)
      }
      expect((part.match(/<dt>/g) ?? []).length, key).toBe(7)
      expect(plain(part), key).toContain(plan.method)
      // Whether the condition held is written under the cards; Lumoda is the yardstick itself, so not there.
      if (key === 'one-by-one') {
        expect(plan.condition).toBeNull()
        expect(part).not.toContain('plan-condition')
      } else {
        expect(plain(part), key).toContain(plan.condition)
      }
    }
    const note = plain(html.slice(html.indexOf('<p class="plan-note">')))
    for (const sentence of data.notes) expect(note).toContain(sentence)
    // The saving is not put down to proximity.
    expect(note).toContain('comes not from proximity but from full carts and the cutoff schedule')
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html)).not.toMatch(/\bK[0-5]\b/)
  })

  it('warehouse plan: one SVG per result, 16 aisles, a line per tour, one example tour, all inside the drawing', async () => {
    const { default: data } = await import('../src/data/scenarios/warehouse-picking.json')
    const html = demo()
    const count = (part: string, pattern: RegExp) => (part.match(pattern) ?? []).length
    for (const [key, { summary, plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      expect(count(part, /<svg\b/g), key).toBe(1)
      expect(part, key).toMatch(/<svg[^>]*role="img"/)
      const title = part.match(/<svg[^>]*>\s*<title>([^<]+)<\/title>/)![1]
      expect(title, key).toContain(`${summary.tour_count} tours and ${summary.orders_picked} orders`)
      expect(plan.aisles.length, key).toBe(16)
      expect(count(part, /<polyline class="plan-tour"/g), key).toBe(summary.tour_count)
      expect(count(part, /<polyline class="plan-example"/g), key).toBe(1)
      expect(count(part, /class="plan-slot"/g), key).toBe(plan.tours.reduce((n, t) => n + t.slots.length, 0))
      const [, width, height] = part.match(/viewBox="0 0 (\d+) (\d+)"/)!.map(Number)
      for (const [, points] of part.matchAll(/points="([^"]+)"/g)) {
        for (const point of points.split(' ')) {
          const [x, y] = point.split(',').map(Number)
          expect(x >= 0 && x <= width && y >= 0 && y <= height, `${key}: ${point}`).toBe(true)
        }
      }
    }
  })

  it('the map and the warehouse plan are only on their own demo pages', () => {
    const drawn = allPages().filter(({ path, html }) => path.endsWith('/demo/index.html') && /<svg\b/.test(html))
    expect(drawn.map(({ path }) => path).sort()).toEqual([
      'warehousing/network-design/demo/index.html',
      'warehousing/returns-consolidation/demo/index.html',
      'warehousing/route-optimisation/demo/index.html',
      'warehousing/warehouse-picking/demo/index.html',
      'warehousing/warehouse-slotting/demo/index.html',
    ])
    expect(read('warehousing/warehouse-slotting/demo/index.html')).not.toContain('map-')
    expect(read('warehousing/route-optimisation/demo/index.html')).not.toContain('plan-')
    expect(demo()).not.toContain('map-')
  })

  it('says what was measured after the result was seen, and keeps the two after-shift measures apart', () => {
    const last = plain(read(`${ROOT_PATH}how-many-orders-to-wait-for/index.html`)).replace(/\s+/g, ' ')
    expect(last).toContain('This too we measured after we had seen the result of the two years')
    expect(last).toContain('84.8% of the saving comes from the full cart and the cutoff schedule')
    const cutoff = plain(read(`${ROOT_PATH}the-cutoff-time/index.html`)).replace(/\s+/g, ' ')
    expect(cutoff).toContain('We noticed this after we had seen the result of the two years')
    expect(cutoff).toContain('hours of the tours that start after the last shift has ended')
    expect(cutoff).toContain('Hours worked after the last shift')
  })
})

describe('the Warehouse Slotting series', () => {
  const ROOT_PATH = 'warehousing/warehouse-slotting/'
  const ARTICLES = [
    'the-t-shirt-on-the-top-shelf',
    'what-a-slot-costs',
    'best-sellers-to-the-door',
    'the-low-shelf',
    'is-it-worth-moving',
    'which-first',
  ]
  const demo = () => read(`${ROOT_PATH}demo/index.html`)
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'")
  const count = (part: string, pattern: RegExp) => (part.match(pattern) ?? []).length

  /** The HTML of one demo result. */
  function result(html: string, key: string): string {
    const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
    expect(start, key).toBeGreaterThan(-1)
    const next = html.indexOf('<div class="demo-result"', start + 1)
    return html.slice(start, next > -1 ? next : html.indexOf('<p class="plan-note">', start))
  }

  it('the overview lists the six articles in order and links to the demo; the stage lists the series', () => {
    const overview = read(`${ROOT_PATH}index.html`)
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((place) => place > -1)).toBe(true)
    expect([...places].sort((a, b) => a - b)).toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(read('warehousing/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
  })

  it('the series page opens with a question, names Deniz and Pars, and gives away no result', () => {
    const { content, data } = matter(readFileSync(join(__dirname, '../src/content/series/warehousing/warehouse-slotting.md'), 'utf-8'))
    expect(content.trim()).toMatch(/^[^.]+\?/)
    expect(content).toContain('Deniz')
    expect(content).toContain('Pars')
    expect(content + data.summary).not.toMatch(/\d/)
  })

  it('demo: two methods by three slottings, cards and sentences from the scenario file; no script, no arm code', async () => {
    const { default: data } = await import('../src/data/scenarios/warehouse-slotting.json')
    const html = demo()
    const [method, slotting] = data.parameters
    expect([method.values.length, slotting.values.length]).toEqual([2, 3])
    expect(Object.keys(data.results)).toEqual(method.values.flatMap((m) => slotting.values.map((s) => `${m}|${s}`)))
    for (const p of data.parameters) {
      for (const label of Object.values(p.value_labels)) expect(html).toContain(`<span>${label}</span>`)
    }
    const fixed = (x: number, n: number) => x.toLocaleString('en-GB', { minimumFractionDigits: n, maximumFractionDigits: n })
    for (const [key, { summary, plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      const cards = [
        ['Tours', fixed(summary.tour_count, 0)],
        ['Orders picked', fixed(summary.orders_picked, 0)],
        ['Distance walked (m)', fixed(summary.metres_walked, 1)],
        ['Picking time (min)', fixed(summary.picking_minutes, 1)],
        ['Time per order (min)', fixed(summary.minutes_per_order, 2)],
        ['Late orders', fixed(summary.late_orders, 0)],
      ]
      for (const [label, value] of cards) expect(part, `${key}: ${label}`).toContain(`<dt>${label}</dt><dd>${value}</dd>`)
      expect(count(part, /<dt>/g), key).toBe(cards.length)
      expect(plain(part), key).toContain(plan.method)
      // Whether the condition held is written under the cards; Lumoda is the yardstick itself, so not there.
      if (key.endsWith('|lumoda')) expect(part).not.toContain('plan-condition')
      else expect(plain(part), key).toContain(plan.condition)
    }
    expect(count(html, /<p class="plan-note">/g)).toBe(data.notes.length + 1)
    const note = plain(html.slice(html.indexOf('<p class="plan-note">')))
    for (const paragraph of data.notes) expect(note).toContain(paragraph)
    // The difference of one hour is not the saving, and the two methods are not to be compared with each other.
    for (const words of ['the example of a single hour', 'Do not read the difference here as the saving', 'compare the slottings within the same method', 'are not the same']) {
      expect(note).toContain(words)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html)).not.toMatch(/\bS[0-5]\b/)
  })

  it('demo: within a method the three slottings have the same tours and orders; near and low walks more than near and takes less time', async () => {
    const { default: data } = await import('../src/data/scenarios/warehouse-slotting.json')
    for (const m of ['one-by-one', 'full-cart'] as const) {
      const [lumoda, near, low] = (['lumoda', 'near', 'near-and-low'] as const).map((s) => data.results[`${m}|${s}`])
      for (const x of [near, low]) {
        expect([x.summary.tour_count, x.summary.orders_picked], m).toEqual([lumoda.summary.tour_count, lumoda.summary.orders_picked])
      }
      expect(low.summary.metres_walked, m).toBeGreaterThan(near.summary.metres_walked)
      expect(low.summary.picking_minutes, m).toBeLessThan(near.summary.picking_minutes)
      expect(low.plan.method, m).toContain('the walk is longer than with the near slotting')
    }
  })

  it('demo plans: four levels and one plan of the tours per result, each with a title; the slots of a class are one path', async () => {
    const { default: data } = await import('../src/data/scenarios/warehouse-slotting.json')
    const html = demo()
    for (const [key, { summary, plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      const titles = [...part.matchAll(/<svg[^>]*role="img"[^>]*>\s*<title>([^<]+)<\/title>/g)].map(([, title]) => title)
      expect(titles.length, key).toBe(5)
      // No picture without a title, apart from the small samples of the key.
      expect(count(part, /<svg\b/g) - count(part, /<svg[^>]*aria-hidden="true"/g), key).toBe(5)
      const counted = (x: number, one: string) => `${x.toLocaleString('en-GB')} ${x === 1 ? one : `${one}s`}`
      expect(titles[4], key).toContain(`${counted(summary.tour_count, 'tour')} and ${counted(summary.orders_picked, 'order')}`)
      const tours = part.match(/<g class="plan-tour"[^>]*>([\s\S]*?)<\/g>/)![1]
      expect(count(tours, /<path d="M/g), key).toBe(summary.tour_count)
      expect(count(part, /<polyline class="plan-example"/g), key).toBe(1)
      // The levels run from the top down; the lines taken are written outside the picture.
      const captions = [...part.matchAll(/<figcaption>([\s\S]*?)<\/figcaption>/g)].map(([, x]) => plain(x).replace(/\s+/g, ' ').trim())
      const expected = ['Floor level', 'Second level', 'Third level', 'Top level'].map(
        (name, i) => `${name} ${counted(plan.levels[i].lines, 'line')} taken in this hour`,
      )
      expect(captions, key).toEqual(expected.reverse())
      for (const shade of [1, 2, 3]) expect(count(part, new RegExp(`<path class="level-${shade}"`, 'g')), key).toBe(5) // four levels and the key
    }
    // Six results hold close to 20 thousand slots and more than 300 tours; an element each would make it a megabyte.
    expect(Buffer.byteLength(html)).toBeLessThan(150 * 1024)
  })

  it('the HTML of the Warehouse Picking demo did not change with the drawing this series added', () => {
    // The digest is from the build before the levels were added. If the Warehouse Picking demo is changed on purpose, renew it here.
    const html = read('warehousing/warehouse-picking/demo/index.html')
    const start = html.indexOf('<div class="demo" id="demo-warehouse-picking"')
    const part = html.slice(start, html.indexOf('</main>', start))
    expect(createHash('sha256').update(part).digest('hex')).toBe('ba9c9c2565cbfe944cf54ba8bec7c4f73251e51d7a7a02c8e849ee4f7adb7114')
  })
})

describe('the Returns Consolidation series', () => {
  const ROOT_PATH = 'warehousing/returns-consolidation/'
  const ARTICLES = [
    'full-carton-empty-cart',
    'a-returns-way-back',
    'filling-the-cart',
    'at-the-desk-or-at-the-shelf',
    'cart-first-then-carton',
  ]
  const demo = () => read(`${ROOT_PATH}demo/index.html`)
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/\s+/g, ' ')
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`))
  const count = (part: string, pattern: RegExp) => (part.match(pattern) ?? []).length

  /** The HTML of one demo result. */
  function result(html: string, key: string): string {
    const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
    expect(start, key).toBeGreaterThan(-1)
    const next = html.indexOf('<div class="demo-result"', start + 1)
    return html.slice(start, next > -1 ? next : html.indexOf('<p class="plan-note">', start))
  }

  it('the overview lists the five articles in order and links to the demo; the stage lists the series', () => {
    const overview = read(`${ROOT_PATH}index.html`)
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((place) => place > -1)).toBe(true)
    expect([...places].sort((a, b) => a - b)).toEqual(places)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(read('warehousing/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    // The last article links to the demo and to the series that changes the slotting.
    const last = read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)
    for (const url of [`/${ROOT_PATH}demo/`, '/warehousing/warehouse-slotting/']) expect(last).toContain(`<a href="${url}">`)
  })

  it('the series page opens with a question, names Deniz and Pars, links to its neighbours, and gives away no result', () => {
    const { content, data } = matter(readFileSync(join(__dirname, '../src/content/series/warehousing/returns-consolidation.md'), 'utf-8'))
    expect(data).toMatchObject({ title: 'Returns Consolidation', area: 'warehousing', algorithms: ['returns-packing'], demo: true })
    expect(content.trim()).toMatch(/^[^.]+\?/)
    for (const words of ['Deniz', 'Pars', '](/warehousing/warehouse-picking/)', '](/warehousing/warehouse-slotting/)']) expect(content).toContain(words)
    expect(content + data.summary).not.toMatch(/\d/)
  })

  it('demo: 4 × 4 × 2 results, opens on 10, 10 and Medium; the cards and the verdict come from the scenario file', async () => {
    const { default: data } = await import('../src/data/scenarios/returns-consolidation.json')
    const html = demo()
    const [sorting, searching, carton] = data.parameters
    expect([sorting.values, searching.values, carton.values]).toEqual([[0, 5, 10, 15], [0, 5, 10, 15], ['medium', 'large']])
    expect(Object.keys(data.results)).toEqual(
      sorting.values.flatMap((a) => searching.values.flatMap((r) => carton.values.map((k) => `${a}|${r}|${k}`))),
    )
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => [x.match(/name="([^"]+)"/)![1], x.match(/value="([^"]+)"/)![1]])
    expect(checked).toEqual([
      ['returns-consolidation-sorting', '10'],
      ['returns-consolidation-searching', '10'],
      ['returns-consolidation-carton', 'medium'],
    ])
    // A browser without :has() shows the result of the combination that looks selected.
    expect(html).toContain('.demo-results > [data-key="10|10|medium"] { display: block }')
    expect(html).not.toContain('.demo-result:first-of-type')
    for (const p of [sorting, searching]) {
      expect(p.label).toMatch(/^Extra time .*single open carton/)
      expect(html).toContain(`<legend>${p.label}</legend>`)
    }
    const whole = (x: number) => x.toLocaleString('en-GB')
    for (const [key, { summary, verdict, plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      const cards = [
        ['Carrying unsorted (hours)', summary.unsorted_hours],
        ['Searching at the shelf (hours)', summary.shelf_search_hours],
        ['Sorting at the desk (hours)', summary.desk_sort_hours],
        ['Fewest hours vs Lumoda (hours)', summary.gap_to_lumoda_hours],
        ['Fewest hours vs the full cart (hours)', summary.gap_to_cart_hours],
      ] as const
      for (const [label, value] of cards) expect(part, `${key}: ${label}`).toContain(`<dt>${label}</dt><dd>${whole(value)}</dd>`)
      expect(count(part, /<dt>/g), key).toBe(cards.length)
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      expect(plain(part), key).toContain(plan.method)
      expect(plain(part), key).toContain(plan.condition)
      // The verdict names the smallest of the three cards, and no winner under the 2% threshold.
      const names = ['carrying unsorted', 'searching at the shelf', 'sorting at the desk']
      const hours = [summary.unsorted_hours, summary.shelf_search_hours, summary.desk_sort_hours]
      expect(verdict.name.startsWith(names[hours.indexOf(Math.min(...hours))]), key).toBe(true)
      const [first, second] = [...hours].sort((a, b) => a - b)
      expect(verdict.word, key).toBe(second - first < 0.02 * first ? 'Tie' : 'Fewest hours')
    }
  })

  it('demo: the notes say the limit of the large carton and that the extra times are assumptions; no script, no arm code', async () => {
    const { default: data } = await import('../src/data/scenarios/returns-consolidation.json')
    const html = demo()
    expect(count(html, /<p class="plan-note">/g)).toBe(data.notes.length)
    const note = plain(html.slice(html.indexOf('<p class="plan-note">')))
    for (const paragraph of data.notes) expect(note).toContain(paragraph)
    for (const words of ['Neither is a measurement, both are assumptions', 'The hours do not count that', 'takes 4.6 seconds longer', 'Choose Large to see it']) {
      expect(note).toContain(words)
    }
    // The sentences of the Warehouse Picking plan do not come here.
    const own = plain(html.slice(html.indexOf('<div class="demo"'))).split('Every combination')[0]
    for (const words of ['late order', 'Late order', 'ispatch area', 'picker leaves']) expect(own).not.toContain(words)
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html)).not.toMatch(/\bR[0-4]\b|\bK\s*=/)
  })

  it('demo plans: one titled picture per result, a line per carton; the page stays under 400 KB', async () => {
    const { default: data } = await import('../src/data/scenarios/returns-consolidation.json')
    const html = demo()
    for (const [key, { plan }] of Object.entries(data.results)) {
      const part = result(html, key)
      const titles = [...part.matchAll(/<svg[^>]*role="img"[^>]*>\s*<title>([^<]+)<\/title>/g)].map(([, title]) => title)
      expect(titles, key).toEqual([plan.title])
      expect(count(part, /<svg\b/g), key).toBe(1)
      const tours = part.match(/<g class="plan-tour"[^>]*>([\s\S]*?)<\/g>/)![1]
      expect(count(tours, /<path d="M/g), key).toBe(plan.tours.length)
      expect(count(part, /class="plan-example"/g), key).toBe(1)
      expect(part, key).toContain('>Returns desk</text>')
      expect(part, key).toContain('>Reserve</text>')
    }
    expect(Buffer.byteLength(html)).toBeLessThan(400 * 1024)
  })

  it('the demos of the other series did not change with the options and the drawing this series added', () => {
    // The digests are from the build before this series; Returns Consolidation's own is from the build before Network Design, Network Design's from the build before Opening and Closing Transfers, that one's from its own first build, and Customer Churn's, Supplier Performance's, Demand Forecast's, Product Ranking's and Lifetime Value's from their own first builds too. If a demo is changed on purpose, renew only its own.
    const BEFORE: Record<string, string> = {
      'block-transfer': 'df779847c8de7291',
      'broken-size-transfer': 'fbcfb30563f0aa75',
      'customer-churn': 'f4a4c17d82eb3bc6',
      'demand-forecast': 'f97160cdca1e5eeb',
      'initial-allocation': '8fe2470cbab7a4c0',
      'life-cycle-curve': '79d8593e24a2e96b',
      'lifetime-value': 'c8178ff374ecef4f',
      'markdown-calendar': '7ea495668dc132d6',
      'network-design': 'b287817eb64dfd3f',
      'opening-closing-transfer': '2409bdf9c8723be4',
      'product-ranking': '8cb8d8023416a5c4',
      'returns-consolidation': 'c6bd12ad29917b2a',
      'route-optimisation': '219265d5f5665f68',
      'size-and-pack': 'a0939dbe126d733d',
      'sku-rationalisation': '408d3110a23f62ef',
      'store-grouping': '99545c1b75cce559',
      'supplier-performance': '46360436188728ac',
      'transfer-profit': '63f97db23f2d5fd2',
      'warehouse-picking': '31ad305d505337ae',
      'warehouse-slotting': '362c9428e1f49c4d',
      'warehouse-to-store': '619aa482ef536fea',
    }
    const found: Record<string, string> = {}
    for (const { html } of allPages()) {
      for (const [, name] of html.matchAll(/<div class="demo" id="demo-([^"]+)"/g)) {
        if (!(name in BEFORE)) continue
        const start = html.indexOf(`<div class="demo" id="demo-${name}"`)
        found[name] = createHash('sha256').update(html.slice(start, html.indexOf('<p class="demo-note">', start))).digest('hex').slice(0, 16)
        expect(found[name], name).toBe(BEFORE[name])
      }
    }
    expect(found).toEqual(BEFORE)
  })

  it('says openly that the suggestion was not on the list, that the seconds are assumed, and what the order depends on', () => {
    const third = text('filling-the-cart')
    expect(third).toContain('the large carton was not on that list. We measured it only as a control')
    expect(third).toContain('we made this check after we had seen the result')
    expect(third).toContain('We did not measure how much longer it takes')
    const fourth = text('at-the-desk-or-at-the-shelf')
    expect(fourth).toContain('Ten seconds is our assumption')
    expect(fourth).toContain('With these seconds we call the two a tie')
    const last = text('cart-first-then-carton')
    expect(last).toContain('was not on the list of candidates we had written down beforehand')
    expect(last).toContain('The seconds for sorting and searching are assumptions')
    expect(last).toContain('warehouse is small; on most days its stock stands in twelve aisles')
    expect(last).toContain('Then sorting may not be the last step. We did not measure that')
    expect(last).toContain('our calculation knows nothing about getting tired')
  })
})

describe('the Network Design series', () => {
  const ROOT_PATH = 'warehousing/network-design/'
  const ARTICLES = [
    'a-dc-in-ankara',
    'what-a-network-costs',
    'todays-network-first',
    'where-should-a-second-facility-go',
    'what-does-a-day-cost',
  ]
  const demo = () => read(`${ROOT_PATH}demo/index.html`)
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`))
  const count = (part: string, pattern: RegExp) => (part.match(pattern) ?? []).length

  /** The HTML of one demo result. */
  function result(html: string, key: string): string {
    const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
    expect(start, key).toBeGreaterThan(-1)
    const next = html.indexOf('<div class="demo-result"', start + 1)
    return html.slice(start, next > -1 ? next : html.indexOf('<svg class="net-defs"', start))
  }

  it('the overview lists the five articles in order and links to the demo; the stage lists the series', () => {
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(overview).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(read('warehousing/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    // The last article closes the stage: it links to the demo and to the four other series.
    const last = read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)
    for (const url of [`/${ROOT_PATH}demo/`, ...['route-optimisation', 'warehouse-picking', 'warehouse-slotting', 'returns-consolidation'].map((s) => `/warehousing/${s}/`)]) {
      expect(last).toContain(`<a href="${url}">`)
    }
  })

  it('the series page opens with a question, names the cast, defines part load, and gives one number with its conditions', () => {
    const { content, data } = matter(readFileSync(join(__dirname, '../src/content/series/warehousing/network-design.md'), 'utf-8'))
    expect(data).toMatchObject({ title: 'Network Design', area: 'warehousing', algorithms: ['network-design'], demo: true })
    expect(content.trim()).toMatch(/^[^.]+\?/)
    for (const words of ['Levent', 'Deniz', 'Pars', '](/warehousing/route-optimisation/)', '](/glossary/cross-dock/)', '](/glossary/linehaul/)']) expect(content).toContain(words)
    const words = content.replace(/\s+/g, ' ')
    expect(words).toContain("a haulier that carries the goods on the same vehicle as other companies' loads")
    expect((content + data.summary).match(/\d+(?:\.\d+)?/g)).toEqual(['16.7'])
    expect(words).toMatch(/16\.7 million off the annual bill\. It has two conditions: the part-load carrier has to bring the goods on the day it promised, and its tariff has to stay as it is today\./)
    expect(words).toMatch(/measurement we planned before seeing the result, these networks are a tie.*two measurements we added later they are dearer/)
    expect(words).toContain('first the rule, then a facility if one is still needed')
  })

  it('the glossary lists cross-dock and linehaul, and each has a page of its own that leads back to the series', () => {
    // Short entries when the series was ported; pages since the third wave
    // (docs/SEO.md). Their numbers are this series' numbers.
    const html = read('glossary/index.html')
    for (const id of ['cross-dock', 'linehaul']) {
      expect(html).toContain(`id="${id}"`)
      const page = read(`glossary/${id}/index.html`)
      expect(page, id).toContain('href="/warehousing/network-design/what-a-network-costs/"')
      expect(page, id).toContain('href="/warehousing/network-design/where-should-a-second-facility-go/"')
    }
  })

  it("demo: 5 × 2 × 2 results, opens on today's network; the cards, the verdict and the sales come from the scenario file", async () => {
    const { default: data } = await import('../src/data/scenarios/network-design.json')
    const html = demo()
    const [network, rule, assignment] = data.parameters
    expect([network.values, rule.values, assignment.values]).toEqual([
      ['gebze', 'izmir', 'ankara_cross_dock', 'ankara_dc', 'adana'],
      ['today', 'load'],
      ['fast', 'cheap'],
    ])
    expect(Object.keys(data.results)).toEqual(
      network.values.flatMap((a) => rule.values.flatMap((k) => assignment.values.map((m) => `${a}|${k}|${m}`))),
    )
    expect(html).toContain('<span>+ Ankara cross-dock (our assumption)</span>')
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => [x.match(/name="([^"]+)"/)![1], x.match(/value="([^"]+)"/)![1]])
    expect(checked).toEqual([
      ['network-design-network', 'gebze'],
      ['network-design-rule', 'today'],
      ['network-design-assignment', 'fast'],
    ])
    const fixed = (x: number, decimals: number, sign = false) =>
      (sign && x > 0 ? '+' : '') + x.toLocaleString('en-GB', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }).replace('-', '−')
    type Row = { name: string; value: string; extra?: string; verdict: string }
    for (const [key, { summary, verdict, ...rest }] of Object.entries(data.results)) {
      const part = result(html, key)
      const cards: [string, string][] = [
        ['Annual bill (TRY m)', fixed(summary.annual_bill_mtry, 1)],
        ["Bill gap, against today's network (TRY m)", fixed(summary.gap_to_today_mtry, 1, true)],
        ['Bill gap, against the corrected network (TRY m)', fixed(summary.gap_to_corrected_mtry, 1, true)],
        ['Mean delivery days', fixed(summary.mean_delivery_days, 2)],
      ]
      const unescaped = part.replace(/&#39;/g, "'")
      for (const [label, value] of cards) expect(unescaped, `${key}: ${label}`).toContain(`<dt>${label}</dt><dd>${value}</dd>`)
      expect(count(part, /<dt>/g), key).toBe(cards.length)
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // The two conditions are in sight in every result, not inside the box.
      expect(plain(part), key).toContain(verdict.condition)
      expect(verdict.condition, key).toMatch(/on the day it promises, and its tariff stays as it is today/)
      // Sales are never a single number: three measurements side by side, or the sentence that they do not change.
      const sales = 'sales' in rest ? (rest.sales as { rows: Row[]; note: string }) : undefined
      const body = [...part.matchAll(/<tr>\s*<th scope="row">[\s\S]*?<\/tr>/g)].map(([x]) => plain(x).trim())
      expect(body, key).toEqual((sales?.rows ?? []).map(({ name, value, extra, verdict: v }) => `${name}${value}${extra ? ` ${extra}` : ''}${v}`))
      expect([0, 3], key).toContain(body.length)
      expect(sales === undefined, key).toBe(key.startsWith('gebze|today|'))
      if (sales) expect(plain(part), key).toContain(sales.note)
      if (sales?.rows.length) {
        expect(sales.rows.map((x) => x.name), key).toEqual([
          'The measurement we planned before seeing the result',
          "Added later: the same simulation's earlier year",
          'Added later: the same two years with fixed orders',
        ])
        // A minus never leaves the impression that a faster delivery lowers profit.
        if (sales.rows.some((x) => x.value.includes('−'))) expect(sales.note, key).toMatch(/does not show that goods arriving sooner lower profit|arrive later/)
        // A result whose sales ran in one scenario names no winner.
        const single = sales.rows[0].extra === 'a single scenario'
        expect(verdict.name.includes('no verdict'), key).toBe(single)
        if (single) expect(verdict.name + verdict.note, key).not.toMatch(/cheaper|dearer|\btie\b/i)
      }
    }
    // With Gebze alone the choice of facility changes nothing, and the page says so.
    for (const k of ['today', 'load'] as const) {
      expect(data.results[`gebze|${k}|fast`]).toEqual(data.results[`gebze|${k}|cheap`])
      expect(data.results[`gebze|${k}|fast`].verdict.note).toContain('the last choice changes nothing')
    }
  })

  it('demo: the box tells the rules and the limits; no script, no arm code, no year', async () => {
    const { default: data } = await import('../src/data/scenarios/network-design.json')
    const html = demo()
    expect(count(html, /<p class="net-note">/g)).toBe(data.notes.length)
    const notes = plain(html.slice(html.indexOf('<details class="net-details">')))
    for (const paragraph of data.notes) expect(notes).toContain(paragraph)
    for (const words of [
      'they are our assumption',
      'With Gebze alone this choice changes nothing',
      'because the result of the first one swung so much from scenario to scenario',
      'we do not know which way the two add up',
      'a lorry delayed on the road does not count',
    ]) {
      expect(notes).toContain(words)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    const own = plain(html.slice(html.indexOf('<div class="demo"'))).split('Every combination')[0]
    expect(own).not.toMatch(/\bA[0-6]\b|path 0|\b20\d\d\b|\btrucks?\b/)
  })

  it('demo maps: one titled picture per result, a marker per store, one shared key; the page stays under 400 KB', async () => {
    const { default: data } = await import('../src/data/scenarios/network-design.json')
    const html = demo()
    for (const [key, { assignment }] of Object.entries(data.results)) {
      const part = result(html, key)
      const titles = [...part.matchAll(/<svg[^>]*role="img"[^>]*>\s*<title>([^<]+)<\/title>/g)].map(([, title]) => title)
      expect(titles.length, key).toBe(1)
      expect(count(part, /<svg\b/g), key).toBe(1)
      const stores = (code: string) => [...assignment.stores].filter((x) => x === code).length
      expect(titles[0], key).toContain(
        `A map of Turkey with ${data.network.stores.length} stores. Gebze serves ${stores('t') + stores('p')} stores: ${stores('t')} mostly by lorry, ${stores('p')} mostly by part load.`,
      )
      // The same sentence can be read on the screen.
      expect(plain(part.slice(part.indexOf('<p class="net-count"'))), key).toContain(titles[0])
      expect(count(part, /<use href="#net-circle"/g), key).toBe(stores('t') + stores('p') + stores('-'))
      expect(count(part, /<use href="#net-diamond"/g), key).toBe(stores('T') + stores('P'))
      expect(count(part, /<rect class="net-facility/g), key).toBe(key.startsWith('gebze|') ? 1 : 2)
    }
    for (const id of ['net-country', 'net-circle', 'net-diamond']) expect(count(html, new RegExp(` id="${id}"`, 'g')), id).toBe(1)
    const legend = plain(html.slice(html.indexOf('<ul class="net-key"')))
    for (const name of ['From Gebze, mostly by lorry', 'From Gebze, mostly by part load', 'From the second facility, mostly by lorry', 'From the second facility, mostly by part load']) {
      expect(legend).toContain(name)
    }
    expect(Buffer.byteLength(html)).toBeLessThan(400 * 1024)
  })

  it('every time: the two conditions, which measurement was planned and which came later, a tie is not equal, Izmir and its day rule', () => {
    const second = text('what-a-network-costs')
    expect(second).toContain('A tie does not mean equal.')
    expect(second).toContain('Next to the measurement we planned before seeing the result, we will put the two checks we added later')
    const third = text('todays-network-first')
    expect(count(third, /on two conditions/gi)).toBeGreaterThanOrEqual(5)
    for (const label of ['The measurement we planned before seeing the result:', 'Added later, the earlier year of the same simulation:', 'Added later, the same two years with fixed orders:']) {
      expect(third).toContain(label)
    }
    expect(third).toContain('If 63.1% of this money that is supposed to go away cannot be cut')
    const fourth = text('where-should-a-second-facility-go')
    expect(fourth).toMatch(/The reason is the data set.s day rule/)
    expect(fourth).toContain('If your artic gets to Izmir in one night, a cross-dock there may gain days too. We did not measure the sales that would bring.')
    const last = text('what-does-a-day-cost')
    for (const label of ['The measurement we planned before seeing the result', 'Added later, the earlier year of the same simulation', 'Added later, the same two years with fixed orders']) {
      expect(last).toContain(label)
    }
    expect(last).toContain('That does not mean equal; it means that we could not tell them apart.')
    expect(last).toContain('If the goods got to Izmir in one night, its sales would have to be measured too')
    for (const slug of ARTICLES) expect(text(slug), slug).not.toMatch(/\bA[0-6]\b|no effect/)
  })

  it('the Route Optimisation series says which direction it tried and links to the article that tries the other', () => {
    const html = read('warehousing/route-optimisation/vehicle-and-load/index.html')
    expect(html).toContain('<a href="/warehousing/network-design/todays-network-first/">')
    const article = plain(html)
    expect(article).toContain('the result of one direction only: taking part-load goods onto a lorry')
    expect(article).not.toMatch(/after consolidation there is no big money|its price is fair/)
    expect(plain(read('warehousing/route-optimisation/who-makes-the-decision/index.html'))).toContain(
      'the model does not give part load the goods Lumoda sends by lorry either; when we say best, we mean the best plan under that condition',
    )
  })
})

describe('the Opening and Closing Transfers series', () => {
  const ROOT_PATH = 'transfer/opening-closing-transfer/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'one-opens-one-closes',
    'what-a-new-store-needs',
    'who-gives-the-stock',
    'before-it-closes',
    'the-closing-stores-stock',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'technical', 'technical', 'technical', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`))

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/transfer/opening-closing-transfer.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Opening and Closing Transfers', area: 'transfer', algorithms: ['opening-closing-transfer'], demo: true })
    expect(findAlgorithm('opening-closing-transfer')?.stage.slug).toBe('transfer')
    expect(read('transfer/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('demo: 8 stores × 4 decisions, opens on Kars with the rule; cards and verdict from the scenario file; no script, no year', async () => {
    const { default: data } = await import('../src/data/scenarios/opening-closing-transfer.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [store, decision] = data.parameters
    expect([store.values.length, decision.values.length]).toEqual([8, 4])
    expect(Object.keys(data.results)).toEqual(store.values.flatMap((s) => decision.values.map((d) => `${s}|${d}`)))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(['S077', 'rule'])
    const LABEL: Record<string, string> = {
      seasonal_moved: 'Seasonal stock moved on the opening or closing day (units)',
      between_stores: 'Of which between stores (units)',
      event_routes: 'Store-to-store routes',
      seasonal_revenue_ktry: 'Seasonal revenue, against Lumoda (TRY thousand)',
      continuity_profit_ktry: 'Profit on the products that sell every season, against Lumoda (TRY thousand)',
      transport_gap_ktry: 'Transport cost, against Lumoda (TRY thousand)',
      net_gap_ktry: 'Net, against Lumoda (TRY thousand)',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure]}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      if (key.endsWith('|lumoda')) expect([summary.seasonal_revenue_ktry, summary.net_gap_ktry], key).toEqual([0, 0])
      // The demo speaks as the articles do: the warehouse, and no store id.
      expect(plain(part), key).not.toMatch(/\bDC\b|\b[SM]0\d\d\b/)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('transfer', 'opening-closing-transfer')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Store ids stay out of the prose; so do dates, years and season codes.
      expect(src.match(/\b[SM]0\d\d\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g), slug).toBeNull()
      // Merchandising articles say "warehouse"; the cast take no gendered pronoun
      // (owner's decision, 2026-12-06).
      expect(src.match(/\bDCs?\b|\bdistribution centre\b/g), slug).toBeNull()
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
    expect(read(`${ROOT_PATH}${ARTICLES[5]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
  })

  it('says what was written beforehand and what was added afterwards, how few the events are, and how full the new store opens', () => {
    const last = text('how-success-is-measured')
    // The measurement was written before the results; two things were touched afterwards.
    expect(last).toContain('We wrote down how the measurement would be made before seeing the results. In two places we changed it afterwards')
    expect(last).toContain('There we went back to the measure we had written at the start')
    expect(last).toContain('It was also after the first results that we asked how full the store would be')
    expect(last).toContain('With that counted as well, the gain of the four openings is not TRY 6,743 thousand but TRY 6,339 thousand')
    // Expectations written before the work, with the one that did not hold.
    expect(last).toContain('Before we started we wrote down what we expected')
    expect(last).toContain('It did not hold: −494')
    // Few events, and one whose season does not end in the data.
    expect(last).toContain('There are a few openings and closures a year, and each one is different')
    expect(last).toContain('With Adana left out, the gain of our recommendation at the openings is TRY 3,860 thousand')
    // How full the new store opens, and what the cap costs the first weeks.
    const third = text('who-gives-the-stock')
    expect(third).toContain('the median store was at 1.67 times it when Kocaeli opened')
    expect(third).toContain('Kocaeli opens at 2.90 times')
    expect(third).toContain('The new store cannot open fuller than the chain')
    expect(third).toContain('we did not measure separately how much of the gain comes from them')
    expect(third).toContain('our recommendation accepts a somewhat emptier shelf in the first weeks')
    // A result that is not a finding, and a threshold that is not firm.
    expect(text('before-it-closes')).toContain('We do not count this as a finding.')
    expect(text('the-closing-stores-stock')).toContain('Four closures do not give a firm threshold.')
  })
})

describe('the Customer Churn Prediction series', () => {
  const ROOT_PATH = 'crm/customer-churn/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'no-one-came-from-kars',
    'who-counts-as-gone',
    'the-probability-of-leaving',
    'who-to-call',
    'why-they-leave',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'explainer', 'explainer', 'explainer', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  /** An article's text with the typographic quotes of the page written straight, so a sentence can be quoted here as typed. */
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`)).replace(/[“”]/g, '"').replace(/[‘’]/g, "'")

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/crm/customer-churn.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Customer Churn Prediction', area: 'crm', algorithms: ['customer-churn'], demo: true })
    expect(findAlgorithm('customer-churn')?.stage.slug).toBe('crm')
    expect(read('crm/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the first CRM series brings its area page, Ece and two glossary terms', () => {
    const area = plain(read('crm/index.html'))
    expect(area).toContain("CRM and customer analytics is looking at the chain's sales records from the customer's side")
    const cast = plain(read('cast/index.html'))
    expect(cast).toContain('Ece')
    expect(cast).toContain('CRM manager')
    const glossary = read('glossary/index.html')
    for (const slug of ['customer-churn', 'control-group']) expect(glossary, slug).toContain(`id="${slug}"`)
    // The cast take no gendered pronoun (owner's decision, 2026-12-06).
    const ece = readFileSync(join(__dirname, '../src/content/cast/ece.md'), 'utf-8')
    expect(ece.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi)).toBeNull()
  })

  it("demo: 5 list rules × 4 list sizes, opens on Ece's rule and 50,000; cards and verdict from the scenario file; no script, no year", async () => {
    const { default: data } = await import('../src/data/scenarios/customer-churn.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [rule, size] = data.parameters
    expect([rule.values.length, size.values.length]).toEqual([5, 4])
    expect(Object.keys(data.results)).toEqual(rule.values.flatMap((r) => size.values.map((n) => `${r}|${n}`)))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(['rule_spend', '50000'])
    const LABEL: Record<string, string> = {
      absent_customers: 'Customers who did not come the next year',
      came_back_customers: 'Customers who came back on their own',
      absent_spend_mtry: "Last year's spend of those who did not come (TRY million)",
      median_silence: 'Median silence (days)',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure].replace(/'/g, '&#39;')}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // Everyone on the list either did not come or came back on their own.
      expect(summary.absent_customers + summary.came_back_customers, key).toBe(Number(key.split('|')[1]))
      // Nobody was called: every card says so, and none says a customer was saved or won back.
      expect(verdict.note, key).toContain('with nobody called and no voucher sent to anyone')
      expect(plain(part), key).not.toMatch(/\bsav(?:e|ed|es|ing)\b|won back|\b[SM]0\d\d\b/i)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('crm', 'customer-churn')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Store ids stay out of the prose; so do dates, years and season codes.
      expect(src.match(/\b[SM]0\d\d\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g), slug).toBeNull()
      // The data has no campaign: no article says the list saved or rescued a customer.
      expect(src.match(/\bsav(?:e|ed|es|ing)\b|\brescu\w+/gi), slug).toBeNull()
      // The cast take no gendered pronoun (owner's decision, 2026-12-06).
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[3]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
  })

  it('names the denominator of every share, keeps a share apart from a difference, and says what was not measured', () => {
    const second = text('who-counts-as-gone')
    // "Did not come" is measured; "left" is read from the hidden record only.
    expect(second).toContain('"Did not come" is read from the records. That a customer "had left" on a given day is written only in the simulation\'s hidden record')
    // Each share with what it is a share of.
    expect(second).toContain('971 thousand customers shopped in the year before the decision day. In the year after, 43% of them did not come')
    expect(second).toContain('48% of those who did not come had called in exactly once that year')
    expect(second).toContain('42% of Lumoda\'s store receipts carry no customer number')
    expect(second).toContain('there are 298 thousand customers who have not come for six months. In the year after, 30% of them came back on their own')
    expect(second).toContain('82% of those who will not come are caught')
    expect(second).toContain('Only 54% of the people on it had really left')
    // No message was sent in the data.
    expect(second).toContain('the data set holds no message sent to a customer')
    const third = text('the-probability-of-leaving')
    // The example customer was chosen knowing the outcome.
    expect(third).toContain('We should own up: we chose this customer knowing that they came later')
    expect(third).toContain('with two visits and silent for the same length of time, 43% came back')
    expect(third).toContain('The last row is not a contestant; it is the ceiling')
    const fourth = text('who-to-call')
    // The campaign effect is not measured.
    expect(fourth).toContain('no message or voucher addressed to a particular customer')
    expect(fourth).toContain('the question "how many people does the message bring back?" is not one we answer here')
    expect(fourth).toContain('We are not saying we will get all of it back; we may get very little')
    expect(fourth).toContain('Our best list reaches 55% of it')
    const fifth = text('why-they-leave')
    // A group's own share (38%, 47%) and the difference between two groups (points), kept apart.
    expect(fifth).toContain('Of those who returned something, 38% did not come. Of those who returned nothing, 47%.')
    expect(fifth).toContain('Nine points is no small difference')
    expect(fifth).toContain('the gap between those who returned something and those who returned nothing narrows from 4.2 points to 3.1 points')
    expect(fifth).toContain('Of those who did not come in Kars, 66% had really left')
    expect(fifth).toContain('In the other cities those who left are 50% of all customers; in Kars, 60%')
    expect(fifth).toContain('The ten points between the two are, roughly, the closure\'s share')
    expect(fifth).toContain('Kars, though, is a single example')
    expect(fifth).toContain('The data does not say whether that message would work')
    const last = text('how-success-is-measured')
    expect(last).toContain('This is a supposition, because the data holds no message sent to a customer')
    expect(last).toContain('The voucher here is our assumption; Lumoda\'s data has no personal voucher')
    expect(last).toContain('bringing back 2.3% of those who would not come makes the campaign break even')
    expect(last).toContain('raises the share of the list of fifty thousand who come back by only 1.4 points')
    expect(last).toContain('Nobody was called in this series. We measured which money the lists reach; we did not measure how much of it they bring back')
    expect(last).toContain('It did not hold: 66% had left')
    // The series page says the same.
    expect(plain(read(`${ROOT_PATH}index.html`))).toContain('it does not measure how many customers the message brings back')
  })
})

describe('the Supplier Performance series', () => {
  const ROOT_PATH = 'sourcing/supplier-performance/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'we-bought-it-cheap',
    'how-a-scorecard-is-kept',
    'who-is-really-cheap',
    'the-value-of-speed',
    'how-the-sourcing-decision-is-made',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'explainer', 'explainer', 'explainer', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  /** An article's text with the typographic quotes of the page written straight, so a sentence can be quoted here as typed. */
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`)).replace(/[“”]/g, '"').replace(/[‘’]/g, "'")

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/sourcing/supplier-performance.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Supplier Performance', area: 'sourcing', algorithms: ['supplier-performance'], demo: true })
    expect(findAlgorithm('supplier-performance')?.stage.slug).toBe('sourcing')
    expect(read('sourcing/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the first sourcing series brings its area page and a glossary term; Banu is the buyer', () => {
    const area = plain(read('sourcing/index.html'))
    expect(area).toContain('Sourcing and production is the stage that decides who makes the planned product, at what price and by when')
    expect(area).toContain('This stage looks at a single question: which product should be made by whom?')
    expect(read('glossary/index.html')).toContain('id="supplier-scorecard"')
    const cast = plain(read('cast/index.html'))
    expect(cast).toContain('Banu')
    expect(cast).toContain('Buyer')
  })

  it('demo: 17 categories × 4 selection rules, opens on Dress and the total cost; cards and verdict from the scenario file; no script, no year', async () => {
    const { default: data } = await import('../src/data/scenarios/supplier-performance.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [category, rule] = data.parameters
    expect([category.values.length, rule.values.length]).toEqual([17, 4])
    expect(Object.keys(data.results)).toEqual(category.values.flatMap((c) => rule.values.map((r) => `${c}|${r}`)))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(['Dress', 'total'])
    const LABEL: Record<string, string> = {
      purchases_gap_mtry: 'Money spent on purchases, against Lumoda (TRY million)',
      revenue_gap_mtry: 'Money from sales, against Lumoda (TRY million)',
      gap_after_purchases_mtry: 'Gap after purchases are taken off (TRY million)',
      repeat_gap_units: 'Repeat orders, against Lumoda (units)',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure].replace(/'/g, '&#39;')}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // The net gap is not the revenue gap less the purchases gap (each is its own median); their signs still have to agree.
      expect(Math.abs(summary.revenue_gap_mtry - summary.purchases_gap_mtry - summary.gap_after_purchases_mtry), key).toBeLessThan(6)
      // Every card says what the gap is against and over what it was measured.
      expect(verdict.note, key).toContain("The total of the two completed seasons, the median of five separate futures, against Lumoda's habit.")
      expect(plain(part), key).not.toMatch(/\bSUP\d\d\b|\bT(?:0\d|1[0-8])\b/)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('sourcing', 'supplier-performance')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Supplier ids and model codes stay out of the prose (the names are used); so do dates, years and season codes.
      expect(src.match(/\bSUP\d\d\b|\bT(?:0\d|1[0-8])\b|\bMDL\d+\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g), slug).toBeNull()
      // The published data set's names for the suppliers, not the Turkish spellings.
      expect(src.match(/Denizli Örme|Çorlu|Kayseri İplik|Kahire|İskenderiye/g), slug).toBeNull()
      // The cast take no gendered pronoun (owner's decision, 2026-12-06).
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
  })

  it('says what the gain depends on, what leftover stock at cost does to it, where the loss comes from and how much of the scorecard is origin', () => {
    const first = text('we-bought-it-cheap')
    // The story's loss is one dress in two colours.
    expect(first).toContain('For 12 of the 25 dresses Ningbo comes out better')
    expect(first).toContain('Almost all of the loss, though, comes from a single model: a linen dress, in black and in khaki')
    expect(first).toContain('"Some of it really is the lower price. Let\'s not pretend it isn\'t there."')
    const second = text('how-a-scorecard-is-kept')
    // How much of the scorecard's agreement is knowing the origin.
    expect(second).toContain('the ranking by delay holds at 0.93')
    expect(second).toContain('It comes out at 0.89. So most of that high number comes from already knowing that the Far East delivers late')
    expect(second).toContain('the first five deliveries hold at 0.26 and the whole record at 0.66')
    expect(second).toContain('they may not be enough to tell Dhaka from Saigon')
    const third = text('who-is-really-cheap')
    expect(third).toContain('the ranking by average cost price holds at 0.31 and the ranking by like-for-like price at 0.49')
    expect(third).toContain('On price we have improved, but we are only halfway there')
    expect(third).toContain('the price difference between them cannot be read from the records')
    const fourth = text('the-value-of-speed')
    expect(fourth).toContain('If the sale is not lost but only slips to the markdown, this is an upper bound')
    expect(fourth).toContain('It is too little to say that speed is sure to pay at the domestic suppliers')
    expect(fourth).toContain('in choosing the shape of the table we had seen the others too')
    const fifth = text('how-the-sourcing-decision-is-made')
    expect(fifth).toContain('we lost TRY 7.0 million')
    expect(fifth).toContain('almost all of that loss comes from the same linen dress. Take it out and the rule neither gains nor loses')
    // The gain's condition is said where the gain is first given.
    expect(fifth).toContain('This gain has one big condition: that when a product takes off, the supplier has a free machine to sew it on')
    expect(fifth).toContain('Once the repeat order takes capacity too, the gain falls by more than half')
    expect(fifth).toContain('the same year is, if that condition holds, the best of the rules we built from the published records')
    expect(fifth).toContain('In a real chain you would not do that in one season, and you should not')
    const last = text('how-success-is-measured')
    expect(last).toContain('The gain came out positive in all five. The lowest was 63.4 million, the highest 71.8')
    expect(last).toContain('the median difference is 11.4 million')
    // Leftover stock valued at cost.
    expect(last).toContain("The free fix's gain of 27.1 million turned into a loss of 1.0 million. The combined rule's came down to 23.2 million. The total-cost rule's stayed at 68.2 million")
    expect(last).toContain("You won't sell any of them at cost price")
    // Full machines: the gain shrinks and the simple rule moves ahead.
    expect(last).toContain("The total-cost rule's gain came down to 29.0 million. The simple combined rule's stayed at 50.2 million, and it moved ahead")
    expect(last).toContain("the total-cost rule's gain rose to 46.7 million, and still did not pass the simple rule. Only if the goods left over are counted at cost price is it ahead")
    expect(last).toContain('The loss, too, comes largely from the linen dress of the first article. With that model taken out it stays close to zero')
    // What was added after the first results, and what was not changed.
    expect(last).toContain('We added the full-machines test, the combined trial and the sum for leftover goods after seeing the first results')
    expect(last).toContain('The headline number, though, is the number of the measure we wrote down at the start; we did not change it')
    expect(last).toContain('There the total-cost rule is 3.4 million behind Lumoda')
    expect(last).toContain('The risk of new pairings was not counted either')
    // The rough rules played on the same seasons while exploring, named as they were.
    expect(last).toContain('one that went to domestic suppliers first and one that chose the truly cheapest, and both had gained')
    // The series page says what the data does not hold.
    expect(plain(read(`${ROOT_PATH}index.html`))).toContain('has no negotiation, payment terms, short deliveries or working conditions at the supplier')
  })
})

describe('the Demand Forecast series', () => {
  const ROOT_PATH = 'assortment/demand-forecast/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'what-did-we-sell-last-year',
    'sales-are-not-demand',
    'cleaning-up-last-year',
    'who-can-know-the-growth',
    'from-forecast-to-buy',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'explainer', 'explainer', 'explainer', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  /** An article's text with the typographic quotes of the page written straight, so a sentence can be quoted here as typed. */
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`)).replace(/[“”]/g, '"').replace(/[‘’]/g, "'")

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/assortment/demand-forecast.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Demand Forecast', area: 'assortment', algorithms: ['mid-range-demand'], demo: true })
    expect(findAlgorithm('mid-range-demand')?.stage.slug).toBe('assortment')
    expect(read('assortment/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the series brings the glossary term like-for-like growth, which links back to it', () => {
    const glossary = read('glossary/index.html')
    expect(glossary).toContain('id="like-for-like-growth"')
    expect(plain(glossary)).toContain('The change in the sales of the stores that were open in both periods')
    // The term has a page of its own now; the page links to the series and to the article.
    const page = read('glossary/like-for-like-growth/index.html')
    expect(page).toContain(`href="/${ROOT_PATH}"`)
    expect(page).toContain(`href="/${ROOT_PATH}who-can-know-the-growth/"`)
  })

  it('demo: 17 categories × 4 methods, opens on Skirt and last year\'s sales; cards and verdict from the scenario file; no script, no year', async () => {
    const { default: data } = await import('../src/data/scenarios/demand-forecast.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [category, method] = data.parameters
    expect([category.values.length, method.values.length]).toEqual([17, 4])
    expect(Object.keys(data.results)).toEqual(category.values.flatMap((c) => method.values.map((m) => `${c}|${m}`)))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(['Skirt', 'last_sales'])
    const LABEL: Record<string, string> = {
      forecast_gap_pct: 'Forecast, against true demand (%)',
      initial_buy_gap_units: 'Initial order, against Lumoda (units)',
      leftover_gap_mtry: 'Goods left at the end of the season, against Lumoda (TRY million)',
      gap_after_purchases_mtry: 'Gap after purchases are taken off (TRY million)',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure].replace(/'/g, '&#39;')}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // Every card says over what it was measured.
      expect(verdict.note, key).toContain('The total of the three completed seasons, the median of five separate streams of customers.')
      expect(plain(part), key).not.toMatch(/\bMDL\d/)
    }
    // The cheap fix says on its own card that asking for more is not buying more.
    expect(data.results['Skirt|x110'].verdict.note).toContain("If the supplier's capacity is full, the increase comes out smaller")
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('assortment', 'demand-forecast')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Option ids stay out of the prose; so do dates, years and season codes.
      expect(src.match(/\bMDL\d+\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g), slug).toBeNull()
      // The cast take no gendered pronoun (owner's decision, 2026-12-06).
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
      // Dialogue is in double quotes, not behind a dash.
      expect(src.match(/^[—–-] /gm), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
  })

  it('says that asking for more without measuring beat the headline, that asking is not buying, where rebuilt demand falls short and what was changed after the first results', () => {
    const first = text('what-did-we-sell-last-year')
    expect(first).toContain('13.1 million lira behind. On skirts alone, in a single summer')
    expect(first).toContain('Sales are the smaller of the people who ask and the goods on the shelf')
    const second = text('sales-are-not-demand')
    // The rebuilt demand itself falls short.
    expect(second).toContain('Over the five seasons together, sales are 74% of true demand')
    expect(second).toContain('The total we rebuilt is 91%. We have closed two thirds of the gap, and one third is still out of sight')
    expect(second).toContain("the season's total fell short every time. Read the demand we rebuilt as a cautious estimate, not as the truth itself")
    expect(second).toContain('we counted true demand at the promotion price too')
    const third = text('cleaning-up-last-year')
    expect(third).toContain('The error rose from 12.2% to 12.8%')
    expect(third).toContain('We took it that we knew this year\'s promotion calendar seven months in advance')
    const fourth = text('who-can-know-the-growth')
    expect(fourth).toContain('That is a more honest answer than a single number. It is still wrong. The truth fell far outside the range')
    expect(fourth).toContain('Worse than the 8.8% of our four-step calculation')
    expect(fourth).toContain('We tried with a history of between six months and two years, and that is as much as we can say')
    const fifth = text('from-forecast-to-buy')
    expect(fifth).toContain('The program that writes Lumoda\'s plan knows from inside the simulation which store and which category is strong')
    expect(fifth).toContain('In the third summer the plan was 22% below true demand, and we added 6%')
    expect(fifth).toContain('The demand we rebuilt is itself short, as we saw in the second article')
    expect(fifth).toContain('correcting category by category came out worse than correcting with a single number')
    const last = text('how-success-is-measured')
    // Asking for 10% more without measuring beats the headline method.
    expect(last).toContain('we gained TRY 15.5 million over three seasons. What would have happened if we had measured nothing and asked for 10% more of every category? 21.3 million')
    expect(last).toContain('A flat 10% increase will come out close to the headlineClose, but ahead of it: +21.3')
    // Asking for more is not buying more: capacity cuts the increase.
    expect(last).toContain("Asking for more is not buying more. Once the supplier's machines were full, the increase stopped there. The order that asked for 10% more in fact grew by 4.9%. Our correction had grown the order by 3.0%")
    expect(last).toContain('The cheap fix is not cleverer; it bought more goods')
    expect(last).toContain('The gain is 49.5 million, three times ours')
    // Leftover goods at cost, and the whole chain.
    expect(last).toContain('The gain fell to 35.8 million, behind that of 30%')
    expect(last).toContain('45.9 million at 10% more, 136.6 million at 50% more')
    expect(last).toContain('the gain of our correction comes down to 8.3 million and that of the smallest flat increase to 14.2 million')
    expect(last).toContain('Ours stayed positive in all five trials; the flat increases did not')
    // The data alone does not say how much more to buy.
    expect(last).toContain('this calculation does not say on its own how much more to buy')
    expect(last).toContain('It is caution that gives this number, not the data')
    // What was chosen before the runs, what was added after the first results, and the measure that was corrected.
    expect(last).toContain('We had chosen the headline method at the start, and we did not change it when we saw the results')
    expect(last).toContain('We also added scaling up by half and the scaled-up perfect forecast after the first results')
    expect(last).toContain('we had first counted true demand at the ticket price')
    expect(last).toContain('we moved to demand with promotions and played the perfect forecast again. The money measure and the headline did not change')
    expect(last).toContain('our data is cut off before that season ends')
    // The series page says what the data does not hold.
    expect(plain(read(`${ROOT_PATH}index.html`))).toContain('The fashion sense, the competitors and the weather forecast on a real planner')
  })
})

describe('the Product Ranking series', () => {
  const ROOT_PATH = 'crm/product-ranking/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'how-far-down-is-the-skirt',
    'position-or-product',
    'correcting-the-clicks',
    'where-does-a-new-product-go',
    'most-clicked-best-selling',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'explainer', 'explainer', 'explainer', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  /** An article's text with the typographic quotes of the page written straight, so a sentence can be quoted here as typed. */
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`)).replace(/[“”]/g, '"').replace(/[‘’]/g, "'")

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/crm/product-ranking.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Product Ranking', area: 'crm', algorithms: ['product-ranking'], demo: true })
    expect(findAlgorithm('product-ranking')?.stage.slug).toBe('crm')
    expect(read('crm/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it("demo: 11 lists × 6 rules, opens on Women's Bottoms and Lumoda's rule; cards and verdict from the scenario file; no script, no year", async () => {
    const { default: data } = await import('../src/data/scenarios/product-ranking.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [list, rule] = data.parameters
    expect([list.values.length, rule.values.length]).toEqual([11, 6])
    expect(Object.keys(data.results)).toEqual(list.values.flatMap((l) => rule.values.map((r) => `${l}|${r}`)))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(["Women's Bottoms", 'lumoda'])
    const LABEL: Record<string, string> = {
      clicks_100: 'Clicks per 100 list views',
      click_difference_pct: 'Click difference, against Lumoda (%)',
      top10_sales_pct: 'Share of units sold from the first 10 positions (%)',
      sized_clicks_100: 'Clicks on a size in stock, per 100 list views',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure].replace(/'/g, '&#39;')}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // Every card says over what it was measured, and that it shows no money.
      expect(verdict.note, key).toContain('The average of two years, the median of five separate click streams. The ranking does not move sales, so no money is shown.')
      expect(plain(part), key).not.toMatch(/\bMDL\d|\bTRY\b|lira/)
    }
    // Lumoda's own rule is the yardstick: its click difference is nil in every list.
    for (const l of list.values) expect(data.results[`${l}|lumoda`].summary.click_difference_pct, l).toBe(0)
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('crm', 'product-ranking')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Option ids stay out of the prose; so do dates, years and season codes. Nothing here is replenishment.
      expect(src.match(/\bMDL\d+\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b|replenish/gi), slug).toBeNull()
      // The cast take no gendered pronoun (owner's decision, 2026-12-06).
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
      // Dialogue is in double quotes, not behind a dash; no em dash anywhere.
      expect(src.match(/^[—–-] |—/gm), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[4]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
  })

  it('claims no money, names the price of reserving places, gives revenue its longer experiment and says what was added after the trials', () => {
    // No money: the ranking does not move sales in this data.
    expect(plain(read(`${ROOT_PATH}index.html`)).replace(/[‘’]/g, "'")).toContain('In Lumoda\'s data the ranking does not change sales. This series measures clicks and makes no claim about money')
    for (const slug of ARTICLES) expect(text(slug), slug).not.toMatch(/\bTRY\b|\blira\b/)
    const first = text('how-far-down-is-the-skirt')
    expect(first).toContain('The ten products on that page hardly change from one week to the next')
    const second = text('position-or-product')
    // The same position in both lists: the list itself makes no difference here, and that need not hold elsewhere.
    expect(second).toContain('In the category list they got 5.19 clicks per hundred impressions. In search, 5.20')
    expect(second).toContain('That need not be so for you')
    expect(second).toContain('It is as if the exam questions came out of the lecture notes')
    expect(second).toContain('So trust the method, not the numbers')
    const third = text('correcting-the-clicks')
    // The headline, over what it was measured, and the expectation that failed.
    expect(third).toContain('the list ordered by corrected interest gets 57.2% more clicks than Lumoda\'s. We played the same two years five times, and each time only the luck of the clicks changed')
    expect(third).toContain('Most of the gain does not come from the correction')
    expect(third).toContain('"It will come out worse than Lumoda\'s current list."')
    expect(third).toContain('Our expectation did not hold')
    expect(third).toContain('Raw clicks would have recognised the burgundy skirt too, but after close on two weeks')
    expect(third).toContain('We cannot say it will be so on every site')
    const fourth = text('where-does-a-new-product-go')
    // The price of reserving places is paid by the other products.
    expect(fourth).toContain('So who paid the price? The other products. Their clicks went down by 1.2%. Because what the new products brought was more than that, the total went up by 0.9%')
    expect(fourth).toContain('Had we reserved the first four positions the sums might have changed; we did not try that')
    expect(fourth).toContain('We had written that it would help the new product. It did not')
    expect(fourth).toContain('We did not try it at that scale, so we say "may", not "will"')
    expect(fourth).toContain('what it takes from the others is small')
    expect(fourth).not.toMatch(/harms? (nobody|no one)|at no cost/)
    const fifth = text('most-clicked-best-selling')
    // Basic is given with NOS; both rules start from the product's appeal.
    expect(fifth).toContain('In the Basic line, which the trousers belong to, 11.5; in the seasonal collection 5.9. But do not derive a rule')
    expect(fifth).toContain('in the NOS line, which stays on the shelf every season, it is 5.2')
    expect(fifth).toContain('Both rules start from the product\'s appeal, and then each adds its own sums on top')
    expect(fifth).toContain('may be peculiar to our data')
    expect(fifth).toContain('Whichever ranking we put in, sales do not change')
    expect(fifth).toContain('That is why we write no money in this series. The second measure is not a forecast, it is a precaution')
    // What was added after the trial, and what later still.
    expect(fifth).toContain('We had not written these two rows at the start. We added them when we saw, in the first two-month trial')
    expect(fifth).toContain('We did not change our headline. Our recommendation, though, looks at this table')
    expect(fifth).toContain('We tried that too, adding it after we had seen the two-month results of the others')
    expect(fifth).toContain('this was another trial we added afterwards')
    expect(fifth).toContain('It still did not catch up with interest × sales')
    // The recommendation is not the row that leads the table.
    expect(fifth).toContain('By the table, interest × sales is one step ahead')
    expect(fifth).toContain('under interest × sales new products get 11.9% fewer clicks')
    expect(fifth).toContain('We would start with the zip. The reason is not the table but how easy it is to explain')
    const last = text('how-success-is-measured')
    expect(last).toContain('What changed over the five runs was only the luck of the clicks. The customers, the products and the sales were the same every time, so we cannot count it as five separate shops')
    expect(last).toContain('If you saw no money in these articles, that is the reason')
    // Revenue per visit needs about twice the time; the table gives both.
    expect(last).toContain('The differences below are relative: a difference of 10% means eleven orders in place of ten')
    expect(last.replace(/\s/g, '')).toContain('10%0.71.55%3.06.12%18.638.01%74.5151.8')
    expect(last).toContain('Looking at revenue needs twice as long again')
    expect(last).toContain('An effect of 5% you will see within days. An effect of 1% takes months')
    expect(last).toContain('Leave it at least two full weeks')
    expect(last).toContain('Let the number you look at be revenue per visit, net of returns. Returns come late')
    expect(last).toContain('Then the visits of one person resemble one another, and the days in the table grow a little longer')
    // The confession, and that the recommendation is not the headline.
    expect(last).toContain('We added the zip and interest × sales after a two-month trial')
    expect(last).toContain('Later still, after seeing the trial results of all of them, we added two versions of the zip: one with raw clicks and one that looks at sizes')
    expect(last).toContain('We did not change the headline, that is, the measure of clicks and corrected interest. But our recommendation is not the method in the headline')
    expect(last).toContain('It came out 52.1% better')
    expect(last).toContain('If it loses, the best sellers needed to be high up after all; go back to the old list')
    expect(last).toContain('either the difference is too small to be seen in that time, or your customers buy because they know what they are looking for')
    expect(last).toContain('try interest × sales as well; it is better at weeding out the product whose sizes have gone')
    // What the measurement leaves out.
    expect(last).toContain('Do not expect to come this close to the ceiling on a real site')
    expect(last).toContain('In its first days the burgundy skirt had got most of its clicks from there')
  })
})

describe('the Lifetime Value series', () => {
  const ROOT_PATH = 'crm/lifetime-value/'
  /** The six articles of the series, in order. */
  const ARTICLES = [
    'the-big-bag',
    'what-is-a-customer-worth',
    'what-the-first-basket-says',
    'how-long-to-wait',
    'the-second-year',
    'how-success-is-measured',
  ]
  const TYPES = ['story', 'explainer', 'explainer', 'explainer', 'explainer', 'results']
  const source = (slug: string) => readFileSync(join(ARTICLE_ROOT, ROOT_PATH, `${slug}.mdx`), 'utf-8')
  const plain = (html: string) =>
    html.replace(/<style[\s\S]*?<\/style>/g, ' ').replace(/<[^>]+>/g, '').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/\s+/g, ' ')
  /** An article's text with the typographic quotes of the page written straight, so a sentence can be quoted here as typed. */
  const text = (slug: string) => plain(read(`${ROOT_PATH}${slug}/index.html`)).replace(/[“”]/g, '"').replace(/[‘’]/g, "'")

  it('the series is tied to its map id; the stage lists the series, the overview links to the demo', () => {
    const page = readFileSync(join(__dirname, '../src/content/series/crm/lifetime-value.md'), 'utf-8')
    const { content, data } = matter(page)
    expect(data).toMatchObject({ title: 'Lifetime Value', area: 'crm', algorithms: ['ltv'], demo: true })
    expect(findAlgorithm('ltv')?.stage.slug).toBe('crm')
    expect(read('crm/index.html')).toContain(`href="/${ROOT_PATH}"`)
    expect(read(`${ROOT_PATH}index.html`)).toContain(`href="/${ROOT_PATH}demo/"`)
    expect(content.trim()).toMatch(/^[^.]+\?/)
    // No date, year or season code on the page.
    expect(page.match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('demo: 6 baskets × 2 channels × 3 states, opens on a mid-price basket at full price; cards and verdict from the scenario file; no script, no year', async () => {
    const { default: data } = await import('../src/data/scenarios/lifetime-value.json')
    const { demoValue } = await import('../src/lib/demoFormat')
    const html = read(`${ROOT_PATH}demo/index.html`)
    const [basket, channel, status] = data.parameters
    expect([basket, channel, status].map((p) => p.values.length)).toEqual([6, 2, 3])
    expect(Object.keys(data.results)).toEqual(basket.values.flatMap((b) => channel.values.flatMap((c) => status.values.map((s) => `${b}|${c}|${s}`))))
    const checked = [...html.matchAll(/<input[^>]*\bchecked\b[^>]*>/g)].map(([x]) => x.match(/value="([^"]+)"/)![1])
    expect(checked).toEqual(['mid-full', 'store', 'new'])
    const LABEL: Record<string, string> = {
      remaining_mean_try: 'Remaining value, mean (TRY)',
      remaining_median_try: 'Remaining value, the median customer (TRY)',
      absent_pct: 'Did not come again (%)',
      top_fifth_pct: 'In the most valuable fifth (%)',
    }
    for (const [key, { summary, verdict }] of Object.entries(data.results)) {
      const start = html.indexOf(`<div class="demo-result" data-key="${key}"`)
      expect(start, key).toBeGreaterThan(-1)
      const next = html.indexOf('<div class="demo-result"', start + 1)
      const part = html.slice(start, next > -1 ? next : html.indexOf('<p class="demo-note">', start))
      expect(Object.keys(summary), key).toEqual(Object.keys(LABEL))
      for (const [measure, value] of Object.entries(summary)) {
        expect(part, `${key}: ${measure}`).toContain(`<dt>${LABEL[measure].replace(/'/g, '&#39;')}</dt><dd>${demoValue(measure, value)}</dd>`)
      }
      expect(plain(part), key).toContain(`${verdict.word}: ${verdict.name}. ${verdict.note}`)
      // Every card says what its remaining value covers; none says that a gift earns anything.
      expect(verdict.note, key).toMatch(/^(Remaining value is the contribution of the 364 days after the first day; the first basket is not in it\.|Here remaining value starts on day 91)/)
      expect(plain(part), key).not.toMatch(/\bMDL\d|\b(gift|candle|earn|gain)/i)
    }
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(plain(html.slice(html.indexOf('<div class="demo"'))).match(/\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b/g)).toBeNull()
  })

  it('the articles: all six published, in order and in place, in the words of the site', () => {
    expect(seriesOrder('crm', 'lifetime-value')).toEqual(ARTICLES)
    ARTICLES.forEach((slug, i) => {
      const data = articleData(`${ROOT_PATH}${slug}.mdx`)
      expect([data.status, data.order, data.type], slug).toEqual(['published', i + 1, TYPES[i]])
      const src = source(slug)
      expect((src.match(/<Lumtify\b/g) ?? []).length, slug).toBe(i === ARTICLES.length - 1 ? 1 : 0)
      // Option ids stay out of the prose; so do dates, years and season codes. Nothing here is replenishment.
      expect(src.match(/\bMDL\d+\b|\b(?:19|20)\d\d\b|\b(?:AW|SS)\d{2}\b|replenish/gi), slug).toBeNull()
      // The cast take no gendered pronoun (owner's decision, 2026-12-06).
      expect(src.match(/\b(he|she|his|her|him|hers|himself|herself)\b/gi), slug).toBeNull()
      // Dialogue is in double quotes, not behind a dash; no em dash anywhere.
      expect(src.match(/^[—–-] |—/gm), slug).toBeNull()
    })
    const overview = read(`${ROOT_PATH}index.html`)
    const spots = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(spots.every((spot) => spot > -1)).toBe(true)
    expect([...spots].sort((a, b) => a - b)).toEqual(spots)
    expect(read(`${ROOT_PATH}${ARTICLES[0]}/index.html`)).toContain('cast-box')
    expect(read(`${ROOT_PATH}${ARTICLES[2]}/index.html`)).toContain(`<a href="/${ROOT_PATH}demo/">`)
    // The two series this one leans on are linked where the Turkish edition links them.
    expect(read(`${ROOT_PATH}${ARTICLES[3]}/index.html`)).toContain('<a href="/crm/customer-churn/">')
    expect(read(`${ROOT_PATH}${ARTICLES[5]}/index.html`)).toContain('<a href="/crm/product-ranking/how-success-is-measured/">')
  })

  it('claims no gain from the gift, calls the costs assumptions, says which expectation failed and what was added after the results', () => {
    // No gain: the data has no gift. The list measures whom it reaches.
    expect(plain(read(`${ROOT_PATH}index.html`)).replace(/[‘’]/g, "'")).toContain('Lumoda\'s data has neither advertising spend nor a welcome gift. This series measures which customer leaves what; it does not measure what the gift changes')
    for (const slug of ARTICLES) expect(text(slug), slug).not.toMatch(/the (gift|candle|list|table) (earns|earned|gains|gained|brings in|brought in)\b/i)
    const first = text('the-big-bag')
    // The first day is set aside, and the two receipts are the two ends, picked.
    expect(first).toContain('The first day is set aside. Pars looks only at what they left in the year that followed')
    expect(first).toContain('left TRY 1,782 on average in the following year')
    expect(first).toContain('That money is in the till. It\'s in the till whether you hand over the candle or not')
    expect(first).toContain('I picked them. I took the two ends so the difference would show')
    expect(first).toContain('Some buy premium and never come again. Some start with a T-shirt and keep coming for years')
    expect(first).toContain('Lifetime value is the estimate, made today, of the profit a customer will leave from now on')
    const second = text('what-is-a-customer-worth')
    // The measure: contribution, one year, the first basket out and its returns in.
    expect(second).toContain('So the measure of this series is remaining value: the contribution the customer will leave in the year after the first day. The first basket is not in it')
    expect(second).toContain('The returns of the first basket, on the other hand, are inside the remaining value')
    expect(second).toContain('That customer left 2,227. About half the average')
    expect(second).toContain('On remaining value they draw: TRY 2,023 and TRY 2,000')
    expect(second).toContain('We know this from the hidden record; you have no such record')
    expect(second).toContain('At Lumoda prices do not rise in general, so we simply added up')
    const third = text('what-the-first-basket-says')
    // The fallacy, the headline, and what the money is not.
    expect(third).toContain('In Ece\'s comparison it is 0.44')
    expect(third).toContain('The same number falls to 0.07')
    expect(third).toContain('The table, though, reaches TRY 27.0 million more than Ece\'s list, which is 25.9%')
    expect(third).toContain('Do not read the money as "what we gained". The candle and the mug are part of the story; there is no gift in the data set. These customers left that money of their own accord. The table shows whom the gift goes to')
    // One question does nearly all of it; that row came after the results. The tree cannot be told from chance.
    expect(third).toContain('Taking the premium baskets first and ordering them by amount reaches nearly all the money the table reaches. The discount question adds very little to the list. We added this row after we had seen the results')
    expect(third).toContain('It added 2.2% on top of the table. The swing from week to week is bigger than that difference, so we cannot tell it from chance')
    expect(third).toContain('Two of those quarters are the very customers above; one is new')
    // A guess is called a guess; the returns of the first basket are in the target, and the lead without them is given.
    expect(third).toContain('We have a guess, and no record in our data that shows it')
    expect(third).toContain('In yours the trace may be fainter')
    expect(third).toContain('Had we not counted the returns of the first basket at all, the table would still be ahead, and the difference would come down to 22.6%')
    expect(third).toContain('We are not saying we are right about each person on the list, only that we are right more often than the draw and the big basket')
    // The discount is an observation about who came, not a cause; and the discounted customer is not worthless.
    expect(third).toContain('the difference in premium comes down to TRY 158. Nearly all of the difference comes not from what the discount does but from who the discounted basket belongs to')
    expect(third).toContain('The discount did not change them much; it showed us who they were')
    expect(third).toContain('Not worthless. Just not as much as the other')
    expect(third).toContain('Even so, it reaches less than half of what knowing the future would')
    const fourth = text('how-long-to-wait')
    // A week and a month cannot be told apart; three months costs; the gift's effect is not known.
    expect(fourth.replace(/\s/g, '')).toContain('Firstday31%131.0133.9Day731%136.7138.9Day3035%136.2142.3Day6042%124.6136.7Day9049%119.8128.0')
    expect(fourth).toContain('Waiting a week improves the list by 4.3%. Waiting a month, by 3.9%. We cannot say there is a real difference between the two')
    expect(fourth).toContain('The table that waits three months is 8.6% behind the one that does not wait at all')
    expect(fourth).toContain('Leaving aside the lists that know the future or the hidden record, this is the one that reaches the most money of all those we tried')
    expect(fourth).toContain('That is on the average. Look at the customers in the middle of each box and they are level, with the one who came back slightly ahead')
    expect(fourth).toContain('they may be the people for whom the gift is most likely to change something')
    expect(fourth).toContain('We say "may be" because we do not know. There is no gift in our data. We do not have a single row showing that a customer who has not come back will come back for a candle')
    const fifth = text('the-second-year')
    // The expectation that failed, the explanation that was wrong, and the fix that depends on the ruler.
    expect(fifth).toContain('The result is 1,845. Still 34% too high')
    expect(fifth).toContain('Before the run we had written that this would come out close to a classic customer model. It did not')
    expect(fifth).toContain('A nice explanation. We counted, and it is not true. The newcomers and the old customers came back at almost the same rate')
    expect(fifth).toContain('That 66% counts people, and we multiplied money by it')
    expect(fifth).toContain('Only 6% below what happened')
    expect(fifth).toContain('Looked at from calendar year to calendar year it comes to 54%. Multiply by that and the same sum falls 22% short')
    expect(fifth).toContain('But estimate money with a rate that counts people and your result will depend on the ruler')
    expect(fifth).toContain('That is 12% below what happened')
    expect(fifth).toContain('We added the third row after we had seen the results. With the other definition of the retention rate it would not look this good, so do not hand it first prize')
    expect(fifth).toContain('It came closer on these customers')
    // The best customers fall with everybody; the formula comes out low and gives no date.
    expect(fifth).toContain('Yet everybody halved')
    expect(fifth).toContain('In neither case do you know the campaign\'s share')
    expect(fifth).toContain('They left TRY 5,518 a head. They passed the money the formula calls "a whole lifetime" before three years were up, and they are still coming')
    expect(fifth).toContain('So the formula has come out low here')
    expect(fifth).toContain('measure the share of the money, not of the people')
    expect(fifth).toContain('We did not enter this in the contest')
    const last = text('how-success-is-measured')
    // No gift in the data; the costs and the gift's price are assumptions.
    expect(last).toContain('In Lumoda\'s data nobody was given a candle. The customers on the list left that money of their own accord. Would the gift have brought them more often? None of our tables says')
    expect(last).toContain('The costs are our assumption; Lumoda\'s advertising spend is not in the record')
    expect(last).toContain('This is the weakest link in the sum')
    expect(last.replace(/\s/g, '')).toContain('1002.9%40,686562005.8%10,171143008.7%4,5216')
    expect(last).toContain('A cheap gift needs only a small effect to pay for itself, and a small effect is hard to see')
    expect(last).toContain('The customer who leaves the most may not be the customer the gift moves the most')
    // The expectation that failed, what was added afterwards, and that the expectations were not blind.
    expect(last).toContain('All three held')
    expect(last).toContain('It did not. The first basket was in it, and on top of that the way we measured the retention rate changed the result a great deal. We understood both only after we had seen the results')
    expect(last).toContain('The sum that takes out the first basket, the list that looks only at premium and the sum that follows the first month\'s arrivals for close on three years were added afterwards')
    expect(last).toContain('These expectations were not blind. Before starting the series we made a small preliminary measurement on the same customers, and chose the six boxes after seeing it')
    expect(last).toContain('Even so it does not count as a clean test. The table\'s real test will be in your data')
    // The recommendation is one question; the six boxes only when the amount has to be written down too.
    expect(last).toContain('Ask the new customer\'s first receipt one question: did premium take the biggest share of the money? That is enough to choose the list')
    // The segment of a basket is the one that took the most money, which need not be most of it.
    expect(text('what-the-first-basket-says')).toContain('Which price segment took the most money: entry, mid or premium?')
    for (const slug of ARTICLES) expect(text(slug), slug).not.toMatch(/most of the money (go|went)/)
    expect(last).toContain('If you leave nobody out, you will never know')
    // What the measurement leaves out.
    expect(last).toContain('That the premium signal came out this strong is partly the work of the world we built. In yours the order may stay the same and the gaps may close')
    expect(last).toContain('The value of a customer who comes from a store is lower here than it really is')
  })
})

describe('a published series on the map', () => {
  // On the Turkish site these were written per series (block transfer, store
  // grouping, size and pack, markdown calendar, broken-size transfer, broken
  // sizes and slow-moving stock). Written once here, for every published
  // series.
  it('a published series is active on its phase map, its overview and articles are indexed', () => {
    const published = seriesList().filter((s) => s.published)
    expect(published.length).toBeGreaterThan(0)
    const sitemap = read('sitemap-0.xml')
    for (const s of published) {
      const { phase, stage } = findStage(s.area)!
      const map = read(`${phase.slug}/index.html`)
      expect(map, s.url).toContain(`href="/${stage.slug}/"`)
      expect(map, s.url).toContain(`href="${s.url}"`)
      expect(read(`${stage.slug}/index.html`), s.url).not.toContain(NOINDEX)
      expect(read(`${s.area}/${s.series}/index.html`), s.url).not.toContain(NOINDEX)
      for (const slug of seriesOrder(s.area, s.series)) {
        const data = articleData(`${s.area}/${s.series}/${slug}.mdx`)
        if (data.status === 'draft') continue
        expect(sitemap, slug).toContain(`${s.url}${slug}/`)
      }
    }
  })
})

describe('the two broken-size series', () => {
  // The Turkish site's checks for kiriklik-transferi and kiriklik-atil-stok,
  // beyond what every published series gets above.
  const ROOT_PATH = 'transfer/broken-size-transfer/'
  const ARTICLES = [
    'the-sizes-left-behind',
    'how-the-decision-is-made',
    'the-experts-rule',
    'sales-potential',
    'building-the-transfer',
    'how-success-is-measured',
  ]

  it('the transfer overview lists its six articles in order', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all six').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
  })

  it('the story opens with the cast, the dial is in the fifth article, the bridge only at the end', () => {
    expect(read(ROOT_PATH + 'the-sizes-left-behind/index.html')).toContain('cast-box')
    expect(read(ROOT_PATH + 'building-the-transfer/index.html')).toContain('Net difference (TRY m)')
    const last = read(ROOT_PATH + 'how-success-is-measured/index.html')
    expect(last.split('lumtify-bridge').length - 1, 'the bridge exactly once').toBe(1)
    const start = last.indexOf('lumtify-bridge')
    const bridge = last.slice(start, last.indexOf('</aside>', start))
    expect(bridge).toContain('a missing size does not lower the sales of the remaining')
    expect(bridge).toContain('sending store')
    expect(bridge).not.toContain('donor')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    expect(last).toContain('This world has no display effect')
    for (const slug of ARTICLES.slice(0, -1)) {
      expect(read(`${ROOT_PATH}${slug}/index.html`), slug).not.toContain('lumtify-bridge')
    }
  })

  it('the concept series is published with two explainers, no story and no results article', () => {
    const overview = read('business-intelligence/broken-sizes-and-slow-moving-stock/index.html')
    expect(overview).not.toContain(NOINDEX)
    for (const slug of ['what-is-a-broken-size', 'what-is-slow-moving-stock']) {
      const url = `/business-intelligence/broken-sizes-and-slow-moving-stock/${slug}/`
      expect(overview, slug).toContain(`href="${url}"`)
      expect(read(`business-intelligence/broken-sizes-and-slow-moving-stock/${slug}/index.html`), slug).not.toContain(NOINDEX)
      expect(read('sitemap-0.xml'), slug).toContain(url)
    }
    // Block transfer's note on its narrow definition links to the general one
    // (the Turkish ruling R-PF2).
    expect(read('transfer/block-transfer/how-the-decision-is-made/index.html')).toContain(
      'href="/business-intelligence/broken-sizes-and-slow-moving-stock/what-is-a-broken-size/"',
    )
  })
})

describe('the algorithm success series', () => {
  // The Turkish site checks this series' numbers in algoritmaBasari.test.ts
  // (here algorithmSuccess.test.ts) and its bridge in the bridge list below.
  // These checks are this edition's: the order, the cast, the bridge's own
  // paragraphs, and a link to each series it quotes.
  const ROOT_PATH = 'business-intelligence/algorithm-success/'
  const ARTICLES = ['everyone-won', 'successful-by-what-measure', 'without-a-referee']

  it('the overview lists its three articles in order', () => {
    const overview = read(ROOT_PATH + 'index.html')
    const places = ARTICLES.map((slug) => overview.indexOf(`href="/${ROOT_PATH}${slug}/"`))
    expect(places.every((p) => p > -1), 'the overview links to all three').toBe(true)
    expect([...places].sort((a, b) => a - b), 'in reading order').toEqual(places)
  })

  it("the story opens with the cast, the bridge is in the last article with the series' own paragraphs", () => {
    expect(read(ROOT_PATH + 'everyone-won/index.html')).toContain('cast-box')
    const last = read(ROOT_PATH + 'without-a-referee/index.html')
    const start = last.indexOf('lumtify-bridge')
    const bridge = last.slice(start, last.indexOf('</aside>', start))
    expect(bridge).toContain('built in a synthetic chain so that they')
    expect(bridge).toContain('Let Us Make Trade Intelligent For You')
    expect(bridge).toContain('builds the control group and the backward')
    expect(bridge).not.toContain("carrier's tariff")
  })

  it('the results table links to each series it quotes', () => {
    const html = read(ROOT_PATH + 'without-a-referee/index.html')
    for (const href of [
      '/business-intelligence/lost-sales/three-methods-one-referee/',
      '/transfer/block-transfer/how-success-is-measured/',
      '/transfer/broken-size-transfer/how-success-is-measured/',
      '/rpt/repeat-order/the-rpt-has-arrived/',
      '/replenishment/warehouse-to-store/how-success-is-measured/',
      '/allocation/initial-allocation/how-success-is-measured/',
      '/store-clustering/store-grouping/how-success-is-measured/',
      '/assortment/size-and-pack/how-success-is-measured/',
      '/markdown/markdown-calendar/how-success-is-measured/',
      '/range-plan/life-cycle-curve/how-success-is-measured/',
    ]) {
      expect(html, href).toContain(`href="${href}"`)
    }
  })
})

describe('area page', () => {
  it('an area with series lists them', () => {
    expect(read('transfer/index.html')).toContain('href="/transfer/block-transfer/"')
  })

  it('opens with the definition paragraph', () => {
    // A page that opens with a story does not get quoted (main spec §9).
    for (const { id } of areaEntries()) {
      const html = read(`${id}/index.html`)
      const h1 = html.indexOf('<h1>')
      expect(h1, id).toBeGreaterThan(-1)
      expect(html.indexOf('<p', h1), id).toBe(html.indexOf('<p class="definition">', h1))
    }
    const transfer = read('transfer/index.html')
    expect(transfer.slice(transfer.indexOf('<main'))).toMatch(/A transfer is the decision to move/)
  })

  // On the Turkish site this test once looked for `<pre` only on the transfer
  // page, whose text had no code block: it could never fail. The rule is now
  // enforced in the build validation (src/lib/validate.ts, tests/validate.test.ts);
  // here only the result is checked, on every area page.
  it('no area page contains code', () => {
    for (const { id } of areaEntries()) {
      expect(read(`${id}/index.html`), id).not.toContain('<pre')
    }
  })

  it('a standalone area lists its articles', () => {
    const standalone = articleSources().filter((s) => s.split('/').length === 2)
    expect(standalone.length).toBeGreaterThan(0)
    for (const source of standalone) {
      const [area, file] = source.split('/')
      expect(read(`${area}/index.html`), source).toContain(`href="/${area}/${file.slice(0, -'.mdx'.length)}/"`)
    }
  })
})

describe('home page', () => {
  it('opens with the definition paragraph', () => {
    expect(read('index.html')).toMatch(/<p class="definition">Retail analytics is /)
  })

  it('marks the site name as a WebSite', () => {
    // Google reads the site name in search results from the home page's WebSite
    // record; without one it prints the domain or a name it guesses.
    const records = [...read('index.html').matchAll(
      /<script type="application\/ld\+json">(.*?)<\/script>/g,
    )].map((m) => JSON.parse(m[1]))
    const site = records.find((r) => r['@type'] === 'WebSite')
    expect(site).toMatchObject({
      name: 'Retail Analytics Lab',
      alternateName: 'retailanalyticslab.com',
      url: `${SITE}/`,
      inLanguage: 'en-GB',
    })
  })

  it("introduces Lumoda with the published dataset's store count", () => {
    // The dataset page says 84 stores and an online channel; the Turkish home
    // page once gave v1's 25 stores.
    const html = read('index.html')
    expect(html).not.toMatch(/25 stores/)
    expect(html).toMatch(/84\s+stores/)
  })

  it('the WebSite record is on the home page only', () => {
    // Google reads the record only on the home page; repeating it elsewhere is noise.
    for (const { path, html } of allPages()) {
      if (path === 'index.html') continue
      expect(html, path).not.toContain('"@type":"WebSite"')
    }
  })

  it('has no feed or latest-articles section', () => {
    expect(read('index.html')).not.toMatch(/latest articles|recent posts|newest|recently published/i)
  })

  it('links to the "What is retail analytics?" article under the definition', () => {
    // Besides the shelf list there is a link right under the definition: a
    // searcher landing on the home page finds the full definition on the first
    // screen.
    const html = read('index.html')
    const intro = html.slice(html.indexOf('<main'), html.indexOf('id="map"'))
    expect(intro).toContain(`href="/foundations/${WHAT_IS}/"`)
  })
})

describe('dataset page', () => {
  it('is marked as a Dataset', () => {
    // Competitors publish no data; this markup sets the site apart.
    expect(read('dataset/index.html')).toContain('"@type":"Dataset"')
  })

  it("lists v4's tables under their English names", () => {
    const html = read('dataset/index.html')
    for (const table of [
      'store', 'store_event', 'product', 'pack', 'supplier', 'season', 'calendar',
      'promotion', 'mfp_plan', 'range_plan', 'store_plan', 'purchase_order',
      'quality_control', 'sales', 'price', 'stock', 'dc_stock', 'shipment',
      'customer', 'receipt', 'receipt_line', 'online_list_daily', 'online_event', 'review',
    ]) {
      expect(html, table).toContain(`<code>${table}</code>`)
    }
  })

  it('does not list lost sales as a table', () => {
    // v4 does not publish lost sales; estimating them is the lost sales series' job.
    expect(read('dataset/index.html')).not.toContain('lost_sales')
  })

  it('links only to files that exist: the v4 release, and the English build', () => {
    // Files with English names are not published yet (phase 5); every download
    // link points at the Turkish release's v4 files.
    const html = read('dataset/index.html')
    expect(html).toContain('releases/tag/veri-v4')
    const downloads = [...html.matchAll(/href="([^"]*\/releases\/download\/[^"]*)"/g)].map(([, url]) => url)
    expect(downloads.length).toBeGreaterThan(0)
    for (const url of downloads) {
      expect(url).toMatch(/^https:\/\/github\.com\/lumtify-ai\/perakendeanalitigi\/releases\/download\/veri-v4\//)
    }
    expect(html).toContain('python -m retail_lab_data.build_tr')
    expect(html).toContain('python -m retail_lab_data.relabel')
  })

  it('announces all three formats', () => {
    const html = read('dataset/index.html')
    expect(html).toContain('CSV')
    expect(html).toContain('Parquet')
    expect(html).toContain('DuckDB')
  })
})

describe('name of stage 13', () => {
  it("the map names stage 13 'Business intelligence and analytics'", () => {
    const stage = MAP.flatMap((phase) => phase.stages).find((s) => s.no === 13)!
    expect(stage.name).toBe('Business intelligence and analytics')
    expect(stage.slug).toBe('business-intelligence')
  })

  it('the home page and the phase page print the name', () => {
    for (const path of ['index.html', 'other-processes/index.html']) {
      expect(read(path), path).toContain('Business intelligence and analytics')
    }
  })
})

describe('demo', () => {
  // The Turkish site's checks, on its block-transfer demo and its other demos.
  // English paths, keys and labels; the scenario keys are the ones in
  // src/lib/demoFormat.ts and Demo.astro. Block transfer's two scenarios
  // (block-transfer, transfer-profit) and warehouse to store's are ported; the
  // checks on the other series' demos stay skipped until their scenario files
  // arrive.
  const BLOCK = 'transfer/block-transfer/demo/index.html'
  const WAREHOUSE = 'replenishment/warehouse-to-store/demo/index.html'
  const product = (data: ReturnType<typeof readScenario>) =>
    data.parameters.reduce((p, parameter) => p * parameter.values.length, 1)

  it('the demo page is built and every combination is ready in the HTML', () => {
    // No server; the page always opens instantly.
    const html = read(BLOCK)
    expect(html).toContain('data-key="6|0|greedy"')
    expect(html).toContain('data-key="26|14|mip"')
    expect(html).toContain('type="radio"')
  })

  it('the scenario file stays within budget and keeps the contract', () => {
    // The number of combinations grows multiplicatively; the limit is file size.
    expect(statSync(join(ROOT, 'src/data/scenarios/block-transfer.json')).size).toBeLessThan(500 * 1024)
    // Every scenario file present, so each series' file is checked as it is
    // ported (Turkish: blok-transfer, magaza-gruplama, beden-paket,
    // indirim-takvimi, transfer-getirisi).
    const present = readdirSync(join(ROOT, 'src/data/scenarios')).map((name) => name.replace(/\.json$/, ''))
    expect(present).toEqual(
      expect.arrayContaining([
        'block-transfer',
        'transfer-profit',
        'warehouse-to-store',
        'store-grouping',
        'initial-allocation',
        'broken-size-transfer',
        'life-cycle-curve',
        'size-and-pack',
        'markdown-calendar',
        'sku-rationalisation',
      ]),
    )
    expect(statSync(join(ROOT, 'src/data/scenarios/warehouse-to-store.json')).size).toBeLessThan(500 * 1024)
    expect(statSync(join(ROOT, 'src/data/scenarios/store-grouping.json')).size).toBeLessThan(500 * 1024)
    for (const series of present) {
      const data = readScenario(series)
      expect(Array.isArray(data.parameters), series).toBe(true)
      expect(Object.keys(data.results).length, series).toBe(product(data))
    }
  })

  it('result visibility is generated in pure CSS with :has(), not a script', () => {
    // Instead of the hidden attribute, a <style> block generated at build time
    // opens the [data-key] block matching the selected radio combination.
    const html = read(BLOCK)
    expect(html).toContain('<style')
    expect(html).toContain(':has(')
    // The `hidden` ATTRIBUTE is looked for, not the substring: `aria-hidden` is
    // an accessibility note and has nothing to do with visibility.
    expect(html).not.toMatch(/\shidden(=|>|\s)/)
    expect(html).not.toMatch(SCRIPT_PATTERN)
    expect(html).toContain('@supports not selector(:has(*))')
  })

  it('the number of generated rules equals the number of combinations', () => {
    const data = readScenario('block-transfer')
    const style = read(BLOCK).match(/<style[^>]*>([\s\S]*?)<\/style>/)
    expect(style).not.toBeNull()
    const rules = (style![1].match(/\[data-key="[^"]+"\]\s*\{\s*display:\s*block\s*\}/g) ?? []).length
    expect(rules).toBe(product(data))
  })

  it('the receiving-store cap shows "off" with its label, and lost sales captured is on screen', () => {
    // A raw "0" tells the reader nothing; the first notch of the dial is the
    // published reference scenario and has a name (glossary/library.tsv:
    // kapalı → off). Why a bad combination is bad does not show in net gain; it
    // shows only in this measure.
    const html = read(BLOCK)
    expect(html).toContain('<span>off</span>')
    expect(html).toContain('Lost sales captured')
    expect(html).not.toContain('lost_sales_captured_pct')
  })

  it('every measure of every scenario has a label in Demo.astro', () => {
    // Without a label the component prints the raw key; the reader sees 'net_profit_try'.
    const source = readFileSync(join(ROOT, 'src/components/Demo.astro'), 'utf8')
    for (const name of readdirSync(join(ROOT, 'src/data/scenarios'))) {
      const data = readScenario(name.replace(/\.json$/, ''))
      const first = Object.keys(data.results)[0]
      for (const measure of Object.keys(data.results[first].summary)) {
        expect(source, `${name}: ${measure}`).toContain(`${measure}:`)
      }
    }
  })

  it('warehouse to store: every combination ready, labelled cards and dial, no raw key', () => {
    // The dial: DC buy × need calculation × loose picking cap, 27 combinations
    // (the Turkish depodan-magazaya scenario, names through glossary/library.tsv:
    // wts_scenario, wts_value, measure). The card values are the report's DEMO
    // section: 100|rule|loose prints 66.4% availability and TRY 9,726,090.
    const data = readScenario('warehouse-to-store')
    expect(product(data)).toBe(27)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual([
      'availability',
      'broken_pair_share_pct',
      'closing_store_stock',
      'days_to_sale',
      'lost_sales_rate',
      'picking_cost_try',
    ])
    const html = read(WAREHOUSE)
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const label of [
      'Availability (%)',
      'Lost sales (%)',
      'Days to sale',
      'Closing store stock',
      'Picking cost (TRY)',
      'Broken share of stocked pairs (%)',
    ]) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    for (const legend of ['DC buy (% of the demand forecast)', 'Need calculation', 'Loose picking cap']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ['rule-based', 'LightGBM + rule floor', 'LightGBM only', 'unconstrained', 'tight']) {
      expect(html, value).toContain(`<span>${value}</span>`)
    }
    const card = excerpt(html, 'class="demo-result" data-key="100|rule|loose"', '</dl>')
    for (const value of ['66.4', '37.2', '5.8', '320,962', '9,726,090', '78.1']) {
      expect(card, value).toContain(`<dd>${value}</dd>`)
    }
    expect(read('replenishment/warehouse-to-store/index.html')).toContain('href="/replenishment/warehouse-to-store/demo/"')
  })

  it('initial allocation: every combination ready, labelled cards and dial, no raw key', () => {
    // The dial: share source × share held back, 12 combinations (the Turkish
    // ilk-sevkiyat scenario, names through glossary/library.tsv: ia_key, ia_arm,
    // ia_run, measure). The card values are the Turkish report's DEMO section:
    // forecast|0 (tahmin|0) prints 70.4% availability and 363,599 replenishment
    // units; full-price STR keeps its whole-number print (54.0 → 54).
    expect(readdirSync(join(ROOT, 'src/data/scenarios'))).toContain('initial-allocation.json')
    expect(statSync(join(ROOT, 'src/data/scenarios/initial-allocation.json')).size).toBeLessThan(500 * 1024)
    const data = readScenario('initial-allocation')
    expect(product(data)).toBe(12)
    expect(Object.keys(data.results).length).toBe(12)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual([
      'availability',
      'end_of_season_left_pct',
      'full_price_str',
      'lost_sales_rate',
      'replenishment_units',
    ])
    const html = read('allocation/initial-allocation/demo/index.html')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const label of [
      'Availability (%)',
      'Full-price STR (%)',
      'Left at end of season (%)',
      'Lost sales (%)',
      'Replenishment (units)',
    ]) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    for (const legend of ['Share source of the initial allocation', 'Share held back in the warehouse']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ['plan share (Lumoda)', 'equal for every store', 'LightGBM forecast', '0%', '15%', '30%']) {
      expect(html, value).toContain(`<span>${value}</span>`)
    }
    const card = excerpt(html, 'class="demo-result" data-key="forecast|0"', '</dl>')
    for (const value of ['70.4', '54', '17.7', '33.3', '363,599']) {
      expect(card, value).toContain(`<dd>${value}</dd>`)
    }
    expect(read('allocation/initial-allocation/index.html')).toContain('href="/allocation/initial-allocation/demo/"')
  })

  it('store grouping: every combination ready, labelled cards and dial, no raw key', () => {
    // The dial: feature set × number of clusters, 15 combinations (the Turkish
    // magaza-gruplama scenario, names through glossary/library.tsv: sc_key,
    // measure). The card values are the report's DEMO section: S1|5, the
    // recommendation, prints ARI 1.000, stability 0.851, 7 stores, silhouette 0.308.
    const data = readScenario('store-grouping')
    expect(product(data)).toBe(15)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual(['referee_ari', 'silhouette', 'smallest_cluster', 'stability'])
    const html = read('store-clustering/store-grouping/demo/index.html')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const label of ['Agreement with the referee, ARI', 'Stability', 'Smallest cluster', 'Silhouette']) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    for (const legend of ['Feature set', 'Number of clusters']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ['sales mix', 'assortment-adjusted mix + size + season', '5 clusters']) {
      expect(html, value).toContain(`<span>${value}</span>`)
    }
    const card = excerpt(html, 'class="demo-result" data-key="S1|5"', '</dl>')
    for (const value of ['1.000', '0.851', '7', '0.308']) {
      expect(card, value).toContain(`<dd>${value}</dd>`)
    }
    expect(read('store-clustering/store-grouping/index.html')).toContain('href="/store-clustering/store-grouping/demo/"')
  })

  it('broken-size transfer: every combination ready, labelled cards and dial, no raw key', () => {
    // The dial: arm × cost package × season, 27 combinations (the Turkish
    // kiriklik-transferi scenario, names through glossary/library.tsv:
    // bs_scenario, bs_value, measure). The card values are the report's DEMO
    // section: the rule at high cost over both seasons prints a net of −0.2
    // (TRY m), −53 broken sizes, 97.8% received units sold and 17.8% true
    // incremental sales; the free optimisation at medium cost +2.4 and −272.
    expect(readdirSync(join(ROOT, 'src/data/scenarios'))).toContain('broken-size-transfer.json')
    expect(statSync(join(ROOT, 'src/data/scenarios/broken-size-transfer.json')).size).toBeLessThan(500 * 1024)
    const data = readScenario('broken-size-transfer')
    expect(product(data)).toBe(27)
    expect(Object.keys(data.results).length).toBe(27)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual([
      'broken_size_gap',
      'incremental_sales_pct',
      'net_gap_mtry',
      'received_sold_pct',
    ])
    const html = read('transfer/broken-size-transfer/demo/index.html')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const label of [
      'Net difference (TRY m)',
      'Change in broken sizes',
      'Received units sold (%)',
      'True incremental sales (%)',
    ]) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    for (const legend of ['Decision rule', 'Transfer cost', 'Season']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ["the expert's rule", 'optimisation, sets completed', 'optimisation, free', 'medium cost', 'both seasons']) {
      expect(html, value).toContain(`<span>${escapeHtml(value)}</span>`)
    }
    const rule = excerpt(html, 'class="demo-result" data-key="rule|high|total"', '</dl>')
    for (const value of ['-0.2', '-53', '97.8', '17.8']) {
      expect(rule, value).toContain(`<dd>${value}</dd>`)
    }
    const free = excerpt(html, 'class="demo-result" data-key="opt|medium|total"', '</dl>')
    for (const value of ['2.4', '-272', '95.4', '60.9']) {
      expect(free, value).toContain(`<dd>${value}</dd>`)
    }
    // The rule at medium cost in summer is −0.0 in the file; the card prints 0.0.
    expect(excerpt(html, 'class="demo-result" data-key="rule|medium|summer"', '</dl>')).toContain('<dd>0.0</dd>')
    expect(read('transfer/broken-size-transfer/index.html')).toContain('href="/transfer/broken-size-transfer/demo/"')
  })

  it("size and pack: labelled cards, values with the report's decimals, every combination ready", () => {
    // The dial: number of pack types × pack size, 10 combinations (the Turkish
    // beden-koli scenario, names through glossary/library.tsv: sp_scenario,
    // sp_value, measure). The cards (first-four-week availability, size-loss
    // share and broken size sets, and the season's gross profit) get their
    // labels from LABELS in Demo.astro and their decimals from demoFormat.ts;
    // the report prints these as 96.5% and 535,940,376 (one type, 7 units).
    expect(statSync(join(ROOT, 'src/data/scenarios/size-and-pack.json')).size).toBeLessThan(500 * 1024)
    const data = readScenario('size-and-pack')
    expect(product(data)).toBe(10)
    expect(Object.keys(data.results).length).toBe(10)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual([
      'availability_first4',
      'broken_pair_share_pct_first4',
      'gross_profit_try',
      'size_loss_share_first4',
    ])
    const html = read('assortment/size-and-pack/demo/index.html')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const label of [
      'Availability, first 4 weeks (%)',
      'Lost sales from missing sizes, first 4 weeks (%)',
      'Broken size sets, first 4 weeks (%)',
      'Gross profit (TRY)',
    ]) {
      expect(html, label).toContain(`<dt>${label}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    for (const legend of ['Number of pack types', 'Pack size']) {
      expect(html, legend).toContain(`<legend>${legend}</legend>`)
    }
    for (const value of ['1 pack type', '4 pack types', 'Store-specific pack', '7-unit pack', '12-unit pack']) {
      expect(html, value).toContain(`<span>${escapeHtml(value)}</span>`)
    }
    const card = excerpt(html, 'data-key="1|7"', '</dl>')
    for (const value of ['96.5', '58.4', '2.2', '535,940,376']) {
      expect(card, value).toContain(`<dd>${value}</dd>`)
    }
    // Two types with 7 units, the series' headline arm: 96.64%, 56.48%, 1.89%
    // and TRY 540,277,650 in the report, one decimal on the card.
    const two = excerpt(html, 'class="demo-result" data-key="2|7"', '</dl>')
    for (const value of ['96.6', '56.5', '1.9', '540,277,650']) {
      expect(two, value).toContain(`<dd>${value}</dd>`)
    }
    expect(read('assortment/size-and-pack/index.html')).toContain('href="/assortment/size-and-pack/demo/"')
  })

  it('markdown calendar: labelled cards, one decimal for money and units, no minus zero, every combination ready', () => {
    // The dial: decision rule × season, 18 combinations (the Turkish
    // indirim-takvimi scenario, names through glossary/library.tsv). The cards
    // (contribution gap, dead stock, markdown cost, full-price and
    // end-of-season STR) get their labels from LABELS in Demo.astro; a missing
    // label would show the reader 'dead_stock_k'.
    expect(statSync(join(ROOT, 'src/data/scenarios/markdown-calendar.json')).size).toBeLessThan(500 * 1024)
    const data = readScenario('markdown-calendar')
    expect(product(data)).toBe(18)
    expect(Object.keys(data.results).length).toBe(18)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    expect([...measures].sort()).toEqual(['contribution_gap_mtry', 'dead_stock_k', 'end_str', 'fp_str', 'markdown_mtry'])
    const html = read('markdown/markdown-calendar/demo/index.html')
    for (const label of [
      "Contribution vs Lumoda's own (TRY m)",
      'Dead stock (000 units)',
      'Markdown cost (TRY m)',
      'Full-price STR (%)',
      'End-of-season STR (%)',
    ]) {
      expect(html, label).toContain(`<dt>${label.replace("'", '&#39;')}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    // The values change with every FULL run; what is checked is the format:
    // one digit after the point and no "-0.0" (the contribution gap is zero on
    // Lumoda's own card).
    for (const label of ['Dead stock (000 units)', 'Markdown cost (TRY m)', 'Full-price STR (%)', 'End-of-season STR (%)']) {
      const values = html
        .split(`<dt>${label}</dt><dd>`)
        .slice(1)
        .map((part) => part.slice(0, part.indexOf('</dd>')))
      expect(values.length, label).toBeGreaterThan(0)
      for (const value of values) expect(value, label).toMatch(/^-?\d{1,3}(,\d{3})*\.\d$/)
    }
    expect(html).not.toContain('<dd>-0.0</dd>')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const legend of ['Decision rule', 'Season']) expect(html, legend).toContain(`<legend>${legend}</legend>`)
    for (const value of ["Lumoda's rule", 'coverage rule', 'optimisation, free', 'both seasons']) {
      expect(html, value).toContain(`<span>${escapeHtml(value)}</span>`)
    }
    expect(read('markdown/markdown-calendar/index.html')).toContain('href="/markdown/markdown-calendar/demo/"')
  })

  it('narrowing the collection: every combination ready, labelled cards and dial, two decimals, no raw key', () => {
    // The dial: arm × season, 10 combinations (the Turkish sku-rasyonalizasyonu
    // scenario, names through glossary/library.tsv: sr_scenario, sr_value,
    // measure). The cards get their labels from LABELS in Demo.astro; a missing
    // label would show the reader 'cut_plan_units'.
    expect(statSync(join(ROOT, 'src/data/scenarios/sku-rationalisation.json')).size).toBeLessThan(500 * 1024)
    const data = readScenario('sku-rationalisation')
    expect(product(data)).toBe(10)
    expect(Object.keys(data.results).length).toBe(10)
    const measures = Object.keys(data.results[Object.keys(data.results)[0]].summary)
    const html = read('collection/sku-rationalisation/demo/index.html')
    for (const label of [
      'Options cut',
      'Options carried',
      "Cut options' plan (units)",
      'Demand for the cut options (units)',
      'Demand moved to a neighbouring option (units)',
      'Demand lost (units)',
      'Subcategory contribution vs Lumoda (TRY m)',
    ]) {
      expect(html, label).toContain(`<dt>${label.replace("'", '&#39;')}</dt>`)
    }
    for (const measure of measures) expect(html, measure).not.toContain(`<dt>${measure}</dt>`)
    const gaps = html
      .split('<dt>Subcategory contribution vs Lumoda (TRY m)</dt><dd>')
      .slice(1)
      .map((part) => part.slice(0, part.indexOf('</dd>')))
    expect(gaps.length).toBeGreaterThan(0)
    for (const value of gaps) expect(value).toMatch(/^-?\d+\.\d{2}$/)
    expect(gaps).toContain('-0.56')
    expect(gaps).toContain('-0.25')
    expect(html).not.toContain('<dd>-0.00</dd>')
    for (const key of Object.keys(data.results)) expect(html, key).toContain(`data-key="${key}"`)
    for (const legend of ['Method in the Scarf options', 'Season']) expect(html, legend).toContain(`<legend>${legend}</legend>`)
    expect(html).toContain('winter season')
    expect(html).not.toMatch(/(?:AW|SS)\d{2}/)
    expect(read('collection/sku-rationalisation/index.html')).toContain('href="/collection/sku-rationalisation/demo/"')
  })

  it('the demo is embedded in its results article, its style compiled inside the article', () => {
    // Design doc §5: term, cast and demo use the same pattern — one source, a
    // second view. The demo completes the pattern. Block transfer embeds its
    // series demo in its results article and the transfer-profit demo in the
    // article that measures a transfer's success (as the Turkish site does);
    // warehouse to store embeds its dial in its last article, which measures
    // success; not every results article has a demo (RPT's has none), so the
    // pages are named.
    for (const path of [
      'transfer/block-transfer/results/index.html',
      'transfer/block-transfer/how-success-is-measured/index.html',
      'replenishment/warehouse-to-store/how-success-is-measured/index.html',
      'allocation/initial-allocation/how-success-is-measured/index.html',
      'transfer/broken-size-transfer/building-the-transfer/index.html',
      'range-plan/life-cycle-curve/how-success-is-measured/index.html',
      'assortment/size-and-pack/how-success-is-measured/index.html',
      'markdown/markdown-calendar/building-the-calendar/index.html',
      'collection/sku-rationalisation/how-success-is-measured/index.html',
    ]) {
      const html = read(path)
      const article = html.slice(html.indexOf('<article'), html.indexOf('</article>'))
      expect(article, path).toContain('<style')
      expect(article, path).toContain(':has(')
      expect(article, path).toContain('demo-results')
      expect(html, path).not.toMatch(SCRIPT_PATTERN)
    }
    expect(read('transfer/block-transfer/results/index.html')).toContain('data-key="6|0|greedy"')
    expect(read('transfer/block-transfer/how-success-is-measured/index.html')).toContain('data-key="15|10|low"')
    expect(read('replenishment/warehouse-to-store/how-success-is-measured/index.html')).toContain('data-key="40|rule|unconstrained"')
    // Initial allocation embeds its dial in its last article, as the Turkish site does.
    expect(read('allocation/initial-allocation/how-success-is-measured/index.html')).toContain('data-key="lumoda|0"')
    // Broken-size transfer embeds its dial in the fifth article, which builds the
    // optimisation, as the Turkish site does (transferi-kurmak).
    expect(read('transfer/broken-size-transfer/building-the-transfer/index.html')).toContain('data-key="rule|low|winter"')
    // Life-cycle curve embeds its dial in its last article, which measures
    // success, as the Turkish site does (basari-nasil-olculur).
    expect(read('range-plan/life-cycle-curve/how-success-is-measured/index.html')).toContain('data-key="E1|winter"')
    // Size and pack embeds its dial in its last article, which measures
    // success, as the Turkish site does (basari-nasil-olculur).
    expect(read('assortment/size-and-pack/how-success-is-measured/index.html')).toContain('data-key="2|7"')
    // The markdown calendar embeds its dial in the fifth article, which builds
    // the calendar, as the Turkish site does (takvimi-kurmak).
    expect(read('markdown/markdown-calendar/building-the-calendar/index.html')).toContain('data-key="rule|total"')
    // Narrowing the collection embeds its dial in its last article, which
    // measures success, as the Turkish site does (basari-nasil-olculur).
    expect(read('collection/sku-rationalisation/how-success-is-measured/index.html')).toContain('data-key="lumoda|winter"')
  })

  it('the breadcrumb trail of a demo page starts with the phase', () => {
    const html = read(BLOCK)
    const start = html.indexOf('class="breadcrumbs"')
    const trail = html.slice(start, html.indexOf('</nav>', start))
    const order = ['href="/in-season/"', 'In-season', 'href="/transfer/"', 'href="/transfer/block-transfer/"', 'Demo']
    const positions = order.map((part) => trail.indexOf(part))
    expect(positions.every((p) => p > -1), positions.join(',')).toBe(true)
    expect([...positions].sort((a, b) => a - b)).toEqual(positions)
  })
})

describe('deployment', () => {
  it('the sitemap is built', () => {
    expect(existsSync(DIST + 'sitemap-index.xml')).toBe(true)
  })

  it('robots.txt points at the sitemap', () => {
    expect(read('robots.txt')).toContain(`Sitemap: ${SITE}/sitemap-index.xml`)
  })
})

describe('site-wide promises', () => {
  it('the crawler finds every built page', () => {
    // The site-wide tests below would pass silently on an empty list; this
    // keeps them out of a vacuum.
    const pages = allPages().map(({ path }) => path)
    expect(pages.length).toBeGreaterThanOrEqual(15)
    expect(pages).toContain('index.html')
    expect(pages).toContain('glossary/index.html')
    expect(pages).toContain('transfer/block-transfer/index.html')
  })

  it('no word runs into a link or inline element, or into the text after it', () => {
    // Astro's HTML compression drops a line break that touches an inline
    // element in a template, so "dataset:\n<a>Lumoda</a>" rendered as
    // "dataset:Lumoda" (also on the Turkish site, found 2026-12-04). In .astro
    // files, break lines between plain words, never next to a tag.
    const glued = /[\p{L}\p{N}:,;.)]<(a|code|strong|em)[\s>]|<\/(a|code|strong|em)>[\p{L}\p{N}(]/u
    const offenders = allPages()
      .filter(({ html }) => glued.test(html.replace(/<(script|style)[\s\S]*?<\/\1>/g, '')))
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('every page has exactly one counter image', () => {
    // Visits are measured with this image, without JavaScript; a page without
    // it shows zero in the visit report and looks unread.
    const offenders = allPages()
      .filter(({ html }) => (html.match(/<img[^>]*src="\/counter\.gif"/g) ?? []).length !== 1)
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('no page has JavaScript', () => {
    // Tooltip, demo and navigation work in pure CSS; the only exception is JSON-LD.
    const offenders = allPages()
      .filter(({ html }) => SCRIPT_PATTERN.test(html))
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('no page shows a date', () => {
    // The main spec's sign of failure comes in two forms: an absolute date and
    // a relative phrase. The real sign is the second: "last article: 4 months
    // ago". English month names and phrases (the Turkish site checked Turkish
    // ones).
    const absolute =
      /\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\b/
    const relative = /\d+\s+(days?|weeks?|months?|years?)\s+ago\b/i
    const offenders = allPages()
      .filter(({ html }) => absolute.test(html) || relative.test(html))
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('no page says "donor" outside code', () => {
    // Owner's decision, 2026-12-06: the two sides of a store-to-store transfer
    // are the sending store and the receiving store (From store / To store in
    // short labels). Code keeps its names (`donors`), so <code> and <pre> are
    // left out; everything else a reader sees is checked.
    const offenders = allPages()
      .filter(({ html }) => {
        const text = html
          .replace(/<(script|style|pre|code)[\s>][\s\S]*?<\/\1>/g, ' ')
          .replace(/<[^>]*>/g, ' ')
        return /donor/i.test(text)
      })
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('every internal link resolves to a built page or file', () => {
    // A draft is built and linked, never dropped; an inactive stage is not
    // linked at all. Either way no link may point at nothing. /counter.gif is
    // the Worker's, not a file.
    const missing: string[] = []
    for (const { path, html } of allPages()) {
      for (const [, href] of html.matchAll(/href="(\/[^"#?]*)/g)) {
        if (href.startsWith('//') || href === '/counter.gif') continue
        const target = href.endsWith('/') ? `${href.slice(1)}index.html` : href.slice(1)
        if (!existsSync(DIST + target)) missing.push(`${path} → ${href}`)
      }
    }
    expect(missing).toEqual([])
  })

  it('the Lumtify bridge appears exactly once in the last article of each series, and on no other page', () => {
    // Funnel rule: the bridge sits in the LAST article of every series and
    // nowhere else. When a series grows, its place moves; a new series brings
    // its own bridge.
    //
    // EXPECTED_BRIDGE_PAGES is deliberately exhaustive: a bridge appearing on a
    // page not in this list is exactly the bug this test exists to catch — a
    // <Lumtify /> or a plain "lumtify-bridge" text leaking into a cast bio, a
    // glossary entry, a series summary or a shared layout piece. When a series
    // is published with its bridge, add one line here.
    const EXPECTED_BRIDGE_PAGES: string[] = [
      'rpt/repeat-order/the-rpt-has-arrived/index.html',
      'transfer/block-transfer/how-success-is-measured/index.html',
      'replenishment/warehouse-to-store/how-success-is-measured/index.html',
      'business-intelligence/lost-sales/who-owns-the-loss/index.html',
      'store-clustering/store-grouping/how-success-is-measured/index.html',
      'allocation/initial-allocation/how-success-is-measured/index.html',
      'transfer/broken-size-transfer/how-success-is-measured/index.html',
    'warehousing/route-optimisation/who-makes-the-decision/index.html',
    'warehousing/warehouse-picking/how-many-orders-to-wait-for/index.html',
    'warehousing/warehouse-slotting/which-first/index.html',
    'warehousing/returns-consolidation/cart-first-then-carton/index.html',
    'warehousing/network-design/what-does-a-day-cost/index.html',
      'transfer/opening-closing-transfer/how-success-is-measured/index.html',
      'crm/customer-churn/how-success-is-measured/index.html',
      'sourcing/supplier-performance/how-success-is-measured/index.html',
      'assortment/demand-forecast/how-success-is-measured/index.html',
      'crm/product-ranking/how-success-is-measured/index.html',
      'crm/lifetime-value/how-success-is-measured/index.html',
      'range-plan/life-cycle-curve/how-success-is-measured/index.html',
      'assortment/size-and-pack/how-success-is-measured/index.html',
      'markdown/markdown-calendar/how-success-is-measured/index.html',
      'business-intelligence/algorithm-success/without-a-referee/index.html',
      'collection/sku-rationalisation/how-success-is-measured/index.html',
    ]

    const carriers = allPages().filter(({ html }) => html.includes('lumtify-bridge'))
    for (const { html } of carriers) {
      expect(html.split('lumtify-bridge').length - 1).toBe(1)
    }
    expect(carriers.map(({ path }) => path).sort()).toEqual([...EXPECTED_BRIDGE_PAGES].sort())
  })

  it("a series' bridge prints its own paragraphs or the defaults, and the canonical sentence always (R29)", () => {
    // The Lumtify component can take a first and a last paragraph per series;
    // with no content it prints the default (block transfer) paragraphs, so the
    // other series' pages do not change. On the Turkish site this was written
    // per series with each series' own phrases; here it is derived from the
    // source of each series' last article.
    const carriers = allPages().filter(({ html }) => html.includes('lumtify-bridge'))
    expect(carriers.length).toBeGreaterThan(0)
    for (const { path, html } of carriers) {
      const start = html.indexOf('lumtify-bridge')
      const bridge = html.slice(start, html.indexOf('</aside>', start))
      expect(bridge, path).toContain('business intelligence and optimisation')
      expect(bridge, path).toContain('Let Us Make Trade Intelligent For You')
      const source = readFileSync(join(ARTICLE_ROOT, path.replace(/\/index\.html$/, '.mdx')), 'utf-8')
      const ownOpening = /<Lumtify>\s*\S/.test(source)
      const ownClosing = source.includes('slot="end"')
      expect(bridge.includes("carrier's tariff") || bridge.includes('carrier&#39;s tariff'), path).toBe(!ownOpening)
      expect(bridge.includes('break-even threshold'), path).toBe(!ownClosing)
    }
  })

  it('in the bridge there is a space between the bold sentence and the next', () => {
    for (const { path, html } of allPages().filter(({ html }) => html.includes('lumtify-bridge'))) {
      expect(html, path).toContain('</strong> The name says as much')
    }
  })
})

describe('top menu', () => {
  // Design doc §9. Without the anchor in the menu there was no top-level way
  // from a deep article page to the map. On the Turkish site the anchor was
  // first "Areas"; when the content tree was fitted to Lumtify's map it became
  // "Map".
  it('prints all five links on every page', () => {
    for (const { path, html } of allPages()) {
      expect(html, path).toContain('<a href="/#map">Map</a>')
      expect(html, path).toContain('href="/dataset/"')
      expect(html, path).toContain('href="/glossary/"')
      expect(html, path).toContain('href="/cast/"')
      expect(html, path).toContain(`href="${REPO}"`)
    }
  })

  it('the only external link in the menu is the repository, and it opens safely', () => {
    // The other four are internal. An external link opening in a new tab needs
    // rel="noopener"; and external links must NOT pile up in the menu — the
    // funnel rule: evidence first, call to action last (Lumtify only in the
    // footer and in the bridge of a series' last article).
    const html = read('glossary/index.html')
    const menu = html.slice(html.indexOf('<nav'), html.indexOf('</nav>'))
    const external = menu.match(/href="https?:\/\/[^"]+"/g) ?? []
    expect(external).toEqual([`href="${REPO}"`])
    expect(menu).toContain('rel="noopener"')
  })

  it("the Map link's target really exists on the home page", () => {
    expect(read('index.html')).toContain('id="map"')
  })
})

describe('publication state', () => {
  // Design doc §3's draft mechanism: a draft article, the page of an inactive
  // stage, and the overview and demo of a series whose articles are all drafts
  // are built but print noindex and stay out of the sitemap. The mechanism
  // itself is tested on a synthetic tree in tests/publication.test.ts; here the
  // expected set is derived from the content and compared with the build
  // output (tests/helpers/contentState.ts).
  it('noindex is printed on exactly the draft pages derived from the content', () => {
    const printing = allPages()
      .filter(({ html }) => html.includes(NOINDEX))
      .map(({ path }) => '/' + path.replace(/index\.html$/, ''))
      .sort()
    expect(printing).toEqual(expectedNoindex())
    // No page should carry "noindex" outside the meta tag either (e.g. a
    // malformed tag); if the pattern drifted, the check above would pass
    // for nothing.
    const bare = allPages()
      .filter(({ html }) => html.includes('noindex') && !html.includes(NOINDEX))
      .map(({ path }) => path)
    expect(bare).toEqual([])
  })

  it('the sitemap lists every page without noindex and none with it', () => {
    // On the Turkish site the earlier version looked at a /^tr\/…/ pattern;
    // once the prefix was dropped it matched no page and passed for nothing.
    const sitemap = read('sitemap-0.xml')
    const excluded = new Set(expectedNoindex())
    const urls = allPages()
      .map(({ path }) => path)
      .filter((path) => path.endsWith('index.html'))
      .map((path) => '/' + path.replace(/index\.html$/, ''))
    expect(urls.length).toBeGreaterThanOrEqual(15)
    const missing = urls.filter((u) => !excluded.has(u) && !sitemap.includes(`<loc>${SITE}${u}</loc>`))
    const extra = urls.filter((u) => excluded.has(u) && sitemap.includes(`<loc>${SITE}${u}</loc>`))
    expect(missing).toEqual([])
    expect(extra).toEqual([])
  })

  it('open pages print no noindex and stay in the sitemap', () => {
    const sitemap = read('sitemap-0.xml')
    for (const path of [
      'index.html',
      'glossary/index.html',
      'dataset/index.html',
      'cast/index.html',
      'foundations/index.html',
      'pre-season/index.html',
      'in-season/index.html',
      'other-processes/index.html',
    ]) {
      expect(read(path), path).not.toContain('noindex')
      expect(sitemap, path).toContain(`<loc>${SITE}/${path.replace(/index\.html$/, '')}</loc>`)
    }
  })
})

describe('schema.org coverage', () => {
  it('standalone pages have a BreadcrumbList too', () => {
    // Design doc §11 says "every page". Except the home page, where a
    // breadcrumb trail means nothing.
    for (const path of ['glossary/index.html', 'cast/index.html', 'dataset/index.html']) {
      expect(read(path), path).toContain('BreadcrumbList')
    }
  })

  it('JSON-LD URLs are built from the origin in the configuration', () => {
    // A hand-written origin would silently print wrong URLs in the JSON-LD the
    // day the domain changed (on the Turkish site the domain was an open
    // question for a while).
    expect(read('transfer/block-transfer/index.html')).toContain(`"item":"${SITE}/transfer/"`)
    expect(read('glossary/index.html')).toContain(`"@id":"${SITE}/glossary/`)
  })

  it('a series overview lists its articles with configured-origin URLs', () => {
    const { area, series } = sampleSeries(1)
    expect(read(`${area}/${series}/index.html`)).toContain(`"url":"${SITE}/${area}/${series}/`)
  })
})

describe('URLs', () => {
  it('every stage page sits at its slug on the map, every series under its area', () => {
    for (const s of stages().filter((x) => x.hasArea)) {
      expect(existsSync(DIST + `${s.slug}/index.html`), s.slug).toBe(true)
    }
    for (const s of seriesList()) {
      expect(existsSync(DIST + `${s.area}/${s.series}/index.html`), s.url).toBe(true)
    }
  })

  it('published article URLs never change', () => {
    // Every link shared outside depends on this list; if one slips it becomes a
    // 404 with no redirect. Add each article as it is published, and when an
    // address has to move, add its 301 to public/_redirects.
    const PUBLISHED: string[] = [
      `foundations/${WHAT_IS}`,
      `foundations/${PRODUCT_HIERARCHY}`,
      'foundations/what-is-retail',
      'foundations/what-does-a-merchandiser-do',
      'foundations/retail-math',
    ]
    expect(PUBLISHED.length).toBeGreaterThan(0)
    const missing = PUBLISHED.filter((path) => !existsSync(DIST + path + '/index.html'))
    expect(missing).toEqual([])
  })
})

/** The combined contents of every stylesheet a page links to. */
function linkedCss(html: string): string {
  return [...html.matchAll(/<link rel="stylesheet" href="\/([^"]+)"/g)]
    .map(([, file]) => read(file))
    .join('')
}

describe('page frame', () => {
  it('the body carries no width limit', () => {
    const css = linkedCss(read('index.html'))
    expect(css).not.toMatch(/body\s*\{[^}]*max-width/)
    expect(css).not.toMatch(/body\{[^}]*max-width/)
  })

  it('map pages use the wide frame, reading pages the reading column', () => {
    for (const path of ['index.html', 'in-season/index.html', 'rpt/index.html']) {
      expect(read(path), path).toContain('<main class="layout-map"')
    }
    expect(read('glossary/index.html')).toContain('<main class="layout-reading"')
  })

  it('an article page uses its own frame', () => {
    // 72rem with side menus and the 40rem reading column (spec §6; Base.astro ·
    // layout="article"). On the Turkish site checked on a results article; the
    // frame is the same for every type.
    const pages = articlePages()
    expect(pages.length).toBeGreaterThan(0)
    for (const { path, html } of pages) expect(html, path).toContain('<main class="layout-article"')
  })

  it('the measurements are in the CSS', () => {
    const css = linkedCss(read('index.html'))
    expect(css).toContain('72rem')
    expect(css).toContain('40rem')
  })

  it('tables and code scroll within themselves', () => {
    const css = linkedCss(read('index.html'))
    expect(/table\s*\{[^}]*overflow-x:\s*auto/.test(css)).toBe(true)
    expect(/pre\s*\{[^}]*overflow-x:\s*auto/.test(css)).toBe(true)
  })

  it('no dead class, sr-only defined once', () => {
    // On the Turkish site .yatay-kaydir ("horizontal scroll") was used by no
    // markup. Tailwind already generates .sr-only (the class appears in the
    // .astro files); a second, hand-written definition would leave the winner to
    // source order.
    const css = linkedCss(read('index.html'))
    expect(css).not.toContain('.horizontal-scroll')
    expect((css.match(/\.sr-only\{/g) ?? []).length).toBe(1)
  })
})

const VOID_TAGS = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr'])

/**
 * Every opening tag inside `<main>`: its name, its own classes and its
 * ancestors' classes. A small stack walker — not a full HTML parser, but enough
 * for the well-formed markup Astro produces.
 */
function mainTags(html: string): { name: string; classes: string[]; ancestors: string[] }[] {
  const start = html.indexOf('<main')
  const body = html.slice(start, html.indexOf('</main>', start)).replace(/<!--[\s\S]*?-->/g, '')
  const stack: { name: string; classes: string[] }[] = []
  const result: { name: string; classes: string[]; ancestors: string[] }[] = []
  for (const [tag, closing, rawName] of body.matchAll(/<(\/?)([a-zA-Z][\w-]*)\b[^>]*>/g)) {
    const name = rawName.toLowerCase()
    if (closing) {
      const at = stack.map((e) => e.name).lastIndexOf(name)
      if (at > -1) stack.length = at
      continue
    }
    const classes = tag.match(/class="([^"]*)"/)?.[1].split(/\s+/).filter(Boolean) ?? []
    result.push({ name, classes, ancestors: stack.flatMap((e) => e.classes) })
    if (!VOID_TAGS.has(name) && !tag.endsWith('/>')) stack.push({ name, classes })
  }
  return result
}

const PHASE_PAGES = ['pre-season/index.html', 'in-season/index.html', 'other-processes/index.html']

describe('reading measure', () => {
  // The map layout (72rem) gives the wide frame only to the process line and
  // the series cards; a line of running text stays at 40rem on every page
  // (spec §2). The measure comes from the shared .measure class. Blocks allowed
  // to stay wide: the process line, series cards, breadcrumbs and
  // screen-reader headings (invisible).
  const RUNNING_TEXT = new Set(['p', 'ul', 'ol', 'dl', 'h1', 'h2', 'h3', 'h4', 'blockquote', 'table', 'pre'])
  const ALLOWED_WIDE = ['process-line', 'series-cards', 'breadcrumbs', 'sr-only']

  it('.measure is 40rem in the CSS', () => {
    expect(linkedCss(read('index.html'))).toMatch(/\.measure\{[^}]*max-width:40rem/)
  })

  it('every running-text block of the map layout is inside the measure', () => {
    for (const path of ['index.html', 'rpt/index.html', 'foundations/index.html', ...PHASE_PAGES]) {
      const blocks = mainTags(read(path)).filter((t) => RUNNING_TEXT.has(t.name))
      expect(blocks.length, path).toBeGreaterThan(3)
      for (const block of blocks) {
        const all = [...block.classes, ...block.ancestors]
        if (ALLOWED_WIDE.some((c) => all.includes(c))) continue
        expect(all, `${path} <${block.name} class="${block.classes.join(' ')}">`).toContain('measure')
      }
    }
  })

  it('wide blocks are outside the measure', () => {
    const wide = [
      ['index.html', 'process-line'],
      ['rpt/index.html', 'series-cards'],
    ] as const
    for (const [path, cls] of wide) {
      const block = mainTags(read(path)).find((t) => t.classes.includes(cls))
      expect(block, path).toBeDefined()
      expect(block!.ancestors, path).not.toContain('measure')
    }
  })
})

/**
 * How many elements carry a class token. Counting in the raw text would be
 * wrong: Astro can inline component CSS in the page and the same class name
 * appears there too. Only the class="..." values in the markup are looked at.
 */
function countClass(html: string, matches: (token: string) => boolean): number {
  let count = 0
  for (const [, value] of html.matchAll(/class="([^"]*)"/g)) {
    if (value.split(/\s+/).some(matches)) count++
  }
  return count
}

/**
 * The markup of each stage on the phase map, in order. Stage <li>s are not
 * nested; a stage ends where the next begins (or where the list closes). There
 * is no other <ol> in the list, so the first </ol> is the end of the map.
 */
function stageBlocks(html: string): string[] {
  const start = html.indexOf('<ol class="phase-map">')
  if (start === -1) return []
  const body = html.slice(start, html.indexOf('</ol>', start))
  return body
    .split('<li class="stage ')
    .slice(1)
    .map((part) => '<li class="stage ' + part)
}

describe('map', () => {
  it('phase pages are built, each printing all its stages', () => {
    for (const path of PHASE_PAGES) expect(existsSync(DIST + path), path).toBe(true)
    // Spec §0.1 item 8: each phase page prints every one of its stages on the
    // map. The numbers come from MAP; when map.ts changes, the test is not
    // updated by hand.
    expect(MAP.map((phase) => `${phase.slug}/index.html`)).toEqual(PHASE_PAGES)
    for (const phase of MAP) {
      expect(countClass(read(`${phase.slug}/index.html`), (t) => t === 'stage'), phase.slug).toBe(
        phase.stages.length,
      )
    }
  })

  it("every algorithm on the map is visible", () => {
    // Spec §0.1 item 10: each phase page prints all its algorithms (10 / 9 / 15
    // today). The expected count comes from MAP.
    const isAlgorithm = (t: string) => t.startsWith('algorithm--')
    for (const phase of MAP) {
      const expected = phase.stages.reduce((sum, s) => sum + s.algorithms.length, 0)
      expect(countClass(read(`${phase.slug}/index.html`), isAlgorithm), phase.slug).toBe(expected)
    }
  })

  it('exactly the algorithms of published series are active, and link to their series', () => {
    // The expected set comes from the content (tests/helpers/contentState.ts):
    // when a new series goes live, the test expects the new count by itself.
    // In the skeleton the set is empty.
    const active = activeAlgorithms()
    const isActive = (t: string) => t === 'algorithm--active'
    for (const phase of MAP) {
      const expected = [...active].filter((id) => findAlgorithm(id)?.phase.slug === phase.slug)
      expect(countClass(read(`${phase.slug}/index.html`), isActive), phase.slug).toBe(expected.length)
    }
    for (const s of seriesList().filter((x) => x.published)) {
      const phase = findStage(s.area)!.phase.slug
      expect(read(`${phase}/index.html`), s.url).toContain(`href="${s.url}"`)
    }
  })

  it('state reaches screen readers as text too: every algorithm row says written / not yet written', () => {
    // Spec §8: state is given not only by colour and shape but in text. The
    // StatusDot's ● / ○ is aria-hidden; the algorithm-name next to it carries
    // only the name, not the state — so an invisible but readable sr-only text
    // is added. The expected count comes from the class count, not by hand.
    const isActive = (t: string) => t === 'algorithm--active'
    const isFaded = (t: string) => t === 'algorithm--faded'
    for (const path of PHASE_PAGES) {
      const html = read(path)
      const activeRows = [...html.matchAll(/<li class="algorithm algorithm--active">([\s\S]*?)<\/li>/g)]
      // A faded algorithm is printed in two forms: an <li> in an active stage's
      // list, a <span> in a faded stage's single line (spec §4).
      const fadedRows = [
        ...html.matchAll(/<li class="algorithm algorithm--faded">([\s\S]*?)<\/li>/g),
        ...html.matchAll(
          /<span class="algorithm algorithm--faded">([^<]*<span class="sr-only">[^<]*<\/span>)<\/span>/g,
        ),
      ]
      expect(activeRows.length, path).toBe(countClass(html, isActive))
      expect(fadedRows.length, path).toBe(countClass(html, isFaded))

      // Reading order "name, state": the sr-only text comes after the
      // algorithm's name — the same order as a faded stage's single line.
      for (const [, body] of activeRows) {
        expect(body, path).toContain('<span class="sr-only">written</span>')
        expect(body.indexOf('class="algorithm-name"'), path).toBeGreaterThan(-1)
        expect(body.indexOf('class="sr-only"'), path).toBeGreaterThan(body.indexOf('class="algorithm-name"'))
      }
      for (const [, body] of fadedRows) {
        expect(body, path).toContain('<span class="sr-only">not yet written</span>')
        const name = body.indexOf('class="algorithm-name"')
        if (name > -1) expect(body.indexOf('class="sr-only"'), path).toBeGreaterThan(name)
      }
    }
  })

  it("the stage page's algorithm list prints no bullet", () => {
    // The row has its own dot (● / ○); if `main ul`'s disc stayed too, a double
    // mark "• ●" would appear. The reset rule must not be scoped to the phase
    // map: it holds wherever an AlgorithmRow list is printed.
    const html = read('rpt/index.html')
    expect(html).toContain('<ul class="algorithms">')
    const css = linkedCss(html)
    // The selector starts with `.algorithms` (preceded by `{`, `}` or `,`): a
    // rule with an ancestor class in front (`.phase-map `) would not cover the
    // stage page.
    expect(css).toMatch(/(?:^|[{},])\.algorithms\{[^}]*list-style(-type)?:none/)
    expect(css).toMatch(/(?:^|[{},])\.algorithms>\.algorithm\{[^}]*text-indent:-1\.1rem/)
  })

  it('the phase page states its progress', () => {
    // Spec §4: "3 / 9 algorithms written". The active count comes from the content.
    const active = activeAlgorithms()
    for (const phase of MAP) {
      const algorithms = phase.stages.flatMap((s) => s.algorithms)
      const count = algorithms.filter((a) => active.has(a.id)).length
      expect(read(`${phase.slug}/index.html`), phase.slug).toContain(
        `${count} / ${algorithms.length} algorithms written`,
      )
    }
  })

  it('every stage row carries active/total', () => {
    const active = activeAlgorithms()
    for (const phase of MAP) {
      const blocks = stageBlocks(read(`${phase.slug}/index.html`))
      expect(blocks.length, phase.slug).toBe(phase.stages.length)
      phase.stages.forEach((stage, i) => {
        const count = stage.algorithms.filter((a) => active.has(a.id)).length
        expect(blocks[i], stage.slug).toContain(
          `<span class="stage-progress">${count} / ${stage.algorithms.length}</span>`,
        )
      })
    }
  })

  it('a faded stage is one block, its algorithms unlinked and on one line', () => {
    let faded = 0
    for (const path of PHASE_PAGES) {
      for (const block of stageBlocks(read(path))) {
        if (!block.startsWith('<li class="stage stage--faded"')) continue
        faded++
        expect(block, path).not.toContain('<a')
        expect(block, path).not.toContain('<ul')
        const lines = [...block.matchAll(/<p class="faded-algorithms">([\s\S]*?)<\/p>/g)]
        expect(lines.length, path).toBe(1)
        const [, line] = lines[0]
        const count = countClass(line, (t) => t === 'algorithm--faded')
        expect(count, path).toBeGreaterThan(0)
        // n algorithms, n-1 separators.
        expect((line.match(/·/g) ?? []).length, path).toBe(count - 1)
      }
    }
    expect(faded).toBeGreaterThan(0)
  })

  it('an active stage lists its algorithms', () => {
    let active = 0
    for (const path of PHASE_PAGES) {
      for (const block of stageBlocks(read(path))) {
        if (!block.startsWith('<li class="stage stage--active"')) continue
        active++
        expect(block, path).toContain('<ul')
        const items = [...block.matchAll(/<li class="algorithm[^"]*">([\s\S]*?)<\/li>/g)]
        expect(items.length, path).toBeGreaterThan(0)
        for (const [, body] of items) expect(body, path).toContain('status-dot')
      }
    }
    expect(active).toBeGreaterThan(0)
  })

  it('the series label carries the article count; the algorithm name stays unlinked', () => {
    // The series label is the only thing clicked on the map, not the algorithm
    // name (spec §0.1 item 5). Its name and count come from the content: the
    // series title and its number of published articles.
    const s = seriesList().find((x) => x.published)!
    const phase = findStage(s.area)!.phase.slug
    const html = read(`${phase}/index.html`)
    const count = publishedArticleCount(s.area, s.series)
    expect(count).toBeGreaterThan(0)
    expect(html).toContain(`class="series-label" href="${s.url}">${escapeHtml(s.title)} · ${articles(count)}<`)

    // Inside an active algorithm row only <a>s with the series-label class may
    // appear; the algorithm name itself is not a link.
    const rows = [...html.matchAll(/<li class="algorithm algorithm--active">([\s\S]*?)<\/li>/g)]
    expect(rows.length).toBeGreaterThan(0)
    for (const [, body] of rows) {
      const links = [...body.matchAll(/<a[^>]*>/g)]
      expect(links.length).toBeGreaterThan(0)
      for (const [link] of links) expect(link).toContain('class="series-label"')
      expect(body).not.toMatch(/<span class="algorithm-name"><a/)
    }
  })

  it('no page carries a trace of "mentions"', () => {
    // The "mention" concept was dropped (spec §0.1 item 7): readers should not
    // meet "touched on in series X" notes. An algorithm is either active or
    // faded.
    const offenders = allPages()
      .filter(({ html }) => html.includes('mention-note') || /touched on in the/i.test(html))
      .map(({ path }) => path)
    expect(offenders).toEqual([])
  })

  it('a faded stage is not linked, and its page (if any) is noindex and out of the sitemap', () => {
    // Approved deviation: the page of a stage that has an area file but is not
    // active is still built (a draft series' breadcrumb trail links to it), it
    // only prints noindex and stays out of the sitemap. Each stage's state comes
    // from the content; no slug list is kept by hand.
    const sitemap = read('sitemap-0.xml')
    const mapPages = [...PHASE_PAGES, 'index.html']
    const isActive = (t: string) => t === 'stage--active'
    for (const stage of stages()) {
      const url = `/${stage.slug}/`
      if (!stage.hasArea) {
        expect(existsSync(DIST + stage.slug), `${stage.slug}: no area file`).toBe(false)
      } else if (!stage.active) {
        expect(existsSync(DIST + stage.slug + '/index.html'), stage.slug).toBe(true)
        expect(read(stage.slug + '/index.html'), stage.slug).toContain(NOINDEX)
        expect(sitemap, stage.slug).not.toContain(`<loc>${SITE}${url}</loc>`)
      }
      if (stage.active) {
        expect(read(`${stage.phase}/index.html`), stage.slug).toContain(`href="${url}"`)
      } else {
        for (const path of mapPages) {
          expect(read(path), `${path} → ${stage.slug}`).not.toContain(`href="${url}"`)
        }
      }
    }
    for (const phase of MAP) {
      const expected = stages().filter((s) => s.phase === phase.slug && s.active).length
      expect(countClass(read(`${phase.slug}/index.html`), isActive), phase.slug).toBe(expected)
    }
  })

  it("the stage list prints no browser numbers, only the map's own", () => {
    // The "1. 07 Allocation" bug: the <ol> printed its own number and the
    // component the map's. The rule that switches the numbering off is in the
    // shared stylesheet; this checks it is really in the CSS the page links.
    for (const path of PHASE_PAGES) {
      const html = read(path)
      expect(html, path).toContain('<ol class="phase-map">')
      expect(linkedCss(html), path).toMatch(/\.phase-map\{[^}]*list-style(-type)?:none/)
    }
    // Each phase's first stage carries the map's own number (07, 12 …), two
    // digits; the number comes from MAP.
    for (const phase of MAP) {
      const no = String(phase.stages[0].no).padStart(2, '0')
      expect(read(`${phase.slug}/index.html`), phase.slug).toContain(`<span class="stage-no">${no}</span>`)
    }
  })

  it('the home page shows the three phases and the Foundations shelf', () => {
    const html = read('index.html')
    expect(html).toContain('href="/pre-season/"')
    expect(html).toContain('href="/in-season/"')
    expect(html).toContain('href="/other-processes/"')
    expect(html).toContain('href="/foundations/"')
    expect(html).toContain('id="map"')
  })

  it('on the home page the process line and the Foundations shelf come in order', () => {
    // Spec §3: definition, process line (phase cards inside it as segment
    // headings), Foundations shelf. The menu's "Map" anchor (id="map") is on
    // the line's section.
    const html = read('index.html')
    const section = html.indexOf('id="map"')
    const line = html.indexOf('<ol class="process-line"')
    const shelf = html.indexOf('class="foundations-shelf')
    const order = [section, line, shelf]
    expect(order.every((p) => p > -1), order.join(',')).toBe(true)
    expect([...order].sort((a, b) => a - b)).toEqual(order)
    // The section opens right before the line; no other section in between.
    expect(html.slice(section, line)).not.toContain('<section')
  })

  it('the Other processes page starts with its phase, and the 404 page links to it', () => {
    const html = read('other-processes/index.html')
    expect(html).toContain('<h1>Other processes</h1>')
    expect(html).toContain('"@type":"CollectionPage"')
    expect(read('404.html')).toContain('href="/other-processes/"')
  })

  it('the breadcrumb trail starts with the phase', () => {
    const trail = (path: string) => {
      const html = read(path)
      const start = html.indexOf('class="breadcrumbs"')
      expect(start, path).toBeGreaterThan(-1)
      return html.slice(start, html.indexOf('</nav>', start))
    }
    // On the Turkish site this was checked on an article; a series overview
    // has the same trail minus the article.
    const series = trail('replenishment/warehouse-to-store/index.html')
    const order = ['href="/in-season/"', 'In-season', 'Replenishment', 'Warehouse to Store']
    const positions = order.map((part) => series.indexOf(part))
    expect(positions.every((p) => p > -1), positions.join(',')).toBe(true)
    expect([...positions].sort((a, b) => a - b)).toEqual(positions)

    expect(trail('foundations/index.html')).not.toContain('season')
  })

  it('the Foundations shelf links to the glossary and the dataset', () => {
    const html = read('foundations/index.html')
    const body = html.slice(html.indexOf('<main'))
    expect(body).toContain('href="/glossary/"')
    expect(body).toContain('href="/dataset/"')
  })
})

/** The process line's stations on the home page, in order: opening tag and body. */
function stations(html: string): { opening: string; body: string }[] {
  return [...html.matchAll(/(<li class="station[ "][^>]*>)([\s\S]*?)<\/li>/g)].map(
    ([, opening, body]) => ({ opening, body }),
  )
}

describe('series card on the stage page', () => {
  // Spec §5: the stage page is definition + algorithm rows + series cards
  // (title, summary, article count). The class is the fixed name the component
  // (SeriesCard.astro) prints. The expected count comes from the content
  // (tests/helpers/contentState.ts · publishedArticleCount).
  it('prints a series card with its published article count', () => {
    const html = read('rpt/index.html')
    const count = publishedArticleCount('rpt', 'repeat-order')
    expect(html).toContain('class="series-card"')
    expect(html).toContain('href="/rpt/repeat-order/"')
    expect(html).toContain(`<p class="series-card-count">${articles(count)}</p>`)
  })
})

describe('process line on the home page', () => {
  it('every stage on the map is a station', () => {
    // Spec §3: 15 stages today, filled = active, empty ring = faded. The station
    // count comes from MAP, the active count from the content
    // (tests/helpers/contentState.ts).
    const html = read('index.html')
    const stageCount = MAP.flatMap((phase) => phase.stages).length
    expect(countClass(html, (t) => t === 'station')).toBe(stageCount)
    const activeExpected = stages().filter((s) => s.active).length
    expect(countClass(html, (t) => t === 'station--active')).toBe(activeExpected)
    expect(countClass(html, (t) => t === 'station--faded')).toBe(stageCount - activeExpected)
    // State is given in text as well as shape.
    for (const { opening, body } of stations(html)) {
      const active = opening.includes('station--active')
      expect(body, opening).toContain(`<span class="sr-only">${active ? 'written' : 'not yet written'}</span>`)
    }
  })

  it('stations come in phase order', () => {
    const html = read('index.html')
    const order = stations(html).map(({ opening }) => opening.match(/data-phase="([^"]+)"/)?.[1])
    expect(order).toEqual(MAP.flatMap((phase) => phase.stages.map(() => phase.slug)))
    // The number is the map's own, two digits.
    const numbers = stations(html).map(({ body }) => body.match(/<span class="stage-no">(\d+)<\/span>/)?.[1])
    expect(numbers).toEqual(MAP.flatMap((phase) => phase.stages.map((s) => String(s.no).padStart(2, '0'))))
    // Segment headings link to the phase page, inside the line.
    const line = html.slice(html.indexOf('<ol class="process-line"'))
    for (const phase of MAP) expect(line, phase.slug).toContain(`href="/${phase.slug}/"`)
  })

  it('phases are stacked; the shared column count is printed from the map', () => {
    // So that the line rearranges itself when a stage is added, the CSS writes
    // no stage count; ProcessLine.astro prints inline variables from the map.
    // The three phase rows share one column count (the stage count of the
    // busiest phase) so that stations line up across rows.
    const html = read('index.html')
    const columnCount = Math.max(...MAP.map((phase) => phase.stages.length))
    expect(html).toContain(`<ol class="process-line" style="--column-count: ${columnCount}">`)
    // Each phase row carries its own line: one stop list per segment, with as
    // many stations as the phase has stages.
    const segments = lineSegments(html)
    expect(segments.length).toBe(MAP.length)
    MAP.forEach((phase, i) => {
      expect(segments[i].match(/<ol class="line-stops"/g)?.length, phase.slug).toBe(1)
      expect(stations(segments[i]).length, phase.slug).toBe(phase.stages.length)
    })
    // Each station carries its 1-based position within its phase; even if a
    // seventh stage were added, the layout reads it from this value.
    const columns = stations(html).map(({ opening }) => Number(opening.match(/style="--column: (\d+)"/)?.[1]))
    expect(columns).toEqual(MAP.flatMap((phase) => phase.stages.map((_, i) => i + 1)))
  })

  it('the season axis joins the Pre-season row to the In-season row', () => {
    // The connector is only on the phase row that continues the axis:
    // Pre-season, if In-season comes right after it. Other processes are not
    // on the axis and get no connector. The expectation comes from MAP's order.
    const html = read('index.html')
    const expected = MAP.map((phase, i) => phase.slug === 'pre-season' && MAP[i + 1]?.slug === 'in-season')
    expect(expected.filter(Boolean).length).toBe(1)
    const openings = [...html.matchAll(/<li class="(line-segment[^"]*)"/g)].map(([, s]) => s.split(/\s+/))
    expect(openings.map((s) => s.includes('line-segment--continues'))).toEqual(expected)
    expect(countClass(html, (t) => t === 'line-segment--continues')).toBe(1)
  })

  it('an active station links to its stage and its series', () => {
    const html = read('index.html')
    const active = new Set(stages().filter((s) => s.active).map((s) => s.slug))
    const published = seriesList().filter((s) => s.published)
    let checked = 0
    for (const { opening, body } of stations(html)) {
      if (!opening.includes('station--active')) continue
      checked++
      const slug = [...active].find((s) => body.includes(`<a class="stage-name" href="/${s}/">`))
      expect(slug, opening).toBeDefined()
      for (const s of published.filter((x) => findStage(x.area)?.stage.slug === slug)) {
        expect(body, s.url).toMatch(new RegExp(`class="series-label" href="${s.url}">[^<]+ · \\d+ articles?<`))
      }
    }
    expect(checked).toBeGreaterThan(0)
  })

  it('a faded station is not linked', () => {
    let faded = 0
    for (const { opening, body } of stations(read('index.html'))) {
      if (!opening.includes('station--faded')) continue
      faded++
      expect(body, opening).not.toContain('<a')
    }
    expect(faded).toBeGreaterThan(0)
  })

  it('one phase card per phase', () => {
    // Spec §3: phase name (link), "a / t algorithms written". The active count
    // comes from the content; a phase with no active stage shows "0 / N". The
    // card is the segment's heading: inside the line, before the segment's stop
    // list; the phase name is not repeated in a separate card row.
    const html = read('index.html')
    expect(countClass(html, (t) => t === 'phase-card')).toBe(MAP.length)
    expect(html).not.toContain('phase-cards')
    const cards = [...html.matchAll(/<header class="phase-card">([\s\S]*?)<\/header>/g)].map(([, g]) => g)
    expect(cards.length).toBe(MAP.length)
    const segments = lineSegments(html)
    expect(segments.length).toBe(MAP.length)
    for (const segment of segments) {
      expect(segment.indexOf('<header class="phase-card">')).toBe(0)
      expect(segment.indexOf('</header>')).toBeLessThan(segment.indexOf('<ol class="line-stops"'))
    }
    const active = activeAlgorithms()
    MAP.forEach((phase, i) => {
      const algorithms = phase.stages.flatMap((s) => s.algorithms)
      const count = algorithms.filter((a) => active.has(a.id)).length
      expect(cards[i], phase.slug).toContain(`href="/${phase.slug}/"`)
      expect(cards[i], phase.slug).toContain(`${count} / ${algorithms.length} algorithms written`)
      const noActiveStage = stages().every((s) => s.phase !== phase.slug || !s.active)
      if (noActiveStage) expect(cards[i], phase.slug).toContain(`0 / ${algorithms.length} algorithms written`)
    })
  })

  it('the home page no longer prints the algorithm list', () => {
    // Algorithms are on the phase pages (spec §3).
    const html = read('index.html')
    expect(countClass(html, (t) => t.startsWith('algorithm--'))).toBe(0)
    expect(html).not.toContain('algorithm--')
  })

  it('the process line is phase rows on wide screens and vertical on narrow ones', () => {
    // At 64rem and up each phase is a row: phase card on the left, line on the
    // right. The stop list uses the line's shared column count; the station's
    // column comes in a variable too, and the CSS writes no stage count.
    const css = linkedCss(read('index.html'))
    expect(css).toMatch(/\.process-line\{[^}]*list-style(-type)?:none/)
    // The compiled CSS turns the media query into range syntax: (width>=64rem).
    const wide = css.match(/@media \((?:min-width:\s*|width>=)64rem\)\{[^@]*\.process-line[,{\s][^@]*/)?.[0] ?? ''
    expect(wide).toMatch(/\.line-stops\{[^}]*grid-template-columns:repeat\(var\(--column-count\),\s*minmax\(0,\s*1fr\)\)/)
    expect(wide).toMatch(/\.station\{[^}]*grid-column:var\(--column\)/)
    expect(wide).toMatch(/\.line-segment--continues::?after\{/)
    // Names are no longer written alternately above and below the line: one
    // row, under the line. No leftovers of the old layout.
    expect(css).not.toMatch(/\.station:nth-child\((odd|even)\)/)
    expect(css).not.toContain('subgrid')
    expect(wide).not.toMatch(/nth-child\(\d+\)/)
    expect(wide).not.toMatch(/\dfr \dfr/)
  })
})

/** The process line's phase rows (line-segment) on the home page, in order. */
function lineSegments(html: string): string[] {
  return html
    .slice(html.indexOf('<ol class="process-line"'))
    .split(/<li class="line-segment[^"]*">/)
    .slice(1)
}

/** The markup of the element starting at `opening`, up to the first `closing`; '' if absent. */
function excerpt(html: string, opening: string, closing: string): string {
  const start = html.indexOf(opening)
  if (start === -1) return ''
  return html.slice(start, html.indexOf(closing, start) + closing.length)
}

/** Every built article page: each .mdx in the content is a page. */
function articlePages(): { path: string; html: string }[] {
  return articleSources()
    .map((name) => `${name.slice(0, -'.mdx'.length)}/index.html`)
    .map((path) => ({ path, html: read(path) }))
}

/** The CSS rules of a stylesheet: selector parts and body. */
function cssRules(css: string): { parts: string[]; body: string }[] {
  return [...css.matchAll(/([^{}]*)\{([^{}]*)\}/g)].map(([, selector, body]) => ({
    parts: selector.split(',').map((p) => p.trim()),
    body,
  }))
}

describe('article page side navigation', () => {
  // Spec §6: above 64rem three columns — left menu (the series' articles),
  // reading column, right menu ("In this article", the h2 headings). No right
  // menu in a story, nor in an article without h2s. Below 64rem the series list
  // is a <details> box under the title. Counts come from the content
  // (tests/helpers/contentState.ts).

  it('an article other than a story has as many "In this article" links as h2s', () => {
    // On the Turkish site checked on a technical article; an explainer gets the
    // same right-hand menu (src/layouts/Article.astro).
    const sources = articleSources().filter((s) => articleData(s).type !== 'story')
    expect(sources.length).toBeGreaterThan(0)
    for (const source of sources) {
      const html = read(`${source.slice(0, -'.mdx'.length)}/index.html`)
      const menu = excerpt(html, '<nav class="in-this-article"', '</nav>')
      const targets = [...menu.matchAll(/<a href="#([^"]+)"/g)].map(([, id]) => id)
      // The Lumtify bridge in a series' last article carries an h2 of its own
      // (src/components/Lumtify.astro); it is not a heading of the article's
      // text and is not in the menu. The Turkish test checked one article
      // without a bridge, so it never met this.
      const body = excerpt(html, '<article', '</article>').replace(
        /<aside class="lumtify-bridge"[\s\S]*?<\/aside>/g,
        '',
      )
      const h2s = (body.match(/<h2[\s>]/g) ?? []).length
      expect(h2s, source).toBeGreaterThan(0)
      expect(targets.length, source).toBe(h2s)
      for (const id of targets) expect(html, id).toContain(`id="${id}"`)
      expect(menu, source).toContain('aria-label="In this article"')
    }
  })

  it('a story has no "In this article"', () => {
    const html = read(firstArticleOfType('story'))
    expect(html).toContain('badge-story')
    expect(countClass(html, (t) => t === 'in-this-article')).toBe(0)
  })

  it('an article without h2s has no empty box', () => {
    const pages = articlePages()
    expect(pages.length).toBeGreaterThan(0)
    for (const { path, html } of pages) {
      if (countClass(html, (t) => t === 'in-this-article') === 0) continue
      expect(excerpt(html, '<nav class="in-this-article"', '</nav>'), path).toContain('<a ')
    }
  })

  it('the left menu carries every article of the series', () => {
    const { area, series, order } = sampleSeries(4)
    const current = order[2]
    const html = read(`${area}/${series}/${current}/index.html`)
    const menu = excerpt(html, '<nav class="series-side-menu"', '</nav>')
    expect(menu).toContain('aria-label="Articles in this series"')
    expect((menu.match(/<li[\s>]/g) ?? []).length).toBe(order.length)
    for (const slug of order) expect(menu).toContain(`href="/${area}/${series}/${slug}/"`)
    expect(menu).toMatch(new RegExp(`href="/${area}/${series}/${current}/"[^>]*aria-current="page"`))
    expect((menu.match(/aria-current="page"/g) ?? []).length).toBe(1)
    expect(menu).toContain(`href="/${area}/${series}/"`)
  })

  it('draft articles are marked in the left menu', () => {
    // When there is no draft in the content, this only checks that the series'
    // published articles carry no mark.
    let checked = 0
    for (const { area, series } of seriesList()) {
      const order = seriesOrder(area, series)
      if (order.length === 0) continue
      checked++
      const menu = excerpt(read(`${area}/${series}/${order[0]}/index.html`), '<nav class="series-side-menu"', '</nav>')
      const marked = (menu.match(/coming soon/g) ?? []).length
      expect(marked, `${area}/${series}`).toBe(order.length - publishedArticleCount(area, series))
    }
    expect(checked).toBeGreaterThan(0)
  })

  it('the left menu comes after the title and the body in the DOM', () => {
    // Visually it is on the left through the grid; in the markup it sits after
    // the article so that screen readers and keyboards reach the breadcrumbs,
    // title and article first (no skip link needed).
    const { area, series, order } = sampleSeries(3)
    const html = read(`${area}/${series}/${order[2]}/index.html`)
    const menu = html.indexOf('class="series-side-menu"')
    expect(menu).toBeGreaterThan(-1)
    expect(html.indexOf('class="breadcrumbs"')).toBeLessThan(menu)
    expect(html.indexOf('<h1')).toBeLessThan(menu)
    expect(html.indexOf('</article>')).toBeLessThan(menu)
  })

  it('the left menu is placed in the first grid column', () => {
    expect(linkedCss(read('glossary/index.html'))).toMatch(/\.series-side-menu\{[^}]*grid-column:1/)
  })

  it('mobile series box', () => {
    const { area, series, order } = sampleSeries(3)
    const html = read(`${area}/${series}/${order[2]}/index.html`)
    const box = excerpt(html, '<details class="series-box"', '</details>')
    expect(box).not.toBe('')
    const summary = excerpt(box, '<summary', '</summary>')
    expect(summary).toContain(`3 / ${order.length}`)
    expect((box.match(/<li[\s>]/g) ?? []).length).toBe(order.length)
    // The box is under the title, before the article body.
    expect(html.indexOf('<details class="series-box"')).toBeGreaterThan(html.indexOf('<h1'))
  })

  it('a standalone article has no left menu', () => {
    const source = articleSources().find((s) => s.split('/').length === 2)!
    const html = read(`${source.slice(0, -'.mdx'.length)}/index.html`)
    expect(countClass(html, (t) => t === 'series-side-menu')).toBe(0)
    expect(countClass(html, (t) => t === 'series-box')).toBe(0)
    expect(html).toContain('<article')
  })

  it('previous/next stay at the end of the article; the list moved to the left menu', () => {
    const { area, series, order } = sampleSeries(4)
    const html = read(`${area}/${series}/${order[2]}/index.html`)
    const end = excerpt(html, '<nav class="series-nav"', '</nav>')
    expect(end).toContain(`rel="prev" href="/${area}/${series}/${order[1]}/"`)
    expect(end).toContain(`rel="next" href="/${area}/${series}/${order[3]}/"`)
    expect(end).toContain(`href="/${area}/${series}/"`)
    expect(end).not.toContain('<ol')
  })

  it('an article page is marked no-right exactly when it has no right menu', () => {
    // Spec §0.6 (option b): when the right column is empty only the cap (52rem)
    // differs; the markup is then `article-layout--no-right`.
    const pages = articlePages()
    expect(pages.length).toBeGreaterThan(0)
    for (const { path, html } of pages) {
      const rightMenu = countClass(html, (t) => t === 'in-this-article') > 0
      const noRight = countClass(html, (t) => t === 'article-layout--no-right') > 0
      expect(noRight, path).toBe(!rightMenu)
    }
  })

  it('wide elements pass over the right-hand menu', () => {
    // Spec §0.6 (option b): in an article with a right menu, pre, KaTeX, demo,
    // table and .wide spill from the reading column into the right column; an
    // opaque background and a layer above the menu let them cover the sticky
    // menu as they pass. The CSS is the same on every page (Base.astro imports
    // site.css), so the rules are checked without an article.
    const rules = cssRules(linkedCss(read('glossary/index.html')))
    const zIndex = (body: string) => Number(/z-index:\s*(\d+)/.exec(body)?.[1] ?? NaN)

    const menu = rules.find((r) => r.parts.includes('.in-this-article') && /position:\s*sticky/.test(r.body))
    expect(menu).toBeDefined()
    const menuLayer = zIndex(menu!.body)
    expect(Number.isFinite(menuLayer)).toBe(true)

    // The widening rules do not depend on the no-right modifier: they hold on a
    // page with a right menu too.
    const widening = rules.filter((r) => /(?:^|[;\s])(?:width|max-width):\s*var\(--wide-measure\)/.test(r.body))
    for (const element of ['pre', '.katex-display', '.demo', '.wide', 'table']) {
      const selector = `.article-body ${element}`
      const rule = widening.find((r) => r.parts.includes(selector))
      expect(rule, selector).toBeDefined()
      expect(rule!.body, selector).toMatch(/box-sizing:\s*border-box/)
      expect(rule!.body, selector).toMatch(/position:\s*relative/)
      expect(zIndex(rule!.body), selector).toBeGreaterThan(menuLayer)
      // Opaque background: either in the article layout rule or in the
      // element's own base rule.
      const opaque = rules.some(
        (r) => (r.parts.includes(selector) || r.parts.includes(element)) && /background:\s*var\(--/.test(r.body),
      )
      expect(opaque, selector).toBe(true)
    }
    // A table widens only as far as it needs and scrolls within itself if wider.
    const table = widening.find((r) => r.parts.includes('.article-body table'))!
    expect(table.body).toMatch(/width:\s*max-content/)
    expect(table.body).toMatch(/min-width:\s*100%/)
    // Visible focus (spec §8): while keyboard focus is in the right menu, the
    // menu rises above the blocks and takes an opaque background; otherwise the
    // focus ring of a link under a block would be invisible.
    const focus = rules.find((r) => r.parts.includes('.in-this-article:focus-within'))
    expect(focus, '.in-this-article:focus-within').toBeDefined()
    expect(focus!.body).toMatch(/background:\s*var\(--bg\)/)
    const blockLayer = Math.max(...widening.map((r) => zIndex(r.body)).filter((z) => Number.isFinite(z)))
    expect(zIndex(focus!.body)).toBeGreaterThan(blockLayer)
    // Measure: the right edge of the right column; 52rem cap when it is empty.
    const css = linkedCss(read('glossary/index.html'))
    expect(css).toMatch(/(?:^|[}\s])table\s*\{[^}]*overflow-x:\s*auto/)
    expect(css).toMatch(/\.article-layout\s*\{\s*--wide-measure:\s*calc\(20rem \+ 50cqi\)/)
    expect(css).toMatch(/\.article-layout--no-right\s*\{\s*--wide-measure:\s*min\(52rem,\s*20rem \+ 50cqi\)/)
  })

  it('side menus are sticky, in pure CSS', () => {
    const css = linkedCss(read('glossary/index.html'))
    expect(css).toMatch(/\.series-side-menu[^{]*\{[^}]*position:\s*sticky/)
    expect(css).toMatch(/\.in-this-article[^{]*\{[^}]*position:\s*sticky/)
  })
})

describe('hreflang pairs with the Turkish edition', () => {
  const ALTERNATE = /<link rel="alternate" hreflang="([^"]+)" href="([^"]+)">/g

  it('every indexed page names itself and its Turkish page; noindex pages and the 404 name none', () => {
    const wrong: string[] = []
    let paired = 0
    const noTurkishPage: string[] = []
    for (const { path, html } of allPages()) {
      const links = [...html.matchAll(ALTERNATE)].map((m) => [m[1], m[2]])
      const urlPath = '/' + path.replace(/index\.html$/, '')
      if (path === '404.html' || html.includes(NOINDEX)) {
        if (links.length > 0) wrong.push(`${path}: hreflang on a page that is not indexed`)
        continue
      }
      if (turkishPath(urlPath) === undefined) {
        wrong.push(`${path}: indexed page with no Turkish pair in the glossary`)
        continue
      }
      const tr = turkishPage(urlPath)
      if (tr === undefined) {
        // A term the Turkish edition keeps as an entry on /sozluk/ (terms.tsv,
        // page_tr): there is no Turkish page to name, so no link is printed.
        if (links.length > 0) wrong.push(`${path}: hreflang to a Turkish page that does not exist`)
        noTurkishPage.push(urlPath)
        continue
      }
      const self = SITE + urlPath
      const expected = [
        ['en', self],
        ['tr', TURKISH_SITE + tr],
        ['x-default', self],
      ]
      if (JSON.stringify(links) !== JSON.stringify(expected)) wrong.push(`${path}: ${JSON.stringify(links)}`)
      else paired += 1
    }
    expect(wrong).toEqual([])
    expect(paired).toBeGreaterThan(100)
    // Only glossary terms can be without a Turkish page, and today this one is.
    expect(noTurkishPage.sort()).toEqual(['/glossary/linehaul/'])
  })
})
