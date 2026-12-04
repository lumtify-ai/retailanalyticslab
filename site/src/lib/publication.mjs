// site/src/lib/publication.mjs
//
// `status: draft` articles are still built as pages — the series cover links
// to them — but they are neither indexed nor put in the sitemap. The site's
// whole strategy rests on being quoted by AI tools; a first crawl that finds
// six one-sentence placeholder pages is the first impression hardest to undo.
//
// Why .mjs: astro.config.mjs imports this module. Astro can resolve
// TypeScript sources while loading its configuration, but the configuration
// loading path is a detail that changes between Astro versions, and if this
// file failed to load the result would be something quiet like "the sitemap is
// a little too full". Plain ESM loads under any conditions. It is still a pure
// function with unit tests (tests/publication.test.ts).

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { extname, join, relative, sep } from 'node:path'
import matter from 'gray-matter'

/**
 * Turns an article id (`transfer/block-transfer/results`) into an absolute
 * URL. The same rule as `articleUrl` in src/lib/path.ts; repeated here on the
 * ESM side because this module cannot import TypeScript.
 *
 * @param {string} id
 * @returns {string}
 */
export function articleUrlFromId(id) {
  return `/${id}/`
}

/**
 * The URLs of `status: draft` articles under `src/content/article`.
 *
 * @param {string} articleRoot absolute path of the `src/content/article` directory
 * @returns {string[]}
 */
export function draftArticleUrls(articleRoot) {
  if (!existsSync(articleRoot)) return []

  const urls = []

  /** @param {string} dir */
  function walk(dir) {
    for (const name of readdirSync(dir)) {
      if (name.startsWith('.')) continue
      const fullPath = join(dir, name)
      if (statSync(fullPath).isDirectory()) {
        walk(fullPath)
        continue
      }
      if (extname(name) !== '.mdx') continue
      const { data } = matter(readFileSync(fullPath, 'utf-8'))
      // The schema default is "published"; only an explicit draft is filtered.
      if (data.status !== 'draft') continue
      const id = relative(articleRoot, fullPath).slice(0, -'.mdx'.length).split(sep).join('/')
      urls.push(articleUrlFromId(id))
    }
  }

  walk(articleRoot)
  return urls
}

/**
 * The off-map shelf; never left out. The same value as `FOUNDATIONS` in
 * src/data/map.ts — repeated here because this module cannot import
 * TypeScript.
 */
export const FOUNDATIONS = 'foundations'

/**
 * Whether at least one of the `.mdx` articles in a directory is published.
 *
 * @param {string} dir
 * @returns {boolean}
 */
function hasPublishedArticle(dir) {
  if (!existsSync(dir)) return false
  for (const name of readdirSync(dir)) {
    if (name.startsWith('.')) continue
    const fullPath = join(dir, name)
    if (statSync(fullPath).isDirectory()) {
      if (hasPublishedArticle(fullPath)) return true
      continue
    }
    if (extname(name) !== '.mdx') continue
    const { data } = matter(readFileSync(fullPath, 'utf-8'))
    if (data.status !== 'draft') return true
  }
  return false
}

/**
 * The URLs (`/<stage>/`) of stages whose page is built but which are not
 * active.
 *
 * A stage page is built for every area file, because a draft series'
 * breadcrumbs link to it. If the stage is not active its page behaves like a
 * draft article: it prints noindex (src/pages/[area]/index.astro) and stays
 * out of the sitemap. The rule is the file-level counterpart of `isStageActive`
 * in src/lib/mapStatus.ts: a stage is active if at least one non-draft article
 * sits under `article/<area>/`. The two are equivalent because the pre-build
 * validation enforces three things: every series covers at least one algorithm
 * of its own stage (src/lib/validate.ts), every article is inside a defined
 * series, and no single article sits directly under a map stage
 * (src/lib/treeShape.ts · validateAreaMap; single articles only in
 * Foundations). Without the third, a single article under a stage would put
 * the page in the sitemap while the page kept printing noindex. The
 * equivalence is also tested on the real content in
 * tests/publication.test.ts.
 *
 * @param {string} areaRoot absolute path of the `src/content/area` directory
 * @param {string} articleRoot absolute path of the `src/content/article` directory
 * @returns {string[]}
 */
export function inactiveStageUrls(areaRoot, articleRoot) {
  if (!existsSync(areaRoot)) return []
  return readdirSync(areaRoot)
    .filter((name) => extname(name) === '.md' && !name.startsWith('.'))
    .map((name) => name.slice(0, -'.md'.length))
    .filter((area) => area !== FOUNDATIONS && !hasPublishedArticle(join(articleRoot, area)))
    .map((area) => `/${area}/`)
}

/**
 * The cover URLs (`/<stage>/<series>/`) of series with no published article,
 * plus their demo URLs (`/<stage>/<series>/demo/`) if `demo: true`.
 *
 * A series whose articles are all `draft` (or which has no article yet)
 * behaves like its articles: its cover and demo are built but print noindex
 * (src/pages/[area]/[series]/index.astro and demo.astro) and stay out of the
 * sitemap. The rule is the file-level counterpart of the `published` field of
 * `seriesLinks` in src/lib/mapInput.ts.
 *
 * @param {string} seriesRoot absolute path of the `src/content/series` directory
 * @param {string} articleRoot absolute path of the `src/content/article` directory
 * @returns {string[]}
 */
export function draftSeriesUrls(seriesRoot, articleRoot) {
  if (!existsSync(seriesRoot)) return []
  const urls = []
  for (const area of readdirSync(seriesRoot)) {
    if (area.startsWith('.')) continue
    const areaDir = join(seriesRoot, area)
    if (!statSync(areaDir).isDirectory()) continue
    for (const name of readdirSync(areaDir)) {
      if (name.startsWith('.') || extname(name) !== '.md') continue
      const series = name.slice(0, -'.md'.length)
      if (hasPublishedArticle(join(articleRoot, area, series))) continue
      const cover = `/${area}/${series}/`
      const { data } = matter(readFileSync(join(areaDir, name), 'utf-8'))
      urls.push(cover)
      if (data.demo === true) urls.push(`${cover}demo/`)
    }
  }
  return urls
}

/**
 * Builds the filter for @astrojs/sitemap. Pages arrive as absolute URLs.
 *
 * @param {string[]} excluded paths from the site root (`/…/`)
 * @returns {(page: string) => boolean}
 */
export function sitemapFilter(excluded) {
  const set = new Set(excluded)
  return (page) => !set.has(new URL(page).pathname)
}
