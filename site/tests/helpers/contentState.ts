// site/tests/helpers/contentState.ts
//
// Derives the values the tests expect from the real content: which series is
// published, which algorithm and stage is active, which page should print
// noindex. Hand-written numbers ("4 active algorithms", "12 inactive stages")
// broke the tests on the Turkish site every time another series went live;
// this module replaces them.
//
// It deliberately does not use the stage rule in src/lib/publication.mjs: that
// rule counts a stage as active by looking at the `article/<stage>/` folder,
// whereas this module goes from the `algorithms` list in the series
// frontmatter (the same route as isStageActive on the site). If the two routes
// disagree, a test fails.
//
// Every reader tolerates a missing collection folder: this edition starts with
// no articles, and `src/content/article/` may hold only a `.gitkeep` or not
// exist at all.

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import matter from 'gray-matter'
import { findAlgorithm, MAP } from '../../src/data/map'

const CONTENT = fileURLToPath(new URL('../../src/content/', import.meta.url))
export const AREA_ROOT = join(CONTENT, 'area')
export const SERIES_ROOT = join(CONTENT, 'series')
export const ARTICLE_ROOT = join(CONTENT, 'article')

/** Entries of a directory, or none if it does not exist. */
function list(dir: string): string[] {
  return existsSync(dir) ? readdirSync(dir) : []
}

/** Frontmatter of the `.mdx` articles in a folder; does not descend into subfolders. */
function articles(dir: string): { slug: string; status: string }[] {
  return list(dir)
    .filter((name) => extname(name) === '.mdx' && !name.startsWith('.'))
    .map((name) => {
      const { data } = matter(readFileSync(join(dir, name), 'utf-8'))
      // The schema default is published (src/content.config.ts).
      return { slug: name.slice(0, -'.mdx'.length), status: data.status ?? 'published' }
    })
}

export type SeriesState = {
  area: string
  series: string
  url: string
  /** Frontmatter `title` — the name the series label and card print. */
  title: string
  algorithms: string[]
  demo: boolean
  published: boolean
}

/** Every series file and whether it is published. */
export function seriesList(): SeriesState[] {
  const result: SeriesState[] = []
  for (const area of list(SERIES_ROOT)) {
    const areaDir = join(SERIES_ROOT, area)
    if (!statSync(areaDir).isDirectory()) continue
    for (const name of readdirSync(areaDir)) {
      if (extname(name) !== '.md') continue
      const series = name.slice(0, -'.md'.length)
      const { data } = matter(readFileSync(join(areaDir, name), 'utf-8'))
      result.push({
        area,
        series,
        url: `/${area}/${series}/`,
        title: String(data.title),
        algorithms: data.algorithms ?? [],
        demo: data.demo === true,
        published: articles(join(ARTICLE_ROOT, area, series)).some((a) => a.status === 'published'),
      })
    }
  }
  return result
}

/** A series' number of published articles — from the same source as the
 *  number SeriesCard and the series cover list print (src/lib/mapInput.ts ·
 *  seriesLinks uses the same `status: published` filter). */
export function publishedArticleCount(area: string, series: string): number {
  return articles(join(ARTICLE_ROOT, area, series)).filter((a) => a.status === 'published').length
}

/** Algorithms covered by a published series. */
export function activeAlgorithms(): Set<string> {
  return new Set(seriesList().filter((s) => s.published).flatMap((s) => s.algorithms))
}

/** Map stages with at least one active algorithm. */
export function activeStages(): Set<string> {
  return new Set(
    [...activeAlgorithms()]
      .map((id) => findAlgorithm(id)?.stage.slug)
      .filter((slug): slug is string => slug !== undefined),
  )
}

/** Area ids under src/content/area. */
export function areaFiles(): Set<string> {
  return new Set(
    list(AREA_ROOT)
      .filter((name) => extname(name) === '.md')
      .map((name) => name.slice(0, -'.md'.length)),
  )
}

/** Map stages; for each, whether it has an area file and whether it is active. */
export function stages(): { slug: string; phase: string; hasArea: boolean; active: boolean }[] {
  const areas = areaFiles()
  const active = activeStages()
  return MAP.flatMap((phase) =>
    phase.stages.map((stage) => ({
      slug: stage.slug,
      phase: phase.slug,
      hasArea: areas.has(stage.slug),
      active: active.has(stage.slug),
    })),
  )
}

/** URLs of stages whose page is built but which are not active. */
export function expectedInactiveStageUrls(): string[] {
  return stages()
    .filter((s) => s.hasArea && !s.active)
    .map((s) => `/${s.slug}/`)
}

/** URLs of `status: draft` articles (in a series and single). */
export function expectedDraftArticleUrls(): string[] {
  const result: string[] = []
  for (const area of list(ARTICLE_ROOT)) {
    const areaDir = join(ARTICLE_ROOT, area)
    if (!statSync(areaDir).isDirectory()) continue
    for (const a of articles(areaDir)) {
      if (a.status === 'draft') result.push(`/${area}/${a.slug}/`)
    }
    for (const series of readdirSync(areaDir)) {
      const seriesDir = join(areaDir, series)
      if (!statSync(seriesDir).isDirectory()) continue
      for (const a of articles(seriesDir)) {
        if (a.status === 'draft') result.push(`/${area}/${series}/${a.slug}/`)
      }
    }
  }
  return result
}

/** Cover and (if any) demo URLs of series with no published article. */
export function expectedDraftSeriesUrls(): string[] {
  return seriesList()
    .filter((s) => !s.published)
    .flatMap((s) => (s.demo ? [s.url, `${s.url}demo/`] : [s.url]))
}

/** Every URL that should print noindex. */
export function expectedNoindex(): string[] {
  return [
    ...expectedDraftArticleUrls(),
    ...expectedInactiveStageUrls(),
    ...expectedDraftSeriesUrls(),
  ].sort()
}

/** Slugs of all of a series' articles, in reading order (`order`) — drafts
 *  included. The article page's side menu and the mobile series box list the
 *  whole series (src/lib/tree.ts · seriesArticles). */
export function seriesOrder(area: string, series: string): string[] {
  const dir = join(ARTICLE_ROOT, area, series)
  return list(dir)
    .filter((name) => extname(name) === '.mdx' && !name.startsWith('.'))
    .map((name) => {
      const { data } = matter(readFileSync(join(dir, name), 'utf-8'))
      return { slug: name.slice(0, -'.mdx'.length), order: Number(data.order) }
    })
    .sort((a, b) => a.order - b.order)
    .map((a) => a.slug)
}
