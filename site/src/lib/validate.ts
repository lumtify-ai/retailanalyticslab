// site/src/lib/validate.ts
import { parseArticlePath } from './path'
import { findAlgorithm } from '../data/map'

export type ArticleInput = {
  id: string
  body: string
  data: {
    title: string
    type: 'story' | 'explainer' | 'technical' | 'results'
    order: number
    author?: string
    status?: string
  }
}

export type SeriesInput = {
  id: string
  data: { area: string; algorithms?: string[]; concept?: boolean }
}

/** An entry of the area collection. The body is read for the area page rules. */
export type AreaInput = {
  id: string
  body: string
}

const TERM_PATTERN = /<T\s+k=["']([^"']+)["']/g
const BRIDGE_PATTERN = /<Lumtify\b/
// A fenced code block opened with ``` or ~~~; it must start a line.
const CODE_BLOCK_PATTERN = /^[ \t]*(```|~~~)/m
// The author's identity is still an open question (design doc §14.1); this
// is the placeholder.
const AUTHOR_PLACEHOLDER = 'TBD'

/** Is every article's area and series defined? */
function validatePaths(
  articles: ArticleInput[],
  series: SeriesInput[],
  areas: AreaInput[],
): string[] {
  const areaIds = new Set(areas.map((a) => a.id))
  const seriesIds = new Set(series.map((s) => s.id))
  const errors: string[] = []

  for (const article of articles) {
    let path
    try {
      path = parseArticlePath(article.id)
    } catch (error) {
      errors.push((error as Error).message)
      continue
    }

    if (!areaIds.has(path.area)) {
      errors.push(
        `"${article.id}" belongs to an undefined area: "${path.area}". ` +
          `Add src/content/area/${path.area}.md.`,
      )
    }
    if (path.series && !seriesIds.has(`${path.area}/${path.series}`)) {
      errors.push(
        `"${article.id}" belongs to an undefined series: "${path.series}". ` +
          `Add src/content/series/${path.area}/${path.series}.md.`,
      )
    }
  }
  return errors
}

/**
 * Is every series' `data.area` the same as the folder it sits in?
 *
 * The hierarchy lives in the file path, not in metadata — articles already
 * follow this (the `article` schema has no `area`/`series` field). The series
 * collection, however, also carries `data.area` (see `content.config.ts`),
 * which lets the path and the metadata drift apart: the `id` comes from the
 * folder but `data.area` comes from frontmatter, and if the two are never
 * compared, a series with a misspelt `area` passes the build silently; it
 * merely drops off its own area page, and that page prints a broken link.
 */
function validateSeriesAreas(series: SeriesInput[]): string[] {
  const errors: string[] = []

  for (const s of series) {
    const [folderArea] = s.id.split('/')
    if (s.data.area !== folderArea) {
      errors.push(
        `The folder of series "${s.id}" points to the area "${folderArea}", ` +
          `but the "area" value in its frontmatter is "${s.data.area}". ` +
          `Set the "area" field in src/content/series/${s.id}.md to "${folderArea}".`,
      )
    }
  }
  return errors
}

/** Are the order values in a series unique and unbroken from 1? */
function validateOrder(articles: ArticleInput[]): string[] {
  const errors: string[] = []
  const groups = new Map<string, ArticleInput[]>()

  for (const article of articles) {
    const path = parseArticlePath(article.id)
    const key = path.series ? `${path.area}/${path.series}` : path.area
    groups.set(key, [...(groups.get(key) ?? []), article])
  }

  for (const [key, group] of groups) {
    const orders = group.map((a) => a.data.order).sort((a, b) => a - b)
    if (new Set(orders).size !== orders.length) {
      errors.push(`"${key}": the same order number is used by more than one article: ${orders.join(', ')}`)
      continue
    }
    const expected = orders.map((_, i) => i + 1)
    if (orders.join(',') !== expected.join(',')) {
      errors.push(`"${key}": the order does not run unbroken from 1: ${orders.join(', ')}`)
    }
  }
  return errors
}

/**
 * Does every series have at least one story and one results article?
 *
 * A concept series (`concept: true`, e.g. Business intelligence's Broken
 * sizes and slow-moving stock) consists of explainer articles that define a
 * measure; it needs no entry or exit gate. The other rules still apply to it
 * (Ruling R32).
 */
function validateSeriesContent(articles: ArticleInput[], series: SeriesInput[]): string[] {
  const errors: string[] = []

  for (const s of series) {
    if (s.data.concept === true) continue
    const members = articles.filter((a) => a.id.startsWith(`${s.id}/`))
    if (members.length === 0) continue

    const types = new Set(members.map((a) => a.data.type))
    if (!types.has('story')) {
      errors.push(`Series "${s.id}" has no article of type story — the series' entry gate is missing.`)
    }
    if (!types.has('results')) {
      errors.push(`Series "${s.id}" has no article of type results — the series' exit gate is missing.`)
    }
  }
  return errors
}

/** Is every term used in the glossary? */
function validateTerms(articles: ArticleInput[], terms: string[]): string[] {
  const errors: string[] = []
  const known = new Set(terms)

  for (const article of articles) {
    for (const match of article.body.matchAll(TERM_PATTERN)) {
      const key = match[1]
      if (!known.has(key)) {
        errors.push(
          `"${article.id}" refers to a term that is not in the glossary: "${key}". ` +
            `Add src/content/glossary/${key}.md.`,
        )
      }
    }
  }
  return errors
}

/**
 * The Lumtify bridge may appear only in the LAST article of a series.
 *
 * The funnel rule is the site's most expensive promise: a single point of
 * passage. Putting the bridge at the end of every article turns it into five
 * adverts and ends trust.
 *
 * The rule was first written as "only in results articles". When one more
 * article (the return calculation) was added after the results article at the
 * end of a series on the Turkish site, that definition became wrong: the
 * bridge belongs where the reader FINISHES the series, not on a given type of
 * article.
 */
function validateBridges(articles: ArticleInput[]): string[] {
  const lastOrders = new Map<string, number>()
  for (const article of articles) {
    const path = parseArticlePath(article.id)
    const key = path.series ? `${path.area}/${path.series}` : path.area
    lastOrders.set(key, Math.max(lastOrders.get(key) ?? 0, article.data.order))
  }

  return articles
    .filter((a) => BRIDGE_PATTERN.test(a.body))
    .filter((a) => {
      const path = parseArticlePath(a.id)
      const key = path.series ? `${path.area}/${path.series}` : path.area
      return a.data.order !== lastOrders.get(key)
    })
    .map(
      (a) =>
        `"${a.id}" contains the Lumtify bridge but is not the last article of its series ` +
        `(order ${a.data.order}). Single point of passage rule: the bridge sits at the ` +
        "end of the series' last article.",
    )
}

/**
 * Does a published article have a named author?
 *
 * Design doc §11: "Every article is signed by name." The placeholder `TBD`
 * goes into both the visible text and the JSON-LD; the rule passes as long as
 * no article is `published` and bites on the first day of publication.
 */
function validateAuthors(articles: ArticleInput[]): string[] {
  return articles
    .filter((a) => a.data.status === 'published' && a.data.author?.trim() === AUTHOR_PLACEHOLDER)
    .map(
      (a) =>
        `"${a.id}" is published but its author is still "${AUTHOR_PLACEHOLDER}". ` +
        'Every article is signed by name (design doc §11); the placeholder shows both on ' +
        "the page and in the JSON-LD author field. Write the real author's name or keep " +
        'the article in "draft" status.',
    )
}

/**
 * An area page contains no code (design doc §3).
 *
 * An area page defines a retail problem at the level of concepts; code
 * belongs to series and article pages. The template does not filter the body,
 * and cannot: filtered code would silently vanish. The rule is enforced here,
 * by breaking the build.
 */
function validateAreaBodies(areas: AreaInput[]): string[] {
  return areas
    .filter((area) => CODE_BLOCK_PATTERN.test(area.body))
    .map(
      (area) =>
        `Area page "${area.id}" contains a code block. ` +
        'An area page defines the problem at the level of concepts and contains no code ' +
        "(design doc §3); code belongs to the series' technical articles.",
    )
}

/**
 * Is every series' `algorithms` (covered) list consistent with the map
 * (src/data/map.ts)?
 *
 * Without this check, a misspelt algorithm id, or an algorithm of another
 * stage slipping into the `algorithms` list, would never break the build. The
 * result would be mapStatus.ts deriving the stage/algorithm status wrongly —
 * an algorithm appearing linked to no series, or to the wrong stage — and that
 * is never visible at build time.
 */
function validateSeriesAlgorithms(series: SeriesInput[]): string[] {
  const errors: string[] = []

  for (const s of series) {
    const [folderArea] = s.id.split('/')
    const algorithms = s.data.algorithms

    if (!algorithms || algorithms.length === 0) {
      errors.push(
        `The "algorithms" list of series "${s.id}" is empty or missing. A series must ` +
          'cover at least one algorithm — add the relevant algorithm id(s) from ' +
          `src/data/map.ts to the "algorithms" list in src/content/series/${s.id}.md; ` +
          'left empty, it is unclear which algorithm the series covers and the stage ' +
          'page cannot link this series to any algorithm.',
      )
    } else {
      for (const id of algorithms) {
        const found = findAlgorithm(id)
        if (!found) {
          errors.push(
            `The "algorithms" list of series "${s.id}" contains an id that is not on ` +
              `the map: "${id}". No such algorithm is defined in src/data/map.ts; ` +
              'correct the id or add it to the map.',
          )
        } else if (found.stage.slug !== folderArea) {
          errors.push(
            `Series "${s.id}" covers the algorithm "${id}", but on the map that ` +
              `algorithm belongs to the stage "${found.stage.slug}", not "${folderArea}". ` +
              'A series may only cover algorithms of its own stage in its ' +
              '"algorithms" list; otherwise the wrong stage looks active. If it ' +
              "only mentions another stage's algorithm, remove the id from the list.",
          )
        }
      }
    }
  }

  return errors
}

/** Runs every invariant. An empty array means the content is valid. */
export function validateAll(
  articles: ArticleInput[],
  series: SeriesInput[],
  areas: AreaInput[],
  terms: string[],
): string[] {
  const pathErrors = validatePaths(articles, series, areas)
  const seriesAreaErrors = validateSeriesAreas(series)
  // With broken paths, the order and series checks give meaningless output
  if (pathErrors.length > 0 || seriesAreaErrors.length > 0) {
    return [...pathErrors, ...seriesAreaErrors]
  }

  return [
    ...validateOrder(articles),
    ...validateSeriesContent(articles, series),
    ...validateTerms(articles, terms),
    ...validateBridges(articles),
    ...validateAuthors(articles),
    ...validateAreaBodies(areas),
    ...validateSeriesAlgorithms(series),
  ]
}
