// site/src/lib/mapInput.ts
//
// The map pages do not read the collections directly; this file first turns
// the series into SeriesLink. So the "is it published" decision is made in
// one place, and mapStatus.ts stays unaware of astro:content and testable
// with unit tests.

import { findStage, MAP, type Phase, type PhaseSlug } from '../data/map'
import { seriesArticles } from './tree'
import type { SeriesLink } from './mapStatus'

type RawSeries = {
  id: string
  data: { title: string; algorithms: string[] }
}

/** Builds the list of links the map reads from the series collection. */
export function seriesLinks(
  series: RawSeries[],
  articles: Parameters<typeof seriesArticles>[0],
): SeriesLink[] {
  return series.map((s) => {
    const [area, seriesSlug] = s.id.split('/')
    const members = seriesArticles(articles, area, seriesSlug)
    const published = members.filter((article) => article.status === 'published')
    return {
      id: s.id,
      title: s.data.title,
      url: `/${area}/${seriesSlug}/`,
      algorithms: s.data.algorithms,
      published: published.length > 0,
      articleCount: published.length,
    }
  })
}

/** The head of the breadcrumbs: the stage's phase; empty for Foundations. */
export function phaseCrumb(areaId: string): { name: string; url: string }[] {
  const found = findStage(areaId)
  if (!found) return []
  return [{ name: found.phase.name, url: `/${found.phase.slug}/` }]
}

/** Returns the phase with this slug; stops with an explanation if MAP has none. */
export function getPhase(slug: PhaseSlug): Phase {
  const phase = MAP.find((p) => p.slug === slug)
  if (!phase) throw new Error(`Phase "${slug}" is not in src/data/map.ts.`)
  return phase
}
