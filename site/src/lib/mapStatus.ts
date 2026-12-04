// site/src/lib/mapStatus.ts
//
// The "status" of an algorithm or a stage is not fixed on the map — it
// derives from which series are published. It is recomputed on every page
// build so that, when a series goes from draft to published, the map pages
// show the right colour without being edited by hand. There are two states: an
// algorithm is active if a published series covers it, faded otherwise. A
// series merely mentioning another algorithm leaves no trace on the map (spec
// §0.1 item 7: the "mentions" notion was removed because it confused readers).

import type { Phase, Stage } from '../data/map'

/** A series' link to the map. `id` is the collection id: 'rpt/repeat-order'. */
export type SeriesLink = {
  id: string
  title: string
  url: string // '/rpt/repeat-order/'
  algorithms: string[]
  published: boolean // has at least one `status: published` article
  articleCount: number // number of published articles — SeriesLabel prints "· N articles"
}

/** Enough to link back to a series; the rest of SeriesLink has nothing to do with display. */
export type SeriesRef = { title: string; url: string; articleCount: number }

export type AlgorithmStatus =
  | { kind: 'active'; series: SeriesRef[] }
  | { kind: 'faded' }

/** Progress of a stage or a phase: how many of its algorithms are active, out of how many. */
export type Progress = { active: number; total: number }

function toRef(series: SeriesLink): SeriesRef {
  return { title: series.title, url: series.url, articleCount: series.articleCount }
}

/**
 * Derives an algorithm's status. Only `published: true` series count — a
 * draft series does not count as covering, otherwise an article not yet
 * published would already look "covered" on the map page.
 */
export function algorithmStatus(algorithmId: string, series: SeriesLink[]): AlgorithmStatus {
  const published = series.filter((s) => s.published)

  const covering = published.filter((s) => s.algorithms.includes(algorithmId))
  if (covering.length > 0) {
    return { kind: 'active', series: covering.map(toRef) }
  }

  return { kind: 'faded' }
}

/** A stage is active if at least one of its algorithms is active. */
export function isStageActive(stage: Stage, series: SeriesLink[]): boolean {
  return stage.algorithms.some(
    (algorithm) => algorithmStatus(algorithm.id, series).kind === 'active',
  )
}

/** A stage's progress: how many of its algorithms are active, and its total number of algorithms. */
export function stageProgress(stage: Stage, series: SeriesLink[]): Progress {
  const active = stage.algorithms.filter(
    (algorithm) => algorithmStatus(algorithm.id, series).kind === 'active',
  ).length
  return { active, total: stage.algorithms.length }
}

/** A phase's progress: the sum of the progress of all its stages. */
export function phaseProgress(phase: Phase, series: SeriesLink[]): Progress {
  return phase.stages.reduce(
    (sum, stage) => {
      const progress = stageProgress(stage, series)
      return { active: sum.active + progress.active, total: sum.total + progress.total }
    },
    { active: 0, total: 0 },
  )
}
