// site/tests/mapStatus.test.ts

import { describe, expect, it } from 'vitest'
import { findStage, MAP } from '../src/data/map'
import {
  algorithmStatus,
  isStageActive,
  phaseProgress,
  stageProgress,
  type SeriesLink,
} from '../src/lib/mapStatus'

const A: SeriesLink = {
  id: 'replenishment/automated-replenishment',
  title: 'Automated replenishment',
  url: '/replenishment/automated-replenishment/',
  algorithms: ['forecast-replenishment'],
  published: true,
  articleCount: 6,
}

const B: SeriesLink = {
  id: 'markdown/markdown',
  title: 'Markdown draft',
  url: '/markdown/markdown/',
  algorithms: ['markdown'],
  published: false,
  articleCount: 0,
}

const C: SeriesLink = {
  id: 'business-intelligence/lost-sales',
  title: 'Lost sales',
  url: '/business-intelligence/lost-sales/',
  algorithms: ['lost-sales'],
  published: true,
  articleCount: 2,
}

const BLOCK_TRANSFER: SeriesLink = {
  id: 'transfer/block-transfer',
  title: 'Block transfer',
  url: '/transfer/block-transfer/',
  algorithms: ['block-transfer'],
  published: true,
  articleCount: 7,
}

const RPT: SeriesLink = {
  id: 'rpt/repeat-order',
  title: 'Repeat order',
  url: '/rpt/repeat-order/',
  algorithms: ['repeat-order-quantity'],
  published: true,
  articleCount: 6,
}

describe('algorithmStatus', () => {
  it('a published covering series makes the algorithm active', () => {
    expect(algorithmStatus('forecast-replenishment', [A])).toEqual({
      kind: 'active',
      series: [{ title: A.title, url: A.url, articleCount: A.articleCount }],
    })
  })

  it('a draft series alone does not change the status', () => {
    expect(algorithmStatus('markdown', [B])).toEqual({ kind: 'faded' })
    expect(algorithmStatus('life-cycle-curve', [B])).toEqual({ kind: 'faded' })
  })

  it('a published series that does not cover the algorithm leaves it faded', () => {
    // The "mentions" notion was removed (spec §0.1 item 7): a series
    // mentioning another algorithm leaves no trace on the map.
    expect(algorithmStatus('lost-sales', [A])).toEqual({ kind: 'faded' })
  })

  it('there are only two states: active and faded', () => {
    const kinds = new Set(
      ['forecast-replenishment', 'lost-sales', 'markdown', 'routing'].map(
        (id) => algorithmStatus(id, [A, B, C]).kind,
      ),
    )
    expect([...kinds].sort()).toEqual(['active', 'faded'])
  })

  it('faded if nothing covers it', () => {
    expect(algorithmStatus('routing', [A, B, C])).toEqual({ kind: 'faded' })
  })
})

describe('isStageActive', () => {
  it('a stage is active if one of its algorithms is active', () => {
    expect(isStageActive(findStage('replenishment')!.stage, [A])).toBe(true)
    expect(isStageActive(findStage('markdown')!.stage, [B])).toBe(false)
  })

  it('no stage is active without series', () => {
    // The state of this edition before its first article.
    for (const phase of MAP) {
      for (const stage of phase.stages) {
        expect(isStageActive(stage, []), stage.slug).toBe(false)
      }
    }
  })
})

describe('stageProgress', () => {
  it("gives the number of active algorithms against the stage's total", () => {
    // The transfer stage has three algorithms: block-transfer,
    // broken-size-transfer, opening-closing-transfer. Only block-transfer is
    // published.
    expect(stageProgress(findStage('transfer')!.stage, [BLOCK_TRANSFER])).toEqual({
      active: 1,
      total: 3,
    })
  })

  it('a draft series does not count as active', () => {
    expect(stageProgress(findStage('markdown')!.stage, [B])).toEqual({ active: 0, total: 2 })
  })

  it('active is zero if no series covers the stage', () => {
    expect(stageProgress(findStage('mfp')!.stage, [])).toEqual({ active: 0, total: 1 })
  })
})

describe('phaseProgress', () => {
  it("sums the progress of all the phase's stages", () => {
    // In-season: allocation(2) + replenishment(1) + rpt(1) + transfer(3) +
    // markdown(2) = 9 algorithms. With A, BLOCK_TRANSFER, RPT three are active.
    const inSeason = MAP.find((phase) => phase.slug === 'in-season')!
    expect(phaseProgress(inSeason, [A, BLOCK_TRANSFER, RPT])).toEqual({ active: 3, total: 9 })
  })

  it('with no series everything is faded but the total does not change', () => {
    const inSeason = MAP.find((phase) => phase.slug === 'in-season')!
    expect(phaseProgress(inSeason, [])).toEqual({ active: 0, total: 9 })
  })
})
