// site/tests/map.test.ts
//
// Checks the shape of the single-source data file of Lumtify's planning map:
// three phases, fifteen stages, thirty-four algorithms; numbers unbroken;
// slugs and ids unique and URL-safe (spec §0.1 items 8 and 10). English names
// and slugs come from glossary/site.tsv.
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  axisContinues,
  findAlgorithm,
  findStage,
  FOUNDATIONS,
  MAP,
  RESERVED_ROOT_NAMES,
} from '../src/data/map'

const SLUG_SHAPE = /^[a-z0-9]+(-[a-z0-9]+)*$/

describe('MAP', () => {
  it('three phases, fifteen stages, thirty-four algorithms', () => {
    expect(MAP.map((p) => p.slug)).toEqual(['pre-season', 'in-season', 'other-processes'])
    expect(MAP.map((p) => p.name)).toEqual(['Pre-season', 'In-season', 'Other processes'])
    expect(MAP.map((p) => p.stages.length)).toEqual([6, 5, 4])

    const algorithmCount = (phase: (typeof MAP)[number]) =>
      phase.stages.reduce((sum, s) => sum + s.algorithms.length, 0)
    expect(MAP.map(algorithmCount)).toEqual([10, 9, 15])
    expect(MAP.map(algorithmCount).reduce((t, n) => t + n, 0)).toBe(34)
  })

  it('stage numbers run unbroken from 1 to 15 across the three phases', () => {
    const numbers = MAP.flatMap((p) => p.stages.map((s) => s.no))
    expect(numbers).toEqual(Array.from({ length: 15 }, (_, i) => i + 1))
  })

  it('stages are spread over the phases in the order of spec §0.1 item 8', () => {
    expect(MAP.map((p) => p.stages.map((s) => s.slug))).toEqual([
      ['mfp', 'range-plan', 'product-strategy', 'collection', 'assortment', 'store-clustering'],
      ['allocation', 'replenishment', 'rpt', 'transfer', 'markdown'],
      ['sourcing', 'business-intelligence', 'warehousing', 'crm'],
    ])
  })

  it('the algorithm list carries the spec §0.1 item 10 revision', () => {
    const algorithms = (slug: string) => findStage(slug)!.stage.algorithms
    expect(algorithms('rpt')).toEqual([
      { id: 'repeat-order-quantity', name: 'Repeat-order need and quantity' },
    ])
    expect(algorithms('transfer')).toEqual([
      { id: 'block-transfer', name: 'Block transfer' },
      { id: 'broken-size-transfer', name: 'Broken-size transfer (consolidation)' },
      { id: 'opening-closing-transfer', name: 'Store opening and closing transfers' },
    ])
    expect(algorithms('sourcing')).toEqual([
      { id: 'supplier-performance', name: 'Supplier performance and selection' },
    ])
    const crm = algorithms('crm').map((a) => a.id)
    expect(crm).toHaveLength(6)
    // The Turkish test also checked that ids retired before the revision
    // (dinamik-fiyatlama, kampanya-kitle, rpt-gereksinim, …) are gone. Those
    // ids never had English names, so there is nothing to check here; the
    // count of 34 above and the glossary comparison below hold the list.
  })

  it('every stage and algorithm has the slug and name of glossary/site.tsv', () => {
    // A name is decided once, in the glossary (CLAUDE.md). This test reads the
    // glossary so that the map cannot drift away from it.
    const tsv = readFileSync(
      fileURLToPath(new URL('../../glossary/site.tsv', import.meta.url)),
      'utf-8',
    )
    const rows = tsv
      .split(/\r?\n/)
      .slice(1)
      .filter(Boolean)
      .map((line) => line.split('\t'))
    const glossary = (kind: string) =>
      rows.filter((r) => r[0] === kind).map((r) => ({ slug: r[3], name: r[4] }))

    expect(MAP.map((p) => ({ slug: p.slug, name: p.name }))).toEqual(glossary('phase'))
    expect(MAP.flatMap((p) => p.stages.map((s) => ({ slug: s.slug, name: s.name })))).toEqual(
      glossary('stage'),
    )
    expect(
      MAP.flatMap((p) => p.stages.flatMap((s) => s.algorithms.map((a) => ({ slug: a.id, name: a.name })))),
    ).toEqual(glossary('algorithm'))
    expect(glossary('shelf')).toEqual([{ slug: FOUNDATIONS, name: 'Foundations' }])
  })

  it('stage slugs and algorithm ids are unique', () => {
    const stageSlugs = MAP.flatMap((p) => p.stages.map((s) => s.slug))
    expect(new Set(stageSlugs).size).toBe(stageSlugs.length)

    const algorithmIds = MAP.flatMap((p) => p.stages.flatMap((s) => s.algorithms.map((a) => a.id)))
    expect(new Set(algorithmIds).size).toBe(algorithmIds.length)
  })

  it('no stage uses a reserved root name', () => {
    expect(RESERVED_ROOT_NAMES).toEqual([
      'pre-season',
      'in-season',
      'other-processes',
      'foundations',
      'glossary',
      'cast',
      'dataset',
    ])
    const stageSlugs = MAP.flatMap((p) => p.stages.map((s) => s.slug))
    const overlap = stageSlugs.filter((s) => RESERVED_ROOT_NAMES.includes(s))
    expect(overlap).toEqual([])
  })

  it('slugs and ids are lower case, ASCII, hyphenated', () => {
    for (const phase of MAP) {
      for (const stage of phase.stages) {
        expect(stage.slug).toMatch(SLUG_SHAPE)
        for (const algorithm of stage.algorithms) {
          expect(algorithm.id).toMatch(SLUG_SHAPE)
        }
      }
    }
  })

  it("findStage('rpt') finds the RPT stage in the in-season phase", () => {
    const result = findStage('rpt')
    expect(result?.phase.slug).toBe('in-season')
    expect(result?.stage.name).toBe('Repeat orders (RPT)')
    expect(result?.stage.no).toBe(9)
  })

  it("findStage('sourcing') finds the Sourcing stage in the other-processes phase", () => {
    const result = findStage('sourcing')
    expect(result?.phase.slug).toBe('other-processes')
    expect(result?.stage.no).toBe(12)
  })

  it("findStage('none') returns undefined", () => {
    expect(findStage('none')).toBeUndefined()
  })

  it("findAlgorithm('life-cycle-curve') is found in the range-plan stage", () => {
    const result = findAlgorithm('life-cycle-curve')
    expect(result?.stage.slug).toBe('range-plan')
  })

  it('names match glossary/site.tsv one to one', () => {
    expect(findStage('allocation')!.stage.name).toBe('Allocation')
    expect(findStage('transfer')!.stage.name).toBe('Store-to-store transfers')
    expect(findStage('mfp')!.stage.name).toBe('Merchandise Financial Planning (MFP)')
    expect(findStage('store-clustering')!.stage.name).toBe('Store clustering')
    expect(findStage('sourcing')!.stage.name).toBe('Sourcing and production')
  })

  it('the season axis continues only from Pre-season to In-season', () => {
    const [pre, inSeason, other] = MAP
    expect(axisContinues(pre, inSeason)).toBe(true)
    expect(axisContinues(inSeason, other)).toBe(false)
    expect(axisContinues(other, undefined)).toBe(false)
    expect(axisContinues(inSeason, pre)).toBe(false)
    expect(axisContinues(pre, other)).toBe(false)
  })

  it('FOUNDATIONS is a fixed off-map area name', () => {
    expect(FOUNDATIONS).toBe('foundations')
  })
})
