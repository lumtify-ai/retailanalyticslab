// site/tests/mapInput.test.ts

import { describe, expect, it } from 'vitest'
import { getPhase, phaseCrumb, seriesLinks } from '../src/lib/mapInput'

function article(id: string, status: string) {
  return { id, data: { title: id, type: 'story', order: 1, status, summary: '' } }
}

const SERIES = [
  { id: 'rpt/repeat-order', data: { title: 'Repeat order', algorithms: ['repeat-order-quantity'] } },
  { id: 'markdown/markdown-calendar', data: { title: 'Markdown calendar', algorithms: ['markdown'] } },
]

describe('seriesLinks', () => {
  it('builds the URL from the collection id and carries the lists', () => {
    const [rpt] = seriesLinks(SERIES, [])
    expect(rpt).toMatchObject({
      id: 'rpt/repeat-order',
      title: 'Repeat order',
      url: '/rpt/repeat-order/',
      algorithms: ['repeat-order-quantity'],
    })
    expect(rpt).not.toHaveProperty('mentions')
  })

  it('a series with at least one published article is published; one with only drafts is not', () => {
    const links = seriesLinks(SERIES, [
      article('rpt/repeat-order/a', 'draft'),
      article('rpt/repeat-order/b', 'published'),
      article('markdown/markdown-calendar/a', 'draft'),
    ])
    expect(links.map((l) => l.published)).toEqual([true, false])
  })

  it('a series with no articles is not published', () => {
    expect(seriesLinks(SERIES, []).every((l) => !l.published)).toBe(true)
  })

  it('articleCount counts only published articles', () => {
    const [rpt, markdown] = seriesLinks(SERIES, [
      article('rpt/repeat-order/a', 'draft'),
      article('rpt/repeat-order/b', 'published'),
      article('rpt/repeat-order/c', 'published'),
      article('markdown/markdown-calendar/a', 'draft'),
    ])
    expect(rpt.articleCount).toBe(2)
    expect(markdown.articleCount).toBe(0)
  })
})

describe('phaseCrumb', () => {
  it("gives the stage's phase", () => {
    expect(phaseCrumb('replenishment')).toEqual([{ name: 'In-season', url: '/in-season/' }])
    expect(phaseCrumb('range-plan')).toEqual([{ name: 'Pre-season', url: '/pre-season/' }])
  })

  it('gives Other processes for the stages of the third phase', () => {
    expect(phaseCrumb('business-intelligence')).toEqual([
      { name: 'Other processes', url: '/other-processes/' },
    ])
    expect(phaseCrumb('sourcing')).toEqual([{ name: 'Other processes', url: '/other-processes/' }])
  })

  it('is empty for Foundations', () => {
    expect(phaseCrumb('foundations')).toEqual([])
  })
})

describe('getPhase', () => {
  it('returns the phase with this slug', () => {
    expect(getPhase('in-season').stages).toHaveLength(5)
    expect(getPhase('other-processes').stages).toHaveLength(4)
  })
})
