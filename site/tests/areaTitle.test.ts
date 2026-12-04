// site/tests/areaTitle.test.ts
//
// A stage area's title is not repeated in frontmatter; it comes from the map.
// Only the off-map shelf (Foundations) carries its own title.
import { describe, expect, it } from 'vitest'
import { areaTitle } from '../src/lib/areaTitle'

describe('areaTitle', () => {
  it("takes a stage area's title from the map", () => {
    expect(areaTitle('rpt', {})).toBe('Repeat orders (RPT)')
    expect(areaTitle('replenishment', {})).toBe('Replenishment')
  })

  it("takes the off-map shelf's title from frontmatter", () => {
    expect(areaTitle('foundations', { title: 'Foundations' })).toBe('Foundations')
  })

  it('throws with the area id for an area that is neither on the map nor titled', () => {
    expect(() => areaTitle('unknown', {})).toThrowError(/unknown/)
  })
})
