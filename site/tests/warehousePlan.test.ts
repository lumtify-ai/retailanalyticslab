// site/tests/warehousePlan.test.ts
import { describe, expect, it } from 'vitest'
import { planNote, planTitle, tourOpacity, type Plan } from '../src/lib/warehousePlan'

describe('warehouse plan', () => {
  it('draws each tour stronger when there are few, and leaves the overlap readable when there are many', () => {
    for (const n of [1, 2, 3]) expect(tourOpacity(n), String(n)).toBe(0.4)
    expect(tourOpacity(6)).toBeLessThan(tourOpacity(3))
    expect(tourOpacity(6)).toBeGreaterThan(tourOpacity(12))
    for (const n of [12, 47, 200]) expect(tourOpacity(n), String(n)).toBe(0.16)
  })

  it('describes the example tour correctly for one and two tours too; a slot is defined where it first appears', () => {
    const text = planNote({ aisles: [1.5, 4.5] } as Plan)
    expect(text).toContain('when the tours are ranked by length (the shorter of the two if there are two in the middle)')
    expect(text).not.toContain('the other tours')
    expect(text.slice(text.indexOf('slot') - 40, text.indexOf('slot') + 10)).toContain('place on the shelf, its slot')
  })

  it('counts one tour and one order in the singular', () => {
    expect(planTitle({ tours: [{}] } as unknown as Plan, 1)).toContain('1 tour and 1 order on')
    expect(planTitle({ tours: [{}, {}] } as unknown as Plan, 1250)).toContain('2 tours and 1,250 orders on')
  })
})
