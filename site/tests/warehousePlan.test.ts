// site/tests/warehousePlan.test.ts
import { describe, expect, it } from 'vitest'
import { pathPoints, planNote, planSize, planTitle, reserveArea, slotMarks, tourOpacity, tourPath, type Plan } from '../src/lib/warehousePlan'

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

  it('with level plans the plan of the tours is "the large plan" and the crowd in the time is named; without them the text is the old one', () => {
    const plan = { aisles: [1.5, 4.5] } as Plan
    expect(planNote(plan)).toMatch(/^The plan looks/)
    expect(planNote(plan)).not.toContain('crowded')
    const withLevels = planNote({ ...plan, levels: [] })
    expect(withLevels).toMatch(/^The large plan looks/)
    expect(withLevels).toContain('when the warehouse is crowded is in it too. A late order')
  })

  it('a tour written short passes the same corners, and a slot is drawn once', () => {
    const plan = { aisles: [1.5, 4.5], bays: [0.7, 2.1], size: 2.8, tours: [{ slots: [[1.5, 0.7], [4.5, 2.1]] }, { slots: [[1.5, 0.7]] }] } as Plan
    const path = [[3, -7], [3, 0], [1.5, 0], [1.5, 0.7], [1.5, 0], [3, 0], [3, -7]]
    let [x, y] = [NaN, NaN]
    const corners = [...tourPath(plan, path).matchAll(/M([\d.]+) ([\d.]+)|H([\d.]+)|V([\d.]+)/g)].map(([, mx, my, h, v]) => {
      ;[x, y] = mx ? [Number(mx), Number(my)] : [h ? Number(h) : x, v ? Number(v) : y]
      return [x, y]
    })
    expect(corners).toEqual(pathPoints(plan, path).split(' ').map((n) => n.split(',').map(Number)))
    expect(() => tourPath(plan, [[0, 0], [1, 1]])).toThrow('cuts a corner')
    expect(slotMarks(plan).match(/M/g)).toHaveLength(2)
  })
  it('a plan with a returns desk takes the desk in and carries its own title; without one the size and the title are the old ones', () => {
    const plan = { aisles: [1.5, 4.5], bays: [0.7, 2.1], size: 2.8, dispatch: [3, -7], tours: [] } as unknown as Plan
    expect(planSize(plan).width).toBe(Math.round((6 + 2.8) * 12.5))
    expect(reserveArea(plan)).toBeUndefined()
    expect(planTitle(plan, 4)).toContain('4 orders')
    const withDesk = { ...plan, dispatch: [9, -7], desk: { name: 'Returns desk', reserve_x: 7.5 }, title: 'One cart' } as Plan
    const { width } = planSize(withDesk)
    expect(width).toBe(Math.round((12 + 2.8) * 12.5))
    expect(planTitle(withDesk, 0)).toBe('One cart')
    // The frame stays open at the right edge of the picture; its left side is past the shelf of the last pick aisle.
    const [, right, left] = reserveArea(withDesk)!.d.match(/^M([\d.]+) [\d.]+H([\d.]+)V/)!.map(Number)
    expect(right).toBeCloseTo(width, 0)
    expect(left).toBeGreaterThan((6 + 1.4) * 12.5 - 1)
  })
})
