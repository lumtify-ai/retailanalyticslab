// site/tests/networkMap.test.ts
//
// The map of the Network Design demo (src/lib/networkMap.ts): the spacing of stores that overlap, the grouping of the
// markers, the title of the picture and the contrast of its colours. Turkey's outline and the projection are demoMap.ts's.
import { describe, expect, it } from 'vitest'
import { mapPoint, type Point } from '../src/lib/demoMap'
import { NETWORK_STYLE, labelPlace, markerGroups, networkTitle, spacedPoints, type NetworkPlaces } from '../src/lib/networkMap'

const places: NetworkPlaces = {
  // Six on the same point, one on top of Gebze, two on their own.
  stores: [...Array.from({ length: 6 }, () => [28.98, 41.02] as Point), [29.43, 40.8], [41.27, 39.9], [35.49, 38.72]],
  facilities: { GEBZE: { name: 'Gebze', point: [29.43, 40.8] }, ANKARA: { name: 'Ankara', point: [32.56, 39.97] } },
}
const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1])

describe('the network map', () => {
  it('spaces stores that overlap, leaves a lone one in place, clears the facility', () => {
    const p = spacedPoints(places)
    for (let i = 0; i < p.length; i++) {
      for (let j = 0; j < i; j++) expect(distance(p[i], p[j]), `${i}-${j}`).toBeGreaterThan(8)
      for (const f of Object.values(places.facilities)) {
        expect(distance(p[i], mapPoint(f.point).map(Number)), String(i)).toBeGreaterThan(10)
      }
      expect(distance(p[i], mapPoint(places.stores[i]).map(Number)), String(i)).toBeLessThan(25)
    }
    expect(p[7]).toEqual(mapPoint(places.stores[7]).map(Number))
    expect(spacedPoints(places)).toEqual(p) // the same in every build
  })

  it('groups the stores by facility and transport; rejects an unknown code and a wrong length', () => {
    const p = spacedPoints(places)
    const g = markerGroups({ facility: 'ANKARA', stores: 'tttpptT-P' }, p)
    expect(g.map((x) => [x.code, x.points.length])).toEqual([['t', 4], ['p', 2], ['T', 1], ['P', 1], ['-', 1]])
    expect(g[2].points).toEqual([p[6]])
    // The facility is told apart by shape too, the transport by the fill: colour carries no information alone.
    expect(new Set(g.map((x) => `${x.shape} ${x.style.split(' ').pop()}`)).size).toBe(5)
    expect(g[0].shape).not.toBe(g[2].shape)
    expect(() => markerGroups({ stores: 'tttpptt-x' }, p)).toThrow()
    expect(() => markerGroups({ stores: 'tt' }, p)).toThrow()
    expect(() => markerGroups({ stores: 'tttpptT-p' }, p)).toThrow() // a store served by a second facility that is not there
  })

  it("a facility's name covers no store and no facility, and stands near it", () => {
    const p = spacedPoints(places)
    for (const [id, { name, point }] of Object.entries(places.facilities)) {
      const [x, y] = labelPlace(id, places, p)
      expect(distance([x, y], mapPoint(point).map(Number)), name).toBeLessThan(60)
      const obstacles = [...p, ...Object.values(places.facilities).map((f) => mapPoint(f.point).map(Number))]
      // The box of the text: from 13 above the baseline to 1 below it, half a width of 4.8 per letter.
      expect(obstacles.filter(([a, b]) => Math.abs(a - x) < 4.8 * name.length && b > y - 13 && b < y + 1), name).toEqual([])
    }
  })

  it("the second facility's name does not touch Gebze's", () => {
    const p = spacedPoints(places)
    // With Gebze's name where Ankara's would go on its own, Ankara's moves.
    const place = labelPlace('ANKARA', places, p)
    const [x, y] = labelPlace('ANKARA', places, p, { name: 'Gebze', place })
    expect(Math.abs(x - place[0]) > 4.8 * ('Ankara'.length + 'Gebze'.length) || Math.abs(y - place[1]) > 14).toBe(true)
  })

  it('the title gives the counts', () => {
    expect(networkTitle(places, { facility: 'ANKARA', stores: 'tttpptT-P' })).toBe(
      'A map of Turkey with 9 stores. Gebze serves 6 stores: 4 mostly by lorry, 2 mostly by part load. ' +
        'The second facility is Ankara; it serves 2 stores: 1 mostly by lorry, 1 mostly by part load. 1 store without goods.',
    )
    expect(networkTitle(places, { stores: 'ttttttttt' })).toBe(
      'A map of Turkey with 9 stores. Gebze serves 9 stores: 9 mostly by lorry, 0 mostly by part load.',
    )
  })

  it("the second facility's colour stands out from the map's ground by at least 4.5:1 in both themes", () => {
    const luminance = (hex: string) =>
      [1, 3, 5]
        .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
        .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
        .reduce((t, c, i) => t + c * [0.2126, 0.7152, 0.0722][i], 0)
    const [light, dark] = [...NETWORK_STYLE.join('\n').matchAll(/--net-second-colour: (#[0-9a-f]{6})/g)].map(([, colour]) => luminance(colour))
    expect((luminance('#fbfbfc') + 0.05) / (light + 0.05)).toBeGreaterThan(4.5)
    expect((dark + 0.05) / (luminance('#0f172a') + 0.05)).toBeGreaterThan(4.5)
  })
})
