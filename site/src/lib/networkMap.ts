// site/src/lib/networkMap.ts
//
// The Network Design demo's map: which facility serves each store, and mostly by which road. Drawn in
// src/components/NetworkMap.astro at build time; no JavaScript. The file it draws is written by
// cases/network-design/site_demo.py.
//
// The facility is told apart by colour and by shape, the transport by the fill: colour never carries information
// alone. The twenty maps of the twenty results share one country outline and one set of markers; both are defined
// once on the page (NetworkKey.astro).
//
// Tailwind scans sources (see demoMap.ts): no new utility class name may appear here.

import { MAP_HEIGHT, MAP_WIDTH, mapPoint, type Point } from './demoMap'

/** The places are the same in every result; the stores are in the order of `Assignment.stores`. */
export type NetworkPlaces = { stores: Point[]; facilities: Record<string, { name: string; point: Point }> }

/**
 * The assignment of one result. `facility`: the second facility; absent with Gebze alone. `stores`: one character
 * per store; t and p from Gebze, mostly by lorry and mostly by part load, T and P from the second facility, - a
 * store without goods.
 */
export type Assignment = { facility?: string; stores: string }

/** The sales of one result: a row per measurement (`value` and `extra` are text ready to print); only `note` if
 *  the days are today's. */
export type Sales = { rows: { name: string; value: string; extra?: string; verdict: string }[]; note: string }

type Pixel = [number, number]
type Marker = { code: string; shape: string; style: string; name: string }

/** The drawing and the key use the same order. */
export const MARKERS: Marker[] = [
  { code: 't', shape: 'net-circle', style: 'net-gebze full', name: 'From Gebze, mostly by lorry' },
  { code: 'p', shape: 'net-circle', style: 'net-gebze hollow', name: 'From Gebze, mostly by part load' },
  { code: 'T', shape: 'net-diamond', style: 'net-second full', name: 'From the second facility, mostly by lorry' },
  { code: 'P', shape: 'net-diamond', style: 'net-second hollow', name: 'From the second facility, mostly by part load' },
]
export const NO_GOODS: Marker = { code: '-', shape: 'net-circle', style: 'net-no-goods', name: 'A store without goods' }

const STORE_GAP = 9.5
const FACILITY_GAP = 13

/**
 * The SVG coordinates of the stores. Stores in the same city push each other apart so that they do not overlap, and
 * a facility pushes the stores on top of it. A store on its own stays where it is. All the facilities count, so
 * that the stores do not move when the network changes.
 */
export function spacedPoints(places: NetworkPlaces): Pixel[] {
  const p = places.stores.map((point) => mapPoint(point).map(Number) as Pixel)
  const facilities = Object.values(places.facilities).map(({ point }) => mapPoint(point).map(Number) as Pixel)
  /** The push from a to b; if they are on the same point, the index gives the direction. */
  const push = (a: Pixel, b: Pixel, gap: number, index: number): Pixel | undefined => {
    const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
    const d = Math.hypot(dx, dy)
    if (d >= gap) return undefined
    const angle = 2.4 * index
    const [x, y] = d > 0.01 ? [dx / d, dy / d] : [Math.cos(angle), Math.sin(angle)]
    return [x * (gap - d), y * (gap - d)]
  }
  for (let round = 0; round < 400; round++) {
    let moved = false
    for (let i = 0; i < p.length; i++) {
      for (let j = 0; j < i; j++) {
        const f = push(p[j], p[i], STORE_GAP, i)
        if (!f) continue
        p[i] = [p[i][0] + f[0] / 2, p[i][1] + f[1] / 2]
        p[j] = [p[j][0] - f[0] / 2, p[j][1] - f[1] / 2]
        moved = true
      }
      for (const t of facilities) {
        const f = push(t, p[i], FACILITY_GAP, i)
        if (!f) continue
        p[i] = [p[i][0] + f[0], p[i][1] + f[1]]
        moved = true
      }
    }
    if (!moved) break
  }
  return p.map(([x, y]) => [Number(x.toFixed(1)), Number(y.toFixed(1))])
}

/**
 * The middle of a facility's name (on the baseline): the place nearest the facility that covers no store and no
 * facility. In crowded Marmara the name goes outside the stores. `previous`: a name already on the map; the two do
 * not touch.
 */
export function labelPlace(id: string, places: NetworkPlaces, points: Pixel[], previous?: { name: string; place: Pixel }): Pixel {
  const { name, point } = places.facilities[id]
  const [x, y] = mapPoint(point).map(Number)
  const taken = [...points, ...Object.values(places.facilities).map((f) => mapPoint(f.point).map(Number) as Pixel)]
  const [width, height] = [4.8 * name.length + 6, 7 + 6]
  const candidates: Pixel[] = []
  for (let dy = -70; dy <= 70; dy += 2) for (let dx = -80; dx <= 80; dx += 4) candidates.push([dx, dy])
  candidates.sort((a, b) => Math.hypot(a[0] / 2, a[1]) - Math.hypot(b[0] / 2, b[1]))
  const place = candidates.find(
    ([dx, dy]) =>
      x + dx > width && x + dx < MAP_WIDTH - width && y + dy > height && y + dy < MAP_HEIGHT - height &&
      taken.every(([a, b]) => Math.abs(a - x - dx) > width || Math.abs(b - y - dy) > height) &&
      (!previous ||
        Math.abs(previous.place[0] - x - dx) > width + 4.8 * previous.name.length ||
        Math.abs(previous.place[1] - 6 - y - dy) > 2 * height),
  )
  if (!place) throw new Error(`network map: no room for the name "${name}"`)
  return [Number((x + place[0]).toFixed(1)), Number((y + place[1] + 6).toFixed(1))]
}

/** The stores that carry the same marker; a marker without a store is left out. */
export function markerGroups(assignment: Assignment, points: Pixel[]): (Marker & { points: Pixel[] })[] {
  const codes = [...assignment.stores]
  const allowed = assignment.facility ? 'tpTP-' : 'tp-'
  if (codes.length !== points.length || codes.some((code) => !allowed.includes(code))) {
    throw new Error(`network map: the assignment "${assignment.stores}" does not fit ${points.length} stores`)
  }
  return [...MARKERS, NO_GOODS]
    .map((marker) => ({ ...marker, points: points.filter((_, i) => codes[i] === marker.code) }))
    .filter((group) => group.points.length > 0)
}

/** The SVG's <title>; the same sentence is printed under the map. */
export function networkTitle(places: NetworkPlaces, { facility, stores }: Assignment): string {
  const count = (code: string) => [...stores].filter((x) => x === code).length
  const storesText = (n: number) => `${n} ${n === 1 ? 'store' : 'stores'}`
  const share = (t: string, p: string) =>
    `${storesText(count(t) + count(p))}: ${count(t)} mostly by lorry, ${count(p)} mostly by part load.`
  return [
    `A map of Turkey with ${storesText(stores.length)}.`,
    `Gebze serves ${share('t', 'p')}`,
    ...(facility ? [`The second facility is ${places.facilities[facility].name}; it serves ${share('T', 'P')}`] : []),
    ...(count('-') ? [`${storesText(count('-'))} without goods.`] : []),
  ].join(' ')
}

/** Added to the demo's <style> block only in a demo that carries a network map. */
export const NETWORK_STYLE = [
  '.demo { --net-second-colour: #a8480f }',
  '@media (prefers-color-scheme: dark) { .demo { --net-second-colour: #fbbf24 } }',
  '.demo .net-condition { font-size: .8125rem; line-height: 1.5; color: var(--muted); margin: -.6rem 0 1rem }',
  '.demo .net-sales { margin-top: 1.1rem; font-size: .875rem; line-height: 1.45 }',
  '.demo .net-sales table { display: table; width: 100%; margin: 0; font-size: inherit }',
  '.demo .net-sales caption { text-align: left; font-weight: 600; color: var(--strong); padding-bottom: .3rem }',
  '.demo .net-sales :is(th, td) { padding: .4rem .55rem; text-align: left; vertical-align: top; white-space: normal }',
  '.demo .net-sales thead th { font-size: .75rem; font-weight: 400; color: var(--muted) }',
  '.demo .net-sales tbody th { font-weight: 400; width: 38% }',
  '.demo .net-sales small { display: block; font-size: .75rem; color: var(--muted) }',
  '.demo .net-sales p { font-size: .8125rem; line-height: 1.5; margin: .5rem 0 0 }',
  '.net-defs { display: block }',
  '.demo .net-map { display: block; width: 100%; height: auto; margin-top: 1.1rem;',
  '  background: var(--bg); box-shadow: inset 0 0 0 1px var(--rule); border-radius: .4rem }',
  '.net-country { fill: var(--muted); fill-opacity: .1; stroke: var(--muted); stroke-opacity: .5; stroke-width: .8; stroke-linejoin: round }',
  '.net-gebze { --net-colour: var(--accent) }',
  '.net-second { --net-colour: var(--net-second-colour) }',
  '.net-gebze, .net-second { fill: var(--net-colour); stroke: var(--net-colour); stroke-width: 1.6 }',
  '.net-gebze.hollow, .net-second.hollow { fill: var(--bg) }',
  '.net-no-goods { fill: none; stroke: var(--muted); stroke-dasharray: 2 1.5 }',
  '.net-facility { stroke: var(--bg); stroke-width: 1.5 }',
  '.net-label { fill: var(--strong); stroke: var(--bg); stroke-width: 4; paint-order: stroke; stroke-linejoin: round;',
  '  font-family: var(--font-ui); font-size: 17px; font-weight: 600; text-anchor: middle }',
  '.demo .net-count { font-size: .8125rem; line-height: 1.5; margin: .6rem 0 0 }',
  '.demo .net-key { display: flex; flex-flow: row wrap; gap: .35rem 1.1rem; font-size: .8125rem; margin: .8rem 0 0; padding: 0; list-style: none }',
  '.net-key li { display: inline-flex; align-items: center; gap: .4rem; margin: 0 }',
  '.net-key svg { width: 1rem; height: 1rem }',
  '.demo .net-details { margin-top: 1rem; font-size: .8125rem }',
  '.demo .net-details summary { cursor: pointer; font-weight: 600; color: var(--strong) }',
  '.demo .net-note { color: var(--muted); font-size: .75rem; margin: .8rem 0 0 }',
]
