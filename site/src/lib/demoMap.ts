// site/src/lib/demoMap.ts
//
// The demo map (Route Optimisation): its contract, projection and text. Drawn in
// src/components/DemoMap.astro at build time; no JavaScript. The file it draws is
// written by cases/route-optimisation/site_demo.py.
//
// Tailwind scans sources (this file included): a new utility class name here would
// change the site CSS and every page that links it. So the frame is drawn with a
// shadow, and the comments name no such classes.

import { ANATOLIA, THRACE } from './turkeyBorder'

/** [longitude, latitude] */
export type Point = [number, number]

/** Points are [longitude, latitude]. Each trip is a line leaving the DC and visiting
 *  its stops in order; part_load are the stores whose goods go by part-load carrier. */
export type DemoMap = {
  dc: Point
  stores: Point[]
  trips: { type: string; hired: boolean; points: Point[] }[]
  part_load: Point[]
}

// Equirectangular projection: longitude and latitude are linear; the horizontal scale
// narrows by the cosine of the middle latitude so that Turkey does not look squashed.
const LONGITUDE: Point = [25.5, 45]
const LATITUDE: Point = [35.8, 42.3]
export const MAP_WIDTH = 640
export const MAP_HEIGHT = Math.round(
  (MAP_WIDTH * (LATITUDE[1] - LATITUDE[0])) /
    ((LONGITUDE[1] - LONGITUDE[0]) * Math.cos((((LATITUDE[0] + LATITUDE[1]) / 2) * Math.PI) / 180)),
)

/** The point's SVG coordinates, to one decimal. The offset is for a marker's corner. */
export function mapPoint([longitude, latitude]: Point, offset = 0): [string, string] {
  const x = ((longitude - LONGITUDE[0]) / (LONGITUDE[1] - LONGITUDE[0])) * MAP_WIDTH
  const y = ((LATITUDE[1] - latitude) / (LATITUDE[1] - LATITUDE[0])) * MAP_HEIGHT
  return [(x - offset).toFixed(1), (y - offset).toFixed(1)]
}

/** The map's background: Turkey's outline, one SVG path with two closed rings. */
export function countryPath(): string {
  return [ANATOLIA, THRACE]
    .map((ring) => 'M' + ring.map((point) => mapPoint(point).join(',')).join('L') + 'Z')
    .join('')
}

/** The SVG's <title>: the same words as the note on the page ("trip"). */
export function mapTitle(map: DemoMap): string {
  const hired = map.trips.filter((trip) => trip.hired).length
  const hiredText = hired > 0 ? `${hired} of them on a hired vehicle (dashed line)` : 'no hired vehicle'
  return (
    `${map.trips.length} trips on the map, ${hiredText}. ` +
    'Each line is a trip leaving the DC and visiting its stores in order; the open squares are the ' +
    `${map.part_load.length} stores whose goods go by part-load carrier.`
  )
}

/** The note under the map; the part-load carrier is defined where it first appears. */
export const MAP_NOTE =
  'Each line is a trip leaving the DC and visiting its stores in order; a dashed line is a trip on a hired vehicle. ' +
  'Grey dots are stores, the filled square is the DC, open squares are stores whose goods go by part-load carrier. ' +
  "A part-load carrier is a haulier that carries the goods on the same vehicle as other companies' loads. " +
  "No line goes to a square: Lumoda's lorries do not call at those stores; the carrier takes the goods. " +
  'The squares of stores in the same city overlap. ' +
  'Grey dots with neither a line nor a square are stores with no delivery that day.'

/** Added to the demo's <style> block only in a demo that carries a map. */
export const MAP_STYLE = [
  '.demo .map { display: block; width: 100%; height: auto; margin-top: 1.1rem;',
  '  background: var(--box-bg); box-shadow: inset 0 0 0 1px var(--rule); border-radius: .4rem }',
  '.map-country { fill: var(--muted); fill-opacity: .1; stroke: var(--muted); stroke-opacity: .5;',
  '  stroke-width: .8; stroke-linejoin: round }',
  '.map-store { fill: var(--muted); opacity: .55 }',
  '.map-trip { fill: none; stroke: var(--accent); stroke-width: 1.4; stroke-linejoin: round; opacity: .8 }',
  '.map-part-load { fill: none; stroke: var(--strong); stroke-width: 1.2 }',
  '.map-dc { fill: var(--strong) }',
  '.map-note { color: var(--muted); font-size: .75rem; margin: .6rem 0 0 }',
]
