// site/src/lib/warehousePlan.ts
//
// The demo's warehouse plan (Warehouse Picking, Warehouse Slotting, Returns Consolidation):
// its contract, scale and text. Drawn in src/components/WarehousePlan.astro at build time; no JavaScript. The file it
// draws is written by the site_demo.py of the three cases: the length of every path drawn is the
// distance measured.
//
// Tailwind scans this file too: a new utility class name here would change the site CSS and
// every page that links it (see demoMap.ts).

import type { Level, Shading } from './shelfLevels'

/** A warehouse coordinate in metres: [x, y]. y = 0 is the front cross aisle; the dispatch area is in front of it (y < 0). */
export type Position = number[]

export type Plan = {
  /** What the method does, in a sentence or two. */
  method: string
  /** Whether it met the condition; null for Lumoda itself. */
  condition: string | null
  aisles: number[]
  bays: number[]
  size: number
  dispatch: Position
  tours: { path: Position[]; slots: Position[] }[]
  /** Index of the highlighted tour: the one of middle length. */
  example: number
  /** Only in the Warehouse Slotting demo: the levels of the shelf, from the floor up, and the shading of the slots (src/lib/shelfLevels.ts). */
  levels?: Level[]
  shading?: Shading
  /**
   * Only in the Returns Consolidation demo: the walk starts at the returns desk, not at the dispatch area (`dispatch` is
   * its place); the desk is to the right of the pick aisles, in front of reserve. The scenario file writes the title and
   * the notes of the picture; `tours` are the cartons of a single cart, end to end.
   */
  desk?: { name: string; reserve_x: number }
  title?: string
}

const UNIT = 12.5 // one metre
const SIDE = 1.4 // margin outside the shelf block, metres
const BOTTOM = 2.2
const HALF_AISLE = 0.62 // half of the gap people walk in, metres
const DESK_RIGHT = 3 // margin to the right of the returns desk, metres

/** Width of the shelf block, metres: the margin left of the first aisle is there on the right too. */
function planBreadth({ aisles }: Plan): number {
  return aisles[aisles.length - 1] + aisles[0]
}

export function planSize(plan: Plan): { width: number; height: number } {
  return {
    width: Math.round(((plan.desk ? plan.dispatch[0] + DESK_RIGHT : planBreadth(plan)) + 2 * SIDE) * UNIT),
    height: Math.round((plan.size - plan.dispatch[1] + SIDE + BOTTOM) * UNIT),
  }
}

/** SVG coordinates of a position, to one decimal: dispatch at the bottom, the back cross aisle at the top. */
export function planPoint(plan: Plan, [x, y]: Position): [string, string] {
  return [((x + SIDE) * UNIT).toFixed(1), ((plan.size + SIDE - y) * UNIT).toFixed(1)]
}

/** The shelf blocks between the aisles, one path. */
export function shelfPath(plan: Plan): string {
  const { aisles, bays, size } = plan
  const left = [0, ...aisles.map((x) => x + HALF_AISLE)]
  const right = [...aisles.map((x) => x - HALF_AISLE), planBreadth(plan)]
  const bottom = bays[0]
  return left
    .map((x, i) => {
      const [x0, y0] = planPoint(plan, [x, size - bottom])
      const [x1, y1] = planPoint(plan, [right[i], bottom])
      return `M${x0} ${y0}H${x1}V${y1}H${x0}Z`
    })
    .join('')
}

/** Where reserve begins, behind the returns desk: a dashed frame open on the right, and the place of its label. */
export function reserveArea(plan: Plan): { d: string; label: [string, string] } | undefined {
  if (!plan.desk) return undefined
  const start = plan.desk.reserve_x - HALF_AISLE
  const end = plan.dispatch[0] + DESK_RIGHT + SIDE
  const [x0, y0] = planPoint(plan, [start, plan.size - plan.bays[0]])
  const [x1, y1] = planPoint(plan, [end, plan.bays[0]])
  return { d: `M${x1} ${y0}H${x0}V${y1}H${x1}`, label: planPoint(plan, [(start + end) / 2, plan.size / 2]) }
}

/** The thin lines that divide the shelves into slots, one path. */
export function slotPath(plan: Plan): string {
  const [x0] = planPoint(plan, [0, 0])
  const [x1] = planPoint(plan, [planBreadth(plan), 0])
  return plan.bays
    .slice(1, -1)
    .map((y) => `M${x0} ${planPoint(plan, [0, y])[1]}H${x1}`)
    .join('')
}

/** Opacity of a tour's line: .4 with few tours (three at most), .16 with ten or more. */
export function tourOpacity(tours: number): number {
  return Math.max(0.16, Math.min(0.4, Number((1.6 / tours).toFixed(2))))
}

export function pathPoints(plan: Plan, path: Position[]): string {
  return path.map((point) => planPoint(plan, point).join(',')).join(' ')
}

/**
 * The path of a tour as a <path>: a tour walks only along aisles and cross aisles, so every corner
 * is a single number. It keeps the page small in a demo with many results (Warehouse Slotting).
 */
export function tourPath(plan: Plan, path: Position[]): string {
  const [[x0, y0], ...rest] = path.map((point) => planPoint(plan, point).map(Number))
  let [x, y] = [x0, y0]
  let d = `M${x} ${y}`
  for (const [x1, y1] of rest) {
    if (x1 !== x && y1 !== y) throw new Error(`the tour cuts a corner: ${x} ${y} → ${x1} ${y1}`)
    d += x1 === x ? `V${y1}` : `H${x1}`
    ;[x, y] = [x1, y1]
  }
  return d
}

/** Where all the tours stop, without repeats, one path: lines of zero length with round ends. */
export function slotMarks(plan: Plan): string {
  const points = plan.tours.flatMap((tour) => tour.slots).map((slot) => planPoint(plan, slot).map(Number))
  return [...new Set(points.map(([x, y]) => `M${x} ${y}h0`))].join('')
}

const number = (x: number) => x.toLocaleString('en-GB')
const counted = (x: number, one: string) => `${number(x)} ${x === 1 ? one : `${one}s`}`

/** The SVG's <title>. */
export function planTitle(plan: Plan, orders: number): string {
  if (plan.title) return plan.title
  return (
    `${counted(plan.tours.length, 'tour')} and ${counted(orders, 'order')} on the warehouse plan. ` +
    'The wide pale lines are the paths walked on all the tours, the dots are the slots the goods were taken from, ' +
    'and the thin sharp line is an example tour.'
  )
}

/**
 * The note under the plan, after the sentences of the scenario file. In a demo that carries level
 * plans the plan of the tours is "the large plan" (four small ones stand above it), and the note
 * also says that the time holds the slowing down in a crowd.
 */
export function planNote(plan: Plan): string {
  return (
    `${plan.levels ? 'The large plan' : 'The plan'} looks down on the warehouse: ${plan.aisles.length} aisles with the shelves between them. Each dot is a product's place on the shelf, its slot. ` +
    'Each wide pale line is a tour: the picker leaves the dispatch area, takes the goods from the slots and returns to the same place. ' +
    'The more tours pass the same spot, the stronger the line; when there are few tours in all, each line is drawn stronger. ' +
    'The thin sharp line is an example tour: the one in the middle when the tours are ranked by length (the shorter of the two if there are two in the middle). ' +
    'The time covers walking, finding the slot, taking the goods and sorting the orders of the batch' +
    (plan.levels ? '; everyone slowing down when the warehouse is crowded is in it too. ' : '. ') +
    'A late order is one that missed its cutoff time, the latest moment it had to be picked to leave that day.'
  )
}

/** Only in a plan with a returns desk (Returns Consolidation). */
export const DESK_STYLE = [
  '.plan-reserve { fill: none; stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 7 5 }',
  '.plan-text.desk { font-size: 26px; text-anchor: end }',
  '.plan-text.reserve { font-size: 26px; text-anchor: middle; fill: var(--muted) }',
]

/** Added to the demo's <style> block only in a demo that carries a plan. */
export const PLAN_STYLE = [
  '.demo .plan { display: block; width: 100%; max-width: 38rem; height: auto; margin: 1.1rem auto 0;',
  '  background: var(--bg); box-shadow: inset 0 0 0 1px var(--rule); border-radius: .4rem }',
  '.plan-shelf { fill: var(--muted); fill-opacity: .16 }',
  '.plan-divider { fill: none; stroke: var(--bg); stroke-width: 1 }',
  '.plan-tour { fill: none; stroke: var(--accent); stroke-width: 8; stroke-linejoin: round }',
  '.plan-slot { fill: var(--bg); stroke: var(--strong); stroke-width: 1.3 }',
  '.plan-example { fill: none; stroke: var(--strong); stroke-width: 2.5; stroke-linejoin: round }',
  '.plan-example-slot { fill: var(--strong) }',
  '.plan-dispatch { fill: var(--strong) }',
  '.plan-text { fill: var(--strong); font-family: var(--font-ui); font-size: 22px }',
  '.demo .plan-method, .demo .plan-condition { font-size: .875rem; line-height: 1.55; margin: 1rem 0 0 }',
  '.demo .plan-condition { margin-top: .5rem; padding-left: .75rem; border-left: 3px solid var(--accent-rule) }',
  '.plan-note { color: var(--muted); font-size: .75rem; margin: .8rem 0 0 }',
]
