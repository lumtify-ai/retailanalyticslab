// site/src/lib/shelfLevels.ts
//
// The level plans of the Warehouse Slotting demo: the four levels of the shelf, each a small
// plan that looks down on the warehouse. Drawn in src/components/ShelfLevels.astro at build
// time; no JavaScript. The file it draws is written by cases/warehouse-slotting/site_demo.py.
//
// A mark per slot would be 3,328 elements. Slots of the same class in a row are joined into one
// line, and all the lines of a class are one <path>. The class shows not by colour alone but by
// the thickness of the line too; the counts are in the title and the lines taken from the level
// in the caption.
//
// Tailwind scans this file too: a new utility class name here would change the site CSS and
// every page that links it (see demoMap.ts).

export type Level = {
  /** Lines taken from this level in that hour. */
  lines: number
  /** One digit per slot (in the order aisle, bay, slot): 0 a slot without lines or empty, n one that passes the n-th threshold. */
  classes: string
}

export type Shading = {
  /** The number of weeks before the day of the demo in which the lines were counted. */
  weeks: number
  /** Lower bounds of the classes, ascending. */
  thresholds: number[]
}

const AISLE = 12 // one aisle: left slot 4, the gap people walk in 4, right slot 4
const BAY = 5
const LEVEL_SLOTS = 2
const NUMBER_WORDS = ['', 'one', 'two', 'three', 'four']
const LEVEL_NAMES = ['Floor level', 'Second level', 'Third level', 'Top level']

export const levelName = (position: number) => LEVEL_NAMES[position]

/** The box of the plan with its margin; the dispatch area is at the bottom, in front of the front cross aisle. */
export function levelBox(aisles: number, bays: number): string {
  return `-2 -2 ${aisles * AISLE + 4} ${bays * BAY + 14}`
}

/** The middle of a column of slots. */
const column = (aisle: number, slot: number) => aisle * AISLE + (slot === 0 ? 2 : AISLE - 2)

/** The ground of the shelves: one horizontal line that covers the plan; its dashes are the columns of slots (`LEVEL_STYLE`). */
export function levelGround(aisles: number, bays: number): { d: string; width: number } {
  return { d: `M0 ${(bays * BAY) / 2}H${aisles * AISLE}`, width: bays * BAY }
}

/** The thin lines between the bays: one vertical line that covers the plan; its dashes are the gaps between the bays (`LEVEL_STYLE`). */
export function levelDividers(aisles: number, bays: number): { d: string; width: number } {
  return { d: `M${(aisles * AISLE) / 2} 0V${bays * BAY}`, width: aisles * AISLE }
}

/** The slots of a class, one path; those in a row in the same column are a single line. The front bay is at the bottom. */
export function levelPath(classes: string, bays: number, shade: number): string {
  const wanted = String(shade)
  const aisles = classes.length / (bays * LEVEL_SLOTS)
  let path = ''
  for (let aisle = 0; aisle < aisles; aisle++) {
    for (let slot = 0; slot < LEVEL_SLOTS; slot++) {
      for (let bay = 0; bay < bays; bay++) {
        const start = bay
        while (bay < bays && classes[(aisle * bays + bay) * LEVEL_SLOTS + slot] === wanted) bay++
        if (bay > start) path += `M${column(aisle, slot)} ${(bays - start) * BAY}V${(bays - bay) * BAY}`
      }
    }
  }
  return path
}

const number = (x: number) => x.toLocaleString('en-GB')
const counted = (x: number, one: string) => `${number(x)} ${x === 1 ? one : `${one}s`}`

/** The range of lines of a class: "50–199", the last one "200 or more". */
export function classRange({ thresholds }: Shading, shade: number): string {
  const low = thresholds[shade - 1]
  return shade === thresholds.length ? `${number(low)} or more` : `${number(low)}–${number(thresholds[shade] - 1)}`
}

/** The caption beside the level's name. */
export const levelCaption = ({ lines }: Level) => `${counted(lines, 'line')} taken in this hour`

/** The <title> of a level plan: what the picture says, in numbers. */
export function levelTitle(position: number, level: Level, shading: Shading): string {
  const slots = (shade: number) => counted([...level.classes].filter((c) => c === String(shade)).length, 'slot')
  const parts = shading.thresholds.map((_, i) => `${classRange(shading, i + 1)} lines, ${slots(i + 1)}`).reverse()
  return (
    `${levelName(position)}, looking down on the warehouse. Lines in the ${NUMBER_WORDS[shading.weeks]} weeks before: ` +
    `${parts.join('; ')}; no lines or empty, ${slots(0)}.`
  )
}

/** The opening of the key to the marks. */
export const keyTitle = ({ weeks }: Shading) => `Lines taken in the ${NUMBER_WORDS[weeks]} weeks before, of the product in the slot:`

/** The two layers that draw all the slots in one path: a dark ring, a light inside. */
export const SLOT_STYLE = [
  '.plan-slots { fill: none; stroke: var(--strong); stroke-width: 7.3; stroke-linecap: round }',
  '.plan-slots.inner { stroke: var(--bg); stroke-width: 4.7 }',
]

/** Added to the demo's <style> block only in a demo that carries level plans. */
export const LEVEL_STYLE = [
  '.demo .levels { display: grid; grid-template-columns: 1fr 1fr; gap: .9rem 1rem; max-width: 38rem; margin: .6rem auto 0 }',
  '.demo .level { margin: 0; min-width: 0 }',
  '.demo .level figcaption { font-size: .75rem; line-height: 1.4; color: var(--muted); margin-bottom: .3rem }',
  '.level strong { font-size: .8125rem; margin-right: .3rem }',
  '.level svg { display: block; width: 100%; height: auto; background: var(--bg); box-shadow: inset 0 0 0 1px var(--rule); border-radius: .3rem }',
  '.level path { fill: none }',
  '.level-shelf { stroke: var(--muted); stroke-opacity: .16; stroke-dasharray: 4 4 4 0 }',
  '.level-divider { stroke: var(--bg); stroke-dasharray: .35 4.3 .35 0 }',
  '.level-1, .level-2, .level-3 { stroke: var(--accent) }',
  '.level-1 { stroke-width: 1; stroke-opacity: .55 }',
  '.level-2 { stroke-width: 2.2; stroke-opacity: .75 }',
  '.level-3 { stroke-width: 4 }',
  ...SLOT_STYLE,
  '.level-dispatch { fill: var(--strong) }',
  '.demo .level-key { font-size: .75rem; line-height: 1.7; color: var(--muted); max-width: 38rem; margin: 1.1rem auto 0 }',
  '.level-key span { white-space: nowrap; margin-right: .8rem }',
  '.level-key svg { display: inline-block; width: .5rem; height: .9rem; margin-right: .3rem; vertical-align: -.15rem }',
]
