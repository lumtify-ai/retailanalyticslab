// site/tests/shelfLevels.test.ts
import { describe, expect, it } from 'vitest'
import {
  LEVEL_STYLE,
  classRange,
  levelBox,
  levelCaption,
  levelDividers,
  levelGround,
  levelPath,
  levelTitle,
  type Shading,
} from '../src/lib/shelfLevels'

// Two aisles, three bays, two slots in a bay. The order is aisle, bay, slot: the left column of the first aisle is 3,3,0; the right one 1,0,1.
const CLASSES = '313001' + '000020'
const SHADING: Shading = { weeks: 2, thresholds: [1, 50, 200] }

describe('shelf levels', () => {
  it('slots in a row in the same column are one line, the front bay at the bottom', () => {
    expect(levelPath(CLASSES, 3, 3)).toBe('M2 15V5')
    expect(levelPath(CLASSES, 3, 1)).toBe('M10 15V10M10 5V0')
    expect(levelPath(CLASSES, 3, 2)).toBe('M14 5V0')
  })

  it('the lines are as many bays long as there are slots in the class', () => {
    for (const shade of [1, 2, 3]) {
      const length = [...levelPath(CLASSES, 3, shade).matchAll(/M\d+ (\d+)V(\d+)/g)].reduce((n, [, a, b]) => n + Number(a) - Number(b), 0)
      expect(length / 5, String(shade)).toBe([...CLASSES].filter((c) => c === String(shade)).length)
    }
  })

  it('the ground and the dividers are one line each and cover the plan; their dashes are the columns and the gaps between bays', () => {
    expect(levelGround(2, 3)).toEqual({ d: 'M0 7.5H24', width: 15 })
    expect(levelDividers(2, 3)).toEqual({ d: 'M12 0V15', width: 24 })
    expect(levelBox(2, 3)).toBe('-2 -2 28 29')
    // The dashes add up to one aisle (left slot, gap, right slot) and to one bay.
    const dashes = (name: string) => {
      const style = LEVEL_STYLE.find((x) => x.startsWith(`.${name} {`))!
      return style.match(/stroke-dasharray: ([\d. ]+)/)![1].trim().split(' ').reduce((n, x) => n + Number(x), 0)
    }
    expect(dashes('level-shelf')).toBe(12)
    expect(dashes('level-divider')).toBeCloseTo(5)
  })

  it('the title does not depend on colour: it gives the slots of every class with its range', () => {
    expect([1, 2, 3].map((n) => classRange(SHADING, n))).toEqual(['1–49', '50–199', '200 or more'])
    expect(levelTitle(3, { lines: 4, classes: CLASSES }, SHADING)).toBe(
      'Top level, looking down on the warehouse. Lines in the two weeks before: 200 or more lines, 2 slots; 50–199 lines, 1 slot; 1–49 lines, 2 slots; no lines or empty, 7 slots.',
    )
    expect([0, 1, 1250].map((lines) => levelCaption({ lines, classes: '' }))).toEqual([
      '0 lines taken in this hour',
      '1 line taken in this hour',
      '1,250 lines taken in this hour',
    ])
  })
})
