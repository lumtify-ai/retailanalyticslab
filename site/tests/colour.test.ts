// site/tests/colour.test.ts
//
// The legibility contract of the colour variables. The palette lives in one
// file (src/styles/site.css, `:root` and the dark theme block) and every
// component reads colour from there only; so locking the contrast there,
// through the variables, is enough.
//
// Why it exists: on the Turkish site, the design review of 2026-09-26 found
// that in the light theme the muted text on the box background stood at
// 4.31:1 (the AA floor is 4.5), and that the link underline (the accent rule)
// was nearly invisible at about 1.5:1 in both themes. No test caught it; a
// palette picked by eye can make the same mistake again.
//
// The standard is WCAG 2.2: 4.5:1 for body text (AA), 3:1 for non-text
// interface elements (underline, dot ring; 1.4.11). Body text is held to 7:1
// (AAA), because the site exists for long reading.
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const CSS = readFileSync(
  fileURLToPath(new URL('../src/styles/site.css', import.meta.url)),
  'utf-8',
)

/** The `--name: #rrggbb` variables in a CSS block. */
function variables(block: string): Record<string, string> {
  const result: Record<string, string> = {}
  for (const [, name, value] of block.matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\b/g)) {
    result[name] = value.toLowerCase()
  }
  return result
}

/** The first `:root { … }` block is the light theme, the block in the dark media query the dark theme. */
function themes(): { light: Record<string, string>; dark: Record<string, string> } {
  const lightBlock = CSS.match(/:root\s*\{([^}]*)\}/)
  const darkBlock = CSS.match(/@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*:root[^{]*\{([^}]*)\}/)
  if (!lightBlock || !darkBlock) throw new Error('theme blocks not found in site.css')
  return { light: variables(lightBlock[1]), dark: variables(darkBlock[1]) }
}

function relativeLuminance(hex: string): number {
  const channel = (i: number) => {
    const c = parseInt(hex.slice(1 + i * 2, 3 + i * 2), 16) / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * channel(0) + 0.7152 * channel(1) + 0.0722 * channel(2)
}

export function contrast(a: string, b: string): number {
  const [lighter, darker] = [relativeLuminance(a), relativeLuminance(b)].sort((x, y) => y - x)
  return (lighter + 0.05) / (darker + 0.05)
}

/** [foreground, background, minimum ratio, what for] */
const PAIRS: [string, string, number, string][] = [
  ['ink', 'bg', 7, 'body text'],
  ['strong', 'bg', 7, 'headings and bold text'],
  ['ink', 'box-bg', 4.5, 'text in a box'],
  ['ink', 'code-bg', 4.5, 'code'],
  ['ink', 'table-head', 4.5, 'table header'],
  ['muted', 'bg', 4.5, 'muted text'],
  ['muted', 'box-bg', 4.5, 'muted text in a box (phase card, series card)'],
  ['accent', 'bg', 4.5, 'link text'],
  ['accent', 'accent-bg', 4.5, 'link on the accent background'],
  ['badge-ink', 'badge-bg', 4.5, 'type badge'],
  ['tooltip-ink', 'tooltip-bg', 4.5, 'glossary tooltip'],
  ['ink', 'notice-bg', 4.5, 'notice box'],
  ['accent-rule', 'bg', 3, 'link underline (non-text element)'],
  ['muted', 'bg', 3, 'faded station ring (non-text element)'],
]

describe('colour palette', () => {
  const { light, dark } = themes()

  for (const [theme, values] of [['light', light], ['dark', dark]] as const) {
    describe(`${theme} theme`, () => {
      for (const [fg, bg, minimum, what] of PAIRS) {
        it(`${what}: --${fg} / --${bg} at least ${minimum}:1`, () => {
          expect(values[fg], `--${fg} is not defined`).toBeDefined()
          expect(values[bg], `--${bg} is not defined`).toBeDefined()
          const ratio = contrast(values[fg], values[bg])
          expect(ratio, `${values[fg]} / ${values[bg]} = ${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(minimum)
        })
      }
    })
  }

  it('the dark theme redefines every colour variable of the light theme', () => {
    expect(Object.keys(dark).sort()).toEqual(Object.keys(light).sort())
  })
})
