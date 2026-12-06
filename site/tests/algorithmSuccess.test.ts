// site/tests/algorithmSuccess.test.ts
//
// The Algorithm Success series rests on no run of its own: it sets the other
// series' published results side by side. The rule (the Turkish spec
// 2026-12-05 R1): every number in the series appears verbatim in a published
// article outside the series. A newly derived number (the difference between
// two series, a total) fails here. Every other article's numbers are checked
// against the Turkish full-run reports (CLAUDE.md, rule B), so the chain holds.
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

const ARTICLE_ROOT = join(__dirname, '..', 'src', 'content', 'article')
const SERIES = join('business-intelligence', 'algorithm-success')

function mdxFiles(root: string): string[] {
  return readdirSync(root, { withFileTypes: true, recursive: true })
    .filter((e) => e.isFile() && e.name.endsWith('.mdx'))
    .map((e) => join(e.parentPath, e.name))
}

function body(file: string): string {
  const text = readFileSync(file, 'utf8').replace(/\r\n/g, '\n')
  // The frontmatter (--- ... ---) does not count; a number in the summary
  // must appear in the body too.
  return text.replace(/^---[\s\S]*?\n---\n/, '')
}

/** Number strings such as 1,234,567.89 · 97.8 · 0.596 · 2. */
function numbers(text: string): string[] {
  return [...text.matchAll(/\d+(?:[.,]\d+)*/g)].map((m) => m[0])
}

function escaped(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Does the number appear in the text whole, not inside a longer number? */
function appears(n: string, text: string): boolean {
  return new RegExp(`(?<![\\d.,])${escaped(n)}(?![\\d]|[.,]\\d)`).test(text)
}

function published(file: string): boolean {
  const text = readFileSync(file, 'utf8').replace(/\r\n/g, '\n')
  const front = text.match(/^---\n([\s\S]*?)\n---\n/)
  return front !== null && /^status: published$/m.test(front[1])
}

describe('Algorithm Success series', () => {
  const all = mdxFiles(ARTICLE_ROOT)
  const own = all.filter((f) => f.includes(SERIES))
  const source = all
    .filter((f) => !f.includes(SERIES) && published(f))
    .map(body)
    .join('\n')

  it('has three articles', () => {
    expect(own.length).toBe(3)
  })

  for (const file of own) {
    const name = file.slice(file.lastIndexOf(SERIES) + SERIES.length + 1)
    it(`${name}: every number appears in another published article`, () => {
      const missing = new Set<string>()
      for (const n of numbers(body(file))) {
        if (!appears(n, source)) missing.add(n)
      }
      expect([...missing]).toEqual([])
    })
  }

  it('a number matches only whole: not inside a longer number', () => {
    expect(appears('97.8', 'sold 97.8% at the receiving store')).toBe(true)
    expect(appears('97.8', 'TRY 197.8 million')).toBe(false)
    expect(appears('97.8', '97.85%')).toBe(false)
    expect(appears('1,122', '11,122 units')).toBe(false)
    expect(appears('1,122', '1,122.5 units')).toBe(false)
    expect(appears('5', '5/5')).toBe(true)
  })
})
