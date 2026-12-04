// site/tests/headings.test.ts
import { describe, expect, it } from 'vitest'
import { articleHeadings } from '../src/lib/headings'

describe('articleHeadings', () => {
  it('gives only the h2 headings, in order, with slug and text', () => {
    const result = articleHeadings([
      { depth: 2, slug: 'scope', text: 'Scope' },
      { depth: 3, slug: 'detail', text: 'Detail' },
      { depth: 1, slug: 'title', text: 'Title' },
      { depth: 2, slug: 'results', text: 'Results' },
    ])
    expect(result).toEqual([
      { slug: 'scope', text: 'Scope' },
      { slug: 'results', text: 'Results' },
    ])
  })

  it('an article without headings gives an empty list', () => {
    expect(articleHeadings([])).toEqual([])
  })
})
