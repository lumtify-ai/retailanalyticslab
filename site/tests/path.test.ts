import { describe, expect, it } from 'vitest'
import { articleUrl, parseArticlePath } from '../src/lib/path'

describe('parseArticlePath', () => {
  it("splits a series article's path into three parts", () => {
    expect(parseArticlePath('transfer/block-transfer/the-mathematical-model')).toEqual({
      area: 'transfer',
      series: 'block-transfer',
      slug: 'the-mathematical-model',
    })
  })

  it("a single area's article has no series", () => {
    expect(parseArticlePath('foundations/product-hierarchy')).toEqual({
      area: 'foundations',
      series: null,
      slug: 'product-hierarchy',
    })
  })

  it('rejects a one-part path', () => {
    expect(() => parseArticlePath('product-hierarchy')).toThrow(/two or three parts/)
  })

  it('rejects a four-part path', () => {
    expect(() => parseArticlePath('a/b/c/d')).toThrow(/two or three parts/)
  })
})

describe('articleUrl', () => {
  it("builds a series article's URL", () => {
    const path = { area: 'transfer', series: 'block-transfer', slug: 'results' }
    expect(articleUrl(path)).toBe('/transfer/block-transfer/results/')
  })

  it("a single article's URL has no series", () => {
    const path = { area: 'foundations', series: null, slug: 'product-hierarchy' }
    expect(articleUrl(path)).toBe('/foundations/product-hierarchy/')
  })
})
