import { describe, expect, it } from 'vitest'
import { areaArticles, neighbours, seriesArticles } from '../src/lib/tree'

const ARTICLES = [
  { id: 'transfer/block-transfer/results', data: { title: 'Results', type: 'results', order: 3, status: 'published', summary: 's' } },
  { id: 'transfer/block-transfer/intro', data: { title: 'Introduction', type: 'story', order: 1, status: 'published', summary: 's' } },
  { id: 'transfer/block-transfer/model', data: { title: 'Model', type: 'technical', order: 2, status: 'draft', summary: 's' } },
  { id: 'foundations/product-hierarchy', data: { title: 'Product Hierarchy', type: 'explainer', order: 1, status: 'published', summary: 's' } },
]

describe('seriesArticles', () => {
  it('returns the articles in order', () => {
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    expect(sorted.map((a) => a.slug)).toEqual(['intro', 'model', 'results'])
  })

  it('builds the URLs', () => {
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    expect(sorted[0].url).toBe('/transfer/block-transfer/intro/')
  })

  it('keeps a draft article in the list', () => {
    // It stays visible to show the scope, but its status is marked
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    expect(sorted[1].status).toBe('draft')
  })

  it('does not mix in another series', () => {
    expect(seriesArticles(ARTICLES, 'transfer', 'broken-size-transfer')).toEqual([])
  })
})

describe('areaArticles', () => {
  it("returns a single area's articles", () => {
    const sorted = areaArticles(ARTICLES, 'foundations')
    expect(sorted.map((a) => a.slug)).toEqual(['product-hierarchy'])
  })

  it("does not return a series area's articles directly", () => {
    expect(areaArticles(ARTICLES, 'transfer')).toEqual([])
  })
})

describe('neighbours', () => {
  it('the middle article has two neighbours', () => {
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    const { previous, next } = neighbours(sorted, 'model')
    expect(previous?.slug).toBe('intro')
    expect(next?.slug).toBe('results')
  })

  it('the first article has no previous', () => {
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    expect(neighbours(sorted, 'intro').previous).toBeNull()
  })

  it('the last article has no next', () => {
    const sorted = seriesArticles(ARTICLES, 'transfer', 'block-transfer')
    expect(neighbours(sorted, 'results').next).toBeNull()
  })
})
