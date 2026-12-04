// site/tests/publication.test.ts
//
// `draft` articles are built but not announced in the sitemap. The filter is
// called from astro.config.mjs; here it is checked on synthetic trees and on
// the real content tree.
//
// The Turkish test checked the real tree against hand-free expectations
// derived from tests/helpers/contentState.ts; those checks stay. This edition
// starts with no articles, so on the real tree today every stage is inactive
// and every series is a draft; the behaviour itself (mixed, published,
// default-status cases) is checked on the synthetic trees.
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  articleUrlFromId,
  draftArticleUrls,
  draftSeriesUrls,
  FOUNDATIONS,
  inactiveStageUrls,
  sitemapFilter,
} from '../src/lib/publication.mjs'
import { FOUNDATIONS as MAP_FOUNDATIONS } from '../src/data/map'
import {
  AREA_ROOT,
  ARTICLE_ROOT,
  SERIES_ROOT,
  expectedDraftArticleUrls,
  expectedDraftSeriesUrls,
  expectedInactiveStageUrls,
  seriesList,
} from './helpers/contentState'

describe('articleUrlFromId', () => {
  it('builds the same URL as articleUrl in src/lib/path.ts', () => {
    expect(articleUrlFromId('transfer/block-transfer/results')).toBe('/transfer/block-transfer/results/')
    expect(articleUrlFromId('foundations/product-hierarchy')).toBe('/foundations/product-hierarchy/')
  })
})

describe('FOUNDATIONS', () => {
  it('repeats the value in src/data/map.ts', () => {
    expect(FOUNDATIONS).toBe(MAP_FOUNDATIONS)
  })
})

describe('draftArticleUrls', () => {
  it('finds the draft article in a synthetic tree, and not the published one', () => {
    // The mechanism is tested on a synthetic tree so that it does not depend
    // on the state of the content.
    const root = mkdtempSync(join(tmpdir(), 'publication-'))
    mkdirSync(join(root, 'area', 'series'), { recursive: true })
    const write = (path: string, status: string) =>
      writeFileSync(join(root, path), `---
title: X
type: technical
order: 1
status: ${status}
---
`)
    write(join('area', 'series', 'draft.mdx'), 'draft')
    write(join('area', 'series', 'published.mdx'), 'published')

    expect(draftArticleUrls(root)).toEqual(['/area/series/draft/'])
  })

  it('finds the draft articles in the real content', () => {
    // The expected set is derived from the content by an independent route
    // (tests/helpers/contentState.ts); adding a draft does not break the test.
    expect(draftArticleUrls(ARTICLE_ROOT).sort()).toEqual(expectedDraftArticleUrls().sort())
  })

  it('every URL starts and ends with a slash', () => {
    for (const url of draftArticleUrls(ARTICLE_ROOT)) {
      expect(url).toMatch(/^\/.+\/$/)
    }
  })

  it('returns an empty array for a root that does not exist', () => {
    expect(draftArticleUrls(ARTICLE_ROOT + 'no-such-directory')).toEqual([])
  })
})

describe('sitemapFilter', () => {
  const filter = sitemapFilter(['/transfer/block-transfer/results/'])

  it('filters out an excluded URL', () => {
    expect(filter('https://retailanalyticslab.com/transfer/block-transfer/results/')).toBe(false)
  })

  it('lets other URLs through', () => {
    expect(filter('https://retailanalyticslab.com/transfer/block-transfer/')).toBe(true)
    expect(filter('https://retailanalyticslab.com/')).toBe(true)
  })
})

describe('inactiveStageUrls', () => {
  // Synthetic tree: a stage with only drafts, a mixed one, a published one, a
  // stage without articles, and Foundations with only a draft.
  function buildTree() {
    const root = mkdtempSync(join(tmpdir(), 'stage-'))
    const areaRoot = join(root, 'area')
    const articleRoot = join(root, 'article')
    mkdirSync(areaRoot, { recursive: true })
    for (const area of ['markdown', 'rpt', 'transfer', 'crm', 'foundations']) {
      writeFileSync(join(areaRoot, `${area}.md`), '---\ndefinition: X\n---\n')
    }
    const write = (path: string, status?: string) => {
      const full = join(articleRoot, path)
      mkdirSync(join(full, '..'), { recursive: true })
      writeFileSync(full, `---\ntitle: X\n${status ? `status: ${status}\n` : ''}---\n`)
    }
    write('markdown/markdown-calendar/a.mdx', 'draft')
    write('markdown/markdown-calendar/b.mdx', 'draft')
    write('rpt/repeat-order/a.mdx', 'draft')
    write('rpt/repeat-order/b.mdx', 'published')
    // The schema default is published: an article without a status counts as published.
    write('transfer/block-transfer/a.mdx')
    write('foundations/draft.mdx', 'draft')
    return { areaRoot, articleRoot }
  }

  it('leaves out a stage with only drafts and a stage without articles', () => {
    const { areaRoot, articleRoot } = buildTree()
    expect(inactiveStageUrls(areaRoot, articleRoot).sort()).toEqual(['/crm/', '/markdown/'])
  })

  it('keeps a mixed stage, a stage with default status, and Foundations', () => {
    const { areaRoot, articleRoot } = buildTree()
    const inactive = inactiveStageUrls(areaRoot, articleRoot)
    expect(inactive).not.toContain('/rpt/')
    expect(inactive).not.toContain('/transfer/')
    expect(inactive).not.toContain('/foundations/')
  })

  it('equals, on the real content, the inactive set derived from series frontmatter', () => {
    // inactiveStageUrls looks at the article folder; the expected set goes
    // from the series' "algorithms" lists (the same route as isStageActive).
    // Their equivalence rests on the pre-build validation; it is tested here.
    expect(inactiveStageUrls(AREA_ROOT, ARTICLE_ROOT).sort()).toEqual(
      expectedInactiveStageUrls().sort(),
    )
  })

  it('on the real content, every stage without a published series is inactive', () => {
    // Replaces the Turkish site's dependence on which of its series were live:
    // a stage is left in the sitemap only if one of its series is published.
    const live = new Set(seriesList().filter((s) => s.published).map((s) => s.area))
    for (const url of inactiveStageUrls(AREA_ROOT, ARTICLE_ROOT)) {
      expect(live.has(url.slice(1, -1)), url).toBe(false)
    }
  })

  it('returns an empty array for a root that does not exist', () => {
    expect(inactiveStageUrls(AREA_ROOT + 'none', ARTICLE_ROOT)).toEqual([])
  })
})

describe('draftSeriesUrls', () => {
  // A series whose articles are all drafts behaves like its articles: its
  // cover (and demo, if any) is built but prints noindex and stays out of the
  // sitemap. Synthetic tree: a series with a demo and only drafts, a mixed
  // series, a series with no articles at all, a series with default status.
  function buildTree() {
    const root = mkdtempSync(join(tmpdir(), 'series-'))
    const seriesRoot = join(root, 'series')
    const articleRoot = join(root, 'article')
    const series = (path: string, demo: boolean) => {
      const full = join(seriesRoot, path)
      mkdirSync(join(full, '..'), { recursive: true })
      writeFileSync(full, `---\ntitle: X\n${demo ? 'demo: true\n' : ''}---\n`)
    }
    const write = (path: string, status?: string) => {
      const full = join(articleRoot, path)
      mkdirSync(join(full, '..'), { recursive: true })
      writeFileSync(full, `---\ntitle: X\n${status ? `status: ${status}\n` : ''}---\n`)
    }
    series('markdown/markdown-calendar.md', true)
    series('rpt/repeat-order.md', true)
    series('crm/segment.md', false)
    series('transfer/block-transfer.md', false)
    write('markdown/markdown-calendar/a.mdx', 'draft')
    write('markdown/markdown-calendar/b.mdx', 'draft')
    write('rpt/repeat-order/a.mdx', 'draft')
    write('rpt/repeat-order/b.mdx', 'published')
    write('transfer/block-transfer/a.mdx')
    return { seriesRoot, articleRoot }
  }

  it('gives the cover and demo of a series with only drafts, and the cover of a series without articles', () => {
    const { seriesRoot, articleRoot } = buildTree()
    expect(draftSeriesUrls(seriesRoot, articleRoot).sort()).toEqual([
      '/crm/segment/',
      '/markdown/markdown-calendar/',
      '/markdown/markdown-calendar/demo/',
    ])
  })

  it('keeps mixed series and series with default status', () => {
    const { seriesRoot, articleRoot } = buildTree()
    const drafts = draftSeriesUrls(seriesRoot, articleRoot)
    expect(drafts).not.toContain('/rpt/repeat-order/')
    expect(drafts).not.toContain('/rpt/repeat-order/demo/')
    expect(drafts).not.toContain('/transfer/block-transfer/')
  })

  it('equals, on the real content, the derived set of draft series', () => {
    expect(draftSeriesUrls(SERIES_ROOT, ARTICLE_ROOT).sort()).toEqual(
      expectedDraftSeriesUrls().sort(),
    )
  })

  it('returns an empty array for a root that does not exist', () => {
    expect(draftSeriesUrls(SERIES_ROOT + 'none', ARTICLE_ROOT)).toEqual([])
  })
})
