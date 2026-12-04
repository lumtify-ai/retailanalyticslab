// site/tests/treeShape.test.ts
//
// Tree shape validation closes the single common source of five silent
// failures found in review on the Turkish site: the *inside* of the files was
// validated, but *where they sat* never was.
import { describe, expect, it } from 'vitest'
import {
  DEFINITION_MIN_LENGTH,
  validateTreeShape,
  type TreeFile,
} from '../src/lib/treeShape'

const DEFINITION =
  'Transfer is the decision to move stock that is not selling in one store to another store that can sell it.'

/** A valid tree: two areas, one series (with a demo), three articles, one term, one person. */
function soundTree(): TreeFile[] {
  return [
    { collection: 'area', relativePath: 'transfer.md', data: { definition: DEFINITION } },
    {
      collection: 'area',
      relativePath: 'foundations.md',
      data: { definition: DEFINITION, title: 'Foundations' },
    },
    {
      collection: 'series',
      relativePath: 'transfer/block-transfer.md',
      data: { area: 'transfer', demo: true },
    },
    { collection: 'article', relativePath: 'transfer/block-transfer/the-store-problem.mdx' },
    { collection: 'article', relativePath: 'transfer/block-transfer/results.mdx' },
    { collection: 'article', relativePath: 'foundations/product-hierarchy.mdx' },
    { collection: 'glossary', relativePath: 'cover.md' },
    { collection: 'cast', relativePath: 'ali.md' },
  ]
}

describe('validateTreeShape', () => {
  it('gives no error on a sound tree', () => {
    expect(validateTreeShape(soundTree())).toEqual([])
  })
})

// Without this check: `validate` says "clean" and `astro build` crashes with a
// native abort that points at a compiled chunk file. Two months later, whoever
// reads that message cannot conclude "I forgot the area file".
describe('orphan series and article', () => {
  it('catches a series in a folder with no area file', () => {
    const tree = soundTree()
    tree.push({
      collection: 'series',
      relativePath: 'pricing/dynamic-pricing.md',
      data: { area: 'pricing' },
    })
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('src/content/series/pricing/dynamic-pricing.md')
    expect(errors[0]).toContain('src/content/area/pricing.md')
  })

  it('catches an article in a folder with no area file', () => {
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'pricing/an-article.mdx' })
    const errors = validateTreeShape(tree)
    expect(errors.join('\n')).toContain('src/content/area/pricing.md')
  })
})

// Without this check: an article with a `.md` extension silently disappears.
// No error, no warning.
describe('unexpected extension', () => {
  it('catches a .md file in the article collection', () => {
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'transfer/block-transfer/draft.md' })
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('draft.md')
    expect(errors[0]).toContain('.mdx')
  })

  it('catches a .mdx file in the area collection', () => {
    const tree = soundTree()
    tree.push({ collection: 'area', relativePath: 'pricing.mdx', data: { definition: DEFINITION } })
    expect(validateTreeShape(tree).join('\n')).toContain('pricing.mdx')
  })

  it('does not pass a file with the wrong extension on to the later steps', () => {
    // Otherwise one file would print both an "extension" and an "orphan" error.
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'pricing/draft.md' })
    expect(validateTreeShape(tree)).toHaveLength(1)
  })
})

// Without this check: if a single article and a series take the same slug, a
// quiet [WARN] appears and one of the pages is never built.
describe('URL collision', () => {
  it('catches a single article and a series producing the same URL', () => {
    // A single article can only sit in Foundations, so that is where the
    // collision is possible (a single article under a stage is rejected by a
    // separate rule).
    const tree = soundTree()
    tree.push({
      collection: 'series',
      relativePath: 'foundations/product-hierarchy.md',
      data: { area: 'foundations' },
    })
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('/foundations/product-hierarchy/')
    expect(errors[0]).toContain('src/content/series/foundations/product-hierarchy.md')
    expect(errors[0]).toContain('src/content/article/foundations/product-hierarchy.mdx')
  })

  it('catches an article slug colliding with the demo page', () => {
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'transfer/block-transfer/demo.mdx' })
    expect(validateTreeShape(tree).join('\n')).toContain('/transfer/block-transfer/demo/')
  })

  it('allows the demo slug in a series without a demo', () => {
    const tree = soundTree().map((file) =>
      file.collection === 'series' ? { ...file, data: { area: 'transfer', demo: false } } : file,
    )
    tree.push({ collection: 'article', relativePath: 'transfer/block-transfer/demo.mdx' })
    expect(validateTreeShape(tree)).toEqual([])
  })

  it('catches an area name colliding with a fixed route', () => {
    const tree = soundTree()
    tree.push({ collection: 'area', relativePath: 'glossary.md', data: { definition: DEFINITION } })
    const errors = validateTreeShape(tree)
    expect(errors.join('\n')).toContain('/glossary/')
    expect(errors.join('\n')).toContain('src/pages/glossary.astro')
  })
})

// Without this check: a three-part series path builds a page at the wrong URL.
describe('series depth', () => {
  it('catches a three-part series path', () => {
    const tree = soundTree()
    tree.push({
      collection: 'series',
      relativePath: 'transfer/family/block.md',
      data: { area: 'transfer' },
    })
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('transfer/family/block.md')
    expect(errors[0]).toContain('<area>/<series>.md')
  })

  it('catches a one-part series path', () => {
    const tree = soundTree()
    tree.push({ collection: 'series', relativePath: 'block.md', data: { area: 'transfer' } })
    expect(validateTreeShape(tree)).toHaveLength(1)
  })

  it('catches a four-part article path', () => {
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'transfer/block-transfer/sub/x.mdx' })
    expect(validateTreeShape(tree)).toHaveLength(1)
  })

  it('allows two- and three-part article paths', () => {
    expect(validateTreeShape(soundTree())).toEqual([])
  })
})

// Without this check: `z.string()` lets the empty string pass.
describe('area definition', () => {
  it('catches an empty definition', () => {
    const tree = soundTree().map((file) =>
      file.relativePath === 'transfer.md' ? { ...file, data: { definition: '' } } : file,
    )
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('src/content/area/transfer.md')
    expect(errors[0]).toContain(String(DEFINITION_MIN_LENGTH))
  })

  it('catches a definition made only of whitespace', () => {
    const tree = soundTree().map((file) =>
      file.relativePath === 'transfer.md' ? { ...file, data: { definition: '   \n  ' } } : file,
    )
    expect(validateTreeShape(tree)).toHaveLength(1)
  })

  it('catches a missing definition field', () => {
    const tree = soundTree().map((file) =>
      file.relativePath === 'transfer.md' ? { ...file, data: {} } : file,
    )
    expect(validateTreeShape(tree)).toHaveLength(1)
  })
})

// The link between area files and Lumtify's map: an area is either a map
// stage or the `foundations` shelf; there is no third option. Without this
// check a misspelt stage slug behaves silently like an "off-map shelf" without
// ever breaking the build, and never shows on the stage page.
describe('map consistency', () => {
  it('rejects an area file that is not on the map', () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'replenishmnt.md', data: { definition: DEFINITION } },
    ]
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('replenishmnt')
    expect(errors[0]).toContain('src/data/map.ts')
  })

  it('foundations is not on the map but is valid', () => {
    const tree: TreeFile[] = [
      {
        collection: 'area',
        relativePath: 'foundations.md',
        data: { definition: DEFINITION, title: 'Foundations' },
      },
    ]
    expect(validateTreeShape(tree)).toEqual([])
  })

  it('phase URLs are fixed routes', () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'in-season.md', data: { definition: DEFINITION } },
    ]
    // in-season is both not a map member and colliding with a fixed route;
    // each gives its own error line, here we only look for the URL collision.
    const errors = validateTreeShape(tree)
    expect(errors.join('\n')).toContain('/in-season/')
  })

  it("the third phase's URL is a fixed route too", () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'other-processes.md', data: { definition: DEFINITION } },
    ]
    const errors = validateTreeShape(tree).join('\n')
    expect(errors).toContain('/other-processes/')
    expect(errors).toContain('src/pages/other-processes.astro')
  })

  it('a map stage may not set title', () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'rpt.md', data: { definition: DEFINITION, title: 'X' } },
    ]
    const errors = validateTreeShape(tree)
    expect(errors.join('\n')).toContain('the title comes from the map')
  })

  it('foundations without a title is rejected', () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'foundations.md', data: { definition: DEFINITION } },
    ]
    expect(validateTreeShape(tree)).not.toEqual([])
  })

  // The sitemap rule (publication.mjs · inactiveStageUrls) counts a stage as
  // active by looking for a published article under `article/<stage>/`; the
  // noindex rule (mapStatus.ts · isStageActive) looks for a published series
  // covering an algorithm. A single article directly under a stage would split
  // the two: the page announced in the sitemap but printing noindex. Single
  // articles only sit on the Foundations shelf.
  it('rejects a single article directly under a map stage', () => {
    const tree = soundTree()
    tree.push({ collection: 'article', relativePath: 'transfer/on-its-own.mdx' })
    const errors = validateTreeShape(tree)
    expect(errors).toHaveLength(1)
    expect(errors[0]).toContain('src/content/article/transfer/on-its-own.mdx')
    expect(errors[0]).toContain('foundations')
  })

  it('allows a single article on the Foundations shelf', () => {
    // soundTree carries foundations/product-hierarchy.mdx.
    expect(validateTreeShape(soundTree())).toEqual([])
  })

  it('rejects the area file of a stage with no series', () => {
    const tree: TreeFile[] = [
      { collection: 'area', relativePath: 'markdown.md', data: { definition: DEFINITION } },
    ]
    expect(validateTreeShape(tree)).not.toEqual([])
  })
})
