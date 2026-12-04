// site/tests/validate.test.ts
import { describe, expect, it } from 'vitest'
import {
  validateAll,
  type AreaInput,
  type ArticleInput,
  type SeriesInput,
} from '../src/lib/validate'

function article(
  id: string,
  type: ArticleInput['data']['type'],
  order: number,
  body = '',
): ArticleInput {
  return { id, body, data: { type, order, title: id } }
}

const SERIES: SeriesInput[] = [
  { id: 'transfer/block-transfer', data: { area: 'transfer', algorithms: ['block-transfer'] } },
]
const AREAS: AreaInput[] = [
  { id: 'transfer', body: 'Transfer is a concept.' },
  { id: 'foundations', body: 'Foundations is a concept.' },
]
const TERMS = ['cover', 'option']

const CONCEPT_SERIES: SeriesInput[] = [
  {
    id: 'business-intelligence/x',
    data: { area: 'business-intelligence', algorithms: ['broken-sizes-slow-stock'], concept: true },
  },
]
const CONCEPT_AREAS: AreaInput[] = [
  { id: 'business-intelligence', body: 'Business intelligence is a concept.' },
]

function fullSeries(): ArticleInput[] {
  return [
    article('transfer/block-transfer/a', 'story', 1),
    article('transfer/block-transfer/b', 'technical', 2),
    article('transfer/block-transfer/c', 'results', 3),
  ]
}

describe('validateAll', () => {
  it('gives no error on valid content', () => {
    expect(validateAll(fullSeries(), SERIES, AREAS, TERMS)).toEqual([])
  })

  it('gives no error when there are no articles yet', () => {
    // Not in the Turkish test: this edition starts without articles.
    expect(validateAll([], SERIES, AREAS, TERMS)).toEqual([])
  })

  it('catches an undefined area', () => {
    const articles = [article('pricing/an-article', 'story', 1)]
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/undefined area.*pricing/i)
  })

  it('catches an undefined series', () => {
    const articles = [article('transfer/slow-stock-consolidation/a', 'story', 1)]
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/undefined series.*slow-stock-consolidation/i)
  })

  it('catches a duplicate order number', () => {
    const articles = fullSeries()
    articles[1].data.order = 1
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/order/i)
  })

  it('catches a gap in the order', () => {
    const articles = fullSeries()
    articles[2].data.order = 9
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/unbroken/i)
  })

  it('catches a series without a story', () => {
    const articles = [
      article('transfer/block-transfer/a', 'technical', 1),
      article('transfer/block-transfer/b', 'results', 2),
    ]
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/story/i)
  })

  it('catches a series without results', () => {
    const articles = [
      article('transfer/block-transfer/a', 'story', 1),
      article('transfer/block-transfer/b', 'technical', 2),
    ]
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/results/i)
  })

  it('a concept series needs no story or results', () => {
    const articles = [
      article('business-intelligence/x/a', 'explainer', 1),
      article('business-intelligence/x/b', 'explainer', 2),
    ]
    expect(validateAll(articles, CONCEPT_SERIES, CONCEPT_AREAS, TERMS)).toEqual([])
  })

  it('the other rules still apply to a concept series', () => {
    const articles = [
      article('business-intelligence/x/a', 'explainer', 1),
      article('business-intelligence/x/b', 'explainer', 3),
    ]
    const errors = validateAll(articles, CONCEPT_SERIES, CONCEPT_AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/unbroken/i)
  })

  it('a series that is not a concept series does not pass without story and results', () => {
    const articles = [
      article('transfer/block-transfer/a', 'explainer', 1),
      article('transfer/block-transfer/b', 'explainer', 2),
    ]
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/story/i)
    expect(errors.join('\n')).toMatch(/results/i)
  })

  it('catches a term that is not in the glossary', () => {
    const articles = fullSeries()
    articles[0].body = 'The store\'s <T k="shelf-life">shelf life</T> was high.'
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/shelf-life/)
  })

  it('accepts a term that is in the glossary', () => {
    const articles = fullSeries()
    articles[0].body = 'The store\'s <T k="cover">cover</T> was high.'
    expect(validateAll(articles, SERIES, AREAS, TERMS)).toEqual([])
  })

  it('catches the Lumtify bridge in an article that is not the last of its series', () => {
    const articles = fullSeries()
    articles[1].body = 'Something.\n\n<Lumtify />'
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/Lumtify/)
  })

  it('allows the Lumtify bridge in the last article of the series', () => {
    const articles = fullSeries()
    articles[2].body = 'Results.\n\n<Lumtify />'
    expect(validateAll(articles, SERIES, AREAS, TERMS)).toEqual([])
  })

  it('catches the bridge if the results article is not the last of the series', () => {
    // The rule looks not at the article's TYPE but at where the reader
    // finishes the series. If one more article follows the results article,
    // the bridge cannot stay there.
    const articles = [...fullSeries(), article('transfer/block-transfer/d', 'technical', 4)]
    articles[2].body = 'Results.\n\n<Lumtify />'
    const errors = validateAll(articles, SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/Lumtify/)
  })

  it('allows the bridge in the last article of the series even if it is technical', () => {
    const articles = [...fullSeries(), article('transfer/block-transfer/d', 'technical', 4)]
    articles[3].body = 'Return.\n\n<Lumtify />'
    expect(validateAll(articles, SERIES, AREAS, TERMS)).toEqual([])
  })

  it("gives no error when the series' folder and data.area agree", () => {
    expect(validateAll(fullSeries(), SERIES, AREAS, TERMS)).toEqual([])
  })

  it("catches the series' folder and data.area disagreeing", () => {
    const series: SeriesInput[] = [{ id: 'transfer/block-transfer', data: { area: 'foundations' } }]
    const errors = validateAll(fullSeries(), series, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/block-transfer/)
  })
})

// Design doc §11: "Every article is signed by name." On the Turkish site the
// placeholder `TBD` went into both the visible text and the JSON-LD author
// field, and nothing stopped it going live. The rule bites on the first day of
// publication.
describe('author rule', () => {
  function withAuthor(status: string, author: string): ArticleInput[] {
    const articles = fullSeries()
    articles[0].data.status = status
    articles[0].data.author = author
    return articles
  }

  it('catches a TBD author on a published article', () => {
    const errors = validateAll(withAuthor('published', 'TBD'), SERIES, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/TBD/)
    expect(errors.join('\n')).toMatch(/transfer\/block-transfer\/a/)
  })

  it('allows a TBD author on a draft article', () => {
    expect(validateAll(withAuthor('draft', 'TBD'), SERIES, AREAS, TERMS)).toEqual([])
  })

  it('allows a named author on a published article', () => {
    expect(validateAll(withAuthor('published', 'Pelin'), SERIES, AREAS, TERMS)).toEqual([])
  })
})

// Design doc §3: an area page defines the problem at the level of concepts
// and **contains no code**. The template does not filter the body, and must
// not: filtered code would vanish silently. The rule is enforced by breaking
// the build.
describe('an area page contains no code', () => {
  it('catches a fenced code block in an area body', () => {
    const areas: AreaInput[] = [
      { id: 'transfer', body: 'Intro.\n\n```sql\nSELECT 1\n```\n' },
      { id: 'foundations', body: 'Ground.' },
    ]
    const errors = validateAll(fullSeries(), SERIES, areas, TERMS)
    expect(errors.join('\n')).toMatch(/transfer.*code/is)
  })

  it('catches a code block opened with tildes too', () => {
    const areas: AreaInput[] = [
      { id: 'transfer', body: '~~~python\nx = 1\n~~~\n' },
      { id: 'foundations', body: 'Ground.' },
    ]
    expect(validateAll(fullSeries(), SERIES, areas, TERMS)).not.toEqual([])
  })

  it('leaves an area body without code alone', () => {
    expect(validateAll(fullSeries(), SERIES, AREAS, TERMS)).toEqual([])
  })
})

// Series ↔ algorithm link: the "algorithms" list in a series' frontmatter must
// be consistent with the map (src/data/map.ts). Without the check, a misspelt
// id or one belonging to another stage passes silently, the stage page cannot
// link that algorithm to any series, and it never shows at build time.
describe('series algorithm links', () => {
  it('a series cannot cover an algorithm that is not on the map', () => {
    const series: SeriesInput[] = [
      { id: 'transfer/block-transfer', data: { area: 'transfer', algorithms: ['no-such-thing'] } },
    ]
    const errors = validateAll(fullSeries(), series, AREAS, TERMS)
    expect(errors.join('\n')).toMatch(/no-such-thing/)
  })

  it("a series cannot cover another stage's algorithm", () => {
    const articles: ArticleInput[] = [article('rpt/x/a', 'story', 1), article('rpt/x/b', 'results', 2)]
    const series: SeriesInput[] = [{ id: 'rpt/x', data: { area: 'rpt', algorithms: ['markdown'] } }]
    const areas: AreaInput[] = [{ id: 'rpt', body: 'RPT is a concept.' }]
    const errors = validateAll(articles, series, areas, TERMS)
    expect(errors.join('\n')).toMatch(/markdown/)
    // The "mentions" notion was removed (spec §0.1 item 7); the message does
    // not point to it.
    expect(errors.join('\n')).not.toMatch(/mentions:/)
  })

  it('the algorithm list cannot be empty', () => {
    const series: SeriesInput[] = [
      { id: 'transfer/block-transfer', data: { area: 'transfer', algorithms: [] } },
    ]
    const errors = validateAll(fullSeries(), series, AREAS, TERMS)
    expect(errors.length).toBeGreaterThan(0)
  })

  it('a missing algorithms field is an error too', () => {
    const series: SeriesInput[] = [{ id: 'transfer/block-transfer', data: { area: 'transfer' } }]
    const errors = validateAll(fullSeries(), series, AREAS, TERMS)
    expect(errors.length).toBeGreaterThan(0)
  })
})
