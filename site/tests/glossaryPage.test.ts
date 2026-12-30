// site/tests/glossaryPage.test.ts
import { describe, expect, it } from 'vitest'
import {
  articlesMentioningTerm,
  countWords,
  TERM_PAGE_MIN_WORDS,
  termUrl,
  validateGlossaryPages,
  type TermArticle,
  type TermInput,
} from '../src/lib/glossaryPage'

const longBody = (n: number) => Array.from({ length: n }, (_, i) => `word${i}`).join(' ')

function article(id: string, body: string, status?: string): TermArticle {
  return { id, body, data: status ? { status } : {} }
}

describe('termUrl', () => {
  it('a term with a page goes to its own URL, one without goes to the anchor', () => {
    expect(termUrl('sell-through-rate', true)).toBe('/glossary/sell-through-rate/')
    expect(termUrl('dead-stock', false)).toBe('/glossary/#dead-stock')
    expect(termUrl('dead-stock', undefined)).toBe('/glossary/#dead-stock')
  })
})

describe('countWords', () => {
  it('counts the words the reader sees, not URLs and marks', () => {
    expect(countWords('STR is **the share** of [units sold](/glossary/#str).')).toBe(7)
    expect(countWords('## How it is calculated\n\n| a | b |\n|---|---|\n| 1 | 2 |')).toBe(8)
    expect(countWords('<span class="x">two words</span>')).toBe(2)
  })

  it('a hyphen alone and parts made only of marks are not words', () => {
    expect(countWords('- one\n- two — three')).toBe(3)
  })

  it('a hyphenated compound is one word; en and em dashes separate words', () => {
    // English-specific: the Turkish count split on every hyphen.
    expect(countWords('sell-through and style-colour')).toBe(3)
    expect(countWords('stock—and sales–ratio')).toBe(4)
  })
})

describe('articlesMentioningTerm', () => {
  const articles = [
    article('b/x/second', 'A <T k="str">STR</T> sentence.'),
    article('a/x/first', "Another <T k='str'>rate</T>."),
    article('a/x/draft', '<T k="str">STR</T>', 'draft'),
    article('a/x/other', '<T k="strategy">x</T> and <T k="cover">cover</T>'),
  ]

  it('gives the published articles naming the term exactly, in id order', () => {
    expect(articlesMentioningTerm(articles, 'str').map((a) => a.id)).toEqual(['a/x/first', 'b/x/second'])
  })

  it('returns empty if the term never appears', () => {
    expect(articlesMentioningTerm(articles, 'moq')).toEqual([])
  })
})

describe('validateGlossaryPages', () => {
  const articles = [article('a/x/y', '<T k="str">STR</T>')]
  const valid: TermInput = {
    id: 'str',
    body: longBody(TERM_PAGE_MIN_WORDS),
    data: { page: true, searchTitle: 'What is sell-through rate?' },
  }

  it('the floor is 450 English words (350 Turkish words × ~1.3)', () => {
    expect(TERM_PAGE_MIN_WORDS).toBe(450)
  })

  it('a valid entry gives no error; an entry without a page is not checked', () => {
    const short: TermInput = { id: 'cover', body: 'short', data: {} }
    expect(validateGlossaryPages([valid, short], articles)).toEqual([])
  })

  it('says so if the search title is missing', () => {
    const errors = validateGlossaryPages([{ ...valid, data: { page: true } }], articles)
    expect(errors.join('\n')).toContain('searchTitle')
  })

  it('rejects a short body, giving the word count', () => {
    const errors = validateGlossaryPages(
      [{ ...valid, body: longBody(TERM_PAGE_MIN_WORDS - 1) }],
      articles,
    )
    expect(errors.join('\n')).toContain(`${TERM_PAGE_MIN_WORDS - 1} words`)
  })

  it('rejects an entry that appears in no published article, once some article is published', () => {
    const errors = validateGlossaryPages(
      [valid],
      [article('a/x/y', '<T k="cover">x</T>'), article('a/x/z', '<T k="str">x</T>', 'draft')],
    )
    expect(errors.join('\n')).toContain('<T k="str">')
  })

  // The English edition starts without articles; the rule switches on with
  // the first published article (see validateGlossaryPages).
  it('does not apply the article rule while no article is published', () => {
    expect(validateGlossaryPages([valid], [])).toEqual([])
    expect(validateGlossaryPages([valid], [article('a/x/y', '<T k="cover">x</T>', 'draft')])).toEqual([])
  })

  it('keeps the other rules while no article is published', () => {
    const errors = validateGlossaryPages(
      [{ ...valid, body: longBody(10), data: { page: true } }],
      [],
    )
    expect(errors.join('\n')).toContain('searchTitle')
    expect(errors.join('\n')).toContain('10 words')
  })
})
