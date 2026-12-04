// site/src/lib/glossaryPage.ts
//
// Glossary entries that have a page of their own. On the Turkish site the
// glossary was a single page and the terms were anchors on it; Google cannot
// put one page forward for thirty separate "what is …" searches. Searched
// terms get their own page at `/glossary/<term>/`; the rest stay as anchors
// on the single page.
//
// Opening short pages does not help: Search Console's "Crawled – currently not
// indexed" list is long enough already. So an entry with a page must pass a
// minimum word count and appear in at least one published article (once any
// article is published; see validateGlossaryPages); those articles are
// listed at the foot of the page, and internal links to the deep articles go
// out from there too.

/**
 * Minimum number of words in the body of a glossary entry with its own page.
 *
 * The Turkish floor is 350 words. Turkish is agglutinative — one Turkish word
 * often carries what English says in two or three ("satılamayan" is "that
 * could not be sold") — so the same text runs about 1.3 times longer in
 * English. 450 keeps the same amount of substance as the Turkish floor.
 */
export const TERM_PAGE_MIN_WORDS = 450

const TERM_PATTERN = /<T\s+k=["']([^"']+)["']/g

export type TermInput = {
  id: string
  body: string
  data: { page?: boolean; searchTitle?: string }
}

export type TermArticle = {
  id: string
  body: string
  data: { status?: string }
}

/** Target of a term link in articles: the page if it has one, otherwise the anchor. */
export function termUrl(id: string, page: boolean | undefined): string {
  return page ? `/glossary/${id}/` : `/glossary/#${id}`
}

/**
 * Number of readable words in a Markdown body. Link targets, HTML tags and
 * formatting marks are not counted; only the words the reader sees.
 *
 * Different from the Turkish count on purpose: the Turkish version turned
 * every hyphen into a space, which is harmless in Turkish, where compounds are
 * written as one word or two. English joins compounds with a hyphen
 * ("sell-through", "style-colour", "in-season"), and a reader — like any word
 * processor — counts each as one word. So a hyphen inside a word is kept; a
 * hyphen standing alone (a list bullet, a table rule) has no letter or digit
 * and is not counted anyway. En and em dashes separate words, spaced or not
 * ("stock—and"), so they become spaces.
 */
export function countWords(body: string): number {
  const plain = body
    .replace(/<[^>]+>/g, ' ')
    .replace(/\]\([^)]*\)/g, ']')
    .replace(/[#*_`>|[\]$\\–—]+/g, ' ')
  return plain.split(/\s+/).filter((part) => /[\p{L}\p{N}]/u.test(part)).length
}

/** Published articles in which the term appears, in id order. Drafts are left out. */
export function articlesMentioningTerm<A extends TermArticle>(articles: A[], term: string): A[] {
  return articles
    .filter((a) => a.data.status !== 'draft')
    .filter((a) => [...a.body.matchAll(TERM_PATTERN)].some((m) => m[1] === term))
    .sort((a, b) => a.id.localeCompare(b.id))
}

/** The rules for entries with a page. An empty array means valid. */
export function validateGlossaryPages(terms: TermInput[], articles: TermArticle[]): string[] {
  const errors: string[] = []
  // The "appears in a published article" rule applies only once at least one
  // published article exists. The English edition starts without articles
  // (they are ported one series at a time), so in that state no term page
  // could ever pass and the build would be blocked for a reason no content
  // edit can fix. The rule switches on by itself with the first published
  // article; from then on every term page must be reached from one.
  const anyPublished = articles.some((a) => a.data.status !== 'draft')
  for (const term of terms) {
    if (!term.data.page) continue
    const file = `src/content/glossary/${term.id}.md`
    if (!term.data.searchTitle?.trim()) {
      errors.push(`${file}: an entry with "page: true" must have a "searchTitle" (the page's title and H1).`)
    }
    const words = countWords(term.body)
    if (words < TERM_PAGE_MIN_WORDS) {
      errors.push(
        `${file}: an entry with its own page must have at least ${TERM_PAGE_MIN_WORDS} words; ` +
          `it has ${words} words. A short page does not get indexed; either expand the body or remove "page".`,
      )
    }
    if (anyPublished && articlesMentioningTerm(articles, term.id).length === 0) {
      errors.push(
        `${file}: an entry with its own page must appear in at least one published article with <T k="${term.id}">; ` +
          'the page leads the reader to those articles.',
      )
    }
  }
  return errors
}
