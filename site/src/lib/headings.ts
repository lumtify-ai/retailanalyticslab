// site/src/lib/headings.ts
//
// The headings that go into an article's "In this article" menu. Only the h2s
// are taken from Astro's render() → headings list; subheadings crowd the menu
// (spec §6).

type Heading = { depth: number; slug: string; text: string }

export function articleHeadings(headings: Heading[]): { slug: string; text: string }[] {
  return headings
    .filter((heading) => heading.depth === 2)
    .map(({ slug, text }) => ({ slug, text }))
}
