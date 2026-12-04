import { articleUrl, parseArticlePath } from './path'

type RawArticle = {
  id: string
  data: {
    title: string
    type: string
    order: number
    status: string
    summary: string
  }
}

export type ArticleSummary = {
  id: string
  slug: string
  title: string
  type: string
  order: number
  status: string
  summary: string
  url: string
}

function summarise(raw: RawArticle): ArticleSummary {
  const path = parseArticlePath(raw.id)
  return {
    id: raw.id,
    slug: path.slug,
    title: raw.data.title,
    type: raw.data.type,
    order: raw.data.order,
    status: raw.data.status,
    summary: raw.data.summary,
    url: articleUrl(path),
  }
}

function byOrder(a: ArticleSummary, b: ArticleSummary): number {
  return a.order - b.order
}

/** A series' articles, in reading order. */
export function seriesArticles(
  articles: RawArticle[],
  area: string,
  series: string,
): ArticleSummary[] {
  return articles
    .filter((raw) => raw.id.startsWith(`${area}/${series}/`))
    .map(summarise)
    .sort(byOrder)
}

/** The articles directly under a single area. */
export function areaArticles(articles: RawArticle[], area: string): ArticleSummary[] {
  return articles
    .filter((raw) => {
      const path = parseArticlePath(raw.id)
      return path.area === area && path.series === null
    })
    .map(summarise)
    .sort(byOrder)
}

/** The previous and next neighbour of an article in a sorted list. */
export function neighbours(
  sorted: ArticleSummary[],
  slug: string,
): { previous: ArticleSummary | null; next: ArticleSummary | null } {
  const at = sorted.findIndex((a) => a.slug === slug)
  if (at === -1) return { previous: null, next: null }
  return {
    previous: sorted[at - 1] ?? null,
    next: sorted[at + 1] ?? null,
  }
}
