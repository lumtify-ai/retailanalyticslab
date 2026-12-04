/** Where an article sits in the hierarchy. Without a series it is in a single area. */
export type ArticlePath = {
  area: string
  series: string | null
  slug: string
}

/**
 * Turns a collection id into the hierarchy.
 *
 * Area and series are not kept in frontmatter; where the file sits is the
 * only truth. So the path and the metadata cannot drift apart.
 */
export function parseArticlePath(id: string): ArticlePath {
  const parts = id.split('/').filter(Boolean)

  if (parts.length === 2) {
    return { area: parts[0], series: null, slug: parts[1] }
  }
  if (parts.length === 3) {
    return { area: parts[0], series: parts[1], slug: parts[2] }
  }

  throw new Error(
    `An article path must have two or three parts; "${id}" has ${parts.length}. ` +
      'Expected: <area>/<slug> or <area>/<series>/<slug>',
  )
}

/** The article's absolute URL. The order does not appear in the URL. */
export function articleUrl(path: ArticlePath): string {
  const parts = path.series
    ? [path.area, path.series, path.slug]
    : [path.area, path.slug]
  return `/${parts.join('/')}/`
}
