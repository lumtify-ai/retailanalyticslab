// site/src/lib/editions.ts
//
// The page-by-page pairing of this site with its Turkish edition,
// perakendeanalitigi.com, for the `hreflang` links in the page head
// (src/layouts/Base.astro) and for the port report (scripts/port-status.ts).
//
// The two sites have the same route shapes (home, phase, area, series, series
// demo, article, glossary term, and the glossary, cast and dataset pages), so a
// pair is two paths built from the same rows of the glossary: glossary/site.tsv
// (phases, stages, the Foundations shelf, pages, series and articles) and
// glossary/terms.tsv (glossary terms). No path is written by hand here: a name
// is decided once, in the glossary (CLAUDE.md).

import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

export const TURKISH_SITE = 'https://perakendeanalitigi.com'

/** One page and its Turkish counterpart, both as site-relative paths with a trailing slash. */
export type Pair = { en: string; tr: string; kind: PairKind }

export type PairKind = 'home' | 'phase' | 'page' | 'area' | 'series' | 'demo' | 'article' | 'term'

type Row = Record<string, string>

/** Reads a TSV file with a header line (CRLF or LF). */
export function readTsv(path: string): Row[] {
  const lines = readFileSync(path, 'utf-8').split(/\r?\n/).filter((l) => l.length > 0)
  const header = lines[0].split('\t')
  return lines.slice(1).map((line) => {
    const cells = line.split('\t')
    return Object.fromEntries(header.map((h, i) => [h, cells[i] ?? '']))
  })
}

/** The repository's glossary/ folder, found by walking up from `start`. */
export function findGlossary(start: string = process.cwd()): string {
  let dir = resolve(start)
  for (;;) {
    const candidate = join(dir, 'glossary')
    if (existsSync(join(candidate, 'site.tsv'))) return candidate
    const up = dirname(dir)
    if (up === dir) throw new Error(`no glossary/site.tsv above ${start}`)
    dir = up
  }
}

/** Rows of site.tsv that are pages of their own (the counter pixel is not a page). */
const PAGE_KINDS = new Set(['phase', 'stage', 'shelf', 'page', 'series', 'article'])
const NOT_A_PAGE = new Set(['counter.gif'])

/** Every pair, in glossary order. */
export function pairs(glossary: string = findGlossary()): Pair[] {
  const out: Pair[] = [{ en: '/', tr: '/', kind: 'home' }]
  for (const row of readTsv(join(glossary, 'site.tsv'))) {
    if (!PAGE_KINDS.has(row.kind) || NOT_A_PAGE.has(row.slug_en)) continue
    const en = `/${row.slug_en}/`
    const tr = `/${row.slug_tr}/`
    switch (row.kind) {
      case 'phase':
        out.push({ en, tr, kind: 'phase' })
        break
      case 'page':
        out.push({ en, tr, kind: 'page' })
        break
      case 'stage':
      case 'shelf':
        out.push({ en, tr, kind: 'area' })
        break
      case 'series':
        out.push({ en, tr, kind: 'series' })
        out.push({ en: `${en}demo/`, tr: `${tr}demo/`, kind: 'demo' })
        break
      case 'article':
        out.push({ en, tr, kind: 'article' })
        break
    }
  }
  const glossaryPage = out.find((p) => p.kind === 'page' && p.en === '/glossary/')
  if (!glossaryPage) throw new Error('site.tsv has no glossary page row')
  for (const row of readTsv(join(glossary, 'terms.tsv'))) {
    out.push({ en: `${glossaryPage.en}${row.slug_en}/`, tr: `${glossaryPage.tr}${row.slug_tr}/`, kind: 'term' })
  }
  return out
}

let cached: Map<string, string> | undefined

/** The Turkish path of an English path, or undefined when the page has no pair. */
export function turkishPath(enPath: string): string | undefined {
  cached ??= new Map(pairs().map((p) => [p.en, p.tr]))
  const path = enPath.endsWith('/') ? enPath : `${enPath}/`
  return cached.get(path)
}
