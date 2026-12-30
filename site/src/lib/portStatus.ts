// site/src/lib/portStatus.ts
//
// What the Turkish edition has that this site has not ported yet, and what the
// Turkish edition changed after the English page was last touched. Read by
// scripts/port-status.ts; the logic is here so that the tests can run it on a
// fixture.
//
// The pairing comes from the glossary (glossary/site.tsv, terms.tsv, names.tsv),
// as for the hreflang links (src/lib/editions.ts). A Turkish file is "missing"
// when the glossary has no row for it or the English file the row names does
// not exist; it is "edited later" when its last commit in the Turkish repository
// is newer than the last commit of the English file (an uncommitted English file
// counts as changed now). That is a hint, not a verdict: a Turkish commit that
// only fixes a typo is listed too.
//
// Glossary terms get two more checks, because a term is either a short entry or
// a page of its own in each edition. `termPagesDisagree`: terms.tsv (column
// page_tr, which decides the hreflang link) says something else than the
// Turkish entry's `sayfa: true`. `termPagesNotPromoted`: the Turkish edition
// has made the term a page and this one still has the short entry.

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { readTsv } from './editions'

/** A content collection: Turkish folder, English folder, how a Turkish id becomes an English id. */
type Collection = { label: string; tr: string; en: string; ext: string }

const COLLECTIONS: Collection[] = [
  { label: 'article', tr: 'content/yazi', en: 'content/article', ext: '.mdx' },
  { label: 'series', tr: 'content/dizi', en: 'content/series', ext: '.md' },
  { label: 'area', tr: 'content/alan', en: 'content/area', ext: '.md' },
  { label: 'term', tr: 'content/sozluk', en: 'content/glossary', ext: '.md' },
  { label: 'cast', tr: 'content/kadro', en: 'content/cast', ext: '.md' },
  { label: 'demo', tr: 'data/senaryolar', en: 'data/scenarios', ext: '.json' },
]

export type Item = { collection: string; tr: string; en?: string; reason?: string }

export type PortStatus = {
  /** Turkish files with no English counterpart. */
  missing: Item[]
  /** English files whose Turkish counterpart no longer exists. */
  orphans: Item[]
  /** Pairs whose Turkish file was committed after the English file last changed. */
  editedLater: Item[]
  /** Pairs found. */
  paired: number
  /** Terms whose page_tr in terms.tsv is not what the Turkish entry says. */
  termPagesDisagree: Item[]
  /** Terms that are a page in the Turkish edition and a short entry here. */
  termPagesNotPromoted: Item[]
}

export type Options = {
  /** The English repository root (holds glossary/ and site/). */
  enRepo: string
  /** The Turkish repository root (holds site/). */
  trRepo: string
}

function files(root: string, ext: string): string[] {
  if (!existsSync(root)) return []
  const out: string[] = []
  for (const name of readdirSync(root)) {
    const path = join(root, name)
    if (statSync(path).isDirectory()) out.push(...files(path, ext))
    else if (path.endsWith(ext) || (ext === '.mdx' && path.endsWith('.md'))) out.push(path)
  }
  return out
}

/** Id of a content file: its path under the collection root, without extension, with "/". */
function idOf(root: string, path: string): string {
  return relative(root, path).split(sep).join('/').replace(/\.(mdx?|json)$/, '')
}

/** Turkish id → English id, per collection, from the glossary. */
function idMaps(glossary: string): Record<string, Map<string, string>> {
  const site = readTsv(join(glossary, 'site.tsv'))
  const of = (kinds: string[]) =>
    new Map(site.filter((r) => kinds.includes(r.kind)).map((r) => [r.slug_tr, r.slug_en]))
  const terms = readTsv(join(glossary, 'terms.tsv'))
  const cast = readTsv(join(glossary, 'names.tsv')).filter((r) => r.kind === 'cast')
  return {
    article: of(['article']),
    series: of(['series']),
    area: of(['stage', 'shelf']),
    term: new Map(terms.map((r) => [r.slug_tr, r.slug_en])),
    cast: new Map(cast.map((r) => [r.name_tr.toLowerCase(), r.name_en.toLowerCase()])),
    demo: of(['demo']),
  }
}

/** Last commit time (seconds) of every file under `dir`, newest first wins. */
function lastCommits(repo: string, dir: string): Map<string, number> {
  const out = new Map<string, number>()
  let log: string
  try {
    log = execFileSync('git', ['-C', repo, 'log', '--format=@%ct', '--name-only', '--', dir], {
      encoding: 'utf-8',
      maxBuffer: 64 * 1024 * 1024,
    })
  } catch {
    return out
  }
  let time = 0
  for (const line of log.split(/\r?\n/)) {
    if (line.startsWith('@')) time = Number(line.slice(1))
    else if (line && !out.has(line)) out.set(line, time)
  }
  return out
}

/** Files git does not consider committed as they are (modified or untracked). */
function uncommitted(repo: string, dir: string): Set<string> {
  try {
    const out = execFileSync('git', ['-C', repo, 'status', '--porcelain', '--untracked-files=all', '--', dir], {
      encoding: 'utf-8',
    })
    return new Set(out.split(/\r?\n/).filter(Boolean).map((l) => l.slice(3).replace(/^"|"$/g, '')))
  } catch {
    return new Set()
  }
}

export function portStatus({ enRepo, trRepo }: Options): PortStatus {
  const maps = idMaps(join(enRepo, 'glossary'))
  const trSite = join(trRepo, 'site', 'src')
  const enSite = join(enRepo, 'site', 'src')
  const trTimes = lastCommits(trRepo, 'site/src')
  const enTimes = lastCommits(enRepo, 'site/src')
  const enDirty = uncommitted(enRepo, 'site/src')
  const rel = (repo: string, path: string) => relative(repo, path).split(sep).join('/')

  const status: PortStatus = {
    missing: [],
    orphans: [],
    editedLater: [],
    paired: 0,
    termPagesDisagree: [],
    termPagesNotPromoted: [],
  }
  const flag = (file: string, key: string) =>
    existsSync(file) && new RegExp(`^${key}:\\s*true\\s*$`, 'm').test(readFileSync(file, 'utf-8'))
  for (const row of readTsv(join(enRepo, 'glossary', 'terms.tsv'))) {
    const trFile = join(trSite, 'content', 'sozluk', `${row.slug_tr}.md`)
    const enFile = join(enSite, 'content', 'glossary', `${row.slug_en}.md`)
    if (!existsSync(trFile)) continue
    const trPage = flag(trFile, 'sayfa')
    const item = { collection: 'term', tr: rel(trRepo, trFile), en: rel(enRepo, enFile) }
    if (trPage !== (row.page_tr === 'yes')) {
      status.termPagesDisagree.push({
        ...item,
        reason: trPage ? 'a page in Turkish, page_tr is empty' : 'not a page in Turkish, page_tr is yes',
      })
    }
    if (trPage && existsSync(enFile) && !flag(enFile, 'page')) status.termPagesNotPromoted.push(item)
  }
  for (const c of COLLECTIONS) {
    const trRoot = join(trSite, c.tr)
    const enRoot = join(enSite, c.en)
    const map = maps[c.label]
    const seen = new Set<string>()
    for (const trFile of files(trRoot, c.ext)) {
      const trId = idOf(trRoot, trFile)
      const enId = map.get(trId)
      const trRel = rel(trRepo, trFile)
      if (enId === undefined) {
        status.missing.push({ collection: c.label, tr: trRel, reason: 'no glossary row' })
        continue
      }
      const enFile = [c.ext, '.md', '.mdx'].map((e) => join(enRoot, enId + e)).find(existsSync)
      if (!enFile) {
        status.missing.push({ collection: c.label, tr: trRel, en: `site/src/${c.en}/${enId}${c.ext}`, reason: 'no English file' })
        continue
      }
      seen.add(enFile)
      status.paired += 1
      const enRel = rel(enRepo, enFile)
      const trTime = trTimes.get(trRel) ?? 0
      const enTime = enDirty.has(enRel) ? Number.POSITIVE_INFINITY : (enTimes.get(enRel) ?? Number.POSITIVE_INFINITY)
      if (trTime > enTime) status.editedLater.push({ collection: c.label, tr: trRel, en: enRel })
    }
    for (const enFile of files(enRoot, c.ext)) {
      if (!seen.has(enFile)) status.orphans.push({ collection: c.label, tr: '', en: rel(enRepo, enFile) })
    }
  }
  return status
}
