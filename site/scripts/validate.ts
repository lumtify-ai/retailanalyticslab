// site/scripts/validate.ts
//
// Enforces the content invariants before the build. The brief proposed an
// Astro integration (importing the astro:content virtual module from
// astro:build:start), but there is no guarantee that this module resolves
// reliably in an integration context — the same class of error already
// happened once on the Vitest side of the Turkish site. Instead this script
// reads the content files straight from disk, does not depend on Astro at all
// and runs as a separate step before `npm run build`.
//
// Usage: tsx scripts/validate.ts [contentRoot]
// Without contentRoot, "src/content" is used.

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { extname, join, relative, resolve, sep } from 'node:path'
import matter from 'gray-matter'
import {
  validateAll,
  type AreaInput,
  type ArticleInput,
  type SeriesInput,
} from '../src/lib/validate'
import { validateTreeShape, type Collection, type TreeFile } from '../src/lib/treeShape'
import { validateGlossaryPages, type TermInput } from '../src/lib/glossaryPage'

type Entry = { id: string; data: Record<string, unknown>; body: string }
type CollectionResult = { entries: Entry[]; missing: boolean }

/** Every collection that enters the tree shape check. */
const COLLECTIONS: Collection[] = ['area', 'series', 'article', 'glossary', 'cast']

/**
 * Scans a directory recursively for the given extension.
 *
 * That `start` exists is already checked by the caller (in readCollection) —
 * a readdirSync error is not swallowed here; if something truly unexpected
 * happens (e.g. a permissions problem) the script fails loudly. A silent catch
 * was the real flaw: it created the illusion of "no errors" on an empty or
 * wrong root.
 */
function scanFiles(start: string, extension: string | null): string[] {
  const results: string[] = []

  function walk(dir: string) {
    for (const name of readdirSync(dir)) {
      // Files starting with a dot are not content (.gitkeep, .DS_Store).
      if (name.startsWith('.')) continue
      const fullPath = join(dir, name)
      const info = statSync(fullPath)
      if (info.isDirectory()) {
        walk(fullPath)
      } else if (info.isFile() && (extension === null || extname(name) === extension)) {
        results.push(fullPath)
      }
    }
  }

  walk(start)
  return results
}

/**
 * Turns a file path into an id without extension, relative to the collection
 * root.
 *
 * Follows the same rule as Astro's glob loader: the id is the path relative
 * to the root. path.relative produces backslashes (`\`) on Windows; ids are
 * compared with forward slashes (`/`) on every platform (see
 * parseArticlePath), so without normalising here every article on Windows
 * would get an "undefined area" error.
 */
function makeId(collectionRoot: string, filePath: string): string {
  const rel = relative(collectionRoot, filePath)
  const noExtension = rel.slice(0, -extname(rel).length)
  return noExtension.split(sep).join('/')
}

/**
 * Reads a collection directory. If the directory does not exist at all it
 * returns `missing: true` instead of an empty array, so that the caller does
 * not silently confuse it with "the collection is empty" — a missing folder
 * and an empty collection are different things.
 */
function readCollection(contentRoot: string, subdir: string, extension: string): CollectionResult {
  const collectionRoot = join(contentRoot, subdir)
  if (!existsSync(collectionRoot)) {
    return { entries: [], missing: true }
  }
  const entries = scanFiles(collectionRoot, extension).map((filePath) => {
    const raw = readFileSync(filePath, 'utf-8')
    const { data, content } = matter(raw)
    return { id: makeId(collectionRoot, filePath), data, body: content }
  })
  return { entries, missing: false }
}

/**
 * Collects **every** file in the content tree — whatever its extension.
 *
 * readCollection filters on the expected extension; one of the tree check's
 * main jobs is exactly the question "is there a file with an unexpected
 * extension?", so no filtering can happen here. Frontmatter is only read for
 * extensions Astro can load; there is no point handing a `.txt` file to
 * gray-matter.
 */
function collectTreeFiles(contentRoot: string): TreeFile[] {
  const files: TreeFile[] = []

  for (const collection of COLLECTIONS) {
    const collectionRoot = join(contentRoot, collection)
    if (!existsSync(collectionRoot)) continue

    for (const fullPath of scanFiles(collectionRoot, null)) {
      const relativePath = relative(collectionRoot, fullPath).split(sep).join('/')
      const extension = extname(fullPath)
      const readable = extension === '.md' || extension === '.mdx'
      files.push({
        collection,
        relativePath,
        data: readable
          ? (matter(readFileSync(fullPath, 'utf-8')).data as Record<string, unknown>)
          : undefined,
      })
    }
  }
  return files
}

function run(): void {
  const contentRootArg = process.argv[2] ?? 'src/content'
  const contentRoot = resolve(process.cwd(), contentRootArg)

  if (!existsSync(contentRoot)) {
    console.error(
      `Content root not found: "${contentRoot}" (argument given: "${contentRootArg}"). ` +
        'Validation could not run — this must stop the build, not pass silently.',
    )
    process.exitCode = 1
    return
  }

  const articleResult = readCollection(contentRoot, 'article', '.mdx')
  const seriesResult = readCollection(contentRoot, 'series', '.md')
  const areaResult = readCollection(contentRoot, 'area', '.md')
  const glossaryResult = readCollection(contentRoot, 'glossary', '.md')

  const missingFolders = (
    [
      ['article', articleResult],
      ['series', seriesResult],
      ['area', areaResult],
      ['glossary', glossaryResult],
    ] as const
  )
    .filter(([, result]) => result.missing)
    .map(([name]) => name)

  // Tree shape first. Content errors produced on a broken tree are
  // misleading: a single missing area file yields a separate "undefined area"
  // line for every article in that area, and the file actually missing gets
  // lost.
  const treeErrors = validateTreeShape(collectTreeFiles(contentRoot))
  if (treeErrors.length > 0) {
    for (const error of treeErrors) {
      console.error(error)
    }
    console.error(
      `The content tree's shape is invalid, with ${treeErrors.length} error(s). ` +
        'The content checks did not run: content errors produced on a broken tree ' +
        'are misleading. Fix the file layout above first.',
    )
    process.exitCode = 1
    return
  }

  const articles: ArticleInput[] = articleResult.entries.map((e) => ({
    id: e.id,
    body: e.body,
    data: e.data as ArticleInput['data'],
  }))

  const series: SeriesInput[] = seriesResult.entries.map((e) => ({
    id: e.id,
    data: e.data as SeriesInput['data'],
  }))

  const areas: AreaInput[] = areaResult.entries.map((e) => ({ id: e.id, body: e.body }))
  const terms = glossaryResult.entries.map((e) => e.id)

  // A silent "success" on an empty or wrong content root is the most
  // dangerous class of flaw: validation never ran, yet the build still goes
  // live. So finding no content at all counts as an error too — the decision
  // is not left to the script's discretion.
  //
  // The Turkish script required at least one article and one term. This
  // edition starts with no articles (they are ported one series at a time), so
  // zero articles is a legitimate state here; the guard rests on terms and
  // areas instead, which a real content root always has and a wrong root does
  // not.
  if (terms.length === 0 || areas.length === 0) {
    console.error(
      `Not enough content found in the content root: "${contentRoot}" (argument given: "${contentRootArg}"). ` +
        `Found ${articles.length} articles, ${terms.length} terms, ${areas.length} areas.` +
        (missingFolders.length > 0
          ? ` Missing collection folders: ${missingFolders.join(', ')}.`
          : ' These folders exist but are empty; did you run it on the wrong root?'),
    )
    process.exitCode = 1
    return
  }

  const termInputs: TermInput[] = glossaryResult.entries.map((e) => ({
    id: e.id,
    body: e.body,
    data: e.data as TermInput['data'],
  }))
  const errors = [
    ...validateAll(articles, series, areas, terms),
    ...validateGlossaryPages(termInputs, articles),
  ]

  if (errors.length === 0) {
    console.log(`Content validated: ${articles.length} articles, ${terms.length} terms.`)
    return
  }

  for (const error of errors) {
    console.error(error)
  }
  console.error(`Content validation failed with ${errors.length} error(s).`)
  process.exitCode = 1
}

run()
