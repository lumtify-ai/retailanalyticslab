// site/src/lib/treeShape.ts
//
// Since the site's central claim is that "the hierarchy lives in the file
// path", **the file tree itself is the schema.** src/lib/validate.ts checks the
// *inside* of the files it finds; this module checks *which file sits where*.
//
// The split is not arbitrary: with a broken tree the content checks give
// misleading errors (for example, the articles of a series whose area file is
// missing are reported one by one as "undefined area", when the one thing
// missing is a single file). So the caller runs this step before `validateAll`
// and does not enter the content checks at all if the tree is broken (see
// scripts/validate.ts).
//
// Silent failures caught:
//   1. A series/article in a folder with no area file — `validate` says
//      "clean", `astro build` crashes with a native abort on getEntry(...)!
//      and the user sees `dist/.prerender/chunks/index_*.mjs:54`.
//   2. An unexpected extension in a collection folder — the glob loader never
//      loads the file and the page silently disappears.
//   3. Two different files producing the same URL — Astro prints a quiet
//      [WARN] and one of the pages is not built.
//   4. A series id that is not two parts — the page is built at the wrong URL.
//   5. An empty `definition` — zod's `z.string()` lets the empty string pass.
//   6. An area file with no counterpart on the map (src/data/map.ts) — a
//      misspelt stage slug silently passes as an "off-map shelf" and never
//      shows on that stage's page.
//   7. A `title` written in the area file of a map stage — the title comes
//      from the map (see areaTitle.ts); if the two disagree, which one shows
//      cannot be told without reading the code.
//   8. An area file that is a map stage but has no series under it — the
//      stage page stays empty, and the build does not count that as an error.
//   9. A single article directly under a map stage — the sitemap and the
//      noindex rule diverge (see validateAreaMap).

import { findStage, FOUNDATIONS } from '../data/map'

/** Minimum length of an area's `definition`. A definition sentence is never shorter. */
export const DEFINITION_MIN_LENGTH = 40

export type Collection = 'area' | 'series' | 'article' | 'glossary' | 'cast'

/**
 * A single file in the content tree.
 *
 * `relativePath` is given from the collection root, **with its extension**,
 * and with forward slashes (`/`) on every platform; normalising the output of
 * `path.relative` on Windows is the caller's job.
 */
export type TreeFile = {
  collection: Collection
  relativePath: string
  /** Frontmatter. Only read for `area`, plus the series' `demo` field. */
  data?: Record<string, unknown>
}

const EXPECTED_EXTENSION: Record<Collection, string> = {
  area: '.md',
  series: '.md',
  article: '.mdx',
  glossary: '.md',
  cast: '.md',
}

/** How many path parts are expected from the collection root. */
const EXPECTED_DEPTH: Record<Collection, number[]> = {
  area: [1],
  series: [2],
  article: [2, 3],
  glossary: [1],
  cast: [1],
}

const DEPTH_SHAPE: Record<Collection, string> = {
  area: '<area>.md',
  series: '<area>/<series>.md',
  article: '<area>/<slug>.mdx or <area>/<series>/<slug>.mdx',
  glossary: '<term>.md',
  cast: '<person>.md',
}

/** Routes fixed in code rather than derived from collections. */
const FIXED_ROUTES: { url: string; source: string }[] = [
  { url: '/', source: 'src/pages/index.astro' },
  { url: '/glossary/', source: 'src/pages/glossary.astro' },
  { url: '/cast/', source: 'src/pages/cast.astro' },
  { url: '/dataset/', source: 'src/pages/dataset.astro' },
  { url: '/pre-season/', source: 'src/pages/pre-season.astro' },
  { url: '/in-season/', source: 'src/pages/in-season.astro' },
  { url: '/other-processes/', source: 'src/pages/other-processes.astro' },
]

function extensionOf(path: string): string {
  const dot = path.lastIndexOf('.')
  const slash = path.lastIndexOf('/')
  return dot > slash ? path.slice(dot) : ''
}

function withoutExtension(path: string): string {
  const extension = extensionOf(path)
  return extension ? path.slice(0, -extension.length) : path
}

function sourcePath(file: TreeFile): string {
  return `src/content/${file.collection}/${file.relativePath}`
}

/** Does the extension match the collection's glob pattern? */
function validateExtensions(files: TreeFile[]): string[] {
  return files
    .filter((file) => extensionOf(file.relativePath) !== EXPECTED_EXTENSION[file.collection])
    .map((file) => {
      const found = extensionOf(file.relativePath) || '(no extension)'
      const expected = EXPECTED_EXTENSION[file.collection]
      return (
        `${sourcePath(file)} has an unexpected extension: "${found}". ` +
        `The "${file.collection}" collection only loads "${expected}" files. ` +
        'This file is silently ignored by the build — its page is never built, ' +
        `with neither error nor warning. Change the extension to "${expected}" or ` +
        'move the file out of the content tree.'
      )
    })
}

/** Does the file sit at the depth the collection expects? */
function validateDepths(files: TreeFile[]): string[] {
  return files
    .filter((file) => {
      const parts = withoutExtension(file.relativePath).split('/').filter(Boolean)
      return !EXPECTED_DEPTH[file.collection].includes(parts.length)
    })
    .map((file) => {
      const parts = withoutExtension(file.relativePath).split('/').filter(Boolean)
      return (
        `${sourcePath(file)} is at the wrong depth: ${parts.length} parts. ` +
        `The expected shape in the "${file.collection}" collection is ` +
        `${DEPTH_SHAPE[file.collection]}. ` +
        'The hierarchy lives in the file path; a file at the wrong depth produces the wrong URL.'
      )
    })
}

/** Does the folder of every series and every article have an area file? */
function validateAreasExist(files: TreeFile[]): string[] {
  const areaIds = new Set(
    files
      .filter((file) => file.collection === 'area')
      .map((file) => withoutExtension(file.relativePath)),
  )

  return files
    .filter((file) => file.collection === 'series' || file.collection === 'article')
    .filter((file) => !areaIds.has(withoutExtension(file.relativePath).split('/')[0]))
    .map((file) => {
      const area = withoutExtension(file.relativePath).split('/')[0]
      const what = file.collection === 'series' ? 'series' : 'article'
      return (
        `${sourcePath(file)}: this ${what} sits under the area "${area}", but ` +
        `src/content/area/${area}.md does not exist. ` +
        'Add the area file or move this file into the folder of a defined area. ' +
        'While the area file is missing, the build crashes while building pages, ' +
        'because the area entry is undefined; the error message points at a compiled ' +
        'chunk file and not at the missing area file.'
      )
    })
}

/** The URLs a file produces (and its demo page, if it has one). */
function urlsOf(file: TreeFile): string[] {
  const parts = withoutExtension(file.relativePath).split('/').filter(Boolean)

  if (file.collection === 'area' || file.collection === 'article') {
    return [`/${parts.join('/')}/`]
  }
  if (file.collection === 'series') {
    const cover = `/${parts.join('/')}/`
    return file.data?.demo === true ? [cover, `${cover}demo/`] : [cover]
  }
  return []
}

/** Do two different files produce the same URL? */
function validateUrlCollisions(files: TreeFile[]): string[] {
  const owners = new Map<string, string[]>()

  for (const { url, source } of FIXED_ROUTES) {
    owners.set(url, [source])
  }

  for (const file of files) {
    for (const url of urlsOf(file)) {
      const source =
        url.endsWith('/demo/') && file.collection === 'series'
          ? `${sourcePath(file)} (demo: true)`
          : sourcePath(file)
      owners.set(url, [...(owners.get(url) ?? []), source])
    }
  }

  return [...owners]
    .filter(([, sources]) => sources.length > 1)
    .map(
      ([url, sources]) =>
        `"${url}" is produced by ${sources.length} sources at once: ` +
        `${sources.join(', ')}. ` +
        'On a colliding route Astro only prints a [WARN] and never builds one of the ' +
        'pages; which one is dropped depends on route priority. Rename one of the ' +
        'sources.',
    )
}

/** Is the area file's `definition` really filled in? */
function validateDefinitions(files: TreeFile[]): string[] {
  return files
    .filter((file) => file.collection === 'area')
    .map((file) => {
      const raw = file.data?.definition
      const definition = typeof raw === 'string' ? raw.trim() : ''
      if (definition.length >= DEFINITION_MIN_LENGTH) return null
      return (
        `The "definition" field in ${sourcePath(file)} is ${definition.length} characters; ` +
        `it must be at least ${DEFINITION_MIN_LENGTH}. ` +
        "The area page's first paragraph opens straight with the definition (design doc §3); " +
        'it is the sentence AI tools quote, and it cannot be left empty.'
      )
    })
    .filter((error): error is string => error !== null)
}

/**
 * Is every area file a stage on Lumtify's map, or the `foundations` shelf?
 * There is no third option.
 *
 * An area file that is a stage may not set `title` (the title comes from the
 * map, see areaTitle.ts) and must have at least one series file under it (a
 * stage page lists series cards; a stage without series stays empty).
 * `foundations`, being the only shelf off the map, conversely MUST set
 * `title` and is exempt from the series requirement (it holds single
 * articles). It is also the only area that may hold single articles; a
 * stage's articles are in a series.
 */
function validateAreaMap(files: TreeFile[]): string[] {
  const seriesAreas = new Set(
    files
      .filter((file) => file.collection === 'series')
      .map((file) => withoutExtension(file.relativePath).split('/')[0]),
  )

  const errors: string[] = []

  // A single article (`article/<area>/<slug>.mdx`) only sits on the
  // Foundations shelf. A single article directly under a stage would split two
  // rules: the sitemap counts a stage as active by looking for a published
  // article under `article/<stage>/` (publication.mjs · inactiveStageUrls),
  // while noindex looks for a published series covering an algorithm
  // (mapStatus.ts · isStageActive).
  for (const file of files) {
    if (file.collection !== 'article') continue
    const parts = withoutExtension(file.relativePath).split('/').filter(Boolean)
    if (parts.length !== 2) continue
    const found = findStage(parts[0])
    if (!found) continue
    errors.push(
      `${sourcePath(file)} is a single article sitting directly under a map stage ` +
        `("${found.stage.name}"). A single article may only sit on the "${FOUNDATIONS}" ` +
        "shelf; a stage's articles are inside a series. Without this rule the stage " +
        'page is announced in the sitemap but prints noindex, and the build does not ' +
        `notice. Move the article into a series (src/content/article/${parts[0]}/` +
        `<series>/${parts[1]}.mdx) or onto the "${FOUNDATIONS}" shelf.`,
    )
  }

  for (const file of files) {
    if (file.collection !== 'area') continue
    const id = withoutExtension(file.relativePath)
    const found = findStage(id)

    if (found) {
      if (file.data?.title !== undefined) {
        errors.push(
          `${sourcePath(file)} is a map stage ("${found.stage.name}") but sets a ` +
            '"title" field; the title comes from the map (src/data/map.ts, see ' +
            'areaTitle.ts). If the two disagree, which name shows cannot be told ' +
            'without reading the code. Delete the "title" field from the frontmatter.',
        )
      }
      if (!seriesAreas.has(id)) {
        errors.push(
          `${sourcePath(file)} is a map stage but has no series file under it ` +
            `(src/content/series/${id}/*.md). A stage page lists series cards; a ` +
            'stage page without series silently stays empty, and the build does not ' +
            'count that as an error. Add at least one series file.',
        )
      }
      continue
    }

    if (id === FOUNDATIONS) {
      if (file.data?.title === undefined) {
        errors.push(
          `${sourcePath(file)} is an off-map shelf ("${FOUNDATIONS}") but has no ` +
            '"title" field. Area pages that are not stages take their title from ' +
            'frontmatter (see areaTitle.ts); without a title the page fails at build ' +
            'time. Add a "title" field.',
        )
      }
      continue
    }

    errors.push(
      `${sourcePath(file)} matches no stage in src/data/map.ts and is not ` +
        `"${FOUNDATIONS}" either ("${id}"). An area file must be either a stage on ` +
        `the map or the off-map shelf "${FOUNDATIONS}"; otherwise a misspelt slug ` +
        'silently behaves like an "off-map shelf" and never shows on the stage ' +
        'page. Correct the slug or add it to the map.',
    )
  }

  return errors
}

/**
 * Validates the shape of the content tree. An empty array means the tree is
 * sound.
 *
 * The steps depend on each other: the URL and the area of a file with a wrong
 * extension or depth are meaningless, so such a file does not enter the later
 * steps.
 */
export function validateTreeShape(files: TreeFile[]): string[] {
  const extensionErrors = validateExtensions(files)
  const extensionOk = files.filter(
    (file) => extensionOf(file.relativePath) === EXPECTED_EXTENSION[file.collection],
  )

  const depthErrors = validateDepths(extensionOk)
  const shapeOk = extensionOk.filter((file) => {
    const parts = withoutExtension(file.relativePath).split('/').filter(Boolean)
    return EXPECTED_DEPTH[file.collection].includes(parts.length)
  })

  return [
    ...extensionErrors,
    ...depthErrors,
    ...validateAreasExist(shapeOk),
    ...validateUrlCollisions(shapeOk),
    ...validateDefinitions(shapeOk),
    ...validateAreaMap(shapeOk),
  ]
}
