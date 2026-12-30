// site/scripts/export-pairs.ts
//
// Writes the Turkish edition's half of the hreflang pairing: the JSON file the
// Turkish site reads (site/src/data/ingilizce.json in its repository) to link
// each of its pages to the English page. The pairs come from the glossary
// (src/lib/editions.ts); only English pages that are built and indexed are
// written, so the Turkish site never points at a draft or a missing page.
//
// A glossary term is written only when the Turkish edition has a page of its
// own for it (terms.tsv, column page_tr). The script checks that column against
// the Turkish repository before it writes: a term marked `yes` whose Turkish
// entry has no `sayfa: true`, or the other way round, stops the export, because
// the Turkish build refuses a pair whose Turkish page does not exist.
//
// Usage (after `npm run build`): tsx scripts/export-pairs.ts [output]
// Without output: site/src/data/ingilizce.json in TR_EDITION_REPO, or in
// ../perakendeanalitigi next to this repository.

import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { findGlossary, pairs } from '../src/lib/editions'

const DIST = fileURLToPath(new URL('../dist/', import.meta.url))
const NOINDEX = '<meta name="robots" content="noindex">'

const enRepo = dirname(findGlossary())
const trRepo = resolve(process.env.TR_EDITION_REPO ?? resolve(enRepo, '..', 'perakendeanalitigi'))
const output = resolve(process.argv[2] ?? join(trRepo, 'site', 'src', 'data', 'ingilizce.json'))

if (!existsSync(join(DIST, 'index.html'))) {
  console.error('No dist/: run `npm run build` first.')
  process.exit(1)
}

const all = pairs()

const disagree = all
  .filter((p) => p.kind === 'term')
  .filter((p) => {
    const entry = join(trRepo, 'site', 'src', 'content', p.tr.replace(/\/$/, '') + '.md')
    const page = existsSync(entry) && /^sayfa:\s*true\s*$/m.test(readFileSync(entry, 'utf-8'))
    return page !== p.trPage
  })
if (disagree.length > 0) {
  console.error('glossary/terms.tsv (page_tr) and the Turkish edition disagree on which terms have a page:')
  for (const p of disagree) console.error(`  ${p.tr} is marked ${p.trPage ? 'yes' : 'no'} in terms.tsv`)
  console.error('Correct the column (or check out the Turkish branch that is published) and run again.')
  process.exit(1)
}

const indexed = all.filter(({ en, trPage }) => {
  const page = join(DIST, en, 'index.html')
  return trPage && existsSync(page) && !readFileSync(page, 'utf-8').includes(NOINDEX)
})

// The keys are Turkish: the file lives in the Turkish repository.
const file = {
  kaynak: 'retailanalyticslab: site/scripts/export-pairs.ts (glossary/site.tsv, terms.tsv); elle düzenlenmez',
  site: 'https://retailanalyticslab.com',
  ciftler: indexed.map(({ tr, en }) => ({ tr, en })),
}
writeFileSync(output, JSON.stringify(file, null, 2) + '\n')
console.log(`${indexed.length} pairs written to ${output}`)
