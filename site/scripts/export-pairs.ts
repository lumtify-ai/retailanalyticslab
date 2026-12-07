// site/scripts/export-pairs.ts
//
// Writes the Turkish edition's half of the hreflang pairing: the JSON file the
// Turkish site reads (site/src/data/ingilizce.json in its repository) to link
// each of its pages to the English page. The pairs come from the glossary
// (src/lib/editions.ts); only English pages that are built and indexed are
// written, so the Turkish site never points at a draft or a missing page.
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

const indexed = pairs().filter(({ en }) => {
  const page = join(DIST, en, 'index.html')
  return existsSync(page) && !readFileSync(page, 'utf-8').includes(NOINDEX)
})

// The keys are Turkish: the file lives in the Turkish repository.
const file = {
  kaynak: 'retailanalyticslab: site/scripts/export-pairs.ts (glossary/site.tsv, terms.tsv); elle düzenlenmez',
  site: 'https://retailanalyticslab.com',
  ciftler: indexed.map(({ tr, en }) => ({ tr, en })),
}
writeFileSync(output, JSON.stringify(file, null, 2) + '\n')
console.log(`${indexed.length} pairs written to ${output}`)
