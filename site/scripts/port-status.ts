// site/scripts/port-status.ts
//
// Lists what the Turkish edition has that this site has not ported, English
// pages whose Turkish source is gone, and Turkish pages committed after their
// English page last changed (src/lib/portStatus.ts). For glossary terms it also
// says where terms.tsv (page_tr) and the Turkish edition disagree on which terms
// have a page, and which terms are a page there and a short entry here.
//
// Usage: tsx scripts/port-status.ts [--warn]
// The Turkish repository is TR_EDITION_REPO, or ../perakendeanalitigi next to
// this repository. Without it the script says so and exits 0. Exit code 1 when
// something is missing or orphaned or page_tr is wrong, unless --warn (the build runs it that way,
// so a new Turkish article never blocks a deploy of this site).

import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { findGlossary } from '../src/lib/editions'
import { portStatus, type Item } from '../src/lib/portStatus'

const warnOnly = process.argv.includes('--warn')
const enRepo = dirname(findGlossary())
const trRepo = resolve(process.env.TR_EDITION_REPO ?? resolve(enRepo, '..', 'perakendeanalitigi'))

if (!existsSync(resolve(trRepo, 'site', 'src', 'content'))) {
  console.log(`Port status: no Turkish edition at ${trRepo}; skipped (set TR_EDITION_REPO).`)
  process.exit(0)
}

const s = portStatus({ enRepo, trRepo })
const show = (title: string, items: Item[], line: (i: Item) => string) => {
  if (items.length === 0) return
  console.log(`${title} (${items.length}):`)
  for (const i of items) console.log(`  [${i.collection}] ${line(i)}`)
}

console.log(`Port status: ${s.paired} pages paired with the Turkish edition at ${trRepo}.`)
show('Not ported yet', s.missing, (i) => `${i.tr} — ${i.reason}${i.en ? ` (${i.en})` : ''}`)
show('English with no Turkish source', s.orphans, (i) => `${i.en}`)
show('Turkish committed after the English last changed', s.editedLater, (i) => `${i.tr} → ${i.en}`)
show('glossary/terms.tsv page_tr is wrong', s.termPagesDisagree, (i) => `${i.tr} — ${i.reason}`)
show('A page in Turkish, a short entry here', s.termPagesNotPromoted, (i) => `${i.tr} → ${i.en}`)
const nothing = [s.missing, s.orphans, s.editedLater, s.termPagesDisagree, s.termPagesNotPromoted]
if (nothing.every((list) => list.length === 0)) {
  console.log('Everything in the Turkish edition is ported, and nothing changed there since.')
}
if (!warnOnly && (s.missing.length > 0 || s.orphans.length > 0 || s.termPagesDisagree.length > 0)) {
  process.exitCode = 1
}
