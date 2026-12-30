// site/tests/editions.test.ts
//
// The pairing of this site's pages with the Turkish edition's
// (src/lib/editions.ts) and the port report (src/lib/portStatus.ts). The
// hreflang links themselves are checked on the built pages in build.test.ts.

import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, describe, expect, it } from 'vitest'
import { pairs, turkishPage, turkishPath } from '../src/lib/editions'
import { portStatus } from '../src/lib/portStatus'

const CONTENT = fileURLToPath(new URL('../src/content/', import.meta.url))

function ids(root: string, dir: string = root): string[] {
  const out: string[] = []
  for (const name of readdirSync(dir)) {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) out.push(...ids(root, path))
    else if (/\.mdx?$/.test(name)) out.push(relative(root, path).split(sep).join('/').replace(/\.mdx?$/, ''))
  }
  return out
}

describe('pairs with the Turkish edition', () => {
  it('pairs each kind of page through the glossary', () => {
    expect(turkishPath('/')).toBe('/')
    expect(turkishPath('/pre-season/')).toBe('/sezon-oncesi/')
    expect(turkishPath('/glossary/')).toBe('/sozluk/')
    expect(turkishPath('/cast/')).toBe('/kadro/')
    expect(turkishPath('/dataset/')).toBe('/veri-seti/')
    expect(turkishPath('/markdown/')).toBe('/indirim/')
    expect(turkishPath('/foundations/')).toBe('/temeller/')
    expect(turkishPath('/collection/sku-rationalisation/')).toBe('/koleksiyon/sku-rasyonalizasyonu/')
    expect(turkishPath('/collection/sku-rationalisation/demo/')).toBe('/koleksiyon/sku-rasyonalizasyonu/demo/')
    expect(turkishPath('/rpt/repeat-order/the-third-monday/')).toBe('/rpt/tekrar-siparis/ucuncu-pazartesi/')
    expect(turkishPath('/glossary/stock-keeping-unit/')).toBe('/sozluk/sku/')
  })

  it('names a Turkish page for hreflang only where the Turkish edition has one', () => {
    // A term the Turkish edition keeps as an entry on /sozluk/ is still a pair
    // for the port report, but it has no page to link to (terms.tsv, page_tr).
    expect(turkishPage('/glossary/stock-keeping-unit/')).toBe('/sozluk/sku/')
    expect(turkishPage('/glossary/inventory-turnover/')).toBe('/sozluk/stok-devir-hizi/')
    expect(turkishPath('/glossary/linehaul/')).toBe('/sozluk/ana-hat/')
    expect(turkishPage('/glossary/linehaul/')).toBeUndefined()
    expect(turkishPage('/markdown/')).toBe('/indirim/')
    expect(turkishPage('/no-such-page/')).toBeUndefined()
    const notTerms = pairs().filter((p) => p.kind !== 'term' && !p.trPage)
    expect(notTerms).toEqual([])
  })

  it('accepts a path without its trailing slash', () => {
    expect(turkishPath('/cast')).toBe('/kadro/')
  })

  it('has no pair for a page that is not in the glossary', () => {
    expect(turkishPath('/no-such-page/')).toBeUndefined()
    expect(turkishPath('/counter.gif')).toBeUndefined()
  })

  it('pairs one to one, both ways', () => {
    const all = pairs()
    expect(new Set(all.map((p) => p.en)).size).toBe(all.length)
    expect(new Set(all.map((p) => p.tr)).size).toBe(all.length)
  })

  it('every article, series, area and term of this site has a Turkish pair', () => {
    const unpaired = [
      ...ids(join(CONTENT, 'article')).map((id) => `/${id}/`),
      ...ids(join(CONTENT, 'series')).map((id) => `/${id}/`),
      ...ids(join(CONTENT, 'area')).map((id) => `/${id}/`),
      ...ids(join(CONTENT, 'glossary')).map((id) => `/glossary/${id}/`),
    ].filter((path) => turkishPath(path) === undefined)
    expect(unpaired).toEqual([])
  })
})

describe('port report', () => {
  const tmp = mkdtempSync(join(tmpdir(), 'port-status-'))
  afterAll(() => rmSync(tmp, { recursive: true, force: true }))

  const git = (repo: string, ...args: string[]) =>
    execFileSync('git', ['-C', repo, ...args], { encoding: 'utf-8' })
  const write = (path: string, text: string) => {
    mkdirSync(dirname(path), { recursive: true })
    writeFileSync(path, text)
  }
  const commit = (repo: string, when: string) => {
    git(repo, 'add', '-A')
    execFileSync('git', ['-C', repo, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-q', '-m', 'x'], {
      env: { ...process.env, GIT_AUTHOR_DATE: when, GIT_COMMITTER_DATE: when },
    })
  }

  it('finds unported, orphaned and later-edited pages', () => {
    const en = join(tmp, 'en')
    const tr = join(tmp, 'tr')
    for (const repo of [en, tr]) {
      mkdirSync(repo, { recursive: true })
      git(repo, 'init', '-q')
    }
    const tsv = (header: string, rows: string[]) => [header, ...rows].join('\r\n') + '\r\n'
    write(join(en, 'glossary/site.tsv'), tsv('kind\tslug_tr\tname_tr\tslug_en\tname_en\tnote', [
      'article\ta/s/bir\tBir\tx/s/one\tOne\t',
      'article\ta/s/iki\tİki\tx/s/two\tTwo\t',
    ]))
    write(join(en, 'glossary/terms.tsv'), tsv('slug_tr\tterm_tr\tterm_en\tslug_en\tnote', []))
    write(join(en, 'glossary/names.tsv'), tsv('kind\tname_tr\trole_tr\tname_en\trole_en\tnote', []))

    // Turkish: "bir" (edited after the port), "iki" (glossary row, no English file), "uc" (no row)
    write(join(tr, 'site/src/content/yazi/a/s/bir.mdx'), 'bir')
    write(join(tr, 'site/src/content/yazi/a/s/iki.mdx'), 'iki')
    write(join(tr, 'site/src/content/yazi/a/s/uc.mdx'), 'üç')
    commit(tr, '2026-01-01T00:00:00Z')
    // English: "one" ported, plus an orphan
    write(join(en, 'site/src/content/article/x/s/one.mdx'), 'one')
    write(join(en, 'site/src/content/article/x/s/old.mdx'), 'old')
    commit(en, '2026-02-01T00:00:00Z')
    write(join(tr, 'site/src/content/yazi/a/s/bir.mdx'), 'bir, düzeltildi')
    commit(tr, '2026-03-01T00:00:00Z')

    const s = portStatus({ enRepo: en, trRepo: tr })
    expect(s.paired).toBe(1)
    expect(s.missing.map((i) => [i.tr, i.reason])).toEqual([
      ['site/src/content/yazi/a/s/iki.mdx', 'no English file'],
      ['site/src/content/yazi/a/s/uc.mdx', 'no glossary row'],
    ])
    expect(s.orphans.map((i) => i.en)).toEqual(['site/src/content/article/x/s/old.mdx'])
    expect(s.editedLater.map((i) => i.en)).toEqual(['site/src/content/article/x/s/one.mdx'])

    // an uncommitted English edit counts as newer than any Turkish commit
    write(join(en, 'site/src/content/article/x/s/one.mdx'), 'one, revised')
    expect(portStatus({ enRepo: en, trRepo: tr }).editedLater).toEqual([])
  })

  it('checks page_tr against the Turkish entries and lists terms that are a page only in Turkish', () => {
    const en = join(tmp, 'en-terms')
    const tr = join(tmp, 'tr-terms')
    for (const repo of [en, tr]) {
      mkdirSync(repo, { recursive: true })
      git(repo, 'init', '-q')
    }
    const tsv = (header: string, rows: string[]) => [header, ...rows].join('\n') + '\n'
    write(join(en, 'glossary/site.tsv'), tsv('kind\tslug_tr\tname_tr\tslug_en\tname_en\tnote', []))
    write(join(en, 'glossary/names.tsv'), tsv('kind\tname_tr\trole_tr\tname_en\trole_en\tnote', []))
    write(join(en, 'glossary/terms.tsv'), tsv('slug_tr\tterm_tr\tterm_en\tslug_en\tnote\tpage_tr', [
      'bir\tBir\tOne\tone\t\tyes', // a page in both
      'iki\tİki\tTwo\ttwo\t\tyes', // marked yes, Turkish entry is short
      'uc\tÜç\tThree\tthree\t\t', // a page in Turkish, not marked, short here
      'dort\tDört\tFour\tfour\t\t', // short in both
    ]))
    const entry = (flag: string) => `---\nterim: x\n${flag}---\n\ntext\n`
    write(join(tr, 'site/src/content/sozluk/bir.md'), entry('sayfa: true\n'))
    write(join(tr, 'site/src/content/sozluk/iki.md'), entry(''))
    write(join(tr, 'site/src/content/sozluk/uc.md'), entry('sayfa: true\n'))
    write(join(tr, 'site/src/content/sozluk/dort.md'), entry(''))
    write(join(en, 'site/src/content/glossary/one.md'), entry('page: true\n'))
    write(join(en, 'site/src/content/glossary/two.md'), entry('page: true\n'))
    write(join(en, 'site/src/content/glossary/three.md'), entry(''))
    write(join(en, 'site/src/content/glossary/four.md'), entry(''))
    commit(tr, '2026-01-01T00:00:00Z')
    commit(en, '2026-02-01T00:00:00Z')

    const s = portStatus({ enRepo: en, trRepo: tr })
    expect(s.paired).toBe(4)
    expect(s.termPagesDisagree.map((i) => [i.tr, i.reason])).toEqual([
      ['site/src/content/sozluk/iki.md', 'not a page in Turkish, page_tr is yes'],
      ['site/src/content/sozluk/uc.md', 'a page in Turkish, page_tr is empty'],
    ])
    expect(s.termPagesNotPromoted.map((i) => i.en)).toEqual(['site/src/content/glossary/three.md'])
  })
})
