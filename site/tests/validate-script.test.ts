// site/tests/validate-script.test.ts
//
// scripts/validate.ts is the command-line script that runs validateAll on
// content read straight from disk; `npm run build` never runs astro build if
// this script fails. The unit tests check validateAll's pure logic; this test
// proves the script does its real job — that it really fails with a non-zero
// exit code and names the missing term in the error.
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const SITE_ROOT = fileURLToPath(new URL('..', import.meta.url))
const SCRIPT = fileURLToPath(new URL('../scripts/validate.ts', import.meta.url))
// Run tsx's CLI entry point directly with node instead of npx + shell: it
// avoids shell escaping problems and works reliably on Windows.
const TSX_CLI = fileURLToPath(new URL('../node_modules/tsx/dist/cli.mjs', import.meta.url))

type RunResult = { code: number; output: string }

function runScript(contentRoot: string): RunResult {
  try {
    const output = execFileSync(process.execPath, [TSX_CLI, SCRIPT, contentRoot], {
      cwd: SITE_ROOT,
      encoding: 'utf-8',
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    return { code: 0, output }
  } catch (error) {
    const e = error as { status: number | null; stdout: string; stderr: string }
    return { code: e.status ?? 1, output: `${e.stdout ?? ''}${e.stderr ?? ''}` }
  }
}

describe('scripts/validate.ts', () => {
  it('fails with a non-zero exit code on the broken fixture content', () => {
    const result = runScript('tests/fixtures/broken-content')
    expect(result.code).not.toBe(0)
    expect(result.output).toMatch(/shelf-life/)
  })

  it('succeeds with exit code zero on the real content', () => {
    const result = runScript('src/content')
    expect(result.output).toMatch(/Content validated/)
    expect(result.code).toBe(0)
  })

  // Critical review finding on the Turkish site: a non-existent or empty
  // content root could silently return "0 errors" (so exit 0) and hide that
  // validation never ran. These two tests lock that behaviour.
  it('fails with a non-zero exit code on a root that does not exist', () => {
    const result = runScript('tests/fixtures/no-such-directory')
    expect(result.code).not.toBe(0)
    expect(result.output).toMatch(/no-such-directory/)
    expect(result.output).toMatch(/not found/i)
  })

  it('fails with a non-zero exit code on a root that exists but is empty', () => {
    const result = runScript('tests/fixtures/empty-content')
    expect(result.code).not.toBe(0)
    expect(result.output).toMatch(/empty-content/)
    expect(result.output).toMatch(/0 articles, 0 terms, 0 areas/)
  })

  // Not in the Turkish test: this edition starts without articles, so zero
  // articles alongside real areas, series and terms must pass.
  it('succeeds on content that has areas, series and terms but no articles', () => {
    const result = runScript('tests/fixtures/no-articles')
    expect(result.output).toMatch(/Content validated: 0 articles, 1 terms/)
    expect(result.code).toBe(0)
  })
})

// The tree shape check stands *in front of* the content checks and never
// enters them on a broken tree. The unit tests check the pure function; these
// tests prove that the script really stops the build and that the message
// diagnoses the problem. The point of comparison is what the user saw on the
// Turkish site before the fix: `dist/.prerender/chunks/index_CXHTl5Oh.mjs:54`.
describe('tree shape validation', () => {
  it('fails on a series with no area file and names the missing file', () => {
    const result = runScript('tests/fixtures/orphan-series')
    expect(result.code).not.toBe(0)
    expect(result.output).toContain('src/content/series/pricing/dynamic-pricing.md')
    expect(result.output).toContain('src/content/area/pricing.md')
    expect(result.output).toMatch(/content tree's shape/i)
  })

  it('fails on a .md file in the article collection', () => {
    const result = runScript('tests/fixtures/wrong-extension')
    expect(result.code).not.toBe(0)
    expect(result.output).toContain('draft.md')
    expect(result.output).toMatch(/silently ignored/)
  })

  it("the real content's tree shape is sound", () => {
    const result = runScript('src/content')
    expect(result.output).not.toMatch(/content tree's shape/i)
    expect(result.code).toBe(0)
  })
})
