// site/src/lib/required.ts
//
// On the Turkish site, `getEntry(...)!` appeared in four page templates. The
// `!` only silences TypeScript; at run time `undefined.data` is read and the
// build crashes with a native abort that points at a compiled chunk file
// (such as dist/.prerender/chunks/index_*.mjs:54). The content tree validation
// (src/lib/treeShape.ts) already closes the root cause; this helper is the
// second line of defence and guarantees that all templates give the same
// message.

/**
 * Requires a collection entry to exist.
 *
 * @param entry      result of getEntry
 * @param collection collection name (`area`, `series`, …)
 * @param id         id of the entry looked up
 */
export function required<T>(entry: T | undefined | null, collection: string, id: string): T {
  if (entry === undefined || entry === null) {
    throw new Error(
      `Collection "${collection}" has no entry "${id}". ` +
        `Add src/content/${collection}/${id}.md. ` +
        'This error is normally caught by the pre-build validation (npm run validate); ' +
        'if it got this far, the validation was skipped.',
    )
  }
  return entry
}
