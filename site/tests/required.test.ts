// site/tests/required.test.ts
import { describe, expect, it } from 'vitest'
import { required } from '../src/lib/required'

describe('required', () => {
  it('returns an existing entry as it is', () => {
    const entry = { data: { title: 'Transfer' } }
    expect(required(entry, 'area', 'transfer')).toBe(entry)
  })

  it('throws an error naming the collection and the id for an undefined entry', () => {
    expect(() => required(undefined, 'area', 'pricing')).toThrowError(
      /area.*pricing.*src\/content\/area\/pricing\.md/s,
    )
  })

  it('throws for a null entry too', () => {
    expect(() => required(null, 'series', 'transfer/block-transfer')).toThrowError(/block-transfer/)
  })

  it('lets falsy values (0, empty string) through', () => {
    // Only absence is an error; 0 or '' can be a valid value.
    expect(required(0, 'x', 'y')).toBe(0)
    expect(required('', 'x', 'y')).toBe('')
  })
})
