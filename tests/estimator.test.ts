import { describe, expect, it } from 'vitest'
import { deterministicSplit } from '../src/main/services/datasets'
import { estimateModelResources } from '../src/main/services/estimator'

describe('Memory estimator & deterministic dataset split', () => {
  it('matches theoretical weights formulas for 4B BF16, 4B 4-bit, and 31B BF16', () => {
    const e4bBf16 = estimateModelResources({ paramCount: 4_000_000_000, dtype: 'BF16' })
    expect(e4bBf16.weightsBytes).toBe(8_000_000_000)
    expect(e4bBf16.isTheoretical).toBe(true)

    const e4b4bit = estimateModelResources({ paramCount: 4_000_000_000, bitsPerWeight: 4 })
    expect(e4b4bit.weightsBytes).toBe(2_000_000_000)

    const e31bBf16 = estimateModelResources({ paramCount: 31_000_000_000, dtype: 'BF16' })
    expect(e31bBf16.weightsBytes).toBe(62_000_000_000)
  })

  it('produces identical dataset splits with the same seed', () => {
    const items = Array.from({ length: 100 }, (_, i) => i)
    const s1 = deterministicSplit(items, 12345, { train: 80, val: 10, test: 10 })
    const s2 = deterministicSplit(items, 12345, { train: 80, val: 10, test: 10 })
    const s3 = deterministicSplit(items, 99999, { train: 80, val: 10, test: 10 })

    expect(s1).toEqual(s2)
    expect(s1.train).not.toEqual(s3.train)
    expect(s1.train.length + s1.val.length + s1.test.length).toBe(100)
  })
})
