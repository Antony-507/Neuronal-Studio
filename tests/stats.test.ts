import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, describe, expect, it } from 'vitest'
import { inspectGgufFile } from '../src/main/services/gguf'
import {
  analyzeTensorStats,
  bfloat16ToFloat32,
  computeStatsFromArray,
  float16ToFloat32
} from '../src/main/services/tensorStats'

describe('Tensor statistics & dequantization', () => {
  const tmpFiles: string[] = []

  afterAll(async () => {
    for (const f of tmpFiles) await fs.unlink(f).catch(() => {})
  })

  it('computes exact min, max, mean, std on F32 arrays', () => {
    const stats = computeStatsFromArray('w', 'F32', 4, [1, 2, 3, 4], false)
    expect(stats.min).toBe(1)
    expect(stats.max).toBe(4)
    expect(stats.mean).toBeCloseTo(2.5, 6)
    expect(stats.std).toBeCloseTo(Math.sqrt(1.25), 6)
    expect(stats.nonFinite).toBe(0)
  })

  it('decodes F16 and BF16 accurately', () => {
    expect(float16ToFloat32(0x3c00)).toBeCloseTo(1.0, 5)
    expect(float16ToFloat32(0xc000)).toBeCloseTo(-2.0, 5)
    expect(bfloat16ToFloat32(0x3f80)).toBeCloseTo(1.0, 5)
    expect(bfloat16ToFloat32(0x4000)).toBeCloseTo(2.0, 5)
  })

  it('reads and dequantizes Q8_0 tensor from GGUF by offset', async () => {
    // Build minimal GGUF with 1 Q8_0 tensor of 32 elements: scale 0.5 (0x3800), q = 4 -> values = 2.0
    const strB = (s: string): Buffer => {
      const b = Buffer.from(s, 'utf-8')
      const l = Buffer.alloc(8)
      l.writeBigUInt64LE(BigInt(b.length), 0)
      return Buffer.concat([l, b])
    }
    const u32 = (v: number): Buffer => {
      const b = Buffer.alloc(4)
      b.writeUInt32LE(v, 0)
      return b
    }
    const u64 = (v: number): Buffer => {
      const b = Buffer.alloc(8)
      b.writeBigUInt64LE(BigInt(v), 0)
      return b
    }
    const header = Buffer.concat([
      Buffer.from('GGUF', 'ascii'),
      u32(3),
      u64(1),
      u64(0),
      strB('q8.tensor'),
      u32(1),
      u64(32),
      u32(8), // Q8_0
      u64(0)
    ])
    const pad = (32 - (header.length % 32)) % 32
    const data = Buffer.alloc(34, 0)
    data.writeUInt16LE(0x3800, 0) // 0.5 in F16
    for (let i = 0; i < 32; i++) data.writeInt8(4, 2 + i) // 0.5 * 4 = 2.0

    const file = path.join(os.tmpdir(), `nf-q8-${Date.now()}.gguf`)
    tmpFiles.push(file)
    await fs.writeFile(file, Buffer.concat([header, Buffer.alloc(pad), data]))

    const insp = await inspectGgufFile(file)
    const stats = await analyzeTensorStats(file, insp.tensors[0])
    expect(stats.supported).toBe(true)
    expect(stats.mean).toBeCloseTo(2.0, 5)
    expect(stats.min).toBeCloseTo(2.0, 5)
    expect(stats.max).toBeCloseTo(2.0, 5)
  })

  it('analyzes large unsampled tensors (>250k elements) without V8 call stack overflow', async () => {
    const n = 300_000
    const data = Buffer.alloc(n * 4)
    for (let i = 0; i < n; i++) data.writeFloatLE(1.5, i * 4)
    const file = path.join(os.tmpdir(), `nf-large-f32-${Date.now()}.bin`)
    tmpFiles.push(file)
    await fs.writeFile(file, data)

    const stats = await analyzeTensorStats(file, {
      name: 'large.weight',
      dims: [300, 1000],
      dtype: 'F32',
      blockSize: 1,
      typeSize: 4,
      nElements: n,
      byteSize: n * 4,
      offset: 0,
      absOffset: 0
    })
    expect(stats.supported).toBe(true)
    expect(stats.sampled).toBe(false)
    expect(stats.sampleCount).toBe(n)
    expect(stats.mean).toBeCloseTo(1.5, 5)
  })
})
