import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, describe, expect, it } from 'vitest'
import { detectModelFormatByMagic, inspectGgufFile } from '../src/main/services/gguf'

function strBuf(s: string): Buffer {
  const b = Buffer.from(s, 'utf-8')
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(b.length), 0)
  return Buffer.concat([len, b])
}

function u32Buf(v: number): Buffer {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(v, 0)
  return b
}

function u64Buf(v: number | bigint): Buffer {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(v), 0)
  return b
}

function buildSyntheticGguf(opts?: { truncateDataBy?: number }): Buffer {
  const parts: Buffer[] = []
  parts.push(Buffer.from('GGUF', 'ascii'))
  parts.push(u32Buf(3)) // version 3
  parts.push(u64Buf(3)) // tensor_count
  parts.push(u64Buf(4)) // kv_count

  // KV 1: general.architecture (string = 8)
  parts.push(strBuf('general.architecture'))
  parts.push(u32Buf(8))
  parts.push(strBuf('llama'))

  // KV 2: llama.block_count (uint32 = 4)
  parts.push(strBuf('llama.block_count'))
  parts.push(u32Buf(4))
  parts.push(u32Buf(2))

  // KV 3: tokenizer.ggml.tokens (array = 9 of string = 8, len = 3)
  parts.push(strBuf('tokenizer.ggml.tokens'))
  parts.push(u32Buf(9))
  parts.push(u32Buf(8))
  parts.push(u64Buf(3))
  parts.push(strBuf('<bos>'), strBuf('hola'), strBuf('mundo'))

  // KV 4: general.alignment (uint32 = 4)
  parts.push(strBuf('general.alignment'))
  parts.push(u32Buf(4))
  parts.push(u32Buf(32))

  // Tensor 1: w1 (2x2 = 4 F32 = 16 bytes), offset 0
  parts.push(strBuf('blk.0.attn_q.weight'))
  parts.push(u32Buf(2))
  parts.push(u64Buf(2), u64Buf(2))
  parts.push(u32Buf(0)) // F32
  parts.push(u64Buf(0))

  // Tensor 2: w2 (4 F32 = 16 bytes), offset 32 (aligned)
  parts.push(strBuf('blk.0.attn_k.weight'))
  parts.push(u32Buf(1))
  parts.push(u64Buf(4))
  parts.push(u32Buf(0)) // F32
  parts.push(u64Buf(32))

  // Tensor 3: q8 (32 Q8_0 = 34 bytes), offset 64
  parts.push(strBuf('blk.0.ffn_down.weight'))
  parts.push(u32Buf(1))
  parts.push(u64Buf(32))
  parts.push(u32Buf(8)) // Q8_0
  parts.push(u64Buf(64))

  const header = Buffer.concat(parts)
  const alignment = 32
  const pad = (alignment - (header.length % alignment)) % alignment
  const data = Buffer.alloc(64 + 34, 0)
  // Populate Tensor 1 with [1, 2, 3, 4]
  data.writeFloatLE(1, 0)
  data.writeFloatLE(2, 4)
  data.writeFloatLE(3, 8)
  data.writeFloatLE(4, 12)
  // Populate Tensor 3 (Q8_0 at offset 64): scale f16 = 1.0 (0x3c00), values = 2
  data.writeUInt16LE(0x3c00, 64)
  for (let i = 0; i < 32; i++) data.writeInt8(2, 66 + i)

  const full = Buffer.concat([header, Buffer.alloc(pad, 0), data])
  if (opts?.truncateDataBy) {
    return full.subarray(0, full.length - opts.truncateDataBy)
  }
  return full
}

describe('GGUF parser & magic detection', () => {
  const tmpFiles: string[] = []

  afterAll(async () => {
    for (const f of tmpFiles) await fs.unlink(f).catch(() => {})
  })

  it('parses synthetic GGUF v3 header, KV, arrays, alignment and tensors cleanly', async () => {
    const file = path.join(os.tmpdir(), `nf-test-${Date.now()}.gguf`)
    tmpFiles.push(file)
    await fs.writeFile(file, buildSyntheticGguf())

    const det = await detectModelFormatByMagic(file)
    expect(det.format).toBe('gguf')

    const insp = await inspectGgufFile(file)
    expect(insp.ggufVersion).toBe(3)
    expect(insp.architecture).toBe('llama')
    expect(insp.blockCount).toBe(2)
    expect(insp.vocabSize).toBe(3)
    expect(insp.tensorCount).toBe(3)
    expect(insp.paramCount).toBe(4 + 4 + 32)
    expect(insp.issues).toHaveLength(0)
    expect(insp.dataStart! % 32).toBe(0)
  })

  it('detects truncated data overflow as an OUT_OF_BOUNDS issue', async () => {
    const file = path.join(os.tmpdir(), `nf-trunc-${Date.now()}.gguf`)
    tmpFiles.push(file)
    await fs.writeFile(file, buildSyntheticGguf({ truncateDataBy: 20 }))

    const insp = await inspectGgufFile(file)
    expect(insp.issues.some((i) => i.code === 'OUT_OF_BOUNDS')).toBe(true)
  })

  it('rejects invalid magic bytes with clear diagnostic error', async () => {
    const file = path.join(os.tmpdir(), `nf-bad-${Date.now()}.gguf`)
    tmpFiles.push(file)
    await fs.writeFile(file, Buffer.from('NOPE_1234567890'))

    await expect(inspectGgufFile(file)).rejects.toThrow(/magic esperado "GGUF"/i)
  })
})
