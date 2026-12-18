import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, describe, expect, it } from 'vitest'
import { detectModelFormatByMagic } from '../src/main/services/gguf'
import { inspectSafetensorsFile } from '../src/main/services/safetensors'

describe('SafeTensors parser', () => {
  const tmpFiles: string[] = []

  afterAll(async () => {
    for (const f of tmpFiles) await fs.unlink(f).catch(() => {})
  })

  it('parses SafeTensors header, metadata, dtypes and offsets', async () => {
    const headerJson = JSON.stringify({
      __metadata__: { format: 'pt' },
      'model.embed_tokens.weight': { dtype: 'F32', shape: [2, 3], data_offsets: [0, 24] },
      'model.norm.weight': { dtype: 'BF16', shape: [4], data_offsets: [24, 32] }
    })
    const headerBuf = Buffer.from(headerJson, 'utf-8')
    const lenBuf = Buffer.alloc(8)
    lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0)
    const dataBuf = Buffer.alloc(32, 0)

    const file = path.join(os.tmpdir(), `nf-st-${Date.now()}.safetensors`)
    tmpFiles.push(file)
    await fs.writeFile(file, Buffer.concat([lenBuf, headerBuf, dataBuf]))

    const det = await detectModelFormatByMagic(file)
    expect(det.format).toBe('safetensors')

    const insp = await inspectSafetensorsFile(file)
    expect(insp.tensorCount).toBe(2)
    expect(insp.paramCount).toBe(10)
    expect(insp.issues).toHaveLength(0)
    expect(insp.tensors[0].absOffset).toBe(8 + headerBuf.length)
  })
})
