import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, describe, expect, it } from 'vitest'
import { detectModelFormatByMagic } from '../src/main/services/gguf'
import { ModelLibrary } from '../src/main/services/library'
import { inspectHuggingFaceFolder, inspectSafetensorsFile } from '../src/main/services/safetensors'

describe('SafeTensors parser', () => {
  const tmpFiles: string[] = []
  const tmpDirs: string[] = []

  afterAll(async () => {
    for (const f of tmpFiles) await fs.unlink(f).catch(() => {})
    for (const d of tmpDirs) await fs.rm(d, { recursive: true, force: true }).catch(() => {})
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

  it('blocks path traversal shards in model.safetensors.index.json and deduplicates library imports', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-hf-sec-'))
    const userData = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-lib-'))
    tmpDirs.push(dir, userData)

    const headerJson = JSON.stringify({
      'model.norm.weight': { dtype: 'F32', shape: [2], data_offsets: [0, 8] }
    })
    const headerBuf = Buffer.from(headerJson, 'utf-8')
    const lenBuf = Buffer.alloc(8)
    lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0)
    const shardFile = path.join(dir, 'model-00001.safetensors')
    await fs.writeFile(shardFile, Buffer.concat([lenBuf, headerBuf, Buffer.alloc(8, 0)]))

    await fs.writeFile(
      path.join(dir, 'model.safetensors.index.json'),
      JSON.stringify({
        weight_map: {
          'model.norm.weight': 'model-00001.safetensors',
          'evil.weight': '../../outside-secret.safetensors'
        }
      })
    )

    const insp = await inspectHuggingFaceFolder(dir)
    expect(insp.issues.some((i) => i.code === 'PATH_TRAVERSAL_BLOCKED')).toBe(true)
    expect(insp.tensorCount).toBe(1)

    const lib = new ModelLibrary()
    await lib.init(userData)
    const first = await lib.importFile(shardFile)
    const second = await lib.importFile(shardFile)
    expect(second.record.id).toBe(first.record.id)
    expect(lib.list()).toHaveLength(1)
  })
})
