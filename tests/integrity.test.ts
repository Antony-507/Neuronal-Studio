import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { JobRecord, OllamaManifestRecord } from '../src/shared/types'
import { isSameFile, writeJsonAtomic } from '../src/main/services/atomic'
import { importAndSplitDataset } from '../src/main/services/datasets'
import { buildBakeEditsPythonScript } from '../src/main/services/exporters'
import { JobManager } from '../src/main/services/jobs'
import { ModelLibrary } from '../src/main/services/library'

let dir = ''
beforeAll(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-integrity-'))
})
afterAll(async () => {
  await fs.rm(dir, { recursive: true, force: true })
})

function safetensors(fill: number): Buffer {
  const header = Buffer.from(JSON.stringify({ w: { dtype: 'F32', shape: [2], data_offsets: [0, 8] } }))
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(header.length))
  return Buffer.concat([len, header, Buffer.alloc(8, fill)])
}

describe('biblioteca', () => {
  const manifest = (name: string, blob: string): OllamaManifestRecord => ({
    id: name,
    registry: 'registry.ollama.ai',
    namespace: 'library',
    name,
    tag: 'latest',
    fullName: `${name}:latest`,
    manifestPath: path.join(dir, 'manifests', name),
    totalSize: 100,
    modelBlobPath: blob,
    layers: []
  })

  it('no pisa modelos de Ollama que comparten blob ni el archivo importado a mano', async () => {
    const lib = new ModelLibrary()
    await lib.init(path.join(dir, 'lib-ollama'))
    const blob = path.join(dir, 'blob.safetensors')
    await fs.writeFile(blob, safetensors(0))
    await lib.importOllamaManifest(manifest('base', blob))
    await lib.importOllamaManifest(manifest('derivado', blob))
    await lib.importFile(blob)
    await lib.importOllamaManifest(manifest('base', blob)) // reimportar no duplica
    await lib.importFile(blob)
    expect(lib.list().map((r) => r.name).sort()).toEqual(['base:latest', 'blob', 'derivado:latest'])
  })

  it('no conserva el hash verificado si el contenido cambió con el mismo tamaño', async () => {
    const lib = new ModelLibrary()
    await lib.init(path.join(dir, 'lib-hash'))
    const file = path.join(dir, 'modelo.safetensors')
    await fs.writeFile(file, safetensors(0))
    const first = await lib.importFile(file)
    await lib.updateRecord(first.record.id, { sha256: 'viejo', hashStatus: 'verified' })
    await fs.writeFile(file, safetensors(7))
    const second = await lib.importFile(file)
    expect(second.record.id).toBe(first.record.id)
    expect(second.record.hashStatus).toBe('unverified')
    expect(second.record.sha256).toBeUndefined()
  })

  it('no enseña la inspección antigua si el archivo reimportado ya no es válido', async () => {
    const lib = new ModelLibrary()
    await lib.init(path.join(dir, 'lib-roto'))
    const file = path.join(dir, 'se-rompe.safetensors')
    await fs.writeFile(file, safetensors(0))
    const { record } = await lib.importFile(file)
    expect(await lib.getInspection(record.id)).not.toBeNull()
    await fs.writeFile(file, 'basura que no es un modelo')
    await lib.importFile(file)
    expect(await lib.getInspection(record.id)).toBeNull()
  })

  it('un blob de Ollama ausente deja de estar verificado e inspeccionado', async () => {
    const lib = new ModelLibrary()
    await lib.init(path.join(dir, 'lib-ausente'))
    const blob = path.join(dir, 'blob-ausente')
    await fs.writeFile(blob, safetensors(0))
    const m = manifest('ausente', blob)
    m.layers = [{ mediaType: 'application/vnd.ollama.image.model', digest: 'sha256:abc', size: 100, blobPath: blob, exists: true }]
    const { record } = await lib.importOllamaManifest(m)
    await lib.updateRecord(record.id, { sha256: 'abc', hashStatus: 'verified' })
    expect((await lib.importOllamaManifest(m)).record.hashStatus).toBe('verified')
    await fs.unlink(blob)
    expect((await lib.importOllamaManifest(m)).record.hashStatus).toBe('unverified')
    expect(await lib.getInspection(record.id)).toBeNull()
  })
})

describe('escritura atómica y trabajos', () => {
  it('soporta escrituras simultáneas al mismo archivo, gana la última y no deja temporales', async () => {
    const target = path.join(dir, 'concurrente', 'c.json')
    await Promise.all(Array.from({ length: 100 }, (_, i) => writeJsonAtomic(target, { i, p: 'x'.repeat(50_000) })))
    expect((JSON.parse(await fs.readFile(target, 'utf-8')) as { i: number }).i).toBe(99)
    expect(await fs.readdir(path.dirname(target))).toEqual(['c.json'])
  })

  it('termina y avisa a la interfaz aunque no se pueda guardar el historial', async () => {
    const userData = path.join(dir, 'jobs')
    await fs.mkdir(path.join(userData, 'jobs.json', 'ocupado'), { recursive: true }) // el destino es una carpeta
    const last = new Map<string, JobRecord['status']>()
    const jobs = new JobManager()
    await jobs.init(userData, 1, (j) => last.set(j.id, j.status))
    await jobs.enqueue('t', 'uno', async () => 1)
    await jobs.enqueue('t', 'dos', async () => 2)
    await expect.poll(() => [...last.values()], { timeout: 5000 }).toEqual(['committed', 'committed'])
  })
})

describe('datasets', () => {
  const load = async (name: string, content: string): ReturnType<typeof importAndSplitDataset> => {
    const sourcePath = path.join(dir, name)
    await fs.writeFile(sourcePath, content)
    return importAndSplitDataset({
      sourcePath, projectRoot: dir, license: '', provenance: '', seed: 1, trainRatio: 1, valRatio: 0, testRatio: 0
    })
  }

  it('lee CSV con saltos de línea, comas y comillas dentro de una celda', async () => {
    const r = await load('m.csv', '\uFEFFprompt,completion\r\n"hola","línea 1\nlínea 2, ""cita"""\r\n\r\npantalla 5" ancha,c\r\n')
    expect(r.sampleRows).toEqual(
      expect.arrayContaining([
        { prompt: 'hola', completion: 'línea 1\nlínea 2, "cita"' },
        { prompt: 'pantalla 5" ancha', completion: 'c' }
      ])
    )
    expect(r.totalRows).toBe(2)
  })

  it('admite CSV con fin de línea CR y espacios tras la coma', async () => {
    const r = await load('cr.csv', 'prompt, completion\r1, "uno, dos"\r2,tres\r')
    expect(r.sampleRows).toEqual(
      expect.arrayContaining([{ prompt: '1', completion: 'uno, dos' }, { prompt: '2', completion: 'tres' }])
    )
  })

  it('rechaza un CSV con comillas sin cerrar en vez de tragarse el resto', async () => {
    await expect(load('roto.csv', 'a,b\n"sin cerrar,1\nx,2\n')).rejects.toThrow(/comillas sin cerrar/)
  })

  it('cuenta las líneas JSONL inválidas en lugar de ocultarlas', async () => {
    const r = await load('x.jsonl', '\uFEFF{"text":"a"}\n{mal}\nnull\n[1]\n{"text":"b"}\n')
    expect(r.totalRows).toBe(2)
    expect(r.invalidRows).toBe(3)
  })
})

describe('el original nunca se sobrescribe', () => {
  it('reconoce el mismo archivo escrito de otra forma', async () => {
    const file = path.join(dir, 'Original.gguf')
    await fs.writeFile(file, 'x')
    await fs.link(file, path.join(dir, 'enlace.gguf'))
    expect(await isSameFile(file, path.join(dir, 'sub', '..', 'Original.gguf'))).toBe(true)
    expect(await isSameFile(file, path.join(dir, 'enlace.gguf'))).toBe(true)
    if (process.platform === 'win32') expect(await isSameFile(file, file.toUpperCase())).toBe(true)
    expect(await isSameFile(file, path.join(dir, 'nuevo.gguf'))).toBe(false)
  })

  it('el script de horneado compara archivos, no texto', () => {
    const py = buildBakeEditsPythonScript({
      edits: { schema: 'neuralforge.edits/v1', updatedAt: '', operations: [], snapshots: [] },
      sourcePath: 'a.safetensors',
      outputPath: 'b.safetensors'
    })
    expect(py).toContain('os.path.samefile(SRC, DST)')
  })
})
