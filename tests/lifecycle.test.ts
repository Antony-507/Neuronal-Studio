import crypto from 'crypto'
import fsSync from 'fs'
import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ModelRecord, OllamaStreamEvent } from '../src/shared/types'
import { copyModelFiles, planModelCopy, safeFileName } from '../src/main/services/exporters'
import { JobManager } from '../src/main/services/jobs'
import { ModelLibrary } from '../src/main/services/library'
import { scanOllamaStore } from '../src/main/services/ollamaStore'
import { findPulledManifest, pullOllamaModel, streamOllamaChat } from '../src/main/services/ollamaApi'

let dir: string
beforeEach(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-life-'))
})
afterEach(async () => {
  vi.unstubAllGlobals()
  await fs.rm(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
})

const ndjson = (...lines: unknown[]): Response => new Response(lines.map((l) => JSON.stringify(l)).join('\n') + '\n')
const until = async (ok: () => boolean): Promise<void> => {
  for (let i = 0; i < 200 && !ok(); i++) await new Promise((r) => setTimeout(r, 5))
  expect(ok()).toBe(true)
}

describe('cierre de la app con trabajos en marcha', () => {
  it('avisa de cuántos hay y los aborta todos, también los que esperan en cola', async () => {
    const jobs = new JobManager()
    await jobs.init(dir, 1, () => {})
    let aborted = false
    let secondRan = false
    await jobs.enqueue('train', 'uno', (ctx) => new Promise((_r, reject) => {
      ctx.signal.addEventListener('abort', () => { aborted = true; reject(new Error('fin')) })
    }))
    await jobs.enqueue('train', 'dos', async () => { secondRan = true })
    expect(jobs.activeTitles()).toEqual(['uno', 'dos'])

    jobs.cancelAll()
    expect(aborted).toBe(true) // en el acto: la app no espera a nadie al salir
    await until(() => jobs.activeTitles().length === 0)
    expect(secondRan).toBe(false)
    expect(jobs.list().map((j) => j.status)).toEqual(['cancelled', 'cancelled'])
  })
})

describe('chat con Ollama', () => {
  it('una respuesta normal llega completa aunque los trozos corten líneas y tildes', async () => {
    const bytes = new TextEncoder().encode(
      '{"message":{"content":"Canción"},"logprobs":[{"token":"Canción","logprob":0}]}\n' +
        '{"message":{"content":"."},"done":true,"eval_count":10,"eval_duration":2000000000,"total_duration":3000000000}'
    )
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        for (let i = 0; i < bytes.length; i += 3) c.enqueue(bytes.slice(i, i + 3))
        c.close()
      }
    })
    vi.stubGlobal('fetch', async () => new Response(body))
    const events: OllamaStreamEvent[] = []
    await streamOllamaChat(undefined, { requestId: 'r', model: 'm', messages: [] }, (e) => events.push(e), new AbortController().signal)
    expect(events.map((e) => e.type)).toEqual(['token', 'token', 'done'])
    expect(events.map((e) => e.token ?? '').join('')).toBe('Canción.')
    expect(events[0].tokenLogprobs).toEqual([{ token: 'Canción', logprob: 0, prob: 1 }])
    expect(events[2].metrics).toMatchObject({ evalCount: 10, tokensPerSec: 5, totalDurationMs: 3000 })
  })

  it('entrega aparte el razonamiento de los modelos que piensan, sin mezclarlo con la respuesta', async () => {
    vi.stubGlobal('fetch', async () =>
      ndjson({ message: { content: '', thinking: 'A ver' } }, { message: { content: 'Hola' } }, { message: { content: '' }, done: true })
    )
    const events: OllamaStreamEvent[] = []
    await streamOllamaChat(undefined, { requestId: 'r', model: 'm', messages: [] }, (e) => events.push(e), new AbortController().signal)
    expect(events.map((e) => [e.type, e.token])).toEqual([['thinking', 'A ver'], ['token', 'Hola'], ['done', undefined]])
  })

  it('si la conexión se corta sin terminar, avisa en vez de dejar el chat bloqueado', async () => {
    vi.stubGlobal('fetch', async () => ndjson({ message: { content: 'Hola' } }))
    const events: OllamaStreamEvent[] = []
    await streamOllamaChat(undefined, { requestId: 'r', model: 'm', messages: [] }, (e) => events.push(e), new AbortController().signal)
    expect(events.map((e) => e.type)).toEqual(['token', 'error'])
    expect(events[1].error).toMatch(/cort/i)
  })
})

describe('descarga desde Ollama', () => {
  it('informa del progreso sumando las capas y sin repetir el mismo estado en el log', async () => {
    let sent: { model?: string } = {}
    vi.stubGlobal('fetch', async (url: string, init: { body: string }) => {
      expect(url).toBe('http://127.0.0.1:11434/api/pull')
      sent = JSON.parse(init.body)
      return ndjson(
        { status: 'pulling manifest' },
        { status: 'pulling aaa', digest: 'a', total: 300, completed: 150 },
        { status: 'pulling aaa', digest: 'a', total: 300, completed: 300 },
        { status: 'pulling bbb', digest: 'b', total: 100, completed: 50 },
        { status: 'success' }
      )
    })
    const log: string[] = []
    const progress: number[] = []
    await pullOllamaModel(undefined, 'qwen3:0.6b', (s) => log.push(s), (p) => progress.push(p))
    expect(sent.model).toBe('qwen3:0.6b')
    expect(log).toEqual(['pulling manifest', 'pulling aaa', 'pulling bbb', 'success'])
    expect(progress).toEqual([50, 100, 87])
  })

  it('falla si Ollama informa de un error o corta antes de terminar', async () => {
    vi.stubGlobal('fetch', async () => ndjson({ error: 'pull model manifest: file does not exist' }))
    await expect(pullOllamaModel(undefined, 'x', () => {}, () => {})).rejects.toThrow(/does not exist/)
    vi.stubGlobal('fetch', async () => ndjson({ status: 'pulling manifest' }))
    await expect(pullOllamaModel(undefined, 'x', () => {}, () => {})).rejects.toThrow(/cort/i)
  })

  it('encuentra el manifiesto descargado aunque se omita la etiqueta', () => {
    const list = [{ fullName: 'gemma4:e2b' }, { fullName: 'gemma4:latest' }, { fullName: 'ana/mio:v1' }]
    expect(findPulledManifest(list, 'gemma4')?.fullName).toBe('gemma4:latest')
    expect(findPulledManifest(list, 'gemma4:e2b')?.fullName).toBe('gemma4:e2b')
    expect(findPulledManifest(list, 'ana/mio:v1')?.fullName).toBe('ana/mio:v1')
    expect(findPulledManifest(list, 'otro')).toBeUndefined()
  })
})

describe('almacén de Ollama', () => {
  it('conserva el registro cuando no es el de Ollama: sin él, Ollama no reconoce el nombre', async () => {
    for (const rel of ['registry.ollama.ai/library/gemma4/e2b', 'registry.ollama.ai/ana/mio/v1', 'hf.co/ana/mio-GGUF/Q4_K_M']) {
      const f = path.join(dir, 'manifests', rel)
      await fs.mkdir(path.dirname(f), { recursive: true })
      await fs.writeFile(f, '{"layers":[]}')
    }
    const { manifests } = await scanOllamaStore(dir)
    expect(manifests.map((m) => m.fullName).sort()).toEqual(['ana/mio:v1', 'gemma4:e2b', 'hf.co/ana/mio-GGUF:Q4_K_M'])
    expect(findPulledManifest(manifests, 'hf.co/ana/mio-GGUF:Q4_K_M')).toBeDefined()
  })

  const put = async (rel: string, body: unknown): Promise<void> => {
    await fs.mkdir(path.dirname(path.join(dir, rel)), { recursive: true })
    await fs.writeFile(path.join(dir, rel), JSON.stringify(body))
  }
  const weights = { mediaType: 'application/vnd.ollama.image.model', digest: 'sha256:aa', size: 5 }

  it('lee también manifests-v2, donde Ollama 0.40 guarda lo nuevo, sin repetir modelos', async () => {
    await put('manifests/registry.ollama.ai/library/gemma4/e2b', { layers: [] })
    await put('manifests-v2/ollama.com/library/gemma4/e2b', { layers: [weights] })
    await put('manifests-v2/ollama.com/library/Gem2/latest', { layers: [weights] })
    const { manifests } = await scanOllamaStore(dir)
    expect(manifests.map((m) => m.fullName).sort()).toEqual(['Gem2:latest', 'gemma4:e2b'])
    expect(manifests.find((m) => m.name === 'gemma4')?.totalSize).toBe(5)
    expect(findPulledManifest(manifests, 'gem2')?.registry).toBe('registry.ollama.ai')
  })

  it('encuentra el almacén aunque solo exista manifests-v2', async () => {
    await put('manifests-v2/ollama.com/library/Gem2/latest', { layers: [weights] })
    expect((await scanOllamaStore(dir)).manifests).toHaveLength(1)
  })

  it('si la etiqueta agrupa variantes, usa la que tiene pesos GGUF', async () => {
    const mlx = { layers: [{ mediaType: 'application/vnd.ollama.image.tensor', digest: 'sha256:bb', size: 9 }] }
    await put('blobs/sha256-cc', { layers: [weights] })
    await put('manifests-v2/ollama.com/library/doble/latest', { manifests: [mlx, { digest: 'sha256:sin-descargar' }, { digest: 'sha256:cc' }] })
    expect((await scanOllamaStore(dir)).manifests[0].modelBlobPath).toBe(path.join(dir, 'blobs', 'sha256-aa'))
  })

  it('volver a vincular tras mudarse el manifiesto actualiza el registro, no lo duplica', async () => {
    const lib = new ModelLibrary()
    await lib.init(path.join(dir, 'lib'))
    await put('manifests/registry.ollama.ai/library/gemma4/e2b', { layers: [weights] })
    const first = await lib.importOllamaManifest((await scanOllamaStore(dir)).manifests[0])
    await fs.rm(path.join(dir, 'manifests'), { recursive: true })
    await put('manifests-v2/ollama.com/library/gemma4/e2b', { layers: [weights] })
    const second = await lib.importOllamaManifest((await scanOllamaStore(dir)).manifests[0])
    expect(second.record.id).toBe(first.record.id)
    expect(lib.list()).toHaveLength(1)
  })
})

describe('biblioteca con archivos borrados o movidos', () => {
  it('marca como ausente el modelo que ya no está en disco y lo recupera si vuelve', async () => {
    const file = path.join(dir, 'a.gguf')
    await fs.writeFile(file, 'x')
    await fs.writeFile(path.join(dir, 'library.json'), JSON.stringify([{ id: 'a', primaryPath: file } as ModelRecord]))
    const lib = new ModelLibrary()
    await lib.init(dir)
    expect((await lib.listWithPresence())[0].missing).toBe(false)
    await fs.rm(file)
    expect((await lib.listWithPresence())[0].missing).toBe(true)
    await fs.writeFile(file, 'x')
    expect((await lib.listWithPresence())[0].missing).toBe(false)
  })
})

describe('copia verificada', () => {
  const sha = (t: string): string => crypto.createHash('sha256').update(t).digest('hex')
  /** Modelo de Ollama con visión y borrador, como gemma4. */
  const ollamaModel = async (parts: Record<string, string>): Promise<ModelRecord> => {
    const layers = []
    for (const [type, text] of Object.entries(parts)) {
      await fs.writeFile(path.join(dir, `sha256-${sha(text)}`), text)
      layers.push({ mediaType: `application/vnd.ollama.image.${type}`, digest: `sha256:${sha(text)}`, size: text.length })
    }
    const manifest = path.join(dir, 'manifest')
    await fs.writeFile(manifest, JSON.stringify({ layers }))
    const blobs = layers.map((l) => path.join(dir, l.digest.replace(':', '-')))
    return { source: 'ollama-manifest', primaryPath: blobs[0], relatedPaths: [manifest, ...blobs] } as ModelRecord
  }

  it('incluye visión y borrador del modelo de Ollama, no solo el archivo principal', async () => {
    const rec = await ollamaModel({ model: 'pesos', projector: 'vision', draft: 'borrador', params: '{}' })
    const plan = await planModelCopy(rec, path.join(dir, 'out', 'Gem2.gguf'))
    expect(plan.map((f) => path.basename(f.dest))).toEqual(['Gem2.gguf', 'Gem2-mmproj.gguf', 'Gem2-draft.gguf'])
    const progress: number[] = []
    const res = await copyModelFiles(plan, { onProgress: (p) => progress.push(p) })
    expect(res.bytes).toBe('pesosvisionborrador'.length)
    expect(await fs.readFile(path.join(dir, 'out', 'Gem2-mmproj.gguf'), 'utf-8')).toBe('vision')
    expect((await fs.readdir(path.join(dir, 'out'))).sort()).toEqual(['Gem2-draft.gguf', 'Gem2-mmproj.gguf', 'Gem2.gguf'])
    expect(progress).toEqual([...progress].sort((a, b) => a - b))
    expect(progress.at(-1)).toBe(100)
  })

  it('sin manifiesto no hace una copia incompleta en silencio', async () => {
    const rec = await ollamaModel({ model: 'pesos', projector: 'vision' })
    await fs.rm(rec.relatedPaths[0])
    await expect(planModelCopy(rec, path.join(dir, 'Gem2.gguf'))).rejects.toThrow(/vincular/i)
  })

  it('un archivo suelto se copia solo', async () => {
    const rec = { source: 'local-file', primaryPath: path.join(dir, 'a.gguf'), relatedPaths: [] } as unknown as ModelRecord
    expect(await planModelCopy(rec, path.join(dir, 'b.gguf'))).toEqual([{ src: rec.primaryPath, dest: path.join(dir, 'b.gguf') }])
  })

  it('no pisa un archivo acompañante que ya existía', async () => {
    const rec = await ollamaModel({ model: 'pesos', projector: 'vision' })
    await fs.writeFile(path.join(dir, 'Gem2-mmproj.gguf'), 'ajeno')
    await expect(planModelCopy(rec, path.join(dir, 'Gem2.gguf'))).rejects.toThrow(/Ya existe/)
  })

  it('si una pieza está dañada, falla y no deja una copia a medias', async () => {
    const rec = await ollamaModel({ model: 'pesos', projector: 'vision' })
    await fs.writeFile(rec.relatedPaths[2], 'visiom')
    const plan = await planModelCopy(rec, path.join(dir, 'out', 'Gem2.gguf'))
    await expect(copyModelFiles(plan)).rejects.toThrow(/dañado/)
    expect(await fs.readdir(path.join(dir, 'out'))).toEqual([])
  })

  it('no pisa el archivo original ni un destino principal existente ni los borra si la copia falla', async () => {
    const localSrc = path.join(dir, 'orig.gguf')
    await fs.writeFile(localSrc, 'original')
    const localRec = { source: 'local-file', primaryPath: localSrc, relatedPaths: [] } as unknown as ModelRecord
    await expect(planModelCopy(localRec, localSrc)).rejects.toThrow(/original/i)

    const existing = path.join(dir, 'existente.gguf')
    await fs.writeFile(existing, 'valioso')
    await expect(planModelCopy(localRec, existing)).rejects.toThrow(/Ya existe/)
    await expect(copyModelFiles([{ src: localSrc, dest: existing }])).rejects.toThrow(/Ya existe/)
    expect(await fs.readFile(existing, 'utf-8')).toBe('valioso')

    // Si aparece un archivo en el destino mientras dura la copia, tampoco lo pisa ni deja temporales.
    const rec = await ollamaModel({ model: 'pesos', projector: 'vision' })
    const outDir = path.join(dir, 'carrera')
    const mainDest = path.join(outDir, 'Gem2.gguf')
    const plan = await planModelCopy(rec, mainDest)
    let createdMidCopy = false
    await expect(
      copyModelFiles(plan, {
        onProgress: () => {
          if (createdMidCopy) return
          createdMidCopy = true
          fsSync.mkdirSync(outDir, { recursive: true })
          fsSync.writeFileSync(mainDest, 'creado-en-medio')
        }
      })
    ).rejects.toThrow(/Ya existe/)
    expect(await fs.readFile(mainDest, 'utf-8')).toBe('creado-en-medio')
    expect(await fs.readdir(outDir)).toEqual(['Gem2.gguf'])
  })

  it('dos copias simultáneas al mismo destino no se pisan entre sí', async () => {
    const src = path.join(dir, 'm.gguf')
    await fs.writeFile(src, 'x'.repeat(64 * 1024))
    const dest = path.join(dir, 'compartido.gguf')
    const res = await Promise.allSettled([
      copyModelFiles([{ src, dest }]),
      copyModelFiles([{ src, dest }])
    ])
    expect(res.map((r) => r.status)).toEqual(['fulfilled', 'rejected'])
    expect(await fs.readFile(dest, 'utf-8')).toBe('x'.repeat(64 * 1024))
  })

  it('propone un nombre que Windows acepta', () => {
    expect(safeFileName('gemma4:e2b-export.gguf')).toBe('gemma4-e2b-export.gguf')
    expect(safeFileName('hf.co/ana/mio:Q4.gguf')).toBe('hf.co-ana-mio-Q4.gguf')
  })
})
