import { spawnSync } from 'child_process'
import fs from 'fs/promises'
import http from 'http'
import net from 'net'
import os from 'os'
import path from 'path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { assertEmptyDir, withEmptyDir } from '../src/main/services/atomic'
import { mergekitCandidates, PYTHON_JOBS, PYTHON_PROBE_SCRIPT } from '../src/main/services/backends'
import {
  buildAxolotlYaml,
  buildModelfile,
  buildOpenUnlearningScript,
  buildTrlTrainScript
} from '../src/main/services/exporters'
import { LocalOpenAiServer } from '../src/main/services/localServer'
import { inspectHuggingFaceFolder } from '../src/main/services/safetensors'
import { ProjectService } from '../src/main/services/projects'
import { parseLoss } from '../src/shared/loss'
import type { ModelInspection, ModelRecord } from '../src/shared/types'

let dir: string
beforeAll(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-feat-'))
})
afterAll(() => fs.rm(dir, { recursive: true, force: true }))

describe('API local', () => {
  const port = 18951
  let received: { options?: Record<string, unknown> } = {}
  const ollama = http.createServer((req, res) => {
    if (req.url === '/api/tags') {
      res.end('{"models":[{"name":"gemma4:e2b"},{"name":"otro:latest"}]}')
      return
    }
    let raw = ''
    req.on('data', (c) => (raw += c))
    req.on('end', () => {
      received = JSON.parse(raw)
      const last = { message: { content: 'hola' }, done: true, done_reason: 'length' }
      res.end(`${JSON.stringify(last)}\n`)
    })
  })
  let srv: LocalOpenAiServer
  const chat = (body: Record<string, unknown>): Promise<Response> =>
    fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'x' }], ...body })
    })

  beforeAll(async () => {
    await new Promise<void>((r) => ollama.listen(0, '127.0.0.1', r))
    const upstream = (ollama.address() as net.AddressInfo).port
    srv = new LocalOpenAiServer({
      getOllamaUrl: () => `http://127.0.0.1:${upstream}`,
      getLibraryModels: () =>
        [
          { name: 'gemma4:e2b', ollamaRef: 'gemma4:e2b', architecture: 'gemma4', importedAt: '' },
          { name: 'suelto.gguf', importedAt: '' }
        ] as ModelRecord[],
      getSystemInfo: async () => ({}) as never
    })
    await srv.start(port)
  })
  afterAll(async () => {
    await srv.stop()
    ollama.close()
  })

  it('no repite un modelo que está en Ollama y también en la biblioteca', async () => {
    const { data } = (await (await fetch(`http://127.0.0.1:${port}/v1/models`)).json()) as { data: { id: string }[] }
    expect(data.map((m) => m.id)).toEqual(['gemma4:e2b', 'otro:latest', 'suelto.gguf'])
  })

  it('reenvía max_tokens y stop, y avisa si la respuesta se cortó', async () => {
    const res = (await (await chat({ max_tokens: 7, stop: 'FIN' })).json()) as { choices: { finish_reason: string }[] }
    expect(received.options).toMatchObject({ num_predict: 7, stop: ['FIN'] })
    expect(res.choices[0].finish_reason).toBe('length')
  })

  it('acepta max_completion_tokens, lista de stop y streaming', async () => {
    const text = await (await chat({ max_completion_tokens: 9, stop: ['a', 'b'], stream: true })).text()
    expect(received.options).toMatchObject({ num_predict: 9, stop: ['a', 'b'] })
    expect(text).toContain('"finish_reason":"length"')
  })

  it('no envía límites que el cliente deja en null', async () => {
    await chat({ max_tokens: null, stop: null })
    expect(received.options).not.toHaveProperty('num_predict')
    expect(received.options).not.toHaveProperty('stop')
  })

  it('responde a una URL inválida en vez de quedarse colgada', async () => {
    const reply = await new Promise<string>((resolve, reject) => {
      const s = net.connect(port, '127.0.0.1', () => s.write('GET // HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n'))
      s.setTimeout(1500, () => s.destroy(new Error('sin respuesta')))
      s.once('data', (d) => resolve(d.toString()))
      s.once('error', reject)
    })
    expect(reply).toMatch(/^HTTP\/1\.1 400/)
  })
})

describe('Fusión', () => {
  it('busca mergekit antes en el Python configurado que en el PATH', () => {
    const list = mergekitCandidates(['/venv/bin'], '')
    expect(list[0]).toBe(path.join('/venv/bin', 'mergekit-yaml'))
    expect(list).toContain('mergekit-yaml')
  })

  it('solo acepta una carpeta de salida vacía o que aún no existe', async () => {
    await expect(assertEmptyDir(path.join(dir, 'nueva'))).resolves.toBeUndefined()
    const model = path.join(dir, 'modelo')
    await fs.mkdir(model)
    await expect(assertEmptyDir(model)).resolves.toBeUndefined()
    await fs.writeFile(path.join(model, 'config.json'), '{}')
    await expect(assertEmptyDir(model)).rejects.toThrow(/no está vacía/)
  })
})

describe('Fusión simultánea', () => {
  it('dos trabajos a la vez no comparten la misma carpeta de salida', async () => {
    const out = path.join(dir, 'compartida')
    const slow = (): Promise<string> => new Promise((r) => setTimeout(() => r('hecho'), 30))
    const res = await Promise.allSettled([withEmptyDir(out, slow), withEmptyDir(out + path.sep, slow)])
    expect(res.map((r) => r.status)).toEqual(['fulfilled', 'rejected'])
    await expect(withEmptyDir(out, slow)).resolves.toBe('hecho') // se libera al terminar
  })
})

describe('generadores', () => {
  it('el Modelfile rechaza la plantilla Jinja de Hugging Face y admite la de Ollama', () => {
    expect(() => buildModelfile({ from: 'x', template: '{% for m in messages %}{{ m }}{% endfor %}' })).toThrow(/Jinja/)
    const ok = buildModelfile({ from: 'x', template: '{{ .Prompt }}', temperature: 0, numCtx: 8192, topP: 0.9 })
    expect(ok).toContain('TEMPLATE """{{ .Prompt }}"""')
    expect(ok).toContain('PARAMETER temperature 0')
    expect(ok).toContain('PARAMETER num_ctx 8192')
  })

  const train = {
    modelPath: '/m', datasetPath: 'd', outputDir: 'o', method: 'lora' as const, lr: 1, batchSize: 1, gradAccum: 1,
    epochs: 1, maxGradNorm: 1, seed: 1, loraR: 8, loraAlpha: 16, maxSeqLength: 4096
  }
  it('la longitud de secuencia llega a TRL y Axolotl', () => {
    expect(buildAxolotlYaml(train)).toContain('sequence_len: 4096')
    const py = buildTrlTrainScript(train)
    expect(py).toContain('MAX_SEQ_LENGTH = 4096')
    expect(py).toMatch(/"max_length" if .* else "max_seq_length"/) // TRL lo renombró en la 0.19
  })

  it('NPO compara con el modelo original y SimNPO no', () => {
    const py = buildOpenUnlearningScript({ modelPath: 'm', forgetPath: 'f', retainPath: 'r', outputDir: 'o', strategy: 'npo' })
    expect(py).toMatch(/if STRATEGY == "npo":[\s\S]*torch\.no_grad\(\)/)
    expect(py).toContain('F.logsigmoid(BETA * (f_nll - ref))')
    expect(py).toContain('F.logsigmoid(BETA * f_loss)')
    // Un texto de un solo token da pérdida NaN y estropearía todos los pesos.
    expect(py).toMatch(/pairs = \[[\s\S]*>= 2/)
    expect(py).toContain('zip(pairs, ref_nll)')
  })
})

describe('Historial', () => {
  it('solo los entrenamientos usan el tipo que dibuja la curva', () => {
    expect(PYTHON_JOBS.train.type).toBe('train.python')
    expect(PYTHON_JOBS.train_qlora.type).toBe('train.python')
    for (const kind of ['bake', 'probe', 'unlearn'] as const) expect(PYTHON_JOBS[kind].type).not.toBe('train.python')
    expect(PYTHON_JOBS.probe.operation).toBeUndefined()
    expect(PYTHON_JOBS.init.operation).toBe('model.init') // escribe un modelo nuevo
  })

  it('NeuralIR sigue disponible tras una revisión posterior al modelo', async () => {
    const svc = new ProjectService()
    await svc.createProject(dir, 'ir', { allowExternalCodeExec: false, allowNetworkDownloads: false, allowPublish: false }, '0')
    expect(await svc.getNeuralIR()).toBeNull()
    const model = { id: 'm', name: 'm', format: 'gguf', primaryPath: 'p', relatedPaths: [] } as unknown as ModelRecord
    await svc.linkModelToProject(model, { tensors: [], issues: [] } as unknown as ModelInspection, '0')
    await svc.createRevision('train.run', 'x', {}, '0')
    await svc.createRevision('export.copy', 'x', {}, '0')
    expect((await svc.getNeuralIR())?.model_id).toBe('m')
  })
})

const python = ['python', 'python3'].find((p) => spawnSync(p, ['--version']).status === 0)
describe.skipIf(!python)('detección de Python', () => {
  it('no carga torch, que tarda varios segundos', async () => {
    const site = path.join(dir, 'site')
    await fs.mkdir(path.join(site, 'torch'), { recursive: true })
    await fs.mkdir(path.join(site, 'torch-9.9.dist-info'))
    await fs.writeFile(path.join(site, 'torch', '__init__.py'), 'raise SystemExit("torch cargado")')
    await fs.writeFile(path.join(site, 'torch', 'version.py'), "cuda: Optional[str] = '12.8'\n")
    await fs.writeFile(path.join(site, 'torch-9.9.dist-info', 'METADATA'), 'Metadata-Version: 2.1\nName: torch\nVersion: 9.9\n')
    const env = { ...process.env, PYTHONPATH: site }
    const res = spawnSync(python!, ['-c', PYTHON_PROBE_SCRIPT], { env, encoding: 'utf-8' })
    const out = JSON.parse(res.stdout)
    expect(out.packages.torch).toBe('9.9')
    expect(out.torchCudaBuild).toBe(true)
    expect(typeof out.cudaAvailable).toBe('boolean')
  })

  it.each([[12020, true], [11080, false]])('con controlador CUDA %i y torch 12.8, CUDA disponible: %s', (driver, expected) => {
    const fake = `
import ctypes
class Driver:
    def cuInit(self, _): return 0
    def cuDeviceGetCount(self, p): p._obj.value = 1; return 0
    def cuDriverGetVersion(self, p): p._obj.value = ${driver}; return 0
ctypes.CDLL = lambda _: Driver()
`
    const env = { ...process.env, PYTHONPATH: path.join(dir, 'site') }
    const res = spawnSync(python!, ['-c', fake + PYTHON_PROBE_SCRIPT], { env, encoding: 'utf-8' })
    expect(JSON.parse(res.stdout).cudaAvailable).toBe(expected)
  })
})

describe('Transformers 5', () => {
  it('la curva lee la pérdida escrita como número o como texto', () => {
    expect(parseLoss("{'loss': 5.63, 'epoch': 1}")).toBe(5.63)
    expect(parseLoss("{'loss': '5.63', 'grad_norm': '2.0'}")).toBe(5.63)
    expect(parseLoss('{"loss": "1.2e-05"}')).toBe(0.000012)
    expect(parseLoss("{'train_loss': '5.6'}")).toBeUndefined()
  })

  it('lee dtype y chat_template.jinja de los modelos guardados con la versión nueva', async () => {
    const folder = path.join(dir, 'hf5')
    await fs.mkdir(folder)
    const header = Buffer.from(JSON.stringify({ w: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }))
    const len = Buffer.alloc(8)
    len.writeBigUInt64LE(BigInt(header.length))
    await fs.writeFile(path.join(folder, 'model.safetensors'), Buffer.concat([len, header, Buffer.alloc(4)]))
    await fs.writeFile(path.join(folder, 'config.json'), JSON.stringify({ model_type: 'llama', dtype: 'bfloat16' }))
    await fs.writeFile(path.join(folder, 'tokenizer_config.json'), JSON.stringify({ chat_template: '' }))
    await fs.writeFile(path.join(folder, 'chat_template.jinja'), '{{ messages }}')
    const insp = await inspectHuggingFaceFolder(folder)
    expect(insp.quantization).toBe('BFLOAT16')
    expect(insp.chatTemplate).toBe('{{ messages }}')
    expect(insp.auxiliaryFiles?.some((f) => f.endsWith('chat_template.jinja'))).toBe(true)
  })
})
