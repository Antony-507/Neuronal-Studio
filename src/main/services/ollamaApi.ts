import type { OllamaBenchmarkResult, OllamaChatRequest, OllamaStreamEvent } from '../../shared/types'

function cleanUrl(baseUrl?: string): string {
  const u = (baseUrl && baseUrl.trim()) || 'http://127.0.0.1:11434'
  return u.replace(/\/+$/, '')
}

interface OllamaTaskEvent {
  status?: string
  error?: string
  digest?: string
  total?: number
  completed?: number
}

async function* readNdjson<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      buf += done ? '\n' : decoder.decode(value, { stream: true })
      const lines = buf.split('\n')
      buf = lines.pop() ?? ''
      for (const line of lines) if (line.trim()) yield JSON.parse(line) as T
      if (done) return
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs = 5000): Promise<Response> {
  const controller = new AbortController()
  const externalSignal = init.signal
  const onAbort = (): void => controller.abort()
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort()
    else externalSignal.addEventListener('abort', onAbort, { once: true })
  }
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    return await fetch(url, { ...init, signal: controller.signal })
  } finally {
    clearTimeout(timer)
    externalSignal?.removeEventListener('abort', onAbort)
  }
}

export async function getOllamaVersion(baseUrl?: string): Promise<{ reachable: boolean; version?: string; error?: string }> {
  const url = cleanUrl(baseUrl)
  try {
    const res = await fetchWithTimeout(`${url}/api/version`, { method: 'GET' }, 3000)
    if (!res.ok) {
      return { reachable: false, error: `Ollama respondió HTTP ${res.status} en ${url}` }
    }
    const data = (await res.json()) as { version?: string }
    return { reachable: true, version: data.version }
  } catch {
    return { reachable: false, error: `Ollama no responde en ${url}` }
  }
}

export async function listOllamaTags(baseUrl?: string): Promise<{
  reachable: boolean
  models: { name: string; model: string; size: number; modified_at: string; details?: Record<string, unknown> }[]
  error?: string
}> {
  const url = cleanUrl(baseUrl)
  try {
    const res = await fetchWithTimeout(`${url}/api/tags`, { method: 'GET' }, 4000)
    if (!res.ok) {
      return { reachable: false, models: [], error: `Ollama respondió HTTP ${res.status} en ${url}` }
    }
    const data = (await res.json()) as {
      models?: { name: string; model: string; size: number; modified_at: string; details?: Record<string, unknown> }[]
    }
    return { reachable: true, models: data.models ?? [] }
  } catch {
    return { reachable: false, models: [], error: `Ollama no responde en ${url}` }
  }
}

export async function showOllamaModel(baseUrl: string | undefined, model: string): Promise<Record<string, unknown>> {
  const url = cleanUrl(baseUrl)
  try {
    const res = await fetchWithTimeout(
      `${url}/api/show`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model })
      },
      6000
    )
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`)
    return (await res.json()) as Record<string, unknown>
  } catch (err) {
    throw new Error(`No se pudo consultar /api/show en ${url}: ${(err as Error).message}`)
  }
}

export async function streamOllamaChat(
  baseUrl: string | undefined,
  req: OllamaChatRequest,
  onEvent: (ev: OllamaStreamEvent) => void,
  signal: AbortSignal
): Promise<void> {
  const url = cleanUrl(baseUrl)
  const startMs = Date.now()
  let firstTokenMs: number | undefined

  try {
    const res = await fetch(`${url}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: req.model,
        messages: req.messages,
        options: req.options,
        ...(req.logprobs ? { logprobs: true } : {}),
        stream: true
      }),
      signal
    })

    if (!res.ok || !res.body) {
      const txt = await res.text().catch(() => '')
      onEvent({
        requestId: req.requestId,
        type: 'error',
        error: `Ollama HTTP ${res.status} en ${url}: ${txt || res.statusText}`
      })
      return
    }

    for await (const chunk of readNdjson<{
      message?: { content?: string; thinking?: string }
      logprobs?: { token?: string; logprob?: number }[]
      done?: boolean
      error?: string
      total_duration?: number
      load_duration?: number
      eval_count?: number
      eval_duration?: number
    }>(res.body)) {
      if (chunk.error) {
        onEvent({ requestId: req.requestId, type: 'error', error: chunk.error })
        return
      }
      if (chunk.message?.thinking) onEvent({ requestId: req.requestId, type: 'thinking', token: chunk.message.thinking })
      const token = chunk.message?.content ?? ''
      const tokenLogprobs = Array.isArray(chunk.logprobs)
        ? chunk.logprobs
            .filter((lp) => typeof lp.token === 'string' && typeof lp.logprob === 'number')
            .map((lp) => ({
              token: lp.token!,
              logprob: Number(lp.logprob!.toFixed(4)),
              prob: Number(Math.exp(lp.logprob!).toFixed(4))
            }))
        : undefined
      if (token) {
        if (firstTokenMs === undefined) firstTokenMs = Date.now() - startMs
        onEvent({ requestId: req.requestId, type: 'token', token, tokenLogprobs })
      }
      if (chunk.done) {
        const evalCount = chunk.eval_count ?? 0
        const evalSec = (chunk.eval_duration ?? 0) / 1e9
        const tps = evalSec > 0 ? evalCount / evalSec : 0
        onEvent({
          requestId: req.requestId,
          type: 'done',
          metrics: {
            ttftMs: firstTokenMs ?? Date.now() - startMs,
            totalDurationMs: Math.round((chunk.total_duration ?? (Date.now() - startMs) * 1e6) / 1e6),
            loadDurationMs: Math.round((chunk.load_duration ?? 0) / 1e6),
            evalCount,
            tokensPerSec: Number(tps.toFixed(2))
          }
        })
        return
      }
    }
    // Sin `done` la interfaz seguiría esperando y no dejaría enviar nada más.
    onEvent({ requestId: req.requestId, type: 'error', error: 'Ollama cortó la respuesta antes de terminar' })
  } catch (err) {
    const msg = (err as Error).name === 'AbortError' ? 'Chat cancelado por el usuario' : `Ollama no responde en ${url}: ${(err as Error).message}`
    onEvent({ requestId: req.requestId, type: 'error', error: msg })
  }
}

/** Lanza una operación larga de Ollama y sigue sus avisos. Todas acaban con `success`; sin él, se cortó. */
async function runOllamaTask(
  baseUrl: string | undefined,
  endpoint: '/api/create' | '/api/push' | '/api/pull',
  payload: Record<string, unknown>,
  onEvent: (ev: OllamaTaskEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${cleanUrl(baseUrl)}${endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, stream: true }),
    signal
  })
  if (!res.ok || !res.body) {
    throw new Error(`Ollama ${endpoint} falló (HTTP ${res.status}): ${await res.text().catch(() => '')}`)
  }
  let last = ''
  for await (const ev of readNdjson<OllamaTaskEvent>(res.body)) {
    if (ev.error) throw new Error(ev.error)
    if (ev.status) last = ev.status
    onEvent(ev)
  }
  if (last !== 'success') throw new Error(`Ollama cortó la conexión antes de terminar (${endpoint})`)
}

export async function createOllamaModel(
  baseUrl: string | undefined,
  payload: {
    model: string
    from: string
    system?: string
    template?: string
    parameters?: Record<string, unknown>
    license?: string
  },
  onStatus: (status: string) => void,
  signal?: AbortSignal
): Promise<void> {
  await runOllamaTask(baseUrl, '/api/create', payload, (ev) => ev.status && onStatus(ev.status), signal)
}

export async function pushOllamaModel(
  baseUrl: string | undefined,
  model: string,
  onStatus: (status: string) => void,
  signal?: AbortSignal
): Promise<void> {
  await runOllamaTask(baseUrl, '/api/push', { model }, (ev) => ev.status && onStatus(ev.status), signal)
}

export async function pullOllamaModel(
  baseUrl: string | undefined,
  model: string,
  onStatus: (status: string) => void,
  onProgress: (percent: number, doneBytes: number, totalBytes: number) => void,
  signal?: AbortSignal
): Promise<void> {
  const layers = new Map<string, { total: number; done: number }>()
  let lastStatus = ''
  let lastPercent = -1
  await runOllamaTask(
    baseUrl,
    '/api/pull',
    { model },
    (ev) => {
      if (ev.status && ev.status !== lastStatus) onStatus((lastStatus = ev.status))
      if (!ev.digest || !ev.total) return
      layers.set(ev.digest, { total: ev.total, done: ev.completed ?? 0 })
      let total = 0
      let done = 0
      for (const l of layers.values()) {
        total += l.total
        done += l.done
      }
      const percent = Math.floor((done / total) * 100)
      if (percent !== lastPercent) onProgress((lastPercent = percent), done, total)
    },
    signal
  )
}

/** Ollama añade `:latest` cuando el nombre no lleva etiqueta. */
export function findPulledManifest<T extends { fullName: string }>(manifests: T[], model: string): T | undefined {
  const wanted = model.split('/').pop()!.includes(':') ? model : `${model}:latest`
  return manifests.find((m) => m.fullName.toLowerCase() === wanted.toLowerCase())
}

/** Mide la velocidad real generando ~128 tokens y lee cuánta memoria ocupa el modelo cargado. */
export async function benchmarkOllamaModel(
  baseUrl: string | undefined,
  model: string,
  numCtx: number
): Promise<OllamaBenchmarkResult> {
  const url = cleanUrl(baseUrl)
  const res = await fetch(`${url}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      stream: false,
      messages: [{ role: 'user', content: 'Explica en un párrafo qué es una red neuronal.' }],
      options: { num_ctx: numCtx, num_predict: 128, temperature: 0, seed: 42 }
    })
  })
  if (!res.ok) throw new Error(`Ollama HTTP ${res.status}: ${await res.text().catch(() => res.statusText)}`)
  const r = (await res.json()) as {
    eval_count?: number
    eval_duration?: number
    prompt_eval_count?: number
    prompt_eval_duration?: number
    load_duration?: number
  }
  const rate = (n?: number, ns?: number): number => (n && ns ? Number((n / (ns / 1e9)).toFixed(2)) : 0)

  const ps = (await (await fetch(`${url}/api/ps`)).json().catch(() => ({}))) as {
    models?: { name?: string; model?: string; size?: number; size_vram?: number }[]
  }
  const loaded = ps.models?.find((m) => m.name === model || m.model === model)
  return {
    model,
    numCtx,
    tokensPerSec: rate(r.eval_count, r.eval_duration),
    promptTokensPerSec: rate(r.prompt_eval_count, r.prompt_eval_duration),
    loadMs: Math.round((r.load_duration ?? 0) / 1e6),
    evalCount: r.eval_count ?? 0,
    loadedBytes: loaded?.size,
    vramBytes: loaded?.size_vram,
    gpuPercent: loaded?.size ? Math.round(((loaded.size_vram ?? 0) / loaded.size) * 100) : undefined
  }
}
