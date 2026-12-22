import type { OllamaBenchmarkResult, OllamaChatRequest, OllamaStreamEvent } from '../../shared/types'

function cleanUrl(baseUrl?: string): string {
  const u = (baseUrl && baseUrl.trim()) || 'http://127.0.0.1:11434'
  return u.replace(/\/+$/, '')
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

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed) continue
        const chunk = JSON.parse(trimmed) as {
          message?: { content?: string }
          logprobs?: { token?: string; logprob?: number }[]
          done?: boolean
          error?: string
          total_duration?: number
          load_duration?: number
          eval_count?: number
          eval_duration?: number
        }
        if (chunk.error) {
          onEvent({ requestId: req.requestId, type: 'error', error: chunk.error })
          return
        }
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
    }
  } catch (err) {
    const msg = (err as Error).name === 'AbortError' ? 'Chat cancelado por el usuario' : `Ollama no responde en ${url}: ${(err as Error).message}`
    onEvent({ requestId: req.requestId, type: 'error', error: msg })
  }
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
  const url = cleanUrl(baseUrl)
  const res = await fetch(`${url}/api/create`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, stream: true }),
    signal
  })
  if (!res.ok || !res.body) {
    throw new Error(`Ollama /api/create falló (HTTP ${res.status}): ${await res.text().catch(() => '')}`)
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const lines = buf.split('\n')
    buf = lines.pop() ?? ''
    for (const line of lines) {
      const t = line.trim()
      if (!t) continue
      const obj = JSON.parse(t) as { status?: string; error?: string }
      if (obj.error) throw new Error(obj.error)
      if (obj.status) onStatus(obj.status)
    }
  }
}

export async function pushOllamaModel(
  baseUrl: string | undefined,
  model: string,
  onStatus: (status: string) => void,
  signal?: AbortSignal
): Promise<void> {
  const url = cleanUrl(baseUrl)
  const res = await fetch(`${url}/api/push`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, stream: true }),
    signal
  })
  if (!res.ok || !res.body) {
    throw new Error(`Ollama /api/push falló (HTTP ${res.status}): ${await res.text().catch(() => '')}`)
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const lines = buf.split('\n')
    buf = lines.pop() ?? ''
    for (const line of lines) {
      const t = line.trim()
      if (!t) continue
      const obj = JSON.parse(t) as { status?: string; error?: string }
      if (obj.error) throw new Error(obj.error)
      if (obj.status) onStatus(obj.status)
    }
  }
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
