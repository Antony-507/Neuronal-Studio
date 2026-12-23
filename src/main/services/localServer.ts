import http from 'http'
import type { LocalServerStatus, ModelRecord, SystemInfo } from '../../shared/types'
import { listOllamaTags } from './ollamaApi'

export interface LocalServerDeps {
  getOllamaUrl: () => string
  getLibraryModels: () => ModelRecord[]
  getSystemInfo: () => Promise<SystemInfo>
}

export class LocalOpenAiServer {
  private server: http.Server | null = null
  private port = 1337
  private startedAt: string | undefined
  private requestCount = 0
  private activeSteerSystemPrompt = ''
  private authToken: string | undefined

  constructor(private deps: LocalServerDeps) {}

  getStatus(): LocalServerStatus {
    return {
      running: Boolean(this.server),
      host: '127.0.0.1',
      port: this.port,
      startedAt: this.startedAt,
      requestCount: this.requestCount,
      activeSteerSystemPrompt: this.activeSteerSystemPrompt || undefined
    }
  }

  setSteerPrompt(prompt: string): LocalServerStatus {
    this.activeSteerSystemPrompt = prompt.trim()
    return this.getStatus()
  }

  async start(port = 1337, authToken?: string): Promise<LocalServerStatus> {
    const nextToken = authToken?.trim() || undefined
    if (this.server) {
      if (this.port === port) {
        this.authToken = nextToken
        return this.getStatus()
      }
      await this.stop()
    }
    this.authToken = nextToken

    const safePort = Math.max(1024, Math.min(65535, Math.floor(port)))
    const srv = http.createServer((req, res) => {
      void this.handleRequest(req, res)
    })

    await new Promise<void>((resolve, reject) => {
      srv.once('error', reject)
      srv.listen(safePort, '127.0.0.1', () => {
        srv.removeListener('error', reject)
        resolve()
      })
    })

    this.server = srv
    this.port = safePort
    this.startedAt = new Date().toISOString()
    return this.getStatus()
  }

  async stop(): Promise<LocalServerStatus> {
    if (!this.server) return this.getStatus()
    const srv = this.server
    this.server = null
    this.startedAt = undefined
    await new Promise<void>((resolve) => {
      srv.close(() => resolve())
      srv.closeAllConnections?.()
    })
    return this.getStatus()
  }

  private sendJson(res: http.ServerResponse, status: number, body: unknown): void {
    const payload = JSON.stringify(body)
    res.writeHead(status, {
      'Content-Type': 'application/json; charset=utf-8',
      'Access-Control-Allow-Origin': 'http://127.0.0.1',
      'Cache-Control': 'no-store'
    })
    res.end(payload)
  }

  private async readBody(req: http.IncomingMessage, maxBytes = 2 * 1024 * 1024): Promise<string> {
    const chunks: Buffer[] = []
    let total = 0
    for await (const ch of req) {
      const b = Buffer.isBuffer(ch) ? ch : Buffer.from(ch)
      total += b.length
      if (total > maxBytes) throw new Error('Payload supera límite local de 2 MB')
      chunks.push(b)
    }
    return Buffer.concat(chunks).toString('utf-8')
  }

  private async handleRequest(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    this.requestCount++
    let pathname: string
    try {
      pathname = new URL(req.url || '/', `http://127.0.0.1:${this.port}`).pathname
    } catch {
      this.sendJson(res, 400, { error: { message: 'URL no válida.' } })
      return
    }

    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'Access-Control-Allow-Origin': 'http://127.0.0.1',
        'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Authorization'
      })
      res.end()
      return
    }

    if (this.authToken && pathname !== '/health') {
      const authHeader = req.headers.authorization || ''
      if (authHeader !== `Bearer ${this.authToken}`) {
        this.sendJson(res, 401, { error: { message: 'Token Bearer inválido o ausente.' } })
        return
      }
    }

    try {
      if (req.method === 'GET' && (pathname === '/health' || pathname === '/api/v1/system')) {
        const sys = await this.deps.getSystemInfo()
        const models = this.deps.getLibraryModels()
        this.sendJson(res, 200, {
          status: 'ok',
          service: 'Neuronal Studio Local Endpoint',
          host: '127.0.0.1',
          port: this.port,
          system: sys,
          libraryModelCount: models.length,
          activeSteerEnabled: Boolean(this.activeSteerSystemPrompt)
        })
        return
      }

      if (req.method === 'GET' && (pathname === '/v1/models' || pathname === '/api/v1/models')) {
        const ollama = await listOllamaTags(this.deps.getOllamaUrl())
        const served = new Set(ollama.models.map((m) => m.name))
        const lib = this.deps.getLibraryModels().filter((m) => !served.has(m.ollamaRef || m.name))
        const data = [
          ...ollama.models.map((m) => ({
            id: m.name,
            object: 'model',
            created: Math.floor(Date.now() / 1000),
            owned_by: 'ollama-local'
          })),
          ...lib.map((m) => ({
            id: m.ollamaRef || m.name,
            object: 'model',
            created: Math.floor(new Date(m.importedAt).getTime() / 1000) || Math.floor(Date.now() / 1000),
            owned_by: `neuronal-studio-${m.format}`,
            meta: {
              paramCount: m.paramCount,
              quantization: m.quantization,
              architecture: m.architecture
            }
          }))
        ]
        this.sendJson(res, 200, { object: 'list', data })
        return
      }

      if (req.method === 'POST' && pathname === '/v1/chat/completions') {
        const raw = await this.readBody(req)
        const parsed = JSON.parse(raw) as {
          model?: string
          messages?: { role: 'system' | 'user' | 'assistant'; content: string }[]
          temperature?: number
          top_p?: number
          seed?: number
          max_tokens?: number | null
          max_completion_tokens?: number | null
          stop?: string | string[] | null
          stream?: boolean
        }
        if (!parsed.model || !Array.isArray(parsed.messages)) {
          this.sendJson(res, 400, { error: { message: 'Se requieren los campos "model" y "messages".' } })
          return
        }

        const msgs = [...parsed.messages]
        if (this.activeSteerSystemPrompt) {
          msgs.unshift({ role: 'system', content: this.activeSteerSystemPrompt })
        }

        const ollamaBase = (this.deps.getOllamaUrl() || 'http://127.0.0.1:11434').replace(/\/+$/, '')
        const upstream = await fetch(`${ollamaBase}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: parsed.model,
            messages: msgs,
            stream: Boolean(parsed.stream),
            options: {
              temperature: parsed.temperature,
              top_p: parsed.top_p,
              seed: parsed.seed,
              num_predict: parsed.max_completion_tokens ?? parsed.max_tokens ?? undefined,
              stop: typeof parsed.stop === 'string' ? [parsed.stop] : (parsed.stop ?? undefined)
            }
          })
        })

        if (!upstream.ok) {
          const errTxt = await upstream.text().catch(() => '')
          this.sendJson(res, upstream.status, {
            error: { message: `Error desde Ollama (${upstream.status}): ${errTxt || upstream.statusText}` }
          })
          return
        }

        const completionId = `chatcmpl-nf-${Date.now()}`
        const created = Math.floor(Date.now() / 1000)
        const finishReason = (r?: string): string => (r === 'length' ? 'length' : 'stop')

        if (!parsed.stream) {
          const data = (await upstream.json()) as {
            message?: { content?: string }
            done_reason?: string
            prompt_eval_count?: number
            eval_count?: number
          }
          const promptTokens = data.prompt_eval_count ?? 0
          const completionTokens = data.eval_count ?? 0
          this.sendJson(res, 200, {
            id: completionId,
            object: 'chat.completion',
            created,
            model: parsed.model,
            choices: [
              {
                index: 0,
                message: { role: 'assistant', content: data.message?.content ?? '' },
                finish_reason: finishReason(data.done_reason)
              }
            ],
            usage: {
              prompt_tokens: promptTokens,
              completion_tokens: completionTokens,
              total_tokens: promptTokens + completionTokens
            }
          })
          return
        }

        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache',
          Connection: 'keep-alive'
        })

        if (!upstream.body) {
          res.end('data: [DONE]\n\n')
          return
        }

        const reader = upstream.body.getReader()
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
            let chunk: { message?: { content?: string }; done?: boolean; done_reason?: string }
            try {
              chunk = JSON.parse(t) as typeof chunk
            } catch {
              continue
            }
            const delta = chunk.message?.content ?? ''
            if (delta) {
              const sse = {
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: parsed.model,
                choices: [{ index: 0, delta: { content: delta }, finish_reason: null }]
              }
              res.write(`data: ${JSON.stringify(sse)}\n\n`)
            }
            if (chunk.done) {
              const endSse = {
                id: completionId,
                object: 'chat.completion.chunk',
                created,
                model: parsed.model,
                choices: [{ index: 0, delta: {}, finish_reason: finishReason(chunk.done_reason) }]
              }
              res.write(`data: ${JSON.stringify(endSse)}\n\n`)
              res.write('data: [DONE]\n\n')
            }
          }
        }
        if (!res.writableEnded) res.end()
        return
      }

      this.sendJson(res, 404, { error: { message: `Ruta no soportada: ${req.method} ${pathname}` } })
    } catch (err) {
      if (!res.headersSent) {
        this.sendJson(res, 500, { error: { message: (err as Error).message } })
      } else if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: { message: (err as Error).message } })}\n\n`)
        res.write('data: [DONE]\n\n')
        res.end()
      }
    }
  }
}
