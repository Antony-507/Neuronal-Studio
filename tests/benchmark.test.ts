import { afterEach, describe, expect, it, vi } from 'vitest'
import { benchmarkOllamaModel } from '../src/main/services/ollamaApi'

describe('benchmarkOllamaModel', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('mide tok/s reales y memoria cargada en GPU/RAM desde Ollama', async () => {
    const calls: string[] = []
    vi.stubGlobal('fetch', async (url: string, init?: { body?: string }) => {
      calls.push(url)
      if (url.endsWith('/api/chat')) {
        const body = JSON.parse(init!.body!)
        expect(body.stream).toBe(false)
        expect(body.options.num_ctx).toBe(8192)
        return new Response(
          JSON.stringify({
            message: { content: 'ok' },
            eval_count: 100, eval_duration: 4e9,
            prompt_eval_count: 50, prompt_eval_duration: 0.5e9,
            load_duration: 2e9, total_duration: 6.5e9
          })
        )
      }
      return new Response(
        JSON.stringify({ models: [{ name: 'gemma4:e2b', model: 'gemma4:e2b', size: 4e9, size_vram: 1e9 }] })
      )
    })
    const r = await benchmarkOllamaModel('http://127.0.0.1:11434', 'gemma4:e2b', 8192)
    expect(r.tokensPerSec).toBe(25)
    expect(r.promptTokensPerSec).toBe(100)
    expect(r.loadMs).toBe(2000)
    expect(r.loadedBytes).toBe(4e9)
    expect(r.vramBytes).toBe(1e9)
    expect(r.gpuPercent).toBe(25)
    expect(calls.some((u) => u.endsWith('/api/ps'))).toBe(true)
  })
})
