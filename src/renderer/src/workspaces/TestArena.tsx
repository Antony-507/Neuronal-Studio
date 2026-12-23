import React, { useEffect, useRef, useState } from 'react'
import { Eye, Play, RefreshCw, Send, Square } from 'lucide-react'
import type { OllamaStreamEvent, TokenLogprobItem } from '../../../shared/types'
import { EmptyState, Requirements } from '../components/Common'
import { useAppStore } from '../store'

interface ChatMsg {
  role: 'user' | 'assistant'
  content: string
  metrics?: OllamaStreamEvent['metrics']
  logprobs?: TokenLogprobItem[]
  thinking?: string
}

interface BatchResult {
  prompt: string
  response: string
  ttftMs?: number
  tokensPerSec?: number
  totalDurationMs?: number
  expected?: string
}

export function TestArena(): React.ReactElement {
  const {
    backends, project, models, selectedModelId, activeSteerPrompt, notify, refreshBackends, setWorkspace,
    arenaMode: mode, setArenaMode: setMode
  } = useAppStore()
  const [ollamaModels, setOllamaModels] = useState<string[]>([])
  const [ollamaError, setOllamaError] = useState<string>('')

  const [modelA, setModelA] = useState('')
  const [modelB, setModelB] = useState('')
  const [compareSteerOnB, setCompareSteerOnB] = useState(true)
  const [captureLogprobs, setCaptureLogprobs] = useState(false)
  const [systemPrompt, setSystemPrompt] = useState('')
  const [temperature, setTemperature] = useState(0.2)
  const [seed, setSeed] = useState(42)
  const [numCtx, setNumCtx] = useState(4096)

  const [input, setInput] = useState('')
  const [messagesA, setMessagesA] = useState<ChatMsg[]>([])
  const [messagesB, setMessagesB] = useState<ChatMsg[]>([])
  const [activeReqIds, setActiveReqIds] = useState<string[]>([])

  const [batchPromptsText, setBatchPromptsText] = useState(
    'Explica qué es un tensor en 2 frases. || tensor\nResume el principio de mínimo privilegio.'
  )
  const [batchResults, setBatchResults] = useState<BatchResult[]>([])
  const [minTpsGate, setMinTpsGate] = useState(5)
  const [batchRunning, setBatchRunning] = useState(false)
  const cancelRef = useRef(false)
  const activeRef = useRef<string[]>([])
  activeRef.current = activeReqIds

  const loadTags = async (): Promise<void> => {
    const res = await window.nf.ollamaTags()
    if (!res.reachable) {
      setOllamaError(res.error || 'Ollama no responde')
      setOllamaModels([])
      return
    }
    setOllamaError('')
    const names = res.models.map((m) => m.name)
    setOllamaModels(names)
    // Con una instrucción activa, A/B compara el mismo modelo con y sin ella.
    const steerTest = mode === 'ab' && Boolean(activeSteerPrompt)
    const active = models.find((m) => m.id === selectedModelId)?.ollamaRef
    const first = steerTest && active && names.includes(active) ? active : names[0]
    if (!modelA && first) setModelA(first)
    if (!modelB && first) setModelB(steerTest ? first : names[1] || first)
  }

  useEffect(() => {
    void loadTags()
  }, [backends?.ollamaServerReachable])

  const runSingleTurn = (
    targetModel: string,
    history: { role: 'user' | 'assistant'; content: string }[],
    effectiveSystem: string,
    onDone: (text: string, metrics?: OllamaStreamEvent['metrics'], lps?: TokenLogprobItem[], thinking?: string) => void,
    onToken: (tok: string, lps: TokenLogprobItem[], thinking: string) => void
  ): string => {
    const requestId = `chat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
    let acc = ''
    let thinking = ''
    const lpAcc: TokenLogprobItem[] = []
    const unsub = window.nf.onOllamaStream((ev) => {
      if (ev.requestId !== requestId) return
      if (ev.type === 'token' && ev.token) {
        acc += ev.token
        if (ev.tokenLogprobs) lpAcc.push(...ev.tokenLogprobs)
        onToken(acc, [...lpAcc], thinking)
      } else if (ev.type === 'thinking') {
        thinking += ev.token ?? ''
        onToken(acc, [...lpAcc], thinking)
      } else if (ev.type === 'done') {
        unsub()
        setActiveReqIds((prev) => prev.filter((id) => id !== requestId))
        onDone(acc, ev.metrics, [...lpAcc], thinking)
      } else if (ev.type === 'error') {
        unsub()
        setActiveReqIds((prev) => prev.filter((id) => id !== requestId))
        if (/cancelado/i.test(ev.error || '')) notify('info', 'Cancelado')
        else notify('err', ev.error || 'Error en streaming Ollama')
        onDone(acc || `[Error: ${ev.error}]`, undefined, undefined, thinking)
      }
    })

    setActiveReqIds((prev) => [...prev, requestId])
    const msgs: { role: 'system' | 'user' | 'assistant'; content: string }[] = []
    if (effectiveSystem.trim()) msgs.push({ role: 'system', content: effectiveSystem.trim() })
    msgs.push(...history)

    void window.nf.ollamaChatStart({
      requestId,
      model: targetModel,
      messages: msgs,
      logprobs: captureLogprobs,
      options: { temperature, seed, num_ctx: numCtx }
    })
    return requestId
  }

  const handleSend = (): void => {
    // Enter también llama aquí: no mezclar dos respuestas en streaming.
    if (!input.trim() || !modelA || activeReqIds.length > 0) return
    const promptText = input.trim()
    setInput('')

    // In single chat mode, apply activeSteerPrompt if present; in A/B mode with compareSteerOnB, keep A clean baseline and B steered!
    const sysA =
      mode === 'ab' && compareSteerOnB && activeSteerPrompt
        ? systemPrompt
        : [activeSteerPrompt, systemPrompt].filter(Boolean).join('\n\n')

    const toHistory = (ms: ChatMsg[]): { role: 'user' | 'assistant'; content: string }[] => [
      ...ms.filter((m) => m.content && !m.content.startsWith('[Error')).map((m) => ({ role: m.role, content: m.content })),
      { role: 'user' as const, content: promptText }
    ]
    setMessagesA((prev) => [...prev, { role: 'user', content: promptText }, { role: 'assistant', content: '' }])
    runSingleTurn(
      modelA,
      toHistory(messagesA),
      sysA,
      (full, metrics, logprobs, thinking) => {
        setMessagesA((prev) => {
          const copy = [...prev]
          copy[copy.length - 1] = { role: 'assistant', content: full, metrics, logprobs, thinking }
          return copy
        })
      },
      (partial, logprobs, thinking) => {
        setMessagesA((prev) => {
          const copy = [...prev]
          copy[copy.length - 1] = { role: 'assistant', content: partial, logprobs, thinking }
          return copy
        })
      }
    )

    if (mode === 'ab' && (modelB || modelA)) {
      const targetB = compareSteerOnB && activeSteerPrompt ? modelB || modelA : modelB
      const sysB = [activeSteerPrompt, systemPrompt].filter(Boolean).join('\n\n')
      setMessagesB((prev) => [...prev, { role: 'user', content: promptText }, { role: 'assistant', content: '' }])
      runSingleTurn(
        targetB,
        toHistory(messagesB),
        sysB,
        (full, metrics, logprobs, thinking) => {
          setMessagesB((prev) => {
            const copy = [...prev]
            copy[copy.length - 1] = { role: 'assistant', content: full, metrics, logprobs, thinking }
            return copy
          })
        },
        (partial, logprobs, thinking) => {
          setMessagesB((prev) => {
            const copy = [...prev]
            copy[copy.length - 1] = { role: 'assistant', content: partial, logprobs, thinking }
            return copy
          })
        }
      )
    }
  }

  const handleRunBatch = async (): Promise<void> => {
    if (!modelA || batchRunning) return
    const prompts = batchPromptsText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .map((l) => {
        const [p, e] = l.split('||').map((x) => x.trim())
        return { prompt: p, expected: e || undefined }
      })
    const out: BatchResult[] = []
    const sys = [activeSteerPrompt, systemPrompt].filter(Boolean).join('\n\n')
    cancelRef.current = false
    setBatchRunning(true)
    setBatchResults([])
    try {
      for (const { prompt: p, expected } of prompts) {
        if (cancelRef.current) break
        const res = await new Promise<BatchResult>((resolve) => {
          runSingleTurn(
            modelA,
            [{ role: 'user', content: p }],
            sys,
            (text, metrics) =>
              resolve({
                prompt: p,
                response: text,
                expected,
                ttftMs: metrics?.ttftMs,
                tokensPerSec: metrics?.tokensPerSec,
                totalDurationMs: metrics?.totalDurationMs
              }),
            () => {}
          )
        })
        if (cancelRef.current) break
        out.push(res)
        setBatchResults([...out])
      }
      if (project && out.length > 0) {
        await window.nf.projectWriteArtifact({
          subdir: 'evaluations',
          filename: `eval_batch_${Date.now()}.json`,
          content: JSON.stringify({ model: modelA, seed, temperature, results: out }, null, 2)
        })
      }
      notify(cancelRef.current ? 'info' : 'ok', `Batch ${cancelRef.current ? 'detenido' : 'completado'} (${out.length}/${prompts.length} prompts)`)
    } catch (err) {
      notify('err', (err as Error).message)
    } finally {
      setBatchRunning(false)
    }
  }

  const stopBatch = (): void => {
    cancelRef.current = true
    activeRef.current.forEach((id) => void window.nf.ollamaChatAbort(id))
  }

  if (ollamaError || ollamaModels.length === 0) {
    return (
      <EmptyState
        title="Test Arena — Conecta tu servidor Ollama local"
        description={
          ollamaError
            ? `${ollamaError}. Ejecuta 'ollama serve' localmente y asegúrate de tener un modelo instalado. Arena prueba modelos de Ollama, no el modelo elegido en Hub.`
            : 'Ollama está activo pero aún no tiene modelos instalados. Descarga uno en Modelos > Ollama. Arena prueba modelos de Ollama, no el modelo elegido en Hub.'
        }
        action={
          <div className="row">
            <button
              className="btn btn-primary"
              onClick={() => {
                void refreshBackends()
                void loadTags()
              }}
            >
              <RefreshCw size={14} /> Reintentar
            </button>
            <button className="btn" title="Crea un modelo de Ollama a partir de un GGUF" onClick={() => setWorkspace('export-center')}>
              Exportar
            </button>
          </div>
        }
      />
    )
  }

  const renderMsgList = (msgs: ChatMsg[], title: string): React.ReactElement => (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8, minHeight: 250, maxHeight: 390, overflowY: 'auto' }}>
      {mode === 'ab' && <div className="pill pill-info" style={{ alignSelf: 'flex-start' }}>{title}</div>}
      {msgs.length === 0 && (
        <div className="muted" style={{ padding: '24px 8px', textAlign: 'center' }}>
          Envía un prompt abajo para iniciar la prueba en tiempo real.
        </div>
      )}
      {msgs.map((m, i) => (
        <div
          key={i}
          className="card-subtle"
          style={{
            background: m.role === 'user' ? 'var(--bg-panel)' : 'var(--bg)'
          }}
        >
          <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>
            {m.role === 'user' ? 'Prompt' : title}
          </div>
          {m.thinking && (
            <details className="disclosure" open={!m.content} style={{ marginBottom: 6 }}>
              <summary>
                <span>Razonamiento</span>
                <span className="muted" style={{ fontSize: 11 }}>{m.content || m.metrics ? 'Ver' : 'Pensando'}</span>
              </summary>
              <div className="disclosure-body muted" style={{ whiteSpace: 'pre-wrap', fontSize: 12 }}>{m.thinking}</div>
            </details>
          )}
          {captureLogprobs && m.logprobs && m.logprobs.length > 0 ? (
            <div style={{ lineHeight: 1.7 }}>
              {m.logprobs.map((lp, idx) => {
                const bg =
                  lp.prob >= 0.75
                    ? 'rgba(52, 211, 153, 0.16)'
                    : lp.prob >= 0.35
                      ? 'rgba(251, 191, 36, 0.18)'
                      : 'rgba(248, 113, 113, 0.22)'
                return (
                  <span
                    key={idx}
                    style={{ background: bg, borderRadius: 3, padding: '1px 2px', marginRight: 1 }}
                    title={`p=${(lp.prob * 100).toFixed(1)}% (logprob=${lp.logprob})`}
                  >
                    {lp.token}
                  </span>
                )
              })}
            </div>
          ) : (
            <div style={{ whiteSpace: 'pre-wrap' }}>{m.content || (m.metrics ? 'El modelo terminó sin escribir una respuesta.' : '...')}</div>
          )}
          {m.metrics && (
            <div className="muted mono" style={{ fontSize: 10.5, marginTop: 6 }}>
              TTFT {m.metrics.ttftMs} ms · {m.metrics.tokensPerSec} tok/s · {m.metrics.evalCount} tokens
            </div>
          )}
        </div>
      ))}
    </div>
  )

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Test Arena</h1>
          <p className="workspace-subtitle">
            Inferencia real, contraste A/B (Base vs. Steered/Candidato), mapa de confianza por token y gates batch.
          </p>
        </div>

        <div className="seg-tabs">
          <button className={`seg-tab ${mode === 'chat' ? 'active' : ''}`} aria-pressed={mode === 'chat'} onClick={() => setMode('chat')}>
            Chat
          </button>
          <button className={`seg-tab ${mode === 'ab' ? 'active' : ''}`} aria-pressed={mode === 'ab'} onClick={() => setMode('ab')}>
            A/B
          </button>
          <button className={`seg-tab ${mode === 'batch' ? 'active' : ''}`} aria-pressed={mode === 'batch'} onClick={() => setMode('batch')}>
            Batch
          </button>
        </div>
      </div>

      <Requirements needs={['ollama']} />

      <div className="card" style={{ padding: 12 }}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <div className="row">
            <select aria-label="Modelo A" className="select" value={modelA} onChange={(e) => setModelA(e.target.value)}>
              {ollamaModels.map((n) => (
                <option key={n} value={n}>
                  A: {n}
                </option>
              ))}
            </select>

            {mode === 'ab' && (
              <>
                <select aria-label="Modelo B" className="select" value={modelB} onChange={(e) => setModelB(e.target.value)}>
                  {ollamaModels.map((n) => (
                    <option key={n} value={n}>
                      B: {n}
                    </option>
                  ))}
                </select>
                {activeSteerPrompt && (
                  <label className="row" style={{ fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={compareSteerOnB}
                      onChange={(e) => setCompareSteerOnB(e.target.checked)}
                    />
                    A=Base limpio vs B=Con Steer
                  </label>
                )}
              </>
            )}
          </div>

          <div className="row">
            <label className="row" style={{ fontSize: 12 }} title="Colorea cada token por su probabilidad (si tu versión de Ollama emite logprobs)">
              <input
                type="checkbox"
                checked={captureLogprobs}
                onChange={(e) => setCaptureLogprobs(e.target.checked)}
              />
              <Eye size={13} /> Confianza tokens
            </label>
          </div>
        </div>

        <details className="disclosure" style={{ marginTop: 10 }}>
          <summary>
            <span>Parámetros de muestreo (Temp {temperature} · Seed {seed} · Ctx {numCtx})</span>
            <span className="muted" style={{ fontSize: 11 }}>Ajustar</span>
          </summary>
          <div className="disclosure-body">
            <div className="grid-3" style={{ marginBottom: 8 }}>
              <label className="field-label">
                Temperature
                <input
                  className="input"
                  type="number"
                  step="0.05"
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                />
              </label>
              <label className="field-label">
                Seed reproducible
                <input
                  className="input"
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                />
              </label>
              <label className="field-label">
                Contexto (num_ctx)
                <input
                  className="input"
                  type="number"
                  value={numCtx}
                  onChange={(e) => setNumCtx(Number(e.target.value))}
                />
              </label>
            </div>
            <input aria-label="Instrucción de sistema adicional"
              className="input"
              style={{ width: '100%' }}
              placeholder="System prompt base adicional..."
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </div>
        </details>
      </div>

      {mode !== 'batch' ? (
        <div className="card">
          <div className={mode === 'ab' ? 'grid-2' : ''}>
            {renderMsgList(
              messagesA,
              mode === 'ab' && compareSteerOnB && activeSteerPrompt ? `${modelA} (Base sin Steer)` : modelA
            )}
            {mode === 'ab' &&
              renderMsgList(
                messagesB,
                compareSteerOnB && activeSteerPrompt ? `${modelB} (+ Steer activo)` : modelB
              )}
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            <input aria-label="Prompt"
              className="input"
              style={{ flex: 1 }}
              placeholder="Escribe un prompt para evaluar..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  handleSend()
                }
              }}
            />
            <button className="btn btn-primary" onClick={handleSend} disabled={activeReqIds.length > 0}>
              <Send size={13} /> Enviar
            </button>
            {activeReqIds.length > 0 && (
              <button
                className="btn btn-danger"
                onClick={() => activeReqIds.forEach((id) => void window.nf.ollamaChatAbort(id))}
              >
                <Square size={12} /> Detener
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Suite Batch Reproducible</h3>
            <div className="row">
              <label className="row" style={{ fontSize: 12 }}>
                Gate de velocidad (mín. tok/s):
                <input
                  className="input"
                  type="number"
                  style={{ width: 68 }}
                  value={minTpsGate}
                  onChange={(e) => setMinTpsGate(Number(e.target.value))}
                />
              </label>
              <button className="btn btn-primary btn-sm" disabled={batchRunning} onClick={() => void handleRunBatch()}>
                <Play size={13} /> {batchRunning ? 'Ejecutando' : 'Ejecutar'}
              </button>
              {batchRunning && (
                <button className="btn btn-danger btn-sm" onClick={stopBatch}>
                  <Square size={12} /> Detener
                </button>
              )}
            </div>
          </div>
          <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>
            Un prompt por línea. Opcional: "prompt || texto esperado" (PASS solo si la respuesta lo contiene). El gate de velocidad solo comprueba tok/s.
          </div>
          <textarea aria-label="Lista de prompts"
            className="textarea"
            rows={4}
            style={{ width: '100%', marginBottom: 10 }}
            value={batchPromptsText}
            onChange={(e) => setBatchPromptsText(e.target.value)}
          />
          {batchResults.length > 0 && (
            <table className="table">
              <thead>
                <tr>
                  <th>Prompt</th>
                  <th>Respuesta</th>
                  <th>TTFT</th>
                  <th>tok/s</th>
                  <th>Gate</th>
                </tr>
              </thead>
              <tbody>
                {batchResults.map((r, i) => {
                  const pass =
                    (r.tokensPerSec ?? 0) >= minTpsGate &&
                    (!r.expected || r.response.toLowerCase().includes(r.expected.toLowerCase()))
                  return (
                    <tr key={i}>
                      <td>{r.prompt}</td>
                      <td>{r.response.slice(0, 150)}</td>
                      <td className="mono">{r.ttftMs ?? '—'} ms</td>
                      <td className="mono">{r.tokensPerSec ?? '—'}</td>
                      <td>
                        <span className={`pill ${pass ? 'pill-ok' : 'pill-err'}`}>
                          {pass ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
      )}
    </>
  )
}
