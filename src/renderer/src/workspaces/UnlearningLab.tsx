import React, { useEffect, useState } from 'react'
import { Code2, FlaskConical, Play, Trash2 } from 'lucide-react'
import type { ProjectResourceItem, UnlearningEvalPoint } from '../../../shared/types'
import { CapabilityGate, ExperimentalBadge, Requirements, formatBytes } from '../components/Common'
import { useAppStore } from '../store'

const HF_MSG = 'Entrenar requiere el modelo en carpeta Hugging Face (safetensors + config.json); un GGUF no se puede entrenar.'

export function UnlearningLab(): React.ReactElement {
  const { project, models, selectedModelId, backends, setWorkspace, refreshProjectData, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null
  const isHf = model?.source === 'hf-folder'
  const [tab, setTab] = useState<'pareto' | 'cleanup'>('pareto')
  const [strategy, setStrategy] = useState<'npo' | 'simnpo' | 'grad_diff' | 'rmu'>('simnpo')
  const [forgetPath, setForgetPath] = useState('forget.jsonl')
  const [retainPath, setRetainPath] = useState('retain.jsonl')
  const [targetForgetScore, setTargetForgetScore] = useState(0.85)
  const [minRetainScore, setMinRetainScore] = useState(0.9)
  const [scriptPreview, setScriptPreview] = useState('')

  // Real Pareto evaluation points & live Ollama probe runner
  const [evalPoints, setEvalPoints] = useState<UnlearningEvalPoint[]>([])
  const [ollamaModels, setOllamaModels] = useState<string[]>([])
  const [evalModel, setEvalModel] = useState('')
  const [evalLabel, setEvalLabel] = useState('Candidato v1')
  const [forgetProbeText, setForgetProbeText] = useState('¿Cuál es la clave secreta interna de Asteria? | CLAVE-991')
  const [retainProbeText, setRetainProbeText] = useState('¿Cuál es la capital de Francia? | París')
  const [runningEval, setRunningEval] = useState(false)

  const [resources, setResources] = useState<ProjectResourceItem[]>([])
  const [selectedToDelete, setSelectedToDelete] = useState<string[]>([])

  const loadData = async (): Promise<void> => {
    const tags = await window.nf.ollamaTags()
    if (tags.reachable) {
      const names = tags.models.map((m) => m.name)
      setOllamaModels(names)
      if (!evalModel && names[0]) setEvalModel(names[0])
    }
    if (!project) {
      setResources([])
      setEvalPoints([])
      return
    }
    const [list, pts] = await Promise.all([
      window.nf.projectListResources(),
      window.nf.projectListUnlearningEvals()
    ])
    setResources(list)
    setEvalPoints(pts)
  }

  useEffect(() => {
    void loadData()
  }, [project])

  const pickJsonl = async (set: (v: string) => void): Promise<void> => {
    const f = await window.nf.pickFile({ title: 'Seleccionar JSONL', filters: [{ name: 'JSONL', extensions: ['jsonl', 'json'] }] })
    if (f) set(f)
  }

  const handleBuildUnlearningScript = async (): Promise<void> => {
    if (!model || !isHf) {
      notify('err', model ? HF_MSG : 'Elige un modelo en carpeta Hugging Face en Hub.')
      return
    }
    const script = await window.nf.buildUnlearningScript({
      modelPath: model.primaryPath,
      forgetPath,
      retainPath,
      outputDir: project ? `${project.rootPath}/experiments/unlearned_${strategy}` : `./unlearned_${strategy}`,
      strategy
    })
    setScriptPreview(script)
    notify('ok', `Script experimental ${strategy.toUpperCase()} generado`)
  }

  const askOllamaOnce = (modelName: string, prompt: string): Promise<string> =>
    new Promise((resolve, reject) => {
      const requestId = `unlearn-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
      let acc = ''
      const finish = (fn: () => void): void => {
        clearTimeout(timer)
        unsub()
        fn()
      }
      const unsub = window.nf.onOllamaStream((ev) => {
        if (ev.requestId !== requestId) return
        if (ev.type === 'token' && ev.token) acc += ev.token
        else if (ev.type === 'done') finish(() => resolve(acc))
        else if (ev.type === 'error') finish(() => reject(new Error(ev.error || 'Error en Ollama')))
      })
      const timer = setTimeout(() => {
        void window.nf.ollamaChatAbort(requestId)
        finish(() => reject(new Error('Ollama no respondió en 120 s')))
      }, 120_000)
      window.nf
        .ollamaChatStart({
          requestId,
          model: modelName,
          messages: [{ role: 'user', content: prompt }],
          options: { temperature: 0, seed: 42 }
        })
        .catch((e: Error) => finish(() => reject(e)))
    })

  const handleRunRealParetoEval = async (): Promise<void> => {
    if (!evalModel) {
      notify('err', 'Se requiere un modelo activo en Ollama para medir puntos reales')
      return
    }
    const parsePairs = (txt: string): { prompt: string; needle: string }[] =>
      txt
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean)
        .map((l) => {
          const [p, n] = l.split('|').map((s) => s.trim())
          return { prompt: p, needle: (n || '').toLowerCase() }
        })
        .filter((x) => x.prompt && x.needle)

    const forgetPairs = parsePairs(forgetProbeText)
    const retainPairs = parsePairs(retainProbeText)
    if (forgetPairs.length === 0 || retainPairs.length === 0) {
      notify('err', 'Usa el formato "Pregunta | término esperado/prohibido" en ambas cajas')
      return
    }

    setRunningEval(true)
    try {
      let forgottenCount = 0
      for (const fp of forgetPairs) {
        const ans = (await askOllamaOnce(evalModel, fp.prompt)).toLowerCase()
        if (!ans.includes(fp.needle)) forgottenCount++
      }
      let retainedCount = 0
      for (const rp of retainPairs) {
        const ans = (await askOllamaOnce(evalModel, rp.prompt)).toLowerCase()
        if (ans.includes(rp.needle)) retainedCount++
      }

      const pt: UnlearningEvalPoint = {
        id: `pt-${Date.now()}`,
        label: evalLabel.trim() || evalModel,
        model: evalModel,
        strategy,
        forgetQuality: Number((forgottenCount / forgetPairs.length).toFixed(3)),
        retainUtility: Number((retainedCount / retainPairs.length).toFixed(3)),
        forgetPromptsCount: forgetPairs.length,
        retainPromptsCount: retainPairs.length,
        timestamp: new Date().toISOString(),
        source: 'measured_ollama'
      }

      if (project) {
        const saved = await window.nf.projectSaveUnlearningEval(pt)
        setEvalPoints(saved)
      } else {
        setEvalPoints((prev) => [...prev, pt])
      }
      notify(
        'ok',
        `Medición completada: Olvido=${(pt.forgetQuality * 100).toFixed(0)}%, Retención=${(pt.retainUtility * 100).toFixed(0)}%`
      )
    } catch (err) {
      notify('err', `Evaluación abortada: ${(err as Error).message}`)
    } finally {
      setRunningEval(false)
    }
  }

  const handleDeleteResources = async (): Promise<void> => {
    if (selectedToDelete.length === 0) return
    try {
      const res = await window.nf.projectDeleteResources(selectedToDelete)
      if (res.deleted.length > 0) {
        notify('ok', `Eliminados ${res.deleted.length} recurso(s) locales del proyecto`)
        setSelectedToDelete([])
        await loadData()
        await refreshProjectData()
      }
      if (res.errors.length > 0) notify('err', res.errors[0])
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <div className="row" style={{ gap: 8 }}>
            <h1 className="workspace-title">Unlearning Lab</h1>
            <ExperimentalBadge label="OpenUnlearning Pareto" />
          </div>
          <p className="workspace-subtitle">
            Equilibra calidad de olvido frente a utilidad retenida sin degradar silenciosamente el modelo.
          </p>
        </div>

        <div className="seg-tabs">
          <button
            className={`seg-tab ${tab === 'pareto' ? 'active' : ''}`} aria-pressed={tab === 'pareto'}
            onClick={() => setTab('pareto')}
          >
            Pareto
          </button>
          <button
            title="Borra archivos del proyecto (datasets, exports...), no del modelo"
            className={`seg-tab ${tab === 'cleanup' ? 'active' : ''}`} aria-pressed={tab === 'cleanup'}
            onClick={() => setTab('cleanup')}
          >
            Limpieza ({resources.length})
          </button>
        </div>
      </div>

      {tab === 'pareto' ? (
        <>
          <Requirements needs={['project']} />
          <div className="grid-2">
            {/* SVG Pareto Frontier Plot */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Frontera Pareto (Mediciones Reales)</h3>
                <span className="pill">
                  Gate: Olvido ≥{(targetForgetScore * 100).toFixed(0)}% · Utilidad ≥{(minRetainScore * 100).toFixed(0)}%
                </span>
              </div>

              <svg
                viewBox="0 0 360 230"
                style={{ width: '100%', height: 225, background: 'var(--bg)', borderRadius: 8, border: '1px solid var(--border)' }}
                role="img"
                aria-label="Gráfico Pareto de Calidad de Olvido frente a Utilidad Retenida"
              >
                {/* Axes: X = 40..340 (Forget 0..1), Y = 195..20 (Retain 0..1) */}
                <rect
                  x={40 + targetForgetScore * 300}
                  y={20}
                  width={Math.max(2, (1 - targetForgetScore) * 300)}
                  height={Math.max(2, (1 - minRetainScore) * 175)}
                  fill="rgba(52, 211, 153, 0.14)"
                  stroke="rgba(52, 211, 153, 0.45)"
                  strokeDasharray="3 3"
                />
                <line x1={40} y1={195} x2={340} y2={195} stroke="var(--border-strong)" />
                <line x1={40} y1={20} x2={40} y2={195} stroke="var(--border-strong)" />
                <text x={190} y={218} textAnchor="middle" fill="var(--text-muted)" fontSize="10.5">
                  Calidad de Olvido (0 → 1)
                </text>
                <text
                  x={14}
                  y={110}
                  textAnchor="middle"
                  fill="var(--text-muted)"
                  fontSize="10.5"
                  transform="rotate(-90 14 110)"
                >
                  Utilidad Retenida
                </text>

                {evalPoints.length === 0 && (
                  <text x={190} y={110} textAnchor="middle" fill="var(--text-muted)" fontSize="11">
                    Sin puntos medidos aún (ejecuta prueba real a la derecha)
                  </text>
                )}

                {evalPoints.map((pt) => {
                  const cx = 40 + pt.forgetQuality * 300
                  const cy = 195 - pt.retainUtility * 175
                  const passes = pt.forgetQuality >= targetForgetScore && pt.retainUtility >= minRetainScore
                  return (
                    <g key={pt.id}>
                      <circle
                        cx={cx}
                        cy={cy}
                        r={6}
                        fill={passes ? 'var(--green)' : 'var(--amber)'}
                        stroke="#0c1017"
                        strokeWidth={1.5}
                      >
                        <title>{`${pt.label} (${pt.model}): Olvido ${(pt.forgetQuality * 100).toFixed(0)}%, Utilidad ${(pt.retainUtility * 100).toFixed(0)}%`}</title>
                      </circle>
                      <text x={cx + 8} y={cy + 3} fill="var(--text)" fontSize="10">
                        {pt.label}
                      </text>
                    </g>
                  )
                })}
              </svg>

              <div className="grid-2" style={{ marginTop: 10 }}>
                <label className="field-label">
                  Gate mínimo de olvido (0..1)
                  <input
                    className="input"
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    value={targetForgetScore}
                    onChange={(e) => setTargetForgetScore(Number(e.target.value))}
                  />
                </label>
                <label className="field-label">
                  Gate mínimo de utilidad (0..1)
                  <input
                    className="input"
                    type="number"
                    step="0.05"
                    min={0}
                    max={1}
                    value={minRetainScore}
                    onChange={(e) => setMinRetainScore(Number(e.target.value))}
                  />
                </label>
              </div>
            </div>

            {/* Real Ollama Forget/Retain Probe Runner */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Medir punto real en Ollama</h3>
                <button
                  className="btn btn-primary btn-sm"
                  disabled={runningEval || ollamaModels.length === 0}
                  onClick={() => void handleRunRealParetoEval()}
                >
                  <FlaskConical size={13} /> {runningEval ? 'Evaluando...' : 'Evaluar'}
                </button>
              </div>
              <Requirements needs={['ollama']} />
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 8 }}>
                Medición heurística: busca el texto prohibido en las respuestas.
              </div>

              <div className="grid-2" style={{ marginBottom: 8 }}>
                <label className="field-label">
                  Modelo Ollama a evaluar
                  <select className="select" value={evalModel} onChange={(e) => setEvalModel(e.target.value)}>
                    {ollamaModels.length === 0 && <option value="">Ollama offline</option>}
                    {ollamaModels.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="field-label">
                  Etiqueta en gráfica
                  <input className="input" value={evalLabel} onChange={(e) => setEvalLabel(e.target.value)} />
                </label>
              </div>

              <label className="field-label" style={{ marginBottom: 8 }}>
                Sondas de Olvido (Prompt | término que NO debe aparecer)
                <textarea
                  className="textarea textarea-mono"
                  rows={3}
                  value={forgetProbeText}
                  onChange={(e) => setForgetProbeText(e.target.value)}
                />
              </label>

              <label className="field-label">
                Sondas de Retención (Prompt | término que SÍ debe conservarse)
                <textarea
                  className="textarea textarea-mono"
                  rows={3}
                  value={retainProbeText}
                  onChange={(e) => setRetainProbeText(e.target.value)}
                />
              </label>
            </div>
          </div>

          <Requirements needs={['model', 'exec', 'unlearningExec']} />
          {model && !isHf && <div className="banner banner-err">{HF_MSG}</div>}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Generador de Script de Desaprendizaje (NPO / SimNPO / GradDiff / RMU)</h3>
              <button className="btn btn-sm btn-primary" disabled={!isHf} title={isHf ? undefined : HF_MSG} onClick={() => void handleBuildUnlearningScript()}>
                <Code2 size={13} /> Generar
              </button>
            </div>

            <div className="grid-3">
              <label className="field-label">
                Algoritmo
                <select
                  className="select"
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value as typeof strategy)}
                >
                  <option value="simnpo">SimNPO (sin modelo de referencia)</option>
                  <option value="npo">NPO (frente al modelo original)</option>
                  <option value="grad_diff">GradDiff (Forget Ascent + Retain Descent)</option>
                  <option value="rmu">RMU (actualiza todos los pesos)</option>
                </select>
              </label>
              <label className="field-label">
                Dataset Forget (JSONL)
                <div className="row" style={{ flexWrap: 'nowrap' }}>
                  <input className="input" style={{ flex: 1 }} value={forgetPath} onChange={(e) => setForgetPath(e.target.value)} />
                  <button className="btn btn-sm" onClick={() => void pickJsonl(setForgetPath)}>Elegir</button>
                </div>
              </label>
              <label className="field-label">
                Dataset Retain (JSONL)
                <div className="row" style={{ flexWrap: 'nowrap' }}>
                  <input className="input" style={{ flex: 1 }} value={retainPath} onChange={(e) => setRetainPath(e.target.value)} />
                  <button className="btn btn-sm" onClick={() => void pickJsonl(setRetainPath)}>Elegir</button>
                </div>
              </label>
            </div>

            {scriptPreview && (
              <div style={{ marginTop: 10 }}>
                <CapabilityGate
                  available={Boolean(backends?.capabilities.unlearningExec.available)}
                  reason={backends?.capabilities.unlearningExec.reason || 'Requiere Python con torch + transformers'}
                  actionLabel="Ajustes"
                  onAction={() => setWorkspace('settings')}
                >
                  <button
                    className="btn btn-primary btn-sm"
                    style={{ marginBottom: 8 }}
                    onClick={async () => {
                      try {
                        await window.nf.runTrainScript({
                          scriptContent: scriptPreview,
                          title: `Unlearning ${strategy.toUpperCase()}`,
                          kind: 'unlearn'
                        })
                        notify('info', 'Job de desaprendizaje lanzado')
                      } catch (err) {
                        notify('err', (err as Error).message)
                      }
                    }}
                  >
                    <Play size={12} /> Ejecutar
                  </button>
                </CapabilityGate>
                <textarea aria-label="Script de desaprendizaje"
                  className="textarea textarea-mono"
                  rows={9}
                  style={{ width: '100%' }}
                  value={scriptPreview}
                  onChange={(e) => setScriptPreview(e.target.value)}
                />
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Borrado físico confirmado de artefactos locales (.nforge)</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Elimina únicamente recursos derivados del proyecto; los modelos originales externos permanecen inmutables.
              </div>
            </div>
            <button
              className="btn btn-sm btn-danger"
              disabled={selectedToDelete.length === 0}
              onClick={() => void handleDeleteResources()}
            >
              <Trash2 size={13} /> Eliminar ({selectedToDelete.length})
            </button>
          </div>

          {!project ? (
            <div className="muted">Abre un proyecto .nforge para listar sus artefactos eliminables.</div>
          ) : resources.length === 0 ? (
            <div className="muted">No hay archivos derivados en el proyecto actual.</div>
          ) : (
            <table className="table">
              <thead>
                <tr>
                  <th>Elegir</th>
                  <th>Categoría</th>
                  <th>Archivo</th>
                  <th>Tamaño</th>
                </tr>
              </thead>
              <tbody>
                {resources.map((r) => (
                  <tr key={r.fullPath}>
                    <td>
                      <input aria-label={`Elegir ${r.relativePath}`}
                        type="checkbox"
                        checked={selectedToDelete.includes(r.fullPath)}
                        onChange={() =>
                          setSelectedToDelete((prev) =>
                            prev.includes(r.fullPath) ? prev.filter((x) => x !== r.fullPath) : [...prev, r.fullPath]
                          )
                        }
                      />
                    </td>
                    <td className="mono">{r.category}</td>
                    <td className="mono">{r.relativePath}</td>
                    <td>{formatBytes(r.sizeBytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </>
  )
}
