import React, { useMemo, useState } from 'react'
import { Download, Play, ShieldCheck } from 'lucide-react'
import { CapabilityGate, EmptyState, ExperimentalBadge, formatBytes, formatParams, Requirements } from '../components/Common'
import { useAppStore } from '../store'

function classifyTensor(name: string): string {
  const n = name.toLowerCase()
  if (n.includes('vision') || n.includes('mm_projector') || n.includes('visual')) return 'Projector / Multimodal'
  if (n.includes('emb') || n.includes('wte') || n.includes('lm_head') || n === 'output.weight') return 'Embeddings / Output'
  if (n.includes('attn') || n.includes('q_proj') || n.includes('k_proj') || n.includes('v_proj') || n.includes('o_proj')) return 'Attention'
  if (n.includes('exp') || n.includes('moe') || n.includes('router')) return 'Experts (MoE)'
  if (n.includes('ffn') || n.includes('mlp') || n.includes('gate') || n.includes('up_proj') || n.includes('down_proj')) return 'MLP / FFN'
  if (n.includes('norm')) return 'Normalización'
  return 'Otros'
}

export function DefragmentLab(): React.ReactElement {
  const { models, selectedModelId, inspections, backends, setWorkspace, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null
  const inspection = selectedModelId ? inspections[selectedModelId] : undefined
  const isHf = model?.source === 'hf-folder'

  const [tab, setTab] = useState<'structural' | 'probes'>('structural')
  const [cleanPrompt, setCleanPrompt] = useState('La capital de Francia es')
  const [targetLayer, setTargetLayer] = useState(0)
  const [probeScript, setProbeScript] = useState('')

  const breakdown = useMemo(() => {
    const map = new Map<string, { count: number; params: number; bytes: number }>()
    for (const t of inspection?.tensors ?? []) {
      const cat = classifyTensor(t.name)
      const prev = map.get(cat) ?? { count: 0, params: 0, bytes: 0 }
      prev.count++
      prev.params += t.nElements
      prev.bytes += t.byteSize
      map.set(cat, prev)
    }
    return [...map.entries()].map(([category, v]) => ({ category, ...v }))
  }, [inspection])

  const layerBars = useMemo(() => {
    const map = new Map<number, number>()
    for (const t of inspection?.tensors ?? []) {
      const m = t.name.match(/(?:blk|layers|h)\.(\d+)\./)
      if (m) {
        const idx = Number(m[1])
        map.set(idx, (map.get(idx) ?? 0) + t.nElements)
      }
    }
    return [...map.entries()].sort((a, b) => a[0] - b[0])
  }, [inspection])

  const handleExportInventory = async (format: 'md' | 'json' | 'csv'): Promise<void> => {
    if (!model) return
    const dest = await window.nf.saveFile({
      title: `Exportar inventario ${format.toUpperCase()}`,
      defaultPath: `${model.name}-inventario.${format}`
    })
    if (!dest) return
    try {
      await window.nf.exportInventory({ modelId: model.id, format, destPath: dest })
      notify('ok', `Inventario exportado a ${dest}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleRoundTripCopy = async (): Promise<void> => {
    if (!model) return
    const dest = await window.nf.saveFile({
      title: 'Copia física verificada (round-trip SHA-256)',
      defaultPath: `${model.name}-verified.${model.format === 'gguf' ? 'gguf' : 'safetensors'}`
    })
    if (!dest) return
    try {
      await window.nf.exportVerifiedCopy({ modelId: model.id, destPath: dest })
      notify('info', 'Copia verificada SHA-256 en cola')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleGenerateProbe = async (): Promise<void> => {
    if (!isHf) {
      notify('err', 'Requiere una carpeta Hugging Face')
      return
    }
    try {
      const script = await window.nf.buildProbeScript({
        modelPath: model?.primaryPath || 'modelo_hf',
        cleanPrompt,
        targetLayer
      })
      setProbeScript(script)
      notify('ok', 'Script de hooks de activación y Logit Lens generado')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleRunProbe = async (): Promise<void> => {
    try {
      await window.nf.runTrainScript({
        scriptContent: probeScript,
        title: `Sondeo de activaciones (${model?.name})`,
        kind: 'probe'
      })
      notify('info', 'Sondeo de activaciones ejecutándose en worker Python (ver Logs abajo)')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  if (!model || !inspection) {
    return (
      <EmptyState
        title="Inventario sin modelo activo"
        description="Selecciona un modelo en Model Hub para inventariar su estructura, revisar la cabecera y generar sondas de activación."
      />
    )
  }

  const maxLayerParams = Math.max(1, ...layerBars.map(([, p]) => p))

  return (
    <>
      <div className="workspace-header">
        <div>
          <h2 className="workspace-title">Inventario</h2>
          <p className="workspace-subtitle">
            {model.name} · Inventario de tensores por subsistema (no modifica el modelo) y sondas de activación.
          </p>
        </div>

        <div className="seg-tabs">
          <button
            className={`seg-tab ${tab === 'structural' ? 'active' : ''}`} aria-pressed={tab === 'structural'}
            onClick={() => setTab('structural')}
          >
            Estructura
          </button>
          <button
            className={`seg-tab ${tab === 'probes' ? 'active' : ''}`} aria-pressed={tab === 'probes'}
            onClick={() => setTab('probes')}
          >
            Activaciones
          </button>
        </div>
      </div>

      {tab === 'structural' ? (
        <>
          <div className="card">
            <div className="card-header">
              <div className="row">
                <h3 className="card-title">Descomposición por subsistema</h3>
                <span className={`pill ${inspection.issues.length === 0 ? 'pill-ok' : 'pill-err'}`}>
                  {inspection.issues.length === 0 ? 'Cabecera sin incidencias' : `${inspection.issues.length} incidencia(s)`}
                </span>
              </div>
              <div className="row">
                <button className="btn btn-sm" onClick={() => void handleExportInventory('md')}>
                  <Download size={12} /> MD
                </button>
                <button className="btn btn-sm" onClick={() => void handleExportInventory('json')}>
                  JSON
                </button>
                <button className="btn btn-sm" onClick={() => void handleExportInventory('csv')}>
                  CSV
                </button>
                <button
                  className="btn btn-sm btn-primary"
                  disabled={isHf}
                  title={isHf ? 'No disponible para carpetas Hugging Face' : 'Copia verificada por SHA-256'}
                  onClick={() => void handleRoundTripCopy()}
                >
                  <ShieldCheck size={13} /> Copia SHA
                </button>
              </div>
            </div>

            <table className="table">
              <thead>
                <tr>
                  <th>Subsistema</th>
                  <th>Tensores</th>
                  <th>Parámetros</th>
                  <th>Peso en disco</th>
                </tr>
              </thead>
              <tbody>
                {breakdown.map((b) => (
                  <tr key={b.category}>
                    <td><strong>{b.category}</strong></td>
                    <td className="mono">{b.count}</td>
                    <td className="mono">{formatParams(b.params)}</td>
                    <td>{formatBytes(b.bytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            {inspection.issues.length > 0 && (
              <div className="banner banner-err" style={{ marginTop: 10 }}>
                <ul style={{ margin: 0, paddingLeft: 18 }}>
                  {inspection.issues.map((iss, i) => (
                    <li key={i} className="mono">
                      [{iss.code}] {iss.message}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {layerBars.length > 0 && (
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Distribución de parámetros por capa ({layerBars.length} capas)</h3>
              </div>
              <svg viewBox="0 0 600 105" style={{ width: '100%', height: 105 }}>
                {layerBars.map(([idx, params], i) => {
                  const barW = 600 / layerBars.length
                  const h = (params / maxLayerParams) * 88
                  return (
                    <rect
                      key={idx}
                      x={i * barW + 1}
                      y={94 - h}
                      width={Math.max(2, barW - 2)}
                      height={h}
                      fill="var(--accent)"
                      rx={2}
                    >
                      <title>{`Capa ${idx}: ${formatParams(params)}`}</title>
                    </rect>
                  )
                })}
              </svg>
            </div>
          )}
        </>
      ) : (
        <div className="card">
          <div className="card-header">
            <div className="row">
              <h3 className="card-title">Sondeo de activaciones por capa (PyTorch / Hooks)</h3>
              <ExperimentalBadge label="Experimental" />
            </div>
          </div>

          <Requirements needs={['model', 'exec', 'interpretabilitySae']} />
          {!isHf && (
            <div className="callout" style={{ marginBottom: 10 }}>
              Requiere una carpeta Hugging Face (el sondeo usa AutoTokenizer sobre la ruta del modelo).
            </div>
          )}

          <div className="grid-2" style={{ marginBottom: 10 }}>
            <label className="field-label">
              Prompt limpio de sondeo
              <input
                className="input"
                value={cleanPrompt}
                onChange={(e) => setCleanPrompt(e.target.value)}
              />
            </label>
            <label className="field-label">
              Capa objetivo inicial
              <input
                className="input"
                type="number"
                min={0}
                value={targetLayer}
                onChange={(e) => setTargetLayer(Number(e.target.value))}
              />
            </label>
          </div>

          <CapabilityGate
            available={Boolean(backends?.capabilities.interpretabilitySae.available)}
            reason={backends?.capabilities.interpretabilitySae.reason || 'Requiere Python con torch + transformers'}
            actionLabel="Ajustes"
            onAction={() => setWorkspace('settings')}
          >
            <div className="row">
              <button className="btn btn-primary btn-sm" disabled={!isHf} onClick={() => void handleGenerateProbe()}>
                1 Generar
              </button>
              <span className="muted" style={{ fontSize: 12 }}>2 Revisar el script</span>
              <button className="btn btn-primary btn-sm" disabled={!probeScript || !isHf} onClick={() => void handleRunProbe()}>
                <Play size={12} /> 3 Ejecutar
              </button>
            </div>
          </CapabilityGate>

          {probeScript && (
            <textarea aria-label="Script de sondas"
              className="textarea textarea-mono"
              rows={11}
              style={{ width: '100%', marginTop: 10 }}
              value={probeScript}
              onChange={(e) => setProbeScript(e.target.value)}
            />
          )}
        </div>
      )}
    </>
  )
}
