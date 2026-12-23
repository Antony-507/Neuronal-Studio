import React, { useMemo, useState } from 'react'
import { Background, Controls, ReactFlow, type Edge, type Node } from '@xyflow/react'
import { FileCode2, Play } from 'lucide-react'
import type { MergeRecipeOptions } from '../../../shared/types'
import { formatBytes, formatParams, Requirements } from '../components/Common'
import { useAppStore } from '../store'

/** SLERP usa t, Model Stock calcula los suyos y Frankenmerge copia capas: ninguno admite pesos. */
const WEIGHTED_METHODS = new Set<MergeRecipeOptions['method']>(['linear', 'ties', 'dare_ties', 'task_arithmetic'])

export function FusionLab(): React.ReactElement {
  const { models, inspections, backends, project, notify, refreshAll } = useAppStore()
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [method, setMethod] = useState<MergeRecipeOptions['method']>('slerp')
  const [dtype, setDtype] = useState<'float16' | 'bfloat16' | 'float32'>('bfloat16')
  const [tokenizerSource, setTokenizerSource] = useState<string>('')
  const [gradientOn, setGradientOn] = useState(false)
  const [gradValues, setGradValues] = useState('0.2, 0.5, 0.8')
  const [sliceRanges, setSliceRanges] = useState<Record<string, [number, number]>>({})
  const [weights, setWeights] = useState<Record<string, number>>({})
  const [slerpT, setSlerpT] = useState(0.5)
  const [baseId, setBaseId] = useState('')
  const [mergeOut, setMergeOut] = useState('')
  const [yamlPreview, setYamlPreview] = useState('')
  const [tab, setTab] = useState<'visual' | 'yaml'>('visual')

  const chosen = useMemo(
    () => models.filter((m) => selectedIds.includes(m.id)),
    [models, selectedIds]
  )

  const isFrankenmerge = method === 'passthrough'
  const base = chosen.find((m) => m.id === baseId) ?? chosen[0]
  const usesWeights = WEIGHTED_METHODS.has(method)
  const useGradient = gradientOn && usesWeights
  // En los métodos de vector de tarea el base es la referencia y no lleva peso.
  const isReference = (id: string): boolean => usesWeights && method !== 'linear' && id === base?.id
  const weightOf = (id: string): number => weights[id] ?? Number((1 / Math.max(1, chosen.length)).toFixed(3))
  const parsedGrad = useMemo(
    () => gradValues.split(',').map((s) => s.trim()).filter(Boolean).map(Number),
    [gradValues]
  )
  const gradError = useGradient && (parsedGrad.length < 2 || parsedGrad.some((n) => !Number.isFinite(n)))
    ? 'Escribe al menos 2 números separados por comas.'
    : ''

  const compatibility = useMemo(() => {
    if (chosen.length < 2) {
      return { ok: false, pending: [] as string[], reasons: ['Elige al menos 2 modelos de tu biblioteca para diseñar la receta.'] }
    }
    const reasons: string[] = []
    const pending: string[] = []
    const ref = base
    const refInsp = inspections[ref.id]

    if (method === 'slerp' && chosen.length !== 2) reasons.push('SLERP mezcla exactamente 2 modelos.')
    if (method === 'model_stock' && chosen.length < 3) reasons.push('Model Stock necesita al menos 3 modelos, contando el base.')
    for (const m of chosen) {
      if (m.source !== 'hf-folder')
        reasons.push(`${m.name}: mergekit necesita carpetas Hugging Face (SafeTensors), no archivos sueltos ni GGUF.`)
      if (!inspections[m.id]) pending.push(m.name)
      if (isFrankenmerge) {
        const [s0, e0] = sliceRanges[m.id] ?? [0, m.blockCount ?? 0]
        const total = m.blockCount ?? 0
        if (!(Number.isInteger(s0) && Number.isInteger(e0) && s0 >= 0 && s0 < e0 && e0 <= total))
          reasons.push(`${m.name}: el rango [${s0}, ${e0}) debe cumplir 0 ≤ inicio < fin ≤ ${total}.`)
      }
    }

    for (const m of chosen) {
      if (m === ref) continue
      if (m.architecture !== ref.architecture) {
        reasons.push(`Arquitectura distinta: ${ref.name} (${ref.architecture || '?'}) vs ${m.name} (${m.architecture || '?'})`)
      }
      if (!isFrankenmerge && m.blockCount !== ref.blockCount) {
        reasons.push(`Capas distintas (${ref.blockCount} vs ${m.blockCount}). Usa modo Frankenmerge (passthrough) por slices.`)
      }
      if (m.vocabSize !== ref.vocabSize && !tokenizerSource) {
        reasons.push(`Vocabulario distinto (${ref.vocabSize} vs ${m.vocabSize}). Activa tokenizer_source: union (tokensurgeon).`)
      }
      if (!isFrankenmerge && refInsp && inspections[m.id]) {
        const insp = inspections[m.id]
        if (refInsp.tensors.length !== insp.tensors.length) {
          reasons.push(`Conteo de tensores diferente (${refInsp.tensors.length} vs ${insp.tensors.length}).`)
        }
      }
    }
    if (gradError) reasons.push(gradError)
    if (usesWeights && !useGradient) {
      const used = chosen.filter((m) => !isReference(m.id)).map((m) => weightOf(m.id))
      if (used.some((w) => !Number.isFinite(w))) reasons.push('Todos los pesos deben ser números.')
      else if (method === 'linear' ? used.reduce((a, w) => a + w, 0) === 0 : used.every((w) => w === 0))
        reasons.push('Los pesos no pueden sumar 0.')
    }
    return { ok: reasons.length === 0, pending, reasons }
  }, [chosen, base, inspections, isFrankenmerge, tokenizerSource, method, sliceRanges, gradError, weights, useGradient])

  const toggle = (id: string, defaultBlocks?: number): void => {
    if (selectedIds.includes(id)) {
      setSelectedIds(selectedIds.filter((x) => x !== id))
      return
    }
    const total = defaultBlocks ?? 32
    const half = Math.floor(total / 2)
    const slot = selectedIds.length
    const range: [number, number] = slot === 0 ? [0, half] : slot === 1 ? [half, total] : [0, total]
    setSliceRanges((sr) => ({ ...sr, [id]: range }))
    setSelectedIds([...selectedIds, id])
  }

  // Visual React Flow Recipe Graph
  const recipeGraph = useMemo(() => {
    const nodes: Node[] = []
    const edges: Edge[] = []

    chosen.forEach((m, idx) => {
      const nid = `src-${m.id}`
      const range = sliceRanges[m.id] ?? [0, m.blockCount ?? 32]
      nodes.push({
        id: nid,
        position: { x: 30, y: 40 + idx * 105 },
        data: {
          label: `${m.name}\n${m.architecture || '?'} · ${m.blockCount ?? '?'} capas${
            isFrankenmerge ? `\nSlice [${range[0]}..${range[1]}]` : ''
          }`
        },
        style: {
          background: '#14161b',
          color: '#ededef',
          border: '1px solid rgba(255,255,255,0.14)',
          borderRadius: 8,
          width: 195,
          fontSize: 11.5
        }
      })
      edges.push({
        id: `e-${nid}-merge`,
        source: nid,
        target: 'merge-engine',
        label: isFrankenmerge
          ? `capas ${range[0]}..${range[1]}`
          : isReference(m.id)
            ? 'base'
            : useGradient
              ? `grad [${gradValues}]`
              : usesWeights
                ? `w=${weightOf(m.id)}`
                : undefined
      })
    })

    nodes.push({
      id: 'merge-engine',
      position: { x: 320, y: 75 },
      data: {
        label: `Motor mergekit\nMétodo: ${method.toUpperCase()}\nDtype: ${dtype}${
          tokenizerSource ? `\nTokenizer: ${tokenizerSource}` : ''
        }`
      },
      style: {
        background: '#16181d',
        color: '#ededef',
        border: '1.5px solid var(--accent)',
        borderRadius: 8,
        width: 190,
        fontSize: 12
      }
    })

    const bpp = dtype === 'float32' ? 4 : 2
    const outBytes = isFrankenmerge
      ? Math.round(
          chosen.reduce((acc, m) => {
            const [s0, e0] = sliceRanges[m.id] ?? [0, m.blockCount ?? 0]
            const frac = m.blockCount ? Math.max(0, e0 - s0) / m.blockCount : 1
            return acc + m.paramCount * frac * bpp
          }, 0)
        )
      : base
        ? Math.round(base.paramCount * bpp)
        : 0
    nodes.push({
      id: 'merge-out',
      position: { x: 585, y: 82 },
      data: {
        label: `Checkpoint fusionado\nDisco est.: ${formatBytes(outBytes)}`
      },
      style: {
        background: '#14161b',
        color: '#ededef',
        border: `1px solid ${compatibility.ok ? '#34d399' : '#f87171'}`,
        borderRadius: 8,
        width: 190,
        fontSize: 11.5
      }
    })

    if (chosen.length > 0) {
      edges.push({ id: 'e-merge-out', source: 'merge-engine', target: 'merge-out' })
    }
    return { nodes, edges }
  }, [chosen, method, dtype, tokenizerSource, isFrankenmerge, sliceRanges, useGradient, gradValues, compatibility.ok, base, weights])

  const handleGenerateYaml = async (): Promise<void> => {
    const opts: MergeRecipeOptions = isFrankenmerge
      ? {
          method: 'passthrough',
          dtype,
          tokenizerSource: tokenizerSource || undefined,
          slices: chosen.map((m) => ({
            sources: [
              {
                model: m.primaryPath,
                layerRange: sliceRanges[m.id] ?? [0, m.blockCount ?? 16]
              }
            ]
          }))
        }
      : {
          method,
          baseModel: base?.primaryPath,
          slerpT: method === 'slerp' ? slerpT : undefined,
          dtype,
          tokenizerSource: tokenizerSource || undefined,
          models: [base, ...chosen.filter((m) => m !== base)].map((m, idx) => ({
            path: m.primaryPath,
            weight: usesWeights && !useGradient ? weightOf(m.id) : undefined,
            weightGradient:
              useGradient && parsedGrad.length >= 2
                ? idx === 0
                  ? parsedGrad.map((v) => Number((1 - v).toFixed(3)))
                  : parsedGrad
                : undefined,
            density: method === 'ties' || method === 'dare_ties' ? 0.5 : undefined
          }))
        }

    const yaml = await window.nf.buildMergekitYaml(opts)
    setYamlPreview(yaml)
    setTab('yaml')
    if (project) {
      await window.nf.projectWriteArtifact({
        subdir: 'experiments',
        filename: `merge_${Date.now()}.yaml`,
        content: yaml
      })
    }
    notify('ok', 'Receta compilada. Siguiente: Fusionar')
  }

  const handleRunMergekit = async (): Promise<void> => {
    const outDir = await window.nf.pickFolder({ title: 'Carpeta vacía para el modelo fusionado' })
    if (!outDir) return
    try {
      await window.nf.runMergekit({ yamlContent: yamlPreview, outDir })
      setMergeOut(outDir)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleImportMerged = async (): Promise<void> => {
    try {
      await window.nf.libraryImportFolder(mergeOut)
      await refreshAll()
      notify('ok', 'Modelo fusionado importado a la biblioteca')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Fusion Lab</h1>
          <p className="workspace-subtitle">
            Constructor nodal para <code className="mono">mergekit</code>: mezcla lineal/SLERP/TIES/DARE, gradientes por capa, Frankenmerging y tokensurgeon.
          </p>
        </div>

        <div className="seg-tabs">
          <button
            className={`seg-tab ${tab === 'visual' ? 'active' : ''}`} aria-pressed={tab === 'visual'}
            onClick={() => setTab('visual')}
          >
            Visual
          </button>
          <button
            className={`seg-tab ${tab === 'yaml' ? 'active' : ''}`} aria-pressed={tab === 'yaml'}
            onClick={() => setTab('yaml')}
          >
            YAML ({yamlPreview ? 'listo' : 'vacío'})
          </button>
        </div>
      </div>

      {tab === 'visual' ? (
        <>
          <div className="card">
            <Requirements needs={['mergeModels', 'exec']} />
            <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
              <div className="row">
                <select aria-label="Método de fusión"
                  className="select"
                  value={method}
                  onChange={(e) => setMethod(e.target.value as MergeRecipeOptions['method'])}
                >
                  <option value="slerp">SLERP (esférico)</option>
                  <option value="linear">Linear</option>
                  <option value="ties">TIES</option>
                  <option value="dare_ties">DARE-TIES</option>
                  <option value="task_arithmetic">Task Arithmetic</option>
                  <option value="model_stock">Model Stock</option>
                  <option value="passthrough">Frankenmerge (Slices por capa)</option>
                </select>
                <select aria-label="Tipo de dato" className="select" value={dtype} onChange={(e) => setDtype(e.target.value as typeof dtype)}>
                  <option value="bfloat16">bfloat16</option>
                  <option value="float16">float16</option>
                  <option value="float32">float32</option>
                </select>
                <select
                  className="select"
                  value={tokenizerSource}
                  onChange={(e) => setTokenizerSource(e.target.value)}
                  title="Trasplante / alineación de vocabulario (tokensurgeon)"
                >
                  <option value="">Tokenizer: Estándar</option>
                  <option value="union">Tokenizer: union (tokensurgeon)</option>
                  <option value="base">Tokenizer: base</option>
                </select>
              </div>

              <button
                className="btn btn-primary"
                title="Genera la receta YAML de mergekit"
                disabled={!compatibility.ok}
                onClick={() => void handleGenerateYaml()}
              >
                <FileCode2 size={14} /> Compilar
              </button>
            </div>

            {method === 'slerp' && (
              <label className="row" style={{ fontSize: 12, marginBottom: 10 }}>
                t (0 = primer modelo, 1 = segundo):
                <input type="range" min={0} max={1} step={0.05} value={slerpT} onChange={(e) => setSlerpT(Number(e.target.value))} />
                <span className="mono">{slerpT.toFixed(2)}</span>
              </label>
            )}
            {!isFrankenmerge && chosen.length > 0 && (
              <label className="row" style={{ fontSize: 12, marginBottom: 10 }}>
                Modelo base:
                <select className="select" value={base?.id ?? ''} onChange={(e) => setBaseId(e.target.value)}>
                  {chosen.map((m) => (
                    <option key={m.id} value={m.id}>{m.name}</option>
                  ))}
                </select>
              </label>
            )}
            {usesWeights && (
              <div className="row" style={{ marginBottom: 10 }}>
                <label className="row" style={{ fontSize: 12 }}>
                  <input
                    type="checkbox"
                    checked={gradientOn}
                    onChange={(e) => setGradientOn(e.target.checked)}
                  />
                  Usar curva de gradiente interpolado a lo largo de las capas:
                </label>
                {useGradient && (
                  <input
                    aria-label="Valores del gradiente"
                    className="input mono"
                    style={{ width: 170 }}
                    value={gradValues}
                    onChange={(e) => setGradValues(e.target.value)}
                    placeholder="0.2, 0.5, 0.8"
                  />
                )}
                {gradError && <span style={{ fontSize: 11.5, color: 'var(--err, #f87171)' }}>{gradError}</span>}
              </div>
            )}

            {models.length === 0 ? (
              <div className="muted">Importa al menos 2 modelos en Model Hub para armar una fusión.</div>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Incluir</th>
                    <th>Modelo</th>
                    <th>Arquitectura</th>
                    <th>Capas</th>
                    <th>Parámetros</th>
                    {usesWeights && !useGradient && <th>Peso</th>}
                    {isFrankenmerge && <th>Rango Slice [inicio, fin)</th>}
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => {
                    const checked = selectedIds.includes(m.id)
                    const range = sliceRanges[m.id] ?? [0, m.blockCount ?? 32]
                    return (
                      <tr key={m.id}>
                        <td>
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggle(m.id, m.blockCount)}
                            aria-label={`Incluir ${m.name}`}
                          />
                        </td>
                        <td><strong>{m.name}</strong></td>
                        <td>{m.architecture || '—'}</td>
                        <td className="mono">{m.blockCount ?? '—'}</td>
                        <td className="mono">{formatParams(m.paramCount)}</td>
                        {usesWeights && !useGradient && (
                          <td>
                            {!checked ? (
                              <span className="muted">—</span>
                            ) : isReference(m.id) ? (
                              <span className="muted">base</span>
                            ) : (
                              <input
                                className="input"
                                type="number"
                                step="0.05"
                                style={{ width: 80 }}
                                aria-label={`Peso de ${m.name}`}
                                value={weightOf(m.id)}
                                onChange={(e) => setWeights((w) => ({ ...w, [m.id]: Number(e.target.value) }))}
                              />
                            )}
                          </td>
                        )}
                        {isFrankenmerge && (
                          <td>
                            {checked ? (
                              <div className="row" style={{ gap: 4 }}>
                                <input
                                  className="input"
                                  type="number"
                                  style={{ width: 64 }}
                                  value={range[0]}
                                  aria-label={`Primera capa de ${m.name}`}
                                  onChange={(e) =>
                                    setSliceRanges((sr) => ({
                                      ...sr,
                                      [m.id]: [Number(e.target.value), range[1]]
                                    }))
                                  }
                                />
                                <span>→</span>
                                <input
                                  className="input"
                                  type="number"
                                  style={{ width: 64 }}
                                  value={range[1]}
                                  aria-label={`Capa final de ${m.name}`}
                                  onChange={(e) =>
                                    setSliceRanges((sr) => ({
                                      ...sr,
                                      [m.id]: [range[0], Number(e.target.value)]
                                    }))
                                  }
                                />
                              </div>
                            ) : (
                              <span className="muted">—</span>
                            )}
                          </td>
                        )}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}

            <div style={{ marginTop: 10 }}>
              {compatibility.ok ? (
                <div className="banner banner-info">
                  Preflight OK ({chosen.length} modelos compatibles).
                </div>
              ) : (
                <div className="banner banner-warn">
                  <div>
                    {compatibility.reasons.map((r, i) => (
                      <div key={i}>• {r}</div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {compatibility.pending.length > 0 && (
              <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>
                Inspección pendiente: {compatibility.pending.join(', ')}. La compatibilidad de tensores no está verificada.
              </div>
            )}

            <div
              style={{
                height: 255,
                marginTop: 12,
                border: '1px solid var(--border)',
                borderRadius: 8,
                background: 'var(--bg)'
              }}
            >
              <ReactFlow nodes={recipeGraph.nodes} edges={recipeGraph.edges} fitView>
                <Background />
                <Controls />
              </ReactFlow>
            </div>
          </div>
        </>
      ) : (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Receta YAML de mergekit</h3>
            <button
              className="btn btn-primary btn-sm"
              disabled={!yamlPreview || !backends?.capabilities.mergeModels.available}
              onClick={() => void handleRunMergekit()}
            >
              <Play size={13} /> Fusionar
            </button>
          </div>
          <Requirements needs={['mergeModels', 'exec']} />
          {mergeOut && (
            <div className="row" style={{ marginTop: 8, justifyContent: 'space-between' }}>
              <span className="muted" style={{ fontSize: 12 }}>
                Salida: <span className="mono">{mergeOut}</span>
              </span>
              <button className="btn btn-sm" title="Importa la carpeta cuando el job termine" onClick={() => void handleImportMerged()}>
                Importar
              </button>
            </div>
          )}
          <textarea aria-label="Receta YAML"
            className="textarea textarea-mono"
            rows={12}
            style={{ width: '100%', marginTop: 8 }}
            placeholder="Compila primero una receta en la pestaña Visual..."
            value={yamlPreview}
            onChange={(e) => setYamlPreview(e.target.value)}
          />
        </div>
      )}
    </>
  )
}
