import React, { useEffect, useMemo, useState } from 'react'
import { Background, Controls, ReactFlow, type Edge, type Node } from '@xyflow/react'
import { GitCompare, Layers, Scissors, Search, Sliders } from 'lucide-react'
import type { AblationAnalysisResult, ModelInspection, TensorInfo } from '../../../shared/types'
import { EmptyState, formatBytes, formatParams, Requirements } from '../components/Common'
import { useAppStore } from '../store'

type BlockDiffState = 'none' | 'identical' | 'dtype_changed' | 'structural_diff'

function compareTensorSets(base: TensorInfo[], other?: TensorInfo[]): BlockDiffState {
  if (!other) return 'none'
  if (base.length !== other.length) return 'structural_diff'
  const otherMap = new Map(other.map((t) => [t.name, t]))
  let dtypeChanged = false
  for (const t of base) {
    const match = otherMap.get(t.name)
    if (!match) return 'structural_diff'
    if (t.dims.join('x') !== match.dims.join('x')) return 'structural_diff'
    if (t.dtype !== match.dtype) dtypeChanged = true
  }
  return dtypeChanged ? 'dtype_changed' : 'identical'
}

function nodeColors(
  defaultBg: string,
  defaultBorder: string,
  diff: BlockDiffState,
  highlighted: boolean
): React.CSSProperties {
  if (highlighted) {
    return {
      background: '#181a20',
      border: '1.5px solid var(--accent)',
      boxShadow: '0 0 0 2px rgba(142, 154, 208, 0.22)'
    }
  }
  if (diff === 'identical') return { background: '#14161b', border: '1px solid rgba(52, 211, 153, 0.55)' }
  if (diff === 'dtype_changed') return { background: '#14161b', border: '1px solid rgba(234, 179, 8, 0.55)' }
  if (diff === 'structural_diff') return { background: '#14161b', border: '1px solid rgba(248, 113, 113, 0.6)' }
  return { background: defaultBg, border: `1px solid ${defaultBorder}` }
}

function partitionTensors(tensors: TensorInfo[]): {
  embed: TensorInfo[]
  output: TensorInfo[]
  layers: Map<number, TensorInfo[]>
} {
  const embed: TensorInfo[] = []
  const output: TensorInfo[] = []
  const layers = new Map<number, TensorInfo[]>()

  for (const t of tensors) {
    const m = t.name.match(/(?:blk|layers|h)\.(\d+)\./)
    if (m) {
      const idx = Number(m[1])
      if (!layers.has(idx)) layers.set(idx, [])
      layers.get(idx)!.push(t)
    } else if (t.name.includes('emb') || t.name.includes('wte')) {
      embed.push(t)
    } else {
      output.push(t)
    }
  }
  return { embed, output, layers }
}

function commonPrefix(names: string[]): string {
  if (names.length === 0) return ''
  const parts = names.map((n) => n.split('.'))
  const out: string[] = []
  for (let i = 0; i < parts[0].length; i++) {
    const seg = parts[0][i]
    if (parts.every((p) => p[i] === seg && i < p.length - 1)) out.push(seg)
    else break
  }
  return out.join('.')
}

function buildArchitectureGraph(opts: {
  inspection: ModelInspection
  compareInspection?: ModelInspection
  expandedGroups: Set<number>
  drilledLayers: Set<number>
  searchQuery: string
}): {
  nodes: Node[]
  edges: Edge[]
  layerMap: Map<string, TensorInfo[]>
  diffSummary: { identical: number; dtypeChanged: number; structuralDiff: number }
} {
  const basePart = partitionTensors(opts.inspection.tensors)
  const cmpPart = opts.compareInspection ? partitionTensors(opts.compareInspection.tensors) : null
  const q = opts.searchQuery.trim().toLowerCase()

  const sortedLayerNums = [...basePart.layers.keys()].sort((a, b) => a - b)
  const nodes: Node[] = []
  const edges: Edge[] = []
  const layerMap = new Map<string, TensorInfo[]>()
  const diffSummary = { identical: 0, dtypeChanged: 0, structuralDiff: 0 }

  const trackDiff = (d: BlockDiffState): void => {
    if (d === 'identical') diffSummary.identical++
    else if (d === 'dtype_changed') diffSummary.dtypeChanged++
    else if (d === 'structural_diff') diffSummary.structuralDiff++
  }

  const matchesSearch = (list: TensorInfo[], label: string): boolean => {
    if (!q) return false
    if (label.toLowerCase().includes(q)) return true
    return list.some((t) => t.name.toLowerCase().includes(q))
  }

  const embDiff = cmpPart ? compareTensorSets(basePart.embed, cmpPart.embed) : 'none'
  trackDiff(embDiff)
  nodes.push({
    id: 'embed',
    position: { x: 30, y: 130 },
    data: { label: `Embeddings\n(${basePart.embed.length} tensores)` },
    style: {
      ...nodeColors('#14161b', 'rgba(255,255,255,0.16)', embDiff, matchesSearch(basePart.embed, 'embed')),
      color: '#ededef',
      borderRadius: 8,
      width: 155,
      fontSize: 12
    }
  })
  layerMap.set('embed', basePart.embed)

  let prevId = 'embed'
  let xCursor = 230

  const addLayerNode = (idx: number): void => {
    const id = `layer-${idx}`
    const ts = basePart.layers.get(idx) ?? []
    const cmpTs = cmpPart?.layers.get(idx)
    const d = cmpPart ? compareTensorSets(ts, cmpTs) : 'none'
    trackDiff(d)

    const attnTs = ts.filter((x) => /attn|self_attn|q_proj|k_proj|v_proj|o_proj/i.test(x.name))
    const moeTs = ts.filter((x) => /exp|moe|router/i.test(x.name))
    const ffnTs = ts.filter(
      (x) => /ffn|mlp|gate|up_proj|down_proj/i.test(x.name) && !moeTs.includes(x)
    )
    const normTs = ts.filter((x) => /norm/i.test(x.name))

    const tags = [attnTs.length ? 'Attn' : '', ffnTs.length ? 'FFN' : '', moeTs.length ? 'MoE' : '']
      .filter(Boolean)
      .join('·')
    const isDrilled = opts.drilledLayers.has(idx)

    nodes.push({
      id,
      position: { x: xCursor, y: 130 },
      data: { label: `Capa ${idx} ${isDrilled ? '▾' : '▸'}\n${tags || 'Bloque'} (${ts.length})` },
      style: {
        ...nodeColors('#14161b', 'rgba(255,255,255,0.12)', d, matchesSearch(ts, `capa ${idx} blk.${idx}`)),
        color: '#ededef',
        borderRadius: 8,
        width: 152,
        fontSize: 12
      }
    })
    layerMap.set(id, ts)
    edges.push({ id: `e-${prevId}-${id}`, source: prevId, target: id })

    if (isDrilled) {
      const subBlocks: { key: string; title: string; list: TensorInfo[]; color: string }[] = [
        {
          key: 'attn',
          title: `Atención${
            opts.inspection.headCount
              ? ` (${opts.inspection.headCount}H / ${opts.inspection.headCountKv ?? opts.inspection.headCount}KV)`
              : ''
          }`,
          list: attnTs,
          color: '#38bdf8'
        },
        { key: 'ffn', title: 'MLP / SwiGLU', list: ffnTs, color: '#34d399' },
        { key: 'moe', title: 'Expertos MoE', list: moeTs, color: '#a78bfa' },
        { key: 'norm', title: 'Normalización', list: normTs, color: '#94a3b8' }
      ].filter((b) => b.list.length > 0)

      subBlocks.forEach((sb, sIdx) => {
        const subId = `sub-${idx}-${sb.key}`
        nodes.push({
          id: subId,
          position: { x: xCursor, y: 235 + sIdx * 82 },
          data: { label: `${sb.title}\n(${sb.list.length} tensores)` },
          style: {
            ...nodeColors('#111826', sb.color, 'none', matchesSearch(sb.list, sb.title)),
            color: '#e6edf5',
            borderRadius: 8,
            width: 152,
            fontSize: 11
          }
        })
        layerMap.set(subId, sb.list)
        edges.push({
          id: `e-${id}-${subId}`,
          source: id,
          target: subId,
          style: { strokeDasharray: '4 3' }
        })
      })
    }

    prevId = id
    xCursor += 188
  }

  if (sortedLayerNums.length > 20) {
    for (let g = 0; g < sortedLayerNums.length; g += 8) {
      const slice = sortedLayerNums.slice(g, g + 8)
      const groupStart = slice[0]
      const groupEnd = slice[slice.length - 1]
      const combined = slice.flatMap((idx) => basePart.layers.get(idx) ?? [])
      const autoExpandBySearch = q.length >= 2 && matchesSearch(combined, '')

      if (opts.expandedGroups.has(groupStart) || autoExpandBySearch) {
        for (const idx of slice) addLayerNode(idx)
      } else {
        const gid = `group-${groupStart}`
        const cmpCombined = cmpPart
          ? slice.flatMap((idx) => cmpPart.layers.get(idx) ?? [])
          : undefined
        const d = cmpPart ? compareTensorSets(combined, cmpCombined) : 'none'
        trackDiff(d)

        nodes.push({
          id: gid,
          position: { x: xCursor, y: 130 },
          data: { label: `Capas ${groupStart}..${groupEnd} ▸\n(${combined.length} tensores)` },
          style: {
            ...nodeColors('#211d42', '#a78bfa', d, false),
            color: '#e6edf5',
            borderRadius: 9,
            width: 168,
            fontSize: 12
          }
        })
        layerMap.set(gid, combined)
        edges.push({ id: `e-${prevId}-${gid}`, source: prevId, target: gid })
        prevId = gid
        xCursor += 205
      }
    }
  } else {
    for (const idx of sortedLayerNums) addLayerNode(idx)
  }

  const outDiff = cmpPart ? compareTensorSets(basePart.output, cmpPart.output) : 'none'
  trackDiff(outDiff)
  nodes.push({
    id: 'output',
    position: { x: xCursor, y: 130 },
    data: { label: `Output / LM Head\n(${basePart.output.length} tensores)` },
    style: {
      ...nodeColors('#123124', '#34d399', outDiff, matchesSearch(basePart.output, 'output lm_head')),
      color: '#e6edf5',
      borderRadius: 9,
      width: 160,
      fontSize: 12
    }
  })
  layerMap.set('output', basePart.output)
  edges.push({ id: `e-${prevId}-output`, source: prevId, target: 'output' })

  return { nodes, edges, layerMap, diffSummary }
}

export function ArchitectureStudio(): React.ReactElement {
  const {
    models,
    selectedModelId,
    comparisonModelId,
    setComparisonModelId,
    inspections,
    setPropertySelection,
    addEditOperation,
    setWorkspace,
    project,
    refreshProjectData,
    notify
  } = useAppStore()

  const [tab, setTab] = useState<'graph' | 'config'>('graph')
  const [searchQuery, setSearchQuery] = useState('')
  const [expandedGroups, setExpandedGroups] = useState<Set<number>>(new Set())
  const [drilledLayers, setDrilledLayers] = useState<Set<number>>(new Set())
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [ablationResult, setAblationResult] = useState<AblationAnalysisResult | null>(null)
  const [configDraft, setConfigDraft] = useState('')

  const model = models.find((m) => m.id === selectedModelId) ?? null
  const inspection = selectedModelId ? inspections[selectedModelId] : undefined
  const compareModel = models.find((m) => m.id === comparisonModelId) ?? null
  const compareInspection = comparisonModelId ? inspections[comparisonModelId] : undefined

  useEffect(() => {
    setSelectedNodeId(null)
    setAblationResult(null)
    if (inspection) {
      setConfigDraft(
        JSON.stringify(
          {
            architecture: inspection.architecture,
            contextLength: inspection.contextLength,
            blockCount: inspection.blockCount,
            embeddingLength: inspection.embeddingLength,
            headCount: inspection.headCount,
            headCountKv: inspection.headCountKv,
            vocabSize: inspection.vocabSize
          },
          null,
          2
        )
      )
    }
  }, [selectedModelId, inspection])

  // Auto-drill individual layer if search matches a specific layer index
  useEffect(() => {
    const m = searchQuery.trim().match(/(?:blk|layers|h|capa)\.?[\s-]*(\d+)/i)
    if (m) {
      const idx = Number(m[1])
      setDrilledLayers((prev) => new Set([...prev, idx]))
    }
  }, [searchQuery])

  const graph = useMemo(() => {
    if (!inspection) return null
    return buildArchitectureGraph({
      inspection,
      compareInspection,
      expandedGroups,
      drilledLayers,
      searchQuery
    })
  }, [inspection, compareInspection, expandedGroups, drilledLayers, searchQuery])

  const selectedNodeTensors = useMemo(() => {
    if (!graph || !selectedNodeId) return []
    return graph.layerMap.get(selectedNodeId) ?? []
  }, [graph, selectedNodeId])

  const handleRunAblationCheck = async (): Promise<void> => {
    if (!selectedNodeId || selectedNodeTensors.length === 0) return
    try {
      const res = await window.nf.analyzeAblation({
        tensors: selectedNodeTensors,
        targetId: selectedNodeId,
        targetLabel: selectedNodeId
      })
      setAblationResult(res)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleQueueBlockIntervention = async (kind: 'ablate_component' | 'scale_tensor', scale: number): Promise<void> => {
    if (!selectedNodeId || selectedNodeTensors.length === 0) return
    const names = selectedNodeTensors.map((t) => t.name)
    const prefix = commonPrefix(names)
    await addEditOperation({
      enabled: true,
      kind,
      target: names.length === 1 ? names[0] : prefix || names[0],
      summary:
        kind === 'ablate_component'
          ? `Ablar bloque ${selectedNodeId} (${selectedNodeTensors.length} tensores)`
          : `Escalar bloque ${selectedNodeId} ×${scale}`,
      params: { scale, nodeId: selectedNodeId, tensorCount: names.length, tensors: names }
    })
    notify('ok', `Intervención añadida a edits.json (${selectedNodeId})`)
  }

  const handleSaveConfigProposal = async (): Promise<void> => {
    if (!project) {
      notify('err', 'Abre o crea un proyecto .nforge para registrar propuestas de revisión.')
      return
    }
    try {
      const parsed = JSON.parse(configDraft) as Record<string, unknown>
      await window.nf.projectCreateRevision({
        operation: 'config.proposal',
        summary: `Propuesta de configuración para ${model?.name}`,
        data: parsed,
        status: 'awaiting_approval'
      })
      await refreshProjectData()
      notify('ok', 'Propuesta guardada como revisión pendiente.')
    } catch (err) {
      notify('err', `JSON inválido: ${(err as Error).message}`)
    }
  }

  if (!model) {
    return (
      <EmptyState
        title="Selecciona un modelo para explorar su arquitectura"
        description="Importa o elige un modelo GGUF o SafeTensors en Model Hub para navegar su grafo jerárquico, comparar pesos y analizar ablaciones."
      />
    )
  }
  if (!inspection || !graph) {
    return (
      <EmptyState
        title={model.inspectionError ? 'Inspección no disponible' : 'Cargando inspección…'}
        description={model.inspectionError || `Leyendo la estructura de ${model.name}.`}
      />
    )
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h2 className="workspace-title">Architecture Studio</h2>
          <p className="workspace-subtitle">
            {model.name} · {inspection.tensorCount} tensores · {inspection.blockCount ?? '?'} capas (clic en capa para desglosar Atención/MLP/MoE)
          </p>
        </div>

        <div className="seg-tabs">
          <button className={`seg-tab ${tab === 'graph' ? 'active' : ''}`} aria-pressed={tab === 'graph'} onClick={() => setTab('graph')}>
            Grafo
          </button>
          <button className={`seg-tab ${tab === 'config' ? 'active' : ''}`} aria-pressed={tab === 'config'} onClick={() => setTab('config')}>
            Propuesta
          </button>
        </div>
      </div>

      <Requirements needs={['model']} />

      {tab === 'graph' ? (
        <>
          <div className="card" style={{ padding: 12 }}>
            <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
              <div className="row">
                <div className="row" style={{ position: 'relative' }}>
                  <Search size={13} style={{ color: 'var(--text-muted)' }} />
                  <input aria-label="Buscar tensor o capa"
                    className="input"
                    style={{ minWidth: 230 }}
                    placeholder="Buscar tensor o capa (auto-expande)..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                </div>

                {(expandedGroups.size > 0 || drilledLayers.size > 0) && (
                  <button
                    className="btn btn-sm btn-ghost"
                    onClick={() => {
                      setExpandedGroups(new Set())
                      setDrilledLayers(new Set())
                    }}
                  >
                    <Layers size={13} /> Compactar
                  </button>
                )}
              </div>

              <div className="row">
                <GitCompare size={14} className="muted" />
                <select
                  className="select"
                  value={comparisonModelId || ''}
                  onChange={(e) => setComparisonModelId(e.target.value || null)}
                  aria-label="Comparar modelo en grafo"
                >
                  <option value="">Diff visual: Sin comparar</option>
                  {models
                    .filter((m) => m.id !== model.id)
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        Comparar vs {m.name}
                      </option>
                    ))}
                </select>
              </div>
            </div>

            <div className="muted" style={{ fontSize: 11.5, marginBottom: 8 }}>
              Diff de bloques:{' '}
              <span style={{ color: 'rgb(52, 211, 153)' }}>verde = idéntico</span> ·{' '}
              <span style={{ color: 'rgb(234, 179, 8)' }}>ámbar = dtype distinto</span> ·{' '}
              <span style={{ color: 'rgb(248, 113, 113)' }}>rojo = estructura distinta</span>. Solo tiene sentido entre
              modelos del mismo formato.
            </div>

            {compareModel && (
              <div className="row" style={{ marginBottom: 10, fontSize: 11.5 }}>
                <span className="pill pill-ok">{graph.diffSummary.identical} bloques idénticos</span>
                <span className="pill pill-warn">{graph.diffSummary.dtypeChanged} quant/dtype distinto</span>
                <span className="pill pill-err">{graph.diffSummary.structuralDiff} estructura distinta</span>
                <span className="muted">
                  Δ tamaño: {formatBytes(Math.abs(compareModel.totalBytes - model.totalBytes))} (
                  {compareModel.totalBytes >= model.totalBytes ? '+' : '-'})
                </span>
              </div>
            )}

            <div style={{ height: 410, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)' }}>
              <ReactFlow
                nodes={graph.nodes}
                edges={graph.edges}
                fitView
                onNodeClick={(_e, node) => {
                  setSelectedNodeId(node.id)
                  setAblationResult(null)
                  if (node.id.startsWith('group-')) {
                    const start = Number(node.id.replace('group-', ''))
                    setExpandedGroups((prev) => new Set([...prev, start]))
                  } else if (node.id.startsWith('layer-')) {
                    const idx = Number(node.id.replace('layer-', ''))
                    setDrilledLayers((prev) => {
                      const next = new Set(prev)
                      if (next.has(idx)) next.delete(idx)
                      else next.add(idx)
                      return next
                    })
                  }
                  const list = graph.layerMap.get(node.id) ?? []
                  setPropertySelection(
                    {
                      title: String(node.data.label).replace('\n', ' · '),
                      subtitle: `${list.length} tensores en este bloque`,
                      fields: [
                        ...list.slice(0, 16).map((t) => ({
                          label: t.name,
                          value: `[${t.dims.join('×')}] ${t.dtype}`
                        })),
                        ...(list.length > 16 ? [{ label: `…y ${list.length - 16} más`, value: '' }] : [])
                      ]
                    },
                    true
                  )
                }}
              >
                <Background />
                <Controls />
              </ReactFlow>
            </div>

            {selectedNodeId && selectedNodeTensors.length > 0 && (
              <div className="card-subtle" style={{ marginTop: 10 }}>
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <div>
                    <strong>Nodo seleccionado: {selectedNodeId}</strong>
                    <span className="muted" style={{ marginLeft: 8 }}>
                      {selectedNodeTensors.length} tensores ·{' '}
                      {formatParams(selectedNodeTensors.reduce((a, t) => a + t.nElements, 0))} params ·{' '}
                      {formatBytes(selectedNodeTensors.reduce((a, t) => a + t.byteSize, 0))}
                    </span>
                  </div>
                  <div className="row">
                    <button
                      className="btn btn-sm"
                      title="Estimación por nombres de tensores; no mide calidad."
                      onClick={() => void handleRunAblationCheck()}
                    >
                      <Scissors size={12} /> Análisis
                    </button>
                    <button
                      className="btn btn-sm"
                      onClick={() => void handleQueueBlockIntervention('scale_tensor', 0.85)}
                    >
                      <Sliders size={12} /> ×0.85
                    </button>
                    <button
                      className="btn btn-sm btn-danger"
                      onClick={() => void handleQueueBlockIntervention('ablate_component', 0)}
                    >
                      Ablar
                    </button>
                    <button
                      className="btn btn-sm btn-ghost"
                      onClick={() => setWorkspace('neural-editor')}
                    >
                      Pila
                    </button>
                  </div>
                </div>

                <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>
                  Análisis estático: estimación por nombres de tensores; no mide calidad.
                </div>

                {ablationResult && (
                  <div
                    className={`banner ${
                      ablationResult.verdict === 'breaks_model'
                        ? 'banner-err'
                        : ablationResult.verdict === 'prunable_candidate'
                          ? 'banner-info'
                          : 'banner-warn'
                    }`}
                    style={{ marginTop: 8 }}
                  >
                    <div>
                      <strong>
                        Análisis estático:{' '}
                        {ablationResult.verdict === 'breaks_model'
                          ? 'ROMPE PROYECCIÓN (crítico)'
                          : ablationResult.verdict === 'prunable_candidate'
                            ? 'CANDIDATO VIABLE A PODA / MÁSCARA'
                            : 'RIESGO MEDIO (requiere reajuste)'}
                      </strong>{' '}
                      — Ahorro potencial: {formatParams(ablationResult.paramDelta)} params (
                      {formatBytes(ablationResult.byteDelta)}). {ablationResult.rationale}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Propuesta (no se aplica al modelo)</h3>
            <button
              className="btn btn-primary btn-sm"
              disabled={!project}
              title={project ? 'Guarda la propuesta como revisión pendiente' : 'Abre un proyecto .nforge'}
              onClick={() => void handleSaveConfigProposal()}
            >
              Guardar
            </button>
          </div>
          <textarea aria-label="Configuración del modelo"
            className="textarea textarea-mono"
            rows={12}
            style={{ width: '100%' }}
            value={configDraft}
            onChange={(e) => setConfigDraft(e.target.value)}
          />
        </div>
      )}
    </>
  )
}
