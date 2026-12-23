import React, { useEffect, useMemo, useState } from 'react'
import { applyNodeChanges, Background, Controls, ReactFlow, type Edge, type Node, type NodeChange } from '@xyflow/react'
import { Pin, Plus, RefreshCw, Search, Sparkles, Trash2 } from 'lucide-react'
import type {
  CircuitNodeRole,
  KnowledgeEdge,
  KnowledgeNode,
  ObsidianSyncItem
} from '../../../shared/types'
import { EmptyState, ExperimentalBadge, Requirements } from '../components/Common'
import { useAppStore } from '../store'

const SYNC_LABELS: Record<string, string> = {
  in_sync: 'Sincronizada',
  conflict: 'Conflicto',
  modified_local: 'Cambiada aquí',
  modified_vault: 'Cambiada en Obsidian',
  new_in_vault: 'Nueva en Obsidian'
}

const steerText = (n: KnowledgeNode): string =>
  `[Intervención guiada sobre "${n.label}"]: Refuerza o controla explícitamente el comportamiento asociado a ${n.label} (${n.evidence || 'hipótesis activa'}).`

const ROLE_LABELS: Record<CircuitNodeRole, string> = {
  general: 'Concepto / Hipótesis',
  input_token: 'Token entrada',
  induction_head: 'Induction Head',
  attention_sink: 'Attention Sink',
  prev_token_head: 'Prev-Token Head',
  sae_feature: 'Feature SAE',
  mlp_transcoder: 'MLP Transcoder',
  output_logit: 'Logit salida'
}

export function KnowledgeMap(): React.ReactElement {
  const {
    project,
    selectedModelId,
    notify,
    setPropertySelection,
    addEditOperation,
    setActiveSteerPrompt,
    activeSteerPrompt,
    editsDoc,
    removeEditOperation,
    settings,
    setWorkspace
  } = useAppStore()
  const [pinScale, setPinScale] = useState(1.15)

  const [tab, setTab] = useState<'circuits' | 'obsidian'>('circuits')
  const [nodesData, setNodesData] = useState<KnowledgeNode[]>([])
  const [edgesData, setEdgesData] = useState<KnowledgeEdge[]>([])
  const [syncItems, setSyncItems] = useState<ObsidianSyncItem[]>([])
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [filterText, setFilterText] = useState('')
  const [showBuilder, setShowBuilder] = useState(false)

  const [label, setLabel] = useState('')
  const [kind, setKind] = useState<KnowledgeNode['kind']>('hipotesis')
  const [role, setRole] = useState<CircuitNodeRole>('sae_feature')
  const [uncertainty, setUncertainty] = useState<KnowledgeNode['uncertainty']>('media')
  const [evidence, setEvidence] = useState('')
  const [linkedTensor, setLinkedTensor] = useState('')

  const [edgeSource, setEdgeSource] = useState('')
  const [edgeTarget, setEdgeTarget] = useState('')
  const [edgeRelation, setEdgeRelation] = useState('atribuye_a')
  const [edgeWeight, setEdgeWeight] = useState<number>(0.65)

  useEffect(() => {
    if (!project) return
    void window.nf.projectGetKnowledge().then((g) => {
      setNodesData(g.nodes)
      setEdgesData(g.edges)
    })
    void window.nf.obsidianCheckSync().then(setSyncItems)
  }, [project])

  const selectedNode = useMemo(
    () => nodesData.find((n) => n.id === selectedNodeId) ?? null,
    [nodesData, selectedNodeId]
  )

  const rfNodes: Node[] = useMemo(() => {
    const q = filterText.trim().toLowerCase()
    return nodesData.map((n) => {
      const matches =
        !q ||
        n.label.toLowerCase().includes(q) ||
        n.evidence.toLowerCase().includes(q) ||
        n.linkedTensors.some((t) => t.toLowerCase().includes(q))

      const roleTag = n.role && n.role !== 'general' ? ROLE_LABELS[n.role] : n.kind
      return {
        id: n.id,
        position: { x: n.x, y: n.y },
        data: {
          label: `${n.pinnedForSteer ? '[PIN] ' : ''}${n.label}\n[${roleTag} · incert. ${n.uncertainty}]`
        },
        style: {
          background: '#14161b',
          color: '#ededef',
          border: n.pinnedForSteer
            ? '1.5px solid var(--accent)'
            : matches && q
              ? '1.5px solid var(--text)'
              : '1px solid rgba(255,255,255,0.12)',
          opacity: matches ? 1 : 0.35,
          borderRadius: 8,
          width: 200,
          fontSize: 11.5
        }
      }
    })
  }, [nodesData, filterText])

  const rfEdges: Edge[] = useMemo(
    () =>
      edgesData.map((e) => {
        const w = e.weight ?? 0
        const absW = Math.abs(w)
        const stroke = w > 0.05 ? '#34d399' : w < -0.05 ? '#f87171' : '#64748b'
        return {
          id: e.id,
          source: e.source,
          target: e.target,
          label: e.weight !== undefined ? `${e.relation} (${w >= 0 ? '+' : ''}${w.toFixed(2)})` : e.relation,
          style: {
            stroke,
            strokeWidth: Math.max(1.2, 1 + absW * 3),
            strokeDasharray: w < 0 ? '5 3' : undefined
          }
        }
      }),
    [edgesData]
  )

  const persist = async (nextNodes: KnowledgeNode[], nextEdges: KnowledgeEdge[]): Promise<void> => {
    setNodesData(nextNodes)
    setEdgesData(nextEdges)
    if (project) {
      await window.nf.projectSaveKnowledge({ nodes: nextNodes, edges: nextEdges })
    }
  }

  const handleAddNode = async (): Promise<void> => {
    if (!label.trim()) return
    const col =
      role === 'input_token' ? 40 : role === 'output_logit' ? 560 : 290
    const n: KnowledgeNode = {
      id: `node-${Date.now()}`,
      label: label.trim(),
      kind,
      role,
      uncertainty,
      evidence: evidence.trim(),
      linkedTensors: linkedTensor.trim() ? [linkedTensor.trim()] : [],
      x: col + (nodesData.length % 2) * 40,
      y: 50 + (nodesData.length % 5) * 90
    }
    await persist([...nodesData, n], edgesData)
    setLabel('')
    setEvidence('')
    setLinkedTensor('')
    notify('ok', 'Nodo añadido al circuito semántico')
  }

  const handleAddEdge = async (): Promise<void> => {
    if (!edgeSource || !edgeTarget || edgeSource === edgeTarget) return
    const e: KnowledgeEdge = {
      id: `edge-${Date.now()}`,
      source: edgeSource,
      target: edgeTarget,
      relation: edgeRelation || 'atribuye_a',
      weight: edgeWeight
    }
    await persist(nodesData, [...edgesData, e])
  }

  const handlePinToSteer = async (node: KnowledgeNode): Promise<void> => {
    const nextPinned = !node.pinnedForSteer
    const updated = nodesData.map((n) => (n.id === node.id ? { ...n, pinnedForSteer: nextPinned } : n))
    await persist(updated, edgesData)

    const prevOp = editsDoc.operations.find((o) => o.params.sourceNodeId === node.id)
    if (prevOp) await removeEditOperation(prevOp.id)

    if (!nextPinned) {
      if (activeSteerPrompt === steerText(node)) await setActiveSteerPrompt('')
      notify('info', `Desfijado "${node.label}"`)
      return
    }
    await setActiveSteerPrompt(steerText(node))
    const tensor = node.linkedTensors[0]
    if (tensor) {
      await addEditOperation({
        enabled: true,
        kind: 'scale_tensor',
        target: tensor,
        summary: `Pin: escalar ${tensor} ×${pinScale} (${node.label})`,
        params: { scale: pinScale, sourceNodeId: node.id, role: node.role }
      })
    }
    notify('ok', `Fijado "${node.label}": instrucción activa${tensor ? ' y operación en la pila' : ' (sin tensor enlazado: solo instrucción)'}`)
  }

  const handleDeleteNode = async (node: KnowledgeNode): Promise<void> => {
    if (node.pinnedForSteer) await handlePinToSteer(node)
    await persist(
      nodesData.filter((n) => n.id !== node.id),
      edgesData.filter((e) => e.source !== node.id && e.target !== node.id)
    )
    setSelectedNodeId(null)
  }

  // React Flow mantiene su propio estado (medidas, selección, arrastre); los datos se guardan al soltar.
  const [flowNodes, setFlowNodes] = useState<Node[]>([])
  useEffect(() => setFlowNodes(rfNodes), [rfNodes])
  const onNodesChange = (changes: NodeChange[]): void => setFlowNodes((nds) => applyNodeChanges(changes, nds))

  const handleGenerateBrain = async (): Promise<void> => {
    if (!selectedModelId) {
      notify('err', 'Selecciona un modelo en Model Hub primero')
      return
    }
    try {
      const res = await window.nf.obsidianGenerateBrain(selectedModelId)
      const sync = await window.nf.obsidianCheckSync()
      setSyncItems(sync)
      notify('ok', `Bóveda Brain/ generada (${res.filesWritten} notas Markdown)`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleSyncVault = async (): Promise<void> => {
    try {
      const res = await window.nf.obsidianSync()
      const sync = await window.nf.obsidianCheckSync()
      setSyncItems(sync)
      notify(
        res.conflicts.length > 0 ? 'info' : 'ok',
        `Sync: +${res.copiedToVault} exportadas, +${res.pulledFromVault} importadas, ${res.conflicts.length} conflictos`
      )
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  if (!project) {
    return (
      <EmptyState
        title="Circuit & Brain requiere un proyecto .nforge"
        description="Abre o crea un proyecto .nforge desde el menú Proyecto en la barra superior para versionar grafos de atribución y sincronizar con Obsidian."
      />
    )
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <div className="row" style={{ gap: 8 }}>
            <h1 className="workspace-title">Circuit & Brain</h1>
            <ExperimentalBadge label="Hipótesis versionadas" />
          </div>
          <p className="workspace-subtitle">
            Notas manuales: tú creas los nodos y conexiones que quieras recordar. No es un análisis automático del modelo.
          </p>
        </div>

        <div className="seg-tabs">
          <button
            className={`seg-tab ${tab === 'circuits' ? 'active' : ''}`} aria-pressed={tab === 'circuits'}
            onClick={() => setTab('circuits')}
          >
            Circuitos
          </button>
          <button
            className={`seg-tab ${tab === 'obsidian' ? 'active' : ''}`} aria-pressed={tab === 'obsidian'}
            onClick={() => setTab('obsidian')}
          >
            Bóveda ({syncItems.length})
          </button>
        </div>
      </div>

      {tab === 'circuits' ? (
        <div className="card" style={{ padding: 12 }}>
          <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
            <div className="row">
              <Search size={13} className="muted" />
              <input aria-label="Buscar en el mapa"
                className="input"
                style={{ minWidth: 250 }}
                placeholder="Buscar feature, head, hipótesis o tensor..."
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
              />
            </div>
            <button className="btn btn-sm btn-primary" onClick={() => setShowBuilder(!showBuilder)}>
              <Plus size={13} /> {showBuilder ? 'Ocultar' : 'Añadir'}
            </button>
          </div>

          {showBuilder && (
            <div className="card-subtle" style={{ marginBottom: 10 }}>
              <div className="grid-3" style={{ marginBottom: 8 }}>
                <input aria-label="Nombre del nodo"
                  className="input"
                  placeholder="Nombre (ej. Head L8H4 inducción)"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                />
                <select aria-label="Función en el circuito" className="select" value={role} onChange={(e) => setRole(e.target.value as CircuitNodeRole)}>
                  {Object.entries(ROLE_LABELS).map(([k, v]) => (
                    <option key={k} value={k}>
                      Rol: {v}
                    </option>
                  ))}
                </select>
                <div className="row">
                  <select aria-label="Tipo de nodo" className="select" value={kind} onChange={(e) => setKind(e.target.value as KnowledgeNode['kind'])}>
                    <option value="hipotesis">Hipótesis</option>
                    <option value="observable">Observable</option>
                    <option value="operacion_propuesta">Operación propuesta</option>
                    <option value="memoria_externa">Memoria externa</option>
                  </select>
                  <select aria-label="Incertidumbre"
                    className="select"
                    value={uncertainty}
                    onChange={(e) => setUncertainty(e.target.value as KnowledgeNode['uncertainty'])}
                  >
                    <option value="baja">Incert. baja</option>
                    <option value="media">Incert. media</option>
                    <option value="alta">Incert. alta</option>
                  </select>
                </div>
              </div>
              <div className="row">
                <input aria-label="Evidencia o nota"
                  className="input"
                  style={{ flex: 1 }}
                  placeholder="Evidencia observada o nota..."
                  value={evidence}
                  onChange={(e) => setEvidence(e.target.value)}
                />
                <input aria-label="Tensor enlazado"
                  className="input"
                  placeholder="Tensor (ej. blk.8.attn_q.weight)"
                  value={linkedTensor}
                  onChange={(e) => setLinkedTensor(e.target.value)}
                />
                <button className="btn btn-primary btn-sm" onClick={() => void handleAddNode()}>
                  Crear nodo
                </button>
              </div>

            </div>
          )}

              {nodesData.length >= 2 && (
                <div className="row" style={{ marginBottom: 10 }}>
                  <select aria-label="Nodo de origen" className="select" value={edgeSource} onChange={(e) => setEdgeSource(e.target.value)}>
                    <option value="">Nodo origen...</option>
                    {nodesData.map((n) => (
                      <option key={n.id} value={n.id}>
                        {n.label}
                      </option>
                    ))}
                  </select>
                  <input aria-label="Relación"
                    className="input"
                    style={{ width: 130 }}
                    value={edgeRelation}
                    onChange={(e) => setEdgeRelation(e.target.value)}
                    placeholder="Relación"
                  />
                  <label className="row" style={{ fontSize: 11.5 }}>
                    Peso (-1..+1):
                    <input
                      className="input"
                      type="number"
                      step="0.1"
                      min={-1}
                      max={1}
                      style={{ width: 70 }}
                      value={edgeWeight}
                      onChange={(e) => setEdgeWeight(Number(e.target.value))}
                    />
                  </label>
                  <select aria-label="Nodo de destino" className="select" value={edgeTarget} onChange={(e) => setEdgeTarget(e.target.value)}>
                    <option value="">Nodo destino...</option>
                    {nodesData.map((n) => (
                      <option key={n.id} value={n.id}>
                        {n.label}
                      </option>
                    ))}
                  </select>
                  <button className="btn btn-sm" onClick={() => void handleAddEdge()}>
                    Conectar
                  </button>
                </div>
              )}

          {nodesData.length === 0 && (
            <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
              1 Crea nodos · 2 Conéctalos · 3 Fija uno para probarlo
            </div>
          )}

          <div style={{ height: 390, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)' }}>
            <ReactFlow
              nodes={flowNodes}
              edges={rfEdges}
              fitView
              nodesConnectable={false}
              onNodesChange={onNodesChange}
              onNodeDragStop={(_e, node) =>
                void persist(
                  nodesData.map((n) => (n.id === node.id ? { ...n, x: node.position.x, y: node.position.y } : n)),
                  edgesData
                )
              }
              onNodeClick={(_e, node) => {
                setSelectedNodeId(node.id)
                const found = nodesData.find((n) => n.id === node.id)
                if (found) {
                  setPropertySelection(
                    {
                      title: found.label,
                      subtitle: `${ROLE_LABELS[found.role || 'general']} · incert. ${found.uncertainty}`,
                      fields: [
                        { label: 'Tipo', value: found.kind },
                        { label: 'Evidencia', value: found.evidence || 'Sin evidencia' },
                        { label: 'Tensores', value: found.linkedTensors.join(', ') || 'Ninguno' }
                      ]
                    },
                    true
                  )
                }
              }}
            >
              <Background />
              <Controls />
            </ReactFlow>
          </div>

          {selectedNode && (
            <div className="card-subtle" style={{ marginTop: 10 }}>
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <div>
                  <strong>{selectedNode.label}</strong>
                  <span className="muted" style={{ marginLeft: 8 }}>
                    {ROLE_LABELS[selectedNode.role || 'general']} ·{' '}
                    {selectedNode.evidence || 'Sin evidencia adjunta'}
                  </span>
                </div>
                <div className="row">
                  <button
                    className={`btn btn-sm ${selectedNode.pinnedForSteer ? 'btn-primary' : ''}`}
                    onClick={() => void handlePinToSteer(selectedNode)}
                  >
                    <Pin size={12} />{' '}
                    {selectedNode.pinnedForSteer ? 'Fijado' : 'Fijar'}
                  </button>
                  {selectedNode.linkedTensors.length > 0 && (
                    <input
                      className="input"
                      type="number"
                      step="0.05"
                      style={{ width: 70 }}
                      value={pinScale}
                      onChange={(e) => setPinScale(Number(e.target.value))}
                      title="Escala aplicada al tensor enlazado al fijar"
                    />
                  )}
                  <button
                    className="btn btn-sm btn-ghost"
                    onClick={() => setWorkspace('test-arena')}
                    title="Abre Test Arena"
                  >
                    <Sparkles size={12} /> Probar
                  </button>
                  <button
                    className="btn btn-sm btn-ghost"
                    onClick={() => void handleDeleteNode(selectedNode)}
                    title="Eliminar nodo y sus conexiones"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Sincronización bidireccional con Obsidian (Brain/)</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Los enlaces <code className="mono">[[concepto]]</code> organizan hipótesis; editar una nota no altera pesos sin aprobación explícita.
              </div>
            </div>
            <div className="row">
              <button
                className="btn btn-primary btn-sm"
                disabled={!selectedModelId}
                title="Escribe las notas Markdown del modelo activo"
                onClick={() => void handleGenerateBrain()}
              >
                Generar
              </button>
              <button className="btn btn-sm" onClick={() => void handleSyncVault()}>
                <RefreshCw size={12} /> Sincronizar
              </button>
            </div>
          </div>

          <Requirements needs={['model']} />
          {!settings?.externalObsidianVault && (
            <div className="callout callout-warn" style={{ marginBottom: 10 }}>
              <div className="row" style={{ justifyContent: 'space-between', width: '100%' }}>
                <span>Falta elegir tu bóveda de Obsidian para sincronizar.</span>
                <button className="btn btn-sm" onClick={() => setWorkspace('settings')}>Ajustes</button>
              </div>
            </div>
          )}
          {syncItems.length === 0 ? (
            <div className="muted">
              Pulsa «Generar» para crear las notas Markdown estructuradas del modelo activo.
            </div>
          ) : (
            <table className="table">
              <thead>
                <tr>
                  <th>Nota Markdown</th>
                  <th>Estado</th>
                </tr>
              </thead>
              <tbody>
                {syncItems.slice(0, 40).map((it) => (
                  <tr key={it.relativePath}>
                    <td className="mono">{it.relativePath}</td>
                    <td>
                      <span
                        className={`pill ${
                          it.status === 'conflict'
                            ? 'pill-err'
                            : it.status === 'in_sync'
                              ? 'pill-ok'
                              : 'pill-warn'
                        }`}
                      >
                        {SYNC_LABELS[it.status] ?? it.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {syncItems.length > 40 && (
            <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>+{syncItems.length - 40} más</div>
          )}
        </div>
      )}
    </>
  )
}
