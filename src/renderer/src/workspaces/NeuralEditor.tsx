import React, { useEffect, useState } from 'react'
import { Camera, FlaskConical, Flame, Plus, Redo2, RotateCcw, Trash2, Undo2 } from 'lucide-react'
import { ExperimentalBadge, Requirements } from '../components/Common'
import { useAppStore } from '../store'

export function NeuralEditor(): React.ReactElement {
  const {
    models,
    selectedModelId,
    inspections,
    backends,
    project,
    editsDoc,
    editsHistoryPast,
    editsHistoryFuture,
    activeSteerPrompt,
    setActiveSteerPrompt,
    addEditOperation,
    toggleEditOperation,
    removeEditOperation,
    undoEditOperation,
    redoEditOperation,
    createEditsSnapshot,
    restoreEditsSnapshot,
    setWorkspace,
    setArenaMode,
    refreshProjectData,
    notify
  } = useAppStore()

  const selectedModel = models.find((m) => m.id === selectedModelId) ?? null
  const tensorNames = (selectedModelId ? inspections[selectedModelId]?.tensors : undefined)?.map((t) => t.name) ?? []
  const canBake = selectedModel?.format === 'safetensors' && selectedModel.source === 'local-file'
  const isCancel = (err: unknown): boolean => /cancelad/i.test((err as Error)?.message ?? '')
  const [mode, setMode] = useState<'steer' | 'stack' | 'factual'>('steer')

  // Mode 1: Ephemeral Steering + Ollama derived
  const [steerDraft, setSteerDraft] = useState(activeSteerPrompt)
  const [baseOllamaModel, setBaseOllamaModel] = useState('')
  const [newOllamaName, setNewOllamaName] = useState('')
  const [temperature, setTemperature] = useState(0.2)

  // Mode 2: edits.json stack quick add + snapshots + bake
  const [opKind, setOpKind] = useState<'scale_tensor' | 'ablate_component'>('scale_tensor')
  const [opTarget, setOpTarget] = useState('')
  const [opScale, setOpScale] = useState(0.85)
  const [snapshotName, setSnapshotName] = useState('')
  const [bakeScript, setBakeScript] = useState('')

  // Mode 3: Factual & LoRA spec (EasyEdit / KnowEdit style)
  const [factPrompt, setFactPrompt] = useState('El puerto principal de Asteria es')
  const [oldTarget, setOldTarget] = useState('Puerto Gris')
  const [newTarget, setNewTarget] = useState('Puerto Coral')
  const [paraphrases, setParaphrases] = useState('¿Cómo se llama el puerto principal de Asteria?')
  const [localityPrompts, setLocalityPrompts] = useState('La capital de Francia es París.')
  const [loraRank, setLoraRank] = useState(16)
  const [loraAlpha, setLoraAlpha] = useState(32)

  const editsKey = JSON.stringify(editsDoc.operations)
  useEffect(() => {
    setBakeScript('')
  }, [editsKey, selectedModelId])

  const handleApplyEphemeralSteer = async (): Promise<void> => {
    await setActiveSteerPrompt(steerDraft)
    notify(
      'ok',
      steerDraft.trim()
        ? 'Steering efímero activado en Test Arena y API Local (sin tocar pesos)'
        : 'Steering efímero desactivado'
    )
  }

  const handleCompareAb = async (): Promise<void> => {
    if (steerDraft.trim() && steerDraft.trim() !== activeSteerPrompt.trim()) await handleApplyEphemeralSteer()
    setArenaMode('ab')
    setWorkspace('test-arena')
  }

  const handleCreateDerivedOllama = async (): Promise<void> => {
    const from = baseOllamaModel.trim() || selectedModel?.ollamaRef || ''
    if (!from || !newOllamaName.trim()) {
      notify('err', 'Indica el modelo Ollama base y un nombre nuevo para el derivado')
      return
    }
    try {
      await window.nf.ollamaCreateModel({
        model: newOllamaName.trim(),
        from,
        system: steerDraft.trim() || undefined,
        parameters: { temperature }
      })
      notify('info', `Creando "${newOllamaName}" en Ollama (original intacto)`)
    } catch (err) {
      if (!isCancel(err)) notify('err', (err as Error).message)
    }
  }

  const handleQuickAddStackOp = async (): Promise<void> => {
    if (!opTarget.trim()) return
    const scale = opKind === 'ablate_component' ? 0 : opScale
    await addEditOperation({
      enabled: true,
      kind: opKind,
      target: opTarget.trim(),
      summary:
        opKind === 'ablate_component'
          ? `Ablar ${opTarget.trim()} (×0)`
          : `Escalar ${opTarget.trim()} ×${scale}`,
      params: { scale }
    })
    notify('ok', 'Operación añadida a la pila edits.json')
  }

  const handleGenerateBakeScript = async (): Promise<void> => {
    if (!selectedModel) {
      notify('err', 'Selecciona un modelo base primero')
      return
    }
    const picked = await window.nf.saveFile({
      title: 'Elegir ruta para el NUEVO archivo .safetensors horneado',
      defaultPath: `${selectedModel.name.replace(/\.safetensors$/i, '')}-edited.safetensors`
    })
    if (!picked) return
    const outPath = /\.safetensors$/i.test(picked) ? picked : `${picked}.safetensors`
    const script = await window.nf.buildBakeEditsScript({
      edits: editsDoc,
      sourcePath: selectedModel.primaryPath,
      outputPath: outPath
    })
    setBakeScript(script)
    notify('ok', 'Script no destructivo bake_edits.py preparado')
  }

  const handleRunBake = async (): Promise<void> => {
    try {
      await window.nf.runTrainScript({
        scriptContent: bakeScript,
        title: `Hornear edits.json (${selectedModel?.name || 'modelo'})`,
        kind: 'bake'
      })
      notify('info', 'Horneado no destructivo en ejecución en Python')
    } catch (err) {
      if (!isCancel(err)) notify('err', (err as Error).message)
    }
  }

  const handleQueueFactualSpec = async (): Promise<void> => {
    await addEditOperation({
      enabled: true,
      kind: 'fact_patch',
      target: 'knowledge.fact',
      summary: `Hecho: "${factPrompt}" -> "${newTarget}"`,
      params: {
        factPrompt,
        oldTarget,
        newTarget,
        paraphrases: paraphrases.split(/\r?\n/).filter(Boolean),
        localityPrompts: localityPrompts.split(/\r?\n/).filter(Boolean),
        loraRank,
        loraAlpha
      }
    })
    if (project) {
      await window.nf.projectCreateRevision({
        operation: 'edit.fact_spec',
        summary: `Especificación factual + localidad: ${factPrompt} -> ${newTarget}`,
        data: { factPrompt, oldTarget, newTarget, loraRank, loraAlpha },
        status: 'awaiting_approval'
      })
      await refreshProjectData()
    }
    notify('ok', 'Especificación factual con controles de localidad añadida a edits.json')
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Neural Editor</h1>
          <p className="workspace-subtitle">
            Flujo dual: valida primero con steering efímero en vivo y hornea después la pila no destructiva{' '}
            <code className="mono">edits.json</code>.
          </p>
        </div>

        <div className="seg-tabs">
          <button
            className={`seg-tab ${mode === 'steer' ? 'active' : ''}`} aria-pressed={mode === 'steer'}
            onClick={() => setMode('steer')}
          >
            Steering
          </button>
          <button
            className={`seg-tab ${mode === 'stack' ? 'active' : ''}`} aria-pressed={mode === 'stack'}
            onClick={() => setMode('stack')}
          >
            Pila ({editsDoc.operations.length})
          </button>
          <button
            className={`seg-tab ${mode === 'factual' ? 'active' : ''}`} aria-pressed={mode === 'factual'}
            onClick={() => setMode('factual')}
          >
            Hechos
          </button>
        </div>
      </div>

      {mode === 'steer' && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Instrucción de sistema</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Se aplica en Test Arena y en la API local. No modifica pesos.
              </div>
            </div>
            {activeSteerPrompt && <span className="pill pill-exp">Activo en vivo</span>}
          </div>

          <textarea aria-label="Instrucción de sistema"
            className="textarea"
            rows={4}
            style={{ width: '100%', marginBottom: 10 }}
            placeholder="Instrucción de sistema (ej. responde con rigor técnico conciso, evita especular sin citar evidencia)..."
            value={steerDraft}
            onChange={(e) => setSteerDraft(e.target.value)}
          />

          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div className="row">
              <button className="btn btn-primary" onClick={() => void handleApplyEphemeralSteer()}>
                Aplicar
              </button>
              {activeSteerPrompt && (
                <button
                  className="btn btn-ghost"
                  onClick={() => {
                    setSteerDraft('')
                    void setActiveSteerPrompt('')
                  }}
                >
                  Limpiar
                </button>
              )}
            </div>
            <button className="btn" onClick={() => void handleCompareAb()}>
              <FlaskConical size={13} /> Comparar A/B
            </button>
          </div>

          <details className="disclosure" style={{ marginTop: 14 }}>
            <summary>
              <span>Persistir como modelo derivado en Ollama local (/api/create)</span>
              <span className="muted" style={{ fontSize: 11 }}>Opcional</span>
            </summary>
            <div className="disclosure-body">
              <Requirements needs={['ollama', 'ollamaCreate']} />
              <div className="grid-3" style={{ marginTop: 8 }}>
                <input aria-label="Modelo base de Ollama"
                  className="input"
                  placeholder="Base Ollama (ej. gemma4:latest)"
                  value={baseOllamaModel || selectedModel?.ollamaRef || ''}
                  onChange={(e) => setBaseOllamaModel(e.target.value)}
                />
                <input aria-label="Nombre del modelo nuevo"
                  className="input"
                  placeholder="Nuevo nombre (ej. gemma4-steered:v1)"
                  value={newOllamaName}
                  onChange={(e) => setNewOllamaName(e.target.value)}
                />
                <div className="row">
                  <input
                    className="input"
                    type="number"
                    step="0.05"
                    style={{ width: 95 }}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    title="Temperature"
                  />
                  <button
                    className="btn btn-primary"
                    disabled={!backends?.capabilities.ollamaCreate.available}
                    onClick={() => void handleCreateDerivedOllama()}
                  >
                    Crear
                  </button>
                </div>
              </div>
            </div>
          </details>
        </div>
      )}

      {mode === 'stack' && (
        <>
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Pila transaccional de intervenciones (edits.json)</h3>
                <div className="muted" style={{ fontSize: 12 }}>
                  Acumula cambios desde Architecture Studio, Neural Explorer o Circuit & Brain con deshacer, snapshots y horneado limpio.
                </div>
              </div>
              <div className="row">
                <button
                  className="btn btn-sm"
                  disabled={editsHistoryPast.length === 0}
                  onClick={() => void undoEditOperation()}
                  title="Deshacer"
                >
                  <Undo2 size={13} /> Undo
                </button>
                <button
                  className="btn btn-sm"
                  disabled={editsHistoryFuture.length === 0}
                  onClick={() => void redoEditOperation()}
                  title="Rehacer"
                >
                  <Redo2 size={13} /> Redo
                </button>
                <button
                  className="btn btn-sm btn-primary"
                  disabled={!canBake}
                  title="Prepara el script que crea un .safetensors nuevo"
                  onClick={() => void handleGenerateBakeScript()}
                >
                  <Flame size={13} /> Preparar
                </button>
              </div>
            </div>

            <Requirements needs={['project']} />
            {!canBake && (
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 8 }}>
                Hornear solo funciona con un modelo .safetensors importado como archivo (no carpeta HF, GGUF ni Ollama).
              </div>
            )}
            <div className="row" style={{ marginBottom: 12 }}>
              <select aria-label="Tipo de edición"
                className="select"
                value={opKind}
                onChange={(e) => setOpKind(e.target.value as typeof opKind)}
              >
                <option value="scale_tensor">Escalar tensor / prefijo</option>
                <option value="ablate_component">Ablar tensor / capa (×0)</option>
              </select>
              <input aria-label="Tensor o prefijo"
                className="input"
                style={{ flex: 1 }}
                list="ne-tensors"
                placeholder={tensorNames.length ? 'Elige o escribe un tensor' : 'Nombre o prefijo del tensor'}
                value={opTarget}
                onChange={(e) => setOpTarget(e.target.value)}
              />
              <datalist id="ne-tensors">
                {tensorNames.slice(0, 2000).map((n) => (
                  <option key={n} value={n} />
                ))}
              </datalist>
              {opKind === 'scale_tensor' && (
                <input aria-label="Escala"
                  className="input"
                  type="number"
                  step="0.05"
                  style={{ width: 90 }}
                  value={opScale}
                  onChange={(e) => setOpScale(Number(e.target.value))}
                />
              )}
              <button className="btn btn-sm" onClick={() => void handleQuickAddStackOp()}>
                <Plus size={13} /> Añadir
              </button>
            </div>

            {editsDoc.operations.length === 0 ? (
              <div className="card-subtle muted">
                La pila está vacía. Añade una intervención arriba o selecciona nodos/tensores en Architecture Studio y Neural Explorer.
              </div>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Activa</th>
                    <th>Tipo</th>
                    <th>Objetivo</th>
                    <th>Resumen</th>
                    <th>Acción</th>
                  </tr>
                </thead>
                <tbody>
                  {editsDoc.operations.map((op) => (
                    <tr key={op.id} style={{ opacity: op.enabled ? 1 : 0.48 }}>
                      <td>
                        <input aria-label={`Activar ${op.summary}`}
                          type="checkbox"
                          checked={op.enabled}
                          onChange={() => void toggleEditOperation(op.id)}
                        />
                      </td>
                      <td>
                        <span className="pill">{op.kind}</span>
                        {(op.kind === 'fact_patch' || op.kind === 'ephemeral_steer') && (
                          <span className="muted" style={{ fontSize: 11, marginLeft: 6 }}>no se hornea</span>
                        )}
                      </td>
                      <td className="mono">{op.target}</td>
                      <td>{op.summary}</td>
                      <td>
                        <button
                          className="btn btn-sm btn-ghost"
                          onClick={() => void removeEditOperation(op.id)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <div className="row" style={{ marginTop: 12, justifyContent: 'space-between' }}>
              <div className="row">
                <input aria-label="Nombre del snapshot"
                  className="input"
                  placeholder="Nombre del snapshot..."
                  value={snapshotName}
                  onChange={(e) => setSnapshotName(e.target.value)}
                />
                <button
                  className="btn btn-sm"
                  disabled={editsDoc.operations.length === 0}
                  onClick={() => {
                    void createEditsSnapshot(snapshotName)
                    setSnapshotName('')
                    notify('ok', 'Snapshot guardado en edits.json')
                  }}
                >
                  <Camera size={13} /> Snapshot
                </button>
              </div>

              {editsDoc.snapshots.length > 0 && (
                <div className="row">
                  <span className="muted" style={{ fontSize: 11.5 }}>Snapshots:</span>
                  {editsDoc.snapshots.slice(0, 4).map((sn) => (
                    <button
                      key={sn.id}
                      className="btn btn-sm btn-ghost"
                      onClick={() => {
                        void restoreEditsSnapshot(sn.id)
                        notify('info', `Restaurado snapshot: ${sn.name}`)
                      }}
                    >
                      <RotateCcw size={11} /> {sn.name}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {bakeScript && (
            <div className="card">
              <div className="card-header">
                <h4 className="card-title">Script auditable de horneado (bake_edits.py)</h4>
                <button
                  className="btn btn-primary btn-sm"
                  disabled={!canBake || !backends?.capabilities.factualWeightEdit.available}
                  onClick={() => void handleRunBake()}
                >
                  Hornear
                </button>
              </div>
              <Requirements needs={['model', 'exec', 'factualWeightEdit']} />
              <textarea aria-label="Script de horneado"
                className="textarea textarea-mono"
                rows={10}
                style={{ width: '100%' }}
                value={bakeScript}
                onChange={(e) => setBakeScript(e.target.value)}
              />
            </div>
          )}

          <details className="disclosure">
            <summary>
              <span>Ver JSON crudo de edits.json</span>
              <span className="muted" style={{ fontSize: 11 }}>Desplegar</span>
            </summary>
            <div className="disclosure-body">
              <pre className="mono" style={{ margin: 0, fontSize: 11.5, overflowX: 'auto' }}>
                {JSON.stringify(editsDoc, null, 2)}
              </pre>
            </div>
          </details>
        </>
      )}

      {mode === 'factual' && (
        <div className="card">
          <div className="card-header">
            <div className="row">
              <h3 className="card-title">Registrar especificación</h3>
              <ExperimentalBadge label="Protocolo KnowEdit / LoRA" />
            </div>
            <button
              className="btn btn-primary btn-sm"
              title="Registrar especificación"
              onClick={() => void handleQueueFactualSpec()}
            >
              Registrar
            </button>
          </div>

          <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
            No modifica el modelo; queda en el historial para ejecutarlo fuera.
          </div>
          <div className="grid-3" style={{ marginBottom: 10 }}>
            <label className="field-label">
              Prompt objetivo
              <input className="input" value={factPrompt} onChange={(e) => setFactPrompt(e.target.value)} />
            </label>
            <label className="field-label">
              Respuesta anterior (baseline)
              <input className="input" value={oldTarget} onChange={(e) => setOldTarget(e.target.value)} />
            </label>
            <label className="field-label">
              Respuesta nueva deseada
              <input className="input" value={newTarget} onChange={(e) => setNewTarget(e.target.value)} />
            </label>
          </div>

          <div className="grid-2" style={{ marginBottom: 10 }}>
            <label className="field-label">
              Paráfrasis (prueba de generalización, 1 por línea)
              <textarea
                className="textarea"
                rows={3}
                value={paraphrases}
                onChange={(e) => setParaphrases(e.target.value)}
              />
            </label>
            <label className="field-label">
              Hechos vecinos que NO deben cambiar (prueba de localidad, 1 por línea)
              <textarea
                className="textarea"
                rows={3}
                value={localityPrompts}
                onChange={(e) => setLocalityPrompts(e.target.value)}
              />
            </label>
          </div>

          <div className="row">
            <label className="row" style={{ fontSize: 12 }}>
              LoRA r:
              <input
                className="input"
                type="number"
                style={{ width: 70 }}
                value={loraRank}
                onChange={(e) => setLoraRank(Number(e.target.value))}
              />
            </label>
            <label className="row" style={{ fontSize: 12 }}>
              LoRA alpha:
              <input
                className="input"
                type="number"
                style={{ width: 70 }}
                value={loraAlpha}
                onChange={(e) => setLoraAlpha(Number(e.target.value))}
              />
            </label>
          </div>
        </div>
      )}
    </>
  )
}
