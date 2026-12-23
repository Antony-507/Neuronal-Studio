import React, { useEffect, useMemo, useState } from 'react'
import { Download, FolderOpen, HardDriveDownload, Network, Plus, RefreshCw, ShieldCheck, Trash2 } from 'lucide-react'
import type { HardwareFitResult, MemoryEstimate, ModelRecord, OllamaManifestRecord } from '../../../shared/types'
import { EmptyState, Requirements, formatBytes, formatParams, rowAction } from '../components/Common'
import { HardwareFitPill } from '../components/Visuals'
import { RunRequirements } from '../components/RunRequirements'
import { useAppStore } from '../store'

const CTX_PRESETS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]

export function ModelHub(): React.ReactElement {
  const {
    models,
    selectedModelId,
    selectModel,
    systemInfo,
    refreshAll,
    notify,
    project,
    settings,
    refreshProjectData,
    setWorkspace
  } = useAppStore()
  const hashLabel = { verified: 'Hash calculado', unverified: 'Sin verificar', mismatch: 'No coincide', error: 'Error' } as const
  const [query, setQuery] = useState('')
  const [filterFormat, setFilterFormat] = useState('')
  const [ctxSim, setCtxSim] = useState<number>(4096)
  const [ollamaScanMsg, setOllamaScanMsg] = useState<string>('')
  const [ollamaManifests, setOllamaManifests] = useState<OllamaManifestRecord[]>([])
  const [pullName, setPullName] = useState('')
  const [estimate, setEstimate] = useState<MemoryEstimate | null>(null)
  const [rowFits, setRowFits] = useState<Record<string, HardwareFitResult>>({})

  const selectedModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) ?? null,
    [models, selectedModelId]
  )

  useEffect(() => {
    if (selectedModel?.contextLength && selectedModel.contextLength > 0) {
      setCtxSim(Math.min(32768, selectedModel.contextLength))
    }
  }, [selectedModel?.id])

  useEffect(() => {
    if (!selectedModel || selectedModel.paramCount <= 0) {
      setEstimate(null)
      return
    }
    void window.nf
      .estimateResources({
        modelId: selectedModel.id,
        paramCount: selectedModel.paramCount,
        dtype: selectedModel.quantization,
        nLayers: selectedModel.blockCount,
        nCtx: ctxSim,
        totalTensorBytes: selectedModel.totalBytes,
        vramMB: systemInfo?.gpuVramMB,
        totalRamBytes: systemInfo?.totalMemBytes,
        freeRamBytes: systemInfo?.freeMemBytes
      })
      .then((res) => setEstimate(res))
      .catch(() => setEstimate(null))
  }, [selectedModel, ctxSim, systemInfo])

  // Compute quick hardware fit pills for all models in library
  useEffect(() => {
    if (!systemInfo || models.length === 0) return
    let cancelled = false
    void Promise.all(
      models.map(async (m: ModelRecord) => {
        if (m.paramCount <= 0) return [m.id, undefined] as const
        const est = await window.nf.estimateResources({
          modelId: m.id,
          paramCount: m.paramCount,
          dtype: m.quantization,
          nLayers: m.blockCount,
          nCtx: 4096,
          totalTensorBytes: m.totalBytes,
          vramMB: systemInfo.gpuVramMB,
          totalRamBytes: systemInfo.totalMemBytes,
          freeRamBytes: systemInfo.freeMemBytes
        })
        return [m.id, est.hardwareFit] as const
      })
    ).then((pairs) => {
      if (cancelled) return
      const next: Record<string, HardwareFitResult> = {}
      for (const [id, fit] of pairs) {
        if (fit) next[id] = fit
      }
      setRowFits(next)
    })
    return () => {
      cancelled = true
    }
  }, [models, systemInfo])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return models.filter((m) => {
      if (filterFormat === 'ollama' ? m.source !== 'ollama-manifest' : filterFormat && m.format !== filterFormat) return false
      if (!q) return true
      return (
        m.name.toLowerCase().includes(q) ||
        (m.architecture || '').toLowerCase().includes(q) ||
        (m.license || '').toLowerCase().includes(q) ||
        (m.quantization || '').toLowerCase().includes(q)
      )
    })
  }, [models, query, filterFormat])

  const handleImportFile = async (): Promise<void> => {
    const filePath = await window.nf.pickFile({
      title: 'Importar archivo de modelo (GGUF / SafeTensors)',
      filters: [
        { name: 'Modelos compatibles', extensions: ['gguf', 'safetensors', 'pt', 'pth', 'bin', 'onnx'] },
        { name: 'Todos los archivos', extensions: ['*'] }
      ]
    })
    if (!filePath) return
    try {
      const res = await window.nf.libraryImportFile(filePath)
      await refreshAll()
      await selectModel(res.record.id)
      notify(res.record.inspectionError ? 'info' : 'ok', `Importado: ${res.record.name}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleImportFolder = async (): Promise<void> => {
    const folder = await window.nf.pickFolder({ title: 'Seleccionar carpeta Hugging Face (SafeTensors)' })
    if (!folder) return
    try {
      const res = await window.nf.libraryImportFolder(folder)
      await refreshAll()
      await selectModel(res.record.id)
      notify('ok', `Carpeta HF importada: ${res.record.name}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleScanOllama = async (): Promise<void> => {
    try {
      const res = await window.nf.ollamaScanStore()
      setOllamaScanMsg(res.message)
      setOllamaManifests(res.manifests)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const canPull = Boolean(settings?.permissions.allowNetworkDownloads && pullName.trim())
  const handlePull = async (): Promise<void> => {
    if (!canPull) return
    try {
      await window.nf.ollamaPullModel(pullName)
      setPullName('')
      notify('info', 'Descarga iniciada: el avance está en Trabajos. Al terminar aparecerá en la lista.')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleImportOllama = async (m: OllamaManifestRecord): Promise<void> => {
    try {
      const res = await window.nf.ollamaImportManifest(m)
      await refreshAll()
      await selectModel(res.record.id)
      notify('ok', `Manifiesto Ollama vinculado en solo lectura: ${m.fullName}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleLinkToProject = async (id: string): Promise<void> => {
    try {
      await window.nf.projectLinkModel(id)
      await refreshProjectData()
      notify('ok', 'Modelo vinculado al proyecto .nforge con revisión base y NeuralIR')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleRemove = async (m: ModelRecord): Promise<void> => {
    if (!window.confirm(`¿Quitar "${m.name}" de la biblioteca? El archivo original no se borra.`)) return
    try {
      await window.nf.libraryRemove(m.id)
      if (m.id === selectedModelId) await selectModel(null)
      await refreshAll()
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleVerify = async (m: ModelRecord): Promise<void> => {
    try {
      await window.nf.verifyModelHash(m.id)
      notify('info', 'Calculando SHA-256...')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Model Hub</h1>
          <p className="workspace-subtitle">
            Biblioteca local inmutable con detección por magic bytes y estimación de ajuste en tu hardware.
          </p>
        </div>
        <div className="row">
          <button className="btn btn-primary" onClick={() => void handleImportFile()}>
            <Plus size={14} /> Importar
          </button>
          <button className="btn" onClick={() => void handleImportFolder()}>
            <FolderOpen size={14} /> Carpeta HF
          </button>
          <button className="btn" onClick={() => void handleScanOllama()}>
            <HardDriveDownload size={14} /> Ollama
          </button>
        </div>
      </div>

      {models.length === 0 && (
        <div className="muted" style={{ fontSize: 12.5 }}>
          Cómo empezar: 1. Importar modelo · 2. Crear proyecto · 3. Elegir herramienta en la barra lateral.
        </div>
      )}

      {ollamaScanMsg && (
        <div className="card">
          <div className="card-header">
            <div className="row">
              <h3 className="card-title">Almacén local Ollama</h3>
              <span className="pill pill-info">{ollamaManifests.length} detectados</span>
            </div>
            <button className="btn btn-sm btn-ghost" onClick={() => setOllamaScanMsg('')}>
              Cerrar
            </button>
          </div>
          <div className="muted" style={{ marginBottom: 8, fontSize: 12 }}>{ollamaScanMsg}</div>
          <Requirements needs={['ollama', 'download']} />
          <form
            className="row"
            style={{ margin: '8px 0' }}
            onSubmit={(e) => {
              e.preventDefault()
              void handlePull()
            }}
          >
            <input
              aria-label="Modelo de Ollama para descargar"
              className="input"
              style={{ minWidth: 280 }}
              placeholder="Nombre en Ollama, ej. gemma4:e2b"
              value={pullName}
              onChange={(e) => setPullName(e.target.value)}
            />
            <button className="btn" type="submit" disabled={!canPull}>
              <Download size={14} /> Descargar
            </button>
          </form>
          {ollamaManifests.length > 0 && (
            <table className="table">
              <thead>
                <tr>
                  <th>Modelo</th>
                  <th>Tamaño</th>
                  <th>Blobs</th>
                  <th>Acción</th>
                </tr>
              </thead>
              <tbody>
                {ollamaManifests.map((m) => (
                  <tr key={m.id}>
                    <td className="mono">{m.fullName}</td>
                    <td>{formatBytes(m.totalSize)}</td>
                    <td>{m.layers.length}</td>
                    <td>
                      <button className="btn btn-sm btn-primary" onClick={() => void handleImportOllama(m)}>
                        Vincular
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {models.length > 0 && (
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <input aria-label="Buscar modelo"
            className="input"
            style={{ minWidth: 280 }}
            placeholder="Buscar modelo, arquitectura, quant o licencia..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="seg-tabs" role="group" aria-label="Filtro de formato">
            {[
              { id: '', label: 'Todos' },
              { id: 'gguf', label: 'GGUF' },
              { id: 'safetensors', label: 'SafeTensors' },
              { id: 'ollama', label: 'Ollama' }
            ].map((f) => (
              <button
                key={f.id}
                className={`seg-tab ${filterFormat === f.id ? 'active' : ''}`} aria-pressed={filterFormat === f.id}
                onClick={() => setFilterFormat(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {filtered.length === 0 ? (
        <EmptyState
          title="Tu biblioteca está lista para importar"
          description="Abre un archivo .gguf o .safetensors, una carpeta Hugging Face o detecta tus modelos locales de Ollama. Ningún archivo original se modifica jamás."
          action={
            <div className="row" style={{ justifyContent: 'center' }}>
              <button className="btn btn-primary" onClick={() => void handleImportFile()}>
                <Plus size={14} /> Importar
              </button>
              <button className="btn" onClick={() => void handleScanOllama()}>
                Ollama
              </button>
            </div>
          }
        />
      ) : (
        <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Modelo</th>
                <th>Arquitectura</th>
                <th>Parámetros</th>
                <th>Quant / Tamaño</th>
                <th>Ajuste Hardware (4k)</th>
                <th>Integridad</th>
                <th>Acciones</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((m) => {
                const fit = rowFits[m.id]
                const isSelected = m.id === selectedModelId
                return (
                  <tr
                    key={m.id}
                    {...rowAction(() => void selectModel(m.id))}
                    aria-current={isSelected || undefined}
                    style={{
                      cursor: 'pointer',
                      background: isSelected ? 'var(--accent-soft)' : undefined
                    }}
                  >
                    <td>
                      <div className="row" style={{ gap: 6 }}>
                        <span style={{ fontWeight: 600 }}>{m.name}</span>
                        <span className="pill" style={{ fontSize: 10 }}>{m.format.toUpperCase()}</span>
                      </div>
                      {m.missing && (
                        <div className="muted" style={{ fontSize: 11 }} title={m.primaryPath}>
                          El archivo se borró o se movió. Impórtalo de nuevo o quítalo.
                        </div>
                      )}
                      {m.inspectionError && (
                        <div className="muted" style={{ fontSize: 11 }}>{m.inspectionError}</div>
                      )}
                    </td>
                    <td>{m.architecture || '—'}</td>
                    <td className="mono">{formatParams(m.paramCount)}</td>
                    <td className="mono">
                      {m.quantization || '—'} · {formatBytes(m.totalBytes)}
                    </td>
                    <td>{fit ? <HardwareFitPill fit={fit} /> : <span className="muted">—</span>}</td>
                    <td>
                      <span
                        className={`pill ${
                          m.missing || m.hashStatus === 'mismatch'
                            ? 'pill-err'
                            : m.hashStatus === 'verified'
                              ? 'pill-ok'
                              : ''
                        }`}
                      >
                        {m.missing ? 'No encontrado' : hashLabel[m.hashStatus]}
                      </span>
                    </td>
                    <td>
                      <div className="row" style={{ gap: 4 }} onClick={(e) => e.stopPropagation()}>
                        <button
                          className="btn btn-sm"
                          title={m.inspectionError ? 'No se puede inspeccionar este formato' : 'Abrir grafo de arquitectura'}
                          disabled={Boolean(m.inspectionError)}
                          onClick={() => {
                            void selectModel(m.id)
                            setWorkspace('architecture-studio')
                          }}
                        >
                          <Network size={12} /> Grafo
                        </button>
                        <button
                          className="btn btn-sm btn-ghost"
                          title={
                            m.source === 'hf-folder'
                              ? 'No disponible: una carpeta HF no tiene un único archivo que hashear'
                              : 'Calcular SHA-256'
                          }
                          disabled={m.source === 'hf-folder' || m.missing}
                          onClick={() => void handleVerify(m)}
                        >
                          <ShieldCheck size={13} />
                        </button>
                        <button
                          className="btn btn-sm btn-primary"
                          title={project ? 'Añadir este modelo al proyecto abierto' : 'Abre un proyecto .nforge'}
                          disabled={!project}
                          onClick={() => void handleLinkToProject(m.id)}
                        >
                          Añadir
                        </button>
                        <button
                          className="btn btn-sm btn-ghost"
                          title="Quitar de la biblioteca (no borra el archivo)"
                          onClick={() => void handleRemove(m)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {selectedModel && !estimate && selectedModel.paramCount <= 0 && (
        <div className="muted" style={{ fontSize: 12 }}>Sin datos suficientes para estimar</div>
      )}

      {selectedModel && estimate && (
        <div>
          <div className="row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
            <span className="muted" style={{ fontSize: 12 }}>
              Elige el contexto con el que lo usarás: la caché KV crece con él
            </span>
            <div className="row" style={{ gap: 6 }}>
              <span className="muted" style={{ fontSize: 11.5 }}>Contexto (num_ctx):</span>
              <select aria-label="Contexto en tokens"
                className="select"
                style={{ padding: '3px 8px', fontSize: 11.5 }}
                value={ctxSim}
                onChange={(e) => setCtxSim(Number(e.target.value))}
              >
                {CTX_PRESETS.filter((c) => !selectedModel.contextLength || c <= selectedModel.contextLength).map((c) => (
                  <option key={c} value={c}>
                    {(c / 1024).toFixed(0)}k ({c.toLocaleString('es-ES')} tok)
                  </option>
                ))}
              </select>
              <button
                className="btn btn-sm btn-ghost"
                onClick={() => void refreshAll()}
                title="Actualizar telemetría de RAM/VRAM"
              >
                <RefreshCw size={12} />
              </button>
            </div>
          </div>
          <RunRequirements model={selectedModel} estimate={estimate} systemInfo={systemInfo} ctx={ctxSim} />
        </div>
      )}
    </>
  )
}
