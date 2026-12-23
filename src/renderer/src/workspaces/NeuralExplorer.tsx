import React, { useEffect, useMemo, useRef, useState } from 'react'
import { BarChart3, Loader2, Sliders } from 'lucide-react'
import type { TensorInfo } from '../../../shared/types'
import { EmptyState, formatBytes, rowAction } from '../components/Common'
import { Histogram } from '../components/Visuals'
import { useAppStore } from '../store'

const ROW_HEIGHT = 34
const VIEWPORT_HEIGHT = 350

export function NeuralExplorer(): React.ReactElement {
  const {
    models,
    selectedModelId,
    inspections,
    tensorStats,
    jobs,
    selectedTensor,
    setSelectedTensor,
    setPropertySelection,
    addEditOperation,
    ensureInspection,
    notify
  } = useAppStore()
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState<'name' | 'bytes' | 'elements'>('name')
  const [scrollTop, setScrollTop] = useState(0)
  const [compareModelId, setCompareModelId] = useState<string>('')
  const [compareTensorName, setCompareTensorName] = useState<string>('')

  const model = models.find((m) => m.id === selectedModelId) ?? null
  const inspection = selectedModelId ? inspections[selectedModelId] : undefined

  const filtered = useMemo(() => {
    const list = (inspection?.tensors ?? []).filter((t) =>
      t.name.toLowerCase().includes(search.toLowerCase())
    )
    return [...list].sort((a, b) => {
      if (sortBy === 'bytes') return b.byteSize - a.byteSize
      if (sortBy === 'elements') return b.nElements - a.nElements
      return a.name.localeCompare(b.name)
    })
  }, [inspection, search, sortBy])

  // Al filtrar u ordenar se vuelve arriba: la posición anterior puede quedar fuera de la lista.
  const scrollRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    scrollRef.current?.scrollTo(0, 0)
    setScrollTop(0)
  }, [search, sortBy, selectedModelId])

  const startIdx = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 3)
  const visibleCount = Math.ceil(VIEWPORT_HEIGHT / ROW_HEIGHT) + 6
  const endIdx = Math.min(filtered.length, startIdx + visibleCount)
  const visibleRows = filtered.slice(startIdx, endIdx)

  const activeStats = selectedTensor && model ? tensorStats[`${model.id}::${selectedTensor.name}`] : undefined
  const compareInspection = compareModelId ? inspections[compareModelId] : undefined
  const compareTargetTensor: TensorInfo | undefined = compareInspection?.tensors.find(
    (t) => t.name === (compareTensorName || selectedTensor?.name)
  )
  const compareStats = compareTargetTensor && compareModelId ? tensorStats[`${compareModelId}::${compareTargetTensor.name}`] : undefined

  const isRunning = (name: string): boolean =>
    jobs.some(
      (j) =>
        j.type === 'tensor.stats' &&
        (j.status === 'queued' || j.status === 'running' || j.status === 'planned') &&
        j.title === `Estadísticas: ${name}`
    )

  const runStats = async (tensorName: string, mId: string): Promise<void> => {
    try {
      await window.nf.analyzeTensorStats({ modelId: mId, tensorName })
      notify('info', `Calculando estadísticas de ${tensorName}...`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  if (!model) {
    return (
      <EmptyState
        title="Neural Explorer sin modelo seleccionado"
        description="Elige un modelo en Model Hub para explorar su tabla virtualizada de tensores, calcular histogramas y comparar distribuciones."
      />
    )
  }
  if (!inspection) {
    return (
      <EmptyState
        title={model.inspectionError ? 'Inspección no disponible' : 'Cargando inspección…'}
        description={model.inspectionError || `Leyendo los tensores de ${model.name}.`}
      />
    )
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h2 className="workspace-title">Neural Explorer</h2>
          <p className="workspace-subtitle">
            {model.name} · {filtered.length.toLocaleString('es-ES')} de {inspection.tensors.length.toLocaleString('es-ES')} tensores
          </p>
        </div>
        <div className="row">
          <input aria-label="Filtrar tensores"
            className="input"
            style={{ minWidth: 240 }}
            placeholder="Filtrar tensor (ej. blk.0.attn_q)..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select aria-label="Ordenar tensores" className="select" value={sortBy} onChange={(e) => setSortBy(e.target.value as typeof sortBy)}>
            <option value="name">Orden: Nombre</option>
            <option value="bytes">Orden: Tamaño</option>
            <option value="elements">Orden: Parámetros</option>
          </select>
        </div>
      </div>

      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <div
          ref={scrollRef}
          style={{
            height: VIEWPORT_HEIGHT,
            overflowY: 'auto',
            position: 'relative'
          }}
          onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
        >
          <div style={{ height: filtered.length * ROW_HEIGHT, position: 'relative' }}>
            <table className="table" style={{ position: 'absolute', top: startIdx * ROW_HEIGHT, width: '100%' }}>
              <thead>
                <tr>
                  <th>Tensor</th>
                  <th>Shape</th>
                  <th>Dtype</th>
                  <th>Tamaño</th>
                  <th>Acciones</th>
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((t) => (
                  <tr
                    key={t.name}
                    style={{
                      height: ROW_HEIGHT,
                      cursor: 'pointer',
                      background: selectedTensor?.name === t.name ? 'var(--accent-soft)' : undefined
                    }}
                    {...rowAction(() => {
                      setPropertySelection(null)
                      setSelectedTensor(t, true)
                    })}
                    aria-current={selectedTensor?.name === t.name || undefined}
                  >
                    <td className="mono">{t.name}</td>
                    <td className="mono">[{t.dims.join('×')}]</td>
                    <td className="mono">{t.dtype}</td>
                    <td>{formatBytes(t.byteSize)}</td>
                    <td>
                      <div className="row" style={{ gap: 4 }} onClick={(e) => e.stopPropagation()}>
                        <button
                          className="btn btn-sm"
                          disabled={isRunning(t.name)}
                          title="Calcula estadísticas sobre una muestra del tensor (límite de muestreo en Ajustes); algunos dtypes cuantizados no están soportados"
                          onClick={() => {
                            setPropertySelection(null)
                            setSelectedTensor(t)
                            void runStats(t.name, model.id)
                          }}
                        >
                          {isRunning(t.name) ? <Loader2 size={12} /> : <BarChart3 size={12} />}{' '}
                          {isRunning(t.name) ? 'Calculando…' : 'Muestra'}
                        </button>
                        <button
                          className="btn btn-sm btn-ghost"
                          title="Añade escala ×0.9 a la pila de ediciones"
                          onClick={() => {
                            void addEditOperation({
                              enabled: true,
                              kind: 'scale_tensor',
                              target: t.name,
                              summary: `Escalar tensor ${t.name} ×0.9`,
                              params: { scale: 0.9, shape: t.dims, dtype: t.dtype }
                            })
                            notify('ok', `Añadido a edits.json: ${t.name}`)
                          }}
                        >
                          <Sliders size={12} /> ×0.9
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {activeStats && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Distribución: {activeStats.tensorName}</h3>
            <span className="pill pill-info">
              {activeStats.sampled ? `Muestra (${activeStats.sampleCount.toLocaleString('es-ES')} elem.)` : 'Tensor completo'}
            </span>
          </div>
          {!activeStats.supported ? (
            <div className="banner banner-warn">{activeStats.reason}</div>
          ) : (
            <div className="grid-2">
              <div className="grid-2">
                <div className="stat-tile">
                  <div className="stat-tile-label">Media / Std</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    {activeStats.mean?.toExponential(3)} ± {activeStats.std?.toExponential(3)}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">Min / Max</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    [{activeStats.min?.toExponential(2)}, {activeStats.max?.toExponential(2)}]
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">Norma L2 / Sparsity</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    {activeStats.l2?.toExponential(3)} · {((activeStats.sparsity ?? 0) * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">NaN·Inf / Outliers (|z|&gt;6)</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    {activeStats.nonFinite} / {activeStats.outliers}
                  </div>
                </div>
              </div>
              <div>{activeStats.histogram && <Histogram bins={activeStats.histogram} />}</div>
            </div>
          )}
        </div>
      )}

      <details className="disclosure">
        <summary>
          <span>Comparar tensor contra otro modelo</span>
          <span className="muted" style={{ fontSize: 11 }}>Desplegar</span>
        </summary>
        <div className="disclosure-body">
          <div className="row">
            <select aria-label="Segundo modelo"
              className="select"
              value={compareModelId}
              onChange={(e) => {
                const id = e.target.value
                setCompareModelId(id)
                if (id) void ensureInspection(id)
              }}
            >
              <option value="">Seleccionar segundo modelo...</option>
              {models
                .filter((m) => m.id !== model.id)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
            </select>
            <input aria-label="Tensor del segundo modelo"
              className="input"
              style={{ flex: 1 }}
              placeholder="Nombre del tensor (vacío = tensor seleccionado)"
              value={compareTensorName}
              onChange={(e) => setCompareTensorName(e.target.value)}
            />
            {compareTargetTensor && compareModelId && (
              <button className="btn btn-sm" disabled={isRunning(compareTargetTensor.name)} onClick={() => void runStats(compareTargetTensor.name, compareModelId)}>
                {isRunning(compareTargetTensor.name) ? 'Calculando…' : 'Stats B'}
              </button>
            )}
            {compareModelId && compareInspection && !compareTargetTensor && (
              <span className="muted" style={{ fontSize: 12 }}>Tensor no encontrado en B</span>
            )}
          </div>
          {selectedTensor && compareTargetTensor && (
            <div style={{ marginTop: 10 }}>
              <div className="kv-pair">
                <span className="muted">Compatibilidad de Shape</span>
                <span className="mono">
                  {JSON.stringify(selectedTensor.dims) === JSON.stringify(compareTargetTensor.dims)
                    ? `Idéntica [${selectedTensor.dims.join('×')}] (${selectedTensor.dtype} vs ${compareTargetTensor.dtype})`
                    : `DIFERENTE [${selectedTensor.dims.join('×')}] vs [${compareTargetTensor.dims.join('×')}]`}
                </span>
              </div>
              {activeStats?.mean !== undefined && compareStats?.mean !== undefined && (
                <div className="kv-pair">
                  <span className="muted">Delta media / L2</span>
                  <span className="mono">
                    Δmean={(compareStats.mean - activeStats.mean).toExponential(3)} · ΔL2=
                    {((compareStats.l2 ?? 0) - (activeStats.l2 ?? 0)).toExponential(3)}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      </details>
    </>
  )
}
