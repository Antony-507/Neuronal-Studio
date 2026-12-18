import React from 'react'
import { Sliders, X } from 'lucide-react'
import { useAppStore } from '../store'

export function PropertiesPanel(): React.ReactElement {
  const {
    propertySelection,
    selectedTensor,
    project,
    setInspectorOpen,
    addEditOperation,
    setWorkspace,
    notify
  } = useAppStore()

  const handleQuickQueueScale = async (scale: number): Promise<void> => {
    if (!selectedTensor) return
    await addEditOperation({
      enabled: true,
      kind: scale === 0 ? 'ablate_component' : 'scale_tensor',
      target: selectedTensor.name,
      summary:
        scale === 0
          ? `Ablar tensor ${selectedTensor.name}`
          : `Escalar ${selectedTensor.name} ×${scale}`,
      params: { scale, shape: selectedTensor.dims, dtype: selectedTensor.dtype }
    })
    notify('ok', `Añadido a pila edits.json (${selectedTensor.name})`)
  }

  return (
    <aside className="right-pane" aria-label="Panel de propiedades">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span style={{ fontWeight: 600, fontSize: 12.5 }}>Inspector</span>
        <button
          className="icon-btn"
          onClick={() => setInspectorOpen(false)}
          title="Cerrar inspector"
          aria-label="Cerrar inspector"
        >
          <X size={14} />
        </button>
      </div>

      {!propertySelection && !selectedTensor ? (
        <div className="muted" style={{ fontSize: 12 }}>
          Haz clic en cualquier nodo del grafo o tensor para inspeccionar sus metadatos aquí.
        </div>
      ) : null}

      {propertySelection && (
        <div className="card-subtle">
          <div style={{ fontWeight: 600, marginBottom: 2 }}>{propertySelection.title}</div>
          {propertySelection.subtitle && (
            <div className="muted" style={{ marginBottom: 8, fontSize: 11.5 }}>
              {propertySelection.subtitle}
            </div>
          )}
          {propertySelection.fields.map((f, idx) => (
            <div key={idx} className="kv-pair">
              <span className="muted">{f.label}</span>
              <span className="mono" style={{ textAlign: 'right', wordBreak: 'break-all', fontSize: 11.5 }}>
                {f.value}
              </span>
            </div>
          ))}
        </div>
      )}

      {selectedTensor && !propertySelection && (
        <div className="card-subtle">
          <div style={{ fontWeight: 600, marginBottom: 6, fontSize: 12.5 }}>Tensor activo</div>
          <div className="kv-pair">
            <span className="muted">Nombre</span>
            <span className="mono" style={{ wordBreak: 'break-all', fontSize: 11.5 }}>{selectedTensor.name}</span>
          </div>
          <div className="kv-pair">
            <span className="muted">Shape</span>
            <span className="mono">[{selectedTensor.dims.join('×')}]</span>
          </div>
          <div className="kv-pair">
            <span className="muted">Dtype</span>
            <span className="mono">{selectedTensor.dtype}</span>
          </div>
          <div className="kv-pair">
            <span className="muted">Elementos</span>
            <span className="mono">{selectedTensor.nElements.toLocaleString('es-ES')}</span>
          </div>
          <div className="kv-pair">
            <span className="muted">Offset</span>
            <span className="mono">{selectedTensor.absOffset}</span>
          </div>

          <div className="row" style={{ marginTop: 10 }}>
            <button className="btn btn-sm" onClick={() => void handleQuickQueueScale(0.8)}>
              <Sliders size={12} /> ×0.8
            </button>
            <button className="btn btn-sm" onClick={() => void handleQuickQueueScale(0)}>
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
      )}

      {project && (
        <div className="card-subtle">
          <div className="kv-pair">
            <span className="muted">Proyecto</span>
            <span>{project.name}</span>
          </div>
          <div className="kv-pair">
            <span className="muted">Revisión</span>
            <span className="mono" style={{ fontSize: 11 }}>{project.activeRevisionId?.slice(0, 14) || 'base'}</span>
          </div>
        </div>
      )}
    </aside>
  )
}
