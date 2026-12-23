import React from 'react'
import { ListTree, Network, Puzzle } from 'lucide-react'
import type { WorkspaceId } from '../../../shared/types'
import { useAppStore } from '../store'
import { ArchitectureStudio } from './ArchitectureStudio'
import { DefragmentLab } from './DefragmentLab'
import { NeuralExplorer } from './NeuralExplorer'

/** Las tres vistas de solo lectura del modelo, en una página. Cada pestaña conserva su id de workspace. */
export const INSPECT_TABS: Array<{ id: WorkspaceId; label: string; hint: string; icon: typeof Network }> = [
  { id: 'architecture-studio', label: 'Arquitectura', hint: 'Grafo de capas, comparación y ablación', icon: Network },
  { id: 'neural-explorer', label: 'Tensores', hint: 'Lista de tensores y estadísticas de pesos', icon: ListTree },
  { id: 'defragment-lab', label: 'Inventario', hint: 'Resumen por subsistema, copia verificada y sondas', icon: Puzzle }
]

export function ModelInspector(): React.ReactElement {
  const { workspace, setWorkspace } = useAppStore()
  return (
    <div className="model-inspector">
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Inspección</h1>
          <p className="workspace-subtitle">Lee la estructura del modelo sin modificarlo.</p>
        </div>
        <div className="seg-tabs">
          {INSPECT_TABS.map((t) => (
            <button
              key={t.id}
              className={`seg-tab ${workspace === t.id ? 'active' : ''}`} aria-pressed={workspace === t.id}
              onClick={() => setWorkspace(t.id)}
              title={t.hint}
            >
              <t.icon size={13} /> {t.label}
            </button>
          ))}
        </div>
      </div>
      {workspace === 'neural-explorer' ? (
        <NeuralExplorer />
      ) : workspace === 'defragment-lab' ? (
        <DefragmentLab />
      ) : (
        <ArchitectureStudio />
      )}
    </div>
  )
}
