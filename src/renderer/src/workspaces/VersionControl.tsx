import React, { useMemo, useState } from 'react'
import { Background, Controls, ReactFlow, type Edge, type Node } from '@xyflow/react'
import { Check } from 'lucide-react'
import { EmptyState } from '../components/Common'
import { useAppStore } from '../store'

export function VersionControl(): React.ReactElement {
  const { project, revisions, refreshProjectData, setPropertySelection, setWorkspace, notify } = useAppStore()
  const [revA, setRevA] = useState('')
  const [revB, setRevB] = useState('')

  const rfNodes: Node[] = useMemo(
    () =>
      revisions.map((r, idx) => ({
        id: r.id,
        position: { x: 40 + idx * 220, y: 80 },
        data: { label: `${r.operation}\n${r.id.slice(0, 13)}\n[${r.status}]` },
        style: {
          background: 'var(--bg-elev)',
          color: 'var(--text)',
          border: r.id === project?.activeRevisionId ? '2px solid var(--accent)' : '1px solid var(--border)',
          borderRadius: 9,
          width: 185,
          fontSize: 11.5
        }
      })),
    [revisions, project?.activeRevisionId]
  )

  const rfEdges: Edge[] = useMemo(() => {
    const out: Edge[] = []
    for (const r of revisions) {
      for (const p of r.parents) {
        out.push({ id: `e-${p}-${r.id}`, source: p, target: r.id })
      }
    }
    return out
  }, [revisions])

  const diffRows = useMemo(() => {
    const a = revisions.find((r) => r.id === revA)
    const b = revisions.find((r) => r.id === revB)
    if (!a || !b || a.id === b.id) return null
    const keys = [...new Set([...Object.keys(a.args ?? {}), ...Object.keys(b.args ?? {})])]
    const fmt = (v: unknown): string => (v === undefined ? '—' : typeof v === 'string' ? v : JSON.stringify(v))
    return {
      head: `${a.operation} → ${b.operation} · ${a.status} → ${b.status}`,
      rows: keys.map((k) => ({ k, a: fmt(a.args[k]), b: fmt(b.args[k]) }))
    }
  }, [revisions, revA, revB])

  const handleRestore = async (revisionId: string): Promise<void> => {
    if (!window.confirm(`Marcar ${revisionId.slice(0, 16)} como revisión activa?\nNo cambia pesos ni edits.json.`)) return
    try {
      await window.nf.projectRestoreRevision(revisionId)
      await refreshProjectData()
      notify('ok', `Revisión activa: ${revisionId.slice(0, 16)}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  if (!project) {
    return (
      <EmptyState
        title="Revisions DAG sin proyecto .nforge abierto"
        description="Abre o crea un proyecto .nforge desde el menú Proyecto en la barra superior para consultar el grafo DAG de revisiones."
      />
    )
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Revisions DAG</h1>
          <p className="workspace-subtitle">
            {project.name}.nforge · HEAD activo: <span className="mono">{project.activeRevisionId || 'ninguno'}</span>
          </p>
        </div>
      </div>

      <div className="card" style={{ padding: 12 }}>
        <div style={{ height: 240, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg)' }}>
          <ReactFlow
            nodes={rfNodes}
            edges={rfEdges}
            fitView
            onNodeClick={(_e, node) => {
              const found = revisions.find((r) => r.id === node.id)
              if (found) {
                setPropertySelection(
                  {
                    title: found.id,
                    subtitle: `${found.operation} (${found.status})`,
                    fields: [
                      { label: 'Resumen', value: found.summary },
                      { label: 'Fecha', value: new Date(found.createdAt).toLocaleString('es-ES') },
                      { label: 'Plataforma', value: found.platform }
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
      </div>

      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        {revisions.length === 0 ? (
          <div className="muted" style={{ padding: 16 }}>
            <div style={{ marginBottom: 8 }}>Vincula un modelo al proyecto para crear la primera revisión.</div>
            <button className="btn btn-sm" onClick={() => setWorkspace('model-hub')}>Ir a Hub</button>
          </div>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Revisión</th>
                <th>Operación</th>
                <th>Resumen</th>
                <th>Estado</th>
                <th>Acción</th>
              </tr>
            </thead>
            <tbody>
              {[...revisions].reverse().map((r) => (
                <tr key={r.id}>
                  <td className="mono">{r.id.slice(0, 16)}</td>
                  <td className="mono">{r.operation}</td>
                  <td>{r.summary}</td>
                  <td>
                    <span className={`pill ${r.id === project.activeRevisionId ? 'pill-info' : 'pill-ok'}`}>
                      {r.id === project.activeRevisionId ? 'HEAD' : r.status}
                    </span>
                  </td>
                  <td>
                    {r.id !== project.activeRevisionId && (
                      <button
                        className="btn btn-sm"
                        title="Marca esta revisión como activa; no cambia pesos ni edits.json"
                        onClick={() => void handleRestore(r.id)}
                      >
                        <Check size={12} /> Activar
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {revisions.length >= 2 && (
        <details className="disclosure">
          <summary>
            <span>Comparar diff entre dos revisiones</span>
            <span className="muted" style={{ fontSize: 11 }}>Abrir diff</span>
          </summary>
          <div className="disclosure-body">
            <div className="row" style={{ marginBottom: 8 }}>
              <select aria-label="Revisión A" className="select" value={revA} onChange={(e) => setRevA(e.target.value)}>
                <option value="">Revisión A...</option>
                {revisions.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id.slice(0, 14)} ({r.operation})
                  </option>
                ))}
              </select>
              <select aria-label="Revisión B" className="select" value={revB} onChange={(e) => setRevB(e.target.value)}>
                <option value="">Revisión B...</option>
                {revisions.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id.slice(0, 14)} ({r.operation})
                  </option>
                ))}
              </select>
            </div>
            {revA && revA === revB && <div className="muted">Elige dos revisiones distintas.</div>}
            {diffRows && (
              <>
                <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>{diffRows.head}</div>
                {diffRows.rows.length === 0 ? (
                  <div className="muted">Sin argumentos que comparar.</div>
                ) : (
                  <table className="table">
                    <thead>
                      <tr><th>Parámetro</th><th>A</th><th>B</th></tr>
                    </thead>
                    <tbody>
                      {diffRows.rows.map((row) => (
                        <tr key={row.k} style={row.a !== row.b ? { background: 'var(--bg-elev)' } : undefined}>
                          <td className="mono">{row.k}</td>
                          <td className="mono">{row.a}</td>
                          <td className="mono" style={row.a !== row.b ? { color: 'var(--accent)', fontWeight: 600 } : undefined}>{row.b}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </>
            )}
          </div>
        </details>
      )}
    </>
  )
}
