import React, { useState } from 'react'
import { Activity, ChevronDown, ChevronUp, Cpu, Radio } from 'lucide-react'
import { formatBytes, rowAction } from './Common'
import { useAppStore } from '../store'

const STATUS_ES: Record<string, string> = {
  queued: 'En cola',
  running: 'En curso',
  committed: 'Listo',
  failed: 'Error',
  cancelled: 'Cancelado'
}

export function JobPanel(): React.ReactElement {
  const {
    jobs,
    audit,
    systemInfo,
    localServer,
    bottomOpen,
    bottomTab,
    setBottomOpen,
    setBottomTab,
    notify
  } = useAppStore()
  const [logJobId, setLogJobId] = useState('')
  const logJob = jobs.find((j) => j.id === logJobId) ?? jobs[0]
  const cancelJob = async (id: string): Promise<void> => {
    try {
      await window.nf.jobsCancel(id)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }
  const activeJobs = jobs.filter((j) => j.status === 'running' || j.status === 'queued')
  const latestActive = activeJobs[0]

  return (
    <footer className="bottom-dock" aria-label="Barra de estado y trabajos">
      <div className="status-bar">
        <div className="status-bar-group">
          <button
            className={`status-tab-btn ${bottomOpen && bottomTab === 'jobs' ? 'active' : ''}`}
            onClick={() => (bottomOpen && bottomTab === 'jobs' ? setBottomOpen(false) : setBottomTab('jobs'))}
          >
            <Activity size={12} />
            <span>
              Trabajos ({jobs.length})
              {activeJobs.length > 0 ? ` · ${activeJobs.length} en curso` : ''}
            </span>
          </button>
          <button
            className={`status-tab-btn ${bottomOpen && bottomTab === 'logs' ? 'active' : ''}`}
            onClick={() => (bottomOpen && bottomTab === 'logs' ? setBottomOpen(false) : setBottomTab('logs'))}
          >
            Logs
          </button>
          <button
            className={`status-tab-btn ${bottomOpen && bottomTab === 'audit' ? 'active' : ''}`}
            onClick={() => (bottomOpen && bottomTab === 'audit' ? setBottomOpen(false) : setBottomTab('audit'))}
          >
            Auditoría ({audit.length})
          </button>

          {latestActive && (
            <span className="pill pill-info" style={{ fontSize: 10.5 }}>
              {latestActive.title} · {latestActive.progress}%
            </span>
          )}
        </div>

        <div className="status-bar-group">
          {localServer?.running && (
            <span className="row" style={{ gap: 4, color: 'var(--green)' }}>
              <Radio size={12} />
              <span className="mono">127.0.0.1:{localServer.port}</span>
            </span>
          )}
          {systemInfo && (
            <span className="row" style={{ gap: 5 }} title={systemInfo.gpuName}>
              <Cpu size={12} />
              <span>
                RAM {formatBytes(systemInfo.freeMemBytes)} libre
                {systemInfo.gpuVramMB ? ` · VRAM ${(systemInfo.gpuVramMB / 1024).toFixed(1)} GB` : ''}
              </span>
            </span>
          )}
          <button
            className="status-tab-btn"
            onClick={() => setBottomOpen(!bottomOpen)}
            aria-label={bottomOpen ? 'Contraer panel inferior' : 'Expandir panel inferior'}
          >
            {bottomOpen ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
          </button>
        </div>
      </div>

      {bottomOpen && (
        <div className="bottom-dock-body">
          {bottomTab === 'jobs' &&
            (jobs.length === 0 ? (
              <div className="muted">Sin trabajos ejecutados en esta sesión.</div>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Trabajo</th>
                    <th>Estado</th>
                    <th>Progreso</th>
                    <th>Detalle</th>
                    <th>Acción</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.slice(0, 20).map((j) => (
                    <tr
                      key={j.id}
                      style={{ cursor: 'pointer' }}
                      title="Ver log de este trabajo"
                      {...rowAction(() => {
                        setLogJobId(j.id)
                        setBottomTab('logs')
                      })}
                    >
                      <td>{j.title}</td>
                      <td>
                        <span
                          className={`pill ${
                            j.status === 'committed'
                              ? 'pill-ok'
                              : j.status === 'failed'
                                ? 'pill-err'
                                : j.status === 'running'
                                  ? 'pill-info'
                                  : 'pill-warn'
                          }`}
                        >
                          {STATUS_ES[j.status] ?? j.status}
                        </span>
                      </td>
                      <td style={{ width: 130 }}>
                        <div className="progress-bar">
                          <div className="progress-fill" style={{ width: `${j.progress}%` }} />
                        </div>
                      </td>
                      <td className="muted">{j.error || j.message || ''}</td>
                      <td>
                        {(j.status === 'running' || j.status === 'queued') && (
                          <button
                            className="btn btn-sm btn-danger"
                            onClick={(e) => {
                              e.stopPropagation()
                              void cancelJob(j.id)
                            }}
                          >
                            Cancelar
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}

          {bottomTab === 'logs' && (
            jobs.length === 0 ? (
              <div className="muted">Sin logs de trabajos todavía.</div>
            ) : (
              <>
                <select className="select" aria-label="Trabajo" style={{ marginBottom: 8 }} value={logJob?.id} onChange={(e) => setLogJobId(e.target.value)}>
                  {jobs.map((j) => (
                    <option key={j.id} value={j.id}>
                      {j.title} · {STATUS_ES[j.status] ?? j.status}
                    </option>
                  ))}
                </select>
                <div className="mono" style={{ fontSize: 11.5, whiteSpace: 'pre-wrap' }}>
                  {logJob?.logs.length ? logJob.logs.join('\n') : 'Sin salida registrada.'}
                </div>
              </>
            ))}

          {bottomTab === 'audit' &&
            (audit.length === 0 ? (
              <div className="muted">Abre o crea un proyecto .nforge para ver la auditoría append-only.</div>
            ) : (
              <table className="table">
                <thead>
                  <tr>
                    <th>Fecha</th>
                    <th>Acción</th>
                    <th>Detalle</th>
                  </tr>
                </thead>
                <tbody>
                  {audit.slice(0, 50).map((a, idx) => (
                    <tr key={idx}>
                      <td className="mono">{new Date(a.ts).toLocaleString('es-ES')}</td>
                      <td className="mono">{a.action}</td>
                      <td>{a.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}
        </div>
      )}
    </footer>
  )
}
