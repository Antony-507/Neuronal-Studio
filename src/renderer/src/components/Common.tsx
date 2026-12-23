import React from 'react'
import { AlertCircle, Box, Info } from 'lucide-react'
import type { BackendCapabilities } from '../../../shared/types'
import { useAppStore } from '../store'

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let idx = 0
  let v = bytes
  while (v >= 1024 && idx < units.length - 1) {
    v /= 1024
    idx++
  }
  return `${v.toFixed(v >= 10 || idx === 0 ? 1 : 2)} ${units[idx]}`
}

export function formatParams(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0'
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return String(n)
}

/** Fila de tabla que se activa con clic, Intro o Espacio. Los botones de dentro conservan su propia tecla. */
export function rowAction(run: () => void): React.HTMLAttributes<HTMLTableRowElement> {
  return {
    tabIndex: 0,
    onClick: run,
    onKeyDown: (e) => {
      if (e.target !== e.currentTarget || (e.key !== 'Enter' && e.key !== ' ')) return
      e.preventDefault()
      run()
    }
  }
}

export function PageHeader({
  title,
  subtitle,
  actions
}: {
  title: string
  subtitle?: string
  actions?: React.ReactNode
}): React.ReactElement {
  return (
    <div className="page-header">
      <div>
        <h1 className="page-title">{title}</h1>
        {subtitle && <p className="page-subtitle">{subtitle}</p>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </div>
  )
}

export function StatusTag({
  tone,
  label
}: {
  tone: 'ok' | 'warn' | 'err' | 'accent' | 'neutral'
  label: string
}): React.ReactElement {
  return (
    <span className="status-tag">
      <span className={`status-dot ${tone === 'neutral' ? '' : tone}`} />
      <span>{label}</span>
    </span>
  )
}

export function ExperimentalBadge({ label = 'Experimental' }: { label?: string }): React.ReactElement {
  return <span className="tag-subtle">{label}</span>
}

export function CapabilityGate({
  available,
  reason,
  actionLabel,
  onAction,
  children
}: {
  available: boolean
  reason: string
  actionLabel?: string
  onAction?: () => void
  children?: React.ReactNode
}): React.ReactElement {
  if (available) {
    return <>{children}</>
  }
  return (
    <div className="callout callout-warn" role="status">
      <div className="callout-content">
        <AlertCircle size={14} strokeWidth={1.7} />
        <span>{reason}</span>
      </div>
      {actionLabel && onAction && (
        <button className="btn btn-sm" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  )
}

export function Callout({
  tone = 'info',
  children
}: {
  tone?: 'info' | 'warn' | 'err'
  children: React.ReactNode
}): React.ReactElement {
  const Icon = tone === 'info' ? Info : AlertCircle
  return (
    <div className={`callout callout-${tone}`}>
      <div className="callout-content">
        <Icon size={14} strokeWidth={1.7} />
        <div>{children}</div>
      </div>
    </div>
  )
}

export function EmptyState({
  title,
  description,
  icon,
  action
}: {
  title: string
  description: string
  icon?: React.ReactNode
  action?: React.ReactNode
}): React.ReactElement {
  return (
    <div className="empty-state">
      <div className="empty-state-icon">{icon ?? <Box size={18} strokeWidth={1.5} />}</div>
      <h3>{title}</h3>
      <p>{description}</p>
      {action && <div style={{ marginTop: 6 }}>{action}</div>}
    </div>
  )
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = 'Confirmar',
  onConfirm,
  onCancel
}: {
  open: boolean
  title: string
  message: string
  confirmLabel?: string
  onConfirm: () => void
  onCancel: () => void
}): React.ReactElement | null {
  if (!open) return null
  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
      <div className="modal-box">
        <h3 id="confirm-title" style={{ margin: 0, fontSize: 15 }}>{title}</h3>
        <p className="muted" style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{message}</p>
        <div className="row" style={{ justifyContent: 'flex-end' }}>
          <button className="btn" onClick={onCancel}>Cancelar</button>
          <button className="btn btn-primary" onClick={onConfirm}>{confirmLabel}</button>
        </div>
      </div>
    </div>
  )
}

export type Requirement = 'project' | 'model' | 'ollama' | 'exec' | 'publish' | 'download' | keyof BackendCapabilities['capabilities']

/**
 * Lista lo que falta para usar la pantalla, cada punto con el botón que lo resuelve.
 * No muestra nada si todo está listo.
 */
export function Requirements({ needs }: { needs: Requirement[] }): React.ReactElement | null {
  const { project, selectedModelId, backends, settings, setWorkspace, setProjectDialogOpen, refreshBackends } = useAppStore()
  const missing: Array<{ key: string; text: string; action: string; run: () => void }> = []
  const toSettings = (): void => setWorkspace('settings')
  for (const need of needs) {
    if (need === 'project' && !project)
      missing.push({ key: need, text: 'Abre o crea un proyecto: ahí se guardan ediciones, revisiones y resultados.', action: 'Crear proyecto', run: () => setProjectDialogOpen(true) })
    else if (need === 'model' && !selectedModelId)
      missing.push({ key: need, text: 'Importa o elige un modelo en Hub.', action: 'Ir a Hub', run: () => setWorkspace('model-hub') })
    else if (need === 'ollama' && backends && !backends.ollamaServerReachable)
      missing.push({ key: need, text: 'Ollama no responde. Ábrelo (o instálalo desde ollama.com) y reintenta.', action: 'Reintentar', run: () => void refreshBackends() })
    else if (need === 'exec' && settings && !settings.permissions.allowExternalCodeExec)
      missing.push({ key: need, text: 'Activa "Permitir procesos locales" en Ajustes para ejecutar Python, llama-quantize o mergekit.', action: 'Abrir Ajustes', run: toSettings })
    else if (need === 'download' && settings && !settings.permissions.allowNetworkDownloads)
      missing.push({ key: need, text: 'Activa "Permitir descargas de red" en Ajustes para descargar modelos.', action: 'Abrir Ajustes', run: toSettings })
    else if (need === 'publish' && settings && !settings.permissions.allowPublish)
      missing.push({ key: need, text: 'Activa "Permitir publicación remota" en Ajustes.', action: 'Abrir Ajustes', run: toSettings })
    else if (need in (backends?.capabilities ?? {})) {
      const cap = backends?.capabilities[need as keyof BackendCapabilities['capabilities']]
      if (cap && !cap.available) missing.push({ key: need, text: cap.reason, action: 'Ver Ajustes', run: toSettings })
    }
  }
  if (!missing.length) return null
  return (
    <div className="callout callout-warn requirements" role="status">
      <div className="callout-content" style={{ flexDirection: 'column', gap: 6, width: '100%' }}>
        <strong style={{ color: 'var(--text)' }}>Antes de empezar</strong>
        {missing.map((m) => (
          <div key={m.key} className="row" style={{ justifyContent: 'space-between', width: '100%', flexWrap: 'nowrap' }}>
            <span className="row" style={{ gap: 6, flexWrap: 'nowrap' }}>
              <AlertCircle size={13} strokeWidth={1.7} />
              {m.text}
            </span>
            <button className="btn btn-sm" onClick={m.run}>{m.action}</button>
          </div>
        ))}
      </div>
    </div>
  )
}
