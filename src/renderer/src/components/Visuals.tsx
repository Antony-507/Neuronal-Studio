import React from 'react'
import type { HardwareFitResult, MemoryEstimate } from '../../../shared/types'
import { formatBytes } from './Common'

export function HardwareFitPill({ fit }: { fit: HardwareFitResult }): React.ReactElement {
  const cls =
    fit.verdict === 'fits_vram'
      ? 'pill-ok'
      : fit.verdict === 'partial_offload'
        ? 'pill-info'
        : fit.verdict === 'cpu_only'
          ? 'pill-warn'
          : 'pill-err'
  return (
    <span className={`pill ${cls}`} title={fit.notes}>
      {fit.label}
    </span>
  )
}

export function EstimateCard({
  estimate,
  compact = false
}: {
  estimate: MemoryEstimate
  compact?: boolean
}): React.ReactElement {
  const fit = estimate.hardwareFit

  return (
    <div className="card">
      <div className="card-header" style={{ marginBottom: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <h4 className="card-title">Compatibilidad y huella de memoria</h4>
          {fit && <HardwareFitPill fit={fit} />}
        </div>
        <span className="pill" title={estimate.assumptions}>
          Proyección teórica
        </span>
      </div>

      <div className={compact ? 'grid-3' : 'grid-4'}>
        <div className="stat-tile">
          <div className="stat-tile-label">Inferencia (Pesos + KV)</div>
          <div className="stat-tile-value">{formatBytes(estimate.inferenceBytes)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>
            Pesos {formatBytes(estimate.weightsBytes)} · KV {formatBytes(estimate.kvCacheBytes)}
          </div>
        </div>
        <div className="stat-tile">
          <div className="stat-tile-label">QLoRA 4-bit (entreno)</div>
          <div className="stat-tile-value">{formatBytes(estimate.qlora4TrainBytes)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>LoRA 16-bit: {formatBytes(estimate.lora16TrainBytes)}</div>
        </div>
        <div className="stat-tile">
          <div className="stat-tile-label">Offload GPU sugerido</div>
          <div className="stat-tile-value">
            {fit ? `${fit.gpuLayersRecommended} / ${fit.totalLayers} capas` : '—'}
          </div>
          <div className="muted" style={{ fontSize: 10.5 }}>
            {fit?.projectedTpsRange
              ? `~${fit.projectedTpsRange.min}–${fit.projectedTpsRange.max} tok/s teóric.`
              : 'Full AdamW: ' + formatBytes(estimate.fullTrainAdamWBytes)}
          </div>
        </div>
        {!compact && (
          <div className="stat-tile">
            <div className="stat-tile-label">Full SFT (AdamW)</div>
            <div className="stat-tile-value">{formatBytes(estimate.fullTrainAdamWBytes)}</div>
            {estimate.flopsPerToken !== undefined && (
              <div className="muted" style={{ fontSize: 10.5 }}>
                {(estimate.flopsPerToken / 1e9).toFixed(1)} GFLOPs/tok
              </div>
            )}
          </div>
        )}
      </div>

      {fit && (
        <div className="muted" style={{ marginTop: 8, fontSize: 11.5 }}>
          {fit.notes}
        </div>
      )}
    </div>
  )
}

export function Histogram({
  bins
}: {
  bins: { binStart: number; binEnd: number; count: number }[]
}): React.ReactElement {
  const maxCount = Math.max(1, ...bins.map((b) => b.count))
  const width = 420
  const height = 104
  const barW = width / Math.max(1, bins.length)

  return (
    <svg
      viewBox={`0 0 ${width} ${height + 18}`}
      style={{ width: '100%', maxWidth: 460, height: 124, display: 'block' }}
      role="img"
      aria-label="Histograma de valores del tensor"
    >
      {bins.map((b, i) => {
        const h = (b.count / maxCount) * height
        return (
          <rect
            key={i}
            x={i * barW}
            y={height - h}
            width={Math.max(1, barW - 1)}
            height={h}
            fill="var(--accent)"
            opacity={0.85}
            rx={1}
          >
            <title>{`[${b.binStart.toExponential(2)}, ${b.binEnd.toExponential(2)}]: ${b.count}`}</title>
          </rect>
        )
      })}
      <text x={0} y={height + 14} fill="var(--text-muted)" fontSize="10">
        {bins[0]?.binStart.toExponential(2)}
      </text>
      <text x={width} y={height + 14} textAnchor="end" fill="var(--text-muted)" fontSize="10">
        {bins[bins.length - 1]?.binEnd.toExponential(2)}
      </text>
    </svg>
  )
}
