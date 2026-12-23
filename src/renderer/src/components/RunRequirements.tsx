import React, { useEffect, useState } from 'react'
import { Check, Gauge, Minus, X } from 'lucide-react'
import type { MemoryEstimate, ModelRecord, OllamaBenchmarkResult, SystemInfo } from '../../../shared/types'
import { useAppStore } from '../store'
import { HardwareFitPill } from './Visuals'
import { formatBytes } from './Common'

type Status = 'ok' | 'partial' | 'no' | 'unknown'

const STATUS_TEXT: Record<Status, string> = { ok: 'Cabe', partial: 'Cabe en parte', no: 'No cabe', unknown: 'Sin datos' }

const STATUS_ICON: Record<Status, React.ReactElement> = {
  ok: <Check size={13} style={{ color: 'var(--green)' }} />,
  partial: <Minus size={13} style={{ color: 'var(--amber)' }} />,
  no: <X size={13} style={{ color: 'var(--red)' }} />,
  unknown: <Minus size={13} className="muted" />
}


/** Requisitos para ejecutar / entrenar un modelo, comparados con el equipo detectado. */
export function RunRequirements({
  model,
  estimate,
  systemInfo,
  ctx
}: {
  model: ModelRecord
  estimate: MemoryEstimate
  systemInfo: SystemInfo | null
  ctx: number
}): React.ReactElement {
  const fit = estimate.hardwareFit
  const notify = useAppStore((s) => s.notify)
  const [bench, setBench] = useState<OllamaBenchmarkResult | null>(null)
  const [benchRunning, setBenchRunning] = useState(false)
  useEffect(() => setBench(null), [model.id, ctx])
  const ollamaName = model.source === 'ollama-manifest' ? model.ollamaRef || model.name : undefined

  const runBenchmark = async (): Promise<void> => {
    if (!ollamaName) return
    setBenchRunning(true)
    try {
      setBench(await window.nf.ollamaBenchmark({ model: ollamaName, numCtx: ctx }))
    } catch (err) {
      notify('err', `No se pudo medir: ${(err as Error).message}`)
    } finally {
      setBenchRunning(false)
    }
  }
  const vram = systemInfo?.gpuVramMB ? systemInfo.gpuVramMB * 1024 * 1024 : 0
  const usableVram = vram * 0.9
  const ram = systemInfo?.totalMemBytes ?? 0
  const usableRam = ram * 0.82
  const disk = systemInfo?.diskFreeBytes
  const overhead = estimate.inferenceBytes - estimate.weightsBytes - estimate.kvCacheBytes
  const isGguf = model.format === 'gguf'

  // Entrenar con torch/bitsandbytes exige CUDA: una GPU integrada o AMD no cuenta.
  const hasCuda = /nvidia|geforce|rtx|quadro|tesla/i.test(systemInfo?.gpuName ?? '')
  const gpuCheck = (need: number): Status =>
    !systemInfo ? 'unknown' : !hasCuda || vram === 0 ? 'no' : need <= usableVram ? 'ok' : 'no'
  const trainNote = (fallback: string): string =>
    systemInfo && !hasCuda ? `Necesita GPU NVIDIA; tu GPU (${systemInfo.gpuName || 'ninguna'}) no sirve para entrenar` : fallback
  const runStatus: Status = !fit
    ? 'unknown'
    : fit.verdict === 'fits_vram'
      ? 'ok'
      : fit.verdict === 'exceeds_ram'
        ? 'no'
        : 'partial'

  const rows: Array<{ use: string; need: number; where: string; status: Status; note: string }> = [
    {
      use: `Ejecutar (contexto ${Math.round(ctx / 1024)}k)`,
      need: estimate.inferenceBytes,
      where: 'VRAM ideal · si no, VRAM + RAM',
      status: runStatus,
      note: fit
        ? fit.verdict === 'fits_vram'
          ? `Todo en GPU (${fit.totalLayers} capas)`
          : fit.verdict === 'partial_offload'
            ? `${fit.gpuLayersRecommended}/${fit.totalLayers} capas en GPU, resto en RAM`
            : fit.verdict === 'cpu_only'
              ? 'Solo CPU: funciona, pero lento'
              : 'No cabe: baja el contexto o usa una cuantización menor'
        : 'Sin datos del equipo'
    },
    {
      use: 'Ejecutar solo con CPU',
      need: estimate.inferenceBytes,
      where: 'RAM',
      status: !systemInfo ? 'unknown' : estimate.inferenceBytes <= usableRam ? 'ok' : 'no',
      note: `RAM utilizable ~${formatBytes(usableRam)}`
    },
    {
      use: 'QLoRA 4-bit (entrenar)',
      need: estimate.qlora4TrainBytes,
      where: 'VRAM (GPU NVIDIA con CUDA)',
      status: gpuCheck(estimate.qlora4TrainBytes),
      note: trainNote('La opción de entreno más ligera')
    },
    {
      use: 'LoRA 16-bit (entrenar)',
      need: estimate.lora16TrainBytes,
      where: 'VRAM',
      status: gpuCheck(estimate.lora16TrainBytes),
      note: trainNote('Más calidad que QLoRA, el doble de memoria')
    },
    {
      use: 'Ajuste completo (AdamW)',
      need: estimate.fullTrainAdamWBytes,
      where: 'VRAM (varias GPU si no cabe)',
      status: gpuCheck(estimate.fullTrainAdamWBytes),
      note: trainNote('~16 bytes por parámetro')
    },
    {
      use: 'Disco',
      need: estimate.weightsBytes,
      where: 'Almacenamiento',
      status: disk === undefined ? 'unknown' : estimate.weightsBytes <= disk ? 'ok' : 'no',
      note: disk !== undefined ? `Libre: ${formatBytes(disk)}` : 'Espacio libre no detectado'
    }
  ]

  return (
    <div className="card">
      <div className="card-header" style={{ marginBottom: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <h4 className="card-title">Requisitos para ejecutar {model.name}</h4>
          {fit && <HardwareFitPill fit={fit} />}
        </div>
        <span className="pill" title={estimate.assumptions}>
          Estimación
        </span>
      </div>

      <div className="muted" style={{ fontSize: 12, marginBottom: 10 }}>
        Tu equipo:{' '}
        {systemInfo
          ? `${systemInfo.gpuName || 'sin GPU detectada'}${vram ? ` (${formatBytes(vram)} VRAM)` : ''} · ${formatBytes(ram)} RAM · ${systemInfo.cpuModel} (${systemInfo.cpuCores} hilos)`
          : 'detectando…'}
      </div>

      <div className="grid-4" style={{ marginBottom: 12 }}>
        <div className="stat-tile">
          <div className="stat-tile-label">Pesos</div>
          <div className="stat-tile-value">{formatBytes(estimate.weightsBytes)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>
            {model.quantization || model.format.toUpperCase()} · fijo, no depende del contexto
          </div>
        </div>
        <div className="stat-tile">
          <div className="stat-tile-label">Caché KV a {Math.round(ctx / 1024)}k</div>
          <div className="stat-tile-value">{formatBytes(estimate.kvCacheBytes)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>Crece con el contexto (FP16)</div>
        </div>
        <div className="stat-tile">
          <div className="stat-tile-label">Buffers de cómputo</div>
          <div className="stat-tile-value">{formatBytes(overhead)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>~10 % extra del runtime</div>
        </div>
        <div className="stat-tile">
          <div className="stat-tile-label">Total para ejecutar</div>
          <div className="stat-tile-value">{formatBytes(estimate.inferenceBytes)}</div>
          <div className="muted" style={{ fontSize: 10.5 }}>
            {fit?.projectedTpsRange
              ? `~${fit.projectedTpsRange.min}–${fit.projectedTpsRange.max} tok/s (teórico)`
              : 'Velocidad no estimable'}
          </div>
        </div>
      </div>

      <table className="table" style={{ marginBottom: 10 }}>
        <thead>
          <tr>
            <th style={{ width: 22 }} aria-label="Estado" />
            <th>Uso</th>
            <th>Memoria necesaria</th>
            <th>Dónde</th>
            <th>En tu equipo</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.use}>
              <td><span role="img" aria-label={STATUS_TEXT[r.status]} title={STATUS_TEXT[r.status]}>{STATUS_ICON[r.status]}</span></td>
              <td>{r.use}</td>
              <td className="mono">{formatBytes(r.need)}</td>
              <td className="muted">{r.where}</td>
              <td className="muted">{r.note}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
        <div>
          <strong>Contexto máximo:</strong>{' '}
          {estimate.maxCtxFullGpu
            ? `entero en GPU hasta ${Math.round(estimate.maxCtxFullGpu / 1024)}k tokens`
            : 'no cabe entero en tu GPU (usa offload GPU + RAM)'}
          ; en RAM hasta{' '}
          {estimate.maxCtxRam ? `${Math.round(estimate.maxCtxRam / 1024)}k tokens` : 'ninguno (no cabe)'}
          {model.contextLength ? ` (el modelo admite ${Math.round(model.contextLength / 1024)}k)` : ''}.
        </div>
        <div>
          <strong>Software para ejecutarlo:</strong>{' '}
          {isGguf ? 'Ollama o llama.cpp (no necesita Python).' : 'transformers + torch, o conviértelo a GGUF para Ollama.'}
        </div>
        <div>
          <strong>Software para entrenarlo:</strong> Python con torch, transformers, peft, trl y datasets
          (bitsandbytes para QLoRA).{' '}
          {isGguf && 'Un GGUF no se entrena: hace falta la versión Hugging Face (safetensors) del mismo modelo.'}
        </div>
      </div>

      <div className="row" style={{ gap: 10, marginTop: 10, flexWrap: 'wrap' }}>
        <button
          className="btn btn-sm"
          disabled={!ollamaName || benchRunning}
          onClick={() => void runBenchmark()}
          title={
            ollamaName
              ? `Genera 128 tokens con Ollama a ${Math.round(ctx / 1024)}k de contexto y lee la memoria real`
              : 'Solo para modelos de Ollama. Crea uno desde Exportar > Modelfile.'
          }
        >
          <Gauge size={13} /> {benchRunning ? 'Midiendo…' : 'Medir real'}
        </button>
        {bench ? (
          <span style={{ fontSize: 12 }}>
            <strong>Medido con Ollama:</strong> {bench.tokensPerSec} tok/s generando · {bench.promptTokensPerSec} tok/s
            leyendo el prompt · carga {(bench.loadMs / 1000).toFixed(1)} s
            {bench.loadedBytes !== undefined &&
              ` · ocupa ${formatBytes(bench.loadedBytes)} (${bench.gpuPercent ?? 0} % en GPU)`}
          </span>
        ) : (
          <span className="muted" style={{ fontSize: 11.5 }}>
            {ollamaName
              ? 'Las cifras de arriba son estimaciones; «Medir real» las comprueba en tu equipo.'
              : 'La medición real necesita el modelo en Ollama.'}
          </span>
        )}
      </div>

      <div className="muted" style={{ marginTop: 8, fontSize: 11 }}>
        {estimate.assumptions}
      </div>
    </div>
  )
}
