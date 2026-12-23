import React, { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Zap } from 'lucide-react'
import type { HardwareFitResult, ModelInspection } from '../../../shared/types'
import { EmptyState, Requirements, formatBytes, rowAction } from '../components/Common'
import { HardwareFitPill } from '../components/Visuals'
import { useAppStore } from '../store'

const QUANT_PROFILES = [
  { name: 'Q2_K', bpw: 3.16, desc: 'Mínimo tamaño; pérdida de calidad notable' },
  { name: 'Q3_K_M', bpw: 4, desc: 'Para poca memoria; pierde calidad frente a Q4' },
  { name: 'Q4_K_M', bpw: 4.85, desc: 'Equilibrio recomendado calidad / VRAM' },
  { name: 'Q4_0', bpw: 4.5, desc: '4 bits clásico por bloques de 32' },
  { name: 'Q5_K_M', bpw: 5.65, desc: 'Alta retención semántica con huella moderada' },
  { name: 'Q6_K', bpw: 6.56, desc: 'Casi indistinguible de FP16 en tareas generales' },
  { name: 'Q8_0', bpw: 8.5, desc: '8 bits con degradación mínima' },
  { name: 'F16', bpw: 16, desc: '16 bits sin cuantización de bloques' }
]

export function OptimizationLab(): React.ReactElement {
  const { models, selectedModelId, backends, systemInfo, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null
  const [targetQuant, setTargetQuant] = useState('Q4_K_M')
  const [ctxLen, setCtxLen] = useState(4096)
  const [insp, setInsp] = useState<ModelInspection | null>(null)
  const [fits, setFits] = useState<Record<string, HardwareFitResult>>({})

  const tableRows = useMemo(() => {
    const params = model?.paramCount || 0
    return QUANT_PROFILES.map((p) => ({
      ...p,
      estimatedBytes: Math.round((params * p.bpw) / 8)
    }))
  }, [model])

  useEffect(() => {
    setInsp(null)
    if (model) void window.nf.libraryGetInspection(model.id).then(setInsp).catch(() => setInsp(null))
  }, [model?.id])

  useEffect(() => {
    if (!model || model.paramCount <= 0 || !systemInfo) return
    let cancelled = false
    void Promise.all(
      QUANT_PROFILES.map(async (p) => {
        const est = await window.nf.estimateResources({
          modelId: model.id,
          paramCount: model.paramCount,
          bitsPerWeight: p.bpw,
          nLayers: model.blockCount,
          nHeads: insp?.headCount,
          nKvHeads: insp?.headCountKv,
          dModel: insp?.embeddingLength,
          nCtx: ctxLen,
          vramMB: systemInfo.gpuVramMB,
          totalRamBytes: systemInfo.totalMemBytes,
          freeRamBytes: systemInfo.freeMemBytes
        })
        return [p.name, est.hardwareFit] as const
      })
    ).then((pairs) => {
      if (cancelled) return
      const next: Record<string, HardwareFitResult> = {}
      for (const [k, v] of pairs) if (v) next[k] = v
      setFits(next)
    }).catch(() => {
      if (!cancelled) setFits({})
    })
    return () => {
      cancelled = true
    }
  }, [model, ctxLen, systemInfo, insp])

  const handleQuantize = async (): Promise<void> => {
    if (!model) return
    const outPath = await window.nf.saveFile({
      title: `Guardar modelo cuantizado (${targetQuant})`,
      defaultPath: `${model.name.replace(/\.gguf$/i, '')}-${targetQuant}.gguf`
    })
    if (!outPath) return
    try {
      await window.nf.runQuantizeGguf({ modelId: model.id, outPath, quantType: targetQuant })
      notify('info', `Cuantización ${targetQuant} en cola`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  if (!model) {
    return (
      <EmptyState
        title="Optimization Lab sin modelo activo"
        description="Selecciona un modelo en Model Hub para proyectar el ajuste en VRAM/offload de cada cuantización y ejecutar llama-quantize."
      />
    )
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Optimization Lab</h1>
          <p className="workspace-subtitle">
            {model.name} · Comparativa de perfiles GGUF y offload recomendado en tu equipo.
          </p>
        </div>
        <div className="row">
          <select
            className="select"
            value={ctxLen}
            onChange={(e) => setCtxLen(Number(e.target.value))}
            title="Contexto objetivo"
          >
            <option value={2048}>Ctx 2k</option>
            <option value={4096}>Ctx 4k</option>
            <option value={8192}>Ctx 8k</option>
            <option value={32768}>Ctx 32k</option>
          </select>
          <select aria-label="Cuantización de destino" className="select" value={targetQuant} onChange={(e) => setTargetQuant(e.target.value)}>
            {QUANT_PROFILES.map((p) => (
              <option key={p.name} value={p.name}>
                {p.name}
              </option>
            ))}
          </select>
          <button
            className="btn btn-primary"
            disabled={!backends?.capabilities.quantizeGguf.available || model.format !== 'gguf'}
            title={model.format !== 'gguf' ? 'Solo se pueden cuantizar modelos GGUF' : undefined}
            onClick={() => void handleQuantize()}
          >
            <Zap size={14} /> Cuantizar
          </button>
        </div>
      </div>

      <Requirements needs={['model', 'exec', 'quantizeGguf']} />
      {model.format !== 'gguf' && (
        <div className="muted" style={{ fontSize: 12 }}>Cuantizar solo funciona con modelos GGUF; el modelo actual es {model.format}.</div>
      )}
      <div className="muted" style={{ fontSize: 12 }}>Cuantización actual: {model.quantization || 'desconocida'}</div>
      {model.format === 'gguf' && model.quantization && !/^(F16|BF16|F32)$/i.test(model.quantization) && (
        <div className="banner banner-err">
          <AlertTriangle size={13} /> Re-cuantizar un modelo ya cuantizado pierde calidad; mejor partir de F16.
        </div>
      )}


      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <table className="table">
          <thead>
            <tr>
              <th>Perfil</th>
              <th>Bits/peso</th>
              <th>Pesos aprox. (estimación)</th>
              <th>Ajuste hardware ({ctxLen / 1024}k ctx, estimación)</th>
              <th>tok/s (estimación)</th>
              <th>Notas</th>
            </tr>
          </thead>
          <tbody>
            {tableRows.map((r) => {
              const fit = fits[r.name]
              return (
                <tr
                  key={r.name}
                  {...rowAction(() => setTargetQuant(r.name))}
                  aria-current={targetQuant === r.name || undefined}
                  style={{
                    cursor: 'pointer',
                    background: targetQuant === r.name ? 'var(--accent-soft)' : undefined
                  }}
                >
                  <td className="mono"><strong>{r.name}</strong></td>
                  <td className="mono">{r.bpw}</td>
                  <td className="mono">{formatBytes(r.estimatedBytes)}</td>
                  <td>{fit ? <HardwareFitPill fit={fit} /> : '—'}</td>
                  <td className="mono">
                    {fit?.projectedTpsRange ? `${fit.projectedTpsRange.min}–${fit.projectedTpsRange.max}` : '—'}
                  </td>
                  <td className="muted">{r.desc}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </>
  )
}
