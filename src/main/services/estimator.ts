import type {
  AblationAnalysisResult,
  HardwareFitResult,
  MemoryEstimate,
  TensorInfo
} from '../../shared/types'
import { bitsPerWeightForDtype } from './ggmlTypes'

export interface EstimateInput {
  paramCount: number
  dtype?: string
  bitsPerWeight?: number
  nLayers?: number
  nCtx?: number
  nHeads?: number
  nKvHeads?: number
  dModel?: number
  batchSize?: number
  kvBytesPerElement?: number
  loraRank?: number
  totalTensorBytes?: number
  vramMB?: number
  totalRamBytes?: number
  freeRamBytes?: number
}

export function evaluateHardwareFit(opts: {
  inferenceBytes: number
  weightsBytes: number
  kvCacheBytes: number
  nLayers: number
  vramMB?: number
  totalRamBytes?: number
  freeRamBytes?: number
}): HardwareFitResult {
  const vramBytes = opts.vramMB && opts.vramMB > 0 ? opts.vramMB * 1024 * 1024 : 0
  const usableVram = Math.round(vramBytes * 0.9) // reserve ~10% OS/display buffer
  const ramPool = opts.totalRamBytes && opts.totalRamBytes > 0 ? Math.round(opts.totalRamBytes * 0.82) : 0
  const nLayers = Math.max(1, opts.nLayers)
  const req = Math.max(1, opts.inferenceBytes)

  const vramRatio = usableVram > 0 ? Number((req / usableVram).toFixed(2)) : 0
  const ramRatio = ramPool > 0 ? Number((req / ramPool).toFixed(2)) : 0

  if (usableVram > 0 && req <= usableVram) {
    // Theoretical memory-bandwidth projection (~300-650 GB/s desktop GPU range)
    const minTps = Math.max(4, Math.round((280 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    const maxTps = Math.max(minTps + 5, Math.round((560 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    return {
      verdict: 'fits_vram',
      label: 'Cabe 100% en VRAM',
      gpuLayersRecommended: nLayers,
      totalLayers: nLayers,
      vramAvailableBytes: usableVram,
      ramAvailableBytes: ramPool,
      vramUsageRatio: vramRatio,
      ramUsageRatio: ramRatio,
      projectedTpsRange: { min: Math.min(minTps, 220), max: Math.min(maxTps, 320) },
      isTheoretical: true,
      notes: `Todas las capas (${nLayers}/${nLayers}) + KV cache caben en VRAM estimada disponible.`
    }
  }

  if (usableVram > 0 && ramPool > 0 && req <= usableVram + ramPool) {
    const fixedOverhead = Math.round(opts.kvCacheBytes * 0.5 + opts.weightsBytes * 0.08)
    const vramForLayers = Math.max(0, usableVram - fixedOverhead)
    const bytesPerLayer = Math.max(1, opts.weightsBytes / nLayers)
    const gpuLayers = Math.max(0, Math.min(nLayers - 1, Math.floor(vramForLayers / bytesPerLayer)))
    const minTps = Math.max(1, Math.round((45 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    const maxTps = Math.max(minTps + 2, Math.round((110 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    return {
      verdict: 'partial_offload',
      label: `Offload híbrido (${gpuLayers}/${nLayers} capas GPU)`,
      gpuLayersRecommended: gpuLayers,
      totalLayers: nLayers,
      vramAvailableBytes: usableVram,
      ramAvailableBytes: ramPool,
      vramUsageRatio: vramRatio,
      ramUsageRatio: ramRatio,
      projectedTpsRange: { min: Math.min(minTps, 90), max: Math.min(maxTps, 140) },
      isTheoretical: true,
      notes: `Recomendado offload de ~${gpuLayers}/${nLayers} capas a GPU y resto (o expertos MoE inactivos) en RAM del sistema.`
    }
  }

  if (ramPool > 0 && req <= ramPool) {
    const minTps = Math.max(1, Math.round((28 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    const maxTps = Math.max(minTps + 2, Math.round((65 * 1e9) / Math.max(opts.weightsBytes, 5e8)))
    return {
      verdict: 'cpu_only',
      label: 'Solo CPU / RAM',
      gpuLayersRecommended: 0,
      totalLayers: nLayers,
      vramAvailableBytes: usableVram,
      ramAvailableBytes: ramPool,
      vramUsageRatio: vramRatio,
      ramUsageRatio: ramRatio,
      projectedTpsRange: { min: Math.min(minTps, 60), max: Math.min(maxTps, 95) },
      isTheoretical: true,
      notes: 'Ejecutable en RAM del sistema por CPU; la latencia dependerá del ancho de banda DDR.'
    }
  }

  return {
    verdict: 'exceeds_ram',
    label: 'Excede memoria disponible',
    gpuLayersRecommended: 0,
    totalLayers: nLayers,
    vramAvailableBytes: usableVram,
    ramAvailableBytes: ramPool,
    vramUsageRatio: vramRatio,
    ramUsageRatio: ramRatio,
    isTheoretical: true,
    notes: 'Supera la RAM/VRAM utilizable estimada. Reduce contexto (num_ctx) o usa una cuantización menor (ej. Q4_K_M).'
  }
}

export function estimateModelResources(input: EstimateInput): MemoryEstimate {
  const params = Math.max(0, input.paramCount)
  const bpw =
    input.bitsPerWeight ??
    (input.dtype ? bitsPerWeightForDtype(input.dtype) : 16)

  const weightsBytes =
    input.totalTensorBytes && input.totalTensorBytes > 0 && !input.bitsPerWeight && !input.dtype
      ? input.totalTensorBytes
      : Math.round((params * bpw) / 8)

  const nLayers = input.nLayers ?? 32
  const nCtx = input.nCtx ?? 4096
  const nHeads = input.nHeads ?? 32
  const nKvHeads = input.nKvHeads ?? nHeads
  const dModel = input.dModel ?? 4096
  const headDim = nHeads > 0 ? Math.floor(dModel / nHeads) : 128
  const batch = input.batchSize ?? 1
  const kvBytesElem = input.kvBytesPerElement ?? 2 // FP16 KV cache by default

  const kvCacheBytes = Math.round(
    2 * nLayers * nCtx * nKvHeads * headDim * kvBytesElem * batch
  )

  const inferenceBytes = Math.round((weightsBytes + kvCacheBytes) * 1.1)

  // Full AdamW mixed precision: ~16 bytes/param (weights fp16 2 + fp32 master 4 + grad 2 + adam m,v 8) + activation buffer
  const activationBytes = Math.round(batch * nCtx * dModel * nLayers * 2 * 0.25)
  const fullTrainAdamWBytes = Math.round(params * 16 + activationBytes)

  // LoRA (16-bit base + trainable adapter ~1.5% params * 16 B)
  const loraRatio = input.loraRank ? Math.min(0.15, (input.loraRank / 16) * 0.015) : 0.015
  const loraTrainableParams = Math.round(params * loraRatio)
  const lora16TrainBytes = Math.round(params * 2 + loraTrainableParams * 16 + activationBytes * 0.5)

  // QLoRA (4-bit base + trainable adapter)
  const qlora4TrainBytes = Math.round((params * 4) / 8 + loraTrainableParams * 16 + activationBytes * 0.5)

  const flopsPerToken =
    params > 0 ? Math.round(2 * params + 2 * nLayers * nCtx * dModel) : undefined

  const hardwareFit =
    input.totalRamBytes || input.vramMB
      ? evaluateHardwareFit({
          inferenceBytes,
          weightsBytes,
          kvCacheBytes,
          nLayers,
          vramMB: input.vramMB,
          totalRamBytes: input.totalRamBytes,
          freeRamBytes: input.freeRamBytes
        })
      : undefined

  return {
    weightsBytes,
    kvCacheBytes,
    inferenceBytes,
    fullTrainAdamWBytes,
    lora16TrainBytes,
    qlora4TrainBytes,
    flopsPerToken,
    hardwareFit,
    isTheoretical: true,
    assumptions: `Estimación teórica: ${bpw.toFixed(2)} bits/peso, ctx=${nCtx}, capas=${nLayers}, kv_heads=${nKvHeads}, head_dim=${headDim}, batch=${batch}. La cuantización real incluye escalas/metadatos y el entrenamiento depende de activaciones y gradient checkpointing.`
  }
}

export function analyzeStaticAblation(
  tensors: TensorInfo[],
  targetId: string,
  targetLabel: string
): AblationAnalysisResult {
  const paramDelta = tensors.reduce((acc, t) => acc + t.nElements, 0)
  const byteDelta = tensors.reduce((acc, t) => acc + t.byteSize, 0)
  const names = tensors.map((t) => t.name.toLowerCase())

  const touchesEmbedOrHead =
    targetId === 'embed' ||
    targetId === 'output' ||
    names.some(
      (n) =>
        n.includes('token_embd') ||
        n.includes('embed_tokens') ||
        n.includes('wte') ||
        n.includes('lm_head') ||
        n === 'output.weight' ||
        n === 'output_norm.weight'
    )

  if (touchesEmbedOrHead) {
    return {
      targetId,
      targetLabel,
      verdict: 'breaks_model',
      affectedTensors: tensors.length,
      paramDelta,
      byteDelta,
      rationale:
        'Análisis topológico estático: este nodo contiene embeddings de vocabulario o cabezal de salida (lm_head/norma final). Su ablación rompe la proyección dimensional del modelo.',
      isStaticAnalysis: true
    }
  }

  const isSingleExpertOrSubblock =
    names.length > 0 &&
    names.every((n) => n.includes('exp') || n.includes('ffn') || n.includes('mlp') || n.includes('attn')) &&
    !names.some((n) => n.includes('norm'))

  if (isSingleExpertOrSubblock) {
    return {
      targetId,
      targetLabel,
      verdict: 'prunable_candidate',
      affectedTensors: tensors.length,
      paramDelta,
      byteDelta,
      rationale:
        'Análisis topológico estático: sub-bloque sobre flujo residual sin tensores de normalización ni vocabulario. Candidato viable para enmascarado/ablación controlada o pruning con prueba de perplejidad posterior.',
      isStaticAnalysis: true
    }
  }

  return {
    targetId,
    targetLabel,
    verdict: 'risky',
    affectedTensors: tensors.length,
    paramDelta,
    byteDelta,
    rationale:
      'Análisis topológico estático: capa residual completa (incluye normalizaciones o múltiples rutas). Su eliminación directa altera la escala de activaciones salvo reajuste o fine-tuning de recuperación.',
    isStaticAnalysis: true
  }
}
