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
  /** Capas que guardan KV propio (de kvLayersFromGguf); si falta se usa la fórmula clásica. */
  kvLayers?: KvLayer[]
  /** Contexto máximo del modelo, para calcular hasta dónde cabe. */
  modelMaxCtx?: number
  /** Longitud de secuencia para estimar entrenamiento (por defecto 2048). */
  trainSeqLen?: number
}

export interface KvLayer {
  /** Elementos de K+V por token en esta capa (kv_heads × (key_len + value_len)). */
  kvDim: number
  /** Ventana deslizante: la caché no crece más allá de este número de tokens. */
  window?: number
}

/**
 * Geometría real de la caché KV a partir de los metadatos GGUF: cabezas KV por capa,
 * longitudes de clave/valor, ventana deslizante (SWA) y capas que comparten KV.
 */
export function kvLayersFromGguf(kv: Record<string, unknown>): KvLayer[] {
  const arch = String(kv['general.architecture'] ?? '')
  const g = (k: string): unknown => kv[`${arch}.${k}`]
  const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
  const blocks = num(g('block_count')) ?? 0
  const heads = num(g('attention.head_count')) ?? (Array.isArray(g('attention.head_count')) ? Number((g('attention.head_count') as number[])[0]) : 0)
  const embd = num(g('embedding_length')) ?? 0
  if (!blocks || !heads || !embd) return []
  const kvHeadsRaw = g('attention.head_count_kv')
  const keyLen = num(g('attention.key_length')) ?? embd / heads
  const valLen = num(g('attention.value_length')) ?? keyLen
  const keyLenSwa = num(g('attention.key_length_swa')) ?? keyLen
  const valLenSwa = num(g('attention.value_length_swa')) ?? valLen
  const window = num(g('attention.sliding_window'))
  const pattern = g('attention.sliding_window_pattern')
  const shared = num(g('attention.shared_kv_layers')) ?? 0

  const layers: KvLayer[] = []
  for (let i = 0; i < blocks - shared; i++) {
    const kvHeads = Array.isArray(kvHeadsRaw) ? Number(kvHeadsRaw[i] ?? 0) : (num(kvHeadsRaw) ?? heads)
    if (!kvHeads) continue // capas sin atención (p. ej. recurrentes) no guardan KV
    const isSwa =
      window !== undefined &&
      (Array.isArray(pattern) ? Boolean(pattern[i]) : typeof pattern === 'number' && pattern > 1 ? (i + 1) % pattern !== 0 : false)
    layers.push(
      isSwa ? { kvDim: kvHeads * (keyLenSwa + valLenSwa), window } : { kvDim: kvHeads * (keyLen + valLen) }
    )
  }
  return layers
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

  // El tamaño real de los tensores incluye escalas de cuantización: es más exacto que bits/peso.
  const weightsBytes =
    input.bitsPerWeight === undefined && input.totalTensorBytes && input.totalTensorBytes > 0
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

  const kvAt = (ctx: number): number =>
    input.kvLayers && input.kvLayers.length > 0
      ? input.kvLayers.reduce((acc, l) => acc + Math.min(ctx, l.window ?? ctx) * l.kvDim * kvBytesElem * batch, 0)
      : 2 * nLayers * ctx * nKvHeads * headDim * kvBytesElem * batch
  const kvCacheBytes = Math.round(kvAt(nCtx))
  // +10 %: buffers de cómputo del runtime (llama.cpp / Ollama).
  const inferAt = (ctx: number): number => Math.round((weightsBytes + kvAt(ctx)) * 1.1)
  const inferenceBytes = inferAt(nCtx)

  const usableVram = input.vramMB && input.vramMB > 0 ? input.vramMB * 1024 * 1024 * 0.9 : 0
  const ramPool = input.totalRamBytes && input.totalRamBytes > 0 ? input.totalRamBytes * 0.82 : 0
  const maxModelCtx = input.modelMaxCtx && input.modelMaxCtx > 0 ? input.modelMaxCtx : 131072
  const ctxCandidates: number[] = []
  for (let c = 2048; c < maxModelCtx; c *= 2) ctxCandidates.push(c)
  ctxCandidates.push(maxModelCtx)
  const largestFitting = (pool: number): number | undefined =>
    pool > 0 ? [...ctxCandidates].reverse().find((c) => inferAt(c) <= pool) : undefined
  const maxCtxFullGpu = largestFitting(usableVram)
  const maxCtxRam = largestFitting(ramPool)

  // Full AdamW mixed precision: ~16 bytes/param (weights fp16 2 + fp32 master 4 + grad 2 + adam m,v 8) + activation buffer
  const trainSeq = input.trainSeqLen ?? 2048
  const activationBytes = Math.round(batch * trainSeq * dModel * nLayers * 2 * 0.25)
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
    maxCtxFullGpu,
    maxCtxRam,
    trainSeqLen: trainSeq,
    isTheoretical: true,
    assumptions: `Estimación teórica: ${bpw.toFixed(2)} bits/peso, ctx=${nCtx}, capas=${nLayers}, kv_heads=${nKvHeads}, head_dim=${headDim}, batch=${batch}${input.kvLayers?.length ? `, KV real de ${input.kvLayers.length} capas (${input.kvLayers.filter((l) => l.window).length} con ventana deslizante)` : ''}; entrenamiento con secuencias de ${trainSeq} tokens. La cuantización real incluye escalas/metadatos y el entrenamiento depende de activaciones y gradient checkpointing.`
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
