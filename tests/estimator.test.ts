import { describe, expect, it } from 'vitest'
import { deterministicSplit } from '../src/main/services/datasets'
import { estimateModelResources, kvLayersFromGguf } from '../src/main/services/estimator'

describe('Memory estimator & deterministic dataset split', () => {
  it('matches theoretical weights formulas for 4B BF16, 4B 4-bit, and 31B BF16', () => {
    const e4bBf16 = estimateModelResources({ paramCount: 4_000_000_000, dtype: 'BF16' })
    expect(e4bBf16.weightsBytes).toBe(8_000_000_000)
    expect(e4bBf16.isTheoretical).toBe(true)

    const e4b4bit = estimateModelResources({ paramCount: 4_000_000_000, bitsPerWeight: 4 })
    expect(e4b4bit.weightsBytes).toBe(2_000_000_000)

    const e31bBf16 = estimateModelResources({ paramCount: 31_000_000_000, dtype: 'BF16' })
    expect(e31bBf16.weightsBytes).toBe(62_000_000_000)
  })

  it('produces identical dataset splits with the same seed', () => {
    const items = Array.from({ length: 100 }, (_, i) => i)
    const s1 = deterministicSplit(items, 12345, { train: 80, val: 10, test: 10 })
    const s2 = deterministicSplit(items, 12345, { train: 80, val: 10, test: 10 })
    const s3 = deterministicSplit(items, 99999, { train: 80, val: 10, test: 10 })

    expect(s1).toEqual(s2)
    expect(s1.train).not.toEqual(s3.train)
    expect(s1.train.length + s1.val.length + s1.test.length).toBe(100)
  })
})

describe('KV cache con geometría real del GGUF', () => {
  // Metadatos reales de gemma4:e2b (Ollama)
  const pattern = Array.from({ length: 35 }, (_, i) => (i + 1) % 5 !== 0)
  const kv = {
    'general.architecture': 'gemma4',
    'gemma4.block_count': 35,
    'gemma4.embedding_length': 1536,
    'gemma4.attention.head_count': 8,
    'gemma4.attention.head_count_kv': 1,
    'gemma4.attention.key_length': 512,
    'gemma4.attention.value_length': 512,
    'gemma4.attention.key_length_swa': 256,
    'gemma4.attention.value_length_swa': 256,
    'gemma4.attention.sliding_window': 512,
    'gemma4.attention.sliding_window_pattern': pattern,
    'gemma4.attention.shared_kv_layers': 20
  }

  it('cuenta solo capas con KV propio y limita las de ventana deslizante', () => {
    const layers = kvLayersFromGguf(kv)
    expect(layers).toHaveLength(15)
    expect(layers.filter((l) => !l.window)).toEqual([
      { kvDim: 1024 }, { kvDim: 1024 }, { kvDim: 1024 }
    ])
    expect(layers.filter((l) => l.window)).toHaveLength(12)
    expect(layers.find((l) => l.window)).toEqual({ kvDim: 512, window: 512 })
  })

  it('a 128k el KV de gemma4 e2b ronda 0,8 GB, no 70 GB', () => {
    const est = estimateModelResources({
      paramCount: 4_647_450_147, dtype: 'Q6_K', nLayers: 35, nCtx: 131072,
      totalTensorBytes: 3_486_673_036, kvLayers: kvLayersFromGguf(kv)
    })
    expect(est.kvCacheBytes).toBe(3 * 131072 * 1024 * 2 + 12 * 512 * 512 * 2)
    expect(est.weightsBytes).toBe(3_486_673_036)
  })

  it('el entrenamiento usa longitud de secuencia de entreno, no el contexto', () => {
    const a = estimateModelResources({ paramCount: 1e9, nCtx: 4096 })
    const b = estimateModelResources({ paramCount: 1e9, nCtx: 131072 })
    expect(b.qlora4TrainBytes).toBe(a.qlora4TrainBytes)
  })

  it('calcula el contexto máximo que cabe en VRAM y en RAM', () => {
    const est = estimateModelResources({
      paramCount: 4_647_450_147, dtype: 'Q6_K', nLayers: 35, nCtx: 4096,
      totalTensorBytes: 3_486_673_036, kvLayers: kvLayersFromGguf(kv), modelMaxCtx: 131072,
      vramMB: 6144, totalRamBytes: 16 * 1024 ** 3
    })
    expect(est.maxCtxFullGpu).toBe(131072)
    expect(est.maxCtxRam).toBe(131072)
  })
})
