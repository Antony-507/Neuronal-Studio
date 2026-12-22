import { describe, expect, it } from 'vitest'
import fixtures from './fixtures/ggml-dequant.json'
import { decodeElementsFromBuffer } from '../src/main/services/tensorStats'

// Valores de referencia generados con gguf-py (llama.cpp) sobre bloques aleatorios.
describe('dequantización GGML igual que llama.cpp', () => {
  for (const [dtype, fx] of Object.entries(fixtures as Record<string, { hex: string; values: number[] }>)) {
    it(dtype, () => {
      const got = decodeElementsFromBuffer(Buffer.from(fx.hex, 'hex'), dtype, fx.values.length)
      expect(got).toHaveLength(fx.values.length)
      got.forEach((v, i) => expect(v).toBeCloseTo(fx.values[i], 4))
    })
  }
})
