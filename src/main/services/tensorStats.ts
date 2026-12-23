import fs from 'fs/promises'
import type { TensorInfo, TensorStatsResult } from '../../shared/types'

export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15
  const e = (h & 0x7c00) >> 10
  const f = h & 0x03ff
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024)
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -1 : 1) * Infinity
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024)
}

export function bfloat16ToFloat32(bf: number): number {
  const buf = new ArrayBuffer(4)
  const view = new DataView(buf)
  view.setUint32(0, (bf & 0xffff) << 16, false)
  return view.getFloat32(0, false)
}

// ---- Dequantización por bloques: traducción directa de dequantize_row_* de ggml-quants.c ----
type BlockDecoder = { blockSize: number; typeSize: number; decode: (b: Buffer, o: number, out: number[]) => void }

const f16 = (b: Buffer, o: number): number => float16ToFloat32(b.readUInt16LE(o))
const IQ4_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

/** Escala y mínimo de 6 bits empaquetados de Q4_K / Q5_K. */
function scaleMinK4(j: number, b: Buffer, o: number): [number, number] {
  if (j < 4) return [b[o + j] & 63, b[o + j + 4] & 63]
  return [(b[o + j + 4] & 0xf) | ((b[o + j - 4] >> 6) << 4), (b[o + j + 4] >> 4) | ((b[o + j] >> 6) << 4)]
}

const BLOCK_DECODERS: Record<string, BlockDecoder> = {
  Q4_1: {
    blockSize: 32,
    typeSize: 20,
    decode: (b, o, out) => {
      const d = f16(b, o), m = f16(b, o + 2)
      const y = new Array<number>(32)
      for (let j = 0; j < 16; j++) {
        y[j] = (b[o + 4 + j] & 0xf) * d + m
        y[j + 16] = (b[o + 4 + j] >> 4) * d + m
      }
      out.push(...y)
    }
  },
  Q5_0: {
    blockSize: 32,
    typeSize: 22,
    decode: (b, o, out) => {
      const d = f16(b, o), qh = b.readUInt32LE(o + 2)
      const y = new Array<number>(32)
      for (let j = 0; j < 16; j++) {
        const xh0 = ((qh >>> j) << 4) & 0x10
        const xh1 = (qh >>> (j + 12)) & 0x10
        y[j] = (((b[o + 6 + j] & 0xf) | xh0) - 16) * d
        y[j + 16] = (((b[o + 6 + j] >> 4) | xh1) - 16) * d
      }
      out.push(...y)
    }
  },
  Q5_1: {
    blockSize: 32,
    typeSize: 24,
    decode: (b, o, out) => {
      const d = f16(b, o), m = f16(b, o + 2), qh = b.readUInt32LE(o + 4)
      const y = new Array<number>(32)
      for (let j = 0; j < 16; j++) {
        const xh0 = ((qh >>> j) << 4) & 0x10
        const xh1 = (qh >>> (j + 12)) & 0x10
        y[j] = ((b[o + 8 + j] & 0xf) | xh0) * d + m
        y[j + 16] = ((b[o + 8 + j] >> 4) | xh1) * d + m
      }
      out.push(...y)
    }
  },
  Q2_K: {
    blockSize: 256,
    typeSize: 84,
    decode: (b, o, out) => {
      const d = f16(b, o + 80), dmin = f16(b, o + 82)
      let q = o + 16
      let is = 0
      for (let n = 0; n < 256; n += 128) {
        let shift = 0
        for (let j = 0; j < 4; j++) {
          for (const half of [0, 16]) {
            const sc = b[o + is++]
            const dl = d * (sc & 0xf), ml = dmin * (sc >> 4)
            for (let l = 0; l < 16; l++) out.push(dl * ((b[q + l + half] >> shift) & 3) - ml)
          }
          shift += 2
        }
        q += 32
      }
    }
  },
  Q3_K: {
    blockSize: 256,
    typeSize: 110,
    decode: (b, o, out) => {
      const d = f16(b, o + 108)
      const hm = o, sOff = o + 96
      const a0 = b.readUInt32LE(sOff), a1 = b.readUInt32LE(sOff + 4), tmp = b.readUInt32LE(sOff + 8)
      const k1 = 0x03030303, k2 = 0x0f0f0f0f
      const aux = Buffer.alloc(16)
      aux.writeUInt32LE((((a0 & k2) | (((tmp >>> 0) & k1) << 4)) >>> 0), 0)
      aux.writeUInt32LE((((a1 & k2) | (((tmp >>> 2) & k1) << 4)) >>> 0), 4)
      aux.writeUInt32LE(((((a0 >>> 4) & k2) | (((tmp >>> 4) & k1) << 4)) >>> 0), 8)
      aux.writeUInt32LE(((((a1 >>> 4) & k2) | (((tmp >>> 6) & k1) << 4)) >>> 0), 12)
      let q = o + 32
      let is = 0
      let m = 1
      for (let n = 0; n < 256; n += 128) {
        let shift = 0
        for (let j = 0; j < 4; j++) {
          for (const half of [0, 16]) {
            const dl = d * (aux.readInt8(is++) - 32)
            for (let l = 0; l < 16; l++) {
              const v = (b[q + l + half] >> shift) & 3
              out.push(dl * (v - (b[hm + l + half] & m ? 0 : 4)))
            }
          }
          shift += 2
          m <<= 1
        }
        q += 32
      }
    }
  },
  Q4_K: {
    blockSize: 256,
    typeSize: 144,
    decode: (b, o, out) => {
      const d = f16(b, o), dmin = f16(b, o + 2)
      let q = o + 16
      for (let j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
        const [s1, m1] = scaleMinK4(is, b, o + 4)
        const [s2, m2] = scaleMinK4(is + 1, b, o + 4)
        for (let l = 0; l < 32; l++) out.push(d * s1 * (b[q + l] & 0xf) - dmin * m1)
        for (let l = 0; l < 32; l++) out.push(d * s2 * (b[q + l] >> 4) - dmin * m2)
      }
    }
  },
  Q5_K: {
    blockSize: 256,
    typeSize: 176,
    decode: (b, o, out) => {
      const d = f16(b, o), dmin = f16(b, o + 2)
      const qh = o + 16
      let ql = o + 48
      let u1 = 1, u2 = 2
      for (let j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
        const [s1, m1] = scaleMinK4(is, b, o + 4)
        const [s2, m2] = scaleMinK4(is + 1, b, o + 4)
        for (let l = 0; l < 32; l++) out.push(d * s1 * ((b[ql + l] & 0xf) + (b[qh + l] & u1 ? 16 : 0)) - dmin * m1)
        for (let l = 0; l < 32; l++) out.push(d * s2 * ((b[ql + l] >> 4) + (b[qh + l] & u2 ? 16 : 0)) - dmin * m2)
      }
    }
  },
  Q6_K: {
    blockSize: 256,
    typeSize: 210,
    decode: (b, o, out) => {
      const d = f16(b, o + 208)
      let ql = o, qh = o + 128, sc = o + 192
      for (let n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8) {
        const y = new Array<number>(128)
        for (let l = 0; l < 32; l++) {
          const is = l >> 4
          const q1 = ((b[ql + l] & 0xf) | (((b[qh + l] >> 0) & 3) << 4)) - 32
          const q2 = ((b[ql + l + 32] & 0xf) | (((b[qh + l] >> 2) & 3) << 4)) - 32
          const q3 = ((b[ql + l] >> 4) | (((b[qh + l] >> 4) & 3) << 4)) - 32
          const q4 = ((b[ql + l + 32] >> 4) | (((b[qh + l] >> 6) & 3) << 4)) - 32
          y[l] = d * b.readInt8(sc + is) * q1
          y[l + 32] = d * b.readInt8(sc + is + 2) * q2
          y[l + 64] = d * b.readInt8(sc + is + 4) * q3
          y[l + 96] = d * b.readInt8(sc + is + 6) * q4
        }
        out.push(...y)
      }
    }
  },
  IQ4_NL: {
    blockSize: 32,
    typeSize: 18,
    decode: (b, o, out) => {
      const d = f16(b, o)
      const y = new Array<number>(32)
      for (let j = 0; j < 16; j++) {
        y[j] = d * IQ4_VALUES[b[o + 2 + j] & 0xf]
        y[j + 16] = d * IQ4_VALUES[b[o + 2 + j] >> 4]
      }
      out.push(...y)
    }
  },
  IQ4_XS: {
    blockSize: 256,
    typeSize: 136,
    decode: (b, o, out) => {
      const d = f16(b, o), scalesH = b.readUInt16LE(o + 2)
      for (let ib = 0; ib < 8; ib++) {
        const ls = ((b[o + 4 + (ib >> 1)] >> (4 * (ib % 2))) & 0xf) | (((scalesH >> (2 * ib)) & 3) << 4)
        const dl = d * (ls - 32)
        const qs = o + 8 + ib * 16
        const y = new Array<number>(32)
        for (let j = 0; j < 16; j++) {
          y[j] = dl * IQ4_VALUES[b[qs + j] & 0xf]
          y[j + 16] = dl * IQ4_VALUES[b[qs + j] >> 4]
        }
        out.push(...y)
      }
    }
  }
}

const SUPPORTED_STATS_DTYPES = new Set([
  ...Object.keys(BLOCK_DECODERS),
  'F32',
  'F16',
  'BF16',
  'F64',
  'I8',
  'I16',
  'I32',
  'U8',
  'Q8_0',
  'Q4_0'
])

export function decodeElementsFromBuffer(buf: Buffer, dtype: string, count: number): number[] {
  const out: number[] = []
  const block = BLOCK_DECODERS[dtype]
  if (block) {
    const blocks = Math.min(Math.floor(count / block.blockSize), Math.floor(buf.length / block.typeSize))
    for (let i = 0; i < blocks; i++) block.decode(buf, i * block.typeSize, out)
    return out
  }
  switch (dtype) {
    case 'F32':
      for (let i = 0; i < count; i++) out.push(buf.readFloatLE(i * 4))
      return out
    case 'F64':
      for (let i = 0; i < count; i++) out.push(buf.readDoubleLE(i * 8))
      return out
    case 'F16':
      for (let i = 0; i < count; i++) out.push(float16ToFloat32(buf.readUInt16LE(i * 2)))
      return out
    case 'BF16':
      for (let i = 0; i < count; i++) out.push(bfloat16ToFloat32(buf.readUInt16LE(i * 2)))
      return out
    case 'I8':
      for (let i = 0; i < count; i++) out.push(buf.readInt8(i))
      return out
    case 'U8':
      for (let i = 0; i < count; i++) out.push(buf.readUInt8(i))
      return out
    case 'I16':
      for (let i = 0; i < count; i++) out.push(buf.readInt16LE(i * 2))
      return out
    case 'I32':
      for (let i = 0; i < count; i++) out.push(buf.readInt32LE(i * 4))
      return out
    case 'Q8_0': {
      const blocks = Math.floor(count / 32)
      for (let b = 0; b < blocks; b++) {
        const base = b * 34
        const d = float16ToFloat32(buf.readUInt16LE(base))
        for (let j = 0; j < 32; j++) {
          out.push(d * buf.readInt8(base + 2 + j))
        }
      }
      return out
    }
    case 'Q4_0': {
      const blocks = Math.floor(count / 32)
      for (let b = 0; b < blocks; b++) {
        const base = b * 18
        const d = float16ToFloat32(buf.readUInt16LE(base))
        const first16: number[] = []
        const second16: number[] = []
        for (let j = 0; j < 16; j++) {
          const byte = buf.readUInt8(base + 2 + j)
          const low = (byte & 0x0f) - 8
          const high = ((byte >> 4) & 0x0f) - 8
          first16.push(low * d)
          second16.push(high * d)
        }
        out.push(...first16, ...second16)
      }
      return out
    }
    default:
      return out
  }
}

export function computeStatsFromArray(
  tensorName: string,
  dtype: string,
  nElements: number,
  values: number[],
  sampled: boolean
): TensorStatsResult {
  let min = Infinity
  let max = -Infinity
  let sum = 0
  let sumSq = 0
  let finiteCount = 0
  let nonFinite = 0
  let sparsityCount = 0

  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (!Number.isFinite(v)) {
      nonFinite++
      continue
    }
    finiteCount++
    if (v < min) min = v
    if (v > max) max = v
    sum += v
    sumSq += v * v
    if (Math.abs(v) < 1e-8) sparsityCount++
  }

  if (finiteCount === 0) {
    return {
      tensorName,
      dtype,
      nElements,
      sampled,
      sampleCount: values.length,
      supported: true,
      nonFinite,
      sparsity: 0
    }
  }

  const mean = sum / finiteCount
  const variance = Math.max(0, sumSq / finiteCount - mean * mean)
  const std = Math.sqrt(variance)
  const l2 = Math.sqrt(sumSq)
  const sparsity = sparsityCount / finiteCount

  let outliers = 0
  if (std > 0) {
    for (let i = 0; i < values.length; i++) {
      const v = values[i]
      if (Number.isFinite(v) && Math.abs((v - mean) / std) > 6) {
        outliers++
      }
    }
  }

  const numBins = 64
  const range = max - min
  const binCounts = new Array<number>(numBins).fill(0)
  if (range > 0) {
    for (let i = 0; i < values.length; i++) {
      const v = values[i]
      if (!Number.isFinite(v)) continue
      let idx = Math.floor(((v - min) / range) * numBins)
      if (idx >= numBins) idx = numBins - 1
      if (idx < 0) idx = 0
      binCounts[idx]++
    }
  } else {
    binCounts[0] = finiteCount
  }

  const step = range > 0 ? range / numBins : 1
  const histogram = binCounts.map((count, i) => ({
    binStart: min + i * step,
    binEnd: min + (i + 1) * step,
    count
  }))

  return {
    tensorName,
    dtype,
    nElements,
    sampled,
    sampleCount: values.length,
    supported: true,
    min,
    max,
    mean,
    std,
    l2,
    sparsity,
    nonFinite,
    outliers,
    histogram
  }
}

export async function analyzeTensorStats(
  filePath: string,
  tensor: TensorInfo,
  sampleLimitElements = 4_000_000
): Promise<TensorStatsResult> {
  const dtype = tensor.dtype.toUpperCase()
  if (!SUPPORTED_STATS_DTYPES.has(dtype)) {
    return {
      tensorName: tensor.name,
      dtype: tensor.dtype,
      nElements: tensor.nElements,
      sampled: false,
      sampleCount: 0,
      supported: false,
      reason: `Decodificación de ${tensor.dtype} aún no implementada`
    }
  }

  if (tensor.nElements === 0 || tensor.byteSize === 0) {
    return {
      tensorName: tensor.name,
      dtype: tensor.dtype,
      nElements: tensor.nElements,
      sampled: false,
      sampleCount: 0,
      supported: false,
      reason: 'Tensor vacío'
    }
  }

  const blockSize = tensor.blockSize || 1
  const typeSize = tensor.typeSize
  const totalBlocks = Math.floor(tensor.nElements / blockSize)
  const maxBlocks = Math.max(1, Math.floor(sampleLimitElements / blockSize))
  const sampled = totalBlocks > maxBlocks

  const fh = await fs.open(filePath, 'r')
  try {
    let values: number[] = []
    if (!sampled) {
      const buf = Buffer.allocUnsafe(tensor.byteSize)
      let done = 0
      while (done < tensor.byteSize) {
        const { bytesRead } = await fh.read(buf, done, tensor.byteSize - done, tensor.absOffset + done)
        if (bytesRead === 0) break
        done += bytesRead
      }
      // Asignación directa: evita values.push(...decoded), que revienta la pila V8 (>125k elementos).
      values = decodeElementsFromBuffer(buf.subarray(0, done), dtype, Math.floor((done / typeSize) * blockSize))
    } else {
      // Uniform block sampling across the tensor
      const stride = totalBlocks / maxBlocks
      const chunkBlocks = Math.min(64, maxBlocks)
      const buf = Buffer.allocUnsafe(chunkBlocks * typeSize)
      for (let i = 0; i < maxBlocks; i += chunkBlocks) {
        const countHere = Math.min(chunkBlocks, maxBlocks - i)
        const blockIdx = Math.min(totalBlocks - countHere, Math.floor(i * stride))
        const readOffset = tensor.absOffset + blockIdx * typeSize
        const readBytes = countHere * typeSize
        const { bytesRead } = await fh.read(buf, 0, readBytes, readOffset)
        if (bytesRead < typeSize) break
        const blocksRead = Math.floor(bytesRead / typeSize)
        const decoded = decodeElementsFromBuffer(buf.subarray(0, blocksRead * typeSize), dtype, blocksRead * blockSize)
        for (let k = 0; k < decoded.length; k++) {
          values.push(decoded[k])
        }
      }
    }

    return computeStatsFromArray(tensor.name, tensor.dtype, tensor.nElements, values, sampled)
  } finally {
    await fh.close()
  }
}
