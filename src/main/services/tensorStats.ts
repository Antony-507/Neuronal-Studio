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

const SUPPORTED_STATS_DTYPES = new Set([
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

function decodeElementsFromBuffer(buf: Buffer, dtype: string, count: number): number[] {
  const out: number[] = []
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
    const values: number[] = []
    if (!sampled) {
      const buf = Buffer.allocUnsafe(tensor.byteSize)
      let done = 0
      while (done < tensor.byteSize) {
        const { bytesRead } = await fh.read(buf, done, tensor.byteSize - done, tensor.absOffset + done)
        if (bytesRead === 0) break
        done += bytesRead
      }
      const decoded = decodeElementsFromBuffer(buf.subarray(0, done), dtype, Math.floor((done / typeSize) * blockSize))
      values.push(...decoded)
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
        values.push(...decoded)
      }
    }

    return computeStatsFromArray(tensor.name, tensor.dtype, tensor.nElements, values, sampled)
  } finally {
    await fh.close()
  }
}
