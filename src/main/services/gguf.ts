import fs from 'fs/promises'
import type { ArraySummaryKV, ModelFormat, ModelInspection, ParserIssue, TensorInfo } from '../../shared/types'
import { getGgmlTypeInfo } from './ggmlTypes'

const CHUNK_SIZE = 1024 * 1024 // 1 MB buffered reader
const MAX_REASONABLE_COUNT = 10_000_000n
const MAX_REASONABLE_STRING = 16 * 1024 * 1024 // 16 MB max string in GGUF KV

function bigIntToSafeNumber(val: bigint, label: string): number {
  if (val < 0n || val > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error(`Valor fuera de rango seguro para ${label}: ${val.toString()}`)
  }
  return Number(val)
}

class BufferedFileReader {
  private fh: fs.FileHandle
  private fileSize: number
  private buf: Buffer
  private bufFileOffset = 0
  private bufLen = 0
  private pos = 0 // logical byte offset in file

  constructor(fh: fs.FileHandle, fileSize: number) {
    this.fh = fh
    this.fileSize = fileSize
    this.buf = Buffer.allocUnsafe(CHUNK_SIZE)
  }

  get position(): number {
    return this.pos
  }

  private async ensure(bytes: number): Promise<void> {
    if (this.pos + bytes > this.fileSize) {
      throw new Error(
        `Fin de archivo inesperado leyendo ${bytes} bytes en offset ${this.pos} (tamaño total ${this.fileSize})`
      )
    }
    const offsetInBuf = this.pos - this.bufFileOffset
    if (offsetInBuf >= 0 && offsetInBuf + bytes <= this.bufLen) {
      return
    }
    if (bytes > this.buf.length) {
      this.buf = Buffer.allocUnsafe(Math.max(CHUNK_SIZE, bytes))
    }
    // Refill starting at current logical pos
    const toRead = Math.min(this.buf.length, this.fileSize - this.pos)
    const { bytesRead } = await this.fh.read(this.buf, 0, toRead, this.pos)
    if (bytesRead < bytes) {
      throw new Error(`Lectura incompleta en offset ${this.pos}: esperados ${bytes}, leídos ${bytesRead}`)
    }
    this.bufFileOffset = this.pos
    this.bufLen = bytesRead
  }

  async readBytes(len: number): Promise<Buffer> {
    if (len === 0) return Buffer.alloc(0)
    if (len > CHUNK_SIZE) {
      if (this.pos + len > this.fileSize) {
        throw new Error(`Lectura fuera de archivo: ${len} bytes en ${this.pos}`)
      }
      const out = Buffer.allocUnsafe(len)
      let done = 0
      while (done < len) {
        const { bytesRead } = await this.fh.read(out, done, len - done, this.pos + done)
        if (bytesRead === 0) throw new Error('EOF inesperado durante lectura grande')
        done += bytesRead
      }
      this.pos += len
      return out
    }
    await this.ensure(len)
    const start = this.pos - this.bufFileOffset
    const slice = Buffer.from(this.buf.subarray(start, start + len))
    this.pos += len
    return slice
  }

  async skip(len: number): Promise<void> {
    if (this.pos + len > this.fileSize) {
      throw new Error(`Salto fuera de archivo: ${len} bytes en ${this.pos}`)
    }
    this.pos += len
  }

  async readU8(): Promise<number> {
    await this.ensure(1)
    const v = this.buf.readUInt8(this.pos - this.bufFileOffset)
    this.pos += 1
    return v
  }

  async readI8(): Promise<number> {
    await this.ensure(1)
    const v = this.buf.readInt8(this.pos - this.bufFileOffset)
    this.pos += 1
    return v
  }

  async readU16(): Promise<number> {
    await this.ensure(2)
    const v = this.buf.readUInt16LE(this.pos - this.bufFileOffset)
    this.pos += 2
    return v
  }

  async readI16(): Promise<number> {
    await this.ensure(2)
    const v = this.buf.readInt16LE(this.pos - this.bufFileOffset)
    this.pos += 2
    return v
  }

  async readU32(): Promise<number> {
    await this.ensure(4)
    const v = this.buf.readUInt32LE(this.pos - this.bufFileOffset)
    this.pos += 4
    return v
  }

  async readI32(): Promise<number> {
    await this.ensure(4)
    const v = this.buf.readInt32LE(this.pos - this.bufFileOffset)
    this.pos += 4
    return v
  }

  async readF32(): Promise<number> {
    await this.ensure(4)
    const v = this.buf.readFloatLE(this.pos - this.bufFileOffset)
    this.pos += 4
    return v
  }

  async readU64(): Promise<bigint> {
    await this.ensure(8)
    const v = this.buf.readBigUInt64LE(this.pos - this.bufFileOffset)
    this.pos += 8
    return v
  }

  async readI64(): Promise<bigint> {
    await this.ensure(8)
    const v = this.buf.readBigInt64LE(this.pos - this.bufFileOffset)
    this.pos += 8
    return v
  }

  async readF64(): Promise<number> {
    await this.ensure(8)
    const v = this.buf.readDoubleLE(this.pos - this.bufFileOffset)
    this.pos += 8
    return v
  }

  async readString(): Promise<string> {
    const lenBig = await this.readU64()
    const len = bigIntToSafeNumber(lenBig, 'longitud de string')
    if (len > MAX_REASONABLE_STRING) {
      throw new Error(`String GGUF demasiado grande (${len} bytes)`)
    }
    const raw = await this.readBytes(len)
    return raw.toString('utf-8')
  }

  async skipString(): Promise<void> {
    const lenBig = await this.readU64()
    const len = bigIntToSafeNumber(lenBig, 'longitud de string omitido')
    if (len > MAX_REASONABLE_STRING) {
      throw new Error(`String GGUF demasiado grande (${len} bytes)`)
    }
    await this.skip(len)
  }
}

const GGUF_VALUE_TYPE_NAMES: Record<number, string> = {
  0: 'uint8',
  1: 'int8',
  2: 'uint16',
  3: 'int16',
  4: 'uint32',
  5: 'int32',
  6: 'float32',
  7: 'bool',
  8: 'string',
  9: 'array',
  10: 'uint64',
  11: 'int64',
  12: 'float64'
}

const FIXED_TYPE_SIZE: Record<number, number> = {
  0: 1,
  1: 1,
  2: 2,
  3: 2,
  4: 4,
  5: 4,
  6: 4,
  7: 1,
  10: 8,
  11: 8,
  12: 8
}

async function readGgufValue(reader: BufferedFileReader, typeId: number, summarizeArray: boolean): Promise<unknown> {
  switch (typeId) {
    case 0:
      return reader.readU8()
    case 1:
      return reader.readI8()
    case 2:
      return reader.readU16()
    case 3:
      return reader.readI16()
    case 4:
      return reader.readU32()
    case 5:
      return reader.readI32()
    case 6:
      return reader.readF32()
    case 7:
      return (await reader.readU8()) !== 0
    case 8:
      return reader.readString()
    case 10: {
      const b = await reader.readU64()
      return b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b.toString()
    }
    case 11: {
      const b = await reader.readI64()
      return b >= BigInt(Number.MIN_SAFE_INTEGER) && b <= BigInt(Number.MAX_SAFE_INTEGER)
        ? Number(b)
        : b.toString()
    }
    case 12:
      return reader.readF64()
    case 9: {
      const elemType = await reader.readU32()
      const countBig = await reader.readU64()
      if (countBig > MAX_REASONABLE_COUNT) {
        throw new Error(`Array GGUF excesivo: ${countBig.toString()} elementos`)
      }
      const count = Number(countBig)
      const shouldSummarize = summarizeArray || count > 64
      if (!shouldSummarize) {
        const arr: unknown[] = []
        for (let i = 0; i < count; i++) {
          arr.push(await readGgufValue(reader, elemType, true))
        }
        return arr
      }

      const previewCount = Math.min(16, count)
      const preview: unknown[] = []
      for (let i = 0; i < previewCount; i++) {
        preview.push(await readGgufValue(reader, elemType, true))
      }
      const remaining = count - previewCount
      if (remaining > 0) {
        const fixed = FIXED_TYPE_SIZE[elemType]
        if (fixed !== undefined) {
          await reader.skip(remaining * fixed)
        } else if (elemType === 8) {
          for (let i = 0; i < remaining; i++) {
            await reader.skipString()
          }
        } else {
          for (let i = 0; i < remaining; i++) {
            await readGgufValue(reader, elemType, true)
          }
        }
      }
      const summary: ArraySummaryKV = {
        type: 'array',
        itemType: GGUF_VALUE_TYPE_NAMES[elemType] ?? `type(${elemType})`,
        length: count,
        preview
      }
      return summary
    }
    default:
      throw new Error(`Tipo de valor KV GGUF desconocido: ${typeId}`)
  }
}

export async function detectModelFormatByMagic(filePath: string): Promise<{
  format: ModelFormat
  detail: string
}> {
  const fh = await fs.open(filePath, 'r')
  try {
    const stat = await fh.stat()
    if (stat.size < 4) {
      return { format: 'unknown', detail: `Archivo demasiado pequeño (${stat.size} bytes)` }
    }
    const head = Buffer.alloc(Math.min(16, stat.size))
    await fh.read(head, 0, head.length, 0)
    const magic4 = head.subarray(0, 4).toString('ascii')
    if (magic4 === 'GGUF') {
      return { format: 'gguf', detail: 'Magic GGUF detectado' }
    }
    if (head[0] === 0x50 && head[1] === 0x4b && (head[2] === 0x03 || head[2] === 0x05)) {
      return {
        format: 'pytorch-unsupported',
        detail: 'Archivo ZIP/PyTorch (.pt/.pth/.bin). Pickle deshabilitado por seguridad; conviértelo a SafeTensors o GGUF.'
      }
    }
    if (stat.size >= 9) {
      const headerLen = head.readBigUInt64LE(0)
      if (headerLen > 2n && headerLen < 100n * 1024n * 1024n && headerLen + 8n <= BigInt(stat.size)) {
        if (head[8] === 0x7b) {
          return { format: 'safetensors', detail: 'Cabecera JSON SafeTensors detectada' }
        }
      }
    }
    if (filePath.toLowerCase().endsWith('.onnx')) {
      return { format: 'onnx-planned', detail: 'Formato ONNX detectado: la app no lo admite. Importa la versión GGUF o SafeTensors del mismo modelo.' }
    }
    const hexMagic = head.subarray(0, Math.min(8, head.length)).toString('hex')
    return {
      format: 'unknown',
      detail: `Formato no reconocido (magic bytes: 0x${hexMagic})`
    }
  } finally {
    await fh.close()
  }
}

export async function inspectGgufFile(filePath: string): Promise<ModelInspection> {
  const fh = await fs.open(filePath, 'r')
  try {
    const stat = await fh.stat()
    const fileSize = stat.size
    const reader = new BufferedFileReader(fh, fileSize)

    const magicBuf = await reader.readBytes(4)
    const magic = magicBuf.toString('ascii')
    if (magic !== 'GGUF') {
      throw new Error(
        `No es un archivo GGUF válido: magic esperado "GGUF", encontrado "${magic}" (0x${magicBuf.toString('hex')})`
      )
    }

    const version = await reader.readU32()
    if (version !== 2 && version !== 3) {
      throw new Error(`Versión GGUF no soportada: v${version} (soportadas v2 y v3)`)
    }

    const tensorCountBig = await reader.readU64()
    const kvCountBig = await reader.readU64()
    if (tensorCountBig > MAX_REASONABLE_COUNT || kvCountBig > MAX_REASONABLE_COUNT) {
      throw new Error(
        `Conteos GGUF fuera de límite seguro (tensores=${tensorCountBig.toString()}, kv=${kvCountBig.toString()})`
      )
    }

    const tensorCount = Number(tensorCountBig)
    const kvCount = Number(kvCountBig)

    const kv: Record<string, unknown> = {}
    for (let i = 0; i < kvCount; i++) {
      const key = await reader.readString()
      const valueType = await reader.readU32()
      const isLargeTokenizerField =
        key === 'tokenizer.ggml.tokens' ||
        key === 'tokenizer.ggml.scores' ||
        key === 'tokenizer.ggml.merges' ||
        key === 'tokenizer.ggml.token_type'
      kv[key] = await readGgufValue(reader, valueType, isLargeTokenizerField)
    }

    const rawTensors: {
      name: string
      dims: number[]
      ggmlTypeId: number
      offset: number
    }[] = []

    for (let i = 0; i < tensorCount; i++) {
      const name = await reader.readString()
      const nDims = await reader.readU32()
      if (nDims > 16) {
        throw new Error(`Tensor "${name}" con n_dims=${nDims} inválido`)
      }
      const dims: number[] = []
      for (let d = 0; d < nDims; d++) {
        dims.push(bigIntToSafeNumber(await reader.readU64(), `dimensión de ${name}`))
      }
      const ggmlTypeId = await reader.readU32()
      const offset = bigIntToSafeNumber(await reader.readU64(), `offset de ${name}`)
      rawTensors.push({ name, dims, ggmlTypeId, offset })
    }

    const alignmentRaw = kv['general.alignment']
    const alignment =
      typeof alignmentRaw === 'number' && Number.isInteger(alignmentRaw) && alignmentRaw > 0
        ? alignmentRaw
        : 32

    const headerEnd = reader.position
    const rem = headerEnd % alignment
    const dataStart = rem === 0 ? headerEnd : headerEnd + (alignment - rem)

    const issues: ParserIssue[] = []
    const seenNames = new Set<string>()
    const tensors: TensorInfo[] = []
    let paramCount = 0
    let totalTensorBytes = 0

    for (const rt of rawTensors) {
      if (seenNames.has(rt.name)) {
        issues.push({
          severity: 'error',
          code: 'DUPLICATE_TENSOR_NAME',
          message: `Nombre de tensor duplicado: ${rt.name}`,
          tensorName: rt.name
        })
      }
      seenNames.add(rt.name)

      const typeInfo = getGgmlTypeInfo(rt.ggmlTypeId)
      const nElements = rt.dims.length === 0 ? 0 : rt.dims.reduce((acc, d) => acc * d, 1)
      paramCount += nElements

      if (typeInfo.typeSize === 0) {
        issues.push({
          severity: 'warning',
          code: 'UNKNOWN_GGML_TYPE',
          message: `Tipo GGML desconocido (${rt.ggmlTypeId}) en tensor ${rt.name}`,
          tensorName: rt.name
        })
      }

      if (typeInfo.blockSize > 1 && nElements % typeInfo.blockSize !== 0) {
        issues.push({
          severity: 'error',
          code: 'BLOCK_DIVISIBILITY',
          message: `nElements (${nElements}) no divisible por blockSize (${typeInfo.blockSize}) en ${rt.name}`,
          tensorName: rt.name
        })
      }

      const byteSize =
        typeInfo.typeSize > 0
          ? Math.floor(nElements / typeInfo.blockSize) * typeInfo.typeSize
          : 0
      totalTensorBytes += byteSize

      const absOffset = dataStart + rt.offset
      if (rt.offset % alignment !== 0) {
        issues.push({
          severity: 'warning',
          code: 'UNALIGNED_OFFSET',
          message: `Offset (${rt.offset}) no alineado a ${alignment} bytes en ${rt.name}`,
          tensorName: rt.name
        })
      }

      if (absOffset + byteSize > fileSize) {
        issues.push({
          severity: 'error',
          code: 'OUT_OF_BOUNDS',
          message: `Desbordamiento en ${rt.name}: offset+size (${absOffset + byteSize}) > fileSize (${fileSize})`,
          tensorName: rt.name
        })
      }

      tensors.push({
        name: rt.name,
        dims: rt.dims,
        dtype: typeInfo.name,
        ggmlTypeId: rt.ggmlTypeId,
        blockSize: typeInfo.blockSize,
        typeSize: typeInfo.typeSize,
        nElements,
        byteSize,
        offset: rt.offset,
        absOffset
      })
    }

    // Check overlaps sorted by absOffset
    const sorted = [...tensors].sort((a, b) => a.absOffset - b.absOffset)
    for (let i = 1; i < sorted.length; i++) {
      const prev = sorted[i - 1]
      const curr = sorted[i]
      if (prev.byteSize > 0 && prev.absOffset + prev.byteSize > curr.absOffset) {
        issues.push({
          severity: 'error',
          code: 'TENSOR_OVERLAP',
          message: `Solapamiento entre ${prev.name} [${prev.absOffset}..${prev.absOffset + prev.byteSize}] y ${curr.name} [${curr.absOffset}..]`,
          tensorName: curr.name
        })
      }
    }

    const arch = typeof kv['general.architecture'] === 'string' ? kv['general.architecture'] : undefined
    const prefix = arch || 'llama'
    const getNum = (k: string): number | undefined =>
      typeof kv[k] === 'number' ? (kv[k] as number) : undefined
    const getStr = (k: string): string | undefined =>
      typeof kv[k] === 'string' ? (kv[k] as string) : undefined

    const tokensKv = kv['tokenizer.ggml.tokens'] as ArraySummaryKV | unknown[] | undefined
    const vocabSize = Array.isArray(tokensKv)
      ? tokensKv.length
      : tokensKv && typeof tokensKv === 'object' && 'length' in tokensKv
        ? (tokensKv as ArraySummaryKV).length
        : getNum(`${prefix}.vocab_size`)

    // Dominant dtype
    const dtypeCounts = new Map<string, number>()
    for (const t of tensors) {
      dtypeCounts.set(t.dtype, (dtypeCounts.get(t.dtype) ?? 0) + t.nElements)
    }
    let dominantDtype: string | undefined
    let maxElems = -1
    for (const [dt, c] of dtypeCounts.entries()) {
      if (c > maxElems) {
        maxElems = c
        dominantDtype = dt
      }
    }

    return {
      format: 'gguf',
      filePath,
      fileSize,
      architecture: arch,
      modelName: getStr('general.name'),
      fileType: getNum('general.file_type'),
      quantization: dominantDtype,
      contextLength: getNum(`${prefix}.context_length`),
      blockCount: getNum(`${prefix}.block_count`),
      embeddingLength: getNum(`${prefix}.embedding_length`),
      headCount: getNum(`${prefix}.attention.head_count`),
      headCountKv: getNum(`${prefix}.attention.head_count_kv`),
      vocabSize,
      chatTemplate: getStr('tokenizer.chat_template'),
      license: getStr('general.license') ?? getStr('general.license.name'),
      paramCount,
      totalTensorBytes,
      alignment,
      dataStart,
      ggufVersion: version,
      tensorCount,
      kv,
      tensors,
      issues
    }
  } finally {
    await fh.close()
  }
}
