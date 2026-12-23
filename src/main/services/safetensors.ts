import fs from 'fs/promises'
import path from 'path'
import type { ModelInspection, ParserIssue, TensorInfo } from '../../shared/types'
import { fileExists, readJson } from './atomic'

const SAFETENSORS_DTYPE_BYTES: Record<string, number> = {
  F64: 8,
  I64: 8,
  U64: 8,
  F32: 4,
  I32: 4,
  U32: 4,
  F16: 2,
  BF16: 2,
  I16: 2,
  U16: 2,
  I8: 1,
  U8: 1,
  BOOL: 1,
  F8_E4M3: 1,
  F8_E5M2: 1
}

interface RawSafetensorEntry {
  dtype: string
  shape: number[]
  data_offsets: [number, number]
}

export async function inspectSafetensorsFile(filePath: string): Promise<ModelInspection> {
  const fh = await fs.open(filePath, 'r')
  try {
    const stat = await fh.stat()
    const fileSize = stat.size
    if (fileSize < 8) {
      throw new Error(`Archivo SafeTensors demasiado pequeño (${fileSize} bytes)`)
    }

    const lenBuf = Buffer.alloc(8)
    await fh.read(lenBuf, 0, 8, 0)
    const headerLenBig = lenBuf.readBigUInt64LE(0)
    if (headerLenBig > 100n * 1024n * 1024n || headerLenBig + 8n > BigInt(fileSize)) {
      throw new Error(
        `Cabecera SafeTensors inválida o fuera de límites: ${headerLenBig.toString()} bytes (archivo ${fileSize})`
      )
    }
    const headerLen = Number(headerLenBig)
    const headerBuf = Buffer.allocUnsafe(headerLen)
    let readTotal = 0
    while (readTotal < headerLen) {
      const { bytesRead } = await fh.read(headerBuf, readTotal, headerLen - readTotal, 8 + readTotal)
      if (bytesRead === 0) throw new Error('EOF leyendo cabecera SafeTensors')
      readTotal += bytesRead
    }

    const headerObj = JSON.parse(headerBuf.toString('utf-8')) as Record<string, unknown>
    const metadata =
      headerObj.__metadata__ && typeof headerObj.__metadata__ === 'object'
        ? (headerObj.__metadata__ as Record<string, unknown>)
        : {}

    const dataStart = 8 + headerLen
    const issues: ParserIssue[] = []
    const tensors: TensorInfo[] = []
    let paramCount = 0
    let totalTensorBytes = 0
    const dtypeCounts = new Map<string, number>()

    for (const [name, val] of Object.entries(headerObj)) {
      if (name === '__metadata__') continue
      const entry = val as RawSafetensorEntry
      if (!entry || !Array.isArray(entry.shape) || !Array.isArray(entry.data_offsets)) {
        issues.push({
          severity: 'error',
          code: 'INVALID_TENSOR_ENTRY',
          message: `Entrada inválida para tensor ${name}`,
          tensorName: name
        })
        continue
      }

      const typeSize = SAFETENSORS_DTYPE_BYTES[entry.dtype] ?? 0
      if (typeSize === 0) {
        issues.push({
          severity: 'warning',
          code: 'UNKNOWN_SAFETENSORS_DTYPE',
          message: `Dtype desconocido "${entry.dtype}" en ${name}`,
          tensorName: name
        })
      }

      const nElements = entry.shape.length === 0 ? 1 : entry.shape.reduce((a, b) => a * b, 1)
      paramCount += nElements
      dtypeCounts.set(entry.dtype, (dtypeCounts.get(entry.dtype) ?? 0) + nElements)

      const [startRel, endRel] = entry.data_offsets
      const byteSize = endRel - startRel
      totalTensorBytes += Math.max(0, byteSize)
      const absOffset = dataStart + startRel

      if (typeSize > 0 && nElements * typeSize !== byteSize) {
        issues.push({
          severity: 'error',
          code: 'SIZE_MISMATCH',
          message: `Tamaño en bytes (${byteSize}) no coincide con shape*dtype (${nElements * typeSize}) en ${name}`,
          tensorName: name
        })
      }

      if (startRel < 0 || endRel < startRel || dataStart + endRel > fileSize) {
        issues.push({
          severity: 'error',
          code: 'OUT_OF_BOUNDS',
          message: `Desbordamiento en ${name}: end (${dataStart + endRel}) > fileSize (${fileSize})`,
          tensorName: name
        })
      }

      tensors.push({
        name,
        dims: entry.shape,
        dtype: entry.dtype,
        blockSize: 1,
        typeSize,
        nElements,
        byteSize,
        offset: startRel,
        absOffset,
        shardFile: path.basename(filePath)
      })
    }

    const sorted = [...tensors].sort((a, b) => a.absOffset - b.absOffset)
    for (let i = 1; i < sorted.length; i++) {
      const prev = sorted[i - 1]
      const curr = sorted[i]
      if (prev.absOffset + prev.byteSize > curr.absOffset) {
        issues.push({
          severity: 'error',
          code: 'TENSOR_OVERLAP',
          message: `Solapamiento entre ${prev.name} y ${curr.name}`,
          tensorName: curr.name
        })
      }
    }

    let dominantDtype: string | undefined
    let maxE = -1
    for (const [dt, c] of dtypeCounts.entries()) {
      if (c > maxE) {
        maxE = c
        dominantDtype = dt
      }
    }

    return {
      format: 'safetensors',
      filePath,
      fileSize,
      modelName: path.basename(filePath, '.safetensors'),
      quantization: dominantDtype,
      paramCount,
      totalTensorBytes,
      dataStart,
      tensorCount: tensors.length,
      kv: { __metadata__: metadata },
      tensors,
      issues
    }
  } finally {
    await fh.close()
  }
}

export async function inspectHuggingFaceFolder(folderPath: string): Promise<ModelInspection> {
  const entries = await fs.readdir(folderPath)
  const auxiliaryFiles: string[] = []
  for (const name of ['config.json', 'tokenizer.json', 'chat_template.jinja', 'tokenizer_config.json', 'generation_config.json', 'model.safetensors.index.json']) {
    if (entries.includes(name)) auxiliaryFiles.push(path.join(folderPath, name))
  }

  const indexPath = path.join(folderPath, 'model.safetensors.index.json')
  const resolvedRoot = path.resolve(folderPath)
  const issues: ParserIssue[] = []
  let shardPaths: string[] = []

  if (await fileExists(indexPath)) {
    const idx = await readJson<{ weight_map?: Record<string, string> }>(indexPath, {})
    const shardNames = new Set(Object.values(idx.weight_map ?? {}))
    for (const s of [...shardNames].sort()) {
      if (typeof s !== 'string' || !s.trim()) continue
      const candidate = path.resolve(resolvedRoot, s)
      const rel = path.relative(resolvedRoot, candidate)
      if (rel.startsWith('..') || path.isAbsolute(rel)) {
        issues.push({
          severity: 'error',
          code: 'PATH_TRAVERSAL_BLOCKED',
          message: `Ruta de shard rechazada fuera de la carpeta del modelo: ${s}`
        })
        continue
      }
      shardPaths.push(candidate)
    }
  } else {
    shardPaths = entries
      .filter((e) => e.endsWith('.safetensors'))
      .sort()
      .map((e) => path.join(folderPath, e))
  }

  if (shardPaths.length === 0 && issues.length === 0) {
    throw new Error(`No se encontraron archivos .safetensors en la carpeta ${folderPath}`)
  }

  const allTensors: TensorInfo[] = []
  let totalSize = 0
  let totalParams = 0
  let totalTensorBytes = 0
  const kv: Record<string, unknown> = {}

  for (const sp of shardPaths) {
    if (!(await fileExists(sp))) {
      issues.push({
        severity: 'error',
        code: 'MISSING_SHARD',
        message: `Shard faltante referido en el índice: ${path.basename(sp)}`
      })
      continue
    }
    const sub = await inspectSafetensorsFile(sp)
    totalSize += sub.fileSize
    totalParams += sub.paramCount
    totalTensorBytes += sub.totalTensorBytes
    allTensors.push(...sub.tensors)
    issues.push(...sub.issues)
  }

  const configPath = path.join(folderPath, 'config.json')
  const config = await readJson<Record<string, unknown>>(configPath, {})
  if (Object.keys(config).length > 0) kv['config.json'] = config

  const tokCfgPath = path.join(folderPath, 'tokenizer_config.json')
  const tokCfg = await readJson<Record<string, unknown>>(tokCfgPath, {})
  if (Object.keys(tokCfg).length > 0) kv['tokenizer_config.json'] = tokCfg

  // Transformers 5 renombró torch_dtype a dtype y guarda la plantilla de chat en su propio archivo.
  const dtype = config.dtype ?? config.torch_dtype
  const jinja = await fs.readFile(path.join(folderPath, 'chat_template.jinja'), 'utf-8').catch(() => undefined)

  const archList = Array.isArray(config.architectures) ? config.architectures : undefined
  const arch =
    (typeof archList?.[0] === 'string' ? archList[0] : undefined) ??
    (typeof config.model_type === 'string' ? config.model_type : undefined)

  return {
    format: 'safetensors',
    filePath: folderPath,
    fileSize: totalSize,
    architecture: arch,
    modelName: path.basename(folderPath),
    quantization: typeof dtype === 'string' ? dtype.toUpperCase() : undefined,
    contextLength:
      typeof config.max_position_embeddings === 'number' ? config.max_position_embeddings : undefined,
    blockCount: typeof config.num_hidden_layers === 'number' ? config.num_hidden_layers : undefined,
    embeddingLength: typeof config.hidden_size === 'number' ? config.hidden_size : undefined,
    headCount: typeof config.num_attention_heads === 'number' ? config.num_attention_heads : undefined,
    headCountKv: typeof config.num_key_value_heads === 'number' ? config.num_key_value_heads : undefined,
    vocabSize: typeof config.vocab_size === 'number' ? config.vocab_size : undefined,
    chatTemplate: (typeof tokCfg.chat_template === 'string' && tokCfg.chat_template) || jinja,
    license: typeof config.license === 'string' ? config.license : undefined,
    paramCount: totalParams,
    totalTensorBytes,
    tensorCount: allTensors.length,
    kv,
    tensors: allTensors,
    issues,
    auxiliaryFiles,
    shards: shardPaths
  }
}
