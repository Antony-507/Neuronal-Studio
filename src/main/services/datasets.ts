import crypto from 'crypto'
import fs from 'fs/promises'
import path from 'path'
import type { DatasetReport } from '../../shared/types'
import { ensureDir, writeJsonAtomic, writeTextAtomic } from './atomic'

// Deterministic mulberry32 PRNG for reproducible dataset splits
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function deterministicSplit<T>(
  items: T[],
  seed: number,
  ratios: { train: number; val: number; test: number }
): { train: T[]; val: T[]; test: T[] } {
  const copy = [...items]
  const rng = mulberry32(seed)
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    const tmp = copy[i]
    copy[i] = copy[j]
    copy[j] = tmp
  }
  const sum = ratios.train + ratios.val + ratios.test || 1
  const trainEnd = Math.round((ratios.train / sum) * copy.length)
  const valEnd = trainEnd + Math.round((ratios.val / sum) * copy.length)
  return {
    train: copy.slice(0, trainEnd),
    val: copy.slice(trainEnd, valEnd),
    test: copy.slice(valEnd)
  }
}

const SENSITIVE_PATTERNS: { type: string; regex: RegExp }[] = [
  { type: 'Email', regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b/g },
  { type: 'Clave OpenAI/Anthropic', regex: /\bsk-[A-Za-z0-9_-]{16,}\b/g },
  { type: 'Token HuggingFace', regex: /\bhf_[A-Za-z0-9]{16,}\b/g },
  { type: 'AWS Access Key', regex: /\bAKIA[0-9A-Z]{16}\b/g },
  { type: 'Teléfono', regex: /(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}/g },
  { type: 'IBAN', regex: /\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b/g }
]

/** CSV según RFC 4180: una celda entre comillas puede contener comas, comillas dobles y saltos de línea. */
function parseCsv(raw: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let cell = ''
  let inQuotes = false
  const endRow = (): void => {
    row.push(cell)
    if (row.some((c) => c.trim())) rows.push(row)
    row = []
    cell = ''
  }
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]
    if (inQuotes) {
      if (ch !== '"') cell += ch
      else if (raw[i + 1] === '"') {
        cell += '"'
        i++
      } else inQuotes = false
    } else if (ch === '"' && !cell.trim()) {
      cell = ''
      inQuotes = true
    } else if (ch === ',') {
      row.push(cell)
      cell = ''
    } else if (ch === '\n' || ch === '\r') endRow() // \r\n cierra dos veces; la fila vacía se descarta
    else cell += ch
  }
  if (inQuotes) throw new Error('CSV inválido: hay una celda con comillas sin cerrar.')
  endRow()
  return rows
}

export async function importAndSplitDataset(opts: {
  sourcePath: string
  projectRoot: string
  license: string
  provenance: string
  seed: number
  trainRatio: number
  valRatio: number
  testRatio: number
  maxRows?: number
}): Promise<DatasetReport> {
  const maxBytes = 50 * 1024 * 1024 // 50 MB guard
  const st = await fs.stat(opts.sourcePath)
  if (st.size > maxBytes) {
    throw new Error(`Dataset supera límite directo de 50 MB (${Math.round(st.size / (1024 * 1024))} MB).`)
  }

  const raw = (await fs.readFile(opts.sourcePath, 'utf-8')).replace(/^\uFEFF/, '')
  const ext = path.extname(opts.sourcePath).toLowerCase()
  let format: DatasetReport['format'] = 'jsonl'
  let rows: Record<string, unknown>[] = []
  let invalidRows = 0

  if (ext === '.csv') {
    format = 'csv'
    const [headers = [], ...records] = parseCsv(raw)
    rows = records
      .slice(0, opts.maxRows || records.length)
      .map((vals) => Object.fromEntries(headers.map((h, idx) => [h.trim(), vals[idx] ?? ''])))
  } else if (ext === '.md' || ext === '.markdown') {
    format = 'markdown'
    const sections = raw
      .split(/\n#{1,3}\s+/)
      .map((s) => s.trim())
      .filter(Boolean)
    rows = sections.slice(0, opts.maxRows || sections.length).map((text, idx) => ({
      id: idx + 1,
      text
    }))
  } else {
    format = 'jsonl'
    const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0)
    for (const l of lines) {
      if (opts.maxRows && rows.length >= opts.maxRows) break
      try {
        const parsed: unknown = JSON.parse(l)
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('no es un objeto')
        rows.push(parsed as Record<string, unknown>)
      } catch {
        invalidRows++
      }
    }
  }

  const fieldSet = new Set<string>()
  const seenHashes = new Set<string>()
  const deduped: Record<string, unknown>[] = []
  let duplicateRows = 0
  const sensitiveCounts = new Map<string, number>()

  for (const row of rows) {
    Object.keys(row).forEach((k) => fieldSet.add(k))
    const serialized = JSON.stringify(row)
    const h = crypto.createHash('sha256').update(serialized).digest('hex')
    if (seenHashes.has(h)) {
      duplicateRows++
    } else {
      seenHashes.add(h)
      deduped.push(row)
    }

    for (const pat of SENSITIVE_PATTERNS) {
      pat.regex.lastIndex = 0
      const matches = serialized.match(pat.regex)
      if (matches && matches.length > 0) {
        sensitiveCounts.set(pat.type, (sensitiveCounts.get(pat.type) ?? 0) + matches.length)
      }
    }
  }

  const split = deterministicSplit(deduped, opts.seed, {
    train: opts.trainRatio,
    val: opts.valRatio,
    test: opts.testRatio
  })

  const id = `ds-${Date.now()}`
  const dsDir = path.join(opts.projectRoot, 'datasets', id)
  await ensureDir(dsDir)

  const toJsonl = (list: Record<string, unknown>[]): string =>
    list.map((r) => JSON.stringify(r)).join('\n') + (list.length ? '\n' : '')

  const trainPath = path.join(dsDir, 'train.jsonl')
  const valPath = path.join(dsDir, 'val.jsonl')
  const testPath = path.join(dsDir, 'test.jsonl')
  await writeTextAtomic(trainPath, toJsonl(split.train))
  await writeTextAtomic(valPath, toJsonl(split.val))
  await writeTextAtomic(testPath, toJsonl(split.test))

  const report: DatasetReport = {
    id,
    name: path.basename(opts.sourcePath),
    format,
    sourcePath: opts.sourcePath,
    license: opts.license,
    provenance: opts.provenance,
    totalRows: rows.length,
    duplicateRows,
    invalidRows,
    fields: [...fieldSet],
    sampleRows: deduped.slice(0, 5),
    sensitiveFindings: [...sensitiveCounts.entries()].map(([type, count]) => ({ type, count })),
    splits: {
      seed: opts.seed,
      trainCount: split.train.length,
      valCount: split.val.length,
      testCount: split.test.length,
      trainPath,
      valPath,
      testPath
    },
    createdAt: new Date().toISOString()
  }

  await writeJsonAtomic(path.join(dsDir, 'manifest.json'), report)
  return report
}
