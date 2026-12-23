import fs from 'fs/promises'
import path from 'path'
import crypto from 'crypto'

export async function ensureDir(dirPath: string): Promise<void> {
  await fs.mkdir(dirPath, { recursive: true })
}

/** Clave para comparar rutas: Windows no distingue mayúsculas. */
export function normPathKey(p: string): string {
  const resolved = path.resolve(p)
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved
}

/** True si ambas rutas apuntan al mismo archivo (mayúsculas, enlaces, nombres cortos...). */
export async function isSameFile(a: string, b: string): Promise<boolean> {
  if (normPathKey(a) === normPathKey(b)) return true
  try {
    const [sa, sb] = await Promise.all([fs.stat(a, { bigint: true }), fs.stat(b, { bigint: true })])
    return sa.ino !== 0n && sa.ino === sb.ino && sa.dev === sb.dev
  } catch {
    return false // alguna no existe: no hay nada que sobrescribir
  }
}

/** Para herramientas que escriben directamente en la carpeta elegida: así no pueden pisar un modelo existente. */
export async function assertEmptyDir(dir: string): Promise<void> {
  const entries = await fs.readdir(dir).catch((err: NodeJS.ErrnoException) => {
    if (err.code === 'ENOENT') return []
    throw err
  })
  if (entries.some((e) => e !== '.DS_Store' && e !== 'desktop.ini')) {
    throw new Error('La carpeta de salida no está vacía. Elige o crea una carpeta nueva para no sobrescribir archivos.')
  }
}

const dirsInUse = new Set<string>()

/** Reserva la carpeta mientras dura `run`: dos trabajos a la vez la verían vacía los dos. */
export async function withEmptyDir<T>(dir: string, run: () => Promise<T>): Promise<T> {
  const key = normPathKey(dir)
  if (dirsInUse.has(key)) throw new Error('Otro trabajo ya está escribiendo en esa carpeta de salida.')
  dirsInUse.add(key)
  try {
    await assertEmptyDir(dir)
    return await run()
  } finally {
    dirsInUse.delete(key)
  }
}

const RENAME_RETRY_MS = [10, 20, 40, 80, 160]

/** En Windows un antivirus o un lector puede bloquear el destino un instante. */
async function renameWithRetry(from: string, to: string): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fs.rename(from, to)
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code ?? ''
      if (attempt >= RENAME_RETRY_MS.length || !['EPERM', 'EACCES', 'EBUSY'].includes(code)) throw err
      await new Promise((r) => setTimeout(r, RENAME_RETRY_MS[attempt]))
    }
  }
}

const pendingWrites = new Map<string, Promise<void>>()

/** Las escrituras al mismo archivo van en fila: en Windows chocan entre sí y podría ganar la más antigua. */
async function writeAtomic(filePath: string, content: string): Promise<void> {
  const key = normPathKey(filePath)
  const previous = pendingWrites.get(key) ?? Promise.resolve()
  const current = previous
    .catch(() => {})
    .then(async () => {
      const dir = path.dirname(filePath)
      await ensureDir(dir)
      const tmpPath = path.join(dir, `.tmp-${crypto.randomUUID()}.tmp`)
      try {
        await fs.writeFile(tmpPath, content, 'utf-8')
        await renameWithRetry(tmpPath, filePath)
      } catch (err) {
        await fs.unlink(tmpPath).catch(() => {})
        throw err
      }
    })
  pendingWrites.set(key, current)
  try {
    await current
  } finally {
    if (pendingWrites.get(key) === current) pendingWrites.delete(key)
  }
}

export async function writeJsonAtomic(filePath: string, data: unknown): Promise<void> {
  await writeAtomic(filePath, JSON.stringify(data, null, 2))
}

export async function writeTextAtomic(filePath: string, content: string): Promise<void> {
  await writeAtomic(filePath, content)
}

export async function readJson<T>(filePath: string, fallback: T): Promise<T> {
  try {
    const raw = await fs.readFile(filePath, 'utf-8')
    return JSON.parse(raw) as T
  } catch {
    return fallback
  }
}

export async function fileExists(targetPath: string): Promise<boolean> {
  try {
    await fs.access(targetPath)
    return true
  } catch {
    return false
  }
}
