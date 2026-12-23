import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import type { OllamaBlobLayer, OllamaManifestRecord } from '../../shared/types'
import { fileExists } from './atomic'

const MAX_TEXT_BLOB = 1024 * 1024 // 1 MB

export function resolveOllamaModelsDir(settingDir?: string): string {
  if (settingDir && settingDir.trim()) return settingDir.trim()
  if (process.env.OLLAMA_MODELS && process.env.OLLAMA_MODELS.trim()) {
    return process.env.OLLAMA_MODELS.trim()
  }
  return path.join(os.homedir(), '.ollama', 'models')
}

async function walkFiles(dir: string): Promise<string[]> {
  const results: string[] = []
  try {
    const entries = await fs.readdir(dir, { withFileTypes: true })
    for (const entry of entries) {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) {
        results.push(...(await walkFiles(full)))
      } else if (entry.isFile() || entry.isSymbolicLink()) {
        results.push(full)
      }
    }
  } catch {
    // ignore unreadable subdirs
  }
  return results
}

async function readSmallBlobText(blobPath: string): Promise<string | undefined> {
  try {
    const stat = await fs.stat(blobPath)
    if (stat.size > MAX_TEXT_BLOB) return undefined
    return await fs.readFile(blobPath, 'utf-8')
  } catch {
    return undefined
  }
}

function digestToBlobFilename(digest: string): string {
  return digest.replace(':', '-')
}

interface RawManifest {
  layers?: { mediaType: string; digest: string; size: number }[]
  manifests?: (RawManifest & { digest?: string })[]
}

/** Una etiqueta puede agrupar variantes (GGUF, MLX): aquí solo sirve la que trae pesos GGUF. */
export async function readManifestLayers(manifestPath: string, blobsDir: string): Promise<RawManifest['layers']> {
  const read = async (p: string): Promise<RawManifest> => JSON.parse(await fs.readFile(p, 'utf-8')) as RawManifest
  const root = await read(manifestPath)
  for (const child of root.manifests ?? []) {
    // Una variante que no se ha descargado no tiene archivo: se pasa a la siguiente.
    const ref = child.digest ? await read(path.join(blobsDir, digestToBlobFilename(child.digest))).catch(() => null) : null
    const layers = child.layers ?? ref?.layers
    if (layers?.some((l) => l.mediaType === 'application/vnd.ollama.image.model')) return layers
  }
  return root.layers
}

export async function scanOllamaStore(settingDir?: string): Promise<{
  found: boolean
  modelsDir: string
  message: string
  manifests: OllamaManifestRecord[]
}> {
  const modelsDir = resolveOllamaModelsDir(settingDir)
  // Ollama 0.40 escribe lo nuevo en manifests-v2 y conserva lo antiguo en manifests.
  const roots = [path.join(modelsDir, 'manifests-v2'), path.join(modelsDir, 'manifests')]
  const blobsDir = path.join(modelsDir, 'blobs')

  if (!(await Promise.all(roots.map(fileExists))).includes(true)) {
    return {
      found: false,
      modelsDir,
      message: `Ollama no detectado en ${modelsDir}`,
      manifests: []
    }
  }

  const files = (await Promise.all(roots.map(async (root) => (await walkFiles(root)).map((file) => ({ root, file }))))).flat()
  const seen = new Set<string>()
  const manifests: OllamaManifestRecord[] = []

  for (const { root, file: manifestPath } of files) {
    try {
      const rel = path.relative(root, manifestPath)
      const parts = rel.split(path.sep)
      // Expected: registry/namespace/name/tag (or deeper)
      const tag = parts.length >= 2 ? parts[parts.length - 1] : 'latest'
      const name = parts.length >= 2 ? parts[parts.length - 2] : parts[0]
      const namespace = parts.length >= 3 ? parts[parts.length - 3] : 'library'
      const host = parts.length >= 4 ? parts.slice(0, parts.length - 3).join('/') : 'registry.ollama.ai'
      const registry = host === 'ollama.com' ? 'registry.ollama.ai' : host // así lo llama manifests-v2
      const id = `${registry}/${namespace}/${name}:${tag}`

      const manifestLayers = await readManifestLayers(manifestPath, blobsDir)
      if (!Array.isArray(manifestLayers) || seen.has(id.toLowerCase())) continue
      seen.add(id.toLowerCase())

      const layers: OllamaBlobLayer[] = []
      let totalSize = 0
      let modelBlobPath: string | undefined
      let projectorBlobPath: string | undefined
      let adapterBlobPath: string | undefined
      let template: string | undefined
      let system: string | undefined
      let params: string | undefined
      let license: string | undefined

      for (const layer of manifestLayers) {
        const blobPath = path.join(blobsDir, digestToBlobFilename(layer.digest))
        const exists = await fileExists(blobPath)
        totalSize += layer.size || 0
        layers.push({
          mediaType: layer.mediaType,
          digest: layer.digest,
          size: layer.size || 0,
          blobPath,
          exists
        })

        if (layer.mediaType === 'application/vnd.ollama.image.model') {
          modelBlobPath = blobPath
        } else if (layer.mediaType === 'application/vnd.ollama.image.projector') {
          projectorBlobPath = blobPath
        } else if (layer.mediaType === 'application/vnd.ollama.image.adapter') {
          adapterBlobPath = blobPath
        } else if (layer.mediaType === 'application/vnd.ollama.image.template' && exists) {
          template = await readSmallBlobText(blobPath)
        } else if (layer.mediaType === 'application/vnd.ollama.image.system' && exists) {
          system = await readSmallBlobText(blobPath)
        } else if (layer.mediaType === 'application/vnd.ollama.image.params' && exists) {
          params = await readSmallBlobText(blobPath)
        } else if (layer.mediaType === 'application/vnd.ollama.image.license' && exists) {
          license = await readSmallBlobText(blobPath)
        }
      }

      const shortName = namespace === 'library' ? `${name}:${tag}` : `${namespace}/${name}:${tag}`
      const fullName = registry === 'registry.ollama.ai' ? shortName : `${registry}/${namespace}/${name}:${tag}`
      manifests.push({
        id,
        registry,
        namespace,
        name,
        tag,
        fullName,
        manifestPath,
        totalSize,
        modelBlobPath,
        projectorBlobPath,
        adapterBlobPath,
        template,
        system,
        params,
        license,
        layers
      })
    } catch {
      // skip invalid manifest file
    }
  }

  return {
    found: true,
    modelsDir,
    message:
      manifests.length > 0
        ? `Se encontraron ${manifests.length} manifiesto(s) Ollama en ${modelsDir}`
        : `Carpeta Ollama encontrada en ${modelsDir}, sin manifiestos aún`,
    manifests
  }
}
