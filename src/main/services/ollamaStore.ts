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
      } else if (entry.isFile()) {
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

export async function scanOllamaStore(settingDir?: string): Promise<{
  found: boolean
  modelsDir: string
  message: string
  manifests: OllamaManifestRecord[]
}> {
  const modelsDir = resolveOllamaModelsDir(settingDir)
  const manifestsDir = path.join(modelsDir, 'manifests')
  const blobsDir = path.join(modelsDir, 'blobs')

  if (!(await fileExists(manifestsDir))) {
    return {
      found: false,
      modelsDir,
      message: `Ollama no detectado en ${modelsDir}`,
      manifests: []
    }
  }

  const files = await walkFiles(manifestsDir)
  const manifests: OllamaManifestRecord[] = []

  for (const manifestPath of files) {
    try {
      const rel = path.relative(manifestsDir, manifestPath)
      const parts = rel.split(path.sep)
      // Expected: registry/namespace/name/tag (or deeper)
      const tag = parts.length >= 2 ? parts[parts.length - 1] : 'latest'
      const name = parts.length >= 2 ? parts[parts.length - 2] : parts[0]
      const namespace = parts.length >= 3 ? parts[parts.length - 3] : 'library'
      const registry = parts.length >= 4 ? parts.slice(0, parts.length - 3).join('/') : 'registry.ollama.ai'

      const raw = await fs.readFile(manifestPath, 'utf-8')
      const parsed = JSON.parse(raw) as {
        layers?: { mediaType: string; digest: string; size: number }[]
      }
      if (!Array.isArray(parsed.layers)) continue

      const layers: OllamaBlobLayer[] = []
      let totalSize = 0
      let modelBlobPath: string | undefined
      let projectorBlobPath: string | undefined
      let adapterBlobPath: string | undefined
      let template: string | undefined
      let system: string | undefined
      let params: string | undefined
      let license: string | undefined

      for (const layer of parsed.layers) {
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

      const fullName = namespace === 'library' ? `${name}:${tag}` : `${namespace}/${name}:${tag}`
      manifests.push({
        id: `${registry}/${namespace}/${name}:${tag}`,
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
