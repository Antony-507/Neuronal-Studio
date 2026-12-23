import crypto from 'crypto'
import fs from 'fs/promises'
import path from 'path'
import type { ModelInspection, ModelRecord, OllamaManifestRecord } from '../../shared/types'
import { ensureDir, fileExists, normPathKey, readJson, writeJsonAtomic } from './atomic'
import { detectModelFormatByMagic, inspectGgufFile } from './gguf'
import { inspectHuggingFaceFolder, inspectSafetensorsFile } from './safetensors'

export class ModelLibrary {
  private libraryPath = ''
  private inspectionsDir = ''
  private records: ModelRecord[] = []

  async init(userDataDir: string): Promise<void> {
    this.libraryPath = path.join(userDataDir, 'library.json')
    this.inspectionsDir = path.join(userDataDir, 'inspections')
    await ensureDir(this.inspectionsDir)
    this.records = await readJson<ModelRecord[]>(this.libraryPath, [])
  }

  list(): ModelRecord[] {
    return [...this.records]
  }

  /** `missing` se calcula al leer y no se guarda: el archivo puede volver (disco externo, carpeta movida). */
  async listWithPresence(): Promise<ModelRecord[]> {
    return Promise.all(this.records.map(async (r) => ({ ...r, missing: !(await fileExists(r.primaryPath)) })))
  }

  get(id: string): ModelRecord | undefined {
    return this.records.find((r) => r.id === id)
  }

  async getInspection(id: string): Promise<ModelInspection | null> {
    const file = path.join(this.inspectionsDir, `${id}.json`)
    return readJson<ModelInspection | null>(file, null)
  }

  async updateRecord(id: string, patch: Partial<ModelRecord>): Promise<ModelRecord | undefined> {
    const idx = this.records.findIndex((r) => r.id === id)
    if (idx < 0) return undefined
    this.records[idx] = { ...this.records[idx], ...patch }
    await writeJsonAtomic(this.libraryPath, this.records)
    return this.records[idx]
  }

  async removeRecord(id: string): Promise<void> {
    this.records = this.records.filter((r) => r.id !== id)
    await writeJsonAtomic(this.libraryPath, this.records)
    await this.removeInspection(id)
  }

  private async removeInspection(id: string): Promise<void> {
    await fs.unlink(path.join(this.inspectionsDir, `${id}.json`)).catch(() => {})
  }

  private findImported(primaryPath: string): ModelRecord | undefined {
    const key = normPathKey(primaryPath)
    return this.records.find((r) => r.source !== 'ollama-manifest' && normPathKey(r.primaryPath) === key)
  }

  /** Por manifiesto y no por blob: un modelo derivado comparte los pesos con su base. */
  private findOllama(m: OllamaManifestRecord): ModelRecord | undefined {
    const key = normPathKey(m.manifestPath)
    const mine = this.records.filter((r) => r.source === 'ollama-manifest')
    // Por nombre si Ollama ha movido el manifiesto de carpeta al actualizarse.
    return (
      mine.find((r) => r.relatedPaths[0] !== undefined && normPathKey(r.relatedPaths[0]) === key) ??
      mine.find((r) => r.ollamaRef === m.fullName)
    )
  }

  private async upsertRecord(record: ModelRecord): Promise<void> {
    this.records = [record, ...this.records.filter((r) => r.id !== record.id)]
    await writeJsonAtomic(this.libraryPath, this.records)
  }

  async importFile(filePath: string, name?: string): Promise<{ record: ModelRecord; inspection?: ModelInspection }> {
    const stat = await fs.stat(filePath)
    const detected = await detectModelFormatByMagic(filePath)
    const existing = this.findImported(filePath)
    const id = existing?.id ?? crypto.randomUUID()
    const baseName = path.basename(filePath)

    if (detected.format === 'pytorch-unsupported' || detected.format === 'onnx-planned' || detected.format === 'unknown') {
      const record: ModelRecord = {
        id,
        name: baseName,
        format: detected.format,
        source: 'local-file',
        primaryPath: filePath,
        relatedPaths: [filePath],
        totalBytes: stat.size,
        hashStatus: 'unverified',
        paramCount: 0,
        importedAt: new Date().toISOString(),
        issueCount: 1,
        inspectionError: detected.detail
      }
      await this.removeInspection(id)
      await this.upsertRecord(record)
      return { record }
    }

    const inspection =
      detected.format === 'gguf'
        ? await inspectGgufFile(filePath)
        : await inspectSafetensorsFile(filePath)

    const record: ModelRecord = {
      id,
      name: name || inspection.modelName || baseName,
      format: inspection.format,
      source: 'local-file',
      primaryPath: filePath,
      relatedPaths: [filePath],
      totalBytes: inspection.fileSize,
      hashStatus: 'unverified',
      architecture: inspection.architecture,
      paramCount: inspection.paramCount,
      quantization: inspection.quantization,
      license: inspection.license,
      contextLength: inspection.contextLength,
      blockCount: inspection.blockCount,
      vocabSize: inspection.vocabSize,
      importedAt: new Date().toISOString(),
      issueCount: inspection.issues.length
    }

    await writeJsonAtomic(path.join(this.inspectionsDir, `${id}.json`), inspection)
    await this.upsertRecord(record)
    return { record, inspection }
  }

  async importFolder(folderPath: string): Promise<{ record: ModelRecord; inspection: ModelInspection }> {
    const inspection = await inspectHuggingFaceFolder(folderPath)
    const existing = this.findImported(folderPath)
    const id = existing?.id ?? crypto.randomUUID()
    const related = [
      ...(inspection.shards ?? []),
      ...(inspection.auxiliaryFiles ?? [])
    ]
    const record: ModelRecord = {
      id,
      name: inspection.modelName || path.basename(folderPath),
      format: 'safetensors',
      source: 'hf-folder',
      primaryPath: folderPath,
      relatedPaths: related,
      totalBytes: inspection.fileSize,
      hashStatus: 'unverified',
      architecture: inspection.architecture,
      paramCount: inspection.paramCount,
      quantization: inspection.quantization,
      license: inspection.license,
      contextLength: inspection.contextLength,
      blockCount: inspection.blockCount,
      vocabSize: inspection.vocabSize,
      importedAt: new Date().toISOString(),
      issueCount: inspection.issues.length
    }
    await writeJsonAtomic(path.join(this.inspectionsDir, `${id}.json`), inspection)
    await this.upsertRecord(record)
    return { record, inspection }
  }

  async importOllamaManifest(m: OllamaManifestRecord): Promise<{ record: ModelRecord; inspection?: ModelInspection }> {
    const primary = m.modelBlobPath || m.manifestPath
    const existing = this.findOllama(m)
    const id = existing?.id ?? crypto.randomUUID()
    const related = [m.manifestPath, ...m.layers.map((l) => l.blobPath)]
    const modelLayer = m.layers.find((l) => l.mediaType === 'application/vnd.ollama.image.model')
    const expectedSha256 = modelLayer?.digest.startsWith('sha256:')
      ? modelLayer.digest.slice('sha256:'.length)
      : undefined

    let inspection: ModelInspection | undefined
    let inspectionError: string | undefined

    if (m.modelBlobPath) {
      try {
        const det = await detectModelFormatByMagic(m.modelBlobPath)
        if (det.format === 'gguf') {
          inspection = await inspectGgufFile(m.modelBlobPath)
        } else if (det.format === 'safetensors') {
          inspection = await inspectSafetensorsFile(m.modelBlobPath)
        } else {
          inspectionError = det.detail
        }
      } catch (err) {
        inspectionError = (err as Error).message
      }
    } else {
      inspectionError = 'El manifiesto no contiene capa de pesos principal'
    }

    // Los blobs de Ollama se nombran por su hash: mismo digest y legible, mismo contenido.
    const verified =
      inspection !== undefined &&
      existing?.hashStatus === 'verified' &&
      expectedSha256 !== undefined &&
      existing.expectedSha256 === expectedSha256

    const record: ModelRecord = {
      id,
      name: m.fullName,
      format: inspection?.format ?? 'ollama',
      source: 'ollama-manifest',
      primaryPath: primary,
      relatedPaths: related,
      totalBytes: m.totalSize,
      hashStatus: verified ? 'verified' : 'unverified',
      sha256: verified ? existing.sha256 : undefined,
      expectedSha256,
      architecture: inspection?.architecture,
      paramCount: inspection?.paramCount ?? 0,
      quantization: inspection?.quantization,
      license: inspection?.license || m.license,
      contextLength: inspection?.contextLength,
      blockCount: inspection?.blockCount,
      vocabSize: inspection?.vocabSize,
      importedAt: new Date().toISOString(),
      issueCount: inspection?.issues.length ?? 0,
      ollamaRef: m.fullName,
      inspectionError
    }

    if (inspection) {
      if (m.template && !inspection.chatTemplate) inspection.chatTemplate = m.template
      if (m.system) inspection.kv['ollama.system'] = m.system
      if (m.params) inspection.kv['ollama.params'] = m.params
      await writeJsonAtomic(path.join(this.inspectionsDir, `${id}.json`), inspection)
    } else {
      await this.removeInspection(id)
    }

    await this.upsertRecord(record)
    return { record, inspection }
  }
}
