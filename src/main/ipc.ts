import crypto from 'crypto'
import fs from 'fs/promises'
import path from 'path'
import { spawn } from 'child_process'
import { app, BrowserWindow, dialog, ipcMain } from 'electron'
import type {
  AppSettings,
  EditsDocument,
  KnowledgeGraphData,
  ModelRecord,
  OllamaChatRequest,
  OllamaManifestRecord,
  OllamaStreamEvent,
  TensorInfo,
  UnlearningEvalPoint
} from '../shared/types'
import { assertEmptyDir, isSameFile, readJson, withEmptyDir, writeJsonAtomic, writeTextAtomic } from './services/atomic'
import { checkPythonScriptBackend, PYTHON_JOBS, detectBackends, type PythonScriptKind } from './services/backends'
import { importAndSplitDataset } from './services/datasets'
import { analyzeStaticAblation, estimateModelResources, kvLayersFromGguf } from './services/estimator'
import {
  buildAxolotlYaml,
  buildBakeEditsPythonScript,
  buildInitModelPythonScript,
  buildInventoryCsv,
  buildInventoryMarkdown,
  buildMergekitYaml,
  buildModelCard,
  buildModelfile,
  buildOpenUnlearningScript,
  buildTransformerLensProbeScript,
  buildTrlTrainScript,
  copyModelFiles,
  planModelCopy,
  safeFileName
} from './services/exporters'
import { sha256FileStream } from './services/hash'
import { JobManager } from './services/jobs'
import { ModelLibrary } from './services/library'
import { LocalOpenAiServer } from './services/localServer'
import {
  checkObsidianSync,
  generateProjectBrainVault,
  syncObsidianNonConflicting
} from './services/obsidian'
import {
  createOllamaModel,
  findPulledManifest,
  listOllamaTags,
  pullOllamaModel,
  pushOllamaModel,
  benchmarkOllamaModel,
  showOllamaModel,
  streamOllamaChat
} from './services/ollamaApi'
import { resolveOllamaModelsDir, scanOllamaStore } from './services/ollamaStore'
import { ProjectService } from './services/projects'
import { getSystemInfo } from './services/system'
import { analyzeTensorStats } from './services/tensorStats'

const DEFAULT_SETTINGS: AppSettings = {
  theme: 'dark',
  ollamaModelsDir: '',
  ollamaUrl: 'http://127.0.0.1:11434',
  llamaCppDir: '',
  pythonPath: '',
  externalObsidianVault: '',
  sampleLimitElements: 4_000_000,
  maxJobConcurrency: 2,
  localServerPort: 1337,
  permissions: {
    allowNetworkDownloads: false,
    allowExternalCodeExec: false,
    allowPublish: false
  }
}

export class AppController {
  private settingsPath = ''
  private settings: AppSettings = { ...DEFAULT_SETTINGS }
  private library = new ModelLibrary()
  private projects = new ProjectService()
  private jobs = new JobManager()
  private chatControllers = new Map<string, AbortController>()
  private localServer = new LocalOpenAiServer({
    getOllamaUrl: () => this.settings.ollamaUrl,
    getLibraryModels: () => this.library.list(),
    getSystemInfo: () => getSystemInfo(this.projects.getCurrent()?.rootPath)
  })

  async init(getWindow: () => BrowserWindow | null): Promise<void> {
    const userData = app.getPath('userData')
    this.settingsPath = path.join(userData, 'settings.json')
    const saved = await readJson<Partial<AppSettings>>(this.settingsPath, {})
    this.settings = {
      ...DEFAULT_SETTINGS,
      ...saved,
      permissions: { ...DEFAULT_SETTINGS.permissions, ...(saved.permissions ?? {}) }
    }

    await this.library.init(userData)
    await this.jobs.init(userData, this.settings.maxJobConcurrency, (job) => {
      const win = getWindow()
      if (win && !win.isDestroyed()) {
        win.webContents.send('nf:job-event', job)
      }
    })
  }

  activeJobTitles(): string[] {
    return this.jobs.activeTitles()
  }

  async shutdown(): Promise<void> {
    // Lo primero y sin esperas: fuera de Windows, los procesos lanzados podrían sobrevivir a la app.
    this.jobs.cancelAll()
    for (const ctrl of this.chatControllers.values()) {
      ctrl.abort()
    }
    this.chatControllers.clear()
    await this.localServer.stop().catch(() => {})
  }

  private async confirmDialog(win: BrowserWindow | null, title: string, message: string): Promise<boolean> {
    const res = await dialog.showMessageBox(win ?? undefined!, {
      type: 'question',
      buttons: ['Confirmar', 'Cancelar'],
      defaultId: 1,
      cancelId: 1,
      title,
      message
    })
    return res.response === 0
  }

  registerIpc(getWindow: () => BrowserWindow | null): void {
    // Dialogs
    ipcMain.handle('nf:pick-file', async (_e, opts?: { title?: string; filters?: { name: string; extensions: string[] }[] }) => {
      const win = getWindow()
      const res = await dialog.showOpenDialog(win ?? undefined!, {
        title: opts?.title || 'Seleccionar archivo',
        properties: ['openFile'],
        filters: opts?.filters
      })
      return res.canceled ? null : res.filePaths[0] ?? null
    })

    ipcMain.handle('nf:pick-folder', async (_e, opts?: { title?: string }) => {
      const win = getWindow()
      const res = await dialog.showOpenDialog(win ?? undefined!, {
        title: opts?.title || 'Seleccionar carpeta',
        properties: ['openDirectory', 'createDirectory']
      })
      return res.canceled ? null : res.filePaths[0] ?? null
    })

    ipcMain.handle('nf:save-file', async (_e, opts?: { title?: string; defaultPath?: string }) => {
      const win = getWindow()
      const res = await dialog.showSaveDialog(win ?? undefined!, {
        title: opts?.title || 'Guardar archivo',
        defaultPath: opts?.defaultPath && safeFileName(opts.defaultPath)
      })
      return res.canceled ? null : res.filePath ?? null
    })

    ipcMain.handle('nf:save-text-dialog', async (_e, opts: { title?: string; defaultPath?: string; content: string }) => {
      const win = getWindow()
      const res = await dialog.showSaveDialog(win ?? undefined!, {
        title: opts.title || 'Guardar archivo',
        defaultPath: opts.defaultPath && safeFileName(opts.defaultPath)
      })
      if (res.canceled || !res.filePath) return null
      await writeTextAtomic(res.filePath, opts.content)
      return res.filePath
    })

    // System, settings & backends
    ipcMain.handle('nf:get-settings', () => ({
      ...this.settings,
      resolvedOllamaModelsDir: resolveOllamaModelsDir(this.settings.ollamaModelsDir)
    }))

    ipcMain.handle('nf:save-settings', async (_e, next: Partial<AppSettings>) => {
      this.settings = {
        ...this.settings,
        ...next,
        permissions: {
          ...this.settings.permissions,
          ...(next.permissions ?? {})
        }
      }
      this.jobs.setMaxConcurrency(this.settings.maxJobConcurrency)
      await writeJsonAtomic(this.settingsPath, this.settings)
      return this.settings
    })

    ipcMain.handle('nf:get-system-info', async () => {
      const proj = this.projects.getCurrent()
      return getSystemInfo(proj?.rootPath)
    })

    ipcMain.handle('nf:detect-backends', async () => {
      return detectBackends(this.settings)
    })

    ipcMain.handle(
      'nf:estimate-resources',
      async (_e, input: Parameters<typeof estimateModelResources>[0] & { modelId?: string }) => {
        const insp = input.modelId ? await this.library.getInspection(input.modelId) : null
        if (!insp) return estimateModelResources(input)
        // La geometría real del modelo (cabezas KV, ventana deslizante...) manda sobre los valores por defecto.
        const kvLayers = insp.format === 'gguf' ? kvLayersFromGguf(insp.kv) : []
        const fromInspection = {
          nLayers: insp.blockCount,
          nHeads: insp.headCount,
          nKvHeads: insp.headCountKv,
          dModel: insp.embeddingLength,
          modelMaxCtx: insp.contextLength,
          totalTensorBytes: insp.totalTensorBytes || undefined,
          kvLayers: kvLayers.length > 0 ? kvLayers : undefined
        }
        const merged = { ...input }
        for (const [k, v] of Object.entries(fromInspection)) {
          if (v !== undefined) (merged as Record<string, unknown>)[k] = v
        }
        return estimateModelResources(merged)
      }
    )

    ipcMain.handle(
      'nf:analyze-ablation',
      (_e, args: { tensors: TensorInfo[]; targetId: string; targetLabel: string }) => {
        return analyzeStaticAblation(args.tensors, args.targetId, args.targetLabel)
      }
    )

    // Local OpenAI-compatible 127.0.0.1 server
    ipcMain.handle('nf:local-server-status', () => this.localServer.getStatus())
    ipcMain.handle('nf:local-server-start', async (_e, port?: number) => {
      if (!this.settings.localServerToken) {
        this.settings = { ...this.settings, localServerToken: crypto.randomBytes(24).toString('hex') }
        await writeJsonAtomic(this.settingsPath, this.settings)
      }
      return this.localServer.start(port ?? this.settings.localServerPort ?? 1337, this.settings.localServerToken)
    })
    ipcMain.handle('nf:local-server-stop', async () => this.localServer.stop())
    ipcMain.handle('nf:local-server-set-steer', (_e, prompt: string) =>
      this.localServer.setSteerPrompt(prompt || '')
    )

    // Library & inspection
    ipcMain.handle('nf:library-list', () => this.library.listWithPresence())

    ipcMain.handle('nf:library-import-file', async (_e, filePath: string) => {
      if (typeof filePath !== 'string' || !filePath) throw new Error('Ruta de archivo inválida')
      return this.library.importFile(filePath)
    })

    ipcMain.handle('nf:library-import-folder', async (_e, folderPath: string) => {
      if (typeof folderPath !== 'string' || !folderPath) throw new Error('Ruta de carpeta inválida')
      return this.library.importFolder(folderPath)
    })

    ipcMain.handle('nf:library-remove', async (_e, modelId: string) => {
      await this.library.removeRecord(modelId)
      return true
    })

    ipcMain.handle('nf:library-get-inspection', async (_e, modelId: string) => {
      return this.library.getInspection(modelId)
    })

    ipcMain.handle('nf:ollama-scan-store', async () => {
      return scanOllamaStore(this.settings.ollamaModelsDir)
    })

    ipcMain.handle('nf:ollama-import-manifest', async (_e, manifest: OllamaManifestRecord) => {
      return this.library.importOllamaManifest(manifest)
    })

    ipcMain.handle('nf:verify-model-hash', async (_e, modelId: string) => {
      const record = this.library.get(modelId)
      if (!record) throw new Error('Modelo no encontrado en la biblioteca')
      return this.jobs.enqueue('hash.verify', `SHA-256: ${record.name}`, async (ctx) => {
        ctx.log(`Calculando SHA-256 en streaming de ${record.primaryPath}`)
        const digest = await sha256FileStream(record.primaryPath, {
          signal: ctx.signal,
          onProgress: (p) => ctx.progress(p.percent, `${p.percent}% (${Math.round(p.bytesRead / (1024 * 1024))} MB)`)
        })
        let status: ModelRecord['hashStatus'] = 'verified'
        if (record.expectedSha256 && record.expectedSha256 !== digest) {
          status = 'mismatch'
          ctx.log(`ALERTA: hash calculado (${digest}) != esperado (${record.expectedSha256})`)
        } else if (record.expectedSha256) {
          ctx.log(`Hash verificado contra manifiesto Ollama: ${digest}`)
        } else {
          ctx.log(`SHA-256 registrado: ${digest}`)
        }
        await this.library.updateRecord(modelId, { sha256: digest, hashStatus: status })
        return { sha256: digest, hashStatus: status }
      })
    })

    ipcMain.handle('nf:analyze-tensor-stats', async (_e, args: { modelId: string; tensorName: string }) => {
      const record = this.library.get(args.modelId)
      const insp = await this.library.getInspection(args.modelId)
      if (!record || !insp) throw new Error('Inspección de modelo no disponible')
      const tensor = insp.tensors.find((t) => t.name === args.tensorName)
      if (!tensor) throw new Error(`Tensor no encontrado: ${args.tensorName}`)

      const fileToRead = tensor.shardFile && record.source === 'hf-folder'
        ? path.join(record.primaryPath, tensor.shardFile)
        : record.primaryPath

      return this.jobs.enqueue('tensor.stats', `Estadísticas: ${tensor.name}`, async (ctx) => {
        ctx.progress(15, `Leyendo ${tensor.name} (${tensor.dtype})...`)
        const stats = await analyzeTensorStats(fileToRead, tensor, this.settings.sampleLimitElements)
        ctx.progress(100, stats.supported ? 'Estadísticas calculadas' : stats.reason)
        return { ...stats, modelId: args.modelId }
      })
    })

    // Projects & Revisions
    ipcMain.handle('nf:project-current', () => this.projects.getCurrent())

    ipcMain.handle('nf:project-create', async (_e, args: { parentDir: string; name: string }) => {
      return this.projects.createProject(args.parentDir, args.name, this.settings.permissions, app.getVersion())
    })

    ipcMain.handle('nf:project-open', async (_e, rootPath: string) => {
      return this.projects.openProject(rootPath)
    })

    ipcMain.handle('nf:project-close', () => {
      this.projects.closeProject()
      return true
    })

    ipcMain.handle('nf:project-link-model', async (_e, modelId: string) => {
      const record = this.library.get(modelId)
      if (!record) throw new Error('Modelo no encontrado')
      const insp = await this.library.getInspection(modelId)
      return this.projects.linkModelToProject(record, insp, app.getVersion())
    })

    ipcMain.handle('nf:project-revisions', () => this.projects.listRevisions())

    ipcMain.handle(
      'nf:project-create-revision',
      async (_e, args: { operation: string; summary: string; data: Record<string, unknown>; status?: 'draft' | 'awaiting_approval' | 'committed' }) => {
        return this.projects.createRevision(args.operation, args.summary, args.data, app.getVersion(), {
          status: args.status ?? 'committed'
        })
      }
    )

    ipcMain.handle('nf:project-restore-revision', async (_e, revisionId: string) => {
      return this.projects.restoreRevision(revisionId)
    })

    ipcMain.handle('nf:project-get-ir', async (_e, revisionId?: string) => {
      return this.projects.getNeuralIR(revisionId)
    })

    ipcMain.handle('nf:project-read-audit', () => this.projects.readAudit())

    ipcMain.handle('nf:project-get-knowledge', () => this.projects.getKnowledgeGraph())

    ipcMain.handle('nf:project-save-knowledge', async (_e, data: KnowledgeGraphData) => {
      await this.projects.saveKnowledgeGraph(data)
      return true
    })

    ipcMain.handle('nf:project-get-edits', () => this.projects.getEditsDocument())
    ipcMain.handle('nf:project-save-edits', (_e, doc: EditsDocument) =>
      this.projects.saveEditsDocument(doc)
    )

    ipcMain.handle('nf:project-list-unlearning-evals', () => this.projects.listUnlearningEvals())
    ipcMain.handle('nf:project-save-unlearning-eval', (_e, point: UnlearningEvalPoint) =>
      this.projects.saveUnlearningEval(point)
    )

    ipcMain.handle('nf:project-write-artifact', async (_e, args: { subdir: 'exports' | 'experiments' | 'evaluations' | 'patches' | 'adapters' | 'licenses'; filename: string; content: string }) => {
      return this.projects.writeProjectArtifact(args.subdir, args.filename, args.content)
    })

    ipcMain.handle('nf:project-list-resources', () => this.projects.listProjectResources())

    ipcMain.handle('nf:project-delete-resources', async (_e, pathsToDelete: string[]) => {
      if (!Array.isArray(pathsToDelete) || pathsToDelete.length === 0) {
        return { deleted: [], errors: [] }
      }
      const win = getWindow()
      const ok = await this.confirmDialog(
        win,
        'Confirmar borrado de recursos locales',
        `Se eliminarán ${pathsToDelete.length} archivo(s) locales del proyecto .nforge.\n\nEsta acción NO modifica pesos originales externos ni copias remotas.\n¿Deseas continuar?`
      )
      if (!ok) return { deleted: [], errors: ['Operación cancelada por el usuario'] }
      return this.projects.deleteProjectResources(pathsToDelete)
    })

    // Exporters
    ipcMain.handle('nf:export-inventory', async (_e, args: { modelId: string; format: 'md' | 'json' | 'csv'; destPath: string }) => {
      const record = this.library.get(args.modelId)
      const insp = await this.library.getInspection(args.modelId)
      if (!record || !insp) throw new Error('Inspección no disponible')
      let content = ''
      if (args.format === 'md') content = buildInventoryMarkdown(record, insp)
      else if (args.format === 'csv') content = buildInventoryCsv(insp)
      else content = JSON.stringify(insp, null, 2)
      await writeTextAtomic(args.destPath, content)
      return args.destPath
    })

    ipcMain.handle('nf:export-verified-copy', async (_e, args: { modelId: string; destPath: string }) => {
      const record = this.library.get(args.modelId)
      if (!record) throw new Error('Modelo no encontrado')
      if (record.source === 'hf-folder') {
        throw new Error('La copia round-trip directa aplica a archivos individuales GGUF o SafeTensors')
      }
      const plan = await planModelCopy(record, args.destPath)
      const projectId = this.projects.getCurrent()?.id
      return this.jobs.enqueue('export.roundtrip', `Copia verificada: ${record.name}`, async (ctx) => {
        const res = await copyModelFiles(plan, {
          signal: ctx.signal,
          onProgress: (p, msg) => ctx.progress(p, msg)
        })
        for (const f of res.files) ctx.log(`SHA-256 verificado: ${f.path} (${f.sha256})`)
        // La copia entra en la biblioteca con el nombre que eligió el usuario, no con el del modelo original.
        const { record: copy } = await this.library.importFile(args.destPath, path.parse(args.destPath).name)
        await this.recordRevision(projectId, ctx, 'export.copy', `Copia verificada de ${record.name}`, {
          modelId: record.id,
          newModelId: copy.id,
          files: res.files
        })
        return { ...res, newModelId: copy.id }
      })
    })

    ipcMain.handle('nf:build-modelfile', (_e, opts: Parameters<typeof buildModelfile>[0]) => buildModelfile(opts))
    ipcMain.handle('nf:build-model-card', (_e, opts: Parameters<typeof buildModelCard>[0]) => buildModelCard(opts))
    ipcMain.handle('nf:build-mergekit-yaml', (_e, opts: Parameters<typeof buildMergekitYaml>[0]) => buildMergekitYaml(opts))
    ipcMain.handle('nf:build-trl-script', (_e, opts: Parameters<typeof buildTrlTrainScript>[0]) => buildTrlTrainScript(opts))
    ipcMain.handle('nf:build-axolotl-yaml', (_e, opts: Parameters<typeof buildAxolotlYaml>[0]) => buildAxolotlYaml(opts))
    ipcMain.handle('nf:build-bake-edits-script', (_e, opts: Parameters<typeof buildBakeEditsPythonScript>[0]) =>
      buildBakeEditsPythonScript(opts)
    )
    ipcMain.handle('nf:build-probe-script', (_e, opts: Parameters<typeof buildTransformerLensProbeScript>[0]) =>
      buildTransformerLensProbeScript(opts)
    )
    ipcMain.handle('nf:build-unlearning-script', (_e, opts: Parameters<typeof buildOpenUnlearningScript>[0]) =>
      buildOpenUnlearningScript(opts)
    )
    ipcMain.handle('nf:build-init-model-script', (_e, opts: Parameters<typeof buildInitModelPythonScript>[0]) =>
      buildInitModelPythonScript(opts)
    )

    // Obsidian
    ipcMain.handle('nf:obsidian-generate-brain', async (_e, modelId: string) => {
      const proj = this.projects.getCurrent()
      if (!proj) throw new Error('Abre o crea un proyecto .nforge primero')
      const record = this.library.get(modelId)
      if (!record) throw new Error('Modelo no encontrado')
      const insp = await this.library.getInspection(modelId)
      const kg = await this.projects.getKnowledgeGraph()
      return generateProjectBrainVault(
        proj.rootPath,
        record,
        insp,
        proj.activeRevisionId || 'base',
        kg
      )
    })

    ipcMain.handle('nf:obsidian-check-sync', async () => {
      const proj = this.projects.getCurrent()
      if (!proj) return []
      return checkObsidianSync(proj.rootPath, this.settings.externalObsidianVault || undefined)
    })

    ipcMain.handle('nf:obsidian-sync', async () => {
      const proj = this.projects.getCurrent()
      if (!proj) throw new Error('Abre o crea un proyecto .nforge primero')
      if (!this.settings.externalObsidianVault.trim()) {
        throw new Error('Configura la ruta de tu bóveda externa de Obsidian en Ajustes')
      }
      return syncObsidianNonConflicting(proj.rootPath, this.settings.externalObsidianVault.trim())
    })

    // Datasets
    ipcMain.handle('nf:dataset-import-split', async (_e, args: {
      sourcePath: string
      license: string
      provenance: string
      seed: number
      trainRatio: number
      valRatio: number
      testRatio: number
    }) => {
      const proj = this.projects.getCurrent()
      if (!proj) throw new Error('Abre o crea un proyecto .nforge primero para almacenar datasets')
      const report = await importAndSplitDataset({
        ...args,
        projectRoot: proj.rootPath
      })
      await this.projects.createRevision(
        'dataset.import',
        `Dataset importado: ${report.name} (${report.totalRows} filas, seed ${report.splits?.seed})`,
        { datasetId: report.id, license: report.license },
        app.getVersion(),
        { seed: args.seed }
      )
      return report
    })

    // Ollama API (from main process; never direct fetch from renderer)
    ipcMain.handle('nf:ollama-tags', () => listOllamaTags(this.settings.ollamaUrl))
    ipcMain.handle('nf:ollama-show', (_e, model: string) => showOllamaModel(this.settings.ollamaUrl, model))
    ipcMain.handle('nf:ollama-benchmark', (_e, args: { model: string; numCtx: number }) =>
      benchmarkOllamaModel(this.settings.ollamaUrl, args.model, args.numCtx)
    )

    ipcMain.handle('nf:ollama-chat-start', async (_e, req: OllamaChatRequest) => {
      const ctrl = new AbortController()
      this.chatControllers.set(req.requestId, ctrl)
      const win = getWindow()
      void streamOllamaChat(
        this.settings.ollamaUrl,
        req,
        (ev: OllamaStreamEvent) => {
          if (win && !win.isDestroyed()) {
            win.webContents.send('nf:ollama-stream', ev)
          }
          if (ev.type === 'done' || ev.type === 'error') {
            this.chatControllers.delete(req.requestId)
          }
        },
        ctrl.signal
      )
      return true
    })

    ipcMain.handle('nf:ollama-chat-abort', (_e, requestId: string) => {
      const ctrl = this.chatControllers.get(requestId)
      if (ctrl) {
        ctrl.abort()
        this.chatControllers.delete(requestId)
      }
      return true
    })

    ipcMain.handle(
      'nf:ollama-create-model',
      async (
        _e,
        payload: {
          model: string
          from: string
          system?: string
          template?: string
          parameters?: Record<string, unknown>
          license?: string
        }
      ) => {
        const win = getWindow()
        const ok = await this.confirmDialog(
          win,
          'Crear modelo derivado en Ollama',
          `Se creará "${payload.model}" en tu servidor Ollama local a partir de "${payload.from}".\nEl modelo original no se modifica.`
        )
        if (!ok) throw new Error('Creación cancelada por el usuario')

        const projectId = this.projects.getCurrent()?.id
        return this.jobs.enqueue('ollama.create', `Ollama create: ${payload.model}`, async (ctx) => {
          await createOllamaModel(
            this.settings.ollamaUrl,
            payload,
            (status) => ctx.log(status),
            ctx.signal
          )
          await this.recordRevision(projectId, ctx, 'ollama.create', `Creado modelo Ollama derivado: ${payload.model}`, payload)
          return { model: payload.model }
        })
      }
    )

    ipcMain.handle('nf:ollama-pull-model', async (_e, name: string) => {
      if (!this.settings.permissions.allowNetworkDownloads) {
        throw new Error('Permiso de descargas de red desactivado en Ajustes.')
      }
      const model = typeof name === 'string' ? name.trim() : ''
      if (!/^[\w.-]+([/:][\w.-]+)*$/.test(model)) throw new Error('Nombre de modelo inválido. Ejemplo: gemma4:e2b')
      const ok = await this.confirmDialog(
        getWindow(),
        'Descargar modelo con Ollama',
        `Tu servidor Ollama descargará "${model}" de su registro.\nPuede ocupar varios GB en disco. Si lo cancelas, Ollama podrá reanudarlo después.`
      )
      if (!ok) throw new Error('Descarga cancelada')

      return this.jobs.enqueue('ollama.pull', `Descargar ${model}`, async (ctx) => {
        const gb = (n: number): string => (n / 1024 ** 3).toFixed(2)
        await pullOllamaModel(
          this.settings.ollamaUrl,
          model,
          (status) => ctx.log(status),
          (p, done, total) => ctx.progress(p, `${p}% (${gb(done)} de ${gb(total)} GB)`),
          ctx.signal
        )
        const manifest = findPulledManifest((await scanOllamaStore(this.settings.ollamaModelsDir)).manifests, model)
        if (!manifest) {
          ctx.log('Descargado, pero no está en la carpeta local de Ollama: revisa su ruta en Ajustes.')
          return { model }
        }
        const { record } = await this.library.importOllamaManifest(manifest)
        return { model, newModelId: record.id }
      })
    })

    ipcMain.handle('nf:ollama-push-model', async (_e, model: string) => {
      if (!this.settings.permissions.allowPublish) {
        throw new Error('Permiso de publicación desactivado en Ajustes.')
      }
      const win = getWindow()
      const ok1 = await this.confirmDialog(
        win,
        'Publicación en registro Ollama (Paso 1/2)',
        `Estás a punto de subir "${model}" al registro Ollama.\nVerifica que conoces la licencia y tienes autorización para publicar.`
      )
      if (!ok1) throw new Error('Publicación cancelada')
      const ok2 = await this.confirmDialog(
        win,
        'Confirmación final de publicación (Paso 2/2)',
        `Confirmar subida definitiva de "${model}". La reversión local no elimina copias remotas.`
      )
      if (!ok2) throw new Error('Publicación cancelada')

      const projectId = this.projects.getCurrent()?.id
      return this.jobs.enqueue('ollama.push', `Ollama push: ${model}`, async (ctx) => {
        await pushOllamaModel(
          this.settings.ollamaUrl,
          model,
          (status) => ctx.log(status),
          ctx.signal
        )
        await this.recordRevision(projectId, ctx, 'publish.ollama', `Publicado en registro Ollama: ${model}`, { model })
        return { model, publishedAt: new Date().toISOString() }
      })
    })

    // External execution (strictly gated by permissions + binary detection + confirmation)
    ipcMain.handle('nf:run-quantize-gguf', async (_e, args: { modelId: string; outPath: string; quantType: string }) => {
      if (!this.settings.permissions.allowExternalCodeExec) {
        throw new Error('Permiso de ejecución de código externo desactivado en Ajustes.')
      }
      const caps = await detectBackends(this.settings)
      if (!caps.llamaQuantizePath) {
        throw new Error('No se encontró llama-quantize. Configura llama.cpp en Ajustes.')
      }
      const record = this.library.get(args.modelId)
      if (!record || record.format !== 'gguf') {
        throw new Error('La cuantización con llama-quantize requiere un modelo GGUF.')
      }
      if (await isSameFile(args.outPath, record.primaryPath)) {
        throw new Error('La salida no puede sobrescribir el GGUF original. Elige otro nombre.')
      }
      const safeQuant = args.quantType.replace(/[^A-Za-z0-9_]/g, '')
      const win = getWindow()
      const ok = await this.confirmDialog(
        win,
        'Ejecutar llama-quantize',
        `Se cuantizará "${record.name}" a ${safeQuant} generando:\n${args.outPath}\n\nEl archivo original permanece intacto.`
      )
      if (!ok) throw new Error('Cuantización cancelada')

      const bin = caps.llamaQuantizePath
      const projectId = this.projects.getCurrent()?.id
      return this.jobs.enqueue('quantize.gguf', `Cuantizar ${record.name} -> ${safeQuant}`, async (ctx) => {
        // --allow-requantize: los GGUF de Ollama ya vienen cuantizados; la UI avisa de la pérdida de calidad.
        await this.runExternalProcess(bin, ['--allow-requantize', record.primaryPath, args.outPath, safeQuant], ctx)
        const imported = await this.library.importFile(args.outPath)
        await this.recordRevision(projectId, ctx, 'quantize.gguf', `Cuantizado ${record.name} a ${safeQuant}`, {
          modelId: record.id,
          newModelId: imported.record.id,
          quantType: safeQuant,
          outPath: args.outPath
        })
        return { outPath: args.outPath, newModelId: imported.record.id }
      })
    })

    ipcMain.handle('nf:run-mergekit', async (_e, args: { yamlContent: string; outDir: string }) => {
      if (!this.settings.permissions.allowExternalCodeExec) {
        throw new Error('Permiso de ejecución de código externo desactivado en Ajustes.')
      }
      const caps = await detectBackends(this.settings)
      if (!caps.mergekitYamlPath) {
        throw new Error('mergekit-yaml no detectado en el sistema.')
      }
      await assertEmptyDir(args.outDir)
      const win = getWindow()
      const ok = await this.confirmDialog(
        win,
        'Ejecutar mergekit-yaml',
        `Se ejecutará la fusión en:\n${args.outDir}`
      )
      if (!ok) throw new Error('Fusión cancelada')

      const tmpYaml = path.join(app.getPath('temp'), `nf-merge-${crypto.randomUUID()}.yaml`)
      await fs.writeFile(tmpYaml, args.yamlContent, 'utf-8')
      const bin = caps.mergekitYamlPath
      const projectId = this.projects.getCurrent()?.id

      return this.jobs.enqueue('merge.mergekit', 'Fusión mergekit-yaml', async (ctx) => {
        try {
          await withEmptyDir(args.outDir, () => this.runExternalProcess(bin, [tmpYaml, args.outDir], ctx))
          await this.recordRevision(projectId, ctx, 'merge.mergekit', `Fusión guardada en ${args.outDir}`, {
            outDir: args.outDir,
            recipe: args.yamlContent
          })
          return { outDir: args.outDir }
        } finally {
          await fs.unlink(tmpYaml).catch(() => {})
        }
      })
    })

    ipcMain.handle('nf:run-train-script', async (_e, args: { scriptContent: string; title: string; kind?: PythonScriptKind }) => {
      if (!this.settings.permissions.allowExternalCodeExec) {
        throw new Error('Permiso de ejecución de código externo desactivado en Ajustes.')
      }
      const caps = await detectBackends(this.settings)
      const kind = args.kind ?? 'train'
      const check = checkPythonScriptBackend(caps, kind)
      if (!check.ok || !caps.pythonPath) throw new Error(check.reason)
      const win = getWindow()
      const ok = await this.confirmDialog(
        win,
        'Ejecutar script Python',
        `Se lanzará el proceso Python local (${caps.pythonPath}) para:\n${args.title}`
      )
      if (!ok) throw new Error('Ejecución cancelada')

      const proj = this.projects.getCurrent()
      const scriptPath = proj
        ? await this.projects.writeProjectArtifact('experiments', `train_${Date.now()}.py`, args.scriptContent)
        : path.join(app.getPath('temp'), `nf-train-${crypto.randomUUID()}.py`)

      if (!proj) {
        await writeTextAtomic(scriptPath, args.scriptContent)
      }

      const py = caps.pythonPath
      const { type, operation } = PYTHON_JOBS[kind]
      return this.jobs.enqueue(type, args.title, async (ctx) => {
        await this.runExternalProcess(py, ['-u', scriptPath], ctx, proj?.rootPath ?? path.dirname(scriptPath))
        if (operation) await this.recordRevision(proj?.id, ctx, operation, args.title, { scriptPath })
        return { scriptPath }
      })
    })

    // Jobs
    ipcMain.handle('nf:jobs-list', () => this.jobs.list())
    ipcMain.handle('nf:jobs-cancel', (_e, jobId: string) => this.jobs.cancel(jobId))
  }

  /** Anota en el Historial un trabajo ya terminado; si falla, el resultado del trabajo sigue siendo válido. */
  private async recordRevision(
    projectId: string | undefined,
    ctx: { signal: AbortSignal; log: (s: string) => void },
    operation: string,
    summary: string,
    args: Record<string, unknown>
  ): Promise<void> {
    if (!projectId || ctx.signal.aborted) return
    if (this.projects.getCurrent()?.id !== projectId) {
      ctx.log('El proyecto cambió durante el trabajo: no se registró la revisión.')
      return
    }
    try {
      await this.projects.createRevision(operation, summary, args, app.getVersion())
    } catch (err) {
      ctx.log(`No se pudo registrar la revisión: ${(err as Error).message}`)
    }
  }

  private async runExternalProcess(
    bin: string,
    args: string[],
    ctx: { signal: AbortSignal; log: (s: string) => void; progress: (p: number, m?: string) => void },
    cwd?: string
  ): Promise<void> {
    ctx.log(`Ejecutando: ${bin} ${args.join(' ')}`)
    let lastLine = ''
    await new Promise<void>((resolve, reject) => {
      // Sin buffer y en UTF-8 para que los logs lleguen en vivo y sin caracteres rotos.
      const child = spawn(bin, args, {
        shell: false,
        cwd,
        env: { ...process.env, PYTHONUNBUFFERED: '1', PYTHONIOENCODING: 'utf-8' }
      })
      const emit = (line: string): void => {
        if (!line.trim()) return
        lastLine = line.trim()
        ctx.log(line)
      }
      // Un trozo puede cortar una línea (o un carácter UTF-8): el resto espera al siguiente.
      const pending = { out: '', err: '' }
      const reader =
        (key: 'out' | 'err') =>
        (chunk: string): void => {
          const parts = (pending[key] + chunk).split(/\r?\n|\r/)
          pending[key] = parts.pop() ?? ''
          parts.forEach(emit)
        }
      child.stdout.setEncoding('utf8')
      child.stderr.setEncoding('utf8')
      const onAbort = (): void => {
        child.kill('SIGTERM')
      }
      if (ctx.signal.aborted) {
        onAbort()
        reject(new Error('Cancelado'))
        return
      }
      ctx.signal.addEventListener('abort', onAbort, { once: true })

      child.stdout.on('data', reader('out'))
      child.stderr.on('data', reader('err'))
      child.on('error', (err) => {
        ctx.signal.removeEventListener('abort', onAbort)
        reject(err)
      })
      child.on('close', (code) => {
        emit(pending.out)
        emit(pending.err)
        ctx.signal.removeEventListener('abort', onAbort)
        if (ctx.signal.aborted) reject(new Error('Cancelado por el usuario'))
        else if (code === 0) resolve()
        else reject(new Error(`Proceso terminó con código ${code}${lastLine ? `: ${lastLine.slice(0, 300)}` : ''}`))
      })
    })
  }
}
