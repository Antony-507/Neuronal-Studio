import { contextBridge, ipcRenderer } from 'electron'
import type {
  OllamaBenchmarkResult,
  AblationAnalysisResult,
  AppSettings,
  AuditEntry,
  BackendCapabilities,
  DatasetReport,
  EditsDocument,
  JobRecord,
  KnowledgeGraphData,
  LocalServerStatus,
  MemoryEstimate,
  MergeRecipeOptions,
  ModelInspection,
  ModelRecord,
  NeuralIR,
  ObsidianSyncItem,
  OllamaChatRequest,
  OllamaManifestRecord,
  OllamaStreamEvent,
  ProjectManifest,
  ProjectResourceItem,
  RevisionRecord,
  SystemInfo,
  TensorInfo,
  UnlearningEvalPoint
} from '../shared/types'

const api = {
  pickFile: (opts?: { title?: string; filters?: { name: string; extensions: string[] }[] }): Promise<string | null> =>
    ipcRenderer.invoke('nf:pick-file', opts),
  pickFolder: (opts?: { title?: string }): Promise<string | null> =>
    ipcRenderer.invoke('nf:pick-folder', opts),
  saveFile: (opts?: { title?: string; defaultPath?: string }): Promise<string | null> =>
    ipcRenderer.invoke('nf:save-file', opts),
  saveTextDialog: (opts: { title?: string; defaultPath?: string; content: string }): Promise<string | null> =>
    ipcRenderer.invoke('nf:save-text-dialog', opts),

  getSettings: (): Promise<AppSettings & { resolvedOllamaModelsDir?: string }> =>
    ipcRenderer.invoke('nf:get-settings'),
  saveSettings: (next: Partial<AppSettings>): Promise<AppSettings> =>
    ipcRenderer.invoke('nf:save-settings', next),
  getSystemInfo: (): Promise<SystemInfo> => ipcRenderer.invoke('nf:get-system-info'),
  detectBackends: (): Promise<BackendCapabilities> => ipcRenderer.invoke('nf:detect-backends'),
  estimateResources: (input: Record<string, unknown>): Promise<MemoryEstimate> =>
    ipcRenderer.invoke('nf:estimate-resources', input),
  analyzeAblation: (args: {
    tensors: TensorInfo[]
    targetId: string
    targetLabel: string
  }): Promise<AblationAnalysisResult> => ipcRenderer.invoke('nf:analyze-ablation', args),

  localServerStatus: (): Promise<LocalServerStatus> => ipcRenderer.invoke('nf:local-server-status'),
  localServerStart: (port?: number): Promise<LocalServerStatus> => ipcRenderer.invoke('nf:local-server-start', port),
  localServerStop: (): Promise<LocalServerStatus> => ipcRenderer.invoke('nf:local-server-stop'),
  localServerSetSteer: (prompt: string): Promise<LocalServerStatus> =>
    ipcRenderer.invoke('nf:local-server-set-steer', prompt),

  libraryList: (): Promise<ModelRecord[]> => ipcRenderer.invoke('nf:library-list'),
  libraryImportFile: (filePath: string): Promise<{ record: ModelRecord; inspection?: ModelInspection }> =>
    ipcRenderer.invoke('nf:library-import-file', filePath),
  libraryImportFolder: (folderPath: string): Promise<{ record: ModelRecord; inspection: ModelInspection }> =>
    ipcRenderer.invoke('nf:library-import-folder', folderPath),
  libraryRemove: (modelId: string): Promise<boolean> => ipcRenderer.invoke('nf:library-remove', modelId),
  libraryGetInspection: (modelId: string): Promise<ModelInspection | null> =>
    ipcRenderer.invoke('nf:library-get-inspection', modelId),

  ollamaScanStore: (): Promise<{
    found: boolean
    modelsDir: string
    message: string
    manifests: OllamaManifestRecord[]
  }> => ipcRenderer.invoke('nf:ollama-scan-store'),
  ollamaImportManifest: (manifest: OllamaManifestRecord): Promise<{ record: ModelRecord; inspection?: ModelInspection }> =>
    ipcRenderer.invoke('nf:ollama-import-manifest', manifest),
  verifyModelHash: (modelId: string): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:verify-model-hash', modelId),
  analyzeTensorStats: (args: { modelId: string; tensorName: string }): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:analyze-tensor-stats', args),

  projectCurrent: (): Promise<ProjectManifest | null> => ipcRenderer.invoke('nf:project-current'),
  projectCreate: (args: { parentDir: string; name: string }): Promise<ProjectManifest> =>
    ipcRenderer.invoke('nf:project-create', args),
  projectOpen: (rootPath: string): Promise<ProjectManifest> =>
    ipcRenderer.invoke('nf:project-open', rootPath),
  projectClose: (): Promise<boolean> => ipcRenderer.invoke('nf:project-close'),
  projectLinkModel: (modelId: string): Promise<{ manifest: ProjectManifest; revision: RevisionRecord }> =>
    ipcRenderer.invoke('nf:project-link-model', modelId),
  projectRevisions: (): Promise<RevisionRecord[]> => ipcRenderer.invoke('nf:project-revisions'),
  projectCreateRevision: (args: {
    operation: string
    summary: string
    data: Record<string, unknown>
    status?: 'draft' | 'awaiting_approval' | 'committed'
  }): Promise<RevisionRecord> => ipcRenderer.invoke('nf:project-create-revision', args),
  projectRestoreRevision: (revisionId: string): Promise<ProjectManifest> =>
    ipcRenderer.invoke('nf:project-restore-revision', revisionId),
  projectGetIR: (revisionId?: string): Promise<NeuralIR | null> =>
    ipcRenderer.invoke('nf:project-get-ir', revisionId),
  projectReadAudit: (): Promise<AuditEntry[]> => ipcRenderer.invoke('nf:project-read-audit'),
  projectGetKnowledge: (): Promise<KnowledgeGraphData> => ipcRenderer.invoke('nf:project-get-knowledge'),
  projectSaveKnowledge: (data: KnowledgeGraphData): Promise<boolean> =>
    ipcRenderer.invoke('nf:project-save-knowledge', data),
  projectGetEdits: (): Promise<EditsDocument> => ipcRenderer.invoke('nf:project-get-edits'),
  projectSaveEdits: (doc: EditsDocument): Promise<EditsDocument> =>
    ipcRenderer.invoke('nf:project-save-edits', doc),
  projectListUnlearningEvals: (): Promise<UnlearningEvalPoint[]> =>
    ipcRenderer.invoke('nf:project-list-unlearning-evals'),
  projectSaveUnlearningEval: (point: UnlearningEvalPoint): Promise<UnlearningEvalPoint[]> =>
    ipcRenderer.invoke('nf:project-save-unlearning-eval', point),
  projectWriteArtifact: (args: {
    subdir: 'exports' | 'experiments' | 'evaluations' | 'patches' | 'adapters' | 'licenses'
    filename: string
    content: string
  }): Promise<string> => ipcRenderer.invoke('nf:project-write-artifact', args),
  projectListResources: (): Promise<ProjectResourceItem[]> => ipcRenderer.invoke('nf:project-list-resources'),
  projectDeleteResources: (pathsToDelete: string[]): Promise<{ deleted: string[]; errors: string[] }> =>
    ipcRenderer.invoke('nf:project-delete-resources', pathsToDelete),

  exportInventory: (args: { modelId: string; format: 'md' | 'json' | 'csv'; destPath: string }): Promise<string> =>
    ipcRenderer.invoke('nf:export-inventory', args),
  exportVerifiedCopy: (args: { modelId: string; destPath: string }): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:export-verified-copy', args),
  buildModelfile: (opts: Record<string, unknown>): Promise<string> =>
    ipcRenderer.invoke('nf:build-modelfile', opts),
  buildModelCard: (opts: Record<string, unknown>): Promise<string> =>
    ipcRenderer.invoke('nf:build-model-card', opts),
  buildMergekitYaml: (opts: MergeRecipeOptions): Promise<string> =>
    ipcRenderer.invoke('nf:build-mergekit-yaml', opts),
  buildTrlScript: (opts: Record<string, unknown>): Promise<string> =>
    ipcRenderer.invoke('nf:build-trl-script', opts),
  buildAxolotlYaml: (opts: Record<string, unknown>): Promise<string> =>
    ipcRenderer.invoke('nf:build-axolotl-yaml', opts),
  buildBakeEditsScript: (opts: {
    edits: EditsDocument
    sourcePath: string
    outputPath: string
  }): Promise<string> => ipcRenderer.invoke('nf:build-bake-edits-script', opts),
  buildProbeScript: (opts: {
    modelPath: string
    cleanPrompt: string
    corruptedPrompt?: string
    targetLayer?: number
  }): Promise<string> => ipcRenderer.invoke('nf:build-probe-script', opts),
  buildUnlearningScript: (opts: {
    modelPath: string
    forgetPath: string
    retainPath: string
    outputDir: string
    strategy: 'npo' | 'simnpo' | 'grad_diff' | 'rmu'
    beta?: number
    lr?: number
  }): Promise<string> => ipcRenderer.invoke('nf:build-unlearning-script', opts),
  buildInitModelScript: (opts: {
    configJson: string
    outputDir: string
    smokeSteps?: number
  }): Promise<string> => ipcRenderer.invoke('nf:build-init-model-script', opts),

  obsidianGenerateBrain: (modelId: string): Promise<{ brainRoot: string; filesWritten: number }> =>
    ipcRenderer.invoke('nf:obsidian-generate-brain', modelId),
  obsidianCheckSync: (): Promise<ObsidianSyncItem[]> => ipcRenderer.invoke('nf:obsidian-check-sync'),
  obsidianSync: (): Promise<{ copiedToVault: number; pulledFromVault: number; conflicts: string[] }> =>
    ipcRenderer.invoke('nf:obsidian-sync'),

  datasetImportSplit: (args: Record<string, unknown>): Promise<DatasetReport> =>
    ipcRenderer.invoke('nf:dataset-import-split', args),

  ollamaTags: (): Promise<{
    reachable: boolean
    models: { name: string; model: string; size: number; modified_at: string; details?: Record<string, unknown> }[]
    error?: string
  }> => ipcRenderer.invoke('nf:ollama-tags'),
  ollamaShow: (model: string): Promise<Record<string, unknown>> => ipcRenderer.invoke('nf:ollama-show', model),
  ollamaBenchmark: (args: { model: string; numCtx: number }): Promise<OllamaBenchmarkResult> =>
    ipcRenderer.invoke('nf:ollama-benchmark', args),
  ollamaChatStart: (req: OllamaChatRequest): Promise<boolean> => ipcRenderer.invoke('nf:ollama-chat-start', req),
  ollamaChatAbort: (requestId: string): Promise<boolean> => ipcRenderer.invoke('nf:ollama-chat-abort', requestId),
  ollamaCreateModel: (payload: Record<string, unknown>): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:ollama-create-model', payload),
  ollamaPullModel: (model: string): Promise<JobRecord> => ipcRenderer.invoke('nf:ollama-pull-model', model),
  ollamaPushModel: (model: string): Promise<JobRecord> => ipcRenderer.invoke('nf:ollama-push-model', model),

  runQuantizeGguf: (args: { modelId: string; outPath: string; quantType: string }): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:run-quantize-gguf', args),
  runMergekit: (args: { yamlContent: string; outDir: string }): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:run-mergekit', args),
  runTrainScript: (args: { scriptContent: string; title: string; kind?: 'train' | 'train_qlora' | 'bake' | 'probe' | 'init' | 'unlearn' }): Promise<JobRecord> =>
    ipcRenderer.invoke('nf:run-train-script', args),

  jobsList: (): Promise<JobRecord[]> => ipcRenderer.invoke('nf:jobs-list'),
  jobsCancel: (jobId: string): Promise<boolean> => ipcRenderer.invoke('nf:jobs-cancel', jobId),

  onJobEvent: (cb: (job: JobRecord) => void): (() => void) => {
    const handler = (_e: Electron.IpcRendererEvent, job: JobRecord): void => cb(job)
    ipcRenderer.on('nf:job-event', handler)
    return () => ipcRenderer.removeListener('nf:job-event', handler)
  },
  onOllamaStream: (cb: (ev: OllamaStreamEvent) => void): (() => void) => {
    const handler = (_e: Electron.IpcRendererEvent, ev: OllamaStreamEvent): void => cb(ev)
    ipcRenderer.on('nf:ollama-stream', handler)
    return () => ipcRenderer.removeListener('nf:ollama-stream', handler)
  }
}

export type NeuronalStudioApi = typeof api

contextBridge.exposeInMainWorld('nf', api)
