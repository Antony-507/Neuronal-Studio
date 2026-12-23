export type WorkspaceId =
  | 'model-hub'
  | 'architecture-studio'
  | 'neural-explorer'
  | 'defragment-lab'
  | 'knowledge-map'
  | 'neural-editor'
  | 'fusion-lab'
  | 'model-builder'
  | 'training-lab'
  | 'unlearning-lab'
  | 'optimization-lab'
  | 'test-arena'
  | 'export-center'
  | 'publish-center'
  | 'version-control'
  | 'settings'

export type ModelFormat = 'gguf' | 'safetensors' | 'ollama' | 'pytorch-unsupported' | 'onnx-planned' | 'unknown'

export interface ParserIssue {
  severity: 'error' | 'warning'
  code: string
  message: string
  tensorName?: string
}

export interface TensorInfo {
  name: string
  dims: number[]
  dtype: string
  ggmlTypeId?: number
  blockSize: number
  typeSize: number
  nElements: number
  byteSize: number
  offset: number // relative to tensor data start
  absOffset: number // absolute byte offset in file
  shardFile?: string
}

export interface ArraySummaryKV {
  type: 'array'
  itemType: string
  length: number
  preview: unknown[]
}

export interface ModelInspection {
  format: ModelFormat
  filePath: string
  fileSize: number
  architecture?: string
  modelName?: string
  fileType?: number | string
  quantization?: string
  contextLength?: number
  blockCount?: number
  embeddingLength?: number
  headCount?: number
  headCountKv?: number
  vocabSize?: number
  chatTemplate?: string
  license?: string
  paramCount: number
  totalTensorBytes: number
  alignment?: number
  dataStart?: number
  ggufVersion?: number
  tensorCount: number
  kv: Record<string, unknown>
  tensors: TensorInfo[]
  issues: ParserIssue[]
  auxiliaryFiles?: string[]
  shards?: string[]
}

export interface OllamaBlobLayer {
  mediaType: string
  digest: string
  size: number
  blobPath: string
  exists: boolean
}

export interface OllamaManifestRecord {
  id: string
  registry: string
  namespace: string
  name: string
  tag: string
  fullName: string
  manifestPath: string
  totalSize: number
  modelBlobPath?: string
  projectorBlobPath?: string
  adapterBlobPath?: string
  template?: string
  system?: string
  params?: string
  license?: string
  layers: OllamaBlobLayer[]
}

export interface ModelRecord {
  id: string
  name: string
  format: ModelFormat
  source: 'local-file' | 'hf-folder' | 'ollama-manifest'
  primaryPath: string
  relatedPaths: string[]
  totalBytes: number
  hashStatus: 'unverified' | 'verified' | 'mismatch' | 'error'
  sha256?: string
  expectedSha256?: string
  architecture?: string
  paramCount: number
  quantization?: string
  license?: string
  contextLength?: number
  blockCount?: number
  vocabSize?: number
  importedAt: string
  issueCount: number
  ollamaRef?: string
  notes?: string
  inspectionError?: string
  /** El archivo ya no está en disco. Solo lo rellena el listado. */
  missing?: boolean
}

export interface TensorStatsResult {
  tensorName: string
  /** Modelo al que pertenece; evita mezclar stats de tensores homónimos. */
  modelId?: string
  dtype: string
  nElements: number
  sampled: boolean
  sampleCount: number
  supported: boolean
  reason?: string
  min?: number
  max?: number
  mean?: number
  std?: number
  l2?: number
  sparsity?: number
  nonFinite?: number
  outliers?: number
  histogram?: { binStart: number; binEnd: number; count: number }[]
}

export type HardwareFitVerdict = 'fits_vram' | 'partial_offload' | 'cpu_only' | 'exceeds_ram'

export interface HardwareFitResult {
  verdict: HardwareFitVerdict
  label: string
  gpuLayersRecommended: number
  totalLayers: number
  vramAvailableBytes: number
  ramAvailableBytes: number
  vramUsageRatio: number
  ramUsageRatio: number
  projectedTpsRange?: { min: number; max: number }
  isTheoretical: true
  notes: string
}

export interface MemoryEstimate {
  weightsBytes: number
  kvCacheBytes: number
  inferenceBytes: number
  fullTrainAdamWBytes: number
  lora16TrainBytes: number
  qlora4TrainBytes: number
  flopsPerToken?: number
  hardwareFit?: HardwareFitResult
  /** Mayor contexto (de 2k en potencias de 2 hasta el máximo del modelo) que cabe entero en VRAM / en RAM. */
  maxCtxFullGpu?: number
  maxCtxRam?: number
  trainSeqLen?: number
  isTheoretical: true
  assumptions: string
}

export interface AblationAnalysisResult {
  targetId: string
  targetLabel: string
  verdict: 'prunable_candidate' | 'risky' | 'breaks_model'
  affectedTensors: number
  paramDelta: number
  byteDelta: number
  rationale: string
  isStaticAnalysis: true
}

export type EditOperationKind =
  | 'scale_tensor'
  | 'ablate_component'
  | 'ephemeral_steer'
  | 'fact_patch'
  | 'lora_adapter'

export interface EditOperation {
  id: string
  enabled: boolean
  kind: EditOperationKind
  target: string
  summary: string
  params: Record<string, unknown>
  createdAt: string
}

export interface EditsSnapshot {
  id: string
  name: string
  createdAt: string
  operations: EditOperation[]
}

export interface EditsDocument {
  schema: 'neuralforge.edits/v1'
  modelId?: string
  baseSha256?: string
  updatedAt: string
  operations: EditOperation[]
  snapshots: EditsSnapshot[]
}

export interface MergeSliceSource {
  model: string
  layerRange: [number, number]
}

export interface MergeRecipeOptions {
  method: 'linear' | 'slerp' | 'task_arithmetic' | 'ties' | 'dare_ties' | 'model_stock' | 'passthrough'
  baseModel?: string
  dtype: 'float16' | 'bfloat16' | 'float32'
  tokenizerSource?: string
  /** Factor de interpolación SLERP (0 = base, 1 = el otro modelo). */
  slerpT?: number
  models?: {
    path: string
    weight?: number
    weightGradient?: number[]
    density?: number
  }[]
  slices?: {
    sources: MergeSliceSource[]
  }[]
}

export interface UnlearningEvalPoint {
  id: string
  label: string
  model: string
  strategy?: string
  forgetQuality: number // 0..1 (higher = better forgetting on forget prompts)
  retainUtility: number // 0..1 (higher = better retention on utility prompts)
  forgetPromptsCount: number
  retainPromptsCount: number
  timestamp: string
  source: 'measured_ollama' | 'imported_artifact'
}

export interface LocalServerStatus {
  running: boolean
  host: '127.0.0.1'
  port: number
  startedAt?: string
  requestCount: number
  activeSteerSystemPrompt?: string
}

export type JobStatus =
  | 'planned'
  | 'queued'
  | 'running'
  | 'validating'
  | 'awaiting_approval'
  | 'committed'
  | 'failed'
  | 'cancelled'

export interface JobRecord {
  id: string
  type: string
  title: string
  status: JobStatus
  progress: number // 0-100
  message?: string
  error?: string
  logs: string[]
  createdAt: string
  startedAt?: string
  finishedAt?: string
  result?: unknown
}

export interface RevisionRecord {
  id: string
  parents: string[]
  operation: string
  args: Record<string, unknown>
  sourceHashes: Record<string, string>
  appVersion: string
  platform: string
  seed?: number
  results?: Record<string, unknown>
  status: 'draft' | 'awaiting_approval' | 'committed' | 'reverted'
  createdAt: string
  summary: string
}

export interface NeuralIR {
  schema_version: 'neuralir/v1'
  model_id: string
  revision_id: string
  architecture_id: string
  modalities: string[]
  tensor_catalog: {
    name: string
    shape: number[]
    dtype: string
    layout: string
    shard?: string
    checksum?: string
    quantization?: string
    source: string
  }[]
  tokenizer: {
    vocab_size?: number
    chat_template?: string
  }
  runtime_config: Record<string, unknown>
  licenses: string[]
  lineage: {
    parents: string[]
    source_paths: string[]
  }
  capabilities: string[]
  unsupported: string[]
}

export interface ProjectManifest {
  schema_version: 'nforge.project/v1'
  id: string
  name: string
  rootPath: string
  createdAt: string
  activeRevisionId?: string
  modelIds: string[]
  permissions: AppPermissions
}

export interface AuditEntry {
  ts: string
  action: string
  detail: string
  revisionId?: string
  projectId?: string
}

export interface AppPermissions {
  allowNetworkDownloads: boolean
  allowExternalCodeExec: boolean
  allowPublish: boolean
}

export interface AppSettings {
  theme: 'dark' | 'light'
  ollamaModelsDir: string
  ollamaUrl: string
  llamaCppDir: string
  pythonPath: string
  externalObsidianVault: string
  sampleLimitElements: number
  maxJobConcurrency: number
  localServerPort: number
  /** Token Bearer de la API local; se genera al primer arranque. */
  localServerToken?: string
  permissions: AppPermissions
}

export interface SystemInfo {
  platform: string
  arch: string
  osRelease: string
  cpuModel: string
  cpuCores: number
  totalMemBytes: number
  freeMemBytes: number
  diskFreeBytes?: number
  diskTotalBytes?: number
  gpuName: string
  gpuVramMB?: number
}

export interface BackendCapabilities {
  pythonPath?: string
  pythonVersion?: string
  torch?: string
  transformers?: string
  peft?: string
  trl?: string
  accelerate?: string
  bitsandbytes?: string
  datasets?: string
  mergekit?: string
  safetensors?: string
  transformerLens?: string
  cudaAvailable?: boolean
  ollamaCli?: string
  ollamaServerVersion?: string
  ollamaServerReachable: boolean
  llamaQuantizePath?: string
  mergekitYamlPath?: string
  capabilities: {
    readInspect: { available: true; reason: string }
    hashVerify: { available: true; reason: string }
    structuralDefrag: { available: true; reason: string }
    ollamaChat: { available: boolean; reason: string }
    ollamaCreate: { available: boolean; reason: string }
    ollamaPush: { available: boolean; reason: string }
    quantizeGguf: { available: boolean; reason: string }
    mergeModels: { available: boolean; reason: string }
    trainPython: { available: boolean; reason: string }
    interpretabilitySae: { available: boolean; reason: string }
    factualWeightEdit: { available: boolean; reason: string }
    unlearningExec: { available: boolean; reason: string }
  }
}

export type CircuitNodeRole =
  | 'general'
  | 'input_token'
  | 'induction_head'
  | 'attention_sink'
  | 'prev_token_head'
  | 'sae_feature'
  | 'mlp_transcoder'
  | 'output_logit'

export interface KnowledgeNode {
  id: string
  label: string
  kind: 'observable' | 'hipotesis' | 'memoria_externa' | 'operacion_propuesta'
  role?: CircuitNodeRole
  uncertainty: 'baja' | 'media' | 'alta'
  evidence: string
  linkedTensors: string[]
  layerIndex?: number
  headIndex?: number
  activationScore?: number
  pinnedForSteer?: boolean
  x: number
  y: number
}

export interface KnowledgeEdge {
  id: string
  source: string
  target: string
  relation: string
  weight?: number // -1.0 to +1.0 attribution score
}

export interface KnowledgeGraphData {
  nodes: KnowledgeNode[]
  edges: KnowledgeEdge[]
}

export interface DatasetReport {
  id: string
  name: string
  format: 'jsonl' | 'csv' | 'markdown'
  sourcePath: string
  license: string
  provenance: string
  totalRows: number
  duplicateRows: number
  /** Líneas JSONL descartadas por no ser un objeto JSON válido. */
  invalidRows?: number
  fields: string[]
  sampleRows?: Record<string, unknown>[]
  sensitiveFindings: { type: string; count: number }[]
  splits?: {
    seed: number
    trainCount: number
    valCount: number
    testCount: number
    trainPath: string
    valPath: string
    testPath: string
  }
  createdAt: string
}

export interface ObsidianSyncItem {
  relativePath: string
  status: 'in_sync' | 'modified_local' | 'modified_vault' | 'conflict' | 'new_in_vault'
  localHash?: string
  externalHash?: string
}

export interface OllamaChatRequest {
  requestId: string
  model: string
  messages: { role: 'system' | 'user' | 'assistant'; content: string }[]
  logprobs?: boolean
  options?: {
    temperature?: number
    top_p?: number
    seed?: number
    num_ctx?: number
  }
}

export interface TokenLogprobItem {
  token: string
  logprob: number
  prob: number
}

export interface OllamaStreamEvent {
  requestId: string
  /** `thinking`: razonamiento previo a la respuesta; llega en `token`, pero no forma parte de ella. */
  type: 'token' | 'thinking' | 'done' | 'error'
  token?: string
  tokenLogprobs?: TokenLogprobItem[]
  error?: string
  metrics?: {
    ttftMs: number
    totalDurationMs: number
    loadDurationMs: number
    evalCount: number
    tokensPerSec: number
  }
}

export interface ProjectResourceItem {
  category: 'exports' | 'brain' | 'adapters' | 'datasets' | 'evaluations' | 'patches'
  relativePath: string
  fullPath: string
  sizeBytes: number
}

export interface OllamaBenchmarkResult {
  model: string
  numCtx: number
  tokensPerSec: number
  promptTokensPerSec: number
  loadMs: number
  evalCount: number
  /** Memoria que Ollama tiene cargada para el modelo (/api/ps). */
  loadedBytes?: number
  vramBytes?: number
  gpuPercent?: number
}
