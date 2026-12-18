import { create } from 'zustand'
import type {
  AppSettings,
  AuditEntry,
  BackendCapabilities,
  EditOperation,
  EditsDocument,
  JobRecord,
  LocalServerStatus,
  ModelInspection,
  ModelRecord,
  ProjectManifest,
  RevisionRecord,
  SystemInfo,
  TensorInfo,
  TensorStatsResult,
  WorkspaceId
} from '../../shared/types'

export interface PropertySelection {
  title: string
  subtitle?: string
  fields: { label: string; value: string }[]
  rawJson?: unknown
}

export interface ToastMessage {
  id: string
  kind: 'info' | 'ok' | 'err'
  text: string
}

const EMPTY_EDITS: EditsDocument = {
  schema: 'neuralforge.edits/v1',
  updatedAt: new Date().toISOString(),
  operations: [],
  snapshots: []
}

interface AppState {
  workspace: WorkspaceId
  setWorkspace: (w: WorkspaceId) => void

  // Calm layout controls
  sidebarCollapsed: boolean
  setSidebarCollapsed: (v: boolean) => void
  inspectorOpen: boolean
  setInspectorOpen: (v: boolean) => void
  commandPaletteOpen: boolean
  setCommandPaletteOpen: (v: boolean) => void

  models: ModelRecord[]
  selectedModelId: string | null
  comparisonModelId: string | null
  setComparisonModelId: (id: string | null) => void
  inspections: Record<string, ModelInspection>
  tensorStats: Record<string, TensorStatsResult>
  selectedTensor: TensorInfo | null

  project: ProjectManifest | null
  revisions: RevisionRecord[]
  audit: AuditEntry[]

  // Shared non-destructive intervention loop state
  editsDoc: EditsDocument
  editsHistoryPast: EditOperation[][]
  editsHistoryFuture: EditOperation[][]
  activeSteerPrompt: string
  setActiveSteerPrompt: (prompt: string) => Promise<void>
  addEditOperation: (op: Omit<EditOperation, 'id' | 'createdAt'>) => Promise<void>
  toggleEditOperation: (id: string) => Promise<void>
  removeEditOperation: (id: string) => Promise<void>
  undoEditOperation: () => Promise<void>
  redoEditOperation: () => Promise<void>
  createEditsSnapshot: (name: string) => Promise<void>
  restoreEditsSnapshot: (snapshotId: string) => Promise<void>

  localServer: LocalServerStatus | null
  toggleLocalServer: (port?: number) => Promise<void>

  jobs: JobRecord[]
  settings: (AppSettings & { resolvedOllamaModelsDir?: string }) | null
  systemInfo: SystemInfo | null
  backends: BackendCapabilities | null

  propertySelection: PropertySelection | null
  setPropertySelection: (sel: PropertySelection | null, autoOpen?: boolean) => void
  setSelectedTensor: (t: TensorInfo | null, autoOpen?: boolean) => void

  bottomOpen: boolean
  bottomTab: 'jobs' | 'logs' | 'audit'
  setBottomOpen: (v: boolean) => void
  setBottomTab: (t: 'jobs' | 'logs' | 'audit') => void

  toasts: ToastMessage[]
  notify: (kind: ToastMessage['kind'], text: string) => void

  refreshAll: () => Promise<void>
  refreshBackends: () => Promise<void>
  projectDialogOpen: boolean
  setProjectDialogOpen: (open: boolean) => void
  selectModel: (id: string | null) => Promise<void>
  ensureInspection: (id: string) => Promise<ModelInspection | null>
  upsertJob: (job: JobRecord) => void
  refreshProjectData: () => Promise<void>
  setTheme: (theme: 'dark' | 'light') => Promise<void>
}

/** Quita el prefijo técnico de Electron y traduce errores comunes. */
export function friendlyError(message: string): string {
  const msg = message.replace(/^Error invoking remote method '[^']+': (Error: )?/, '')
  if (/EADDRINUSE/.test(msg)) return 'Ese puerto ya está en uso. Elige otro en Ajustes > API.'
  if (/ECONNREFUSED.*11434|fetch failed/i.test(msg)) return 'No se pudo conectar con Ollama. Ábrelo y pulsa Reintentar.'
  return msg
}

export const useAppStore = create<AppState>((set, get) => ({
  workspace: 'model-hub',
  setWorkspace: (workspace) => set({ workspace }),

  projectDialogOpen: false,
  setProjectDialogOpen: (projectDialogOpen) => set({ projectDialogOpen }),

  sidebarCollapsed: false,
  setSidebarCollapsed: (sidebarCollapsed) => set({ sidebarCollapsed }),
  inspectorOpen: false,
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),
  commandPaletteOpen: false,
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),

  models: [],
  selectedModelId: null,
  comparisonModelId: null,
  setComparisonModelId: (comparisonModelId) => {
    set({ comparisonModelId })
    if (comparisonModelId) {
      void get().ensureInspection(comparisonModelId)
    }
  },
  inspections: {},
  tensorStats: {},
  selectedTensor: null,

  project: null,
  revisions: [],
  audit: [],

  editsDoc: EMPTY_EDITS,
  editsHistoryPast: [],
  editsHistoryFuture: [],
  activeSteerPrompt: '',

  setActiveSteerPrompt: async (prompt) => {
    set({ activeSteerPrompt: prompt })
    try {
      const localServer = await window.nf.localServerSetSteer(prompt)
      set({ localServer })
    } catch {
      // ignore if IPC unavailable during test
    }
  },

  addEditOperation: async (partial) => {
    const cur = get().editsDoc
    const op: EditOperation = {
      ...partial,
      id: `ed-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      createdAt: new Date().toISOString()
    }
    const nextDoc: EditsDocument = {
      ...cur,
      modelId: get().selectedModelId ?? cur.modelId,
      updatedAt: new Date().toISOString(),
      operations: [...cur.operations, op]
    }
    set((s) => ({
      editsDoc: nextDoc,
      editsHistoryPast: [...s.editsHistoryPast.slice(-24), cur.operations],
      editsHistoryFuture: []
    }))
    if (get().project) {
      await window.nf.projectSaveEdits(nextDoc)
    } else {
      get().notify('info', 'Edición solo en memoria: abre o crea un proyecto para guardarla.')
    }
  },

  toggleEditOperation: async (id) => {
    const cur = get().editsDoc
    const nextOps = cur.operations.map((o) => (o.id === id ? { ...o, enabled: !o.enabled } : o))
    const nextDoc: EditsDocument = { ...cur, updatedAt: new Date().toISOString(), operations: nextOps }
    set((s) => ({
      editsDoc: nextDoc,
      editsHistoryPast: [...s.editsHistoryPast.slice(-24), cur.operations],
      editsHistoryFuture: []
    }))
    if (get().project) await window.nf.projectSaveEdits(nextDoc)
  },

  removeEditOperation: async (id) => {
    const cur = get().editsDoc
    const nextOps = cur.operations.filter((o) => o.id !== id)
    const nextDoc: EditsDocument = { ...cur, updatedAt: new Date().toISOString(), operations: nextOps }
    set((s) => ({
      editsDoc: nextDoc,
      editsHistoryPast: [...s.editsHistoryPast.slice(-24), cur.operations],
      editsHistoryFuture: []
    }))
    if (get().project) await window.nf.projectSaveEdits(nextDoc)
  },

  undoEditOperation: async () => {
    const { editsHistoryPast, editsHistoryFuture, editsDoc, project } = get()
    if (editsHistoryPast.length === 0) return
    const prevOps = editsHistoryPast[editsHistoryPast.length - 1]
    const nextDoc: EditsDocument = { ...editsDoc, updatedAt: new Date().toISOString(), operations: prevOps }
    set({
      editsDoc: nextDoc,
      editsHistoryPast: editsHistoryPast.slice(0, -1),
      editsHistoryFuture: [editsDoc.operations, ...editsHistoryFuture]
    })
    if (project) await window.nf.projectSaveEdits(nextDoc)
  },

  redoEditOperation: async () => {
    const { editsHistoryPast, editsHistoryFuture, editsDoc, project } = get()
    if (editsHistoryFuture.length === 0) return
    const nextOps = editsHistoryFuture[0]
    const nextDoc: EditsDocument = { ...editsDoc, updatedAt: new Date().toISOString(), operations: nextOps }
    set({
      editsDoc: nextDoc,
      editsHistoryPast: [...editsHistoryPast, editsDoc.operations],
      editsHistoryFuture: editsHistoryFuture.slice(1)
    })
    if (project) await window.nf.projectSaveEdits(nextDoc)
  },

  createEditsSnapshot: async (name) => {
    const cur = get().editsDoc
    const snap = {
      id: `snap-${Date.now()}`,
      name: name.trim() || `Snapshot ${cur.snapshots.length + 1}`,
      createdAt: new Date().toISOString(),
      operations: cur.operations.map((o) => ({ ...o }))
    }
    const nextDoc: EditsDocument = {
      ...cur,
      updatedAt: new Date().toISOString(),
      snapshots: [snap, ...cur.snapshots]
    }
    set({ editsDoc: nextDoc })
    if (get().project) await window.nf.projectSaveEdits(nextDoc)
  },

  restoreEditsSnapshot: async (snapshotId) => {
    const cur = get().editsDoc
    const snap = cur.snapshots.find((s) => s.id === snapshotId)
    if (!snap) return
    const nextDoc: EditsDocument = {
      ...cur,
      updatedAt: new Date().toISOString(),
      operations: snap.operations.map((o) => ({ ...o }))
    }
    set((s) => ({
      editsDoc: nextDoc,
      editsHistoryPast: [...s.editsHistoryPast.slice(-24), cur.operations],
      editsHistoryFuture: []
    }))
    if (get().project) await window.nf.projectSaveEdits(nextDoc)
  },

  localServer: null,
  toggleLocalServer: async (port) => {
    const cur = get().localServer
    try {
      if (cur?.running) {
        const st = await window.nf.localServerStop()
        set({ localServer: st })
        get().notify('info', 'Servidor local OpenAI detenido')
      } else {
        const st = await window.nf.localServerStart(port)
        // El primer arranque genera el token en main: recargar ajustes para mostrarlo.
        set({ localServer: st, settings: await window.nf.getSettings() })
        get().notify('ok', `API local activa en http://${st.host}:${st.port}/v1`)
      }
    } catch (err) {
      get().notify('err', (err as Error).message)
      set({ localServer: await window.nf.localServerStatus() })
    }
  },

  jobs: [],
  settings: null,
  systemInfo: null,
  backends: null,

  propertySelection: null,
  setPropertySelection: (propertySelection, autoOpen = false) =>
    set((s) => ({
      propertySelection,
      inspectorOpen: autoOpen && propertySelection ? true : s.inspectorOpen
    })),
  setSelectedTensor: (selectedTensor, autoOpen = false) =>
    set((s) => ({
      selectedTensor,
      inspectorOpen: autoOpen && selectedTensor ? true : s.inspectorOpen
    })),

  // Closed by default for lower visual load! Slim status bar remains visible.
  bottomOpen: false,
  bottomTab: 'jobs',
  setBottomOpen: (bottomOpen) => set({ bottomOpen }),
  setBottomTab: (bottomTab) => set({ bottomTab, bottomOpen: true }),

  toasts: [],
  notify: (kind, rawText) => {
    const id = `${Date.now()}-${Math.random()}`
    const text = kind === 'err' ? friendlyError(rawText) : rawText
    set((s) => ({ toasts: [...s.toasts.slice(-3), { id, kind, text }] }))
    setTimeout(() => {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }))
    }, kind === 'err' ? 8000 : 4000)
  },

  refreshAll: async () => {
    const [models, settings, systemInfo, backends, jobs, project, localServer] = await Promise.all([
      window.nf.libraryList(),
      window.nf.getSettings(),
      window.nf.getSystemInfo(),
      window.nf.detectBackends(),
      window.nf.jobsList(),
      window.nf.projectCurrent(),
      window.nf.localServerStatus()
    ])
    document.documentElement.setAttribute('data-theme', settings.theme)
    set({ models, settings, systemInfo, backends, jobs, project, localServer })
    if (project) {
      await get().refreshProjectData()
    }
    const curSel = get().selectedModelId
    if (!curSel && models.length > 0) {
      await get().selectModel(models[0].id)
    }
  },

  refreshBackends: async () => {
    const [backends, systemInfo, localServer] = await Promise.all([
      window.nf.detectBackends(),
      window.nf.getSystemInfo(),
      window.nf.localServerStatus()
    ])
    set({ backends, systemInfo, localServer })
  },

  ensureInspection: async (id) => {
    const existing = get().inspections[id]
    if (existing) return existing
    const insp = await window.nf.libraryGetInspection(id)
    if (insp) {
      set((s) => ({ inspections: { ...s.inspections, [id]: insp } }))
    }
    return insp
  },

  selectModel: async (id) => {
    set({ selectedModelId: id, selectedTensor: null })
    if (!id) {
      set({ propertySelection: null })
      return
    }
    const model = get().models.find((m) => m.id === id)
    if (model) {
      set({
        propertySelection: {
          title: model.name,
          subtitle: `${model.format.toUpperCase()} · ${model.architecture || 'Arquitectura desconocida'}`,
          fields: [
            { label: 'Parámetros', value: model.paramCount.toLocaleString('es-ES') },
            { label: 'Cuantización', value: model.quantization || 'N/A' },
            { label: 'Contexto', value: model.contextLength?.toString() || 'N/A' },
            { label: 'Capas', value: model.blockCount?.toString() || 'N/A' },
            { label: 'Licencia', value: model.license || 'No declarada' },
            { label: 'Hash', value: model.hashStatus },
            { label: 'Ruta', value: model.primaryPath }
          ]
        }
      })
    }
    await get().ensureInspection(id)
  },

  upsertJob: (job) => {
    const prev = get().jobs.find((j) => j.id === job.id)
    if (prev?.status !== job.status) {
      if (job.status === 'committed') get().notify('ok', `Terminado: ${job.title}`)
      if (job.status === 'failed') get().notify('err', `${job.title}: ${job.error || 'falló (ver Logs)'}`)
    }
    set((s) => {
      const exists = s.jobs.some((j) => j.id === job.id)
      const jobs = exists ? s.jobs.map((j) => (j.id === job.id ? job : j)) : [job, ...s.jobs]
      return { jobs }
    })
    if (job.type === 'tensor.stats' && job.status === 'committed' && job.result) {
      const res = job.result as TensorStatsResult
      set((s) => ({ tensorStats: { ...s.tensorStats, [`${res.modelId}::${res.tensorName}`]: res } }))
    }
    if ((job.type === 'hash.verify' || job.type === 'quantize.gguf') && job.status === 'committed') {
      void window.nf.libraryList().then((models) => set({ models }))
    }
  },

  refreshProjectData: async () => {
    const [project, revisions, audit, editsDoc] = await Promise.all([
      window.nf.projectCurrent(),
      window.nf.projectRevisions(),
      window.nf.projectReadAudit(),
      window.nf.projectGetEdits()
    ])
    set({ project, revisions, audit, editsDoc })
  },

  setTheme: async (theme) => {
    const settings = await window.nf.saveSettings({ theme })
    document.documentElement.setAttribute('data-theme', theme)
    set({ settings })
  }
}))
