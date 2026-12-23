import { beforeEach, describe, expect, it } from 'vitest'
import type { EditsDocument, ModelRecord } from '../../shared/types'
import { useAppStore } from './store'

const doc = (...targets: string[]): EditsDocument => ({
  schema: 'neuralforge.edits/v1',
  updatedAt: '',
  operations: targets.map((t) => ({
    id: t, createdAt: '', enabled: true, kind: 'scale_tensor', target: t, summary: '', params: {}
  })),
  snapshots: []
})

let disk: Record<string, EditsDocument>
let current: string | null
let inspection: string
let models: ModelRecord[]
const targets = (d: EditsDocument): string[] => d.operations.map((o) => o.target)
const addEdit = (target: string): Promise<void> =>
  useAppStore.getState().addEditOperation({ enabled: true, kind: 'scale_tensor', target, summary: '', params: {} })

const initial = useAppStore.getState()

beforeEach(() => {
  useAppStore.setState(initial, true)
  disk = { A: doc(), B: doc('propia-de-B') }
  current = null
  inspection = 'v1'
  models = [{ id: 'm', name: 'm', importedAt: 't1', paramCount: 1, format: 'gguf' } as ModelRecord]
  const stub = {
    projectCurrent: async () => (current ? { name: current, rootPath: current } : null),
    projectRevisions: async () => [],
    projectReadAudit: async () => [],
    projectGetEdits: async () => (current ? disk[current] : doc()),
    projectSaveEdits: async (d: EditsDocument) => (current ? (disk[current] = d) : d),
    libraryGetInspection: async () => ({ modelName: inspection }),
    libraryList: async () => models,
    getSettings: async () => ({ theme: 'dark' }),
    getSystemInfo: async () => null,
    detectBackends: async () => null,
    jobsList: async () => [],
    localServerStatus: async () => null
  }
  Object.assign(globalThis, {
    window: { nf: stub },
    document: { documentElement: { setAttribute: () => undefined } }
  })
})

describe('historial de ediciones', () => {
  it('Deshacer no toca las ediciones de otro proyecto', async () => {
    current = 'A'
    await useAppStore.getState().refreshProjectData()
    await addEdit('capa-de-A')
    current = 'B'
    await useAppStore.getState().refreshAll() // una actualización general tampoco debe ocultar el cambio
    await useAppStore.getState().undoEditOperation()
    expect(targets(disk.B)).toEqual(['propia-de-B'])
    expect(targets(disk.A)).toEqual(['capa-de-A'])
  })

  it('conserva Deshacer al refrescar el mismo proyecto', async () => {
    current = 'A'
    await useAppStore.getState().refreshProjectData()
    await addEdit('capa-de-A')
    await useAppStore.getState().refreshProjectData()
    await useAppStore.getState().undoEditOperation()
    expect(targets(disk.A)).toEqual([])
  })

  it('guarda en un proyecto vacío las ediciones hechas en memoria', async () => {
    await addEdit('en-memoria')
    current = 'A'
    await useAppStore.getState().refreshProjectData()
    expect(targets(disk.A)).toEqual(['en-memoria'])
  })

  it('sin proyecto, refrescar no borra las ediciones en memoria', async () => {
    await addEdit('en-memoria')
    await useAppStore.getState().refreshProjectData()
    expect(targets(useAppStore.getState().editsDoc)).toEqual(['en-memoria'])
  })

  it('no mezcla ediciones en memoria con un proyecto que ya tiene las suyas', async () => {
    await addEdit('en-memoria')
    current = 'B'
    await useAppStore.getState().refreshProjectData()
    expect(targets(disk.B)).toEqual(['propia-de-B'])
  })
})

describe('caché de inspecciones', () => {
  it('se renueva al reimportar el modelo y se conserva si no cambió', async () => {
    const st = useAppStore.getState
    await st().refreshAll()
    useAppStore.setState({ tensorStats: { 'm::w': {} as never, 'otro::w': {} as never } })
    inspection = 'v2'
    await st().refreshAll()
    expect(st().inspections.m?.modelName).toBe('v1')
    models = [{ ...models[0], importedAt: 't2' }]
    await st().refreshAll()
    expect(st().inspections.m?.modelName).toBe('v2')
    expect(Object.keys(st().tensorStats)).toEqual(['otro::w'])
  })
})

describe('trabajos', () => {
  it('al terminar uno que crea revisión, el Historial se actualiza sin tocar las ediciones', async () => {
    current = 'A'
    await useAppStore.getState().refreshProjectData()
    await addEdit('en-curso')
    disk.A = doc()
    const nf = window.nf as unknown as Record<string, unknown>
    nf.projectRevisions = async () => [{ id: 'rev-1' }]
    useAppStore.getState().upsertJob({ id: 'j', type: 'train.python', title: 't', status: 'committed', logs: [] } as never)
    await new Promise((r) => setTimeout(r, 5))
    expect(useAppStore.getState().revisions).toHaveLength(1)
    expect(targets(useAppStore.getState().editsDoc)).toEqual(['en-curso'])
  })

  it('una respuesta atrasada no pisa a la más reciente', async () => {
    current = 'A'
    await useAppStore.getState().refreshProjectData()
    const nf = window.nf as unknown as Record<string, unknown>
    let call = 0
    nf.projectRevisions = () => {
      const n = ++call
      return new Promise((r) => setTimeout(() => r(Array(n).fill({ id: 'r' })), n === 1 ? 20 : 1))
    }
    for (const id of ['j1', 'j2']) {
      useAppStore.getState().upsertJob({ id, type: 'train.python', title: 't', status: 'committed', logs: [] } as never)
    }
    await new Promise((r) => setTimeout(r, 40))
    expect(useAppStore.getState().revisions).toHaveLength(2)
  })
})
