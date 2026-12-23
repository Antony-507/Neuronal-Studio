import crypto from 'crypto'
import fs from 'fs/promises'
import path from 'path'
import type {
  AppPermissions,
  AuditEntry,
  EditsDocument,
  KnowledgeGraphData,
  ModelInspection,
  ModelRecord,
  NeuralIR,
  ProjectManifest,
  ProjectResourceItem,
  RevisionRecord,
  UnlearningEvalPoint
} from '../../shared/types'
import { ensureDir, fileExists, readJson, writeJsonAtomic, writeTextAtomic } from './atomic'

const PROJECT_SUBDIRS = [
  'revisions',
  path.join('models', 'refs'),
  'adapters',
  'datasets',
  'ir',
  'graph',
  'experiments',
  'brain',
  'patches',
  'evaluations',
  'exports',
  'logs',
  'licenses'
]

export class ProjectService {
  private currentProject: ProjectManifest | null = null

  getCurrent(): ProjectManifest | null {
    return this.currentProject
  }

  async createProject(
    parentDir: string,
    projectName: string,
    permissions: AppPermissions,
    appVersion: string
  ): Promise<ProjectManifest> {
    const safeName = projectName.replace(/[<>:"/\\|?*]+/g, '-').trim() || 'proyecto'
    const folderName = safeName.endsWith('.nforge') ? safeName : `${safeName}.nforge`
    const rootPath = path.join(parentDir, folderName)

    await ensureDir(rootPath)
    for (const sub of PROJECT_SUBDIRS) {
      await ensureDir(path.join(rootPath, sub))
    }

    const manifest: ProjectManifest = {
      schema_version: 'nforge.project/v1',
      id: crypto.randomUUID(),
      name: safeName.replace(/\.nforge$/, ''),
      rootPath,
      createdAt: new Date().toISOString(),
      modelIds: [],
      permissions
    }

    await writeJsonAtomic(path.join(rootPath, 'manifest.json'), manifest)
    await writeJsonAtomic(path.join(rootPath, 'graph', 'knowledge.json'), {
      nodes: [],
      edges: []
    } satisfies KnowledgeGraphData)

    this.currentProject = manifest
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'project.create',
      detail: `Proyecto creado: ${manifest.name} (app v${appVersion})`,
      projectId: manifest.id
    })

    return manifest
  }

  async openProject(rootPath: string): Promise<ProjectManifest> {
    const manifestPath = path.join(rootPath, 'manifest.json')
    if (!(await fileExists(manifestPath))) {
      throw new Error(`La carpeta seleccionada no contiene un manifest.json válido de proyecto .nforge`)
    }
    const manifest = await readJson<ProjectManifest | null>(manifestPath, null)
    if (!manifest || manifest.schema_version !== 'nforge.project/v1') {
      throw new Error('Formato de manifest.json no compatible')
    }
    manifest.rootPath = rootPath
    for (const sub of PROJECT_SUBDIRS) {
      await ensureDir(path.join(rootPath, sub))
    }
    this.currentProject = manifest
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'project.open',
      detail: `Proyecto abierto: ${manifest.name}`,
      projectId: manifest.id
    })
    return manifest
  }

  closeProject(): void {
    this.currentProject = null
  }

  async linkModelToProject(
    model: ModelRecord,
    inspection: ModelInspection | null,
    appVersion: string
  ): Promise<{ manifest: ProjectManifest; revision: RevisionRecord }> {
    const proj = this.requireProject()
    if (!proj.modelIds.includes(model.id)) {
      proj.modelIds.push(model.id)
    }

    await writeJsonAtomic(path.join(proj.rootPath, 'models', 'refs', `${model.id}.json`), model)

    const revId = `rev-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`
    const parent = proj.activeRevisionId ? [proj.activeRevisionId] : []
    const revision: RevisionRecord = {
      id: revId,
      parents: parent,
      operation: 'model.link',
      args: { modelId: model.id, name: model.name, format: model.format },
      sourceHashes: model.sha256 ? { [model.primaryPath]: model.sha256 } : {},
      appVersion,
      platform: `${process.platform}-${process.arch}`,
      status: 'committed',
      createdAt: new Date().toISOString(),
      summary: `Vinculado modelo base ${model.name} (${model.format.toUpperCase()})`
    }

    await writeJsonAtomic(path.join(proj.rootPath, 'revisions', `${revId}.json`), revision)

    if (inspection) {
      const ir = this.buildNeuralIR(model, inspection, revId, parent)
      await writeJsonAtomic(path.join(proj.rootPath, 'ir', `${revId}.json`), ir)
    }

    proj.activeRevisionId = revId
    await writeJsonAtomic(path.join(proj.rootPath, 'manifest.json'), proj)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'revision.create',
      detail: revision.summary,
      revisionId: revId,
      projectId: proj.id
    })

    return { manifest: proj, revision }
  }

  buildNeuralIR(
    model: ModelRecord,
    inspection: ModelInspection,
    revisionId: string,
    parents: string[]
  ): NeuralIR {
    const hasVision = inspection.tensors.some(
      (t) => t.name.includes('vision') || t.name.includes('mm_projector') || t.name.includes('visual')
    )
    const modalities = ['text']
    if (hasVision) modalities.push('vision')

    return {
      schema_version: 'neuralir/v1',
      model_id: model.id,
      revision_id: revisionId,
      architecture_id: inspection.architecture || 'unknown',
      modalities,
      tensor_catalog: inspection.tensors.map((t) => ({
        name: t.name,
        shape: t.dims,
        dtype: t.dtype,
        layout: 'row-major',
        shard: t.shardFile,
        quantization: model.quantization,
        source: model.primaryPath
      })),
      tokenizer: {
        vocab_size: inspection.vocabSize,
        chat_template: inspection.chatTemplate
      },
      runtime_config: {
        context_length: inspection.contextLength,
        block_count: inspection.blockCount,
        embedding_length: inspection.embeddingLength,
        head_count: inspection.headCount,
        head_count_kv: inspection.headCountKv,
        alignment: inspection.alignment
      },
      licenses: inspection.license ? [inspection.license] : [],
      lineage: {
        parents,
        source_paths: model.relatedPaths
      },
      capabilities: ['read', 'inspect', 'structural-defrag', 'export-metadata'],
      unsupported: inspection.issues.map((i) => `${i.code}: ${i.message}`)
    }
  }

  async createRevision(
    operation: string,
    summary: string,
    args: Record<string, unknown>,
    appVersion: string,
    options?: {
      status?: RevisionRecord['status']
      seed?: number
      results?: Record<string, unknown>
      sourceHashes?: Record<string, string>
    }
  ): Promise<RevisionRecord> {
    const proj = this.requireProject()
    const revId = `rev-${Date.now()}-${crypto.randomUUID().slice(0, 6)}`
    const parents = proj.activeRevisionId ? [proj.activeRevisionId] : []
    const revision: RevisionRecord = {
      id: revId,
      parents,
      operation,
      args,
      sourceHashes: options?.sourceHashes ?? {},
      appVersion,
      platform: `${process.platform}-${process.arch}`,
      seed: options?.seed,
      results: options?.results,
      status: options?.status ?? 'committed',
      createdAt: new Date().toISOString(),
      summary
    }
    await writeJsonAtomic(path.join(proj.rootPath, 'revisions', `${revId}.json`), revision)
    if (revision.status === 'committed') {
      proj.activeRevisionId = revId
      await writeJsonAtomic(path.join(proj.rootPath, 'manifest.json'), proj)
    }
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: `revision.${operation}`,
      detail: summary,
      revisionId: revId,
      projectId: proj.id
    })
    return revision
  }

  async listRevisions(): Promise<RevisionRecord[]> {
    const proj = this.currentProject
    if (!proj) return []
    const dir = path.join(proj.rootPath, 'revisions')
    try {
      const files = await fs.readdir(dir)
      const revs: RevisionRecord[] = []
      for (const f of files) {
        if (!f.endsWith('.json')) continue
        const r = await readJson<RevisionRecord | null>(path.join(dir, f), null)
        if (r) revs.push(r)
      }
      return revs.sort((a, b) => a.createdAt.localeCompare(b.createdAt))
    } catch {
      return []
    }
  }

  async restoreRevision(revisionId: string): Promise<ProjectManifest> {
    const proj = this.requireProject()
    const revFile = path.join(proj.rootPath, 'revisions', `${revisionId}.json`)
    if (!(await fileExists(revFile))) {
      throw new Error(`Revisión no encontrada: ${revisionId}`)
    }
    proj.activeRevisionId = revisionId
    await writeJsonAtomic(path.join(proj.rootPath, 'manifest.json'), proj)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'revision.restore',
      detail: `Puntero de revisión restaurado a ${revisionId} (los pesos originales permanecen intactos)`,
      revisionId,
      projectId: proj.id
    })
    return proj
  }

  async getNeuralIR(revisionId?: string): Promise<NeuralIR | null> {
    const proj = this.currentProject
    if (!proj) return null
    // Solo vincular un modelo escribe un IR; las revisiones posteriores heredan el de su antecesora.
    const seen = new Set<string>()
    let rev = revisionId || proj.activeRevisionId
    while (rev && !seen.has(rev)) {
      seen.add(rev)
      const ir = await readJson<NeuralIR | null>(path.join(proj.rootPath, 'ir', `${rev}.json`), null)
      if (ir) return ir
      const record = await readJson<RevisionRecord | null>(path.join(proj.rootPath, 'revisions', `${rev}.json`), null)
      rev = record?.parents[0]
    }
    return null
  }

  async getKnowledgeGraph(): Promise<KnowledgeGraphData> {
    const proj = this.currentProject
    if (!proj) return { nodes: [], edges: [] }
    return readJson<KnowledgeGraphData>(path.join(proj.rootPath, 'graph', 'knowledge.json'), {
      nodes: [],
      edges: []
    })
  }

  async saveKnowledgeGraph(data: KnowledgeGraphData): Promise<void> {
    const proj = this.requireProject()
    await writeJsonAtomic(path.join(proj.rootPath, 'graph', 'knowledge.json'), data)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'knowledge_map.save',
      detail: `Grafo semántico guardado (${data.nodes.length} nodos, ${data.edges.length} enlaces)`,
      projectId: proj.id
    })
  }

  async getEditsDocument(): Promise<EditsDocument> {
    const proj = this.currentProject
    const empty: EditsDocument = {
      schema: 'neuralforge.edits/v1',
      updatedAt: new Date().toISOString(),
      operations: [],
      snapshots: []
    }
    if (!proj) return empty
    return readJson<EditsDocument>(path.join(proj.rootPath, 'patches', 'edits.json'), empty)
  }

  async saveEditsDocument(doc: EditsDocument): Promise<EditsDocument> {
    const proj = this.requireProject()
    const next: EditsDocument = {
      ...doc,
      schema: 'neuralforge.edits/v1',
      updatedAt: new Date().toISOString()
    }
    await writeJsonAtomic(path.join(proj.rootPath, 'patches', 'edits.json'), next)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'edits.save',
      detail: `Pila edits.json actualizada (${next.operations.length} operaciones, ${next.snapshots.length} snapshots)`,
      projectId: proj.id
    })
    return next
  }

  async listUnlearningEvals(): Promise<UnlearningEvalPoint[]> {
    const proj = this.currentProject
    if (!proj) return []
    return readJson<UnlearningEvalPoint[]>(
      path.join(proj.rootPath, 'evaluations', 'unlearning_pareto.json'),
      []
    )
  }

  async saveUnlearningEval(point: UnlearningEvalPoint): Promise<UnlearningEvalPoint[]> {
    const proj = this.requireProject()
    const current = await this.listUnlearningEvals()
    const next = [...current.filter((p) => p.id !== point.id), point]
    await writeJsonAtomic(path.join(proj.rootPath, 'evaluations', 'unlearning_pareto.json'), next)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: 'unlearning.eval',
      detail: `Punto Pareto registrado: ${point.label} (forget=${point.forgetQuality.toFixed(2)}, retain=${point.retainUtility.toFixed(2)})`,
      projectId: proj.id
    })
    return next
  }

  async appendAudit(entry: AuditEntry): Promise<void> {
    const proj = this.currentProject
    if (!proj) return
    const logPath = path.join(proj.rootPath, 'logs', 'audit.jsonl')
    await ensureDir(path.dirname(logPath))
    await fs.appendFile(logPath, `${JSON.stringify(entry)}\n`, 'utf-8')
  }

  async readAudit(): Promise<AuditEntry[]> {
    const proj = this.currentProject
    if (!proj) return []
    const logPath = path.join(proj.rootPath, 'logs', 'audit.jsonl')
    try {
      const raw = await fs.readFile(logPath, 'utf-8')
      return raw
        .split('\n')
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l) as AuditEntry)
        .reverse()
    } catch {
      return []
    }
  }

  async writeProjectArtifact(
    subdir: 'exports' | 'experiments' | 'evaluations' | 'patches' | 'adapters' | 'licenses',
    filename: string,
    content: string
  ): Promise<string> {
    const proj = this.requireProject()
    const safeName = path.basename(filename)
    const dest = path.join(proj.rootPath, subdir, safeName)
    await writeTextAtomic(dest, content)
    await this.appendAudit({
      ts: new Date().toISOString(),
      action: `artifact.write.${subdir}`,
      detail: `Escrito artefacto ${subdir}/${safeName}`,
      projectId: proj.id
    })
    return dest
  }

  async listProjectResources(): Promise<ProjectResourceItem[]> {
    const proj = this.currentProject
    if (!proj) return []
    const categories: ProjectResourceItem['category'][] = [
      'exports',
      'brain',
      'adapters',
      'datasets',
      'evaluations',
      'patches'
    ]
    const out: ProjectResourceItem[] = []

    const walk = async (cat: ProjectResourceItem['category'], baseDir: string, curDir: string): Promise<void> => {
      try {
        const entries = await fs.readdir(curDir, { withFileTypes: true })
        for (const e of entries) {
          const full = path.join(curDir, e.name)
          if (e.isDirectory()) {
            await walk(cat, baseDir, full)
          } else if (e.isFile()) {
            const st = await fs.stat(full)
            out.push({
              category: cat,
              relativePath: path.relative(baseDir, full),
              fullPath: full,
              sizeBytes: st.size
            })
          }
        }
      } catch {
        // ignore missing dir
      }
    }

    for (const cat of categories) {
      const dir = path.join(proj.rootPath, cat)
      await walk(cat, dir, dir)
    }
    return out
  }

  async deleteProjectResources(fullPaths: string[]): Promise<{ deleted: string[]; errors: string[] }> {
    const proj = this.requireProject()
    const normalizedRoot = path.resolve(proj.rootPath)
    const deleted: string[] = []
    const errors: string[] = []

    for (const target of fullPaths) {
      const resolved = path.resolve(target)
      // Strict path containment check: only delete inside allowed project artifact folders
      const rel = path.relative(normalizedRoot, resolved)
      const firstSegment = rel.split(path.sep)[0]
      const allowedSegments = new Set(['exports', 'brain', 'adapters', 'datasets', 'evaluations', 'patches'])
      if (rel.startsWith('..') || path.isAbsolute(rel) || !allowedSegments.has(firstSegment)) {
        errors.push(`Ruta rechazada por seguridad fuera de artefactos del proyecto: ${target}`)
        continue
      }
      try {
        await fs.unlink(resolved)
        deleted.push(resolved)
      } catch (err) {
        errors.push(`Error eliminando ${target}: ${(err as Error).message}`)
      }
    }

    if (deleted.length > 0) {
      await this.appendAudit({
        ts: new Date().toISOString(),
        action: 'resources.delete',
        detail: `Eliminados ${deleted.length} recurso(s) locales del proyecto (pesos originales externos no modificados)`,
        projectId: proj.id
      })
    }

    return { deleted, errors }
  }

  private requireProject(): ProjectManifest {
    if (!this.currentProject) {
      throw new Error('No hay ningún proyecto .nforge abierto. Crea o abre uno primero.')
    }
    return this.currentProject
  }
}
