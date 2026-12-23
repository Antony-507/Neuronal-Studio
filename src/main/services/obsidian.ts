import fs from 'fs/promises'
import path from 'path'
import type {
  KnowledgeGraphData,
  ModelInspection,
  ModelRecord,
  ObsidianSyncItem
} from '../../shared/types'
import { ensureDir, fileExists, readJson, writeJsonAtomic, writeTextAtomic } from './atomic'
import { sha256String } from './hash'

const BRAIN_FOLDERS = [
  '00-Overview',
  '01-Architecture',
  '02-Tensors',
  '03-Concepts',
  '04-Circuits',
  '05-Experiments',
  path.join('06-Edits', 'Proposed'),
  path.join('06-Edits', 'Applied'),
  '07-Datasets',
  '08-Evaluations',
  '09-Releases'
]

const MAX_NOTE_BYTES = 5 * 1024 * 1024 // 5 MB max Markdown note size

function formatYamlScalar(v: unknown): string {
  if (typeof v === 'number' || typeof v === 'boolean') return String(v)
  if (v === null || v === undefined) return '""'
  const s = String(v)
  if (/^[a-zA-Z0-9._/-]+$/.test(s)) return s
  return JSON.stringify(s)
}

export function buildFrontmatter(fields: Record<string, unknown>): string {
  const lines = ['---', 'schema: neuralforge.note/v1']
  for (const [k, v] of Object.entries(fields)) {
    if (Array.isArray(v)) {
      lines.push(`${k}: [${v.map((x) => JSON.stringify(x)).join(', ')}]`)
    } else {
      lines.push(`${k}: ${formatYamlScalar(v)}`)
    }
  }
  lines.push('---', '')
  return lines.join('\n')
}

export async function generateProjectBrainVault(
  projectRoot: string,
  model: ModelRecord,
  inspection: ModelInspection | null,
  revisionId: string,
  knowledgeGraph?: KnowledgeGraphData
): Promise<{ brainRoot: string; filesWritten: number }> {
  const brainRoot = path.join(projectRoot, 'brain', 'Brain')
  for (const f of BRAIN_FOLDERS) {
    await ensureDir(path.join(brainRoot, f))
  }

  const indexPath = path.join(projectRoot, 'brain', 'sync-index.json')
  const prevIndex = await readJson<Record<string, string>>(indexPath, {})
  const newIndex: Record<string, string> = { ...prevIndex }
  let filesWritten = 0

  const writeNote = async (relPath: string, content: string): Promise<void> => {
    const full = path.join(brainRoot, relPath)
    await ensureDir(path.dirname(full))
    await writeTextAtomic(full, content)
    newIndex[relPath] = sha256String(content)
    filesWritten++
  }

  const modelNote =
    buildFrontmatter({
      id: `model.${model.id}`,
      model_revision: revisionId,
      kind: 'observable',
      evidence: [model.primaryPath],
      operation: 'inspect',
      status: 'committed',
      target: 'metadata'
    }) +
    `# ${model.name}

> [!NOTE] Observación estructural
> Esta ficha describe metadatos observados en archivos reales. No constituye interpretación causal del conocimiento interno.

- **Formato:** ${model.format}
- **Arquitectura:** ${model.architecture || 'Desconocida'}
- **Parámetros:** ${model.paramCount.toLocaleString('es-ES')}
- **Cuantización:** ${model.quantization || 'N/A'}
- **Licencia:** ${model.license || 'No declarada'}
- **Revisión:** ${revisionId}

## Enlaces
- [[Layers|Arquitectura de capas]]
- [[Index|Catálogo de tensores]]
`
  await writeNote(path.join('00-Overview', 'Model.md'), modelNote)

  const archNote =
    buildFrontmatter({
      id: `arch.${model.id}`,
      model_revision: revisionId,
      kind: 'observable',
      evidence: [],
      operation: 'inspect_architecture',
      status: 'committed',
      target: 'graph'
    }) +
    `# Arquitectura: ${model.architecture || 'Desconocida'}

- **Capas (blocks):** ${inspection?.blockCount ?? 'N/A'}
- **Embedding dim:** ${inspection?.embeddingLength ?? 'N/A'}
- **Attention heads:** ${inspection?.headCount ?? 'N/A'} (KV: ${inspection?.headCountKv ?? 'N/A'})
- **Context length:** ${inspection?.contextLength ?? 'N/A'}
- **Vocabulario:** ${inspection?.vocabSize ?? 'N/A'}

[[Model|Volver al resumen]]
`
  await writeNote(path.join('01-Architecture', 'Layers.md'), archNote)

  const tensorRows = (inspection?.tensors ?? [])
    .slice(0, 200)
    .map((t) => `- \`${t.name}\` — [${t.dims.join('×')}] \`${t.dtype}\` (${t.byteSize} B)`)
    .join('\n')

  const tensorsNote =
    buildFrontmatter({
      id: `tensors.${model.id}`,
      model_revision: revisionId,
      kind: 'observable',
      evidence: [],
      operation: 'tensor_catalog',
      status: 'committed',
      target: 'tensors'
    }) +
    `# Catálogo de tensores (primeros 200 de ${inspection?.tensorCount ?? 0})

${tensorRows || '_Sin tensores inspeccionados._'}
`
  await writeNote(path.join('02-Tensors', 'Index.md'), tensorsNote)

  if (knowledgeGraph) {
    for (const node of knowledgeGraph.nodes) {
      const safeId = node.id.replace(/[^a-zA-Z0-9_-]/g, '_')
      const links = knowledgeGraph.edges
        .filter((e) => e.source === node.id)
        .map((e) => {
          const targetNode = knowledgeGraph.nodes.find((n) => n.id === e.target)
          const targetSlug = (targetNode?.id || e.target).replace(/[^a-zA-Z0-9_-]/g, '_')
          return `- ${e.relation}: [[${targetSlug}|${targetNode?.label || e.target}]]`
        })
        .join('\n')

      const note =
        buildFrontmatter({
          id: `concept.${safeId}`,
          model_revision: revisionId,
          kind: node.kind,
          evidence: node.linkedTensors,
          operation: 'hypothesis_mapping',
          status: 'draft',
          target: 'semantic_map'
        }) +
        `# ${node.label}

> [!WARNING] Hipótesis (${node.kind}) · Incertidumbre: ${node.uncertainty}
> Los enlaces \`[[concepto]]\` sirven para navegación, no como prueba causal.

## Evidencia registrada
${node.evidence || '_Sin evidencia adjunta aún._'}

## Tensores vinculados
${node.linkedTensors.map((t) => `- \`${t}\``).join('\n') || '_Ninguno_'}

## Relaciones
${links || '_Sin relaciones_'}
`
      await writeNote(path.join('03-Concepts', `${safeId}.md`), note)
    }
  }

  await writeJsonAtomic(indexPath, newIndex)
  return { brainRoot, filesWritten }
}

async function listMarkdownRelative(dir: string, base: string): Promise<string[]> {
  const out: string[] = []
  try {
    const entries = await fs.readdir(dir, { withFileTypes: true })
    for (const e of entries) {
      if (e.isSymbolicLink()) continue
      const full = path.join(dir, e.name)
      if (e.isDirectory()) {
        out.push(...(await listMarkdownRelative(full, base)))
      } else if (e.isFile() && e.name.endsWith('.md')) {
        const st = await fs.stat(full)
        if (st.size <= MAX_NOTE_BYTES) {
          out.push(path.relative(base, full))
        }
      }
    }
  } catch {
    // ignore
  }
  return out
}

export async function checkObsidianSync(
  projectRoot: string,
  externalVaultDir?: string
): Promise<ObsidianSyncItem[]> {
  const brainRoot = path.join(projectRoot, 'brain', 'Brain')
  const indexPath = path.join(projectRoot, 'brain', 'sync-index.json')
  const baseline = await readJson<Record<string, string>>(indexPath, {})
  const localFiles = await listMarkdownRelative(brainRoot, brainRoot)
  const extFiles = externalVaultDir ? await listMarkdownRelative(externalVaultDir, externalVaultDir) : []
  const allRel = new Set([...localFiles, ...extFiles])
  const items: ObsidianSyncItem[] = []

  for (const rel of [...allRel].sort()) {
    const localPath = path.join(brainRoot, rel)
    const extPath = externalVaultDir ? path.join(externalVaultDir, rel) : undefined
    const baseHash = baseline[rel]

    const localHash = (await fileExists(localPath))
      ? sha256String(await fs.readFile(localPath, 'utf-8'))
      : undefined
    const externalHash =
      extPath && (await fileExists(extPath))
        ? sha256String(await fs.readFile(extPath, 'utf-8'))
        : undefined

    let status: ObsidianSyncItem['status'] = 'in_sync'
    if (!localHash && externalHash) {
      status = 'new_in_vault'
    } else if (localHash && externalHash) {
      if (localHash === externalHash) {
        status = 'in_sync'
      } else if (baseHash && localHash !== baseHash && externalHash !== baseHash) {
        status = 'conflict'
      } else if (baseHash && externalHash !== baseHash) {
        status = 'modified_vault'
      } else {
        status = 'modified_local'
      }
    } else if (localHash && baseHash && localHash !== baseHash) {
      status = 'modified_local'
    }

    items.push({ relativePath: rel, status, localHash, externalHash })
  }

  return items
}

export async function syncObsidianNonConflicting(
  projectRoot: string,
  externalVaultDir: string
): Promise<{ copiedToVault: number; pulledFromVault: number; conflicts: string[] }> {
  const brainRoot = path.join(projectRoot, 'brain', 'Brain')
  const indexPath = path.join(projectRoot, 'brain', 'sync-index.json')
  const baseline = await readJson<Record<string, string>>(indexPath, {})
  const items = await checkObsidianSync(projectRoot, externalVaultDir)

  let copiedToVault = 0
  let pulledFromVault = 0
  const conflicts: string[] = []

  const resolvedBrain = path.resolve(brainRoot)
  const resolvedVault = path.resolve(externalVaultDir)

  for (const item of items) {
    const localPath = path.resolve(resolvedBrain, item.relativePath)
    const extPath = path.resolve(resolvedVault, item.relativePath)
    const relLocal = path.relative(resolvedBrain, localPath)
    const relExt = path.relative(resolvedVault, extPath)
    if (
      relLocal.startsWith('..') ||
      path.isAbsolute(relLocal) ||
      relExt.startsWith('..') ||
      path.isAbsolute(relExt)
    ) {
      continue
    }

    if (item.status === 'conflict') {
      conflicts.push(item.relativePath)
      continue
    }
    if (item.status === 'modified_local' || (!item.externalHash && item.localHash)) {
      const content = await fs.readFile(localPath, 'utf-8')
      await writeTextAtomic(extPath, content)
      baseline[item.relativePath] = sha256String(content)
      copiedToVault++
    } else if (item.status === 'modified_vault' || item.status === 'new_in_vault') {
      const content = await fs.readFile(extPath, 'utf-8')
      await writeTextAtomic(localPath, content)
      baseline[item.relativePath] = sha256String(content)
      pulledFromVault++
    }
  }

  await writeJsonAtomic(indexPath, baseline)
  return { copiedToVault, pulledFromVault, conflicts }
}
