import React, { useEffect, useState } from 'react'
import { Download, FileText, ShieldCheck } from 'lucide-react'
import { Requirements } from '../components/Common'
import type { WorkspaceId } from '../../../shared/types'
import { useAppStore } from '../store'

const ACTIVE_PROFILES: Array<{ id: string; label: string; status: string; go?: WorkspaceId }> = [
  { id: 'gguf', label: 'GGUF (llama.cpp / Ollama / LM Studio)', status: 'Copia verificada o cuantización', go: 'optimization-lab' },
  { id: 'safetensors', label: 'SafeTensors + Config (Hugging Face / PyTorch)', status: 'Copia verificada o horneado edits.json', go: 'neural-editor' },
  { id: 'modelfile', label: 'Ollama Modelfile reproducible', status: 'Generador integrado' },
  { id: 'nforge', label: 'Manifiesto NeuralIR (.json)', status: 'Disponible en proyectos .nforge' },
  { id: 'peft', label: 'Receta PEFT / Axolotl / TRL', status: 'Disponible', go: 'training-lab' }
]

const PLANNED_PROFILES = [
  'ONNX (+ external data) · Etapa 2',
  'Torch Export (.pt2) · Plugin',
  'TensorRT (.engine) · Dependiente de GPU',
  'Core ML / MLX · Plugin Apple Silicon',
  'TFLite / ExecuTorch / OpenVINO · Plugins edge'
]

export function ExportCenter(): React.ReactElement {
  const { models, selectedModelId, activeSteerPrompt, project, setWorkspace, refreshProjectData, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null

  const [fromRef, setFromRef] = useState('')
  const [systemPrompt, setSystemPrompt] = useState(activeSteerPrompt)
  const [temperature, setTemperature] = useState('')
  const [topP, setTopP] = useState('')
  const [numCtx, setNumCtx] = useState('')
  const [template, setTemplate] = useState('')
  const [modelfileText, setModelfileText] = useState('')
  const [savedNote, setSavedNote] = useState('')

  useEffect(() => setSystemPrompt(activeSteerPrompt), [activeSteerPrompt])
  useEffect(() => setFromRef(model?.ollamaRef || model?.primaryPath || ''), [model?.id, model?.ollamaRef, model?.primaryPath])

  /** Un campo vacío no se escribe: Ollama usa el valor del modelo. */
  const optional = (v: string): number | undefined => (v.trim() ? Number(v) : undefined)

  const recordExport = async (operation: string, summary: string, path: string): Promise<void> => {
    await window.nf.projectCreateRevision({ operation, summary, data: { path } })
    await refreshProjectData()
  }

  const handleGenerateModelfile = async (): Promise<void> => {
    if (!fromRef.trim()) {
      notify('err', 'Indica FROM: una ruta GGUF o una referencia Ollama')
      return
    }
    try {
      const txt = await window.nf.buildModelfile({
        from: fromRef.trim(),
        system: systemPrompt,
        template,
        temperature: optional(temperature),
        topP: optional(topP),
        numCtx: optional(numCtx),
        license: model?.license
      })
      setModelfileText(txt)
      if (project) {
        const p = await window.nf.projectWriteArtifact({ subdir: 'exports', filename: 'Modelfile', content: txt })
        setSavedNote(`Guardado en ${p}`)
        await recordExport('export.modelfile', `Modelfile de ${fromRef.trim()}`, p)
        notify('ok', 'Modelfile generado y guardado')
      } else {
        const p = await window.nf.saveTextDialog({ title: 'Guardar Modelfile', defaultPath: 'Modelfile', content: txt })
        setSavedNote(p ? `Guardado en ${p}` : 'No guardado: abre un proyecto o usa Guardar como')
        notify(p ? 'ok' : 'info', p ? 'Modelfile guardado' : 'Modelfile generado (sin guardar)')
      }
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleExportNeuralIr = async (): Promise<void> => {
    if (!project) {
      notify('err', 'Abre un proyecto .nforge para exportar su NeuralIR')
      return
    }
    try {
      const ir = await window.nf.projectGetIR()
      if (!ir) {
        notify('err', 'Vincula primero un modelo al proyecto en Model Hub')
        return
      }
      const p = await window.nf.projectWriteArtifact({
        subdir: 'exports',
        filename: `neuralir_${ir.revision_id}.json`,
        content: JSON.stringify(ir, null, 2)
      })
      await recordExport('export.neuralir', 'NeuralIR exportado', p)
      notify('ok', `NeuralIR exportado a ${p}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleVerifiedCopy = async (): Promise<void> => {
    if (!model) {
      notify('err', 'Selecciona un modelo primero')
      return
    }
    const dest = await window.nf.saveFile({
      title: 'Exportar copia verificada (round-trip SHA-256)',
      defaultPath: `${model.name}-export.${model.format === 'safetensors' ? 'safetensors' : 'gguf'}`
    })
    if (!dest) return
    try {
      await window.nf.exportVerifiedCopy({ modelId: model.id, destPath: dest })
      notify('info', 'Exportación con verificación SHA-256 en cola')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Export Center</h1>
          <p className="workspace-subtitle">
            Empaquetado verificado SHA-256, manifiestos NeuralIR y generación de Modelfile listo para Ollama.
          </p>
        </div>
        <div className="row">
          <button className="btn" title="Exporta el grafo intermedio (.json)" onClick={() => void handleExportNeuralIr()}>
            <Download size={14} /> NeuralIR
          </button>
          <button
            className="btn btn-primary"
            disabled={model?.source === 'hf-folder'}
            title={model?.source === 'hf-folder' ? 'No disponible para carpetas HF' : 'Copia el archivo y verifica su SHA-256'}
            onClick={() => void handleVerifiedCopy()}
          >
            <ShieldCheck size={14} /> Copia SHA
          </button>
        </div>
      </div>

      <Requirements needs={['project', 'model']} />

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Generador de Ollama Modelfile</h3>
          <button className="btn btn-primary btn-sm" onClick={() => void handleGenerateModelfile()}>
            <FileText size={13} /> Modelfile
          </button>
        </div>
        <div className="grid-2" style={{ marginBottom: 8 }}>
          <label className="field-label">
            FROM (ruta GGUF o referencia Ollama)
            <input
              className="input"
              value={fromRef}
              onChange={(e) => setFromRef(e.target.value)}
            />
          </label>
          <label className="field-label">
            SYSTEM (incluye tu Steer activo si lo deseas)
            <input
              className="input"
              placeholder="Directriz SYSTEM opcional..."
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </label>
        </div>
        <div className="grid-3" style={{ marginBottom: 8 }}>
          <label className="field-label">
            Temperatura
            <input className="input" type="number" min={0} step={0.1} placeholder="La del modelo" value={temperature} onChange={(e) => setTemperature(e.target.value)} />
          </label>
          <label className="field-label">
            Top P
            <input className="input" type="number" min={0} max={1} step={0.05} placeholder="El del modelo" value={topP} onChange={(e) => setTopP(e.target.value)} />
          </label>
          <label className="field-label">
            Contexto (num_ctx)
            <input className="input" type="number" min={1} step={1024} placeholder="El del modelo" value={numCtx} onChange={(e) => setNumCtx(e.target.value)} />
          </label>
        </div>
        <details className="disclosure" style={{ marginBottom: 8 }}>
          <summary>
            <span>Plantilla de Ollama (opcional)</span>
            <span className="muted" style={{ fontSize: 11 }}>{template.trim() ? 'Personalizada' : 'La del modelo'}</span>
          </summary>
          <div className="disclosure-body">
            <textarea
              className="textarea textarea-mono"
              rows={4}
              style={{ width: '100%' }}
              aria-label="Plantilla de Ollama"
              placeholder="{{ if .System }}{{ .System }}{{ end }}{{ .Prompt }}"
              value={template}
              onChange={(e) => setTemplate(e.target.value)}
            />
            <div className="muted" style={{ fontSize: 11.5, marginTop: 4 }}>
              Usa el formato de Ollama, no el de Hugging Face. Vacía, Ollama usa la plantilla del modelo.
            </div>
          </div>
        </details>
        {savedNote && <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>{savedNote}</div>}
        {modelfileText && (
          <div className="muted" style={{ fontSize: 11.5, marginBottom: 4 }}>
            Vista previa; el archivo guardado es el generado.
          </div>
        )}
        {modelfileText && (
          <textarea
            className="textarea textarea-mono"
            rows={8}
            style={{ width: '100%' }}
            aria-label="Modelfile generado"
            value={modelfileText}
            onChange={(e) => setModelfileText(e.target.value)}
          />
        )}
      </div>

      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <table className="table">
          <thead>
            <tr>
              <th>Guía: dónde se produce cada formato</th>
              <th>Capacidad</th>
            </tr>
          </thead>
          <tbody>
            {ACTIVE_PROFILES.map((p) => (
              <tr key={p.id}>
                <td>
                  {p.go ? (
                    <button className="btn btn-sm" onClick={() => setWorkspace(p.go as WorkspaceId)}>
                      {p.label}
                    </button>
                  ) : (
                    <strong>{p.label}</strong>
                  )}
                </td>
                <td><span className="pill pill-ok">{p.status}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <details className="disclosure">
        <summary>
          <span>Perfiles planificados para Etapa 2 / Plugins ({PLANNED_PROFILES.length})</span>
          <span className="muted" style={{ fontSize: 11 }}>Ver matriz</span>
        </summary>
        <div className="disclosure-body">
          <div className="row">
            {PLANNED_PROFILES.map((p) => (
              <span key={p} className="pill">{p}</span>
            ))}
          </div>
        </div>
      </details>
    </>
  )
}
