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
  const { models, selectedModelId, inspections, activeSteerPrompt, project, setWorkspace, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null
  const inspection = selectedModelId ? inspections[selectedModelId] : undefined

  const [fromRef, setFromRef] = useState('')
  const [systemPrompt, setSystemPrompt] = useState(activeSteerPrompt)
  const [modelfileText, setModelfileText] = useState('')
  const [savedNote, setSavedNote] = useState('')

  useEffect(() => setSystemPrompt(activeSteerPrompt), [activeSteerPrompt])
  useEffect(() => setFromRef(model?.ollamaRef || model?.primaryPath || ''), [model?.id, model?.ollamaRef, model?.primaryPath])

  const handleGenerateModelfile = async (): Promise<void> => {
    if (!fromRef.trim()) {
      notify('err', 'Indica FROM: una ruta GGUF o una referencia Ollama')
      return
    }
    try {
      const txt = await window.nf.buildModelfile({
        from: fromRef.trim(),
        system: systemPrompt,
        template: inspection?.chatTemplate,
        license: model?.license
      })
      setModelfileText(txt)
      if (project) {
        const p = await window.nf.projectWriteArtifact({ subdir: 'exports', filename: 'Modelfile', content: txt })
        setSavedNote(`Guardado en ${p}`)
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
