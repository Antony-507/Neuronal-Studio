import React, { useEffect, useState } from 'react'
import { Check, Circle, FileCheck2, Rocket, UploadCloud } from 'lucide-react'
import { Requirements } from '../components/Common'
import { useAppStore } from '../store'

export function PublishCenter(): React.ReactElement {
  const { models, selectedModelId, backends, project, activeSteerPrompt, setWorkspace, notify } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null

  const [targetName, setTargetName] = useState('')
  const [fromBase, setFromBase] = useState('')
  useEffect(() => setFromBase(model?.ollamaRef || model?.primaryPath || ''), [model?.id, model?.ollamaRef, model?.primaryPath])
  const [purpose, setPurpose] = useState('')
  const [limits, setLimits] = useState(
    'No certifica eliminación absoluta tras unlearning; la cuantización introduce aproximación numérica.'
  )
  const [modelCard, setModelCard] = useState('')

  const checklist: Array<{ label: string; ok: boolean; fix: string; go: () => void }> = [
    { label: 'Modelo activo', ok: Boolean(model), fix: 'Elige un modelo en Hub', go: () => setWorkspace('model-hub') },
    { label: 'Licencia conocida', ok: Boolean(model?.license), fix: 'Indica la licencia en Hub', go: () => setWorkspace('model-hub') },
    { label: 'SHA-256 verificado', ok: model?.hashStatus === 'verified', fix: 'Verifica el hash en Hub', go: () => setWorkspace('model-hub') },
    { label: 'Model Card lista', ok: modelCard.trim().length > 0, fix: 'Pulsa Model Card', go: () => void handleGenerateCard() },
    { label: 'Revisión .nforge', ok: Boolean(project?.activeRevisionId), fix: 'Vincula el modelo al proyecto en Hub', go: () => setWorkspace('model-hub') }
  ]

  async function handleGenerateCard(): Promise<void> {
    try {
      let evalSummary = 'Sin evaluación registrada'
      if (project) {
        const evals = await window.nf.projectListUnlearningEvals()
        if (evals.length > 0) {
          const e = evals[evals.length - 1]
          evalSummary = `Última evaluación (${e.label}, ${e.model}): olvido ${(e.forgetQuality * 100).toFixed(0)}%, utilidad retenida ${(e.retainUtility * 100).toFixed(0)}%`
        }
      }
      const card = await window.nf.buildModelCard({
        name: targetName || model?.name || 'modelo-neuralforge',
        baseModel: fromBase || 'desconocido',
        architecture: model?.architecture || 'desconocida',
        license: model?.license || 'unknown',
        purpose,
        changesSummary: project?.activeRevisionId ? `Revisión activa: ${project.activeRevisionId}` : 'Inspección local',
        limits,
        evalSummary,
        format: model?.format || 'gguf'
      })
      setModelCard(card)
      if (project) {
        await window.nf.projectWriteArtifact({ subdir: 'exports', filename: 'README_MODEL_CARD.md', content: card })
      }
      notify('ok', project ? 'Model Card generada y guardada en exports/' : 'Model Card generada (sin proyecto: no se guarda)')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleOllamaLocalCreate = async (): Promise<void> => {
    const from = fromBase.trim()
    if (!targetName.trim() || !from) {
      notify('err', 'Indica el nombre destino en Ollama y el modelo origen')
      return
    }
    if (/\\/.test(from) || /^([a-zA-Z]:|\/|\.)/.test(from) || /\.gguf$/i.test(from)) {
      notify('err', 'Ollama crea a partir de un modelo ya en Ollama, no de una ruta. Para un GGUF usa Export > Modelfile y luego `ollama create`.')
      return
    }
    try {
      await window.nf.ollamaCreateModel({
        model: targetName.trim(),
        from,
        system: activeSteerPrompt || undefined,
        license: model?.license
      })
      notify('info', 'Creación local en Ollama en cola')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleOllamaPush = async (): Promise<void> => {
    if (!/^[^/\s:]+\/[^/\s:]+(:[^\s:]+)?$/.test(targetName.trim())) {
      notify('err', 'El nombre debe tener la forma usuario/modelo o usuario/modelo:tag')
      return
    }
    try {
      await window.nf.ollamaPushModel(targetName.trim())
      notify('info', 'Subida al registro Ollama en cola')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Publish Center</h1>
          <p className="workspace-subtitle">
            Revisión de procedencia, Model Card y publicación controlada con doble confirmación.
          </p>
        </div>
        <div className="row">
          {checklist.map((c) => (
            c.ok ? (
              <span key={c.label} className="pill pill-ok">
                <Check size={11} strokeWidth={2} />
                <span>{c.label}</span>
              </span>
            ) : (
              <button key={c.label} className="pill" style={{ cursor: 'pointer' }} title={c.fix} onClick={c.go}>
                <Circle size={10} strokeWidth={1.8} />
                <span>{c.label}</span>
              </button>
            )
          ))}
        </div>
      </div>

      <div className="card">
        <div className="grid-2" style={{ marginBottom: 10 }}>
          <label className="field-label">
            Nombre destino (ej. usuario/gemma4-custom:v1)
            <input
              className="input"
              value={targetName}
              onChange={(e) => setTargetName(e.target.value)}
              placeholder="mi-modelo:v1"
            />
          </label>
          <label className="field-label">
            Origen (modelo Ollama o ruta GGUF)
            <input
              className="input"
              value={fromBase}
              onChange={(e) => setFromBase(e.target.value)}
            />
          </label>
        </div>

        <div className="grid-2" style={{ marginBottom: 12 }}>
          <label className="field-label">
            Propósito del modelo
            <input
              className="input"
              value={purpose}
              onChange={(e) => setPurpose(e.target.value)}
              placeholder="Asistente técnico local auditado..."
            />
          </label>
          <label className="field-label">
            Límites declarados
            <input className="input" value={limits} onChange={(e) => setLimits(e.target.value)} />
          </label>
        </div>

        <div className="row">
          <button className="btn btn-primary" onClick={() => void handleGenerateCard()}>
            <FileCheck2 size={14} /> Model Card
          </button>
          <button
            className="btn"
            disabled={!backends?.capabilities.ollamaCreate.available}
            onClick={() => void handleOllamaLocalCreate()}
          >
            <Rocket size={14} /> Ollama local
          </button>
          <button
            className="btn"
            title="Sube al registro de Ollama (requiere cuenta)"
            disabled={!backends?.capabilities.ollamaPush.available}
            onClick={() => void handleOllamaPush()}
          >
            <UploadCloud size={14} /> Subir
          </button>
        </div>

        <div style={{ marginTop: 12 }}>
          <Requirements needs={['ollama', 'ollamaCreate', 'publish', 'ollamaPush']} />
        </div>
      </div>

      {modelCard && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">README / Model Card</h3>
          </div>
          <textarea aria-label="Model Card"
            className="textarea textarea-mono"
            rows={11}
            style={{ width: '100%' }}
            value={modelCard}
            onChange={(e) => setModelCard(e.target.value)}
          />
        </div>
      )}
    </>
  )
}
