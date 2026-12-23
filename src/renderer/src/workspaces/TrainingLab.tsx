import React, { useEffect, useMemo, useState } from 'react'
import { CheckCircle2, Circle, Code2, Copy, Database, Play } from 'lucide-react'
import { parseLoss } from '../../../shared/loss'
import type { DatasetReport } from '../../../shared/types'
import { CapabilityGate, Requirements } from '../components/Common'
import { useAppStore } from '../store'

interface TrainPreset {
  id: string
  label: string
  desc: string
  method: 'qlora' | 'lora' | 'sft'
  lr: number
  batchSize: number
  gradAccum: number
  loraR: number
  loraAlpha: number
  epochs: number
  maxSeqLength: number
  cpuOffload: boolean
}

const PRESETS: TrainPreset[] = [
  {
    id: 'qlora-low',
    label: 'QLoRA 4-bit (Bajo VRAM)',
    desc: 'NF4 + adaptadores r=16 para GPUs de 6–12 GB',
    method: 'qlora',
    lr: 0.0002,
    batchSize: 2,
    gradAccum: 8,
    loraR: 16,
    loraAlpha: 32,
    epochs: 3,
    maxSeqLength: 2048,
    cpuOffload: false
  },
  {
    id: 'axolotl-cpu',
    label: 'CPU-Staged FSDP QLoRA',
    desc: 'Carga escalonada en RAM estilo Axolotl para modelos grandes',
    method: 'qlora',
    lr: 0.00015,
    batchSize: 1,
    gradAccum: 16,
    loraR: 16,
    loraAlpha: 32,
    epochs: 3,
    maxSeqLength: 2048,
    cpuOffload: true
  },
  {
    id: 'lora-std',
    label: 'LoRA 16-bit Estándar',
    desc: 'Alta fidelidad BF16 con r=32',
    method: 'lora',
    lr: 0.0002,
    batchSize: 4,
    gradAccum: 4,
    loraR: 32,
    loraAlpha: 64,
    epochs: 3,
    maxSeqLength: 2048,
    cpuOffload: false
  },
  {
    id: 'sft-full',
    label: 'SFT Completo',
    desc: 'Actualiza todos los pesos (modelos pequeños o mucha VRAM)',
    method: 'sft',
    lr: 0.00002,
    batchSize: 2,
    gradAccum: 8,
    loraR: 16,
    loraAlpha: 32,
    epochs: 3,
    maxSeqLength: 2048,
    cpuOffload: false
  }
]

function formatChatTemplatePreview(row: Record<string, unknown>, arch?: string): { formatted: string; estTokens: number } {
  const instruction = String(row.instruction ?? row.prompt ?? row.question ?? row.text ?? JSON.stringify(row))
  const response = String(row.output ?? row.response ?? row.answer ?? '')
  const isGemma = (arch || '').toLowerCase().includes('gemma')

  const formatted = isGemma
    ? `<bos><start_of_turn>user\n${instruction}<end_of_turn>\n<start_of_turn>model\n${response}<end_of_turn>`
    : `<|im_start|>user\n${instruction}<|im_end|>\n<|im_start|>assistant\n${response}<|im_end|>`

  const estTokens = Math.max(1, Math.ceil(formatted.length / 3.8))
  return { formatted, estTokens }
}

const HF_MSG = 'Entrenar requiere el modelo en carpeta Hugging Face (safetensors + config.json); un GGUF no se puede entrenar.'

export function TrainingLab(): React.ReactElement {
  const { models, selectedModelId, backends, project, jobs, setWorkspace, notify, refreshProjectData } = useAppStore()
  const model = models.find((m) => m.id === selectedModelId) ?? null

  const [datasetPath, setDatasetPath] = useState('')
  const [license, setLicense] = useState('CC-BY-4.0')
  const [provenance, setProvenance] = useState('Propio / revisado localmente')
  const [seed, setSeed] = useState(42)
  const [datasetReport, setDatasetReport] = useState<DatasetReport | null>(null)

  const [activePreset, setActivePreset] = useState('qlora-low')
  const [method, setMethod] = useState<'sft' | 'lora' | 'qlora'>('qlora')
  const [lr, setLr] = useState(0.0002)
  const [batchSize, setBatchSize] = useState(2)
  const [gradAccum, setGradAccum] = useState(8)
  const [epochs, setEpochs] = useState(3)
  const [maxGradNorm, setMaxGradNorm] = useState(1.0)
  const [loraR, setLoraR] = useState(16)
  const [loraAlpha, setLoraAlpha] = useState(32)
  const [maxSeqLength, setMaxSeqLength] = useState(2048)
  const [cpuOffload, setCpuOffload] = useState(false)

  const [codeFormat, setCodeFormat] = useState<'trl' | 'axolotl'>('trl')
  const [scriptPreview, setScriptPreview] = useState('')
  const [scriptStale, setScriptStale] = useState(false)
  const [trainJobId, setTrainJobId] = useState<string | null>(null)
  const isHf = model?.source === 'hf-folder'

  // Cualquier cambio de parámetros invalida el script ya generado
  useEffect(() => {
    setScriptStale(true)
  }, [method, lr, batchSize, gradAccum, epochs, maxGradNorm, seed, loraR, loraAlpha, maxSeqLength, cpuOffload, model?.id, datasetPath, datasetReport])

  const applyPreset = (p: TrainPreset): void => {
    setActivePreset(p.id)
    setMethod(p.method)
    setLr(p.lr)
    setBatchSize(p.batchSize)
    setGradAccum(p.gradAccum)
    setLoraR(p.loraR)
    setLoraAlpha(p.loraAlpha)
    setEpochs(p.epochs)
    setMaxSeqLength(p.maxSeqLength)
    setCpuOffload(p.cpuOffload)
  }

  const handleImportDataset = async (): Promise<void> => {
    const file = await window.nf.pickFile({
      title: 'Seleccionar dataset (JSONL, CSV, Markdown)',
      filters: [{ name: 'Datasets', extensions: ['jsonl', 'csv', 'md', 'markdown'] }]
    })
    if (!file) return
    setDatasetPath(file)
    try {
      const report = await window.nf.datasetImportSplit({
        sourcePath: file,
        license,
        provenance,
        seed,
        trainRatio: 80,
        valRatio: 10,
        testRatio: 10
      })
      setDatasetReport(report)
      await refreshProjectData()
      notify('ok', `Dataset dividido (seed ${seed}): ${report.splits?.trainCount} train / ${report.splits?.valCount} val`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleBuildConfig = async (fmt: 'trl' | 'axolotl' = codeFormat): Promise<void> => {
    if (!model || !isHf) {
      notify('err', model ? HF_MSG : 'Elige un modelo en carpeta Hugging Face en Hub.')
      return
    }
    if (!Number.isInteger(maxSeqLength) || maxSeqLength < 1) {
      notify('err', 'La longitud de secuencia debe ser un número entero mayor que 0.')
      return
    }
    setCodeFormat(fmt)
    const common = {
      modelPath: model.primaryPath,
      datasetPath: datasetReport?.splits?.trainPath || datasetPath || 'train.jsonl',
      outputDir: project ? `${project.rootPath}/adapters/run_${Date.now()}` : './salida_lora',
      method,
      lr,
      batchSize,
      gradAccum,
      epochs,
      maxGradNorm,
      seed,
      loraR,
      loraAlpha,
      maxSeqLength,
      cpuOffload
    }
    const text =
      fmt === 'axolotl'
        ? await window.nf.buildAxolotlYaml(common)
        : await window.nf.buildTrlScript(common)
    setScriptPreview(text)
    setScriptStale(false)
    notify('ok', fmt === 'axolotl' ? 'Configuración Axolotl YAML generada' : 'Script TRL/PEFT generado')
  }

  const handleRunTrain = async (): Promise<void> => {
    try {
      const job = await window.nf.runTrainScript({
        scriptContent: scriptPreview,
        title: `Entrenamiento ${method.toUpperCase()} (${model?.name || 'modelo'})`,
        kind: method === 'qlora' ? 'train_qlora' : 'train'
      })
      setTrainJobId(job.id)
      notify('info', 'Job de entrenamiento lanzado en Python')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const lossPoints = useMemo(() => {
    // Si se cambió de pantalla se pierde el id local: usar el entrenamiento más reciente.
    const trainJob = jobs.find((j) => j.id === trainJobId) ?? jobs.find((j) => j.type === 'train.python')
    if (!trainJob) return []
    const pts: number[] = []
    for (const line of trainJob.logs) {
      const loss = parseLoss(line)
      if (loss !== undefined) pts.push(loss)
    }
    return pts
  }, [jobs, trainJobId])

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Training Lab</h1>
          <p className="workspace-subtitle">
            Presets rápidos estilo LLaMA-Factory/Axolotl, previsualización de plantilla de tokens y splits reproducibles.
          </p>
        </div>
        <button className="btn btn-primary" disabled={!project} onClick={() => void handleImportDataset()}>
          <Database size={14} /> {project ? 'Importar' : 'Sin proyecto'}
        </button>
      </div>

      <Requirements needs={['project', 'model', 'exec', 'trainPython']} />

      {model && !isHf && <div className="banner banner-err">{HF_MSG}</div>}

      <div className="card" style={{ padding: 12 }}>
        <div className="row" style={{ gap: 18, flexWrap: 'wrap' }}>
          {[
            ['1 Proyecto', Boolean(project)],
            ['2 Modelo (carpeta HF)', isHf],
            ['3 Dataset', Boolean(datasetReport)],
            ['4 Generar', Boolean(scriptPreview) && !scriptStale],
            ['5 Entrenar', Boolean(trainJobId) || jobs.some((j) => j.type === 'train.python')]
          ].map(([label, done]) => (
            <span key={label as string} className="row" style={{ gap: 5, fontSize: 12, color: done ? 'var(--text)' : 'var(--text-muted)' }}>
              {done ? <CheckCircle2 size={13} /> : <Circle size={13} />} {label as string}
            </span>
          ))}
        </div>
      </div>

      {datasetReport && (
        <div className="card">
          <div className="card-header">
            <div className="row">
              <h3 className="card-title">Dataset: {datasetReport.name}</h3>
              <span className="pill pill-ok">
                {datasetReport.splits?.trainCount} train · {datasetReport.splits?.valCount} val · {datasetReport.splits?.testCount} test
              </span>
              {datasetReport.duplicateRows > 0 && (
                <span className="pill pill-info">{datasetReport.duplicateRows} duplicados filtrados</span>
              )}
              {Boolean(datasetReport.invalidRows) && (
                <span className="pill pill-err">{datasetReport.invalidRows} líneas inválidas descartadas</span>
              )}
            </div>
          </div>

          {datasetReport.sensitiveFindings.length > 0 && (
            <div className="banner banner-err" style={{ marginBottom: 10 }}>
              PII / secretos detectados: {datasetReport.sensitiveFindings.map((s) => `${s.type} (${s.count})`).join(', ')}
            </div>
          )}

          {datasetReport.sampleRows && datasetReport.sampleRows.length > 0 && (
            <div className="card-subtle">
              <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>
                Vista previa de chat-template ({model?.architecture || 'ChatML'}) · Ilustrativo, el entrenamiento usa la plantilla real del tokenizer:
              </div>
              {(() => {
                const prev = formatChatTemplatePreview(datasetReport.sampleRows[0], model?.architecture)
                return (
                  <>
                    <pre className="mono" style={{ margin: 0, whiteSpace: 'pre-wrap', fontSize: 11.5 }}>
                      {prev.formatted}
                    </pre>
                    <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                      Longitud estimada muestra #1: ~{prev.estTokens} tokens
                    </div>
                  </>
                )
              })()}
            </div>
          )}
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Elige un preset de entrenamiento</h3>
          <div className="row">
            <div className="seg-tabs">
              <button
                className={`seg-tab ${codeFormat === 'trl' ? 'active' : ''}`} aria-pressed={codeFormat === 'trl'}
                onClick={() => void handleBuildConfig('trl')}
              >
                TRL
              </button>
              <button
                className={`seg-tab ${codeFormat === 'axolotl' ? 'active' : ''}`} aria-pressed={codeFormat === 'axolotl'}
                onClick={() => void handleBuildConfig('axolotl')}
              >
                Axolotl
              </button>
            </div>
            <button className="btn btn-primary btn-sm" disabled={!isHf} title={isHf ? undefined : HF_MSG} onClick={() => void handleBuildConfig(codeFormat)}>
              <Code2 size={13} /> Generar
            </button>
          </div>
        </div>

        <div className="grid-4">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => applyPreset(p)}
              className="stat-tile"
              style={{
                textAlign: 'left',
                cursor: 'pointer',
                borderColor: activePreset === p.id ? 'var(--accent)' : undefined,
                background: activePreset === p.id ? 'var(--accent-soft)' : undefined
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 12.5, color: 'var(--text)' }}>{p.label}</div>
              <div className="muted" style={{ fontSize: 11, marginTop: 3 }}>
                {p.desc}
              </div>
            </button>
          ))}
        </div>

        <details className="disclosure" style={{ marginTop: 12 }}>
          <summary>
            <span>Ajustes avanzados (LR={lr}, Batch={batchSize}×{gradAccum}, Epochs={epochs}, Tokens={maxSeqLength}, Seed={seed})</span>
            <span className="muted" style={{ fontSize: 11 }}>Editar</span>
          </summary>
          <div className="disclosure-body">
            <div className="grid-4">
              <label className="field-label">
                Learning rate
                <input className="input" type="number" step="0.00005" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
              </label>
              <label className="field-label">
                Micro batch
                <input className="input" type="number" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
              </label>
              <label className="field-label">
                Grad accumulation
                <input className="input" type="number" value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value))} />
              </label>
              <label className="field-label">
                Epochs
                <input className="input" type="number" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
              </label>
              <label className="field-label">
                LoRA r
                <input className="input" type="number" value={loraR} onChange={(e) => setLoraR(Number(e.target.value))} />
              </label>
              <label className="field-label">
                LoRA alpha
                <input className="input" type="number" value={loraAlpha} onChange={(e) => setLoraAlpha(Number(e.target.value))} />
              </label>
              <label className="field-label">
                Longitud de secuencia (tokens)
                <input className="input" type="number" min={1} step={256} value={maxSeqLength} onChange={(e) => setMaxSeqLength(Number(e.target.value))} />
              </label>
              <label className="field-label">
                Grad clipping
                <input className="input" type="number" step="0.1" value={maxGradNorm} onChange={(e) => setMaxGradNorm(Number(e.target.value))} />
              </label>
              <div className="field-label">
                Seed, licencia y procedencia del dataset
                <div className="row" style={{ flexWrap: 'nowrap' }}>
                  <input className="input" type="number" aria-label="Seed" style={{ width: 70 }} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
                  <input className="input" style={{ flex: 1 }} value={license} onChange={(e) => setLicense(e.target.value)} title="Licencia" />
                  <input className="input" style={{ flex: 1 }} value={provenance} onChange={(e) => setProvenance(e.target.value)} title="Procedencia" />
                </div>
              </div>
            </div>
          </div>
        </details>

        {scriptPreview && (
          <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
            {codeFormat === 'trl' && (
              <CapabilityGate
                available={Boolean(backends?.capabilities.trainPython.available)}
                reason={backends?.capabilities.trainPython.reason || 'Backend Python TRL no disponible'}
                actionLabel="Ajustes"
                onAction={() => setWorkspace('settings')}
              >
                <div>
                  <button
                    className="btn btn-primary btn-sm"
                    disabled={scriptStale || !isHf}
                    title={scriptStale ? 'Pulsa Generar de nuevo' : undefined}
                    onClick={() => void handleRunTrain()}
                  >
                    <Play size={13} /> Entrenar
                  </button>
                </div>
              </CapabilityGate>
            )}
            {codeFormat === 'axolotl' && (
              <div className="row">
                <button className="btn btn-sm" onClick={() => void navigator.clipboard.writeText(scriptPreview).then(() => notify('ok', 'Copiado'))}>
                  <Copy size={13} /> Copiar
                </button>
                <span className="muted" style={{ fontSize: 11.5 }}>Ejecuta en terminal: axolotl train config.yml</span>
              </div>
            )}
            {scriptStale && <div className="muted" style={{ fontSize: 11.5 }}>Los parámetros cambiaron: pulsa Generar de nuevo.</div>}
            <textarea aria-label="Script de entrenamiento"
              className="textarea textarea-mono"
              rows={10}
              value={scriptPreview}
              onChange={(e) => setScriptPreview(e.target.value)}
            />
          </div>
        )}

        {lossPoints.length > 0 && (
          <div style={{ marginTop: 12 }}>
            <h4 className="card-title">Curva de pérdida en streaming ({lossPoints.length} pasos)</h4>
            <svg viewBox="0 0 500 110" style={{ width: '100%', height: 110 }}>
              <text x={250} y={108} textAnchor="middle" fill="var(--text-muted)" fontSize="9">paso</text>
              <text x={8} y={50} textAnchor="middle" fill="var(--text-muted)" fontSize="9" transform="rotate(-90 8 50)">loss</text>
              <polyline
                fill="none"
                stroke="var(--accent)"
                strokeWidth="2"
                points={lossPoints
                  .map((v, i) => {
                    const maxL = Math.max(...lossPoints, 1)
                    const x = (i / Math.max(1, lossPoints.length - 1)) * 460 + 30
                    const y = 90 - (v / maxL) * 80
                    return `${x},${y}`
                  })
                  .join(' ')}
              />
            </svg>
          </div>
        )}
      </div>
    </>
  )
}
