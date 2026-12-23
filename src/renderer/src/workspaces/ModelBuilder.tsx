import React, { useEffect, useMemo, useState } from 'react'
import { Code2, Download, Play } from 'lucide-react'
import type { MemoryEstimate } from '../../../shared/types'
import { CapabilityGate } from '../components/Common'
import { EstimateCard } from '../components/Visuals'
import { useAppStore } from '../store'

export function ModelBuilder(): React.ReactElement {
  const { project, systemInfo, backends, settings, setWorkspace, notify } = useAppStore()
  const [name, setName] = useState('mini-transformer-es')
  const [vocabSize, setVocabSize] = useState(32000)
  const [dModel, setDModel] = useState(768)
  const [nLayers, setNLayers] = useState(12)
  const [nHeads, setNHeads] = useState(12)
  const [nKvHeads, setNKvHeads] = useState(4)
  const [ffnHidden, setFfnHidden] = useState(2048)
  const [ctxLen, setCtxLen] = useState(4096)
  const [tieEmbeddings, setTieEmbeddings] = useState(true)
  const [estimate, setEstimate] = useState<MemoryEstimate | null>(null)
  const [initScript, setInitScript] = useState('')

  const validationErrors = useMemo(() => {
    const errs: string[] = []
    const pos = (v: number, n: string): void => {
      if (!Number.isInteger(v) || v <= 0) errs.push(`${n} debe ser un entero mayor que 0`)
    }
    pos(dModel, 'd_model')
    pos(nHeads, 'n_heads')
    pos(nKvHeads, 'n_kv_heads')
    pos(nLayers, 'n_layers')
    pos(ffnHidden, 'FFN hidden')
    pos(ctxLen, 'Contexto')
    if (errs.length === 0) {
      const hd = dModel / nHeads
      if (!Number.isInteger(hd) || hd % 2 !== 0)
        errs.push(`d_model / n_heads (${hd.toFixed(2)}) debe ser un entero par (RoPE)`)
      if (nHeads % nKvHeads !== 0) errs.push(`n_heads (${nHeads}) debe ser divisible por n_kv_heads (${nKvHeads})`)
      if (nKvHeads > nHeads) errs.push('n_kv_heads no puede superar n_heads')
    }
    if (vocabSize < 256) errs.push('vocab_size demasiado pequeño (<256)')
    return errs
  }, [dModel, nHeads, nKvHeads, vocabSize, nLayers, ffnHidden, ctxLen])

  const totalParams = useMemo(() => {
    const emb = vocabSize * dModel
    const lmHead = tieEmbeddings ? 0 : vocabSize * dModel
    const headDim = nHeads > 0 ? dModel / nHeads : 64
    const attnPerLayer = dModel * dModel + 2 * dModel * (nKvHeads * headDim) + dModel * dModel
    const ffnPerLayer = 3 * dModel * ffnHidden
    const normsPerLayer = 2 * dModel
    return Math.round(emb + lmHead + nLayers * (attnPerLayer + ffnPerLayer + normsPerLayer) + dModel)
  }, [vocabSize, dModel, nLayers, nHeads, nKvHeads, ffnHidden, tieEmbeddings])

  useEffect(() => {
    void window.nf
      .estimateResources({
        paramCount: totalParams,
        dtype: 'BF16',
        nLayers,
        nCtx: ctxLen,
        nHeads,
        nKvHeads,
        dModel,
        vramMB: systemInfo?.gpuVramMB,
        totalRamBytes: systemInfo?.totalMemBytes,
        freeRamBytes: systemInfo?.freeMemBytes
      })
      .then((res) => setEstimate(res))
      .catch(() => setEstimate(null))
  }, [totalParams, nLayers, ctxLen, nHeads, nKvHeads, dModel, systemInfo])

  const hfConfig = useMemo(
    () =>
      JSON.stringify(
        {
          architectures: ['LlamaForCausalLM'],
          model_type: 'llama',
          vocab_size: vocabSize,
          hidden_size: dModel,
          intermediate_size: ffnHidden,
          num_hidden_layers: nLayers,
          num_attention_heads: nHeads,
          num_key_value_heads: nKvHeads,
          max_position_embeddings: ctxLen,
          hidden_act: 'silu',
          rms_norm_eps: 1e-5,
          rope_theta: 10000,
          bos_token_id: 1,
          eos_token_id: 2,
          tie_word_embeddings: tieEmbeddings,
          torch_dtype: 'bfloat16'
        },
        null,
        2
      ),
    [vocabSize, dModel, ffnHidden, nLayers, nHeads, nKvHeads, ctxLen, tieEmbeddings]
  )

  const handleExportBuilder = async (): Promise<void> => {
    if (validationErrors.length > 0) {
      notify('err', 'Corrige las dimensiones inválidas antes de exportar')
      return
    }
    if (project) {
      const p = await window.nf.projectWriteArtifact({
        subdir: 'experiments',
        filename: `${name}_config.json`,
        content: hfConfig
      })
      notify('ok', `Arquitectura guardada en ${p}`)
    } else {
      const dest = await window.nf.saveTextDialog({
        title: 'Guardar config.json',
        defaultPath: `${name}_config.json`,
        content: hfConfig
      })
      if (dest) notify('ok', `Guardado en ${dest}`)
    }
  }

  const handlePrepareInitScript = async (): Promise<void> => {
    if (validationErrors.length > 0) {
      notify('err', 'Corrige las dimensiones inválidas antes de preparar el checkpoint')
      return
    }
    const outDir = project
      ? `${project.rootPath}/exports/${name}_init`
      : `./${name}_init`
    const script = await window.nf.buildInitModelScript({
      configJson: hfConfig,
      outputDir: outDir,
      smokeSteps: 8
    })
    setInitScript(script)
    notify('ok', 'Script de inicialización + smoke test forward/backward preparado')
  }

  const canRunInit = Boolean(
    backends?.torch && backends?.transformers && settings?.permissions.allowExternalCodeExec
  )

  const handleRunInit = async (): Promise<void> => {
    try {
      await window.nf.runTrainScript({
        scriptContent: initScript,
        title: `Inicializar + smoke test (${name})`,
        kind: 'init'
      })
      notify('info', 'Inicialización SafeTensors y smoke test en ejecución')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Model Builder</h1>
          <p className="workspace-subtitle">
            Exportar guarda un config.json estilo Llama, sin pesos. Inicializar prepara el script que crea pesos aleatorios, sin entrenar. Valida GQA y calcula parámetros ({(totalParams / 1e6).toFixed(2)}M).
          </p>
        </div>
        <div className="row">
          <button className="btn" disabled={validationErrors.length > 0} onClick={() => void handlePrepareInitScript()}>
            <Code2 size={14} /> Inicializar
          </button>
          <button className="btn btn-primary" disabled={validationErrors.length > 0} onClick={() => void handleExportBuilder()}>
            <Download size={14} /> Exportar
          </button>
        </div>
      </div>

      <div className="card">
        <div className="grid-4">
          <label className="field-label">Nombre<input className="input" value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label className="field-label">Vocab size<input className="input" type="number" value={vocabSize} onChange={(e) => setVocabSize(Number(e.target.value))} /></label>
          <label className="field-label">d_model<input className="input" type="number" value={dModel} onChange={(e) => setDModel(Number(e.target.value))} /></label>
          <label className="field-label">Capas (n_layers)<input className="input" type="number" value={nLayers} onChange={(e) => setNLayers(Number(e.target.value))} /></label>
          <label className="field-label">n_heads<input className="input" type="number" value={nHeads} onChange={(e) => setNHeads(Number(e.target.value))} /></label>
          <label className="field-label">n_kv_heads (GQA)<input className="input" type="number" value={nKvHeads} onChange={(e) => setNKvHeads(Number(e.target.value))} /></label>
          <label className="field-label">FFN hidden<input className="input" type="number" value={ffnHidden} onChange={(e) => setFfnHidden(Number(e.target.value))} /></label>
          <label className="field-label">Contexto<input className="input" type="number" value={ctxLen} onChange={(e) => setCtxLen(Number(e.target.value))} /></label>
        </div>

        <div className="row" style={{ marginTop: 12, justifyContent: 'space-between' }}>
          <label className="row" style={{ fontSize: 12 }}>
            <input type="checkbox" checked={tieEmbeddings} onChange={(e) => setTieEmbeddings(e.target.checked)} />
            Compartir embeddings entrada/salida (tie_word_embeddings)
          </label>
          <span className="muted" style={{ fontSize: 11.5 }}>
            Solo exporta la configuración; los pesos hay que crearlos y entrenarlos fuera.
          </span>
        </div>

        {validationErrors.length > 0 && (
          <div className="banner banner-err" style={{ marginTop: 10 }}>
            <div>{validationErrors.map((e, i) => <div key={i}>{e}</div>)}</div>
          </div>
        )}
      </div>

      {estimate && <EstimateCard estimate={estimate} />}

      {initScript && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Inicialización SafeTensors + Smoke Test de Sobreajuste</h3>
            <CapabilityGate
              available={canRunInit}
              reason="Requiere Python con torch + transformers y activar Procesos locales en Ajustes."
              actionLabel="Ajustes"
              onAction={() => setWorkspace('settings')}
            >
              <button className="btn btn-primary btn-sm" onClick={() => void handleRunInit()}>
                <Play size={13} /> Ejecutar
              </button>
            </CapabilityGate>
          </div>
          <textarea aria-label="Script de inicialización"
            className="textarea textarea-mono"
            rows={10}
            style={{ width: '100%' }}
            value={initScript}
            onChange={(e) => setInitScript(e.target.value)}
          />
        </div>
      )}

      <details className="disclosure">
        <summary>
          <span>Vista previa config.json (Hugging Face)</span>
          <span className="muted" style={{ fontSize: 11 }}>Ver JSON</span>
        </summary>
        <div className="disclosure-body">
          <pre className="mono" style={{ margin: 0, overflowX: 'auto' }}>{hfConfig}</pre>
        </div>
      </details>
    </>
  )
}
