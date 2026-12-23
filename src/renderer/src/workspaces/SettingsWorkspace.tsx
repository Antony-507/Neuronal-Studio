import React, { useEffect, useRef, useState } from 'react'
import { Copy, Eye, EyeOff, Radio, RefreshCw, Save } from 'lucide-react'
import { formatBytes } from '../components/Common'
import { useAppStore } from '../store'

export function SettingsWorkspace(): React.ReactElement {
  const {
    settings,
    systemInfo,
    backends,
    localServer,
    toggleLocalServer,
    refreshAll,
    refreshBackends,
    notify
  } = useAppStore()

  const [tab, setTab] = useState<'general' | 'api' | 'capabilities'>('general')
  const [ollamaModelsDir, setOllamaModelsDir] = useState('')
  const [ollamaUrl, setOllamaUrl] = useState('')
  const [llamaCppDir, setLlamaCppDir] = useState('')
  const [pythonPath, setPythonPath] = useState('')
  const [externalObsidianVault, setExternalObsidianVault] = useState('')
  const [localServerPort, setLocalServerPort] = useState(1337)
  const [allowNetworkDownloads, setAllowNetworkDownloads] = useState(false)
  const [allowExternalCodeExec, setAllowExternalCodeExec] = useState(false)
  const [allowPublish, setAllowPublish] = useState(false)
  const [showToken, setShowToken] = useState(false)
  const token = settings?.localServerToken

  const dirty =
    !!settings &&
    (ollamaModelsDir !== settings.ollamaModelsDir ||
      ollamaUrl !== settings.ollamaUrl ||
      llamaCppDir !== settings.llamaCppDir ||
      pythonPath !== settings.pythonPath ||
      externalObsidianVault !== settings.externalObsidianVault ||
      localServerPort !== (settings.localServerPort ?? 1337) ||
      allowNetworkDownloads !== settings.permissions.allowNetworkDownloads ||
      allowExternalCodeExec !== settings.permissions.allowExternalCodeExec ||
      allowPublish !== settings.permissions.allowPublish)

  const portOk = (): boolean => {
    if (Number.isInteger(localServerPort) && localServerPort >= 1024 && localServerPort <= 65535) return true
    notify('err', 'El puerto debe estar entre 1024 y 65535')
    return false
  }

  const handleToggleServer = async (): Promise<void> => {
    try {
      if (!localServer?.running) {
        if (!portOk()) return
        await window.nf.saveSettings({ localServerPort })
      }
      await toggleLocalServer(localServerPort)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const copyToken = async (): Promise<void> => {
    if (!token) return
    await navigator.clipboard.writeText(token)
    notify('ok', 'Token copiado')
  }

  // Los ajustes también cambian al iniciar la API o el tema: no pisar lo que aún no se ha guardado.
  const synced = useRef(false)
  useEffect(() => {
    if (!settings || (synced.current && dirty)) return
    synced.current = true
    setOllamaModelsDir(settings.ollamaModelsDir)
    setOllamaUrl(settings.ollamaUrl)
    setLlamaCppDir(settings.llamaCppDir)
    setPythonPath(settings.pythonPath)
    setExternalObsidianVault(settings.externalObsidianVault)
    setLocalServerPort(settings.localServerPort ?? 1337)
    setAllowNetworkDownloads(settings.permissions.allowNetworkDownloads)
    setAllowExternalCodeExec(settings.permissions.allowExternalCodeExec)
    setAllowPublish(settings.permissions.allowPublish)
  }, [settings])

  const handleSave = async (): Promise<void> => {
    if (!portOk()) return
    try {
      const saved = await window.nf.saveSettings({
      ollamaModelsDir,
      ollamaUrl,
      llamaCppDir,
      pythonPath,
      externalObsidianVault,
      localServerPort,
      permissions: {
        allowNetworkDownloads,
        allowExternalCodeExec,
        allowPublish
      }
    })
      useAppStore.setState({ settings: { ...settings, ...saved } })
      await refreshAll()
      notify('ok', 'Ajustes y permisos guardados')
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  return (
    <>
      <div className="workspace-header">
        <div>
          <h1 className="workspace-title">Settings & Local API</h1>
          <p className="workspace-subtitle">
            Rutas de runtimes, permisos de seguridad, servidor local OpenAI (<code className="mono">127.0.0.1</code>) y hardware detectado.
          </p>
        </div>

        <div className="row">
          <div className="seg-tabs">
            <button
              className={`seg-tab ${tab === 'general' ? 'active' : ''}`} aria-pressed={tab === 'general'}
              onClick={() => setTab('general')}
            >
              General
            </button>
            <button
              className={`seg-tab ${tab === 'api' ? 'active' : ''}`} aria-pressed={tab === 'api'}
              onClick={() => setTab('api')}
            >
              API
            </button>
            <button
              className={`seg-tab ${tab === 'capabilities' ? 'active' : ''}`} aria-pressed={tab === 'capabilities'}
              onClick={() => setTab('capabilities')}
            >
              Hardware
            </button>
          </div>
          {dirty && <span className="muted" style={{ fontSize: 11.5 }}>cambios sin guardar</span>}
          <button className="btn btn-primary" onClick={() => void handleSave()}>
            <Save size={14} /> Guardar
          </button>
        </div>
      </div>

      {tab === 'general' && (
        <div className="card">
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <label className="field-label">
              URL servidor Ollama
              <input className="input" value={ollamaUrl} onChange={(e) => setOllamaUrl(e.target.value)} />
            </label>
            <label className="field-label">
              Carpeta modelos Ollama (vacío = {settings?.resolvedOllamaModelsDir})
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <input className="input" style={{ flex: 1 }} value={ollamaModelsDir} onChange={(e) => setOllamaModelsDir(e.target.value)} />
                <button className="btn btn-sm" onClick={async () => { const f = await window.nf.pickFolder(); if (f) setOllamaModelsDir(f) }}>Elegir</button>
              </div>
            </label>
            <label className="field-label">
              Carpeta binarios llama.cpp (llama-quantize)
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <input className="input" style={{ flex: 1 }} value={llamaCppDir} onChange={(e) => setLlamaCppDir(e.target.value)} />
                <button className="btn btn-sm" onClick={async () => { const f = await window.nf.pickFolder(); if (f) setLlamaCppDir(f) }}>Elegir</button>
              </div>
            </label>
            <label className="field-label">
              Ejecutable Python (vacío = python en PATH)
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <input className="input" style={{ flex: 1 }} value={pythonPath} onChange={(e) => setPythonPath(e.target.value)} />
                <button className="btn btn-sm" onClick={async () => { const f = await window.nf.pickFile(); if (f) setPythonPath(f) }}>Elegir</button>
              </div>
            </label>
            <label className="field-label">
              Bóveda externa Obsidian (sincronización manual)
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <input className="input" style={{ flex: 1 }} value={externalObsidianVault} onChange={(e) => setExternalObsidianVault(e.target.value)} />
                <button className="btn btn-sm" onClick={async () => { const f = await window.nf.pickFolder(); if (f) setExternalObsidianVault(f) }}>Elegir</button>
              </div>
            </label>
          </div>

          <div className="card-subtle">
            <div style={{ fontWeight: 600, marginBottom: 8, fontSize: 12.5 }}>
              Permisos explícitos (desactivados por defecto)
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div>
                <label className="row">
                  <input type="checkbox" checked={allowNetworkDownloads} onChange={(e) => setAllowNetworkDownloads(e.target.checked)} />
                  Permitir descargas de red
                </label>
                <div className="muted" style={{ fontSize: 11.5, marginLeft: 24 }}>Desbloquea: Descargar modelos de Ollama en Hub.</div>
              </div>
              <div>
                <label className="row">
                  <input type="checkbox" checked={allowExternalCodeExec} onChange={(e) => setAllowExternalCodeExec(e.target.checked)} />
                  Permitir procesos locales (Python / llama-quantize / mergekit)
                </label>
                <div className="muted" style={{ fontSize: 11.5, marginLeft: 24 }}>Desbloquea: Cuantizar, Fusionar, Entrenar, Hornear, Sondas, Unlearning.</div>
              </div>
              <div>
                <label className="row">
                  <input type="checkbox" checked={allowPublish} onChange={(e) => setAllowPublish(e.target.checked)} />
                  Permitir publicación remota
                </label>
                <div className="muted" style={{ fontSize: 11.5, marginLeft: 24 }}>Desbloquea: Push a registro Ollama.</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {tab === 'api' && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Endpoint Local Compatible con OpenAI & Telemetría llmfit</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                Escucha exclusivamente en <code className="mono">127.0.0.1</code> (loopback local). Inyecta automáticamente tu Steering efímero si está activo.
              </div>
            </div>
            <div className="row">
              <input aria-label="Puerto de la API local"
                className="input mono"
                type="number"
                style={{ width: 90 }}
                min={1024}
                max={65535}
                value={localServerPort}
                onChange={(e) => setLocalServerPort(Number(e.target.value))}
                disabled={Boolean(localServer?.running)}
              />
              <button
                className={`btn ${localServer?.running ? 'btn-danger' : 'btn-primary'}`}
                onClick={() => void handleToggleServer()}
              >
                <Radio size={14} /> {localServer?.running ? 'Detener' : 'Iniciar'}
              </button>
            </div>
          </div>

          <div className="grid-3" style={{ marginBottom: 12 }}>
            <div className="stat-tile">
              <div className="stat-tile-label">Estado</div>
              <div className="stat-tile-value" style={{ color: localServer?.running ? 'var(--green)' : 'var(--text-muted)' }}>
                {localServer?.running ? `ACTIVO :${localServer.port}` : 'DETENIDO'}
              </div>
            </div>
            <div className="stat-tile">
              <div className="stat-tile-label">Peticiones servidas</div>
              <div className="stat-tile-value">{localServer?.requestCount ?? 0}</div>
            </div>
            <div className="stat-tile">
              <div className="stat-tile-label">Steering inyectado</div>
              <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                {localServer?.activeSteerSystemPrompt ? 'Activo' : 'Ninguno'}
              </div>
            </div>
          </div>

          <div className="card-subtle" style={{ marginBottom: 12 }}>
            <div className="row" style={{ flexWrap: 'nowrap' }}>
              <span style={{ fontWeight: 600, fontSize: 12.5 }}>Token</span>
              <code className="mono" style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {token ? (showToken ? token : '•'.repeat(24)) : 'Se genera al iniciar la API'}
              </code>
              {token && (
                <>
                  <button className="btn btn-sm" onClick={() => setShowToken((v) => !v)}>
                    {showToken ? <EyeOff size={12} /> : <Eye size={12} />} {showToken ? 'Ocultar' : 'Mostrar'}
                  </button>
                  <button className="btn btn-sm" onClick={() => void copyToken()}>
                    <Copy size={12} /> Copiar
                  </button>
                </>
              )}
            </div>
            <div className="muted" style={{ fontSize: 11.5, marginTop: 6 }}>
              <code className="mono">/health</code> es público; el resto de rutas exigen <code className="mono">Authorization: Bearer &lt;token&gt;</code>.
            </div>
          </div>

          <div className="card-subtle">
            <div className="muted" style={{ fontSize: 11.5, marginBottom: 6 }}>
              Rutas disponibles (<code className="mono">GET /v1/models</code>, <code className="mono">POST /v1/chat/completions</code>, <code className="mono">GET /api/v1/system</code>):
            </div>
            <pre className="mono" style={{ margin: 0, fontSize: 11.5, overflowX: 'auto' }}>
{`curl http://127.0.0.1:${localServer?.port ?? localServerPort}/v1/chat/completions \\
  -H "Authorization: Bearer ${token && showToken ? token : "<token>"}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"gemma4:latest","messages":[{"role":"user","content":"Hola"}]}'`}
            </pre>
          </div>
        </div>
      )}

      {tab === 'capabilities' && (
        <>
          {systemInfo && (
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Hardware detectado</h3>
                <button className="btn btn-sm" onClick={() => void refreshBackends()}>
                  <RefreshCw size={12} /> Detectar
                </button>
              </div>
              <div className="grid-4">
                <div className="stat-tile">
                  <div className="stat-tile-label">CPU</div>
                  <div style={{ fontWeight: 600, fontSize: 12 }}>{systemInfo.cpuModel}</div>
                  <div className="muted" style={{ fontSize: 11 }}>{systemInfo.cpuCores} hilos</div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">GPU</div>
                  <div style={{ fontWeight: 600, fontSize: 12 }}>{systemInfo.gpuName}</div>
                  <div className="muted" style={{ fontSize: 11 }}>
                    {systemInfo.gpuVramMB ? `${systemInfo.gpuVramMB} MB VRAM` : 'VRAM compartida / no reportada'}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">RAM Libre / Total</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    {formatBytes(systemInfo.freeMemBytes)} / {formatBytes(systemInfo.totalMemBytes)}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="stat-tile-label">Disco Libre</div>
                  <div className="stat-tile-value" style={{ fontSize: 12.5 }}>
                    {systemInfo.diskFreeBytes ? formatBytes(systemInfo.diskFreeBytes) : 'N/A'}
                  </div>
                </div>
              </div>
            </div>
          )}

          {backends && (
            <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
              <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)' }} className="muted">
                Python: {backends.pythonVersion || 'No'} · Torch: {backends.torch || 'No'} · Transformers:{' '}
                {backends.transformers || 'No'} · PEFT: {backends.peft || 'No'} · TRL: {backends.trl || 'No'} ·
                bitsandbytes: {backends.bitsandbytes || 'No'} · mergekit: {backends.mergekitYamlPath ? 'Sí' : 'No'} ·
                llama-quantize: {backends.llamaQuantizePath ? 'Sí' : 'No'} ·
                TransformerLens: {backends.transformerLens || 'No'} · CUDA: {backends.cudaAvailable ? 'Sí' : 'No'} ·
                Ollama: {backends.ollamaServerVersion || 'Offline'}
              </div>
              <table className="table">
                <thead>
                  <tr>
                    <th>Capacidad</th>
                    <th>Estado</th>
                    <th>Detalle</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(backends.capabilities).map(([key, cap]) => (
                    <tr key={key}>
                      <td className="mono">{key}</td>
                      <td>
                        <span className={`pill ${cap.available ? 'pill-ok' : 'pill-warn'}`}>
                          {cap.available ? 'Activa' : 'Limitada'}
                        </span>
                      </td>
                      <td>{cap.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </>
  )
}
