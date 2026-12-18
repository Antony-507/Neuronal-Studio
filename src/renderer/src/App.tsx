import React, { useEffect, useMemo, useState } from 'react'
import {
  Boxes,
  Brain,
  ChevronDown,
  ChevronRight,
  Download,
  Eraser,
  FlaskConical,
  FolderOpen,
  FolderPlus,
  GitBranch,
  GitMerge,
  HelpCircle,
  Microscope,
  Moon,
  Network,
  Package,
  PanelLeft,
  PanelRight,
  Puzzle,
  Radio,
  Rocket,
  Search,
  Settings,
  Sliders,
  Sun,
  TrendingUp,
  X,
  Zap
} from 'lucide-react'
import type { WorkspaceId } from '../../shared/types'
import { JobPanel } from './components/JobPanel'
import { PropertiesPanel } from './components/PropertiesPanel'
import { useAppStore } from './store'
import { ArchitectureStudio } from './workspaces/ArchitectureStudio'
import { DefragmentLab } from './workspaces/DefragmentLab'
import { ExportCenter } from './workspaces/ExportCenter'
import { FusionLab } from './workspaces/FusionLab'
import { KnowledgeMap } from './workspaces/KnowledgeMap'
import { ModelBuilder } from './workspaces/ModelBuilder'
import { ModelHub } from './workspaces/ModelHub'
import { NeuralEditor } from './workspaces/NeuralEditor'
import { NeuralExplorer } from './workspaces/NeuralExplorer'
import { OptimizationLab } from './workspaces/OptimizationLab'
import { PublishCenter } from './workspaces/PublishCenter'
import { SettingsWorkspace } from './workspaces/SettingsWorkspace'
import { TestArena } from './workspaces/TestArena'
import { TrainingLab } from './workspaces/TrainingLab'
import { UnlearningLab } from './workspaces/UnlearningLab'
import { VersionControl } from './workspaces/VersionControl'

interface NavItem {
  id: WorkspaceId
  label: string
  /** Qué hace la herramienta, en una línea (tooltip y paleta). */
  hint: string
  keywords: string
  icon: React.ComponentType<{ size?: number }>
  section: 'Inspeccionar' | 'Intervenir' | 'Entregar' | 'Sistema'
  badge?: string
}

const NAV_ITEMS: NavItem[] = [
  { id: 'model-hub', label: 'Modelos', hint: 'Importa y revisa modelos GGUF, SafeTensors u Ollama', keywords: 'inicio biblioteca gguf safetensors ollama llmfit hub model', icon: Package, section: 'Inspeccionar' },
  { id: 'architecture-studio', label: 'Arquitectura', hint: 'Grafo de capas, comparación y análisis de ablación', keywords: 'grafo capas diff ablacion neurondump netron architecture', icon: Network, section: 'Inspeccionar' },
  { id: 'neural-explorer', label: 'Tensores', hint: 'Lista de tensores con estadísticas de pesos', keywords: 'tensores pesos histograma estadisticas explorer', icon: Microscope, section: 'Inspeccionar' },
  { id: 'defragment-lab', label: 'Inventario', hint: 'Inventario por subsistema, copia verificada y sondas', keywords: 'inventario estructural roundtrip sae defragment', icon: Puzzle, section: 'Inspeccionar' },
  { id: 'knowledge-map', label: 'Circuitos', hint: 'Notas de circuitos e hipótesis, bóveda Obsidian', keywords: 'circuitos atribucion neuronpedia obsidian hipotesis circuits brain', icon: Brain, section: 'Intervenir', badge: 'Lab' },
  { id: 'neural-editor', label: 'Editor', hint: 'Instrucción de sistema, pila de ediciones y horneado', keywords: 'steering edits.json lora rome memit easyedit editor steering', icon: Sliders, section: 'Intervenir' },
  { id: 'fusion-lab', label: 'Fusión', hint: 'Combina modelos con mergekit', keywords: 'mergekit frankenmerge slices gradientes slerp ties fusion merge', icon: GitMerge, section: 'Intervenir' },
  { id: 'training-lab', label: 'Entrenar', hint: 'Dataset y ajuste fino LoRA / QLoRA / SFT', keywords: 'sft qlora axolotl llamafactory dataset training', icon: TrendingUp, section: 'Intervenir' },
  { id: 'unlearning-lab', label: 'Olvido', hint: 'Desaprendizaje y medición olvido vs utilidad', keywords: 'olvido pareto npo openunlearning borrar unlearning', icon: Eraser, section: 'Intervenir', badge: 'Lab' },
  { id: 'optimization-lab', label: 'Cuantizar', hint: 'Reduce tamaño con llama-quantize y estima memoria', keywords: 'cuantizacion llama-quantize offload vram optimization', icon: Zap, section: 'Intervenir' },
  { id: 'model-builder', label: 'Diseñar', hint: 'Diseña un config.json de transformer desde cero', keywords: 'desde cero transformer config arquitectura builder', icon: Boxes, section: 'Intervenir' },
  { id: 'test-arena', label: 'Pruebas', hint: 'Chat, comparación A/B y lotes con Ollama', keywords: 'chat a/b logprobs tokens benchmark ollama arena test', icon: FlaskConical, section: 'Entregar' },
  { id: 'export-center', label: 'Exportar', hint: 'Modelfile, grafo NeuralIR y copia verificada', keywords: 'modelfile neuralir sha256 exportar export', icon: Download, section: 'Entregar' },
  { id: 'publish-center', label: 'Publicar', hint: 'Model card y registro en Ollama', keywords: 'model card publicar registro ollama publish', icon: Rocket, section: 'Entregar' },
  { id: 'version-control', label: 'Historial', hint: 'Revisiones del proyecto', keywords: 'historial auditoria restaurar git revisions', icon: GitBranch, section: 'Sistema' },
  { id: 'settings', label: 'Ajustes', hint: 'Rutas, permisos, API local y hardware', keywords: 'ajustes permisos servidor openai python settings', icon: Settings, section: 'Sistema' }
]

const GUIDE_STEPS: Array<{ title: string; text: string; go?: WorkspaceId | 'project' }> = [
  { title: 'Importa un modelo', text: 'En Modelos: un GGUF, una carpeta Hugging Face o un modelo que ya tengas en Ollama.', go: 'model-hub' },
  { title: 'Crea un proyecto', text: 'Es una carpeta .nforge donde se guardan ediciones, revisiones, scripts y resultados.', go: 'project' },
  { title: 'Inspecciona', text: 'Arquitectura, Tensores e Inventario leen el archivo sin modificarlo.', go: 'architecture-studio' },
  { title: 'Activa lo que vayas a ejecutar', text: 'Entrenar, Fusión, Cuantizar u hornear ejecutan Python, mergekit o llama.cpp: actívalo en Ajustes.', go: 'settings' },
  { title: 'Modifica', text: 'Editor, Fusión, Entrenar, Olvido y Cuantizar crean modelos nuevos; el original nunca se sobrescribe.', go: 'neural-editor' },
  { title: 'Prueba y entrega', text: 'Pruebas usa Ollama para chatear y comparar; Exportar y Publicar crean el Modelfile y la ficha del modelo.', go: 'test-arena' }
]

const SECTIONS: NavItem['section'][] = ['Inspeccionar', 'Intervenir', 'Entregar', 'Sistema']

export function App(): React.ReactElement {
  const {
    workspace,
    setWorkspace,
    sidebarCollapsed,
    setSidebarCollapsed,
    inspectorOpen,
    setInspectorOpen,
    commandPaletteOpen,
    setCommandPaletteOpen,
    project,
    models,
    selectedModelId,
    selectModel,
    localServer,
    toggleLocalServer,
    editsDoc,
    activeSteerPrompt,
    toasts,
    refreshAll,
    refreshProjectData,
    upsertJob,
    notify,
    settings,
    setTheme,
    projectDialogOpen: newProjModal,
    setProjectDialogOpen: setNewProjModal
  } = useAppStore()

  const [newProjName, setNewProjName] = useState('mi-modelo-studio')
  const [projMenuOpen, setProjMenuOpen] = useState(false)
  const [paletteQuery, setPaletteQuery] = useState('')
  const [guideOpen, setGuideOpen] = useState(() => !localStorage.getItem('nf-guide-seen'))
  const closeGuide = (): void => {
    localStorage.setItem('nf-guide-seen', '1')
    setGuideOpen(false)
  }
  const [collapsedSections, setCollapsedSections] = useState<Record<string, boolean>>({
  })

  useEffect(() => {
    const onRejection = (e: PromiseRejectionEvent): void => {
      notify('err', e.reason instanceof Error ? e.reason.message : String(e.reason))
    }
    window.addEventListener('unhandledrejection', onRejection)
    return () => window.removeEventListener('unhandledrejection', onRejection)
  }, [])

  useEffect(() => {
    void refreshAll()
    const unsub = window.nf.onJobEvent((job) => upsertJob(job))
    return () => unsub()
  }, [])

  // Auto-open section containing active workspace
  useEffect(() => {
    const item = NAV_ITEMS.find((i) => i.id === workspace)
    if (item && collapsedSections[item.section]) {
      setCollapsedSections((prev) => ({ ...prev, [item.section]: false }))
    }
  }, [workspace])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent): void => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setPaletteQuery('')
        setCommandPaletteOpen(!commandPaletteOpen)
        return
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault()
        setSidebarCollapsed(!sidebarCollapsed)
        return
      }
      if (e.key === 'Escape') {
        if (commandPaletteOpen) setCommandPaletteOpen(false)
        if (projMenuOpen) setProjMenuOpen(false)
      }
      if (e.ctrlKey && !e.shiftKey && !e.altKey) {
        const num = Number(e.key)
        if (num >= 1 && num <= 9 && NAV_ITEMS[num - 1]) {
          e.preventDefault()
          setWorkspace(NAV_ITEMS[num - 1].id)
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [commandPaletteOpen, sidebarCollapsed, projMenuOpen, setWorkspace, setCommandPaletteOpen, setSidebarCollapsed])

  const handleOpenProject = async (): Promise<void> => {
    setProjMenuOpen(false)
    const folder = await window.nf.pickFolder({ title: 'Abrir carpeta de proyecto .nforge' })
    if (!folder) return
    try {
      const p = await window.nf.projectOpen(folder)
      await refreshProjectData()
      notify('ok', `Proyecto abierto: ${p.name}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const handleCreateProject = async (): Promise<void> => {
    if (!newProjName.trim()) {
      notify('err', 'Escribe un nombre para el proyecto.')
      return
    }
    const parentDir = await window.nf.pickFolder({ title: 'Elegir carpeta contenedora para el proyecto .nforge' })
    if (!parentDir) return
    try {
      const p = await window.nf.projectCreate({ parentDir, name: newProjName })
      setNewProjModal(false)
      setProjMenuOpen(false)
      await refreshProjectData()
      notify('ok', `Proyecto creado en ${p.rootPath}`)
    } catch (err) {
      notify('err', (err as Error).message)
    }
  }

  const paletteItems = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase()
    return NAV_ITEMS.filter(
      (it) =>
        !q ||
        it.label.toLowerCase().includes(q) ||
        it.hint.toLowerCase().includes(q) ||
        it.section.toLowerCase().includes(q) ||
        it.keywords.includes(q)
    )
  }, [paletteQuery])

  const activeNav = NAV_ITEMS.find((i) => i.id === workspace)
  const activeEditsCount = editsDoc.operations.filter((o) => o.enabled).length

  const renderWorkspace = (): React.ReactElement => {
    switch (workspace) {
      case 'model-hub': return <ModelHub />
      case 'architecture-studio': return <ArchitectureStudio />
      case 'neural-explorer': return <NeuralExplorer />
      case 'defragment-lab': return <DefragmentLab />
      case 'knowledge-map': return <KnowledgeMap />
      case 'neural-editor': return <NeuralEditor />
      case 'fusion-lab': return <FusionLab />
      case 'model-builder': return <ModelBuilder />
      case 'training-lab': return <TrainingLab />
      case 'unlearning-lab': return <UnlearningLab />
      case 'optimization-lab': return <OptimizationLab />
      case 'test-arena': return <TestArena />
      case 'export-center': return <ExportCenter />
      case 'publish-center': return <PublishCenter />
      case 'version-control': return <VersionControl />
      case 'settings': return <SettingsWorkspace />
    }
  }

  const gridStyle = {
    '--sidebar-w': sidebarCollapsed ? '52px' : '168px',
    '--inspector-w': inspectorOpen ? '288px' : '0px'
  } as React.CSSProperties

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            className={`icon-btn ${!sidebarCollapsed ? 'active' : ''}`}
            onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
            title="Alternar barra lateral (Ctrl+B)"
            aria-label="Alternar barra lateral"
          >
            <PanelLeft size={16} />
          </button>

          <div className="topbar-brand">
            <span className="brand-mark" aria-hidden="true">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none">
                <circle cx="5" cy="7" r="2.2" fill="currentColor" opacity="0.65" />
                <circle cx="5" cy="17" r="2.2" fill="currentColor" opacity="0.65" />
                <circle cx="12" cy="12" r="2.8" fill="var(--accent)" />
                <circle cx="19" cy="7" r="2.2" fill="currentColor" opacity="0.65" />
                <circle cx="19" cy="17" r="2.2" fill="currentColor" opacity="0.65" />
                <path d="M7 8L10 10.5M7 16L10 13.5M14 10.5L17 8M14 13.5L17 16" stroke="currentColor" strokeWidth="1.5" opacity="0.45" />
              </svg>
            </span>
            <span>NeuralForge</span>
          </div>

          <div className="topbar-divider" />

          {/* Single clean Project menu instead of 3 separate permanent buttons */}
          <div className="popover-wrap">
            <button
              className="btn btn-sm"
              onClick={() => setProjMenuOpen(!projMenuOpen)}
              title="Gestionar proyecto .nforge"
            >
              <FolderOpen size={13} />
              <span>{project ? `${project.name}.nforge` : 'Proyecto'}</span>
              <ChevronDown size={12} />
            </button>

            {projMenuOpen && (
              <div className="popover-menu" role="menu">
                <button
                  className="popover-item"
                  onClick={() => {
                    setProjMenuOpen(false)
                    setNewProjModal(true)
                  }}
                >
                  <FolderPlus size={14} />
                  <span>Nuevo</span>
                </button>
                <button className="popover-item" onClick={() => void handleOpenProject()}>
                  <FolderOpen size={14} />
                  <span>Abrir</span>
                </button>
                {project && (
                  <button
                    className="popover-item"
                    style={{ color: 'var(--red)' }}
                    onClick={() => {
                      setProjMenuOpen(false)
                      void window.nf.projectClose().then(() => refreshProjectData())
                    }}
                  >
                    <X size={14} />
                    <span>Cerrar</span>
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Quick model switcher right in topbar */}
          {models.length > 0 && (
            <select
              className="select"
              style={{ maxWidth: 220, padding: '3px 8px', fontSize: 12 }}
              value={selectedModelId || ''}
              onChange={(e) => void selectModel(e.target.value || null)}
              aria-label="Modelo activo"
              title="Cambiar modelo activo"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.format.toUpperCase()})
                </option>
              ))}
            </select>
          )}

          {(activeEditsCount > 0 || activeSteerPrompt) && (
            <button
              className="pill pill-exp"
              style={{ cursor: 'pointer' }}
              onClick={() => setWorkspace('neural-editor')}
              title="Intervenciones no destructivas activas"
            >
              {activeEditsCount > 0 ? `${activeEditsCount} edits` : ''}
              {activeEditsCount > 0 && activeSteerPrompt ? ' · ' : ''}
              {activeSteerPrompt ? 'Steer' : ''}
            </button>
          )}
        </div>

        <div className="topbar-right">
          <button
            className="cmd-trigger"
            onClick={() => {
              setPaletteQuery('')
              setCommandPaletteOpen(true)
            }}
          >
            <span className="row" style={{ gap: 6 }}>
              <Search size={13} />
              <span>Buscar</span>
            </span>
            <span className="kbd">Ctrl K</span>
          </button>

          <button
            className={`btn btn-sm ${localServer?.running ? 'btn-primary' : 'btn-ghost'}`}
            onClick={() => void toggleLocalServer()}
            title={
              localServer?.running
                ? `Servidor OpenAI local activo en http://127.0.0.1:${localServer.port}/v1 (clic para detener)`
                : 'Iniciar endpoint local compatible con OpenAI (127.0.0.1:1337)'
            }
          >
            <Radio size={13} />
            <span>{localServer?.running ? `:${localServer.port}` : 'API'}</span>
          </button>

          <button className="icon-btn" onClick={() => setGuideOpen(true)} title="Guía de uso" aria-label="Guía de uso">
            <HelpCircle size={15} />
          </button>

          <button
            className="icon-btn"
            onClick={() => void setTheme(settings?.theme === 'dark' ? 'light' : 'dark')}
            title={settings?.theme === 'dark' ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro'}
            aria-label="Cambiar tema"
          >
            {settings?.theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>

          <button
            className={`icon-btn ${inspectorOpen ? 'active' : ''}`}
            onClick={() => setInspectorOpen(!inspectorOpen)}
            title="Mostrar/ocultar panel de propiedades"
            aria-label="Alternar panel de propiedades"
          >
            <PanelRight size={16} />
          </button>
        </div>
      </header>

      <div className="main-grid" style={gridStyle}>
        <nav className="sidebar" aria-label="Espacios de trabajo">
          {SECTIONS.map((sec) => {
            const isSecCollapsed = Boolean(collapsedSections[sec]) && !sidebarCollapsed
            const items = NAV_ITEMS.filter((it) => it.section === sec)
            return (
              <React.Fragment key={sec}>
                {!sidebarCollapsed && (
                  <button
                    className="nav-group-header"
                    onClick={() =>
                      setCollapsedSections((prev) => ({ ...prev, [sec]: !prev[sec] }))
                    }
                  >
                    <span>{sec}</span>
                    {isSecCollapsed ? <ChevronRight size={12} /> : <ChevronDown size={12} />}
                  </button>
                )}
                {!isSecCollapsed &&
                  items.map((item) => {
                    const Icon = item.icon
                    const shortcutIdx = NAV_ITEMS.indexOf(item)
                    return (
                      <button
                        key={item.id}
                        className={`nav-btn ${sidebarCollapsed ? 'collapsed' : ''} ${
                          workspace === item.id ? 'active' : ''
                        }`}
                        onClick={() => setWorkspace(item.id)}
                        title={
                          shortcutIdx < 9
                            ? `${item.hint} (Ctrl+${shortcutIdx + 1})`
                            : item.hint
                        }
                      >
                        <Icon size={16} />
                        {!sidebarCollapsed && (
                          <>
                            <span>{item.label}</span>
                            {item.badge && <span className="nav-badge">{item.badge}</span>}
                          </>
                        )}
                      </button>
                    )
                  })}
              </React.Fragment>
            )
          })}
        </nav>

        <main className="center-pane" role="main">
          <div className="center-pane-inner">
            {activeNav && (
              <div className="workspace-crumb">
                <activeNav.icon size={12} />
                <span>{activeNav.section}</span>
                <ChevronRight size={11} />
                <span>{activeNav.label}</span>
              </div>
            )}
            {renderWorkspace()}
          </div>
        </main>

        {inspectorOpen && <PropertiesPanel />}
      </div>

      <JobPanel />

      {commandPaletteOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setCommandPaletteOpen(false)}
        >
          <div className="palette-box" onClick={(e) => e.stopPropagation()}>
            <input
              autoFocus
              className="palette-input"
              placeholder="Buscar espacio de trabajo, función o laboratorio..."
              value={paletteQuery}
              onChange={(e) => setPaletteQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && paletteItems[0]) {
                  setWorkspace(paletteItems[0].id)
                  setCommandPaletteOpen(false)
                }
              }}
            />
            <div className="palette-list">
              {paletteItems.map((it) => {
                const Icon = it.icon
                return (
                  <button
                    key={it.id}
                    className={`palette-item ${workspace === it.id ? 'selected' : ''}`}
                    onClick={() => {
                      setWorkspace(it.id)
                      setCommandPaletteOpen(false)
                    }}
                  >
                    <span className="row" style={{ gap: 9 }}>
                      <Icon size={15} />
                      <span>{it.label}</span>
                    </span>
                    <span className="muted" style={{ fontSize: 11 }}>
                      {it.hint}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        </div>
      )}

      {newProjModal && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-box">
            <h3 style={{ margin: 0, fontSize: 15 }}>Crear proyecto .nforge</h3>
            <p className="muted" style={{ margin: 0 }}>
              Crea una carpeta <code className="mono">&lt;nombre&gt;.nforge/</code> con manifiesto, revisiones DAG, pila{' '}
              <code className="mono">edits.json</code>, bóveda y auditoría.
            </p>
            <input
              className="input"
              value={newProjName}
              onChange={(e) => setNewProjName(e.target.value)}
              placeholder="Nombre del proyecto"
            />
            <div className="row" style={{ justifyContent: 'flex-end' }}>
              <button className="btn btn-ghost" onClick={() => setNewProjModal(false)}>
                Cancelar
              </button>
              <button className="btn btn-primary" onClick={() => void handleCreateProject()}>
                Crear
              </button>
            </div>
          </div>
        </div>
      )}

      {guideOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" onClick={closeGuide}>
          <div className="modal-box" style={{ maxWidth: 560 }} onClick={(e) => e.stopPropagation()}>
            <h3 style={{ margin: 0, fontSize: 15 }}>Cómo usar NeuralForge</h3>
            <p className="muted" style={{ margin: 0 }}>
              Cada pantalla muestra arriba lo que le falta (proyecto, modelo, permisos o programas) con un botón para resolverlo.
            </p>
            <ol className="guide-steps">
              {GUIDE_STEPS.map((step) => (
                <li key={step.title}>
                  <div>
                    <strong>{step.title}</strong>
                    <div className="muted">{step.text}</div>
                  </div>
                  {step.go && (
                    <button
                      className="btn btn-sm"
                      onClick={() => {
                        closeGuide()
                        if (step.go === 'project') setNewProjModal(true)
                        else setWorkspace(step.go as WorkspaceId)
                      }}
                    >
                      Ir
                    </button>
                  )}
                </li>
              ))}
            </ol>
            <div className="row" style={{ justifyContent: 'flex-end' }}>
              <button className="btn btn-primary" onClick={closeGuide}>Entendido</button>
            </div>
          </div>
        </div>
      )}

      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <div
              key={t.id}
              className="toast"
              style={{
                borderLeftColor:
                  t.kind === 'err' ? 'var(--red)' : t.kind === 'ok' ? 'var(--green)' : 'var(--accent)'
              }}
            >
              {t.text}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
