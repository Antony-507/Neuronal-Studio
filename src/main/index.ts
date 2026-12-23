import path from 'path'
import { app, BrowserWindow, dialog, shell } from 'electron'
import { AppController } from './ipc'
import { carryOverUserData, LEGACY_NAME } from './services/userData'

app.setName('Neuronal Studio')
try {
  const userData = app.getPath('userData')
  carryOverUserData(path.join(path.dirname(userData), LEGACY_NAME), userData)
} catch (err) {
  console.error('No se pudieron traer los datos de la versión anterior:', err)
}

let mainWindow: BrowserWindow | null = null
const controller = new AppController()

/** Salir corta los trabajos en marcha: mejor preguntar que perder horas de entrenamiento. */
function confirmQuit(event: { preventDefault: () => void }): void {
  const active = controller.activeJobTitles()
  if (active.length === 0) return
  const options: Electron.MessageBoxSyncOptions = {
    type: 'warning',
    buttons: ['Cerrar y cancelar', 'Seguir'],
    defaultId: 1,
    cancelId: 1,
    title: 'Hay trabajos en marcha',
    message: `Si cierras, se cancelarán:\n${active.slice(0, 5).join('\n')}${active.length > 5 ? `\ny ${active.length - 5} más` : ''}`
  }
  if (mainWindow?.isMinimized()) mainWindow.restore()
  const choice = mainWindow ? dialog.showMessageBoxSync(mainWindow, options) : dialog.showMessageBoxSync(options)
  if (choice !== 0) event.preventDefault() // solo se cierra con un sí explícito
}

function createWindow(): void {
  const iconPath = path.join(__dirname, '../../resources/icon.png')
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1080,
    minHeight: 700,
    title: 'Neuronal Studio',
    backgroundColor: '#0b0c0e',
    autoHideMenuBar: true,
    icon: iconPath,
    webPreferences: {
      preload: path.join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })

  // Security: only allow opening https links in external browser
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https://')) {
      void shell.openExternal(url)
    }
    return { action: 'deny' }
  })

  mainWindow.webContents.on('will-navigate', (event, targetUrl) => {
    const devUrl = process.env.ELECTRON_RENDERER_URL
    if (devUrl && targetUrl.startsWith(devUrl)) return
    if (targetUrl.startsWith('file://')) return
    event.preventDefault()
  })

  // Ctrl + scroll zoom support
  mainWindow.webContents.setVisualZoomLevelLimits(1, 1).catch(() => {})
  mainWindow.webContents.on('zoom-changed', (_e, zoomDirection) => {
    if (!mainWindow || mainWindow.isDestroyed()) return
    const cur = mainWindow.webContents.getZoomFactor()
    const next = zoomDirection === 'in' ? Math.min(2.0, cur + 0.1) : Math.max(0.6, cur - 0.1)
    mainWindow.webContents.setZoomFactor(Number(next.toFixed(2)))
  })

  if (process.env.ELECTRON_RENDERER_URL) {
    void mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    void mainWindow.loadFile(path.join(__dirname, '../renderer/index.html'))
  }

  // En macOS cerrar la ventana no sale de la app: allí se pregunta en `before-quit`.
  mainWindow.on('close', (event) => {
    if (process.platform !== 'darwin') confirmQuit(event)
  })

  mainWindow.on('closed', () => {
    mainWindow = null
  })
}

// Una sola copia abierta: dos escribirían la misma biblioteca y los mismos trabajos.
const isFirstInstance = app.requestSingleInstanceLock()
if (!isFirstInstance) app.quit()

app.on('second-instance', () => {
  if (!mainWindow) return
  if (mainWindow.isMinimized()) mainWindow.restore()
  mainWindow.focus()
})

void app.whenReady().then(async () => {
  if (!isFirstInstance) return
  await controller.init(() => mainWindow)
  controller.registerIpc(() => mainWindow)
  createWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow()
    }
  })
})

app.on('before-quit', (event) => {
  if (process.platform === 'darwin') confirmQuit(event)
})

// Aquí ya no se puede cancelar la salida: es seguro cortar los trabajos.
app.on('will-quit', () => {
  void controller.shutdown()
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
