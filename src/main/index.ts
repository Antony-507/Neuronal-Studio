import path from 'path'
import { app, BrowserWindow, shell } from 'electron'
import { AppController } from './ipc'

app.setName('NeuralForge Studio')

let mainWindow: BrowserWindow | null = null
const controller = new AppController()

function createWindow(): void {
  const iconPath = path.join(__dirname, '../../resources/icon.png')
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1080,
    minHeight: 700,
    title: 'NeuralForge Studio',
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

  mainWindow.on('closed', () => {
    mainWindow = null
  })
}

void app.whenReady().then(async () => {
  await controller.init(() => mainWindow)
  controller.registerIpc(() => mainWindow)
  createWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow()
    }
  })
})

app.on('before-quit', () => {
  void controller.shutdown()
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
