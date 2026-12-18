import os from 'os'
import fs from 'fs/promises'
import { execFile } from 'child_process'
import { promisify } from 'util'
import type { SystemInfo } from '../../shared/types'

const execFileAsync = promisify(execFile)

async function detectGpu(): Promise<{ gpuName: string; gpuVramMB?: number }> {
  try {
    const { stdout } = await execFileAsync(
      'nvidia-smi',
      ['--query-gpu=name,memory.total', '--format=csv,noheader'],
      { timeout: 3000 }
    )
    const firstLine = stdout.trim().split(/\r?\n/)[0]
    if (firstLine) {
      const parts = firstLine.split(',').map((s) => s.trim())
      const name = parts[0] || 'NVIDIA GPU'
      const memMatch = parts[1]?.match(/(\d+)/)
      const vram = memMatch ? Number(memMatch[1]) : undefined
      return { gpuName: name, gpuVramMB: vram }
    }
  } catch {
    // nvidia-smi not installed
  }

  if (process.platform === 'win32') {
    try {
      const { stdout } = await execFileAsync(
        'powershell.exe',
        [
          '-NoProfile',
          '-Command',
          'Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json -Compress'
        ],
        { timeout: 3500 }
      )
      const raw = JSON.parse(stdout.trim()) as
        | { Name?: string; AdapterRAM?: number }
        | { Name?: string; AdapterRAM?: number }[]
      const list = Array.isArray(raw) ? raw : [raw]
      const best = list
        .filter((g) => g?.Name && !/basic display|remote|virtual/i.test(g.Name))
        .sort((a, b) => (b.AdapterRAM ?? 0) - (a.AdapterRAM ?? 0))[0] ?? list[0]
      if (best?.Name) {
        const vramMB = best.AdapterRAM && best.AdapterRAM > 0
          ? Math.round(best.AdapterRAM / (1024 * 1024))
          : undefined
        return { gpuName: best.Name, gpuVramMB: vramMB }
      }
    } catch {
      // ignore WMI error
    }
  }

  if (process.platform === 'darwin') {
    try {
      const { stdout } = await execFileAsync(
        'system_profiler',
        ['SPDisplaysDataType', '-json'],
        { timeout: 4000 }
      )
      const parsed = JSON.parse(stdout) as { SPDisplaysDataType?: { sppci_model?: string }[] }
      const first = parsed.SPDisplaysDataType?.[0]
      if (first?.sppci_model) {
        // Apple Silicon unified memory shares system RAM (~75% usable by Metal)
        const unifiedMB = process.arch === 'arm64' ? Math.round((os.totalmem() * 0.75) / (1024 * 1024)) : undefined
        return { gpuName: first.sppci_model, gpuVramMB: unifiedMB }
      }
    } catch {
      // ignore
    }
  }

  return { gpuName: 'No detectada (solo CPU o sin drivers CLI)' }
}

export async function getSystemInfo(checkPath?: string): Promise<SystemInfo> {
  const cpus = os.cpus()
  const gpu = await detectGpu()
  let diskFreeBytes: number | undefined
  let diskTotalBytes: number | undefined
  try {
    const target = checkPath || os.homedir()
    const stats = await fs.statfs(target)
    diskFreeBytes = Number(stats.bfree) * Number(stats.bsize)
    diskTotalBytes = Number(stats.blocks) * Number(stats.bsize)
  } catch {
    // statfs unavailable
  }

  return {
    platform: process.platform,
    arch: process.arch,
    osRelease: os.release(),
    cpuModel: cpus[0]?.model || 'Desconocido',
    cpuCores: cpus.length,
    totalMemBytes: os.totalmem(),
    freeMemBytes: os.freemem(),
    diskFreeBytes,
    diskTotalBytes,
    gpuName: gpu.gpuName,
    gpuVramMB: gpu.gpuVramMB
  }
}
