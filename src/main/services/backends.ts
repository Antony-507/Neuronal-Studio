import path from 'path'
import { execFile } from 'child_process'
import { promisify } from 'util'
import type { AppSettings, BackendCapabilities } from '../../shared/types'
import { fileExists } from './atomic'
import { getOllamaVersion } from './ollamaApi'

const execFileAsync = promisify(execFile)

/** No importa torch: cargarlo tarda varios segundos y esto se ejecuta al abrir la app y antes de cada trabajo. */
export const PYTHON_PROBE_SCRIPT = `
import ctypes, json, re, sys, sysconfig, importlib.metadata, importlib.util
from pathlib import Path
pkgs = ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "mergekit", "safetensors", "transformer_lens", "bitsandbytes"]
out = {"pythonVersion": sys.version.split()[0], "packages": {}, "cudaAvailable": False}
for p in pkgs:
    try:
        out["packages"][p] = importlib.metadata.version(p)
    except Exception:
        out["packages"][p] = None
out["scriptsDirs"] = [sysconfig.get_path("scripts")]
try:
    out["scriptsDirs"].append(sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user")))
except Exception:
    pass
out["torchCudaBuild"] = False
try:
    root = Path(importlib.util.find_spec("torch").origin).parent
    built = re.search(r"^cuda\\b[^=\\n]*=\\s*[\\x22\\x27](\\d+)", (root / "version.py").read_text(), re.M)
    out["torchCudaBuild"] = bool(built)
    if out["torchCudaBuild"]:
        driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        count, version = ctypes.c_int(), ctypes.c_int()
        driver.cuDriverGetVersion(ctypes.byref(version))
        out["cudaAvailable"] = driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
        # Dentro de la misma versión mayor, un controlador anterior sirve.
        out["cudaAvailable"] = out["cudaAvailable"] and version.value // 1000 >= int(built.group(1))
except Exception:
    pass
print(json.dumps(out))
`

async function findExecutable(candidates: string[]): Promise<string | undefined> {
  for (const cmd of candidates) {
    if (path.isAbsolute(cmd)) {
      if (await fileExists(cmd)) return cmd
      continue
    }
    const locator = process.platform === 'win32' ? 'where' : 'which'
    try {
      const { stdout } = await execFileAsync(locator, [cmd], { timeout: 2500 })
      const first = stdout.trim().split(/\r?\n/)[0]?.trim()
      if (first) return first
    } catch {
      // not found
    }
  }
  return undefined
}

/** pip instala mergekit-yaml junto al Python configurado, que a menudo no está en el PATH. */
export function mergekitCandidates(scriptsDirs: string[], exeSuffix: string): string[] {
  return [
    ...scriptsDirs.map((d) => path.join(d, `mergekit-yaml${exeSuffix}`)),
    `mergekit-yaml${exeSuffix}`,
    'mergekit-yaml'
  ]
}

export async function detectBackends(settings: AppSettings): Promise<BackendCapabilities> {
  const pythonCandidates = settings.pythonPath?.trim()
    ? [settings.pythonPath.trim()]
    : ['python', 'python3']
  const pythonExe = await findExecutable(pythonCandidates)

  let pythonVersion: string | undefined
  let packages: Record<string, string | null> = {}
  let cudaAvailable = false
  let scriptsDirs: string[] = []

  if (pythonExe) {
    try {
      const { stdout } = await execFileAsync(pythonExe, ['-c', PYTHON_PROBE_SCRIPT], {
        timeout: 30000
      })
      const parsed = JSON.parse(stdout.trim()) as {
        pythonVersion?: string
        packages?: Record<string, string | null>
        cudaAvailable?: boolean
        scriptsDirs?: string[]
      }
      pythonVersion = parsed.pythonVersion
      packages = parsed.packages ?? {}
      cudaAvailable = Boolean(parsed.cudaAvailable)
      scriptsDirs = parsed.scriptsDirs ?? []
    } catch {
      // python probe failed
    }
  }

  const exeSuffix = process.platform === 'win32' ? '.exe' : ''
  const llamaCandidates: string[] = []
  if (settings.llamaCppDir?.trim()) {
    llamaCandidates.push(path.join(settings.llamaCppDir.trim(), `llama-quantize${exeSuffix}`))
    llamaCandidates.push(path.join(settings.llamaCppDir.trim(), `quantize${exeSuffix}`))
  }
  llamaCandidates.push(`llama-quantize${exeSuffix}`, 'llama-quantize')
  const llamaQuantizePath = await findExecutable(llamaCandidates)

  const mergekitYamlPath = await findExecutable(mergekitCandidates(scriptsDirs, exeSuffix))
  const ollamaCli = await findExecutable([`ollama${exeSuffix}`, 'ollama'])
  const ollamaSrv = await getOllamaVersion(settings.ollamaUrl)

  const hasTrainStack = Boolean(packages.torch && packages.transformers && packages.peft && packages.trl)
  const hasSaeStack = Boolean(packages.torch && packages.transformers)
  const hasMerge = Boolean(mergekitYamlPath)

  return {
    pythonPath: pythonExe,
    pythonVersion,
    torch: packages.torch ?? undefined,
    transformers: packages.transformers ?? undefined,
    peft: packages.peft ?? undefined,
    trl: packages.trl ?? undefined,
    accelerate: packages.accelerate ?? undefined,
    bitsandbytes: packages.bitsandbytes ?? undefined,
    datasets: packages.datasets ?? undefined,
    mergekit: packages.mergekit ?? undefined,
    safetensors: packages.safetensors ?? undefined,
    transformerLens: packages.transformer_lens ?? undefined,
    cudaAvailable,
    ollamaCli,
    ollamaServerVersion: ollamaSrv.version,
    ollamaServerReachable: ollamaSrv.reachable,
    llamaQuantizePath,
    mergekitYamlPath,
    capabilities: {
      readInspect: { available: true, reason: 'Lectores GGUF y SafeTensors integrados' },
      hashVerify: { available: true, reason: 'Verificación SHA-256 en streaming integrada' },
      structuralDefrag: { available: true, reason: 'Inventario estructural y round-trip integrados' },
      ollamaChat: {
        available: ollamaSrv.reachable,
        reason: ollamaSrv.reachable
          ? `Ollama conectado (${ollamaSrv.version || 'OK'})`
          : ollamaSrv.error || 'Ollama no responde'
      },
      ollamaCreate: {
        available: ollamaSrv.reachable,
        reason: ollamaSrv.reachable
          ? 'Disponible vía Ollama /api/create'
          : 'Requiere servidor Ollama activo'
      },
      ollamaPush: {
        available: ollamaSrv.reachable && settings.permissions.allowPublish,
        reason: !ollamaSrv.reachable
          ? 'Requiere servidor Ollama activo'
          : !settings.permissions.allowPublish
            ? 'Permiso de publicación desactivado en Ajustes'
            : 'Disponible con doble confirmación'
      },
      quantizeGguf: {
        available: Boolean(llamaQuantizePath) && settings.permissions.allowExternalCodeExec,
        reason: !llamaQuantizePath
          ? 'Instala llama.cpp (llama-quantize) y configura su ruta en Ajustes'
          : !settings.permissions.allowExternalCodeExec
            ? 'Activa ejecución de código externo en Ajustes'
            : `Listo (${llamaQuantizePath})`
      },
      mergeModels: {
        available: hasMerge && settings.permissions.allowExternalCodeExec,
        reason: !hasMerge
          ? 'Se genera receta YAML; para ejecutar instala mergekit (mergekit-yaml)'
          : !settings.permissions.allowExternalCodeExec
            ? 'Activa ejecución de código externo en Ajustes'
            : 'Listo con mergekit'
      },
      trainPython: {
        available: hasTrainStack && settings.permissions.allowExternalCodeExec,
        reason: !hasTrainStack
          ? 'Se generan scripts y config; para ejecutar instala torch, transformers, peft y trl en Python'
          : !settings.permissions.allowExternalCodeExec
            ? 'Activa ejecución de código externo en Ajustes'
            : `Listo (torch ${packages.torch})`
      },
      interpretabilitySae: {
        available: hasSaeStack && settings.permissions.allowExternalCodeExec,
        reason: hasSaeStack
          ? 'Backend Python base detectado; mapas SAE/circuitos siguen marcados experimentales'
          : 'Requiere Python con torch y transformers (modo experimental/plan)'
      },
      factualWeightEdit: {
        available: Boolean(packages.torch && packages.safetensors) && settings.permissions.allowExternalCodeExec,
        reason: Boolean(packages.torch && packages.safetensors)
          ? settings.permissions.allowExternalCodeExec
            ? 'Horneado no destructivo de pila edits.json disponible vía PyTorch + SafeTensors'
            : 'Activa ejecución de código externo en Ajustes para hornear edits.json'
          : 'Steering efímero y pila edits.json activos; para hornear SafeTensors instala torch y safetensors'
      },
      unlearningExec: {
        available: Boolean(packages.torch && packages.transformers && packages.datasets) && settings.permissions.allowExternalCodeExec,
        reason: Boolean(packages.torch && packages.transformers && packages.datasets)
          ? settings.permissions.allowExternalCodeExec
            ? 'Script NPO/SimNPO/GradDiff ejecutable en Python local (experimental)'
            : 'Activa ejecución de código externo en Ajustes'
          : 'Genera script NPO/SimNPO y mide Pareto en Ollama; para ejecutar en pesos instala torch, transformers y datasets'
      }
    }
  }
}

export type PythonScriptKind = 'train' | 'train_qlora' | 'bake' | 'probe' | 'init' | 'unlearn'

/** Tipo de trabajo y operación del Historial. Una sonda no crea ni cambia pesos: no deja revisión. */
export const PYTHON_JOBS: Record<PythonScriptKind, { type: string; operation?: string }> = {
  train: { type: 'train.python', operation: 'train.run' },
  train_qlora: { type: 'train.python', operation: 'train.run' },
  bake: { type: 'python.bake', operation: 'edit.bake' },
  unlearn: { type: 'python.unlearn', operation: 'unlearn.run' },
  init: { type: 'python.init', operation: 'model.init' },
  probe: { type: 'python.probe' }
}

const SCRIPT_REQUIREMENTS: Record<PythonScriptKind, Array<keyof BackendCapabilities>> = {
  train: ['torch', 'transformers', 'peft', 'trl'],
  train_qlora: ['torch', 'transformers', 'peft', 'trl', 'bitsandbytes'],
  bake: ['torch', 'safetensors'],
  probe: ['torch', 'transformers'],
  init: ['torch', 'transformers'],
  unlearn: ['torch', 'transformers', 'datasets']
}

/** Comprueba que el Python detectado tiene los paquetes que necesita cada tipo de script. */
export function checkPythonScriptBackend(
  caps: Partial<BackendCapabilities>,
  kind: PythonScriptKind
): { ok: boolean; reason: string } {
  if (!caps.pythonPath) return { ok: false, reason: 'No se encontró Python. Configura su ruta en Ajustes.' }
  const missing = SCRIPT_REQUIREMENTS[kind].filter((pkg) => !caps[pkg])
  return missing.length
    ? { ok: false, reason: `Faltan paquetes de Python: ${missing.join(', ')}. Instálalos con: pip install ${missing.join(' ')}` }
    : { ok: true, reason: 'ok' }
}
