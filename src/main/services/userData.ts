import fs from 'fs'
import path from 'path'

/** Nombre anterior de la app: Electron guarda los datos en una carpeta que se llama igual que ella. */
export const LEGACY_NAME = 'NeuralForge Studio'

/** Copia a la carpeta nueva lo que falte de la anterior. No pisa nada y deja la anterior intacta. */
export function carryOverUserData(from: string, to: string): void {
  for (const item of ['settings.json', 'library.json', 'jobs.json', 'inspections', 'Local Storage']) {
    const [source, target] = [path.join(from, item), path.join(to, item)]
    if (fs.existsSync(source) && !fs.existsSync(target)) fs.cpSync(source, target, { recursive: true })
  }
}
