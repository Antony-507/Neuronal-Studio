/** Pérdida de una línea de registro de entrenamiento. Transformers 5 la escribe entre comillas. */
export function parseLoss(line: string): number | undefined {
  const m = line.match(/['"]loss['"]\s*:\s*['"]?([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)/i)
  return m ? Number(m[1]) : undefined
}
