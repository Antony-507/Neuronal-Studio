export interface GgmlTypeInfo {
  id: number
  name: string
  blockSize: number
  typeSize: number
}

const GGML_TYPE_TABLE: Record<number, GgmlTypeInfo> = {
  0: { id: 0, name: 'F32', blockSize: 1, typeSize: 4 },
  1: { id: 1, name: 'F16', blockSize: 1, typeSize: 2 },
  2: { id: 2, name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { id: 3, name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { id: 6, name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { id: 7, name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { id: 8, name: 'Q8_0', blockSize: 32, typeSize: 34 },
  9: { id: 9, name: 'Q8_1', blockSize: 32, typeSize: 36 },
  10: { id: 10, name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { id: 11, name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { id: 12, name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { id: 13, name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { id: 14, name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { id: 15, name: 'Q8_K', blockSize: 256, typeSize: 292 },
  16: { id: 16, name: 'IQ2_XXS', blockSize: 256, typeSize: 66 },
  17: { id: 17, name: 'IQ2_XS', blockSize: 256, typeSize: 74 },
  18: { id: 18, name: 'IQ3_XXS', blockSize: 256, typeSize: 98 },
  19: { id: 19, name: 'IQ1_S', blockSize: 256, typeSize: 50 },
  20: { id: 20, name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  21: { id: 21, name: 'IQ3_S', blockSize: 256, typeSize: 110 },
  22: { id: 22, name: 'IQ2_S', blockSize: 256, typeSize: 82 },
  23: { id: 23, name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  24: { id: 24, name: 'I8', blockSize: 1, typeSize: 1 },
  25: { id: 25, name: 'I16', blockSize: 1, typeSize: 2 },
  26: { id: 26, name: 'I32', blockSize: 1, typeSize: 4 },
  27: { id: 27, name: 'I64', blockSize: 1, typeSize: 8 },
  28: { id: 28, name: 'F64', blockSize: 1, typeSize: 8 },
  29: { id: 29, name: 'IQ1_M', blockSize: 256, typeSize: 56 },
  30: { id: 30, name: 'BF16', blockSize: 1, typeSize: 2 },
  34: { id: 34, name: 'TQ1_0', blockSize: 256, typeSize: 54 },
  35: { id: 35, name: 'TQ2_0', blockSize: 256, typeSize: 66 },
  39: { id: 39, name: 'MXFP4', blockSize: 32, typeSize: 17 }
}

export function getGgmlTypeInfo(id: number): GgmlTypeInfo {
  return (
    GGML_TYPE_TABLE[id] ?? {
      id,
      name: `unknown(${id})`,
      blockSize: 1,
      typeSize: 0
    }
  )
}

export function listKnownQuantTypes(): { name: string; bitsPerWeight: number; blockSize: number; typeSize: number }[] {
  return Object.values(GGML_TYPE_TABLE)
    .filter((t) => t.typeSize > 0)
    .map((t) => ({
      name: t.name,
      bitsPerWeight: (t.typeSize * 8) / t.blockSize,
      blockSize: t.blockSize,
      typeSize: t.typeSize
    }))
}

export function bitsPerWeightForDtype(dtype: string): number {
  const upper = dtype.toUpperCase()
  const found = Object.values(GGML_TYPE_TABLE).find((t) => t.name === upper)
  if (found && found.typeSize > 0) {
    return (found.typeSize * 8) / found.blockSize
  }
  switch (upper) {
    case 'F64':
    case 'I64':
      return 64
    case 'F32':
    case 'I32':
      return 32
    case 'F16':
    case 'BF16':
    case 'I16':
      return 16
    case 'I8':
    case 'U8':
    case 'BOOL':
    case 'F8_E4M3':
    case 'F8_E5M2':
      return 8
    default:
      return 16
  }
}
