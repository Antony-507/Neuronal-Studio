import { describe, expect, it } from 'vitest'
import type { EditsDocument } from '../src/shared/types'
import {
  buildBakeEditsPythonScript,
  buildInitModelPythonScript,
  buildMergekitYaml,
  buildOpenUnlearningScript,
  buildTrlTrainScript,
  buildTransformerLensProbeScript
} from '../src/main/services/exporters'
import { buildFrontmatter } from '../src/main/services/obsidian'

describe('buildMergekitYaml', () => {
  it('SLERP usa parametro global t y base_model', () => {
    const yaml = buildMergekitYaml({
      method: 'slerp',
      dtype: 'bfloat16',
      baseModel: 'C:/m/a',
      slerpT: 0.3,
      models: [{ path: 'C:/m/a' }, { path: 'C:/m/b' }]
    })
    expect(yaml).toContain('parameters:\n  t: 0.3')
    expect(yaml).toContain('base_model: "C:/m/a"')
  })

  it('TIES no repite el modelo base en models', () => {
    const yaml = buildMergekitYaml({
      method: 'ties',
      dtype: 'bfloat16',
      baseModel: 'base',
      models: [{ path: 'base', weight: 1 }, { path: 'ft', weight: 0.5, density: 0.5 }]
    })
    expect(yaml).not.toContain('- model: "base"')
    expect(yaml).toContain('- model: "ft"')
  })

  it('entrecomilla rutas con caracteres especiales', () => {
    const yaml = buildMergekitYaml({ method: 'linear', dtype: 'float16', models: [{ path: 'C:/a #1: x', weight: 1 }] })
    expect(yaml).toContain('- model: "C:/a #1: x"')
  })
})

describe('buildTrlTrainScript', () => {
  const script = buildTrlTrainScript({
    modelPath: 'm', datasetPath: 'd.jsonl', outputDir: 'o', method: 'lora',
    lr: 2e-4, batchSize: 1, gradAccum: 4, epochs: 1, maxGradNorm: 1, seed: 42, loraR: 16, loraAlpha: 32
  })
  it('usa la API actual de TRL', () => {
    expect(script).toContain('processing_class=tokenizer')
    expect(script).toContain('SFTConfig(')
    expect(script).not.toContain('tokenizer=tokenizer,')
  })
  it('convierte filas instruction/output a mensajes', () => {
    expect(script).toContain('def to_messages')
    expect(script).toContain('"instruction"')
  })
})

describe('buildBakeEditsPythonScript', () => {
  it('falla si una operacion no coincide con ningun tensor', () => {
    const edits = {
      operations: [{ id: '1', enabled: true, kind: 'scale_tensor', target: 'x', summary: '', params: { scale: 0.5 }, createdAt: '' }]
    } as unknown as EditsDocument
    const py = buildBakeEditsPythonScript({ edits, sourcePath: 'a.safetensors', outputPath: 'b.safetensors' })
    expect(py).toContain('no coincide con ningún tensor')
  })
})

describe('buildOpenUnlearningScript', () => {
  it('mueve el modelo a GPU si existe', () => {
    const py = buildOpenUnlearningScript({ modelPath: 'm', forgetPath: 'f', retainPath: 'r', outputDir: 'o', strategy: 'npo' })
    expect(py).toContain('torch.cuda.is_available()')
  })
})

describe('revisión: robustez de scripts', () => {
  const base = {
    modelPath: 'm', datasetPath: 'd.jsonl', outputDir: 'o',
    lr: 2e-4, batchSize: 1, gradAccum: 4, epochs: 1, maxGradNorm: 1, seed: 42, loraR: 16, loraAlpha: 32
  }
  it('TRL usa texto plano si el modelo base no tiene chat_template', () => {
    const py = buildTrlTrainScript({ ...base, method: 'lora' })
    expect(py).toContain('tokenizer.chat_template is None')
    expect(py.indexOf('AutoTokenizer.from_pretrained')).toBeLessThan(py.indexOf('load_dataset('))
  })
  it('SFT completo sin bf16 entrena en fp32 con AMP fp16', () => {
    const py = buildTrlTrainScript({ ...base, method: 'sft' })
    expect(py).toContain('fp16=USE_FP16_AMP')
  })
  it('la sonda no exige accelerate en CPU', () => {
    const py = buildTransformerLensProbeScript({ modelPath: 'm', cleanPrompt: 'a' })
    expect(py).toContain('device_map="auto" if torch.cuda.is_available() else None')
  })
  it('M07 inicializa checkpoint SafeTensors y verifica descenso de pérdida', () => {
    const py = buildInitModelPythonScript({
      configJson: JSON.stringify({ vocab_size: 512, hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 2, intermediate_size: 128, max_position_embeddings: 128 }),
      outputDir: './init_out',
      smokeSteps: 6
    })
    expect(py).toContain('safe_serialization=True')
    expect(py).toContain('overfit_verified')
  })
  it('escapa escalares YAML con dos puntos o barras invertidas en frontmatter Obsidian', () => {
    const fm = buildFrontmatter({
      id: 'model.1',
      model_ref: 'gemma4:latest',
      source_path: 'C:\\Users\\test\\m.gguf'
    })
    expect(fm).toContain('model_ref: "gemma4:latest"')
    expect(fm).toContain('source_path: "C:\\\\Users\\\\test\\\\m.gguf"')
  })
})
