import { describe, expect, it } from 'vitest'
import { checkPythonScriptBackend } from '../src/main/services/backends'

const base = { pythonPath: 'python', torch: '2.4', transformers: '4.45', safetensors: '0.4' }

describe('checkPythonScriptBackend', () => {
  it('rechaza entrenamiento TRL sin peft ni trl', () => {
    const r = checkPythonScriptBackend(base, 'train')
    expect(r.ok).toBe(false)
    expect(r.reason).toMatch(/peft/)
  })

  it('acepta entrenamiento con la pila completa', () => {
    expect(checkPythonScriptBackend({ ...base, peft: '0.12', trl: '0.11' }, 'train').ok).toBe(true)
  })

  it('hornear solo necesita torch y safetensors', () => {
    expect(checkPythonScriptBackend({ pythonPath: 'python', torch: '2.4', safetensors: '0.4' }, 'bake').ok).toBe(true)
  })

  it('unlearning exige datasets', () => {
    expect(checkPythonScriptBackend(base, 'unlearn').ok).toBe(false)
  })

  it('sin Python nada se ejecuta', () => {
    expect(checkPythonScriptBackend({}, 'probe').ok).toBe(false)
  })

  it('QLoRA exige bitsandbytes', () => {
    const full = { ...base, peft: '0.12', trl: '0.11' }
    const r = checkPythonScriptBackend(full, 'train_qlora')
    expect(r.ok).toBe(false)
    expect(r.reason).toMatch(/bitsandbytes/)
    expect(checkPythonScriptBackend({ ...full, bitsandbytes: '0.44' }, 'train_qlora').ok).toBe(true)
  })
})
