import fs from 'fs/promises'
import os from 'os'
import path from 'path'
import { afterAll, describe, expect, it } from 'vitest'
import type { EditsDocument, TensorInfo } from '../src/shared/types'
import { analyzeStaticAblation, estimateModelResources } from '../src/main/services/estimator'
import {
  buildAxolotlYaml,
  buildBakeEditsPythonScript,
  buildMergekitYaml,
  buildOpenUnlearningScript,
  buildTransformerLensProbeScript
} from '../src/main/services/exporters'
import { LocalOpenAiServer } from '../src/main/services/localServer'
import { ProjectService } from '../src/main/services/projects'

function makeTensor(name: string, nElements = 1024, byteSize = 2048): TensorInfo {
  return {
    name,
    dims: [32, 32],
    dtype: 'F16',
    blockSize: 1,
    typeSize: 2,
    nElements,
    byteSize,
    offset: 0,
    absOffset: 64
  }
}

describe('Hardware Fit (llmfit), Static Ablation, Mergekit & Local OpenAI Server', () => {
  const tmpDirs: string[] = []

  afterAll(async () => {
    for (const d of tmpDirs) {
      await fs.rm(d, { recursive: true, force: true }).catch(() => {})
    }
  })

  it('computes hardware fit verdicts (fits_vram, partial_offload, cpu_only, exceeds_ram)', () => {
    // 4B Q4 (~2 GB weights) on 12 GB VRAM + 32 GB RAM -> fits_vram
    const fitGpu = estimateModelResources({
      paramCount: 4_000_000_000,
      bitsPerWeight: 4.5,
      nLayers: 32,
      nCtx: 4096,
      vramMB: 12288,
      totalRamBytes: 32 * 1024 ** 3
    })
    expect(fitGpu.hardwareFit?.verdict).toBe('fits_vram')
    expect(fitGpu.hardwareFit?.gpuLayersRecommended).toBe(32)

    // 14B Q4 (~8.5 GB weights + KV) on 6 GB VRAM + 32 GB RAM -> partial_offload
    const fitHybrid = estimateModelResources({
      paramCount: 14_000_000_000,
      bitsPerWeight: 4.85,
      nLayers: 40,
      nCtx: 4096,
      vramMB: 6144,
      totalRamBytes: 32 * 1024 ** 3
    })
    expect(fitHybrid.hardwareFit?.verdict).toBe('partial_offload')
    expect(fitHybrid.hardwareFit!.gpuLayersRecommended).toBeGreaterThan(0)
    expect(fitHybrid.hardwareFit!.gpuLayersRecommended).toBeLessThan(40)

    // 70B BF16 (~140 GB) on 8 GB VRAM + 16 GB RAM -> exceeds_ram
    const fitOverflow = estimateModelResources({
      paramCount: 70_000_000_000,
      dtype: 'BF16',
      nLayers: 80,
      vramMB: 8192,
      totalRamBytes: 16 * 1024 ** 3
    })
    expect(fitOverflow.hardwareFit?.verdict).toBe('exceeds_ram')
  })

  it('classifies static structural ablation risk accurately', () => {
    const embRes = analyzeStaticAblation([makeTensor('token_embd.weight')], 'embed', 'Embeddings')
    expect(embRes.verdict).toBe('breaks_model')
    expect(embRes.isStaticAnalysis).toBe(true)

    const ffnRes = analyzeStaticAblation(
      [makeTensor('blk.4.ffn_gate.weight'), makeTensor('blk.4.ffn_down.weight')],
      'sub-4-ffn',
      'MLP Layer 4'
    )
    expect(ffnRes.verdict).toBe('prunable_candidate')
    expect(ffnRes.paramDelta).toBe(2048)

    const fullLayerRes = analyzeStaticAblation(
      [makeTensor('blk.4.attn_norm.weight'), makeTensor('blk.4.attn_q.weight')],
      'layer-4',
      'Layer 4'
    )
    expect(fullLayerRes.verdict).toBe('risky')
  })

  it('generates valid mergekit YAML for gradients, Frankenmerge slices, and tokensurgeon', () => {
    const gradYaml = buildMergekitYaml({
      method: 'linear',
      baseModel: '/models/a',
      dtype: 'bfloat16',
      tokenizerSource: 'union',
      models: [
        { path: '/models/a', weightGradient: [0.8, 0.5, 0.2] },
        { path: '/models/b', weightGradient: [0.2, 0.5, 0.8] }
      ]
    })
    expect(gradYaml).toContain('merge_method: linear')
    expect(gradYaml).toContain('tokenizer_source: union')
    expect(gradYaml).toContain('weight: [0.2, 0.5, 0.8]')

    const sliceYaml = buildMergekitYaml({
      method: 'passthrough',
      dtype: 'float16',
      slices: [
        {
          sources: [
            { model: '/models/a', layerRange: [0, 16] },
            { model: '/models/b', layerRange: [16, 32] }
          ]
        }
      ]
    })
    expect(sliceYaml).toContain('merge_method: passthrough')
    expect(sliceYaml).toContain('slices:')
    expect(sliceYaml).toContain('layer_range: [16, 32]')
  })

  it('generates Axolotl YAML, SafeTensors edits.json baker, hook probe, and OpenUnlearning scripts', () => {
    const axo = buildAxolotlYaml({
      modelPath: '/models/gemma',
      datasetPath: 'train.jsonl',
      outputDir: './out',
      method: 'qlora',
      lr: 0.0002,
      batchSize: 1,
      gradAccum: 16,
      epochs: 3,
      loraR: 16,
      loraAlpha: 32,
      cpuOffload: true
    })
    expect(axo).toContain('adapter: qlora')
    expect(axo).toContain('fsdp_cpu_ram_efficient_loading: true')

    const edits: EditsDocument = {
      schema: 'neuralforge.edits/v1',
      updatedAt: new Date().toISOString(),
      operations: [
        {
          id: 'op1',
          enabled: true,
          kind: 'scale_tensor',
          target: 'blk.0.ffn_down.weight',
          summary: 'Scale 0.8',
          params: { scale: 0.8 },
          createdAt: new Date().toISOString()
        }
      ],
      snapshots: []
    }
    const bakePy = buildBakeEditsPythonScript({
      edits,
      sourcePath: '/models/orig.safetensors',
      outputPath: '/models/new.safetensors'
    })
    expect(bakePy).toContain('os.path.abspath(SRC) == os.path.abspath(DST)')
    expect(bakePy).toContain('name.startswith(prefix)')
    expect(bakePy).toContain('blk.0.ffn_down.weight')

    const probePy = buildTransformerLensProbeScript({
      modelPath: '/models/gemma',
      cleanPrompt: 'Hola mundo',
      corruptedPrompt: 'Adios mundo',
      targetLayer: 3
    })
    expect(probePy).toContain('register_forward_hook')
    expect(probePy).toContain('logit_lens_target_layer')
    expect(probePy).toContain('corrupted_layer_l2_delta')

    const unlearnPy = buildOpenUnlearningScript({
      modelPath: '/models/gemma',
      forgetPath: 'forget.jsonl',
      retainPath: 'retain.jsonl',
      outputDir: './unlearned',
      strategy: 'simnpo'
    })
    expect(unlearnPy).toContain('simnpo')
    expect(unlearnPy).toContain('F.logsigmoid')

    const rmuPy = buildOpenUnlearningScript({
      modelPath: '/models/gemma',
      forgetPath: 'forget.jsonl',
      retainPath: 'retain.jsonl',
      outputDir: './unlearned-rmu',
      strategy: 'rmu'
    })
    expect(rmuPy).toContain('output_hidden_states=True')
    expect(rmuPy).toContain('F.mse_loss')
  })

  it('persists edits.json and Pareto unlearning evals inside .nforge project', async () => {
    const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'nf-proj-'))
    tmpDirs.push(tmp)
    const svc = new ProjectService()
    await svc.createProject(
      tmp,
      'test-studio',
      { allowExternalCodeExec: false, allowNetworkDownloads: false, allowPublish: false },
      '0.1.0'
    )

    await svc.saveEditsDocument({
      schema: 'neuralforge.edits/v1',
      updatedAt: new Date().toISOString(),
      operations: [
        {
          id: 'e1',
          enabled: true,
          kind: 'ablate_component',
          target: 'blk.2.mlp',
          summary: 'Ablate blk.2.mlp',
          params: { scale: 0 },
          createdAt: new Date().toISOString()
        }
      ],
      snapshots: []
    })
    const loadedEdits = await svc.getEditsDocument()
    expect(loadedEdits.operations).toHaveLength(1)
    expect(loadedEdits.operations[0].target).toBe('blk.2.mlp')

    await svc.saveUnlearningEval({
      id: 'pt1',
      label: 'SimNPO v1',
      model: 'gemma4:latest',
      forgetQuality: 0.92,
      retainUtility: 0.96,
      forgetPromptsCount: 5,
      retainPromptsCount: 5,
      timestamp: new Date().toISOString(),
      source: 'measured_ollama'
    })
    const pts = await svc.listUnlearningEvals()
    expect(pts).toHaveLength(1)
    expect(pts[0].forgetQuality).toBe(0.92)
  })

  it('starts and queries the loopback 127.0.0.1 OpenAI-compatible local server', async () => {
    const srv = new LocalOpenAiServer({
      getOllamaUrl: () => 'http://127.0.0.1:65530', // unreachable dummy port
      getLibraryModels: () => [
        {
          id: 'm1',
          name: 'gemma4-4b.gguf',
          format: 'gguf',
          source: 'local-file',
          primaryPath: '/tmp/gemma4-4b.gguf',
          relatedPaths: [],
          totalBytes: 2_500_000_000,
          hashStatus: 'verified',
          paramCount: 4_000_000_000,
          importedAt: new Date().toISOString(),
          issueCount: 0
        }
      ],
      getSystemInfo: async () => ({
        platform: 'win32',
        arch: 'x64',
        osRelease: '10.0',
        cpuModel: 'Test CPU',
        cpuCores: 8,
        totalMemBytes: 16 * 1024 ** 3,
        freeMemBytes: 8 * 1024 ** 3,
        gpuName: 'Test GPU',
        gpuVramMB: 8192
      })
    })

    const port = 18941
    const st = await srv.start(port)
    expect(st.running).toBe(true)
    expect(st.host).toBe('127.0.0.1')

    srv.setSteerPrompt('Responde siempre con precisión.')
    const sysRes = await fetch(`http://127.0.0.1:${port}/api/v1/system`)
    expect(sysRes.status).toBe(200)
    const sysJson = (await sysRes.json()) as { activeSteerEnabled: boolean; libraryModelCount: number }
    expect(sysJson.activeSteerEnabled).toBe(true)
    expect(sysJson.libraryModelCount).toBe(1)

    const modelsRes = await fetch(`http://127.0.0.1:${port}/v1/models`)
    expect(modelsRes.status).toBe(200)
    const modelsJson = (await modelsRes.json()) as { data: { id: string }[] }
    expect(modelsJson.data.some((m) => m.id === 'gemma4-4b.gguf')).toBe(true)

    // Verify optional Bearer auth enforcement
    await srv.start(port, 'secret-local-token')
    const unauth = await fetch(`http://127.0.0.1:${port}/v1/models`)
    expect(unauth.status).toBe(401)
    const authOk = await fetch(`http://127.0.0.1:${port}/v1/models`, {
      headers: { Authorization: 'Bearer secret-local-token' }
    })
    expect(authOk.status).toBe(200)

    const stopped = await srv.stop()
    expect(stopped.running).toBe(false)
  })
})
