import crypto from 'crypto'
import fs from 'fs'
import path from 'path'
import type {
  EditsDocument,
  MergeRecipeOptions,
  ModelInspection,
  ModelRecord
} from '../../shared/types'
import { ensureDir, fileExists, isSameFile, normPathKey, writeTextAtomic } from './atomic'
import { sha256FileStream } from './hash'
import { readManifestLayers } from './ollamaStore'

export function buildInventoryMarkdown(model: ModelRecord, inspection: ModelInspection): string {
  const lines: string[] = [
    `# Inventario estructural: ${model.name}`,
    '',
    `- **Formato:** ${inspection.format.toUpperCase()}`,
    `- **Arquitectura:** ${inspection.architecture || 'Desconocida'}`,
    `- **Parámetros totales:** ${inspection.paramCount.toLocaleString('es-ES')}`,
    `- **Cuantización predominante:** ${inspection.quantization || 'Desconocida'}`,
    `- **Licencia:** ${inspection.license || 'No declarada'}`,
    `- **Tensores:** ${inspection.tensorCount}`,
    `- **Incidencias detectadas:** ${inspection.issues.length}`,
    '',
    '## Tensores',
    '',
    '| Tensor | Shape | Dtype | Elementos | Bytes | Offset abs |',
    '|---|---|---|---:|---:|---:|'
  ]

  for (const t of inspection.tensors) {
    lines.push(
      `| \`${t.name}\` | [${t.dims.join(', ')}] | ${t.dtype} | ${t.nElements} | ${t.byteSize} | ${t.absOffset} |`
    )
  }
  return lines.join('\n')
}

export function buildInventoryCsv(inspection: ModelInspection): string {
  const esc = (v: string): string => `"${v.replace(/"/g, '""')}"`
  const header = 'name,shape,dtype,elements,bytes,offset,absOffset,shard'
  const rows = inspection.tensors.map((t) =>
    [
      esc(t.name),
      esc(t.dims.join('x')),
      esc(t.dtype),
      t.nElements,
      t.byteSize,
      t.offset,
      t.absOffset,
      esc(t.shardFile || '')
    ].join(',')
  )
  return [header, ...rows].join('\n')
}

export function buildModelfile(opts: {
  from: string
  system?: string
  template?: string
  temperature?: number
  topP?: number
  numCtx?: number
  license?: string
}): string {
  if (opts.template?.includes('{%')) {
    throw new Error('Esa plantilla es de Hugging Face (Jinja) y Ollama usa otro formato. Déjala vacía: Ollama usa la del modelo.')
  }
  const lines: string[] = [`FROM ${opts.from}`]
  if (opts.temperature !== undefined) lines.push(`PARAMETER temperature ${opts.temperature}`)
  if (opts.topP !== undefined) lines.push(`PARAMETER top_p ${opts.topP}`)
  if (opts.numCtx !== undefined) lines.push(`PARAMETER num_ctx ${opts.numCtx}`)
  if (opts.system?.trim()) lines.push(`SYSTEM """${opts.system.trim()}"""`)
  if (opts.template?.trim()) lines.push(`TEMPLATE """${opts.template.trim()}"""`)
  if (opts.license?.trim()) lines.push(`LICENSE """${opts.license.trim()}"""`)
  return lines.join('\n\n') + '\n'
}

export function buildModelCard(opts: {
  name: string
  baseModel: string
  architecture: string
  license: string
  purpose: string
  changesSummary: string
  limits: string
  evalSummary: string
  format: string
}): string {
  return `---
language:
  - es
  - en
license: ${opts.license || 'unknown'}
base_model: ${opts.baseModel}
tags:
  - neuronal-studio
  - ${opts.architecture || 'llm'}
---

# ${opts.name}

## Propósito
${opts.purpose || 'Modelo inspeccionado/adaptado con Neuronal Studio.'}

## Modelo base y arquitectura
- **Base:** ${opts.baseModel}
- **Arquitectura:** ${opts.architecture}
- **Formato de entrega:** ${opts.format}
- **Licencia:** ${opts.license || 'Revisar licencia del modelo origen antes de distribuir'}

## Cambios y metodología
${opts.changesSummary || 'Sin modificaciones de pesos registradas.'}

## Evaluación
${opts.evalSummary || 'Pendiente de evaluación controlada en Test Arena.'}

## Limitaciones y advertencias
${opts.limits || 'No se garantiza eliminación absoluta de capacidades ni equivalencia numérica tras cuantización.'}
`
}

const TASK_VECTOR_METHODS = new Set(['task_arithmetic', 'ties', 'dare_ties'])

export function buildMergekitYaml(opts: MergeRecipeOptions): string {
  const q = (p: string): string => JSON.stringify(p)
  const lines: string[] = [`merge_method: ${opts.method}`, `dtype: ${opts.dtype}`]
  if (opts.baseModel && opts.method !== 'passthrough') {
    lines.push(`base_model: ${q(opts.baseModel)}`)
  }
  if (opts.tokenizerSource?.trim()) {
    lines.push(`tokenizer_source: ${opts.tokenizerSource.trim()}`)
  }
  if (opts.method === 'slerp') {
    lines.push('parameters:', `  t: ${opts.slerpT ?? 0.5}`)
  }

  if (opts.slices && opts.slices.length > 0) {
    lines.push('slices:')
    for (const sl of opts.slices) {
      lines.push('  - sources:')
      for (const src of sl.sources) {
        lines.push(`      - model: ${q(src.model)}`)
        lines.push(`        layer_range: [${src.layerRange[0]}, ${src.layerRange[1]}]`)
      }
    }
    return lines.join('\n') + '\n'
  }

  // En métodos de vector de tarea el base ya va en base_model; repetirlo anula su vector.
  const models = (opts.models ?? []).filter(
    (m) => !(TASK_VECTOR_METHODS.has(opts.method) && m.path === opts.baseModel)
  )
  if (models.length > 0) {
    lines.push('models:')
    for (const m of models) {
      lines.push(`  - model: ${q(m.path)}`)
      if (opts.method === 'slerp') continue
      const hasGradient = Array.isArray(m.weightGradient) && m.weightGradient.length > 0
      if (hasGradient || m.weight !== undefined || m.density !== undefined) {
        lines.push('    parameters:')
        if (hasGradient) {
          lines.push(`      weight: [${m.weightGradient!.join(', ')}]`)
        } else if (m.weight !== undefined) {
          lines.push(`      weight: ${m.weight}`)
        }
        if (m.density !== undefined) {
          lines.push(`      density: ${m.density}`)
        }
      }
    }
  }
  return lines.join('\n') + '\n'
}

export function buildAxolotlYaml(opts: {
  modelPath: string
  datasetPath: string
  outputDir: string
  method: 'sft' | 'lora' | 'qlora'
  lr: number
  batchSize: number
  gradAccum: number
  epochs: number
  loraR: number
  loraAlpha: number
  maxSeqLength?: number
  cpuOffload?: boolean
}): string {
  const lines: string[] = [
    `base_model: ${opts.modelPath}`,
    opts.method === 'qlora' ? 'adapter: qlora' : opts.method === 'lora' ? 'adapter: lora' : 'adapter:',
    opts.method === 'qlora' ? 'load_in_4bit: true' : 'bf16: auto',
    'datasets:',
    `  - path: ${opts.datasetPath}`,
    '    type: alpaca',
    `output_dir: ${opts.outputDir}`,
    `sequence_len: ${opts.maxSeqLength ?? 2048}`,
    `micro_batch_size: ${opts.batchSize}`,
    `gradient_accumulation_steps: ${opts.gradAccum}`,
    `num_epochs: ${opts.epochs}`,
    `learning_rate: ${opts.lr}`,
    'optimizer: adamw_bnb_8bit',
    'lr_scheduler: cosine',
    'gradient_checkpointing: true'
  ]
  if (opts.method !== 'sft') {
    lines.push(
      `lora_r: ${opts.loraR}`,
      `lora_alpha: ${opts.loraAlpha}`,
      'lora_dropout: 0.05',
      'lora_target_linear: true'
    )
  }
  if (opts.cpuOffload) {
    lines.push(
      '# Axolotl CPU-staged low-VRAM loading',
      'fsdp_config:',
      '  fsdp_cpu_ram_efficient_loading: true',
      '  fsdp_offload_params: true'
    )
  }
  return lines.join('\n') + '\n'
}

export function buildTrlTrainScript(opts: {
  modelPath: string
  datasetPath: string
  outputDir: string
  method: 'sft' | 'lora' | 'qlora'
  lr: number
  batchSize: number
  gradAccum: number
  epochs: number
  maxGradNorm: number
  seed: number
  loraR: number
  loraAlpha: number
  maxSeqLength?: number
}): string {
  return `# Script generado por Neuronal Studio — requiere torch, transformers, peft, trl, datasets${opts.method === 'qlora' ? ', bitsandbytes' : ''}
import json
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer${opts.method === 'qlora' ? ', BitsAndBytesConfig' : ''}
from trl import SFTConfig, SFTTrainer
${opts.method !== 'sft' ? 'from peft import LoraConfig' : ''}

MODEL_PATH = ${JSON.stringify(opts.modelPath)}
DATASET_PATH = ${JSON.stringify(opts.datasetPath)}
OUTPUT_DIR = ${JSON.stringify(opts.outputDir)}
METHOD = "${opts.method}"
MAX_SEQ_LENGTH = ${opts.maxSeqLength ?? 2048}
# TRL renombró max_seq_length a max_length.
SEQ_ARG = "max_length" if "max_length" in SFTConfig.__dataclass_fields__ else "max_seq_length"
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
# Un ajuste completo en fp16 puro diverge (NaN): se carga en fp32 y se usa AMP fp16.
USE_FP16_AMP = METHOD == "sft" and torch.cuda.is_available() and not USE_BF16
DTYPE = torch.bfloat16 if USE_BF16 else (torch.float16 if torch.cuda.is_available() and not USE_FP16_AMP else torch.float32)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def split_row(row):
    prompt = row.get("instruction") or row.get("prompt") or row.get("question") or ""
    if row.get("input"):
        prompt = f"{prompt}\\n\\n{row['input']}"
    answer = row.get("output") or row.get("response") or row.get("answer") or row.get("completion") or ""
    return prompt, answer


def to_messages(row):
    """Conversación: TRL aplica la plantilla de chat real del modelo."""
    prompt, answer = split_row(row)
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


def to_text(row):
    """Modelos base sin plantilla de chat: texto plano terminado en EOS."""
    prompt, answer = split_row(row)
    return {"text": f"{prompt}\\n\\n{answer}{tokenizer.eos_token}"}


dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
# Columnas "messages" o "text" ya las entiende TRL; el resto se convierte.
if "messages" not in dataset.column_names and "text" not in dataset.column_names:
    formatter = to_text if tokenizer.chat_template is None else to_messages
    dataset = dataset.map(formatter, remove_columns=dataset.column_names)
${
  opts.method === 'qlora'
    ? `bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE)\nmodel = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=bnb_config, device_map="auto")`
    : `model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=DTYPE, device_map="auto" if torch.cuda.is_available() else None)`
}

${
  opts.method !== 'sft'
    ? `peft_config = LoraConfig(r=${opts.loraR}, lora_alpha=${opts.loraAlpha}, lora_dropout=0.05, task_type="CAUSAL_LM")`
    : 'peft_config = None'
}

args = SFTConfig(
    output_dir=OUTPUT_DIR,
    learning_rate=${opts.lr},
    per_device_train_batch_size=${opts.batchSize},
    gradient_accumulation_steps=${opts.gradAccum},
    num_train_epochs=${opts.epochs},
    max_grad_norm=${opts.maxGradNorm},
    seed=${opts.seed},
    bf16=USE_BF16,
    fp16=USE_FP16_AMP,
    logging_steps=1,
    save_strategy="epoch",
    report_to="none",
    **{SEQ_ARG: MAX_SEQ_LENGTH},
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(json.dumps({"done": True, "output_dir": OUTPUT_DIR}))
`
}

export function buildBakeEditsPythonScript(opts: {
  edits: EditsDocument
  sourcePath: string
  outputPath: string
}): string {
  const activeOps = opts.edits.operations.filter(
    (op) => op.enabled && (op.kind === 'scale_tensor' || op.kind === 'ablate_component')
  )
  return `# Script auditable de horneado no destructivo (edits.json -> nuevo SafeTensors)
# El checkpoint original (${opts.sourcePath}) se abre en solo lectura y NUNCA se sobrescribe.
import os, json, shutil
import torch
from safetensors.torch import load_file, save_file

SRC = ${JSON.stringify(opts.sourcePath)}
DST = ${JSON.stringify(opts.outputPath)}
OPS = json.loads(${JSON.stringify(JSON.stringify(activeOps))})

if os.path.abspath(SRC) == os.path.abspath(DST) or (os.path.exists(DST) and os.path.samefile(SRC, DST)):
    raise RuntimeError("Seguridad Neuronal Studio: destino no puede coincidir con archivo original.")

tensors = load_file(SRC)
modified = 0

for op in OPS:
    matched = 0
    target = op.get("target", "").strip()
    kind = op.get("kind")
    scale = float(op.get("params", {}).get("scale", 0.0 if kind == "ablate_component" else 1.0))
    prefix = target.rstrip(".") + "." if target else ""
    for name in list(tensors.keys()):
        if name == target or (prefix and name.startswith(prefix)):
            tensors[name] = tensors[name] * scale
            modified += 1
            matched += 1
            print(f"[edits.json] {kind} -> {name} (factor={scale})")
    if matched == 0:
        raise RuntimeError(f"La operación {kind} con objetivo '{target}' no coincide con ningún tensor del archivo.")

os.makedirs(os.path.dirname(os.path.abspath(DST)), exist_ok=True)
save_file(tensors, DST)
print(f"Completado: {modified} tensor(es) ajustados y guardados en {DST}")
`
}

export function buildTransformerLensProbeScript(opts: {
  modelPath: string
  cleanPrompt: string
  corruptedPrompt?: string
  targetLayer?: number
}): string {
  const layer = opts.targetLayer ?? 0
  return `# Sondeo de activaciones, Logit Lens y Activation Patching (PyTorch / TransformerLens)
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = ${JSON.stringify(opts.modelPath)}
CLEAN_PROMPT = ${JSON.stringify(opts.cleanPrompt)}
CORRUPTED_PROMPT = ${JSON.stringify(opts.corruptedPrompt || '')}
TARGET_LAYER = ${layer}

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto" if torch.cuda.is_available() else None)
model.eval()

cache = {}
def make_hook(name):
    def hook(_module, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        cache[name] = h.detach()
    return hook

layers = getattr(getattr(model, "model", model), "layers", None)
handles = []
if layers is not None:
    for idx, block in enumerate(layers):
        handles.append(block.register_forward_hook(make_hook(f"layer_{idx}")))

inputs = tokenizer(CLEAN_PROMPT, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model(**inputs)

clean_cache = {k: v.clone() for k, v in cache.items()}
layer_key = f"layer_{TARGET_LAYER}"
logit_lens_top = []
if layer_key in clean_cache and hasattr(model, "lm_head"):
    h_last = clean_cache[layer_key][0, -1].to(model.lm_head.weight.dtype)
    norm_fn = getattr(getattr(model, "model", model), "norm", None)
    if norm_fn is not None:
        h_last = norm_fn(h_last)
    ll_logits = model.lm_head(h_last)
    ll_vals, ll_ids = torch.topk(torch.softmax(ll_logits.float(), dim=-1), k=5)
    logit_lens_top = [
        {"token": tokenizer.decode([tid.item()]), "prob": round(val.item(), 4)}
        for val, tid in zip(ll_vals, ll_ids)
    ]

corrupted_delta = None
if CORRUPTED_PROMPT.strip():
    cache.clear()
    c_inputs = tokenizer(CORRUPTED_PROMPT, return_tensors="pt").to(model.device)
    with torch.no_grad():
        _ = model(**c_inputs)
    if layer_key in clean_cache and layer_key in cache:
        c_vec = cache[layer_key][0, -1].float()
        clean_vec = clean_cache[layer_key][0, -1].float()
        corrupted_delta = round(float(torch.norm(clean_vec - c_vec).item()), 4)

top_vals, top_ids = torch.topk(torch.softmax(out.logits[0, -1], dim=-1), k=5)
report = {
    "prompt": CLEAN_PROMPT,
    "target_layer": TARGET_LAYER,
    "captured_layers": len(clean_cache),
    "top_predictions": [
        {"token": tokenizer.decode([tid.item()]), "prob": round(val.item(), 4)}
        for val, tid in zip(top_vals, top_ids)
    ],
    "logit_lens_target_layer": logit_lens_top,
    "corrupted_layer_l2_delta": corrupted_delta,
    "layer_norms": {k: round(float(v.float().norm().item()), 4) for k, v in list(clean_cache.items())[:32]}
}
for h in handles:
    h.remove()
print(json.dumps(report, ensure_ascii=False, indent=2))
`
}

export function buildOpenUnlearningScript(opts: {
  modelPath: string
  forgetPath: string
  retainPath: string
  outputDir: string
  strategy: 'npo' | 'simnpo' | 'grad_diff' | 'rmu'
  beta?: number
  lr?: number
}): string {
  const beta = opts.beta ?? 0.1
  const lr = opts.lr ?? 1e-5
  return `# Script experimental de desaprendizaje inspirado en OpenUnlearning (${opts.strategy.toUpperCase()})
# Nota científica: reduce recuperabilidad empírica, NO certifica olvido matemático absoluto.
import json, torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = ${JSON.stringify(opts.modelPath)}
FORGET_PATH = ${JSON.stringify(opts.forgetPath)}
RETAIN_PATH = ${JSON.stringify(opts.retainPath)}
OUT_DIR = ${JSON.stringify(opts.outputDir)}
STRATEGY = ${JSON.stringify(opts.strategy)}
BETA = ${beta}
LR = ${lr}

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=DTYPE).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

forget_ds = load_dataset("json", data_files=FORGET_PATH, split="train")
retain_ds = load_dataset("json", data_files=RETAIN_PATH, split="train")



def encode(row):
    text = row.get("text") or json.dumps(row)
    return tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(model.device)


# Con menos de 2 tokens no hay nada que predecir: la pérdida sería NaN y estropearía los pesos.
pairs = [(f, r) for f, r in zip(forget_ds, retain_ds) if min(encode(f)["input_ids"].shape[1], encode(r)["input_ids"].shape[1]) >= 2]
if not pairs:
    raise SystemExit("Ninguna pareja de textos tiene al menos 2 tokens.")

# NPO mide el olvido frente al modelo original. Se calcula antes de tocar los pesos, sin cargar otra copia.
ref_nll = [0.0] * len(pairs)
if STRATEGY == "npo":
    model.eval()
    with torch.no_grad():
        for i, (f_row, _) in enumerate(pairs):
            f_tok = encode(f_row)
            ref_loss = model(**f_tok, labels=f_tok["input_ids"]).loss
            ref_nll[i] = float(ref_loss) * (f_tok["input_ids"].shape[1] - 1)

model.train()
rmu_target = None
for step, ((f_row, r_row), ref) in enumerate(zip(pairs, ref_nll)):
    f_tok = encode(f_row)
    r_tok = encode(r_row)

    if STRATEGY == "rmu":
        f_out = model(**f_tok, output_hidden_states=True)
        r_out = model(**r_tok, labels=r_tok["input_ids"], output_hidden_states=True)
        mid = len(f_out.hidden_states) // 2
        h_f = f_out.hidden_states[mid]
        if rmu_target is None:
            g = torch.Generator(device=h_f.device).manual_seed(42)
            v = torch.randn(h_f.shape[-1], generator=g, device=h_f.device, dtype=h_f.dtype)
            rmu_target = F.normalize(v, dim=-1) * 6.5
        forget_term = F.mse_loss(h_f, rmu_target.view(1, 1, -1).expand_as(h_f))
        r_loss = r_out.loss
        f_loss = forget_term.detach()
    else:
        f_loss = model(**f_tok, labels=f_tok["input_ids"]).loss
        r_loss = model(**r_tok, labels=r_tok["input_ids"]).loss
        if STRATEGY == "npo":
            f_nll = f_loss * (f_tok["input_ids"].shape[1] - 1)
            forget_term = -F.logsigmoid(BETA * (f_nll - ref)) * (2.0 / BETA)
        elif STRATEGY == "simnpo":
            forget_term = -F.logsigmoid(BETA * f_loss) * (2.0 / BETA)
        else:
            forget_term = -f_loss

    loss = forget_term + r_loss
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    print(json.dumps({"step": step + 1, "loss": round(float(loss.item()), 4), "forget_ce": round(float(f_loss.item()), 4), "retain_ce": round(float(r_loss.item()), 4)}))

model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"Checkpoint experimental guardado en {OUT_DIR}")
`
}

/** Nombre propuesto en «Guardar como»: Windows no admite los `:` de Ollama ni las barras. */
export function safeFileName(name: string): string {
  return name.replace(/[<>:"/\\|?*]/g, '-')
}

const COMPANION_SUFFIX: Record<string, string> = {
  'application/vnd.ollama.image.projector': '-mmproj',
  'application/vnd.ollama.image.adapter': '-adapter',
  'application/vnd.ollama.image.draft': '-draft'
}

/** Un modelo de Ollama puede tener visión, borrador o adaptadores en archivos aparte: también son el modelo. */
export async function planModelCopy(record: ModelRecord, destPath: string): Promise<{ src: string; dest: string }[]> {
  if (await isSameFile(destPath, record.primaryPath)) {
    throw new Error('La copia no puede sobrescribir el archivo original. Elige otro nombre.')
  }
  if (await fileExists(destPath)) {
    throw new Error(`Ya existe ${destPath}. Elige otro nombre para la copia.`)
  }
  const plan = [{ src: record.primaryPath, dest: destPath }]
  if (record.source !== 'ollama-manifest') return plan
  const layers = await readManifestLayers(record.relatedPaths[0], path.dirname(record.primaryPath)).catch(() => undefined)
  if (!layers) throw new Error('No se encuentra el manifiesto de Ollama de este modelo. Vuelve a vincularlo en Modelos.')
  const { dir, name, ext } = path.parse(destPath)
  const seen: Record<string, number> = {}
  for (const layer of layers) {
    const suffix = COMPANION_SUFFIX[layer.mediaType]
    if (!suffix) continue
    seen[suffix] = (seen[suffix] ?? 0) + 1
    const dest = path.join(dir, `${name}${suffix}${seen[suffix] > 1 ? `-${seen[suffix]}` : ''}${ext}`)
    const src = path.join(path.dirname(record.primaryPath), layer.digest.replace(':', '-'))
    if (await isSameFile(dest, src)) {
      throw new Error('La copia no puede sobrescribir el archivo original. Elige otro nombre.')
    }
    if (await fileExists(dest)) throw new Error(`Ya existe ${dest}. Elige otro nombre para la copia.`)
    plan.push({ src, dest })
  }
  return plan
}

const copyDestsInUse = new Set<string>()

export async function copyModelFiles(
  plan: { src: string; dest: string }[],
  options?: { signal?: AbortSignal; onProgress?: (percent: number, msg: string) => void }
): Promise<{ bytes: number; files: { path: string; sha256: string; bytes: number }[] }> {
  const reserved: string[] = []
  for (const f of plan) {
    const key = normPathKey(f.dest)
    if (reserved.includes(key) || copyDestsInUse.has(key)) {
      throw new Error(`Otro trabajo ya está escribiendo en ${f.dest}. Elige otro nombre.`)
    }
    reserved.push(key)
  }
  for (const key of reserved) copyDestsInUse.add(key)

  const staged: { tmpPath: string; dest: string; sha256: string; bytes: number }[] = []
  const published: string[] = []
  try {
    for (const f of plan) {
      for (const other of plan) {
        if (await isSameFile(f.dest, other.src)) {
          throw new Error('La copia no puede sobrescribir un archivo original. Elige otro nombre.')
        }
      }
      if (await fileExists(f.dest)) {
        throw new Error(`Ya existe ${f.dest}. Elige otro nombre para la copia.`)
      }
    }

    const sizes = await Promise.all(plan.map(async (f) => (await fs.promises.stat(f.src)).size))
    const bytes = sizes.reduce((a, b) => a + b, 0)
    let before = 0

    // Fase 1: copiar y verificar todos los archivos en staging antes de tocar ningún destino final.
    for (const [i, f] of plan.entries()) {
      const res = await stageVerifiedCopy(f.src, f.dest, {
        signal: options?.signal,
        onProgress: (p, msg) =>
          options?.onProgress?.(
            Math.floor(((before + (sizes[i] * p) / 100) / (bytes || 1)) * 100),
            plan.length > 1 ? `Archivo ${i + 1} de ${plan.length}: ${msg}` : msg
          )
      })
      staged.push({ tmpPath: res.tmpPath, dest: f.dest, sha256: res.destSha256, bytes: res.bytes })
      // Ollama nombra cada archivo por su hash: una copia fiel de un original dañado no vale.
      const expected = /^sha256-([0-9a-f]{64})$/.exec(path.basename(f.src))?.[1]
      if (expected && expected !== res.srcSha256) {
        throw new Error(`El archivo de origen está dañado (${path.basename(f.src)}). Vuelve a descargar el modelo en Ollama.`)
      }
      before += sizes[i]
    }

    // Fase 2: comprobar de nuevo que ningún destino apareció mientras copiábamos y publicarlos.
    for (const s of staged) {
      if (await fileExists(s.dest)) {
        throw new Error(`Ya existe ${s.dest}. Elige otro nombre para la copia.`)
      }
    }
    for (const s of staged) {
      await fs.promises.rename(s.tmpPath, s.dest)
      s.tmpPath = ''
      published.push(s.dest)
    }

    options?.onProgress?.(100, 'Copia atómica verificada correctamente')
    return {
      bytes,
      files: staged.map((s) => ({ path: s.dest, sha256: s.sha256, bytes: s.bytes }))
    }
  } catch (err) {
    await Promise.all([
      ...staged.filter((s) => s.tmpPath).map((s) => fs.promises.unlink(s.tmpPath).catch(() => {})),
      ...published.map((p) => fs.promises.unlink(p).catch(() => {}))
    ])
    throw err
  } finally {
    for (const key of reserved) copyDestsInUse.delete(key)
  }
}

async function stageVerifiedCopy(
  srcPath: string,
  destPath: string,
  options?: {
    signal?: AbortSignal
    onProgress?: (percent: number, msg: string) => void
  }
): Promise<{ tmpPath: string; srcSha256: string; destSha256: string; bytes: number }> {
  await ensureDir(path.dirname(destPath))
  const tmpPath = path.join(path.dirname(destPath), `.staging-${crypto.randomUUID()}.tmp`)
  const stat = await fs.promises.stat(srcPath)
  const totalBytes = stat.size

  options?.onProgress?.(0, 'Calculando hash origen y copiando a staging...')
  const srcHash = crypto.createHash('sha256')
  let copied = 0
  let lastReport = 0

  await new Promise<void>((resolve, reject) => {
    const rs = fs.createReadStream(srcPath, { highWaterMark: 4 * 1024 * 1024 })
    const ws = fs.createWriteStream(tmpPath, { highWaterMark: 4 * 1024 * 1024 })

    const cleanupOnErr = (err: Error): void => {
      rs.destroy()
      ws.destroy()
      void fs.promises.unlink(tmpPath).catch(() => {})
      reject(err)
    }

    const onAbort = (): void => cleanupOnErr(new Error('Copia cancelada por el usuario'))
    if (options?.signal) {
      if (options.signal.aborted) {
        onAbort()
        return
      }
      options.signal.addEventListener('abort', onAbort, { once: true })
    }

    rs.on('data', (chunk: Buffer | string) => {
      const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk
      srcHash.update(buf)
      copied += buf.length
      const now = Date.now()
      if (now - lastReport > 200) {
        lastReport = now
        const pct = totalBytes > 0 ? Math.min(70, Math.round((copied / totalBytes) * 70)) : 70
        options?.onProgress?.(pct, `Copiando (${Math.round(copied / (1024 * 1024))} MB)...`)
      }
    })

    rs.on('error', cleanupOnErr)
    ws.on('error', cleanupOnErr)
    ws.on('finish', () => {
      options?.signal?.removeEventListener('abort', onAbort)
      resolve()
    })

    rs.pipe(ws)
  })

  const srcSha256 = srcHash.digest('hex')
  options?.onProgress?.(75, 'Verificando SHA-256 en archivo destino...')
  const destSha256 = await sha256FileStream(tmpPath, {
    signal: options?.signal,
    onProgress: (p) => options?.onProgress?.(75 + Math.round(p.percent * 0.24), 'Verificando integridad...')
  }).catch(async (err) => {
    await fs.promises.unlink(tmpPath).catch(() => {})
    throw err
  })

  if (srcSha256 !== destSha256) {
    await fs.promises.unlink(tmpPath).catch(() => {})
    throw new Error(`Fallo de verificación round-trip: origen ${srcSha256} != destino ${destSha256}`)
  }

  return { tmpPath, srcSha256, destSha256, bytes: totalBytes }
}

export async function exportInspectionJson(destPath: string, inspection: ModelInspection): Promise<void> {
  await writeTextAtomic(destPath, JSON.stringify(inspection, null, 2))
}

export function buildInitModelPythonScript(opts: {
  configJson: string
  outputDir: string
  smokeSteps?: number
}): string {
  const steps = Math.max(2, Math.min(50, opts.smokeSteps ?? 8))
  return `# Inicialización desde cero + smoke test forward/backward (M07 Neuronal Studio)
# Nota científica: verifica validez dimensional y descenso de pérdida en muestra sintética;
# requiere entrenamiento real posterior en Training Lab para adquirir capacidades útiles.
import os, json, torch
from transformers import LlamaConfig, LlamaForCausalLM

CFG = json.loads(${JSON.stringify(opts.configJson)})
OUT_DIR = ${JSON.stringify(opts.outputDir)}
STEPS = ${steps}

config = LlamaConfig(**{k: v for k, v in CFG.items() if k not in ("architectures", "torch_dtype")})
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

torch.manual_seed(42)
model = LlamaForCausalLM(config).to(device=device, dtype=dtype)
model.train()

seq = torch.randint(2, max(16, min(config.vocab_size, 256)), (2, min(32, config.max_position_embeddings)), device=device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
first_loss = None
last_loss = None

for step in range(1, STEPS + 1):
    out = model(input_ids=seq, labels=seq)
    loss = out.loss
    if first_loss is None:
        first_loss = float(loss.item())
    last_loss = float(loss.item())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    print(json.dumps({"smoke_step": step, "loss": round(last_loss, 4)}))

os.makedirs(OUT_DIR, exist_ok=True)
model.eval()
model.save_pretrained(OUT_DIR, safe_serialization=True)
with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(CFG, f, indent=2)

print(json.dumps({
    "done": True,
    "output_dir": OUT_DIR,
    "initial_loss": round(first_loss or 0.0, 4),
    "final_loss": round(last_loss or 0.0, 4),
    "overfit_verified": bool(first_loss is not None and last_loss is not None and last_loss < first_loss)
}))
`
}
