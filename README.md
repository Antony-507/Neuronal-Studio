# Neuronal Studio

IDE de escritorio local-first (**Electron + React 19 + TypeScript + React Flow**) diseñado con **baja carga visual** para inspeccionar, comparar, intervenir, fusionar, entrenar, evaluar y exportar modelos de IA sin modificar jamás los pesos originales.

<p align="center"><img src="build/icon.png" width="120" alt="Neuronal Studio"></p>

**Descargar:** [beta para Windows 10/11 (x64)](https://github.com/Antony-507/Neuronal-Studio/releases) · sin firma digital: Windows mostrará un [aviso al abrirla](#aviso-sobre-aplicaciones-sin-firma-digital) · macOS 13 o posterior: en la misma página, **sin probar todavía en un Mac**

**Cómo usarla:** [guía completa paso a paso](GUIA_DE_USO.md) · [video tutorial](docs/tutorial/neuronal-studio-tutorial.mp4) · [video de presentación](docs/presentacion/neuronal-studio-presentacion.mp4)

## Diseño de Interfaz de Baja Carga Cognitiva

- **Bucle en 4 etapas plegables (`Ctrl+B`):** *Inspeccionar → Intervenir → Evaluar y Entregar → Sistema*, con iconos vectoriales uniformes y secciones contraíbles.
- **Paleta rápida de comandos (`Ctrl+K`):** acceso instantáneo por teclado a cualquier laboratorio o herramienta.
- **Paneles periféricos bajo demanda:** el inspector derecho solo se despliega al inspeccionar un nodo/tensor (o con un clic), y la consola inferior permanece plegada en una barra de estado minimalista de 29 px con telemetría de RAM/VRAM y trabajos activos.
- **Divulgación progresiva:** controles guiados por presets, sub-pestañas limpias y bloques `<details>` plegables para código YAML/Python o hiperparámetros avanzados.

## Capacidades Integradas

| Espacio | Capacidades clave |
|---|---|
| **Model Hub** | Biblioteca local inmutable (GGUF, SafeTensors, carpetas HF, almacén Ollama), verificación SHA-256 en streaming y motor de ajuste de hardware estilo `llmfit` (*Cabe en VRAM*, *Offload híbrido GPU+RAM*, *Solo CPU*, simulador `num_ctx`). |
| **Architecture Studio** | Grafo jerárquico colapsable con desglose interno por capa (*Atención GQA*, *MLP/SwiGLU*, *MoE*, *Normas*), buscador de tensores con auto-expansión, **Diff visual coloreado** entre dos modelos y simulador estático de impacto de ablación conectado a `edits.json`. |
| **Neural Explorer** | Tabla virtualizada de tensores, cálculo directo de estadísticas e histograma de 64 bins, comparación entre modelos y encolado en 1 clic hacia `edits.json`. |
| **Defragment Lab** | Inventario físico por subsistema (MD/JSON/CSV), copia atómica *round-trip* SHA-256 y generador/ejecutor de sondas de activaciones por hooks (`register_forward_hook` / Logit Lens). |
| **Circuit & Brain** | Grafos de atribución ponderados (`-1..+1`, roles de cabezales como *Induction Head*, *Attention Sink*, *Feature SAE*), flujo **Pin → Steer** directo al editor y sincronización bidireccional con Obsidian (`Brain/`). |
| **Neural Editor** | Modo dual: (1) **Steering efímero en vivo** (inyectado en Test Arena y en el endpoint local OpenAI sin tocar pesos), (2) **Pila transaccional `edits.json`** con *Undo/Redo*, *Snapshots* y horneado SafeTensors no destructivo, y (3) Especificación factual con controles de localidad + LoRA. |
| **Fusion Lab** | Constructor visual nodal en React Flow para `mergekit`: SLERP, Linear, TIES, DARE, Model Stock, curvas de **gradiente interpolado por capas**, **Frankenmerging por slices** (`passthrough`) y `tokenizer_source: union` (`tokensurgeon`). |
| **Training Lab** | Presets rápidos (*QLoRA 4-bit*, *Axolotl CPU-Staged FSDP*, *LoRA 16-bit*, *SFT*), vista previa de límites de *chat-template* sobre muestras reales del dataset, generación dual **TRL Python / Axolotl YAML** y curva de pérdida en vivo. |
| **Unlearning Lab** | **Gráfico Pareto de Calidad de Olvido vs. Utilidad Retenida** con sonda real ejecutable contra Ollama, generador de scripts `SimNPO / NPO / GradDiff / RMU` y borrado físico confirmado de artefactos `.nforge`. |
| **Optimization Lab** | Tabla de perfiles GGUF (`Q4_K_M`..`F16`) con veredicto de ajuste en VRAM/offload y `tok/s` teóricos en tu equipo + ejecución de `llama-quantize`. |
| **Model Builder** | Diseño de arquitecturas Decoder-Only con validación GQA, estimador de memoria/FLOPs y exportación `config.json`. |
| **Test Arena** | Chat streaming, contraste **A/B simultáneo (Base limpio vs. Con Steer activo o Modelo B)**, vista de confianza por token (`logprobs`) y suite batch con gates. |
| **Export & Publish** | Copia verificada SHA-256, NeuralIR, generador `Modelfile`, Model Card y publicación controlada en Ollama con doble confirmación. |
| **Settings & Local API** | Endpoint local compatible con OpenAI (`http://127.0.0.1:1337/v1/models`, `/v1/chat/completions`, `/api/v1/system`), detección de GPU (NVIDIA/Windows WMI/macOS) y matriz honesta de capacidades. |

## Desarrollo y Verificación

```bash
git clone https://github.com/Antony-507/Neuronal-Studio.git
cd Neuronal-Studio
npm install
npm run typecheck
npm test
npm run build
```

`npm run dev` abre la app en modo de desarrollo; la primera vez descarga Electron.

## Instaladores de Escritorio (Windows `.exe` y macOS `.dmg`)

### Windows (`.exe` NSIS)

En PowerShell (sin certificado de firma comercial):

```powershell
$env:CSC_IDENTITY_AUTO_DISCOVERY = 'false'
npm run dist:win
```

El instalador se genera en `release/Neuronal Studio Setup 0.1.0.exe`.

### macOS 13 o posterior (`.dmg` Intel + Apple Silicon vía GitHub Actions)

macOS `.dmg` no se puede compilar desde Windows. El repositorio incluye `.github/workflows/build.yml` que genera ambos instaladores en `windows-latest` y `macos-latest`:

1. En [el repositorio](https://github.com/Antony-507/Neuronal-Studio), ejecuta **Actions → Build Desktop Installers → Run workflow** o publica un tag (`git tag v0.1.0 && git push origin v0.1.0`).
2. Descarga el artefacto `neuronal-studio-macos-latest` con el `.dmg`.

### Aviso sobre aplicaciones sin firma digital

- **Windows (SmartScreen):** pulsa **Más información → Ejecutar de todas formas**.
- **macOS (Gatekeeper):** intenta abrirla una vez y luego ve a *Ajustes del Sistema → Privacidad y seguridad → Abrir igualmente*.

## Política de firma de código (Code signing policy)

**Estado:** solicitud a SignPath Foundation en preparación. Los instaladores actuales **no están firmados**.

Cuando se apruebe: *Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).*

- **Autor y revisor:** [@Antony-507](https://github.com/Antony-507)
- **Aprobador de cada firma:** [@Antony-507](https://github.com/Antony-507)
- Solo se firmarán instaladores compilados por GitHub Actions a partir de una etiqueta de este repositorio, y cada versión se aprueba a mano.

### Privacidad

Este programa no transfiere información a otros sistemas en red salvo que lo pida quien lo instala o lo usa. No incluye telemetría.

- **Ollama:** se conecta a la dirección configurada en Ajustes (por defecto, tu propio equipo). Descargar o publicar modelos desde la app exige activar antes el permiso correspondiente; entonces Ollama se conecta a su registro ([política de privacidad](https://ollama.com/privacy)) o al que indiques, como Hugging Face. Si creas un modelo a partir de otro que no tienes, Ollama también puede descargarlo.
- **Python, mergekit y llama.cpp:** la app consulta en tu equipo qué herramientas hay, pero los trabajos solo se ejecutan si activas el permiso y confirmas cada uno. Son programas de terceros: si tu YAML o script apunta a un modelo remoto, pueden descargarlo de Hugging Face ([política de privacidad](https://huggingface.co/privacy)).
- **Corrector ortográfico de Electron:** en Windows puede descargar un diccionario de los servidores de Google. [No envía el texto que escribes](https://www.electronjs.org/docs/latest/tutorial/spellchecker).

Para desinstalar: *Configuración de Windows → Aplicaciones → Neuronal Studio → Desinstalar*.

## Licencia

[MIT](LICENSE).
